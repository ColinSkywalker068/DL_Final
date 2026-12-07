"""Measure pipeline compute and reconcile allocation time with Slurm accounting."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import tempfile
import time
from uuid import uuid4


_FILENAME = "compute_accounting.json"
_SAMPLE_INTERVAL = 15
_SAVE_INTERVAL = 60
_SLURM_ENV = (
    "SLURM_CLUSTER_NAME", "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
    "SLURM_RESTART_COUNT", "SLURM_JOB_START_TIME", "SLURM_JOB_GPUS", "SLURM_GPUS",
    "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_JOB_NUM_NODES", "SLURM_JOB_NODELIST",
)
_SACCT_FORMAT = "Cluster,JobID,JobIDRaw,DBIndex,Restarts,Submit,Start,End,State,ElapsedRaw,AllocTRES"
_PEAKS = (
    "peak_cpu_rss_bytes", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
    "peak_gpu_reserved_fraction", "peak_gpu_device_memory_fraction", "peak_gpu_utilization_pct",
)
_WORK = ("optimizer_steps", "samples_processed", "training_seconds", "active_seconds")


def _number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _epoch(timestamp):
    try:
        return int(datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def _gpu_count(tres):
    if not tres:
        return None
    entries = dict(item.split("=", 1) for item in tres.split(",") if "=" in item)
    if "gres/gpu" in entries:
        return _number(entries["gres/gpu"])
    typed_counts = [_number(value) for kind, value in entries.items() if kind.startswith("gres/gpu:")]
    return sum(typed_counts) if all(count is not None for count in typed_counts) else None


def _sacct_rows(stdout):
    for row in csv.reader(stdout.splitlines(), delimiter="|"):
        if len(row) != 11:
            continue
        cluster, job, raw, db, restarts, submit, start, end, state, elapsed, tres = row
        start_epoch = _epoch(start)
        if "." in job or "." in raw or start_epoch is None:
            continue
        yield {
            "cluster": cluster, "job_id": job, "job_id_raw": raw,
            "db_index": db, "restart_count": _number(restarts), "submit": submit,
            "start": start, "start_epoch": start_epoch, "end": end,
            "state": state, "elapsed_seconds": _number(elapsed), "alloc_tres": tres,
            "allocated_gpus": _gpu_count(tres),
        }


def _allocation_key(row):
    identity = row["db_index"] or (row["job_id_raw"], row["submit"], row["start"])
    return row["cluster"], identity


def _account_slurm(segments, previous):
    records = [segment for segment in segments if segment["slurm"].get("SLURM_JOB_ID")]
    if not records:
        return {"status": "not_applicable", "allocated_gpu_hours": None, "allocations": []}

    ids_by_cluster = {}
    for record in records:
        env = record["slurm"]
        ids_by_cluster.setdefault(env.get("SLURM_CLUSTER_NAME"), set()).add(env["SLURM_JOB_ID"])

    rows = {_allocation_key(row): row for row in previous.get("allocations", [])}
    query_errors = []
    for cluster, ids in ids_by_cluster.items():
        command = [
            "sacct", "--array", "--duplicates", "--allocations", "--noheader", "--parsable2",
            f"--jobs={','.join(sorted(ids))}", f"--format={_SACCT_FORMAT}",
        ]
        command.append(f"--clusters={cluster}" if cluster else "--local")
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=3,
                env={**os.environ, "TZ": "UTC", "SLURM_TIME_FORMAT": "standard"},
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            query_errors.append(f"{cluster or 'local'}: {type(error).__name__}")
            continue
        if result.returncode:
            query_errors.append(f"{cluster or 'local'}: {result.stderr.strip() or result.returncode}")
            continue
        for row in _sacct_rows(result.stdout):
            key = _allocation_key(row)
            if _epoch(row["end"]) is not None or key not in rows or _epoch(rows[key]["end"]) is None:
                rows[key] = row

    allocations = {}
    missing = set()
    for record in records:
        env = record["slurm"]
        job = env["SLURM_JOB_ID"]
        cluster = env.get("SLURM_CLUSTER_NAME")
        restart_count = _number(env.get("SLURM_RESTART_COUNT")) or 0
        start = _number(env.get("SLURM_JOB_START_TIME"))
        latest_start = start if start is not None else record["process_start_epoch"]
        matching = sorted(
            (row for row in rows.values() if row["job_id_raw"] == job
             and (cluster is None or row["cluster"] == cluster) and row["start_epoch"] <= latest_start),
            key=lambda row: row["start_epoch"], reverse=True,
        )
        anchored = False
        for restart in range(restart_count, -1, -1):
            # When the current restart is absent, older rows can belong to a recycled job ID.
            allocation = next(
                (row for row in matching if row["restart_count"] == restart
                 and row["start_epoch"] <= latest_start
                 and (restart < restart_count or start is None or row["start_epoch"] == start)),
                None,
            ) if anchored or restart == restart_count else None
            if allocation is None:
                missing.add((cluster or "local", job, start, restart))
                continue
            anchored = True
            latest_start = allocation["start_epoch"] - 1
            allocations[_allocation_key(allocation)] = allocation

    ordered = sorted(allocations.values(), key=lambda row: (row["start_epoch"], row["job_id_raw"]))
    gpu_seconds = [row["allocated_gpus"] * row["elapsed_seconds"] for row in ordered
                   if row["allocated_gpus"] is not None and row["elapsed_seconds"] is not None]
    observed = sum(gpu_seconds) / 3600 if gpu_seconds else None
    if not ordered:
        status = "unavailable"
    elif missing or len(gpu_seconds) != len(ordered):
        status = "partial"
    elif any(_epoch(row["end"]) is None for row in ordered):
        status = "pending"
    else:
        status = "complete"
    return {
        "status": status, "allocated_gpu_hours": observed if status == "complete" else None,
        "observed_allocated_gpu_hours": observed, "allocations": ordered,
        "missing_allocations": [
            {"cluster": cluster, "job_id": job, "observed_start_epoch": start, "restart_count": restart}
            for cluster, job, start, restart in sorted(missing, key=lambda item: (*item[:2], item[2] or 0, item[3]))
        ],
        "query_errors": query_errors,
    }


def _rates(steps, samples, seconds):
    if not seconds:
        return {}
    rates = {"compute/steps_per_second": steps / seconds, "compute/samples_per_second": samples / seconds}
    if steps:
        rates["compute/step_seconds"] = seconds / steps
    return rates


def _aggregate(segments, slurm):
    metrics = [segment["metrics"] for segment in segments]
    totals = {key: sum(entry.get(f"compute/{key}", 0) for entry in metrics) for key in _WORK}
    summary = {f"compute/{key}": value for key, value in totals.items()}
    summary.update(_rates(totals["optimizer_steps"], totals["samples_processed"], totals["training_seconds"]))
    for key in _PEAKS:
        name = f"compute/{key}"
        values = [entry[name] for entry in metrics if name in entry]
        if values:
            summary[name] = max(values)
    for key in ("gpu_allocator_retries", "gpu_ooms"):
        name = f"compute/{key}"
        values = [entry[name] for entry in metrics if name in entry]
        if values:
            summary[name] = sum(values)
    utilization_count = sum(segment["gpu_utilization_samples"] for segment in segments)
    if utilization_count:
        summary["compute/mean_gpu_utilization_pct"] = (
            sum(segment["gpu_utilization_sum"] for segment in segments) / utilization_count
        )
    if slurm.get("allocated_gpu_hours") is not None:
        summary["compute/allocated_gpu_hours"] = slurm["allocated_gpu_hours"]
    return summary


def _update_file(directory, segment=None, *, refresh=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / _FILENAME
    with (directory / ".compute_accounting.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            data = json.loads(path.read_text())
        elif segment is None:
            raise FileNotFoundError(path)
        else:
            data = {"schema_version": 1, "segments": [], "slurm_accounting": {"status": "not_applicable"}}
        if segment is not None:
            updated = [entry for entry in data["segments"] if entry["id"] != segment["id"]]
            updated.append(segment)
            data["segments"] = updated
            if segment["slurm"].get("SLURM_JOB_ID") and not refresh:
                data["slurm_accounting"].update(status="pending", allocated_gpu_hours=None)
        if refresh:
            data["slurm_accounting"] = _account_slurm(data["segments"], data["slurm_accounting"])
        data["metrics"] = _aggregate(data["segments"], data["slurm_accounting"])
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=f".{_FILENAME}.", delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                json.dump(data, temp, indent=2, sort_keys=True)
                temp.write("\n")
                temp.flush()
                os.fsync(temp.fileno())
                os.replace(temp_path, path)
            finally:
                temp_path.unlink(missing_ok=True)
    return data


def refresh_accounting(directory):
    """Refresh billed GPU hours on a host with sacct, including after Slurm job exit."""
    return _update_file(directory, refresh=True)


def _parse_nvidia_smi(stdout):
    fields = stdout.strip().split(",")
    if len(fields) != 3:
        return None
    utilization, used, total = map(_number, fields)
    fraction = used / total if used is not None and total else None
    return utilization, fraction


class ComputeAccounting:
    """Collect one pipeline process segment, using segment-local cumulative work counters."""

    def __init__(self, device, directory, world_size=1):
        self.directory = Path(directory)
        self._started = time.monotonic()
        self._latest_sample = self._started
        self._last_device_sample = float("-inf")
        self._last_saved = self._started
        self._steps = self._samples = 0
        self._training_seconds = 0.0
        self._device = device
        self._cuda = None
        self._gpu_probe = None
        self._gpu_probe_started = 0
        self._gpu_device_id = None
        self._gpu_total = 0
        self._statistics = {}
        self._result = None
        self._segment = {
            "id": uuid4().hex, "device": str(device), "precision": "float32", "world_size": world_size,
            "process_start_epoch": int(time.time()), "hostname": socket.gethostname(), "pid": os.getpid(),
            "gpu_model": None, "visible_gpu_count": 0, "gpu_memory_total_bytes": None,
            "gpu_utilization_samples": 0, "gpu_utilization_sum": 0, "measurement_finalized": False,
            "slurm": {key: os.environ[key] for key in _SLURM_ENV if key in os.environ},
        }
        if str(device).split(":", 1)[0] == "cuda":
            import torch

            properties = torch.cuda.get_device_properties(device)
            self._cuda = torch.cuda
            gpu_uuid = getattr(properties, "uuid", None)
            if gpu_uuid is not None:
                self._gpu_device_id = str(gpu_uuid)
                if not self._gpu_device_id.startswith(("GPU-", "MIG-")):
                    self._gpu_device_id = f"GPU-{self._gpu_device_id}"
            self._gpu_total = properties.total_memory
            self._segment.update(
                gpu_model=properties.name, visible_gpu_count=torch.cuda.device_count(),
                gpu_memory_total_bytes=self._gpu_total,
            )
        self._segment["metrics"] = self._cumulative_metrics(self._started)
        _update_file(self.directory, self._segment)

    def _collect_device_utilization(self, now, final):
        process = self._gpu_probe
        if process is None:
            return
        if process.poll() is None and not final:
            if now - self._gpu_probe_started < 2:
                return
            process.kill()
        try:
            stdout, _ = process.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            stdout = ""
        self._gpu_probe = None
        result = _parse_nvidia_smi(stdout) if not process.returncode else None
        if result is None:
            self._gpu_device_id = None
            return
        utilization, fraction = result
        if utilization is not None:
            peak = self._statistics.get("compute/peak_gpu_utilization_pct", 0)
            self._statistics["compute/gpu_utilization_pct"] = utilization
            self._statistics["compute/peak_gpu_utilization_pct"] = max(peak, utilization)
            self._segment["gpu_utilization_sum"] += utilization
            self._segment["gpu_utilization_samples"] += 1
        if fraction is not None:
            peak = self._statistics.get("compute/peak_gpu_device_memory_fraction", 0)
            self._statistics["compute/gpu_device_memory_fraction"] = fraction
            self._statistics["compute/peak_gpu_device_memory_fraction"] = max(peak, fraction)

    def _collect_gpu(self, now, *, final=False):
        if self._cuda is None:
            return
        self._collect_device_utilization(now, final)
        if not final and now - self._last_device_sample < _SAMPLE_INTERVAL:
            return
        self._last_device_sample = now
        peaks = {
            "allocated": self._cuda.max_memory_allocated(self._device),
            "reserved": self._cuda.max_memory_reserved(self._device),
        }
        for key, peak in peaks.items():
            metric = f"compute/peak_gpu_{key}_bytes"
            self._statistics[metric] = max(self._statistics.get(metric, 0), peak)
        if self._gpu_total:
            self._statistics["compute/peak_gpu_reserved_fraction"] = (
                self._statistics["compute/peak_gpu_reserved_bytes"] / self._gpu_total
            )
        stats = self._cuda.memory_stats(self._device)
        for key, stat in (("gpu_allocator_retries", "num_alloc_retries"), ("gpu_ooms", "num_ooms")):
            if stat in stats:
                self._statistics[f"compute/{key}"] = stats[stat]
        if not final and self._gpu_device_id and self._gpu_probe is None:
            try:
                # nvidia-smi uses NVML. Poll without waiting in the training loop.
                self._gpu_probe = subprocess.Popen(
                    ["nvidia-smi", f"--id={self._gpu_device_id}",
                     "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                )
                self._gpu_probe_started = now
            except OSError:
                self._gpu_device_id = None

    def _cumulative_metrics(self, now):
        return {
            **self._statistics,
            "compute/optimizer_steps": self._steps,
            "compute/samples_processed": self._samples,
            "compute/training_seconds": self._training_seconds,
            "compute/active_seconds": now - self._started,
            "compute/peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }

    def sample(self, optimizer_step, samples_processed):
        """Sample training progress. Repeat the counters to reset the timing boundary."""
        now = time.monotonic()
        steps, samples = optimizer_step - self._steps, samples_processed - self._samples
        duration = now - self._latest_sample
        self._latest_sample = now
        if steps or samples:
            self._training_seconds += duration
        self._steps, self._samples = optimizer_step, samples_processed
        self._collect_gpu(now)
        metrics = self._cumulative_metrics(now)
        if now - self._last_saved >= _SAVE_INTERVAL:
            self._segment["metrics"] = metrics
            _update_file(self.directory, self._segment)
            self._last_saved = now
        return {**metrics, **_rates(steps, samples, duration if steps or samples else 0)}

    def finish(self):
        """Finalize this process segment and return cumulative metrics for the pipeline."""
        if self._result is None:
            now = time.monotonic()
            self._collect_gpu(now, final=True)
            self._segment.update(metrics=self._cumulative_metrics(now), measurement_finalized=True)
            self._result = _update_file(self.directory, self._segment, refresh=True)["metrics"]
        return dict(self._result)


def main():
    parser = argparse.ArgumentParser(description=refresh_accounting.__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(refresh_accounting(args.directory)["slurm_accounting"], indent=2))


if __name__ == "__main__":
    main()
