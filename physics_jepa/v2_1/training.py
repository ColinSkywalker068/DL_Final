"""Differentiate the full latent batch, then replay local encoder microbatches."""

from contextlib import nullcontext
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode

from physics_jepa.v1.training import atomic_torch_save, make_optimizer

from .data import rank_slice
from .objective import Model, Objective
from .observations import ObservationLoss


class EfficientAttention(TorchFunctionMode):
    """Override V1's local SDPA choice only within an opted-in V2.1 encoder pass."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        # The efficient CUDA kernel requires aligned attention-bias strides.
        bias = kwargs.get("attn_mask")
        if bias is not None and bias.stride(-2) % 8:
            width = bias.shape[-1]
            kwargs = {**kwargs, "attn_mask": F.pad(bias, (0, (-width) % 8))[..., :width]}
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return func(*args, **kwargs)


def attention_context(attention):
    return EfficientAttention() if attention == "efficient" else nullcontext()


def encode(encoder, inputs, bf16):
    with torch.autocast(inputs.device.type, enabled=bf16, dtype=torch.bfloat16):
        return encoder(inputs).float()


def gather_rows(local, count, world_size):
    if world_size == 1:
        return local
    size = math.ceil(count / world_size)
    padded = F.pad(local, (0, 0, 0, size - len(local))).contiguous()
    gathered = torch.empty((world_size * size, local.shape[1]), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(gathered, padded)
    parts = (rank_slice(count, i, world_size) for i in range(world_size))
    return torch.cat([chunk[:part.stop - part.start]
                      for chunk, part in zip(gathered.split(size), parts, strict=True)])


def sync_gradients(parameters, world_size, *, average=False):
    if world_size == 1:
        return
    parameters = [p for p in parameters if p.requires_grad]
    if not parameters:
        return
    size = [p.numel() for p in parameters]
    # Include a usage bit for each parameter. An encoder may leave parameters unused on a rank.
    used = [p.grad is not None for p in parameters]
    flat = torch.cat([p.grad.reshape(-1) if present else p.new_zeros(n)
                      for p, n, present in zip(parameters, size, used, strict=True)])
    flags = torch.tensor(used, dtype=torch.int32, device=flat.device)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    if average:
        flat.div_(world_size)
    for parameter, grad, present in zip(parameters, flat.split(size), flags.tolist(), strict=True):
        if present:
            if parameter.grad is None:
                parameter.grad = grad.view_as(parameter).clone()
            else:
                parameter.grad.copy_(grad.view_as(parameter))


class DataTimer:
    def __init__(self, device):
        self.device = device
        self.intervals = []
        self.seconds = 0.

    def read(self, packed, rows):
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            inputs = packed.clips(rows)
            end.record()
            self.intervals.append((start, end))
        else:
            start = perf_counter()
            inputs = packed.clips(rows)
            self.seconds += perf_counter() - start
        return inputs

    def elapsed(self):
        return self.seconds + sum(start.elapsed_time(end) for start, end in self.intervals) / 1000


def local_forward(encoder, read, batches, bf16, latent_dim, device):
    with torch.no_grad():
        features = [encode(encoder, read(rows), bf16) for rows in batches]
    return torch.cat(features) if features else torch.empty((0, latent_dim), device=device)


def local_replay(encoder, read, batches, saved, gradient, microbatch, bf16, verify_replay):
    matches = torch.ones((), device=saved.device, dtype=torch.int32)
    if not batches:
        return matches
    for rows, expected, dv in zip(batches, saved.split(microbatch), gradient.split(microbatch), strict=True):
        replayed = encode(encoder, read(rows), bf16)
        if verify_replay:
            actual_bits = replayed.detach().contiguous().view(torch.int32)
            matches.bitwise_and_((actual_bits == expected.contiguous().view(torch.int32)).all())
        if replayed.requires_grad:
            replayed.backward(dv)
    return matches


def backward_batch(model, objective, packed, plan, microbatch, *, update=0, rank=0, world_size=1,
                   bf16=False, attention="math", verify_replay=False, timer=None):
    """Accumulate encoder VJPs by SUM and replicated head gradients by AVG."""
    device = packed.frames.device
    part = rank_slice(len(plan.clips), rank, world_size)
    local_rows = plan.clips[part]
    batches = [local_rows[i:i + microbatch] for i in range(0, len(local_rows), microbatch)]

    def read(rows):
        return packed.clips(rows) if timer is None else timer.read(packed, rows)

    with attention_context(attention):
        saved = local_forward(model.encoder, read, batches, bf16, model.predictor.mlp[-1].out_features, device)
    z = gather_rows(saved, len(plan.clips), world_size).detach().requires_grad_()
    horizons = torch.as_tensor(plan.h_idx, dtype=torch.long, device=device)
    if model.heads is not None:
        metrics = objective(model, z, horizons, update, clips=plan.clips)
    else:
        metrics = objective(model, z, horizons, update)
    if not metrics["total"].isfinite():
        raise FloatingPointError("Nonfinite V2.1 training objective")
    metrics["total"].backward()

    verify = verify_replay or attention == "efficient"
    with attention_context(attention):
        matches = local_replay(model.encoder, read, batches, saved, z.grad[part], microbatch, bf16, verify)
    if verify:
        if world_size > 1:
            dist.all_reduce(matches, op=dist.ReduceOp.MIN)
        if not matches.item():
            raise AssertionError("Encoder replay differed from cached latents")
    sync_gradients(model.encoder.parameters(), world_size)
    head_parameters = model.heads.parameters() if model.heads is not None else ()
    sync_gradients((*model.predictor.parameters(), *model.readers.parameters(), *head_parameters),
                   world_size, average=True)
    keys, values = zip(*metrics.items(), strict=True)
    return dict(zip(keys, torch.stack([value.detach() for value in values]).tolist(), strict=True))


class Trainer:
    def __init__(self, config, encoder, device, *, verify_replay=False, pack=None):
        self.config, self.device = config, device
        train = config["train"]
        self.attention = train["attention"]
        self.bf16 = train["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.verify_replay = verify_replay
        observation = None
        if "observation" in config:
            if pack is None:
                raise ValueError("Observation training requires a train pack")
            observation = ObservationLoss(config["observation"], pack, device)
        self.model = Model(encoder, config["model"]["latent_dim"], config["criterion"]["kind"],
                           observation=observation is not None,
                           horizon_embedding=config["model"].get("horizon_embedding", True)).to(device)
        sampling = config.get("sampling", {})
        self.objective = Objective(config["criterion"], replicas="replica_partners" in sampling,
                                   mining=sampling.get("replica_mining"), observation=observation,
                                   copies=sampling.get("copies", 1))
        self.optimizer, self.scheduler = make_optimizer(self.model, train)
        decay, exempt = self.optimizer.param_groups
        reader_ids = {id(p) for p in self.model.readers.parameters()}
        reader_decay = [p for p in decay["params"] if id(p) in reader_ids]
        decay["params"] = [p for p in decay["params"] if id(p) not in reader_ids]
        exempt["params"].extend(reader_decay)

    def step(self, packed, plan, update, microbatch, *, rank=0, world_size=1):
        started = perf_counter()
        timer = DataTimer(self.device)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        metrics = backward_batch(
            self.model, self.objective, packed, plan, microbatch, update=update, rank=rank, world_size=world_size,
            bf16=self.bf16, attention=self.attention, verify_replay=self.verify_replay, timer=timer,
        )
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config["train"]["clip"], error_if_nonfinite=True,
        )
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            allocated = torch.cuda.max_memory_allocated(self.device) / 2**20
            reserved = torch.cuda.max_memory_reserved(self.device) / 2**20
        else:
            allocated = reserved = 0.
        stats = torch.tensor([perf_counter() - started, timer.elapsed(), allocated, reserved],
                             dtype=torch.float64, device=self.device)
        if world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        elapsed, data, allocated, reserved = stats.tolist()
        if self.objective.observation is not None:
            metrics["observation_weight"] = self.objective.observation.weight_at(update)
        return {**metrics, "lam": self.objective.lambda_at(update), "grad_norm": norm.item(),
                "lr": lr, "seconds": elapsed, "data_seconds": data,
                "clips": len(plan.clips), "clips_per_second": len(plan.clips) / elapsed,
                "peak_gpu_allocated_mib": allocated, "peak_gpu_reserved_mib": reserved}

    def save(self, path, *, update, run_state, stats, manifest):
        atomic_torch_save({
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(), "update": update, "run_state": run_state,
            "stats": stats, "manifest": manifest, "config": self.config,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None},
        }, path)

    def load(self, path, *, manifest):
        state = torch.load(path, map_location="cpu", weights_only=False)
        saved_config = state["config"]
        # Existing checkpoints predate this validation-only setting.
        if "panel" not in saved_config["train"] and "panel" in self.config["train"]:
            saved_config = {**saved_config, "train": {**saved_config["train"], "panel": self.config["train"]["panel"]}}
        saved_sampling = saved_config.get("sampling", {})
        saved_mining = saved_sampling.get("replica_mining")
        current_mining = self.config.get("sampling", {}).get("replica_mining", {})
        if saved_mining is not None and "fallback" not in saved_mining and "fallback" in current_mining:
            # Round 1 implicitly kept the top neighbor for unmatched trajectories.
            saved_config = {**saved_config, "sampling": {
                **saved_sampling, "replica_mining": {**saved_mining, "fallback": "top1"},
            }}
        if state["manifest"] != manifest or saved_config != self.config:
            raise ValueError("Checkpoint configuration and pack identity must match to resume")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        if self.device.type == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"], self.device)
        return state


def profile_candidate(trainer, packed, rows, size, attention, world_size):
    """Time the same real clips across candidates and include optimizer-state headroom."""
    device, encoder = trainer.device, trainer.model.encoder
    batches = [rows[i:i + size] for i in range(0, len(rows), size)]
    read = packed.clips
    result = {"size": size, "attention": attention}
    failure = None
    seconds, headroom = 0., 1.
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device)
    # Before the first AdamW step there are no resident gradient moments.
    pending = sum(2 * p.numel() * p.element_size() for p in trainer.model.parameters()
                  if p not in trainer.optimizer.state)

    def trial(parts):
        with attention_context(attention):
            z = local_forward(encoder, read, parts, trainer.bf16, trainer.config["model"]["latent_dim"], device)
            return local_replay(encoder, read, parts, z, torch.ones_like(z), size, trainer.bf16, True)

    try:
        first = trial(batches[:1])
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        matches = trial(batches)
        torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        peak = torch.cuda.max_memory_reserved(device)
        # The step also concatenates encoder gradients for collective communication.
        reduction = sum(p.numel() * p.element_size() for p in encoder.parameters()) if world_size > 1 else 0
        headroom = (available - peak - pending - reduction) / total
        if not (first & matches).item():
            failure = "replay mismatch"
    except torch.cuda.OutOfMemoryError:
        failure = "out of memory"
    except RuntimeError as error:
        if attention != "efficient" or not any(word in str(error).lower() for word in
                                               ("kernel", "backend", "deterministic", "efficient_attention")):
            raise
        failure = str(error)
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    timings = torch.tensor([seconds, -headroom], dtype=torch.float64, device=device)
    clips = torch.tensor(len(rows), device=device)
    failures = [failure]
    if world_size > 1:
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        dist.all_reduce(clips, op=dist.ReduceOp.SUM)
        failures = [None] * world_size
        dist.all_gather_object(failures, failure)
    seconds, neg_headroom = timings.tolist()
    failure = next((failure for failure in failures if failure), None)
    return {**result, "seconds": seconds, "memory_headroom": -neg_headroom,
            "clips_per_second": clips.item() / seconds if seconds and failure is None else None,
            "failure": failure}


def profile_microbatch(trainer, packed, plan, configured, rank, world_size, *, compare_attention=False):
    local = plan.clips[rank_slice(len(plan.clips), rank, world_size)]
    max_rows = math.ceil(len(plan.clips) / world_size)
    if trainer.device.type == "cpu":
        if trainer.attention == "efficient":
            raise ValueError("Efficient attention requires CUDA")
        return (min(8, max_rows) if configured == "auto" else configured), []
    # Cap each trial to a fixed number of real clips per rank.
    rows = local[:128]
    candidates = sorted({min(size, max_rows) for size in (4, 8, 16, 32, 64, 128)}) if configured == "auto" else [configured]
    results = [profile_candidate(trainer, packed, rows, size, trainer.attention, world_size) for size in candidates]
    valid = [row for row in results if row["failure"] is None and row["memory_headroom"] >= 0.10]
    if not valid:
        raise RuntimeError(f"No replay-safe microbatch with at least 10% GPU memory headroom: {results}")
    chosen = min(valid, key=lambda row: row["seconds"])["size"]
    if compare_attention:
        other = "efficient" if trainer.attention == "math" else "math"
        results.append(profile_candidate(trainer, packed, rows, chosen, other, world_size))
    return chosen, results
