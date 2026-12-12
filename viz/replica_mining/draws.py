"""Replay all batches that used the saved update-3000 partner table."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from physics_jepa.v2_1.d4 import D4Sampler
from physics_jepa.v2_1.data import Pack
from physics_jepa.v2_1.replicas import load_replica_partners


def logged_batches(path, refresh_update):
    refresh = None
    batches = []
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["event"] == "replica_refresh":
                if refresh is not None:
                    break
                if row["update"] == refresh_update:
                    refresh = row
            if refresh is not None and row["event"] == "train":
                batches.append(row)
    if not batches or [r["update"] for r in batches] != list(
        range(refresh_update + 1, batches[-1]["update"] + 1)
    ):
        raise ValueError("Training log lacks a contiguous run after the replica refresh")
    return refresh, batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("training_log", type=Path)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    pack = Pack(args.pack)
    run = json.loads((args.data / "run.json").read_text())
    if pack.identity != run["pack_identity"]:
        raise ValueError("Pack differs from the training run")
    cfg = run["config"]
    sampling, augmentation = cfg["sampling"], cfg["augmentation"]
    if augmentation["group"] != "d4" or sampling.get("replica_jitter", 0) != 0:
        raise ValueError("This replay expects D4 and zero partner start jitter")
    table_path = args.data / "partners_u3000.json"
    table, digest = load_replica_partners(table_path, pack)
    refresh_update = json.loads(table_path.read_text())["meta"]["update"]
    refresh, batches = logged_batches(args.training_log, refresh_update)
    if refresh_update < sampling["replica_mining"]["start"]:
        raise ValueError("The refresh predates activation of partner sampling")

    shape = pack.meta["splits"]["train"]["shape"]
    batch = cfg["train"]["batch_size"]
    sampler = D4Sampler(
        shape[0], batch, cfg["seed"], shape[-1],
        min_traj_gap=sampling.get("min_traj_gap", 0), min_start=sampling.get("min_start", 0),
        replica_partners=table, replica_jitter=sampling.get("replica_jitter", 0),
        early=sampling.get("early"), copies=sampling.get("copies", 1),
        **{key: augmentation[key] for key in ("d4_start", "d4_prob") if key in augmentation},
    )
    probabilities = np.stack([table.probabilities(i) for i in range(shape[0])])
    rank_counts = np.zeros(probabilities.shape[1], dtype=np.int64)
    queries = np.zeros(shape[0], dtype=np.int64)
    fields = (
        "update", "plan_update", "batch_position", "query_trajectory", "start", "sampled_partner",
        "partner_rank", "partner_probability", "partner_start",
        "copy0_anchor_dx", "copy0_anchor_dy", "copy0_anchor_d4",
        "copy0_partner_dx", "copy0_partner_dy", "copy0_partner_d4",
    )
    with (args.data / "draws.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for logged in batches:
            # run.py increments the update counter after trainer.step and before logging.
            update = logged["update"]
            plan = sampler.plan(update - 1)
            blocks = plan.clips.reshape(sampler.copies, 6, batch, 5)
            if (plan.group_counts() != logged["d4_counts"]
                    or len(plan.clips) != logged["clips"]
                    or len(plan.clips) // batch != logged["clip_blocks"]):
                raise ValueError(f"Plan aggregates disagree at logged update {update}")
            anchors, partners = blocks[0, 0], blocks[0, 5]
            np.testing.assert_array_equal(blocks[:, 0, :, 1], blocks[:, 5, :, 1])
            np.testing.assert_array_equal(blocks[0, :, :, :2], blocks[1, :, :, :2])
            for position, (anchor, partner) in enumerate(zip(anchors, partners, strict=True)):
                query, start, dx, dy, d4 = anchor.tolist()
                other, partner_start, partner_dx, partner_dy, partner_d4 = partner.tolist()
                rank = table.neighbors[query].index(other)
                writer.writerow((
                    update, update - 1, position, query, start, other, rank + 1,
                    probabilities[query, rank], partner_start,
                    dx, dy, d4, partner_dx, partner_dy, partner_d4,
                ))
                rank_counts[rank] += 1
                queries[query] += 1

    np.testing.assert_allclose(
        table.mean_entropy(), refresh["mean_partner_entropy"], rtol=0, atol=1e-12,
    )
    expected = queries @ probabilities
    marginal_sd = np.sqrt(queries @ (probabilities * (1 - probabilities)))
    z = (rank_counts - expected) / marginal_sd
    n = int(rank_counts.sum())
    report = {
        "refresh_update": refresh_update, "refresh_source": refresh["source"], "table_sha256": digest,
        "first_logged_update": batches[0]["update"], "last_logged_update": batches[-1]["update"],
        "first_plan_update": batches[0]["update"] - 1, "last_plan_update": batches[-1]["update"] - 1,
        "batches": len(batches), "draws": n,
        "matched_logged_d4_counts_and_clip_counts": len(batches),
        "first_batch_d4_counts": batches[0]["d4_counts"],
        "logged_mean_partner_entropy": refresh["mean_partner_entropy"],
        "plan_hash_fields": sorted({key for row in batches for key in row if "hash" in key or "plan" in key}),
        "rank_counts": rank_counts.tolist(), "rank_frequencies": (rank_counts / n).tolist(),
        "expected_counts_given_queries": expected.tolist(),
        "expected_frequencies_given_queries": (expected / n).tolist(),
        "rank_count_z_scores": z.tolist(),
        "rank_count_marginal_two_sided_normal_p": [math.erfc(abs(value) / math.sqrt(2)) for value in z],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
