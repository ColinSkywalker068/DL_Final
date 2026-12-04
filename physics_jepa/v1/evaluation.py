"""Official probes on frozen V1 embeddings and observations."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from instructions import score

from .anchors import CATEGORIES, NAMES
from .data import FRAMES, Observations, sample_id, shifted
from .model import Encoder
from .preprocess import atomic_npz, official_anchor_rows, prepare, transform_anchors
from .training import ChannelNormalization


DEV_SPLITS = ("train", "val")


def save_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_embedding_archive(path, num_frames, splits):
    arrays = {"num_frames": np.asarray(num_frames, dtype=np.int64)}
    for split in score.SPLITS:
        row = splits[split]
        arrays[f"X_{split}"] = row["embeddings"].numpy()
        arrays[f"y_{split}"] = row["labels"].numpy()
        arrays[f"ids_{split}"] = np.asarray(row["ids"], dtype=str)
    atomic_npz(path, **arrays)


def probe_validation(features, labels):
    """Same float64 inputs, scalers, settings, selection and metric as score.py."""
    arrays = []
    for data in (features, labels):
        raw = {split: np.asarray(data[split], dtype=np.float64) for split in DEV_SPLITS}
        scaler = StandardScaler().fit(raw["train"])
        arrays.append({split: scaler.transform(raw[split]) for split in DEV_SPLITS})
    x, y = arrays
    ridge, linear = score.probe(lambda p: Ridge(alpha=p), score.PENALTIES, x, y, "val")
    neighbors, knn = score.probe(lambda k: KNeighborsRegressor(n_neighbors=k), score.NEIGHBOURS, x, y, "val")
    return {
        "linear": {"alpha": float(linear[0]), "zeta": float(linear[1]), "mse": float(linear.mean()), "penalty": ridge},
        "knn": {"alpha": float(knn[0]), "zeta": float(knn[1]), "mse": float(knn.mean()), "k": neighbors},
        "selection_mse": float((linear.mean() + knn.mean()) / 2),
    }


def row_labels(dataset):
    ids = [sample_id(row) for row in dataset.index]
    if len(set(ids)) != len(ids):
        raise ValueError("Non-unique official sample IDs")
    y = np.array([dataset.physical_params_idx[f] for f, _, _ in dataset.index], dtype=np.float64)
    return ids, y


def loader_kwargs(workers):
    return {"num_workers": workers, "multiprocessing_context": "spawn" if workers else None,
            "prefetch_factor": 1 if workers else None}


@torch.inference_mode()
def extract(encoder, dataset, normalize, device, batch_size, workers, bf16, *, shift_samples=0, stopped=None):
    encoder.eval()
    ids, labels = row_labels(dataset)
    loader = DataLoader(dataset, batch_size=batch_size, generator=torch.Generator().manual_seed(0),
                        **loader_kwargs(workers))
    rng = np.random.default_rng(78)
    candidates = np.sort(rng.choice(len(dataset), min(shift_samples, len(dataset)), replace=False))
    results = []
    shift_errors = []
    seen = 0
    for batch in loader:
        if stopped and stopped():
            raise InterruptedError("Checkpointed before validation")
        context = batch["context"].to(device)
        with torch.autocast(device.type, enabled=bf16, dtype=torch.bfloat16):
            z = encoder(normalize(context)).float()
            local = [int(i - seen) for i in candidates if seen <= i < seen + len(z)]
            if local:
                translated = torch.stack([
                    shifted(context[i], tuple(rng.integers(0, context.shape[-1], 2).tolist()))
                    for i in local
                ])
                shifted_z = encoder(normalize(translated)).float()
                shift_errors.extend((z[local] - shifted_z).square().mean(1).cpu().tolist())
        if not torch.equal(batch["physical_params"], torch.tensor(labels[seen:seen + len(z)], dtype=torch.float32)):
            raise ValueError("Embedding rows and labels are misaligned")
        seen += len(z)
        results.append(z.cpu())
    features = torch.cat(results)
    if seen != len(ids) or not features.isfinite().all():
        raise ValueError("Incomplete or nonfinite encoder features")
    payload = {"embeddings": features, "labels": torch.from_numpy(labels), "ids": ids}
    return payload, float(np.mean(shift_errors)) if shift_errors else None


def validate_encoder(encoder, datasets, normalize, device, cfg, bf16, stopped=None):
    splits = {}
    for split in DEV_SPLITS:
        splits[split], shift = extract(
            encoder, datasets[split], normalize, device, cfg["eval_batch"], cfg["workers"], bf16,
            shift_samples=cfg["shift_samples"] if split == "val" else 0, stopped=stopped,
        )
    report = probe_validation(
        {s: splits[s]["embeddings"] for s in splits}, {s: splits[s]["labels"] for s in splits},
    )
    report["held_out_shift_mse"] = shift
    return report


def anchor_validation(root, cache_dir, cfg, report_path, *, compare_generic=False):
    datasets = {s: Observations(root, s, labels=True) for s in DEV_SPLITS}
    labels = {s: row_labels(ds)[1] for s, ds in datasets.items()}
    config = {**cfg["anchors"], "bank": "physics"}
    tables = {
        s: prepare(ds, cache_dir, config, cfg["train"]["preprocess_workers"], with_channels=s == "train")[0]
        for s, ds in datasets.items()
    }
    arrays = {s: official_anchor_rows(ds, tables[s]) for s, ds in datasets.items()}
    distributions = {}
    for s, x in arrays.items():
        quantiles = np.quantile(x, [0, .01, .5, .99, 1], axis=0).T
        distributions[s] = {
            name: {
                "mean": float(x[:, i].mean()), "std": float(x[:, i].std()),
                "quantiles_0_1_50_99_100": quantiles[i].tolist(),
                "median_to_extreme_std": float(np.max(np.abs(x[:, i] - quantiles[i, 2])) / max(x[:, i].std(), 1e-20)),
            } for i, name in enumerate(NAMES)
        }
    features = {s: transform_anchors(x, config["transform"]) for s, x in arrays.items()}
    results = {
        key: probe_validation({s: x[:, span] for s, x in features.items()}, labels)
        for key, span in {"physics12": slice(None), **CATEGORIES}.items()
    }
    if compare_generic:
        generic = {**config, "bank": "generic143"}
        baseline = {
            s: official_anchor_rows(ds, prepare(ds, cache_dir, generic, cfg["train"]["preprocess_workers"])[0])
            for s, ds in datasets.items()
        }
        results["generic143"] = probe_validation(baseline, labels)
    report = {
        "windows": {s: len(ds) for s, ds in datasets.items()}, "preprocessing": config,
        "distribution": distributions, "results": results,
        "generic143_status": "evaluated" if compare_generic else "original extractor required",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    save_report(report_path, report)
    print("| Bank | Ridge α | Ridge ζ | kNN α | kNN ζ |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, row in results.items():
        print(f"| {name} | {row['linear']['alpha']:.5f} | {row['linear']['zeta']:.5f} | "
              f"{row['knn']['alpha']:.5f} | {row['knn']['zeta']:.5f} |")


def evaluate_saved(root, checkpoint, device, output, *, final=False, frame_cache=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved["config"]
    encoder = Encoder(**cfg["model"]).to(device)
    encoder.load_state_dict(saved["encoder"])
    encoder.requires_grad_(False).eval()
    normalize = ChannelNormalization(saved["stats"], device)
    train = cfg["train"]
    bf16 = train["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if final:
        if output.exists():
            raise FileExistsError(output)
        datasets = {s: Observations(root, s, labels=True, frame_cache=None if s == "test" else frame_cache)
                    for s in score.SPLITS}
        splits = {s: extract(encoder, ds, normalize, device, train["eval_batch"], train["workers"], bf16)[0]
                  for s, ds in datasets.items()}
        output.parent.mkdir(parents=True, exist_ok=True)
        write_embedding_archive(output, FRAMES, splits)
    else:
        datasets = {s: Observations(root, s, labels=True, frame_cache=frame_cache) for s in DEV_SPLITS}
        report = validate_encoder(encoder, datasets, normalize, device, train, bf16)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_report(output, report)
        print(json.dumps(report, indent=2))
