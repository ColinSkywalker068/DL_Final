"""Export and score frozen Active Matter representations."""

import hashlib
import json
import os
import runpy
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsRegressor
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

from instructions.score import MAX_DIM, SPLITS

from .data import get_dataset
from .utils.model_utils import ConvEncoder, CosineLRScheduler
from .utils.train_utils import atomic_torch_save

PARAMETERS = ("alpha", "zeta")
SCORER = Path("instructions/score.py")
SCORER_PATH = Path(__file__).resolve().parents[1] / SCORER
POOLING = "spatial_mean"


def fit_probes(train_x, train_y, val_x, val_y, protocol, seed):
    """Fit both probes on the same embeddings and the same train-normalized labels."""
    mean = train_y.mean(dim=0)
    std = train_y.std(dim=0, correction=0)
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Each training parameter must have finite, nonzero variance")
    if protocol.knn_k > len(train_x):
        raise ValueError("kNN requires at least k training embeddings")
    train_z = (train_y - mean) / std
    val_z = (val_y - mean) / std

    torch.manual_seed(seed)
    head = nn.Linear(train_x.shape[1], len(PARAMETERS))
    loader = DataLoader(
        TensorDataset(train_x, train_z), batch_size=protocol.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=protocol.lr, weight_decay=protocol.get("weight_decay", 0.0))
    scheduler = None
    if protocol.get("lr_scheduler") == "cosine":
        min_lr = protocol.get("min_lr", 0.0)
        scheduler = CosineLRScheduler(
            optimizer, base_value=protocol.lr, final_value=min_lr,
            steps=protocol.num_epochs * len(loader),
            warmup_steps=protocol.get("lr_scheduler_warmup_epochs", 0) * len(loader),
            start_warmup_value=min_lr,
        )
    for _ in range(protocol.num_epochs):
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(head(features), labels).backward()
            if scheduler is not None:
                scheduler.step()
            optimizer.step()

    head.eval()
    with torch.no_grad():
        linear_pred = head(val_x)
    knn = KNeighborsRegressor(n_neighbors=protocol.knn_k, algorithm="brute", metric="euclidean", weights="uniform")
    knn.fit(train_x.numpy(), train_z.numpy())
    knn_pred = torch.from_numpy(knn.predict(val_x.numpy())).to(val_z.dtype)

    results = {
        "label_mean": dict(zip(PARAMETERS, mean.tolist(), strict=True)),
        "label_std": dict(zip(PARAMETERS, std.tolist(), strict=True)),
    }
    for name, prediction in (("linear", linear_pred), ("knn", knn_pred)):
        mse = (prediction - val_z).square().mean(dim=0)
        if not torch.isfinite(mse).all():
            raise FloatingPointError(f"{name} produced non-finite validation MSE")
        results[name] = dict(zip(PARAMETERS, mse.tolist(), strict=True))
        results[name]["aggregate"] = mse.mean().item()
    return head, results, {"target": val_z, "linear": linear_pred, "knn": knn_pred}


def window_indices(count, limit, seed):
    if limit is None or limit >= count:
        return torch.arange(count)
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(count, generator=generator)[:limit].sort().values


@torch.inference_mode()
def extract_embeddings(cfg, split, encoder, device, *, max_windows=None):
    dataset = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split=split, include_labels=True,
        context_only=True, resolution=cfg.dataset.resolution, offset=cfg.dataset.offset,
    )
    indices = window_indices(len(dataset), max_windows, cfg.seed)
    rows = indices.tolist()
    ids = [f"{file}:{row}:{start}" for file, row, start in (dataset.index[i] for i in rows)]
    if len(rows) < len(dataset):
        dataset = Subset(dataset, rows)

    workers = cfg.ft.embedding_workers
    loader = DataLoader(
        dataset, batch_size=cfg.ft.embedding_batch_size, shuffle=False, drop_last=False,
        num_workers=workers, prefetch_factor=cfg.train.prefetch_factor if workers else None,
        pin_memory=device.type == "cuda",
    )
    features, labels = [], []
    for batch in tqdm(loader, desc=f"Encoding {split}", mininterval=10):
        latent = encoder(batch["context"].to(device, non_blocking=True))
        features.append(latent.float().mean(dim=tuple(range(2, latent.ndim))).cpu())
        labels.append(batch["physical_params"])
    embeddings, targets = torch.cat(features), torch.cat(labels)
    if not torch.isfinite(embeddings).all() or not torch.isfinite(targets).all():
        raise FloatingPointError(f"Non-finite embeddings or labels in {split}")
    return {"embeddings": embeddings, "labels": targets, "indices": indices, "ids": ids}


def write_embedding_archive(path, num_frames, splits):
    """Write row-aligned arrays in the official scorer's archive format."""
    path = Path(path)
    payload = {"num_frames": np.array(num_frames, dtype=np.int64)}
    width = None
    for split in SPLITS:
        saved = splits[split]
        features = saved["embeddings"].numpy()
        labels = saved["labels"].numpy()
        ids = np.asarray(saved["ids"], dtype=np.str_)
        if features.ndim != 2 or not 1 <= features.shape[1] <= MAX_DIM:
            raise ValueError(f"X_{split} must have shape (N, d) for 1 <= d <= {MAX_DIM}, got {features.shape}")
        if width is None:
            width = features.shape[1]
        if features.shape[1] != width:
            raise ValueError(f"X_{split} must have the same feature width as X_train ({width})")
        if ids.shape != (len(features),) or labels.shape != (len(features), len(PARAMETERS)):
            raise ValueError(f"Features, labels, and IDs have incompatible shapes in {split}")
        payload[f"X_{split}"] = features
        payload[f"y_{split}"] = labels
        payload[f"ids_{split}"] = ids
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **payload)
    temporary.replace(path)


def score_validation(path, data_root):
    # A fresh scorer namespace keeps its reference cache local to this dataset.
    score = runpy.run_path(str(SCORER_PATH))["score"]
    (frames, width), (ridge_alpha, linear), (k, knn) = score(path, data_root, split="val")
    results = {"num_frames": frames, "feature_dim": width}
    for name, values, settings in (("linear", linear, {"ridge_alpha": ridge_alpha}), ("knn", knn, {"k": k})):
        results[name] = dict(zip(PARAMETERS, values.tolist(), strict=True))
        results[name].update(aggregate=float(values.mean()), **settings)
    return results


def save_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_diagnostics(cfg, output_dir, splits, metadata):
    result_path = output_dir / "diagnostic_mse.json"
    head_path = output_dir / "linear_head.pth"
    prediction_path = output_dir / "validation_predictions.npz"
    if head_path.is_file() and prediction_path.is_file() and result_path.is_file():
        existing = json.loads(result_path.read_text())
        if existing["encoder_sha256"] == metadata["encoder_sha256"]:
            return existing

    samples = {}
    for split in ("train", "val"):
        saved = splits[split]
        take = window_indices(len(saved["indices"]), cfg.ft.get("max_windows"), cfg.seed)
        samples[split] = (
            saved["embeddings"][take].clone(), saved["labels"][take].clone(), saved["indices"][take],
        )

    train_x, train_y, _ = samples["train"]
    val_x, val_y, val_indices = samples["val"]
    head, scores, predictions = fit_probes(train_x, train_y, val_x, val_y, cfg.ft, cfg.seed)
    atomic_torch_save(head.state_dict(), head_path)
    temporary = prediction_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle, indices=val_indices.numpy(), parameters=PARAMETERS,
            **{name: values.numpy() for name, values in predictions.items()},
        )
    temporary.replace(prediction_path)
    diagnostics = {
        **metadata, "train_windows": len(train_y), "validation_windows": len(val_y),
        "knn_distance": "euclidean", "knn_weights": "uniform", "knn_k": cfg.ft.knn_k, **scores,
    }
    save_report(result_path, diagnostics)
    return diagnostics


def evaluate_checkpoint(cfg, checkpoint, output_dir, device, *, diagnostic_only=False):
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    if diagnostic_only:
        output_dir /= "diagnostics_only"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ["THE_WELL_DATA_DIR"]).resolve() / cfg.dataset.name
    metadata = {
        "variant": cfg.variant, "seed": cfg.seed, "pooling": POOLING,
        "encoder_checkpoint": str(checkpoint),
        "encoder_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    limit = cfg.ft.get("max_windows") if diagnostic_only else None
    embedding_source = {
        "encoder_sha256": metadata["encoder_sha256"], "pooling": POOLING,
        "data_root": str(data_root), "window_limit": limit, "sampling_seed": cfg.seed if limit else None,
        "dataset": OmegaConf.to_container(cfg.dataset, resolve=True),
    }
    archive_path = output_dir / "frozen_embeddings.npz"
    result_path = output_dir / ("diagnostic_mse.json" if diagnostic_only else "validation_mse.json")
    previous = json.loads(result_path.read_text()) if result_path.exists() else None
    scorer_sha = hashlib.sha256(SCORER_PATH.read_bytes()).hexdigest()
    if previous and previous["encoder_sha256"] != metadata["encoder_sha256"]:
        raise ValueError(f"Encoder changed for existing probe results in {output_dir}")
    diagnostic_path = output_dir / "diagnostic_mse.json"
    diagnostic_artifacts = (output_dir / "linear_head.pth", output_dir / "validation_predictions.npz")
    diagnostic_artifacts_exist = all(path.is_file() for path in diagnostic_artifacts)
    if (
        not diagnostic_only and previous and "scorer" not in previous
        and diagnostic_artifacts_exist and not diagnostic_path.exists()
    ):
        save_report(diagnostic_path, previous)

    archive_current = (
        not diagnostic_only and previous and archive_path.is_file()
        and previous.get("embedding_source") == embedding_source
        and previous.get("scorer_sha256") == scorer_sha
        and previous.get("archive_sha256") == hashlib.sha256(archive_path.read_bytes()).hexdigest()
    )
    if archive_current and diagnostic_path.is_file() and diagnostic_artifacts_exist:
        print("Official Stage 2 validation", json.dumps(previous, indent=2), flush=True)
        return previous

    encoder = ConvEncoder(
        in_chans=cfg.dataset.num_chans, dims=cfg.model.dims,
        num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames,
    )
    encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    encoder.requires_grad_(False).eval().to(device)

    splits = {}
    for split in (("train", "val") if diagnostic_only else SPLITS):
        embedding_path = output_dir / f"{split}_embeddings.pth"
        saved = torch.load(embedding_path, map_location="cpu", weights_only=True) if embedding_path.exists() else None
        if saved is None or saved.get("embedding_source") != embedding_source:
            saved = extract_embeddings(cfg, split, encoder, device, max_windows=limit)
            saved["embedding_source"] = embedding_source
            atomic_torch_save(saved, embedding_path)
        splits[split] = saved

    if diagnostic_only:
        diagnostics = save_diagnostics(cfg, output_dir, splits, metadata)
        print("Stage 2 diagnostics", json.dumps(diagnostics, indent=2), flush=True)
        return diagnostics

    results = previous
    if not archive_current:
        write_embedding_archive(archive_path, cfg.dataset.num_frames, splits)
        results = {
            **metadata, "scorer": str(SCORER), "scorer_sha256": scorer_sha,
            "archive": str(archive_path), "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            "embedding_source": embedding_source,
            "train_windows": len(splits["train"]["ids"]),
            "validation_windows": len(splits["val"]["ids"]),
            "test_windows": len(splits["test"]["ids"]),
            **score_validation(archive_path, data_root),
        }
        save_report(result_path, results)
    print("Official Stage 2 validation", json.dumps(results, indent=2), flush=True)
    try:
        diagnostics = save_diagnostics(cfg, output_dir, splits, metadata)
    except (ValueError, FloatingPointError) as error:
        print(f"Stage 2 diagnostics unavailable: {error}", flush=True)
    else:
        print("Stage 2 diagnostics", json.dumps(diagnostics, indent=2), flush=True)
    return results
