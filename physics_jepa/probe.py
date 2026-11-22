"""Frozen Active Matter regression probes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import KNeighborsRegressor
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

from .data import get_dataset
from .utils.model_utils import ConvEncoder, CosineLRScheduler
from .utils.train_utils import atomic_torch_save

PARAMETERS = ("alpha", "zeta")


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


@torch.inference_mode()
def extract_embeddings(cfg, split, encoder, device):
    dataset = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split=split, include_labels=True,
        context_only=True, resolution=cfg.dataset.resolution, offset=cfg.dataset.offset,
    )
    limit = cfg.ft.get("max_windows")
    indices = torch.arange(len(dataset))
    if limit is not None and limit < len(dataset):
        generator = torch.Generator().manual_seed(cfg.seed)
        indices = torch.randperm(len(dataset), generator=generator)[:limit].sort().values
        dataset = Subset(dataset, indices.tolist())

    workers = cfg.ft.embedding_workers
    loader = DataLoader(
        dataset, batch_size=cfg.ft.embedding_batch_size, num_workers=workers,
        prefetch_factor=cfg.train.prefetch_factor if workers else None,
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
    return {"embeddings": embeddings, "labels": targets, "indices": indices}


def evaluate_checkpoint(cfg, checkpoint, output_dir, device):
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    result_path = output_dir / "validation_mse.json"
    if result_path.exists():
        results = json.loads(result_path.read_text())
        if results["encoder_sha256"] != digest:
            raise ValueError(f"Encoder changed for existing probe results in {output_dir}")
        print(json.dumps(results, indent=2), flush=True)
        return results

    encoder = ConvEncoder(
        in_chans=cfg.dataset.num_chans, dims=cfg.model.dims,
        num_res_blocks=cfg.model.num_res_blocks, num_frames=cfg.dataset.num_frames,
    )
    encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    encoder.requires_grad_(False).eval().to(device)

    splits = {}
    for split in ("train", "val"):
        embedding_path = output_dir / f"{split}_embeddings.pth"
        saved = torch.load(embedding_path, map_location="cpu", weights_only=True) if embedding_path.exists() else None
        if saved is None or saved["encoder_sha256"] != digest:
            saved = extract_embeddings(cfg, split, encoder, device)
            saved["encoder_sha256"] = digest
            atomic_torch_save(saved, embedding_path)
        # Leave inference mode before fitting the linear layer.
        splits[split] = (saved["embeddings"].clone(), saved["labels"].clone(), saved["indices"])

    train_x, train_y, _ = splits["train"]
    val_x, val_y, val_indices = splits["val"]
    head, scores, predictions = fit_probes(train_x, train_y, val_x, val_y, cfg.ft, cfg.seed)
    atomic_torch_save(head.state_dict(), output_dir / "linear_head.pth")
    np.savez(
        output_dir / "validation_predictions.npz", indices=val_indices.numpy(), parameters=PARAMETERS,
        **{name: values.numpy() for name, values in predictions.items()},
    )
    results = {
        "variant": cfg.variant,
        "seed": cfg.seed,
        "encoder_checkpoint": str(checkpoint),
        "encoder_sha256": digest,
        "train_windows": len(train_y),
        "validation_windows": len(val_y),
        "pooling": "spatial_mean",
        "knn_distance": "euclidean",
        "knn_weights": "uniform",
        "knn_k": cfg.ft.knn_k,
        **scores,
    }
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2) + "\n")
    temporary.replace(result_path)
    print(json.dumps(results, indent=2), flush=True)
    return results
