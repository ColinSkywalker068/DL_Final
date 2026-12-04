"""Shared V1 defaults and small ablation overlays."""

import math
from pathlib import Path

from omegaconf import OmegaConf


CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "v1"


def read_config(variant, overrides=()):
    base = OmegaConf.load(CONFIG_DIR / "default.yaml")
    OmegaConf.set_struct(base, True)
    overlay = OmegaConf.load(CONFIG_DIR / f"{variant}.yaml")
    cfg = OmegaConf.to_container(
        OmegaConf.merge(base, overlay, OmegaConf.from_dotlist(list(overrides))), resolve=True,
    )
    if cfg["model"]["latent_dim"] not in (32, 64, 128, 256):
        raise ValueError("Expected latent_dim in {32, 64, 128, 256}")
    if cfg["regularizer"]["kind"] not in ("none", "vicreg", "sigreg", "v1") or cfg["regularizer"]["threshold"] <= 0:
        raise ValueError("Invalid regularizer or diversity threshold")
    if cfg["anchors"]["bank"] not in ("none", "physics", "generic143"):
        raise ValueError("Invalid anchor bank")
    if cfg["loss"]["immediate"] <= 0 or cfg["loss"]["longer"] < 0:
        raise ValueError("Invalid horizon weights")
    if cfg["shifted_views"] not in (1, 2):
        raise ValueError("Expected one or two shifted views")
    if cfg["loss"]["shift"] and (not cfg["augmentation"] or cfg["shifted_views"] == 1):
        raise ValueError("Shift consistency requires two augmented views")
    train = cfg["train"]
    budgets = [train[key] for key in ("updates", "epochs") if train[key] is not None]
    if len(budgets) != 1 or not isinstance(budgets[0], int) or budgets[0] < 1:
        raise ValueError("Set exactly one positive training budget in updates or epochs")
    if min(train[key] for key in ("microbatch", "read_batch", "checkpoint_every",
                                 "diagnostic_every", "eval_batch", "preprocess_workers")) < 1:
        raise ValueError("Invalid training batch size or interval")
    return cfg


def optimizer_updates(train, context_windows):
    """Convert an epoch-equivalent budget to complete statistical batches."""
    if train["epochs"] is None:
        return train["updates"]
    return math.ceil(train["epochs"] * context_windows / train["batch_size"])
