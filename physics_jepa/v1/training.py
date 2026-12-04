"""Replay a full latent batch through one shared encoder."""

from itertools import islice
import math
import random

import numpy as np
import torch

from physics_jepa.utils.train_utils import atomic_torch_save

from .data import shifted


class ChannelNormalization:
    def __init__(self, stats, device):
        self.mean = stats["channel_mean"].to(device)[None, :, None, None, None]
        self.scale = stats["channel_scale"].to(device)[None, :, None, None, None]

    def __call__(self, x):
        return (x.float() - self.mean) / self.scale


def encoder_microbatches(rows, size):
    entries = ((clip, shift) for clips, _, shifts in rows for clip in clips.values() for shift in shifts)
    while inputs := tuple(islice(entries, size)):
        yield inputs


def backward_batch(model, objective, rows, normalize, device, microbatch, bf16, *, update=0,
                   cache=True, diagnose=False, verify_replay=False):
    """Differentiate heads once and replay each encoder microbatch with its exact latent VJP."""
    microbatches = list(encoder_microbatches(rows, microbatch))

    def encode(inputs):
        batch = torch.stack([shifted(clip, shift) for clip, shift in inputs]).to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=bf16, dtype=torch.bfloat16):
            return model.encoder(normalize(batch)).float()

    if cache:
        with torch.no_grad():
            features = [encode(inputs) for inputs in microbatches]
        z = torch.cat(features).requires_grad_()
    else:
        z = torch.cat([encode(inputs) for inputs in microbatches])

    metrics, branches = objective(model, z, rows, update)
    if not torch.isfinite(metrics["total"]):
        raise FloatingPointError("Nonfinite V1 training objective")
    if diagnose:
        # Gradients on the entire shared latent batch, padded with zeros for unused branches.
        gradients = []
        for key in ("semantic", "geometry"):
            g = torch.autograd.grad(metrics[key], z, retain_graph=True)[0] if metrics[key].requires_grad else torch.zeros_like(z)
            gradients.append(g.flatten())
        sem, geo = gradients
        metrics["grad/semantic"] = sem.norm()
        metrics["grad/geometry"] = geo.norm()
        metrics["grad/geometry_to_semantic"] = geo.norm() / sem.norm().clamp_min(1e-12)
        metrics["grad/cosine"] = torch.nn.functional.cosine_similarity(sem, geo, dim=0)

    metrics["total"].backward()
    if cache:
        for inputs, saved, gradient in zip(microbatches, features, z.grad.split(microbatch), strict=True):
            replay = encode(inputs)
            if verify_replay:
                torch.testing.assert_close(replay.detach(), saved, rtol=0, atol=0)
            replay.backward(gradient)
    return {key: value.detach().item() for key, value in metrics.items()}, [branch.detach() for branch in branches]


def make_optimizer(model, config):
    decay, exempt = [], []
    for name, parameter in model.named_parameters():
        (exempt if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": exempt, "weight_decay": 0.}],
        lr=config["lr"], betas=tuple(config["betas"]), weight_decay=config["weight_decay"],
    )
    warmup, updates = config["warmup"], config["updates"]
    min_ratio = config["min_lr"] / config["lr"]

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, updates - 1 - warmup))
        return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def save_checkpoint(path, model, optimizer, scheduler, *, update, best, seed, config, stats, manifest, wandb_id):
    atomic_torch_save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "update": update, "best": best, "seed": seed, "config": config, "stats": stats,
        "manifest": manifest, "sampler": {"seed": seed, "next_update": update}, "wandb_id": wandb_id,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, *, seed, config, manifest):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["seed"] != seed or state["config"] != config or state["manifest"] != manifest:
        raise ValueError("Checkpoint seed, configuration and training data manifest must match to resume")
    if state["sampler"] != {"seed": seed, "next_update": state["update"]}:
        raise ValueError("Inconsistent checkpoint sampler state")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if state["rng"]["cuda"]:
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    return state
