"""Verify the course Active Matter training and experiment logging setup."""

import argparse
from functools import partial
import os
from pathlib import Path
import time
from uuid import uuid4

import torch
import wandb


def checked_loss(loss_fn, prediction, target):
    if prediction.shape != target.shape:
        raise RuntimeError(f"Embedding shape mismatch: {prediction.shape} vs {target.shape}")
    if not (torch.isfinite(prediction).all() & torch.isfinite(target).all()):
        raise RuntimeError("JEPA produced non-finite embeddings")
    losses = loss_fn(prediction, target)
    if "loss" not in losses:
        raise RuntimeError("JEPA did not return a total loss")
    for name, value in losses.items():
        if value.ndim != 0 or not torch.isfinite(value):
            raise RuntimeError(f"JEPA metric {name!r} is not a finite scalar")
    return losses


def verify_gradients(module, name):
    parameters = [param for param in module.parameters() if param.requires_grad]
    if not parameters or any(param.grad is None for param in parameters):
        raise RuntimeError(f"The {name} is missing gradients")
    if not torch.stack([torch.isfinite(param.grad).all() for param in parameters]).all():
        raise RuntimeError(f"The {name} has non-finite gradients")
    has_gradient = torch.stack([param.grad.ne(0).any() for param in parameters]).tolist()
    for param, nonzero in zip(parameters, has_gradient):
        if nonzero:
            return param
    raise RuntimeError(f"The {name} has only zero gradients")


def load_sample(cfg, split, device):
    from .data import get_dataset

    dataset = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split=split,
        resolution=cfg.dataset.resolution, offset=cfg.dataset.offset,
    )
    expected_shape = (
        cfg.dataset.num_chans, cfg.dataset.num_frames,
        cfg.dataset.resolution, cfg.dataset.resolution,
    )
    sample = dataset[0]
    batch = {}
    for key in ("context", "target"):
        tensor = sample[key]
        if tensor.shape != expected_shape or tensor.dtype != torch.float32:
            raise RuntimeError(f"Unexpected {split} {key} shape or dtype: {tensor.shape}, {tensor.dtype}")
        if not torch.isfinite(tensor).all() or tensor.min() == tensor.max():
            raise RuntimeError(f"The {split} {key} contains non-finite or constant data")
        batch[key] = tensor.unsqueeze(0).to(device)
        if batch[key].device != device:
            raise RuntimeError(f"The {split} {key} did not reach {device}")
    return batch


def check_dataset_shards(dataset_root):
    for split, expected in (("train", 45), ("valid", 16), ("test", 21)):
        directory = dataset_root / "data" / split
        actual = sum(1 for path in directory.glob("*.hdf5") if path.is_file())
        if actual != expected:
            raise RuntimeError(f"Expected {expected} {split} shards in {directory}, found {actual}")


def run_jepa_smoke(device_type):
    import torchvision

    from .model import get_model_and_loss_cnn
    from .train_jepa import JepaTrainer
    from .utils.hydra import compose

    device = torch.device(device_type)
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, CUDA build {torch.version.cuda}")
    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot initialize CUDA in this GPU job")
        device = torch.device("cuda", torch.cuda.current_device())
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    else:
        torch.set_num_threads(2)
    torch.manual_seed(1)

    cfg = compose("configs/train_activematter_fall26.yaml")
    well_dir = os.environ.get("THE_WELL_DATA_DIR")
    if not well_dir:
        raise RuntimeError("THE_WELL_DATA_DIR is unset")
    check_dataset_shards(Path(well_dir) / cfg.dataset.name)
    train_batch = load_sample(cfg, "train", device)
    val_batch = load_sample(cfg, "val", device)

    encoder, predictor, loss_fn = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans, sim_coeff=cfg.train.sim_coeff,
        std_coeff=cfg.train.std_coeff, cov_coeff=cfg.train.cov_coeff,
    )
    components = (encoder.to(device), predictor.to(device))
    optimizer = torch.optim.AdamW(
        [param for model in components for param in model.parameters()],
        lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, betas=(0.9, 0.95),
    )
    verify_loss = partial(checked_loss, loss_fn)
    prediction, losses = JepaTrainer.pred_fn(None, train_batch, components, verify_loss)
    if prediction.device != device:
        raise RuntimeError(f"JEPA prediction did not run on {device}")
    losses["loss"].backward()
    parameters = [verify_gradients(model, name) for model, name in zip(components, ("encoder", "predictor"))]
    before = [param.detach().clone() for param in parameters]
    optimizer.step()
    for param, previous in zip(parameters, before):
        if not torch.isfinite(param).all() or torch.equal(param, previous):
            raise RuntimeError("AdamW did not produce a finite parameter update in both models")

    for model in components:
        model.eval()
    with torch.no_grad():
        JepaTrainer.pred_fn(None, val_batch, components, verify_loss)
    if device_type == "cuda":
        torch.cuda.synchronize(device)
    print(f"JEPA forward, backward, optimizer update and validation passed on {device}")


def wait_for_wandb_metrics(api, run_path, metrics, timeout=60):
    def matches(values):
        return all(values.get(key) == value for key, value in metrics.items())

    deadline = time.monotonic() + timeout
    delay = 1
    last_error = None
    while True:
        api.flush()
        try:
            remote_run = api.run(run_path)
            if matches(remote_run.summary):
                return
            history = remote_run.scan_history(keys=list(metrics), page_size=1, max_step=1)
            if any(matches(row) for row in history):
                return
        except wandb.errors.CommError as error:
            last_error = error

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"W&B did not report this run's smoke metrics after {timeout:g}s for {run_path}"
            ) from last_error
        time.sleep(min(delay, remaining))
        delay = min(2 * delay, 8)


def run_wandb_smoke():
    mode = os.environ.get("WANDB_MODE") or "online"
    if mode not in {"offline", "online"}:
        raise RuntimeError("Set WANDB_MODE to online or offline for this smoke test")

    if mode == "online":
        try:
            api = wandb.Api(timeout=10)
        except wandb.errors.UsageError as error:
            raise RuntimeError(f"{error} Run `dl-final wandb login --verify` first.") from None

    smoke_id = uuid4().hex
    metrics = {"smoke_ok": 1, "smoke_id": smoke_id}
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT") or "physics-jepa",
        mode=mode,
        id=smoke_id,
        resume="never" if mode == "online" else None,
        name="dl-final-wandb-smoke",
        job_type="smoke",
        settings=wandb.Settings(
            init_timeout=20, finish_timeout=20,
            disable_git=True, disable_code=True, x_disable_stats=True,
        ),
    ) as run:
        run.log(metrics)
        if mode == "offline":
            if any(run.summary[key] != value for key, value in metrics.items()):
                raise RuntimeError("W&B local summary is missing this run's smoke metrics")
            artifact = Path(run.dir).parent / f"run-{run.id}.wandb"
        else:
            run.summary.update(metrics)
            run_path = f"{run.entity}/{run.project}/{run.id}"
            run_url = run.url

    if mode == "offline":
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError(f"W&B did not write the expected run file: {artifact}")
        print(f"W&B local logging verified: {artifact}")
        return mode

    wait_for_wandb_metrics(api, run_path, metrics)
    print(f"W&B online logging verified: {run_url}")
    return mode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wandb-only", action="store_true", help="check W&B without loading the model or data")
    args = parser.parse_args(argv)
    if not args.wandb_only:
        run_jepa_smoke(args.device)
    wandb_mode = run_wandb_smoke()
    if not args.wandb_only:
        print(f"JEPA and W&B {wandb_mode} smoke checks passed")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        raise SystemExit(f"Smoke check failed: {error}") from None
