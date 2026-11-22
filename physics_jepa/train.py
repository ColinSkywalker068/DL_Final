import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DistributedSampler, IterableDataset
from torch.nn import MSELoss

import json
import os
import random
from contextlib import ExitStack
from itertools import islice

import numpy as np
from pathlib import Path
from tqdm import tqdm
import wandb
from omegaconf import OmegaConf
from collections import defaultdict
import datetime

from .data import WellDatasetForJEPA, get_train_dataloader_from_cfg, get_val_dataloader_from_cfg, get_dataset_metadata
from .model import get_model_and_loss_cnn, get_autoencoder
from .utils.model_utils import CosineLRScheduler
from .utils.data_utils import mae
from .utils.misc import distprint
from .utils.train_utils import atomic_torch_save, ddp_setup, gather_losses_and_report
from .utils.model_summary import summarize_convs
from .attentive_pooler import AttentiveClassifier

class Trainer:
    def __init__(self, cfg, stage="train"):
        self.cfg = cfg
        self.train_cfg = cfg[stage]

        if self.cfg.model.get("vit_equivalency", None) == 'tiny':
            assert self.cfg.model.dims[-1] == 384, "dims must be [48, 96, 192, 384] for tiny vit equivalency"
            assert self.cfg.dataset.get('resolution', None) == 224, "resolution must be 224 for tiny vit equivalency"
            assert self.cfg.dataset.get('num_frames', None) == 4, "num_frames must be 4 for current implementation of tiny vit equivalency"

        if os.environ.get("LOCAL_RANK", None) is not None:
            ddp_setup()
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        else:
            self.rank = 0
            self.world_size = 1
            self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device.index or 0)

        seed = cfg.get("seed", 42)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)

        distprint(OmegaConf.to_yaml(self.cfg, resolve=True), local_rank=self.rank)

        self.train_loader = get_train_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.val_loader = get_val_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.is_iterable_dataset = isinstance(self.train_loader.dataset, IterableDataset)

    def train(self):
        if self.is_iterable_dataset:
            distprint(f"Running on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)
        else:
            distprint(f"Loaded {len(self.train_loader)} training batches per device on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)

        model_components, loss_fn = self.get_model_components()
        
        # Get weight decay from config, default to 0.05 if not specified
        weight_decay = self.train_cfg.get("weight_decay", 0.05)
        
        optimizer = torch.optim.AdamW(
            [p for component in model_components for p in list(component.parameters())], 
            lr=self.train_cfg.lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )

        run_name = f"{self.cfg.dataset.name}-{self.cfg.dataset.num_frames}frames-{self.cfg.model.name}-{self.cfg.model.objective}"
        if self.train_cfg.get("run_name", None) is not None:
            run_name = f"{run_name}-{self.train_cfg.run_name}"
        if self.rank == 0 and not self.cfg.dry_run:
            wandb.init(project="physics-jepa" if 'seed' not in self.cfg.out_path else "physics-jepa-seeds",
                name=run_name,
                config=OmegaConf.to_container(self.cfg))

        try:
            return self.training_loop(model_components, loss_fn, optimizer, run_name)
        finally:
            if self.world_size > 1:
                dist.destroy_process_group()
            if self.rank == 0 and not self.cfg.dry_run:
                wandb.finish()
    
    def set_up_gradient_accumulation(self):
        actual_global_batch_size = self.train_cfg.batch_size * self.world_size
        return max(self.train_cfg.get("target_global_batch_size", 256) // actual_global_batch_size, 1)

    def training_loop(self, model_components, loss_fn, optimizer, run_name):
        grad_accum_steps = self.set_up_gradient_accumulation()
        num_epochs = self.train_cfg.num_epochs
        train_batches = self.train_cfg.get("steps")
        if not self.is_iterable_dataset:
            train_batches = min(train_batches, len(self.train_loader)) if train_batches is not None else len(self.train_loader)
        if train_batches is None or train_batches < 1 or num_epochs < 1:
            raise ValueError("Training requires at least one batch and one epoch")
        updates_per_epoch = (train_batches + grad_accum_steps - 1) // grad_accum_steps
        distprint(
            f"Training for {num_epochs} epochs with {train_batches} batches per epoch "
            f"and up to {grad_accum_steps} batches per optimizer update",
            local_rank=self.rank,
        )

        lr_scheduler = None
        if self.train_cfg.get("lr_scheduler") == "cosine":
            min_lr = self.train_cfg.get("min_lr", 1e-6)
            warmup_batches = self.train_cfg.get("lr_scheduler_warmup_steps", 0)
            warmup_updates = max(
                (warmup_batches + grad_accum_steps - 1) // grad_accum_steps,
                self.train_cfg.get("lr_scheduler_warmup_epochs", 0) * updates_per_epoch,
            )
            lr_scheduler = CosineLRScheduler(
                optimizer,
                step=self.train_cfg.get("start_step", 0) // grad_accum_steps,
                base_value=self.train_cfg.lr,
                final_value=min_lr,
                steps=num_epochs * updates_per_epoch,
                warmup_steps=warmup_updates,
                start_warmup_value=min_lr,
            )

        run_dir = self.train_cfg.get("run_dir")
        date_str = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        if self.world_size > 1:
            timestamps = [date_str]
            dist.broadcast_object_list(timestamps, src=0)
            date_str = timestamps[0]
        out_path = Path(run_dir) if run_dir else Path(self.cfg.out_path) / f"{run_name}_{date_str}"
        latest = out_path / "latest.pth"
        config_path = out_path / "config.yaml"
        resolved_cfg = OmegaConf.to_container(self.cfg, resolve=True)
        if self.rank == 0:
            out_path.mkdir(parents=True, exist_ok=True)
            if config_path.exists():
                if OmegaConf.to_container(OmegaConf.load(config_path), resolve=True) != resolved_cfg:
                    raise ValueError(f"Run configuration changed in {out_path}. Use a new run directory.")
            else:
                temporary_config = config_path.with_suffix(".yaml.tmp")
                OmegaConf.save(self.cfg, temporary_config, resolve=True)
                temporary_config.replace(config_path)
        if self.world_size > 1:
            dist.barrier()

        history = []
        first_epoch = 0
        raw_components = [component.module if isinstance(component, DDP) else component for component in model_components]
        if run_dir and latest.is_file():
            saved = torch.load(latest, map_location="cpu", weights_only=True)
            if saved["world_size"] != self.world_size:
                raise ValueError("Restart requires the same number of training processes")
            for component, state in zip(raw_components, saved["models"], strict=True):
                component.load_state_dict(state)
            optimizer.load_state_dict(saved["optimizer"])
            if lr_scheduler is not None:
                lr_scheduler.load_state_dict(saved["scheduler"])
            first_epoch, history = saved["next_epoch"], saved["history"]
            distprint(f"Restarting at epoch {first_epoch + 1} from {latest}", local_rank=self.rank)

        epochs = range(first_epoch, num_epochs)
        if self.rank == 0:
            epochs = tqdm(epochs, total=num_epochs, initial=first_epoch)
        for epoch in epochs:
            self.seed_epoch(epoch, self.train_loader)
            for component in model_components:
                component.train()
            if self.train_cfg.get("not_from_embeddings", False):
                model_components[0].eval()
            epoch_losses, report_losses = defaultdict(list), defaultdict(list)
            start_time = datetime.datetime.now()
            optimizer.zero_grad(set_to_none=True)
            for i, batch in enumerate(islice(self.train_loader, train_batches)):
                window_start = (i // grad_accum_steps) * grad_accum_steps
                window_size = min(grad_accum_steps, train_batches - window_start)
                update = i + 1 == window_start + window_size
                with ExitStack() as stack:
                    if not update:
                        for component in model_components:
                            if isinstance(component, DDP):
                                stack.enter_context(component.no_sync())
                    _, losses = self.step(batch, model_components, loss_fn, self.device)
                    (losses["loss"] / window_size).backward()

                if update:
                    if lr_scheduler is not None:
                        lr_scheduler.step()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                for name, value in losses.items():
                    detached = value.detach()
                    epoch_losses[name].append(detached)
                    report_losses[name].append(detached)

                if (i + 1) % self.train_cfg.report_every == 0 or i + 1 in (1, train_batches):
                    other_metrics = {"train/lr": optimizer.param_groups[0]["lr"], "train/epoch": epoch + 1}
                    metrics = gather_losses_and_report(
                        report_losses, other_metrics, self.rank, self.world_size, dry_run=self.cfg.dry_run,
                    )
                    report_losses.clear()
                    if self.rank == 0:
                        elapsed = (datetime.datetime.now() - start_time).total_seconds()
                        print(f"Epoch {epoch + 1}/{num_epochs}, batch {i + 1}/{train_batches}, "
                              f"loss {metrics['train/loss']:.6g}, elapsed {elapsed:.1f}s", flush=True)

                save_steps = self.train_cfg.get("save_every_steps")
                if self.rank == 0 and save_steps and (i + 1) % save_steps == 0:
                    step = self.train_cfg.get("start_step", 0) + epoch * train_batches + i + 1
                    for component in raw_components:
                        atomic_torch_save(component.state_dict(), out_path / f"{type(component).__name__}_step{step}.pth")

            train_metrics = gather_losses_and_report(
                epoch_losses, {}, self.rank, self.world_size, dry_run=True,
            )
            val_metrics = self.val(model_components, loss_fn, epoch)
            if self.rank == 0:
                print(f"Epoch {epoch + 1} val loss: {val_metrics['val/loss']:.6g}", flush=True)
                history.append({"epoch": epoch + 1, **train_metrics, **val_metrics})
                if (epoch + 1) % self.train_cfg.save_every == 0 or epoch + 1 == num_epochs:
                    for component in raw_components:
                        atomic_torch_save(component.state_dict(), out_path / f"{type(component).__name__}_{epoch}.pth")
                atomic_torch_save({
                    "next_epoch": epoch + 1,
                    "world_size": self.world_size,
                    "models": [component.state_dict() for component in raw_components],
                    "optimizer": optimizer.state_dict(),
                    "scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
                    "history": history,
                }, latest)

        if self.rank == 0:
            temporary_history = out_path / "history.json.tmp"
            temporary_history.write_text(json.dumps(history, indent=2) + "\n")
            temporary_history.replace(out_path / "history.json")
        distprint(f"Training artifacts saved to {out_path}", local_rank=self.rank)
        return out_path

    def seed_epoch(self, epoch, loader, split=0):
        seed = self.cfg.get("seed", 42) + (2 * epoch + split) * self.world_size + self.rank
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        if getattr(loader, "generator", None) is not None:
            loader.generator.manual_seed(seed)
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(epoch)
        if loader.num_workers == 0 and isinstance(loader.dataset, WellDatasetForJEPA):
            loader.dataset.noise_generator = torch.Generator().manual_seed(seed)

    def step(self, batch, model_components, loss_fn, device, log=False):
        if 'context' in batch: # B C T H W
            ctx = batch['context'].to(device, non_blocking=True)
            if log:
                distprint(f"ctx shape before pad (b c t h w): {ctx.shape}", local_rank=self.rank)
            if ctx.shape[2] < 4:
                # The encoder expects at least four frames.
                ctx = F.pad(ctx, (0, 0, 0, 0, 0, 4 - ctx.shape[2]))
            batch['context'] = ctx

        if 'target' in batch:
            tgt = batch['target'].to(device, non_blocking=True)
            if tgt.shape[2] < 4:
                # The encoder expects at least four frames.
                tgt = F.pad(tgt, (0, 0, 0, 0, 0, 4 - tgt.shape[2]))
            batch['target'] = tgt
            del tgt

        pred, loss_dict = self.pred_fn(batch, model_components, loss_fn)

        if log:
            distprint(f"pred shape: {pred.shape}", local_rank=self.rank)
            if 'label' in batch:
                distprint(f"label: {batch['label']}", local_rank=self.rank)
        
        del batch

        return pred, loss_dict

    def pred_fn(self, batch, model_components, loss_fn):
        raise NotImplementedError("pred_fn must be implemented in subclass")

    @torch.no_grad()
    def val(self, model_components, loss_fn, epoch):
        self.seed_epoch(epoch, self.val_loader, split=1)
        for component in model_components:
            component.eval()

        val_losses = defaultdict(list)
        for batch in islice(self.val_loader, self.train_cfg.get("val_steps")):
            _, losses = self.step(batch, model_components, loss_fn, self.device)
            for name, value in losses.items():
                val_losses[name].append(value.detach())
        if not val_losses:
            raise ValueError("Validation requires at least one batch")
        return gather_losses_and_report(
            val_losses, {"val/epoch": epoch + 1}, self.rank, self.world_size,
            split="val", dry_run=self.cfg.dry_run,
        )

    def get_model_components(self):
        if self.cfg.model.objective == 'jepa':
            encoder, predictor, loss_fn = get_model_and_loss_cnn(
                self.cfg.model.dims,
                self.cfg.model.num_res_blocks,
                self.cfg.dataset.num_frames,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
                sim_coeff=self.train_cfg.sim_coeff,
                std_coeff=self.train_cfg.std_coeff,
                cov_coeff=self.train_cfg.cov_coeff,
            )

            if 'encoder_path' in self.train_cfg and self.train_cfg.encoder_path is not None:
                distprint(f"loading encoder from {self.train_cfg.encoder_path}", local_rank=self.rank)
                state_dict = torch.load(self.train_cfg.encoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                encoder.load_state_dict(state_dict)
            if 'predictor_path' in self.train_cfg and self.train_cfg.predictor_path is not None:
                distprint(f"loading predictor from {self.train_cfg.predictor_path}", local_rank=self.rank)
                state_dict = torch.load(self.train_cfg.predictor_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                predictor.load_state_dict(state_dict)

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(f"num predictor parameters: {sum(p.numel() for p in predictor.parameters())}", local_rank=self.rank)
            distprint(summarize_convs(encoder), local_rank=self.rank)

            model_components = [encoder, predictor]

        elif self.cfg.model.objective == 'ae':
            encoder, decoder = get_autoencoder(
                self.cfg.model.dims,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
            )
            if 'encoder_path' in self.train_cfg and self.train_cfg.encoder_path is not None:
                state_dict = torch.load(self.train_cfg.encoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                encoder.load_state_dict(state_dict)
            if 'decoder_path' in self.train_cfg and self.train_cfg.decoder_path is not None:
                state_dict = torch.load(self.train_cfg.decoder_path)
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                decoder.load_state_dict(state_dict)

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(f"num decoder parameters: {sum(p.numel() for p in decoder.parameters())}", local_rank=self.rank)

            model_components = [encoder, decoder]
            loss_fn = mae
        elif self.cfg.model.objective == 'supervised':
            encoder, _, _ = get_model_and_loss_cnn(
                self.cfg.model.dims,
                self.cfg.model.num_res_blocks,
                self.cfg.dataset.num_frames,
                in_chans=self.cfg.dataset.num_chans if 'fields' not in self.train_cfg else len(self.train_cfg.fields),
            )
            metadata = get_dataset_metadata(self.cfg.dataset.name)
            head = AttentiveClassifier(
                embed_dim=self.cfg.model.dims[-1],
                num_classes=len(metadata.constant_scalar_names),
                num_heads=8,
            )

            distprint(f"num encoder parameters: {sum(p.numel() for p in encoder.parameters())}", local_rank=self.rank)
            distprint(summarize_convs(encoder), local_rank=self.rank)

            model_components = [encoder, head]
            loss_fn = MSELoss() # add mse loss on params
        else:
            raise ValueError(f"Invalid model objective: {self.cfg.model.objective}")
        
        if 'loss' in self.cfg.model and self.cfg.model.loss == 'gaussian_matching':
            from .model import vicreg_loss_bcs
            from functools import partial
            loss_fn = partial(vicreg_loss_bcs, sim_coeff=self.train_cfg.sim_coeff, bcs_coeff=self.train_cfg.bcs_coeff, num_slices=self.train_cfg.num_slices)

        model_components = [component.to(self.device) for component in model_components]
        if self.world_size > 1:
            model_components = [DDP(component, device_ids=[self.device.index]) for component in model_components]
        return model_components, loss_fn
