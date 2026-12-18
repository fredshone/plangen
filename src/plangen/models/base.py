"""Base class for trainable plan models."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import torch
from lightning.pytorch import LightningModule
from torch import Tensor

from plangen.config import OptimConfig, coerce
from plangen.data.dataset import Batch
from plangen.models.sampler import CHECKPOINT_KEY, Sampler


class PlanModel(LightningModule):
    """A plan model trained by `plangen train`.

    Subclasses take the data-sized `plan_spec` and `label_specs` (linked from
    the datamodule by the CLI), set `name` (their key in
    `plangen.models.SAMPLERS`) and implement `sampler` and `loss`.
    """

    name: ClassVar[str]

    def __init__(self, optim: OptimConfig | dict | None = None) -> None:
        super().__init__()
        self.optim_cfg = coerce(OptimConfig, optim)
        # exponential moving average of the parameters (optim.ema_decay)
        self._ema: list[Tensor] | None = None

    @property
    def sampler(self) -> Sampler:
        """The sampling submodule (shares this model's weights)."""
        raise NotImplementedError

    def loss(self, batch: Batch, train: bool) -> dict[str, Tensor]:
        """ "loss" plus detached components and diagnostics to log."""
        raise NotImplementedError

    def setup(self, stage: str) -> None:
        # batches are sliced from one in-memory dataset, not sharded per rank
        if self.trainer.world_size > 1:
            raise NotImplementedError(
                "plangen trains on a single device: its loaders do not shard "
                "data across processes"
            )

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        losses = self.loss(batch, train=True)
        # tensors, not .item(): Lightning only syncs them when it writes logs
        self.log_dict(losses)
        return losses["loss"]

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        losses = self.loss(batch, train=False)
        self.log_dict(
            {f"val_{key}": val for key, val in losses.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        decay = self.optim_cfg.ema_decay
        if not decay:
            return
        params = [p.detach() for p in self.parameters()]
        if self._ema is None:
            self._ema = [p.clone() for p in params]
            return
        # the usual warmup: early averages forget the random start quickly
        step = self.global_step
        weight = 1 - min(decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(self._ema, params, weight)

    @contextmanager
    def averaged(self) -> Iterator[None]:
        """Use the averaged parameters (if any) inside the block."""
        if self._ema is None:
            yield
            return
        params = list(self.parameters())
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            torch._foreach_copy_([p.data for p in params], self._ema)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_([p.data for p in params], saved)

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        """Log the gradient norm (before any clipping) when metrics are logged."""
        # set by Lightning at runtime, so not in Trainer's type
        if self.global_step % getattr(self.trainer, "log_every_n_steps", 50):
            return
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if grads:
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g) for g in grads])
            )
            self.log("train/grad_norm", norm, on_step=True, on_epoch=False)

    def configure_optimizers(self) -> Any:
        cfg = self.optim_cfg
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler
        if cfg.scheduler == "exponential":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=cfg.scheduler_gamma
            )
            interval = "epoch"
        else:
            total = self.trainer.estimated_stepping_batches
            if cfg.scheduler == "cosine" and not math.isfinite(total):
                raise ValueError("the cosine schedule needs max_steps or max_epochs")
            steps = int(total) if math.isfinite(total) else 0
            factor = lr_factor(cfg.scheduler, steps, cfg.warmup_steps, cfg.min_lr_ratio)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
            interval = "step"
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": interval},
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Record how to rebuild the sampler from the checkpoint's state dict."""
        prefix = next(n for n, m in self.named_modules() if m is self.sampler)
        checkpoint[CHECKPOINT_KEY] = {
            "model": self.name,
            "kwargs": self.sampler.kwargs,
            "prefix": f"{prefix}.",
        }


def lr_factor(
    schedule: str, total_steps: int, warmup_steps: int, min_ratio: float
) -> Any:
    """LR multiplier by step: linear warmup to 1 over `warmup_steps`, then
    constant or cosine-annealed to `min_ratio` at `total_steps`."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor
