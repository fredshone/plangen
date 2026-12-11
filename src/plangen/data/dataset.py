import math
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import torch
from torch import Tensor

PlanTensors = dict[str, Tensor]


class Batch(NamedTuple):
    plan: PlanTensors  # named plan tensors [B, L, ...] (see `PlanEncoder.encode`)
    weights: Tensor  # [B] per-person loss weights (plan x joint label)
    labels: Tensor  # [B, n_labels] encoded labels


class PlanDataset:
    def __init__(
        self,
        plan: PlanTensors,
        weights: Tensor,
        labels: Tensor,
        augment: Callable[[PlanTensors], PlanTensors] | None = None,
        label_augment: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        """Encoded plans, labels and loss weights, held in memory and batched by
        index (no per-item __getitem__ or collate). Training batches pass plans
        through `augment` and labels through `label_augment` (e.g.
        `LabelDropout`)."""
        lengths = {len(t) for t in [*plan.values(), weights, labels]}
        if len(lengths) != 1:
            raise ValueError(f"plan, weights and labels differ in length: {lengths}")
        self.plan = plan
        self.weights = weights
        self.labels = labels
        self.augment = augment
        self.label_augment = label_augment
        # alternative versions of some plan fields [N, copies, L] (e.g.
        # de-heaped copies, see `plangen.data.augment.deheaped_copies`):
        # training batches take one copy per row in place of the field
        self.alternatives: dict[str, Tensor] = {}

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def device(self) -> torch.device:
        return self.labels.device

    def to(self, device: torch.device | str) -> "PlanDataset":
        """A copy with every tensor on `device` (the augmentation is shared)."""
        moved = PlanDataset(
            {k: v.to(device) for k, v in self.plan.items()},
            self.weights.to(device),
            self.labels.to(device),
            augment=self.augment,
            label_augment=self.label_augment,
        )
        moved.alternatives = {k: v.to(device) for k, v in self.alternatives.items()}
        return moved

    def get_batch(self, idx: Tensor, augment: bool = False) -> Batch:
        """Rows `idx`; with `augment`, plans and labels pass through their
        augmentations (training only: evaluation batches must see the data
        unchanged)."""
        plan = {k: v[idx] for k, v in self.plan.items()}
        labels = self.labels[idx]
        if augment and self.alternatives:
            first = next(iter(self.alternatives.values()))
            copy = torch.randint(first.shape[1], (len(idx),), device=first.device)
            rows = idx.to(first.device)
            for name, values in self.alternatives.items():
                plan[name] = values[rows, copy].to(plan[name].dtype)
        if augment and self.augment is not None:
            plan = self.augment(plan)
        if augment and self.label_augment is not None:
            labels = self.label_augment(labels)
        return Batch(plan, self.weights[idx], labels)


class TensorBatches:
    def __init__(
        self,
        dataset: PlanDataset,
        indices: Tensor,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        weighted: bool = False,
        augment: bool = False,
    ) -> None:
        """Batches of `dataset` rows `indices`, without loader workers, sliced on
        the dataset's device.

        With `weighted`, each epoch draws len(indices) rows with replacement,
        with probability proportional to their person weight, and batches carry
        unit weights: the same expected loss as weighting it (weights have mean
        1), but every batch counts fully instead of being dominated by its few
        heavily weighted people. Otherwise rows are shuffled (`shuffle`) or kept
        in order, and keep their weights. With `augment`, batches pass through
        the dataset's augmentation (for training batches only).

        Each epoch's draws are seeded from a seed taken from torch's global RNG
        (so `seed_everything` makes the order reproducible) plus the epoch
        number. The loader is resumable: Lightning saves `state_dict()` in
        checkpoints, and a resumed run continues the interrupted epoch's order.
        """
        self.dataset = dataset
        self.indices = indices
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.augment = augment
        self.cdf: Tensor | None = None
        if weighted:
            # float64: a float32 cumulative sum of ~10^7 weights loses the rare
            weights = dataset.weights[indices.to(dataset.device)].double().cpu()
            total = weights.sum()
            if not total > 0:
                raise ValueError("weighted sampling needs some positive weights")
            self.cdf = torch.cumsum(weights / total, dim=0)
        self.seed = int(torch.randint(2**62, (1,)).item())
        self.epoch = -1  # epochs started
        self.position = 0  # batches yielded in the current epoch
        self._resume = False

    def __len__(self) -> int:
        n = len(self.indices) / self.batch_size
        return math.floor(n) if self.drop_last else math.ceil(n)

    def __iter__(self) -> Iterator[Batch]:
        resume, self._resume = self._resume, False
        if not resume or self.position >= len(self):  # else continue the epoch
            self.epoch += 1
            self.position = 0
        indices = self.indices
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.cdf is not None:
            uniform = torch.rand(len(indices), generator=generator, dtype=torch.float64)
            # right: a zero-weight row (a flat step in the cdf) is never drawn
            draws = torch.searchsorted(self.cdf, uniform, right=True)
            indices = indices[draws.clamp(max=len(indices) - 1)]
        elif self.shuffle:
            indices = indices[torch.randperm(len(indices), generator=generator)]
        indices = indices.to(self.dataset.device)
        while self.position < len(self):
            i = self.position
            self.position += 1
            batch = self.dataset.get_batch(
                indices[i * self.batch_size : (i + 1) * self.batch_size],
                augment=self.augment,
            )
            if self.cdf is not None:  # the sampling applied the weights
                batch = batch._replace(weights=torch.ones_like(batch.weights))
            yield batch

    def state_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed, self.epoch, self.position = (
            state["seed"],
            state["epoch"],
            state["position"],
        )
        self._resume = True
