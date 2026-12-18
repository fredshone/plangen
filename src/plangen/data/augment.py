"""Training augmentations: of encoded labels (`LabelDropout`) and of plans
(`deheaped_copies`: survey rounding undone, see `plangen.evaluation.heaping`).
"""

import logging
import time

import numpy as np
import torch
from torch import Tensor

from plangen.encoding.plan import PlanEncoder
from plangen.evaluation.heaping import deheap_plans, fit_plan_heaping

logger = logging.getLogger(__name__)
# plan fields that de-heaping changes
DEHEAPED = ("act_duration", "trip_duration", "distance")


def deheaped_copies(
    encoder: PlanEncoder,
    plan: dict[str, Tensor],
    rows: Tensor,
    copies: int,
    seed: int = 0,
) -> dict[str, Tensor]:
    """`copies` de-heaped versions of the encoded plans `rows` (training people,
    who the rounding is fitted on): the fields in DEHEAPED [len(rows), copies,
    L], for `PlanDataset.alternatives`."""
    started = time.perf_counter()
    rows = rows.cpu()
    subset = {k: v[rows].cpu() for k, v in plan.items()}
    plans = encoder.decode(subset)
    heaping = fit_plan_heaping(plans, day=encoder.day)
    logger.info(
        "Heaping fitted on training plans: times %s, trip durations %s",
        heaping.time.levels if heaping.time else None,
        heaping.duration.levels if heaping.duration else None,
    )
    rng = np.random.default_rng(seed)
    out: dict[str, list[Tensor]] = {name: [] for name in DEHEAPED}
    for _ in range(copies):
        tensors, _ = encoder.encode(deheap_plans(plans, heaping, rng, day=encoder.day))
        if not torch.equal(tensors["mode"], subset["mode"].to(tensors["mode"].dtype)):
            raise RuntimeError("de-heaping changed plans' trips")
        for name in DEHEAPED:
            out[name].append(tensors[name])
    logger.info(
        f"{copies} de-heaped copies of {len(rows):,} training plans "
        f"({time.perf_counter() - started:.0f}s)"
    )
    return {name: torch.stack(values, 1) for name, values in out.items()}


class LabelDropout:
    def __init__(self, rates: list[float], unknown: list[float]) -> None:
        """Augment encoded labels by replacing each label of each person with its
        unknown value (the unknown token of a categorical or ordinal label, NaN
        for a continuous one) with probability `rates[label]`, so the model
        learns to sample with labels unspecified.

        Args:
            rates (list[float]): Per label, the probability of dropping it.
            unknown (list[float]): Per label, its encoded unknown value.
        """
        if len(rates) != len(unknown):
            raise ValueError("rates and unknown values need one entry per label")
        self.rates = torch.tensor(rates, dtype=torch.float32)
        self.unknown = torch.tensor(unknown, dtype=torch.float32)

    def __call__(self, labels: Tensor) -> Tensor:
        """Drop labels [B, n_labels] (a new tensor; the input is unchanged)."""
        if self.rates.device != labels.device:  # once, after the data moves
            self.rates = self.rates.to(labels.device)
            self.unknown = self.unknown.to(labels.device)
        drop = torch.rand(labels.shape, device=labels.device) < self.rates
        return torch.where(drop, self.unknown.to(labels.dtype), labels)
