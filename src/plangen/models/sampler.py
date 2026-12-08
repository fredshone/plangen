"""Inference networks (pure torch: no training stack)."""

from typing import Any

import torch
from torch import Tensor, nn

# key under which a PlanModel checkpoint records how to rebuild its sampler
CHECKPOINT_KEY = "plangen_sampler"


class Sampler(nn.Module):
    """The sampling part of a plan model: encoded labels -> plans.

    Subclasses are registered in `plangen.models.SAMPLERS` and rebuilt from
    `kwargs` (plain data, stored in checkpoints and bundles) plus their state
    dict.
    """

    kwargs: dict[str, Any]

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        """One plan per row of encoded labels [N, n_labels].

        Returns:
            dict[str, Tensor]: named outputs [N, steps, ...] for
            `PlanEncoder.decode` (e.g. activity and mode tokens or scores,
            normalised durations and distances).
        """
        raise NotImplementedError
