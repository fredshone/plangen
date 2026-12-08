"""Template model network (pure torch, no training logic).

TODO: a stub showing how a model plugs in. It embeds the labels (so it has
weights and round-trips through checkpoints and bundles) but does not generate
plans yet. Copy this package to start a real architecture.
"""

from typing import Any

import torch
from torch import Tensor

from plangen.models.labels import LabelEncoder, LabelSpecs
from plangen.models.sampler import Sampler


class TemplateNet(Sampler):
    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        hidden_size: int = 64,
    ) -> None:
        """
        Args:
            plan_spec (dict): Data sizes from `PlanEncoder.model_spec`.
            label_specs (list[dict]): From `TableEncoder.embed_specs`.
            hidden_size (int): Label embedding size.
        """
        super().__init__()
        # plain data, stored in checkpoints and bundles to rebuild the sampler
        self.kwargs = {
            "plan_spec": plan_spec,
            "label_specs": label_specs,
            "hidden_size": hidden_size,
        }
        self.plan_spec = plan_spec
        self.label_encoder = LabelEncoder(label_specs, hidden_size)

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        raise NotImplementedError("TODO: plan generation")
