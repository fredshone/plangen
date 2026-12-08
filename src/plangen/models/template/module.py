"""Template model training (Lightning).

TODO: a stub; see `plangen.models.template.network`.
"""

from dataclasses import asdict
from typing import Any

from torch import Tensor

from plangen.config import OptimConfig
from plangen.data.dataset import Batch
from plangen.models.base import PlanModel
from plangen.models.labels import LabelSpecs
from plangen.models.template.network import TemplateNet


class Template(PlanModel):
    name = "template"

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        hidden_size: int = 64,
        optim: OptimConfig | dict | None = None,
    ) -> None:
        """
        Args:
            plan_spec (dict): Data sizes, linked from the datamodule by the CLI.
            label_specs (list[dict]): Label embedding specs, linked likewise.
            hidden_size (int): Label embedding size.
            optim (OptimConfig): Optimiser and LR schedule.
        """
        super().__init__(optim)
        # plain data, so checkpoints reload (dataclass configs as dicts)
        self.save_hyperparameters(
            {
                "plan_spec": plan_spec,
                "label_specs": list(label_specs),
                "hidden_size": hidden_size,
                "optim": asdict(self.optim_cfg),
            }
        )
        self.net = TemplateNet(plan_spec, label_specs, hidden_size)

    @property
    def sampler(self) -> TemplateNet:
        return self.net

    def loss(self, batch: Batch, train: bool) -> dict[str, Tensor]:
        """TODO: per-feature terms from `plangen.models.losses` (e.g.
        categorical_nll of activities and modes, squared_error of durations and
        distances), each per person, combined with `person_mean` and
        `batch.weights`."""
        raise NotImplementedError("TODO: plan model loss")
