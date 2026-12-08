"""Lightning model: teacher-forced NLL of every step field."""

from dataclasses import asdict
from typing import Any

from torch import Tensor

from plangen.config import ARConfig, OptimConfig, PlanLossConfig, coerce
from plangen.data.dataset import Batch
from plangen.models.ar_transformer.network import ARTransformerNet
from plangen.models.base import PlanModel
from plangen.models.labels import LabelSpecs
from plangen.models.steps import plan_loss


class ARTransformer(PlanModel):
    name = "ar_transformer"

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        model: ARConfig | dict | None = None,
        loss: PlanLossConfig | dict | None = None,
        optim: OptimConfig | dict | None = None,
    ) -> None:
        """Autoregressive transformer trained on the (weighted) NLL of each
        step's fields; see `network`.

        Args:
            plan_spec (dict): Data sizes, linked from the datamodule by the CLI.
            label_specs (list[dict]): Label embedding specs, linked likewise.
            model (ARConfig): Architecture.
            loss (PlanLossConfig): Weights of the NLL terms.
            optim (OptimConfig): Optimiser and LR schedule.
        """
        super().__init__(optim)
        self.model_cfg = coerce(ARConfig, model)
        self.loss_cfg = coerce(PlanLossConfig, loss)
        self.save_hyperparameters(
            {
                "plan_spec": plan_spec,
                "label_specs": list(label_specs),
                "model": asdict(self.model_cfg),
                "loss": asdict(self.loss_cfg),
                "optim": asdict(self.optim_cfg),
            }
        )
        self.net = ARTransformerNet(plan_spec, label_specs, self.model_cfg)

    @property
    def sampler(self) -> ARTransformerNet:
        return self.net

    def loss(self, batch: Batch, train: bool) -> dict[str, Tensor]:
        return plan_loss(
            self.net(batch.labels, batch.plan), batch.weights, self.loss_cfg
        )
