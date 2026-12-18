"""Lightning model: the masked diffusion NELBO of every plan token."""

from dataclasses import asdict
from typing import Any

from torch import Tensor

from plangen.config import (
    MaskedDiffusionConfig,
    MaskedDiffusionLossConfig,
    OptimConfig,
    coerce,
)
from plangen.data.dataset import Batch
from plangen.models.base import PlanModel
from plangen.models.labels import LabelSpecs
from plangen.models.losses import person_mean
from plangen.models.masked_diffusion.network import MaskedDiffusionNet
from plangen.models.steps import plan_loss


class MaskedDiffusion(PlanModel):
    name = "masked_diffusion"

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        model: MaskedDiffusionConfig | dict | None = None,
        loss: MaskedDiffusionLossConfig | dict | None = None,
        optim: OptimConfig | dict | None = None,
    ) -> None:
        """Masked discrete diffusion over the plan's tokens (DiaryBridge-style),
        trained on the weighted NELBO of each field; see `network`.

        Args:
            plan_spec (dict): Data sizes, linked from the datamodule by the CLI.
            label_specs (list[dict]): Label embedding specs, linked likewise.
            model (MaskedDiffusionConfig): Architecture and sampler.
            loss (MaskedDiffusionLossConfig): Weights of the NELBO terms.
            optim (OptimConfig): Optimiser and LR schedule.
        """
        super().__init__(optim)
        self.model_cfg = coerce(MaskedDiffusionConfig, model)
        self.loss_cfg = coerce(MaskedDiffusionLossConfig, loss)
        self.save_hyperparameters(
            {
                "plan_spec": plan_spec,
                "label_specs": list(label_specs),
                "model": asdict(self.model_cfg),
                "loss": asdict(self.loss_cfg),
                "optim": asdict(self.optim_cfg),
            }
        )
        self.net = MaskedDiffusionNet(plan_spec, label_specs, self.model_cfg)

    @property
    def sampler(self) -> MaskedDiffusionNet:
        return self.net

    def loss(self, batch: Batch, train: bool) -> dict[str, Tensor]:
        nll = self.net(batch.labels, batch.plan, self.loss_cfg.min_t)
        length = self.loss_cfg.length * person_mean(nll.pop("length"), batch.weights)
        out = plan_loss(nll, batch.weights, self.loss_cfg)
        out["loss"] = out["loss"] + length
        out["nll_length"] = length.detach()
        return out
