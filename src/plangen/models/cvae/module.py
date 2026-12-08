"""Lightning model: the weighted ELBO of the conditional VAE."""

from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor

from plangen.config import CVAEConfig, CVAELossConfig, OptimConfig, coerce
from plangen.data.dataset import Batch
from plangen.models.base import PlanModel
from plangen.models.cvae.network import PosteriorEncoder, PriorDecoder
from plangen.models.labels import LabelSpecs
from plangen.models.losses import gaussian_kl, person_mean
from plangen.models.steps import plan_loss


class CVAE(PlanModel):
    name = "cvae"

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        model: CVAEConfig | dict | None = None,
        loss: CVAELossConfig | dict | None = None,
        optim: OptimConfig | dict | None = None,
    ) -> None:
        """Conditional VAE with a conditional prior and label injection,
        trained on the (weighted) ELBO; see `network`.

        Args:
            plan_spec (dict): Data sizes, linked from the datamodule by the CLI.
            label_specs (list[dict]): Label embedding specs, linked likewise.
            model (CVAEConfig): Architecture.
            loss (CVAELossConfig): NLL term weights and the KL schedule.
            optim (OptimConfig): Optimiser and LR schedule.
        """
        super().__init__(optim)
        self.model_cfg = coerce(CVAEConfig, model)
        self.loss_cfg = coerce(CVAELossConfig, loss)
        self.save_hyperparameters(
            {
                "plan_spec": plan_spec,
                "label_specs": list(label_specs),
                "model": asdict(self.model_cfg),
                "loss": asdict(self.loss_cfg),
                "optim": asdict(self.optim_cfg),
            }
        )
        cfg = self.model_cfg
        self.prior_decoder = PriorDecoder(plan_spec, label_specs, cfg)
        self.encoder = PosteriorEncoder(
            plan_spec,
            cfg.hidden_size,
            cfg.latent_dim,
            cfg.encoder_layers,
            cfg.n_heads,
            cfg.dropout,
        )

    @property
    def sampler(self) -> PriorDecoder:
        return self.prior_decoder

    def kld_weight(self) -> float:
        cfg = self.loss_cfg
        if cfg.kld_warmup_steps <= 0:
            return cfg.kld_weight
        return cfg.kld_weight * min(1.0, self.global_step / cfg.kld_warmup_steps)

    def loss(self, batch: Batch, train: bool) -> dict[str, Tensor]:
        """Weighted ELBO: the teacher-forced NLL of each field plus the KL of
        the posterior from the conditional prior."""
        net = self.prior_decoder
        embedded = net.embed_labels(batch.labels)
        mu, log_var = self.encoder(batch.plan, embedded)
        prior_mu, prior_log_var = net.prior(embedded)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        dropout = self.model_cfg.input_dropout if train else 0.0
        nll = net.decode(z, embedded, batch.plan, dropout)
        losses = plan_loss(nll, batch.weights, self.loss_cfg)
        kl = person_mean(
            gaussian_kl(mu, log_var, prior_mu, prior_log_var, self.loss_cfg.free_bits),
            batch.weights,
        )
        recon = losses["loss"]
        losses["loss"] = recon + self.kld_weight() * kl
        losses["recon"] = recon.detach()
        losses["kl"] = kl.detach()
        losses["active_units"] = active_units(mu, prior_mu)
        return losses


def active_units(mu: Tensor, prior_mu: Tensor) -> Tensor:
    """Share of latent dims where the posterior mean varies (var > 0.01) beyond
    the prior mean. Low = (conditional) posterior collapse."""
    return ((mu - prior_mu).var(dim=0) > 0.01).float().mean().detach()
