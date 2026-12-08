"""Conditional VAE over plan steps (the E1 encoding).

- Labels are embedded once (`LabelEncoder`: summed, or `LabelAttention`).
- Conditional prior p(z | labels): a Gaussian from the label embedding.
- Posterior q(z | plan, labels): a transformer encoder over the plan's steps
  with a summary token initialised from the label embedding (training only, so
  not part of the sampler).
- Decoder p(plan | z, labels): an LSTM over steps, initialised from z and the
  labels and fed, at every step, the previous step's values, the step's start
  time and a projection of z and the labels (label injection). Its states
  predict each step through the shared `StepHeads`, so durations are masked to
  the rest of the day exactly as in the AR model.
"""

from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor, nn

from plangen.config import CVAEConfig, coerce
from plangen.encoding.plan import EOS
from plangen.models.labels import (
    LabelAttention,
    LabelEncoder,
    LabelSpecs,
    Prior,
    label_spec,
)
from plangen.models.sampler import Sampler
from plangen.models.steps import (
    TIME_FEATURES,
    StepEmbedding,
    StepHeads,
    empty_outputs,
    step_starts,
    time_features,
)

LSTMState = tuple[Tensor, Tensor]


class PriorDecoder(Sampler):
    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        config: CVAEConfig | dict | None = None,
    ) -> None:
        """Label embedding, conditional prior and decoder: everything needed
        to sample.

        Args:
            plan_spec (dict): From `PlanEncoder.model_spec`.
            label_specs (list[dict]): From `TableEncoder.embed_specs`.
            config (CVAEConfig): Architecture.
        """
        super().__init__()
        specs = [label_spec(s) for s in label_specs]
        cfg = coerce(CVAEConfig, config)
        self.kwargs = {
            "plan_spec": plan_spec,
            "label_specs": specs,
            "config": asdict(cfg),
        }
        self.max_length = int(plan_spec["max_length"])
        self.day = float(plan_spec["day"])
        self.latent_dim = cfg.latent_dim
        self.layers = cfg.decoder_layers
        h = self.hidden_size = cfg.hidden_size
        self.label_encoder: nn.Module
        if cfg.labels == "attention":
            self.label_encoder = LabelAttention(
                specs,
                h,
                size=h,
                layers=cfg.label_layers,
                heads=cfg.n_heads,
                dropout=cfg.dropout,
                numeric=cfg.numeric_embedding,
                numeric_hidden=cfg.numeric_hidden,
                sigma=cfg.periodic_sigma,
            )
        else:
            self.label_encoder = LabelEncoder(
                specs,
                h,
                numeric=cfg.numeric_embedding,
                numeric_hidden=cfg.numeric_hidden,
                sigma=cfg.periodic_sigma,
            )
        self.prior = Prior(h, cfg.latent_dim)
        self.init_state = nn.Linear(cfg.latent_dim + h, 2 * self.layers * h)
        self.condition = nn.Linear(cfg.latent_dim + h, h)
        self.steps = StepEmbedding(plan_spec, h)
        self.start_step = nn.Parameter(0.02 * torch.randn(h))
        # stands in for a dropped previous step (input dropout)
        self.unknown_step = nn.Parameter(0.02 * torch.randn(h))
        self.time = nn.Linear(TIME_FEATURES, h)
        self.position = nn.Parameter(0.02 * torch.randn(self.max_length, h))
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(cfg.dropout)
        self.lstm = nn.LSTM(
            h,
            h,
            self.layers,
            batch_first=True,
            dropout=cfg.dropout if self.layers > 1 else 0.0,
        )
        self.heads = StepHeads(plan_spec, h, cfg.temperature)

    def embed_labels(self, labels: Tensor) -> Tensor:
        """Label embedding [N, hidden] (shared with the posterior)."""
        return self.label_encoder(labels)

    def initial(self, z: Tensor, embedded: Tensor) -> tuple[Tensor, LSTMState]:
        """The per-step condition [N, hidden] and initial LSTM state."""
        zc = torch.cat((z, embedded), dim=-1)
        state = torch.tanh(self.init_state(zc))
        state = state.view(len(z), 2, self.layers, self.hidden_size)
        h0, c0 = state.permute(1, 2, 0, 3).contiguous().unbind(0)
        return self.condition(zc), (h0, c0)

    def inputs(
        self, previous: Tensor, start: Tensor, condition: Tensor, offset: int = 0
    ) -> Tensor:
        """Decoder inputs [N, S, hidden] at positions offset.. from the
        embedded previous steps [N, S, hidden] and start minutes [N, S]."""
        s = previous.shape[1]
        x = (
            previous
            + self.time(time_features((start / self.day).clamp(0, 1)))
            + self.position[offset : offset + s]
            + condition.unsqueeze(1)
        )
        return self.dropout(self.norm(x))

    def decode(
        self,
        z: Tensor,
        embedded: Tensor,
        plan: dict[str, Tensor],
        input_dropout: float = 0.0,
    ) -> dict[str, Tensor]:
        """Teacher-forced NLL of encoded plans given z, per field [N]."""
        start = step_starts(plan)
        steps = self.steps(plan)
        n = len(z)
        start_step = self.start_step.expand(n, 1, -1).to(steps.dtype)
        previous = torch.cat((start_step, steps[:, :-1]), dim=1)
        if input_dropout > 0:
            drop = torch.rand(previous.shape[:2], device=z.device) < input_dropout
            drop[:, 0] = False
            previous = torch.where(
                drop.unsqueeze(-1), self.unknown_step.to(previous.dtype), previous
            )
        condition, state = self.initial(z, embedded)
        hidden, _ = self.lstm(self.inputs(previous, start, condition), state)
        return self.heads.nll(hidden, plan, start)

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        """One plan per row of encoded labels [N, n_labels], with z drawn from
        the conditional prior: act, zone, mode, act_duration, trip_duration and
        distance [N, L], padded (0) after each plan's last step."""
        embedded = self.embed_labels(labels)
        mu, log_var = self.prior(embedded)
        eps = torch.randn(mu.shape, generator=generator).to(mu.device)
        z = mu + eps * torch.exp(0.5 * log_var)
        return self.generate(z, embedded, generator)

    def generate(
        self,
        z: Tensor,
        embedded: Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Decode plans from latents [N, latent] and label embeddings."""
        n, device = len(z), z.device
        condition, state = self.initial(z, embedded)
        outputs = empty_outputs(n, self.max_length, device)
        previous = self.start_step.expand(n, -1)
        start = torch.zeros(n, device=device)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for j in range(self.max_length):
            x = self.inputs(previous.unsqueeze(1), start.unsqueeze(1), condition, j)
            hidden, state = self.lstm(x, state)
            step = self.heads.sample(hidden[:, 0], start, j, generator)
            for name, value in step.items():
                outputs[name][:, j] = torch.where(done, 0, value).to(
                    outputs[name].dtype
                )
            done = done | (step["mode"] == EOS)
            if bool(done.all()):
                break
            previous = self.steps(step)
            start = start + step["act_duration"] + step["trip_duration"]
        return outputs


class PosteriorEncoder(nn.Module):
    def __init__(
        self,
        plan_spec: dict[str, Any],
        hidden_size: int,
        latent_dim: int,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        """q(z | plan, labels): a transformer encoder over the plan's steps
        (each embedded with its start time and position) and a summary token
        from the label embedding; the summary's output gives (mu, log_var)."""
        super().__init__()
        h = hidden_size
        self.day = float(plan_spec["day"])
        self.steps = StepEmbedding(plan_spec, h)
        self.time = nn.Linear(TIME_FEATURES, h)
        self.position = nn.Parameter(
            0.02 * torch.randn(int(plan_spec["max_length"]), h)
        )
        self.summary = nn.Linear(h, h)
        layer = nn.TransformerEncoderLayer(
            h,
            heads,
            4 * h,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(h), enable_nested_tensor=False
        )
        self.mu = nn.Linear(h, latent_dim)
        self.log_var = nn.Linear(h, latent_dim)

    def forward(
        self, plan: dict[str, Tensor], embedded: Tensor
    ) -> tuple[Tensor, Tensor]:
        start = step_starts(plan)
        x = (
            self.steps(plan)
            + self.time(time_features((start / self.day).clamp(0, 1)))
            + self.position
        )
        summary = self.summary(embedded).unsqueeze(1)
        padding = torch.cat(
            (
                torch.zeros(len(x), 1, dtype=torch.bool, device=x.device),
                plan["mask"] == 0,
            ),
            dim=1,
        )
        out = self.encoder(torch.cat((summary, x), dim=1), src_key_padding_mask=padding)
        return self.mu(out[:, 0]), self.log_var(out[:, 0])
