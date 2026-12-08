"""Autoregressive RNN over plan steps (the E1 encoding).

A GRU or LSTM: its initial state comes from the label embedding, and at
position j it is fed the previous step's values (a learned start vector at
j = 0), step j's start time and the label embedding again (label injection).
Its states predict each step through the shared `StepHeads`, so durations are
masked to the rest of the day as in the other models. There is no latent:
all variety comes from sampling. The CVAE's decoder without z, as a cheaper
alternative to the transformer's attention over earlier steps.
"""

from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor, nn

from plangen.config import ARRNNConfig, coerce
from plangen.encoding.plan import EOS
from plangen.models.labels import LabelAttention, LabelEncoder, LabelSpecs, label_spec
from plangen.models.sampler import Sampler
from plangen.models.steps import (
    TIME_FEATURES,
    StepEmbedding,
    StepHeads,
    empty_outputs,
    step_starts,
    time_features,
)

State = Tensor | tuple[Tensor, Tensor]


class ARRNNNet(Sampler):
    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        config: ARRNNConfig | dict | None = None,
    ) -> None:
        """
        Args:
            plan_spec (dict): From `PlanEncoder.model_spec`.
            label_specs (list[dict]): From `TableEncoder.embed_specs`.
            config (ARRNNConfig): Architecture.
        """
        super().__init__()
        specs = [label_spec(s) for s in label_specs]
        cfg = coerce(ARRNNConfig, config)
        self.kwargs = {
            "plan_spec": plan_spec,
            "label_specs": specs,
            "config": asdict(cfg),
        }
        self.max_length = int(plan_spec["max_length"])
        self.day = float(plan_spec["day"])
        self.layers = cfg.layers
        self.cell = cfg.cell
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
        states = 2 if cfg.cell == "lstm" else 1
        self.init_state = nn.Linear(h, states * self.layers * h)
        self.condition = nn.Linear(h, h)
        self.steps = StepEmbedding(plan_spec, h)
        self.start_step = nn.Parameter(0.02 * torch.randn(h))
        self.time = nn.Linear(TIME_FEATURES, h)
        self.position = nn.Parameter(0.02 * torch.randn(self.max_length, h))
        self.norm = nn.LayerNorm(h)
        self.dropout = nn.Dropout(cfg.dropout)
        rnn = nn.LSTM if cfg.cell == "lstm" else nn.GRU
        self.rnn = rnn(
            h,
            h,
            self.layers,
            batch_first=True,
            dropout=cfg.dropout if self.layers > 1 else 0.0,
        )
        self.heads = StepHeads(plan_spec, h, cfg.temperature)

    def initial(self, labels: Tensor) -> tuple[Tensor, State]:
        """The per-step condition [N, hidden] and initial RNN state."""
        embedded = self.label_encoder(labels)
        state = torch.tanh(self.init_state(embedded))
        state = state.view(len(labels), -1, self.layers, self.hidden_size)
        parts = state.permute(1, 2, 0, 3).contiguous().unbind(0)
        initial: State = (parts[0], parts[1]) if self.cell == "lstm" else parts[0]
        return self.condition(embedded), initial

    def inputs(
        self, previous: Tensor, start: Tensor, condition: Tensor, offset: int = 0
    ) -> Tensor:
        """RNN inputs [N, S, hidden] at positions offset.. from the embedded
        previous steps [N, S, hidden] and start minutes [N, S]."""
        s = previous.shape[1]
        x = (
            previous
            + self.time(time_features((start / self.day).clamp(0, 1)))
            + self.position[offset : offset + s]
            + condition.unsqueeze(1)
        )
        return self.dropout(self.norm(x))

    def forward(self, labels: Tensor, plan: dict[str, Tensor]) -> dict[str, Tensor]:
        """Teacher-forced NLL of encoded plans, per field [N]."""
        start = step_starts(plan)
        steps = self.steps(plan)
        start_step = self.start_step.expand(len(labels), 1, -1).to(steps.dtype)
        previous = torch.cat((start_step, steps[:, :-1]), dim=1)
        condition, state = self.initial(labels)
        hidden, _ = self.rnn(self.inputs(previous, start, condition), state)
        return self.heads.nll(hidden, plan, start)

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        """One plan per row of encoded labels [N, n_labels]: act, zone, mode,
        act_duration, trip_duration and distance [N, L], padded (0) after each
        plan's last step."""
        n, device = len(labels), labels.device
        condition, state = self.initial(labels)
        outputs = empty_outputs(n, self.max_length, device)
        previous = self.start_step.expand(n, -1)
        start = torch.zeros(n, device=device)
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for j in range(self.max_length):
            x = self.inputs(previous.unsqueeze(1), start.unsqueeze(1), condition, j)
            hidden, state = self.rnn(x, state)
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
