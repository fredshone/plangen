"""Autoregressive transformer over plan steps (the E1 encoding).

A causal transformer decoder: position j is fed the previous step's values (a
learned start vector at j = 0) and step j's start time, attends (masked) to
the earlier positions and cross-attends to one token per label. Its state
predicts step j through the shared `StepHeads` chain

    act -> zone -> mode -> activity duration -> distance -> trip duration

with duration bins masked to the rest of the day. There is no latent: all
variety comes from sampling.

With `conditioning: prefix` the model is decoder-only instead: the label
tokens lead one sequence, attending to each other, and each step attends to
them and to earlier steps (no cross-attention).
"""

from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor, nn

from plangen.config import ARConfig, coerce
from plangen.encoding.plan import EOS
from plangen.models.labels import LabelSpecs, LabelTokens, label_spec
from plangen.models.sampler import Sampler
from plangen.models.steps import (
    TIME_FEATURES,
    StepEmbedding,
    StepHeads,
    empty_outputs,
    step_starts,
    time_features,
)


class ARTransformerNet(Sampler):
    causal: Tensor

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        config: ARConfig | dict | None = None,
    ) -> None:
        """
        Args:
            plan_spec (dict): From `PlanEncoder.model_spec`.
            label_specs (list[dict]): From `TableEncoder.embed_specs`.
            config (ARConfig): Architecture.
        """
        super().__init__()
        specs = [label_spec(s) for s in label_specs]
        cfg = coerce(ARConfig, config)
        self.kwargs = {
            "plan_spec": plan_spec,
            "label_specs": specs,
            "config": asdict(cfg),
        }
        self.max_length = int(plan_spec["max_length"])
        self.day = float(plan_spec["day"])
        d = cfg.d_model
        self.labels = LabelTokens(
            specs, d, cfg.numeric_embedding, cfg.numeric_hidden, cfg.periodic_sigma
        )
        self.label_encoder: nn.TransformerEncoder | None = None
        if cfg.label_layers > 0:
            self.label_encoder = nn.TransformerEncoder(
                self._layer(nn.TransformerEncoderLayer, cfg),
                cfg.label_layers,
                norm=nn.LayerNorm(d),
                enable_nested_tensor=False,
            )
        # always-present memory token (attention sink; works with no labels)
        self.null = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.steps = StepEmbedding(plan_spec, d)
        self.start_step = nn.Parameter(0.02 * torch.randn(d))
        self.time = nn.Linear(TIME_FEATURES, d)
        self.position = nn.Parameter(0.02 * torch.randn(self.max_length, d))
        self.dropout = nn.Dropout(cfg.dropout)
        self.prefix = cfg.conditioning == "prefix"
        self.decoder: nn.Module
        if self.prefix:
            self.decoder = nn.TransformerEncoder(
                self._layer(nn.TransformerEncoderLayer, cfg),
                cfg.n_layers,
                norm=nn.LayerNorm(d),
                enable_nested_tensor=False,
            )
        else:
            self.decoder = nn.TransformerDecoder(
                self._layer(nn.TransformerDecoderLayer, cfg),
                cfg.n_layers,
                norm=nn.LayerNorm(d),
            )
        self.register_buffer(
            "causal",
            torch.ones(self.max_length, self.max_length, dtype=torch.bool).triu(1),
            persistent=False,
        )
        self.heads = StepHeads(plan_spec, d, cfg.temperature, cfg.heads)
        self.label_skip: nn.Module | None = None
        if cfg.label_skip:
            skip = nn.Linear(d, d)
            nn.init.zeros_(skip.weight)
            nn.init.zeros_(skip.bias)
            self.label_skip = nn.Sequential(nn.LayerNorm(d), skip)

    @staticmethod
    def _layer(kind: Any, cfg: ARConfig) -> Any:
        return kind(
            cfg.d_model,
            cfg.n_heads,
            cfg.ff_mult * cfg.d_model,
            cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def memory(self, labels: Tensor) -> Tensor:
        """Label tokens plus the null token [N, n_labels + 1, d_model]."""
        tokens = self.labels(labels)
        if self.label_encoder is not None and tokens.shape[1]:
            tokens = self.label_encoder(tokens)
        null = self.null.expand(len(labels), -1, -1).to(tokens.dtype)
        return torch.cat((tokens, null), dim=1)

    def hidden(self, previous: Tensor, start: Tensor, memory: Tensor) -> Tensor:
        """Decoder states [N, S, d] of the first S positions, fed the embedded
        previous steps [N, S, d] (the start vector first) and the steps' start
        minutes [N, S]."""
        s = previous.shape[1]
        x = (
            previous
            + self.time(time_features((start / self.day).clamp(0, 1)))
            + self.position[:s]
        )
        mask = self.causal[:s, :s]
        if not self.prefix:
            out = self.decoder(
                self.dropout(x), memory, tgt_mask=mask, tgt_is_causal=True
            )
        else:
            # labels attend to labels; steps to labels and earlier steps
            m = memory.shape[1]
            full = torch.zeros(m + s, m + s, dtype=torch.bool, device=x.device)
            full[:m, m:] = True
            full[m:, m:] = mask
            out = self.decoder(self.dropout(torch.cat((memory, x), dim=1)), mask=full)[
                :, m:
            ]
        if self.label_skip is not None:
            out = out + self.label_skip(memory.mean(1)).unsqueeze(1)
        return out

    def forward(self, labels: Tensor, plan: dict[str, Tensor]) -> dict[str, Tensor]:
        """Teacher-forced NLL of encoded plans, per field [N]."""
        start = step_starts(plan)
        embedded = self.steps(plan)
        start_step = self.start_step.expand(len(labels), 1, -1).to(embedded.dtype)
        previous = torch.cat((start_step, embedded[:, :-1]), dim=1)
        hidden = self.hidden(previous, start, self.memory(labels))
        return self.heads.nll(hidden, plan, start)

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        """One plan per row of encoded labels [N, n_labels]: act, zone, mode,
        act_duration, trip_duration and distance [N, L], padded (0) after each
        plan's last step."""
        n, device = len(labels), labels.device
        memory = self.memory(labels)
        outputs = empty_outputs(n, self.max_length, device)
        previous = [self.start_step.expand(n, -1)]
        starts = [torch.zeros(n, device=device)]
        done = torch.zeros(n, dtype=torch.bool, device=device)
        for j in range(self.max_length):
            hidden = self.hidden(
                torch.stack(previous, 1), torch.stack(starts, 1), memory
            )[:, -1]
            step = self.heads.sample(hidden, starts[-1], j, generator)
            for name, value in step.items():
                outputs[name][:, j] = torch.where(done, 0, value).to(
                    outputs[name].dtype
                )
            done = done | (step["mode"] == EOS)
            if bool(done.all()):
                break
            previous.append(self.steps(step))
            starts.append(starts[-1] + step["act_duration"] + step["trip_duration"])
        return outputs
