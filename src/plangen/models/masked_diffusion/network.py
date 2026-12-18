"""Masked (absorbing-state) discrete diffusion over plans, after DiaryBridge
(Jutras-Dube et al., "Masked Diffusion for Travel Diaries Synthesis",
arXiv:2610.17109), reduced to one person's day and conditioned on labels.

A plan is one fixed-length token sequence: a length token (the number of
activities, the paper's count token) then, for each of `max_length` steps,

    act, zone, mode, departure, distance, trip duration

where departure is the minute the step's trip leaves (binned by
`departure_bin`, as the paper bins departure times) and distance and trip
duration use the encoder's bins. Token 0 of every field is padding (steps
after the plan) or "not applicable" (the trip fields of the last activity,
whose mode is "none"); each field has its own [MASK] token.

Training masks every token independently with probability t ~ U(0, 1) and
scores the masked ones (cross-entropy weighted 1 / t: the masked diffusion
NELBO with a linear schedule). A bidirectional transformer sees the label
tokens (never masked: the paper's clamping of observed values) and the
partly masked plan.

Sampling is the paper's count-first sampler: draw the length first, set the
padding and the last step's trip fields it implies, then unmask the rest over
`sampling_steps` reverse steps (each masked token unmasked with probability
(t - s) / t, never re-masked; 0: their limit, one token per plan per step),
with legality masks (no padding inside the plan, a trip on every step but the
last). In "step" mode (`tokens`) a step's fields share one transformer
position, each still masked and predicted on its own; "field" is the paper's
one position per token. Unlike the paper, departures and trip durations are also masked to what fits between the times already
unmasked (`time_constraints`), and the drawn times are walked forward so the
plan lasts exactly the day (`repaired` records the plans that changed).
"""

import math
from dataclasses import asdict
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from plangen.config import MaskedDiffusionConfig, coerce
from plangen.encoding.plan import EOS
from plangen.models.labels import LabelSpecs, LabelTokens, label_spec
from plangen.models.sampler import Sampler
from plangen.models.steps import (
    MASKED,
    TIME_FEATURES,
    gumbel_argmax,
    head,
    step_starts,
    time_features,
    to_bins,
    uniform,
)

# per-step fields, in token order; "act_duration" is the departure time token
# (named for the loss term it reports under)
STEP_FIELDS = ("act", "zone", "mode", "act_duration", "distance", "trip_duration")
BINNED = ("act_duration", "distance", "trip_duration")
TRIP_FIELDS = ("mode", "act_duration", "distance", "trip_duration")
ACT, ZONE, MODE, DEPARTURE, DISTANCE, TRIP = range(len(STEP_FIELDS))


class MaskedDiffusionNet(Sampler):
    trip_edges: Tensor
    distance_edges: Tensor
    offsets: Tensor
    mask_tokens: Tensor
    # plans whose drawn times were moved to fit the day, by the last `sample`
    repaired: Tensor | None = None

    def __init__(
        self,
        plan_spec: dict[str, Any],
        label_specs: LabelSpecs,
        config: MaskedDiffusionConfig | dict | None = None,
    ) -> None:
        """
        Args:
            plan_spec (dict): From `PlanEncoder.model_spec`.
            label_specs (list[dict]): From `TableEncoder.embed_specs`.
            config (MaskedDiffusionConfig): Architecture and sampler.
        """
        super().__init__()
        specs = [label_spec(s) for s in label_specs]
        cfg = coerce(MaskedDiffusionConfig, config)
        self.cfg = cfg
        self.kwargs = {
            "plan_spec": plan_spec,
            "label_specs": specs,
            "config": asdict(cfg),
        }
        sizes = plan_spec["vocab_sizes"]
        edges = plan_spec["edges"]
        self.max_length = int(plan_spec["max_length"])
        self.day = int(plan_spec["day"])
        self.uniform_times = plan_spec.get("time_sampling", "edge") == "uniform"
        self.width = int(cfg.departure_bin)
        self.departure_bins = math.ceil(self.day / self.width)
        self.register_buffer(
            "trip_edges",
            torch.tensor(edges["trip_duration"], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "distance_edges",
            torch.tensor(edges["distance"], dtype=torch.float32),
            persistent=False,
        )
        self.min_trip = float(edges["trip_duration"][0])
        # classes of each field (token 0: padding / not applicable)
        self.classes = {
            "act": int(sizes["act"]),
            "zone": int(sizes["zone"]),
            "mode": int(sizes["mode"]),
            "act_duration": 1 + self.departure_bins,
            "distance": 1 + len(edges["distance"]) - 1,
            "trip_duration": 1 + len(edges["trip_duration"]) - 1,
        }
        # one embedding table: the length token's classes and [MASK], then
        # each field's
        n_fields = len(STEP_FIELDS)
        counts = [self.max_length, *self.classes.values()]
        starts = torch.cumsum(torch.tensor([0] + [c + 1 for c in counts[:-1]]), 0)
        self.n_tokens = 1 + self.max_length * n_fields
        kind = torch.cat(
            (torch.zeros(1), torch.arange(1, n_fields + 1).repeat(self.max_length))
        ).long()
        self.kind: Tensor
        self.register_buffer("kind", kind, persistent=False)
        self.register_buffer("offsets", starts[kind], persistent=False)
        self.register_buffer(
            "mask_tokens", torch.tensor(counts)[kind], persistent=False
        )

        d = cfg.d_model
        self.labels = LabelTokens(
            specs, d, cfg.numeric_embedding, cfg.numeric_hidden, cfg.periodic_sigma
        )
        self.null = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.tokens = nn.Embedding(sum(c + 1 for c in counts), d)
        self.kind_embedding = nn.Parameter(0.02 * torch.randn(n_fields + 1, d))
        step = torch.cat(
            (
                torch.zeros(1),
                torch.arange(self.max_length).repeat_interleave(n_fields) + 1,
            )
        ).long()
        self.step_index: Tensor
        self.register_buffer("step_index", step, persistent=False)
        self.position = nn.Parameter(0.02 * torch.randn(self.max_length + 1, d))
        # ordinal value of binned tokens (and the length), so neighbouring
        # bins start close
        self.ordinal = nn.Linear(TIME_FEATURES, d)
        self.dropout = nn.Dropout(cfg.dropout)
        self.per_step = cfg.tokens == "step"
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                cfg.n_heads,
                cfg.ff_mult * d,
                cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            cfg.n_layers,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )
        self.heads = nn.ModuleDict(
            {"length": head(d, self.max_length)}
            | {name: head(d, n) for name, n in self.classes.items()}
        )

    # ------------------------------------------------------------ encoding

    def encode(self, plan: dict[str, Tensor]) -> Tensor:
        """Encoded plans (see `PlanEncoder.encode`) -> tokens [N, T]."""
        mask = plan["mask"].bool()
        mode = plan["mode"].long()
        trip = mask & (mode != EOS)
        start = step_starts(plan)
        departure = (start + plan["act_duration"].float()).clamp(0, self.day - 1)
        bins = {
            "act_duration": torch.div(departure, self.width, rounding_mode="floor")
            .long()
            .clamp(0, self.departure_bins - 1),
            "distance": to_bins(plan["distance"], self.distance_edges),
            "trip_duration": to_bins(plan["trip_duration"], self.trip_edges),
        }
        fields = [plan["act"].long(), plan["zone"].long(), mode]
        fields += [torch.where(trip, bins[name] + 1, 0) for name in BINNED]
        steps = torch.stack(fields, dim=-1).flatten(1)
        length = (mask.sum(1) - 1).clamp(min=0)
        return torch.cat((length.unsqueeze(1), steps), dim=1)

    # ------------------------------------------------------------ network

    def memory(self, labels: Tensor) -> Tensor:
        """Label tokens plus the null token [N, n_labels + 1, d]."""
        tokens = self.labels(labels)
        null = self.null.expand(len(labels), -1, -1).to(tokens.dtype)
        return torch.cat((tokens, null), dim=1)

    def hidden(self, memory: Tensor, x: Tensor) -> Tensor:
        """States of the (partly masked) tokens [N, T], attending to each other
        and the label tokens: [N, T, d] (one per token), or with `tokens:
        step` [N, 1 + L, d] (the length, then one per step: the sum of its
        fields' embeddings)."""
        known = (x != self.mask_tokens) & ((x > 0) | (self.kind == 0))
        scale = (self.mask_tokens - 1).clamp(min=1).float()
        value = time_features((x.float() / scale).clamp(0, 1))
        ordinal_kind = (self.kind == 0) | (self.kind > DEPARTURE)
        ordinal = self.ordinal(value) * (known & ordinal_kind).unsqueeze(-1)
        h = self.tokens(x + self.offsets) + ordinal
        if self.per_step:
            steps = h[:, 1:].unflatten(1, (self.max_length, len(STEP_FIELDS)))
            h = torch.cat((h[:, :1], steps.sum(2)), dim=1) + self.position
        else:
            h = h + self.kind_embedding[self.kind] + self.position[self.step_index]
        m = memory.shape[1]
        out = self.encoder(self.dropout(torch.cat((memory, h.to(memory.dtype)), 1)))
        return out[:, m:]

    def logits(self, hidden: Tensor) -> dict[str, Tensor]:
        """Per-field logits: length [N, L], step fields [N, L, classes]."""
        out = {"length": self.heads["length"](hidden[:, 0]).float()}
        if self.per_step:
            steps = hidden[:, 1:]
            for name in STEP_FIELDS:
                out[name] = self.heads[name](steps).float()
            return out
        n_fields = len(STEP_FIELDS)
        fields = hidden[:, 1:].unflatten(1, (self.max_length, n_fields))
        for f, name in enumerate(STEP_FIELDS):
            out[name] = self.heads[name](fields[:, :, f]).float()
        return out

    def forward(
        self, labels: Tensor, plan: dict[str, Tensor], min_t: float = 1e-3
    ) -> dict[str, Tensor]:
        """Masked diffusion NELBO terms of encoded plans, per field [N]
        ("length" and the step fields)."""
        x0 = self.encode(plan)
        n = len(x0)
        # stratified masking levels (lower variance than independent draws)
        u = (
            torch.rand(1, device=x0.device) + torch.arange(n, device=x0.device) / n
        ) % 1
        t = min_t + (1 - min_t) * u
        masked = torch.rand(x0.shape, device=x0.device) < t.unsqueeze(1)
        x = torch.where(masked, self.mask_tokens, x0)
        logits = self.logits(self.hidden(self.memory(labels), x))
        weight = masked.float() / t.unsqueeze(1)
        out = {
            "length": F.cross_entropy(logits["length"], x0[:, 0], reduction="none")
            * weight[:, 0]
        }
        n_fields = len(STEP_FIELDS)
        targets = x0[:, 1:].unflatten(1, (self.max_length, n_fields))
        weights = weight[:, 1:].unflatten(1, (self.max_length, n_fields))
        for f, name in enumerate(STEP_FIELDS):
            nll = F.cross_entropy(
                logits[name].transpose(1, 2), targets[:, :, f], reduction="none"
            )
            out[name] = (nll * weights[:, :, f]).sum(-1)
        return out

    # ------------------------------------------------------------ sampling

    def sample(
        self, labels: Tensor, generator: torch.Generator | None = None
    ) -> dict[str, Tensor]:
        """One plan per row of encoded labels [N, n_labels]: act, zone, mode,
        act_duration, trip_duration and distance [N, L], padded (0) after each
        plan's last step. Sets `repaired` [N]: plans whose drawn times had to
        be moved to fit the day."""
        n, device = len(labels), labels.device
        n_fields = len(STEP_FIELDS)
        t = self.cfg.temperature
        memory = self.memory(labels)
        x = self.mask_tokens.expand(n, -1).clone()
        # count first: the length, from the labels alone
        logits = self._predict(memory, x)
        length = gumbel_argmax(logits["length"], t, generator) + 1
        x[:, 0] = length - 1
        steps = x[:, 1:].view(n, self.max_length, n_fields)
        position = torch.arange(self.max_length, device=device)
        padding = position.unsqueeze(0) >= length.unsqueeze(1)
        steps[padding] = 0
        last = position.unsqueeze(0) == (length - 1).unsqueeze(1)
        trip_columns = torch.tensor([MODE, DEPARTURE, DISTANCE, TRIP], device=device)
        steps[:, :, trip_columns] = torch.where(
            last.unsqueeze(-1), 0, steps[:, :, trip_columns]
        )

        total = self.cfg.sampling_steps
        for k in range(total if total > 0 else self.n_tokens):
            masked = x == self.mask_tokens
            if not bool(masked.any()):
                break
            draws = uniform(x.float(), generator)
            if total > 0:
                p = 1 / (total - k)  # (t - s) / t with t = 1 - k / K
                chosen = masked & (draws < p)
                if k == total - 1:
                    chosen = masked
            else:
                # the limit of many steps: one masked token per plan, at random
                first = draws.masked_fill(~masked, -1).argmax(1, keepdim=True)
                chosen = torch.zeros_like(masked).scatter_(1, first, True) & masked
            if not bool(chosen.any()):
                continue
            logits = self._predict(memory, x)
            steps = x[:, 1:].view(n, self.max_length, n_fields)
            picked = chosen[:, 1:].view(n, self.max_length, n_fields)
            allowed = self._allowed(steps)
            for f, name in enumerate(STEP_FIELDS):
                where = picked[:, :, f]
                if not bool(where.any()):
                    continue
                field_logits = logits[name].masked_fill(~allowed[name], MASKED)
                drawn = gumbel_argmax(field_logits[where], t, generator)
                column = steps[:, :, f]
                column[where] = drawn
        steps = x[:, 1:].view(n, self.max_length, n_fields)
        return self._values(steps, length, generator)

    def _predict(self, memory: Tensor, x: Tensor) -> dict[str, Tensor]:
        """Logits of every token given the tokens so far (in bfloat16 on GPU:
        sampling runs the network once per reverse step)."""
        cuda = x.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            return self.logits(self.hidden(memory, x))

    def _allowed(self, steps: Tensor) -> dict[str, Tensor]:
        """Legal classes of each field at each step [N, L, classes], given the
        tokens so far [N, L, fields] (masked or not)."""
        n, length, _ = steps.shape
        allowed = {
            name: torch.ones(n, length, c, dtype=torch.bool, device=steps.device)
            for name, c in self.classes.items()
        }
        # tokens still masked are inside the plan and, for trip fields, on a
        # step with a trip: no padding or "not applicable"
        for name in STEP_FIELDS:
            allowed[name][..., 0] = False
        if not self.cfg.time_constraints:
            return allowed
        w = self.width
        dep = steps[:, :, DEPARTURE]
        trip = steps[:, :, TRIP]
        dep_known = (dep > 0) & (dep <= self.departure_bins)
        trip_known = (trip > 0) & (trip < self.classes["trip_duration"])
        dep_lo = ((dep - 1).clamp(min=0) * w).float()
        trip_lo = self.trip_edges[(trip - 1).clamp(0, len(self.trip_edges) - 2)]
        trip_lo = torch.where(trip_known, trip_lo, self.min_trip)
        inf = float(self.day) * 4
        # earliest arrival after each known departure; the latest a departure
        # can be before each known one
        arrival = torch.where(dep_known, dep_lo + trip_lo, -inf)
        before = torch.where(dep_known, dep_lo + w - 1, inf)
        lower = _exclusive_cummax(arrival).clamp(min=0)
        upper = _exclusive_cummin(before).clamp(max=float(self.day))
        # departures: bins between the lower bound and the next departure
        # (less a minimum trip)
        lo_bin = torch.div(lower, w, rounding_mode="floor")
        hi_bin = torch.div(upper - self.min_trip, w, rounding_mode="floor")
        lo_bin = lo_bin.clamp(0, self.departure_bins - 1)
        hi_bin = torch.maximum(hi_bin.clamp(0, self.departure_bins - 1), lo_bin)
        b = torch.arange(self.departure_bins, device=steps.device)
        allowed["act_duration"][..., 1:] = (b >= lo_bin.unsqueeze(-1)) & (
            b <= hi_bin.unsqueeze(-1)
        )
        # trips: arriving by the next known departure (or the end of the day)
        start = torch.where(dep_known, dep_lo, lower)
        cap = (upper - start).clamp(min=self.min_trip)
        allowed["trip_duration"][..., 1:] = (
            self.trip_edges[:-1] <= cap.unsqueeze(-1) + 1e-3
        )
        allowed["trip_duration"][..., 1] = True
        return allowed

    def _values(
        self, steps: Tensor, length: Tensor, generator: torch.Generator | None
    ) -> dict[str, Tensor]:
        """Tokens [N, L, fields] -> plan outputs: times drawn within their bins,
        then walked forward so each plan lasts exactly the day."""
        n, device = len(steps), steps.device
        w = self.width
        dep_bin = (steps[:, :, DEPARTURE] - 1).clamp(min=0).float()
        departure = dep_bin * w
        k = (steps[:, :, TRIP] - 1).clamp(0, len(self.trip_edges) - 2)
        lo, hi = self.trip_edges[k], self.trip_edges[k + 1]
        trip_minutes = lo
        k_dist = (steps[:, :, DISTANCE] - 1).clamp(0, len(self.distance_edges) - 2)
        d_lo = self.distance_edges[k_dist].log()
        d_hi = self.distance_edges[k_dist + 1].log()
        distance = torch.exp(d_lo + uniform(d_lo, generator) * (d_hi - d_lo))
        if self.uniform_times:
            departure = departure + torch.floor(uniform(departure, generator) * w)
            trip_minutes = lo + torch.floor(uniform(lo, generator) * (hi - lo))
        departure = departure.clamp(max=self.day - 1)

        trips = length - 1
        arrival = torch.zeros(n, device=device)
        act_duration = torch.zeros_like(departure)
        trip_duration = torch.zeros_like(departure)
        repaired = torch.zeros(n, dtype=torch.bool, device=device)
        for j in range(self.max_length):
            has_trip = j < trips
            rest = (trips - j - 1).clamp(min=0).float()
            dep = torch.maximum(departure[:, j], arrival)
            dep = torch.minimum(dep, self.day - (rest + 1) * self.min_trip)
            dur = trip_minutes[:, j].clamp(min=self.min_trip)
            dur = torch.minimum(dur, self.day - dep - rest * self.min_trip)
            changed = (dep != departure[:, j]) | (dur != trip_minutes[:, j])
            repaired |= has_trip & changed
            act_duration[:, j] = torch.where(
                has_trip, dep - arrival, torch.where(trips == j, self.day - arrival, 0)
            )
            trip_duration[:, j] = torch.where(has_trip, dur, 0)
            arrival = torch.where(has_trip, dep + dur, arrival)
        self.repaired = repaired
        inside = torch.arange(self.max_length, device=device) < length.unsqueeze(1)
        with_trip = torch.arange(self.max_length, device=device) < trips.unsqueeze(1)
        return {
            "act": torch.where(inside, steps[:, :, ACT], 0),
            "zone": torch.where(inside, steps[:, :, ZONE], 0),
            "mode": torch.where(with_trip, steps[:, :, MODE], EOS),
            "act_duration": act_duration,
            "distance": torch.where(with_trip, distance, 0.0),
            "trip_duration": trip_duration,
        }


def _exclusive_cummax(values: Tensor) -> Tensor:
    """Running maximum over earlier positions [N, L] (the first: -inf)."""
    shifted = torch.cat((torch.full_like(values[:, :1], -math.inf), values[:, :-1]), 1)
    return shifted.cummax(1).values


def _exclusive_cummin(values: Tensor) -> Tensor:
    """Running minimum over later positions [N, L] (the last: +inf)."""
    flipped = _exclusive_cummax(-values.flip(1))
    return (-flipped).flip(1)
