"""Plan steps (the E1 encoding, see `plangen.encoding.plan`) for any model.

A model turns the plan so far into one hidden state per step; everything
step-specific is here, so models differ only in how they make those states:

- `StepEmbedding`: a step's values -> a vector (a model's input);
- `StepHeads`: a state -> the step's values, as a chain within the step

      act -> zone -> mode -> activity duration -> distance -> trip duration

  each conditioned on the state and the values before it. Mode 0 ("no trip")
  ends the plan: that activity lasts the rest of the day and has no trip.

Durations and distances are categoricals over the encoder's bins. Bins that
would overrun the day are masked, given the step's start: a trip is allowed
only if at least a minimum trip fits; the activity before a trip leaves room
for it; the trip ends by the end of the day. So every sampled plan lasts
exactly the day, and training scores the same masked distributions.
"""

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from plangen.config import HeadsConfig, PlanLossConfig, coerce
from plangen.encoding.plan import EOS, log_edges
from plangen.models.losses import person_mean

# Fourier frequencies of time inputs
TIME_FREQUENCIES = 8
TIME_FEATURES = 1 + 2 * TIME_FREQUENCIES
# logit of masked values: finite, so a masked target gives a large loss rather
# than NaN (and zero-weight steps stay zero)
MASKED = -1e9
FIELDS = ("act", "zone", "mode", "act_duration", "distance", "trip_duration")


def time_features(t: Tensor) -> Tensor:
    """Values in [0, 1] [...] -> [..., TIME_FEATURES]: the value and sin/cos at
    1..TIME_FREQUENCIES cycles per unit."""
    k = torch.arange(1, TIME_FREQUENCIES + 1, device=t.device, dtype=t.dtype)
    angles = 2 * math.pi * t.unsqueeze(-1) * k
    return torch.cat((t.unsqueeze(-1), angles.sin(), angles.cos()), dim=-1)


def to_bins(values: Tensor, edges: Tensor) -> Tensor:
    """Bin index of values, bin k holding [edges[k], edges[k + 1]); values
    outside the edges go to the first or last bin."""
    index = torch.searchsorted(edges, values.float().contiguous(), right=True) - 1
    return index.clamp(0, len(edges) - 2)


def gumbel_argmax(
    logits: Tensor, temperature: float, generator: torch.Generator | None
) -> Tensor:
    """A draw from softmax(logits / temperature) [..., C] -> [...]. Uniforms
    are drawn on CPU, so a seeded generator gives the same samples on any
    device."""
    u = torch.rand(logits.shape, generator=generator).to(logits.device)
    gumbel = -torch.log(-torch.log(u.clamp(1e-10, 1 - 1e-7)))
    return (logits.float() / temperature + gumbel).argmax(-1)


def uniform(like: Tensor, generator: torch.Generator | None) -> Tensor:
    return torch.rand(like.shape, generator=generator).to(like.device)


def step_starts(plan: dict[str, Tensor]) -> Tensor:
    """Start minute of each step's activity [N, L]: the sum of the earlier
    steps' activity and trip durations."""
    total = plan["act_duration"].float() + plan["trip_duration"].float()
    return total.cumsum(1) - total


def head(d: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))


class StepEmbedding(nn.Module):
    def __init__(self, plan_spec: dict[str, Any], d: int) -> None:
        """A step's values -> [..., d]: summed embeddings of its act, zone and
        mode, plus a projection of its activity duration, trip duration and
        distance (Fourier features of each, scaled to [0, 1])."""
        super().__init__()
        sizes = plan_spec["vocab_sizes"]
        self.day = float(plan_spec["day"])
        self.max_distance = float(plan_spec["edges"]["distance"][-1])
        self.act = nn.Embedding(sizes["act"], d)
        self.zone = nn.Embedding(sizes["zone"], d)
        self.mode = nn.Embedding(sizes["mode"], d)
        self.values = nn.Linear(3 * TIME_FEATURES, d)

    def scaled(self, step: dict[str, Tensor]) -> Tensor:
        """Activity duration (share of the day), trip duration and distance (log
        scaled) in [0, 1], stacked [..., 3]."""
        act = step["act_duration"].float() / self.day
        trip = torch.log1p(step["trip_duration"].float()) / math.log1p(self.day)
        distance = torch.log1p(step["distance"].float()) / math.log1p(self.max_distance)
        return torch.stack((act, trip, distance), dim=-1).clamp(0, 1)

    def forward(self, step: dict[str, Tensor]) -> Tensor:
        features = time_features(self.scaled(step)).flatten(-2)
        return (
            self.act(step["act"].long())
            + self.zone(step["zone"].long())
            + self.mode(step["mode"].long())
            + self.values(features)
        )


class StepHeads(nn.Module):
    act_edges: Tensor
    trip_edges: Tensor
    distance_edges: Tensor
    speed_edges: Tensor
    _pad: Tensor

    def __init__(
        self,
        plan_spec: dict[str, Any],
        d: int,
        temperature: float = 1.0,
        heads: HeadsConfig | dict | None = None,
    ) -> None:
        """Output heads of one step, chained within the step (see module doc).

        `heads` (see `HeadsConfig`) picks how the binned fields are modelled
        (free logits or a mixture of logistics), training's target smoothing,
        and how a trip's duration and distance are drawn (with "speed" or
        "speed_last" a log-speed head replaces the trip duration or the
        distance head; its NLL is reported under the field it determines).
        """
        super().__init__()
        cfg = coerce(HeadsConfig, heads)
        self.cfg = cfg
        sizes = plan_spec["vocab_sizes"]
        edges = plan_spec["edges"]
        self.max_length = int(plan_spec["max_length"])
        self.day = float(plan_spec["day"])
        self.uniform_times = plan_spec.get("time_sampling", "edge") == "uniform"
        self.temperature = temperature
        all_edges = {
            "act_edges": edges["act_duration"],
            "trip_edges": edges["trip_duration"],
            "distance_edges": edges["distance"],
            "speed_edges": log_edges(cfg.speed_bins, cfg.min_speed, cfg.max_speed),
        }
        for name, values in all_edges.items():
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.float32), persistent=False
            )
        self.register_buffer("_pad", torch.tensor([EOS]), persistent=False)
        quantiles = None
        if cfg.distance_sampling == "empirical":
            if "distance_quantiles" not in plan_spec:
                raise ValueError("empirical distances need plan_spec quantiles")
            quantiles = torch.tensor(
                plan_spec["distance_quantiles"], dtype=torch.float32
            )
        self.quantiles: Tensor | None
        self.register_buffer("quantiles", quantiles, persistent=False)
        self.duration_tables: dict[str, tuple[Tensor, Tensor]] = {}
        if cfg.duration_sampling == "empirical":
            if "duration_quantiles" not in plan_spec:
                raise ValueError("empirical durations need plan_spec quantiles")
            for name, table in plan_spec["duration_quantiles"].items():
                self.register_buffer(
                    f"{name}_snap_edges",
                    torch.tensor(table["edges"], dtype=torch.float32),
                    persistent=False,
                )
                self.register_buffer(
                    f"{name}_snap_values",
                    torch.tensor(table["values"], dtype=torch.float32),
                    persistent=False,
                )
        self.min_trip = float(edges["trip_duration"][0])
        self.max_distance = float(edges["distance"][-1])
        self.log_distance_range = math.log(edges["distance"][-1] / edges["distance"][0])
        self.log_speed_range = math.log(cfg.max_speed / cfg.min_speed)
        self.act_head = head(d, sizes["act"])
        self.zone_head = head(d, sizes["zone"])
        self.mode_head = head(d, sizes["mode"])
        # binned fields: (edges buffer, transform of their values for mixtures)
        binned = {
            "act_duration": ("act_edges", torch.log1p),
            "distance": ("distance_edges", torch.log),
            "trip_duration": ("trip_edges", torch.log1p),
            "speed": ("speed_edges", torch.log),
        }
        used = {
            "duration": ("act_duration", "distance", "trip_duration"),
            "speed": ("act_duration", "distance", "speed"),
            "speed_last": ("act_duration", "trip_duration", "speed"),
        }[cfg.trip]
        self.binned = {name: binned[name] for name in used}
        self.field_heads = nn.ModuleDict()
        for name, (buffer, transform) in self.binned.items():
            bins = len(all_edges[buffer]) - 1
            if cfg.continuous == "categorical":
                self.field_heads[name] = head(d, bins)
            else:
                self.field_heads[name] = self._mixture_head(
                    d, transform(torch.tensor(all_edges[buffer], dtype=torch.float64))
                )
                # bin limits on the transformed scale; the outer ones open
                # (large finite values: infinities give NaN gradients)
                t = transform(torch.tensor(all_edges[buffer], dtype=torch.float64))
                t[0], t[-1] = -1e4, 1e4
                self.register_buffer(f"{name}_lo", t[:-1].float(), persistent=False)
                self.register_buffer(f"{name}_hi", t[1:].float(), persistent=False)
            if cfg.smoothing > 0 and (
                cfg.smooth_fields is None or name in cfg.smooth_fields
            ):
                k = torch.arange(bins, dtype=torch.float32)
                kernel = torch.exp(-0.5 * ((k[:, None] - k) / cfg.smoothing) ** 2)
                kernel = kernel * (kernel > 1e-3)
                self.register_buffer(f"{name}_kernel", kernel, persistent=False)
        self.act_in = nn.Embedding(sizes["act"], d)
        self.zone_in = nn.Embedding(sizes["zone"], d)
        self.mode_in = nn.Embedding(sizes["mode"], d)
        self.act_duration_in = nn.Linear(2 * TIME_FEATURES, d)
        if cfg.trip == "speed_last":
            self.trip_in = nn.Linear(TIME_FEATURES, d)
        else:
            self.distance_in = nn.Linear(TIME_FEATURES, d)
        self._register_load_state_dict_pre_hook(_rename_old_heads)

    def _mixture_head(self, d: int, t: Tensor) -> nn.Sequential:
        """A head giving K weights, locations and log scales (then, with
        residuals, one logit per bin), its locations spread over the
        transformed range at the start."""
        k = self.cfg.components
        residual = len(t) - 1 if self.cfg.continuous == "mixture_residual" else 0
        layers = head(d, 3 * k + residual)
        last = layers[-1]
        assert isinstance(last, nn.Linear)
        lo, hi = float(t[1]), float(t[-2])
        with torch.no_grad():
            last.weight.mul_(0.1)
            last.bias.zero_()
            last.bias[k : 2 * k] = torch.linspace(lo, hi, k)
            last.bias[2 * k :] = math.log(max(hi - lo, 1e-3) / k)
        return layers

    # ------------------------------------------------------------ chain parts

    def _act(self, hidden: Tensor) -> Tensor:
        return self.act_head(hidden).float().index_fill(-1, self._pad, MASKED)

    def _zone(self, ctx: Tensor) -> Tensor:
        # the unknown zone is a value like any other: where the data does not
        # record zones (e.g. NTS away from home) plans keep them unknown, as
        # imputed zones would be combinations the model never saw in training
        return self.zone_head(ctx).float().index_fill(-1, self._pad, MASKED)

    def _mode(self, ctx: Tensor, rest: Tensor, last: Tensor) -> Tensor:
        """Trips (modes > 0) only where a minimum trip fits and the step is not
        the last position."""
        logits = self.mode_head(ctx).float()
        no_trip = (rest < self.min_trip) | last
        trips = logits[..., 1:].masked_fill(no_trip.unsqueeze(-1), MASKED)
        return torch.cat((logits[..., :1], trips), dim=-1)

    def _logits(self, name: str, ctx: Tensor) -> Tensor:
        """Unmasked logits of a binned field [..., bins]."""
        out = self.field_heads[name](ctx).float()
        if self.cfg.continuous == "categorical":
            return out
        k = self.cfg.components
        w, mu, log_s = out[..., : 3 * k].split(k, -1)
        log_w = w.log_softmax(-1).unsqueeze(-1)
        inv = torch.exp(-log_s.clamp(-7, 7)).unsqueeze(-1)
        mu = mu.unsqueeze(-1)
        za = (getattr(self, f"{name}_lo") - mu) * inv
        zb = (getattr(self, f"{name}_hi") - mu) * inv
        # sigmoid(b) - sigmoid(a) = sigmoid(-a) - sigmoid(-b): use the side
        # where the bin is in the left tail, so the difference keeps precision
        flip = (za + zb) > 0
        lo = torch.where(flip, -zb, za)
        hi = torch.where(flip, -za, zb)
        log_hi = F.logsigmoid(hi)
        gap = (log_hi - F.logsigmoid(lo)).clamp(min=1e-12)
        log_p = log_hi + torch.log(-torch.expm1(-gap))
        log_mixture = torch.logsumexp(log_w + log_p, dim=-2)
        if self.cfg.continuous == "mixture_residual":
            return log_mixture + out[..., 3 * k :]
        return log_mixture

    def _budget(self, logits: Tensor, edges: Tensor, cap: Tensor) -> Tensor:
        """Mask bins whose lower edge exceeds `cap` (bin 0 never is)."""
        k = torch.arange(logits.shape[-1], device=logits.device)
        allowed = (edges[:-1] <= cap.unsqueeze(-1) + 1e-3) | (k == 0)
        return logits.masked_fill(~allowed, MASKED)

    def _speed_budget(self, logits: Tensor, distance: Tensor, cap: Tensor) -> Tensor:
        """Mask speed bins that cannot give a trip of at least the minimum
        duration and at most `cap` minutes over `distance` km (the first and
        last bins never are)."""
        k = torch.arange(logits.shape[-1], device=logits.device)
        slowest = (60 * distance / cap.clamp(min=self.min_trip)).unsqueeze(-1)
        fastest = (60 * distance / self.min_trip).unsqueeze(-1)
        edges = self.speed_edges
        allowed = (edges[1:] >= slowest * (1 - 1e-4)) | (k == len(edges) - 2)
        allowed = allowed & ((edges[:-1] <= fastest * (1 + 1e-4)) | (k == 0))
        return logits.masked_fill(~allowed, MASKED)

    def _duration_in(self, start: Tensor, act_duration: Tensor) -> Tensor:
        """The activity's duration and the trip's departure time (both shares
        of the day)."""
        times = torch.stack(
            ((act_duration / self.day), (start + act_duration) / self.day), -1
        ).clamp(0, 1)
        return self.act_duration_in(time_features(times).flatten(-2))

    def _distance_in(self, distance: Tensor) -> Tensor:
        lo = self.distance_edges[0]
        scaled = torch.log(distance.clamp(min=lo) / lo) / self.log_distance_range
        return self.distance_in(time_features(scaled.clamp(0, 1)))

    def _trip_in(self, trip_duration: Tensor) -> Tensor:
        scaled = torch.log1p(trip_duration) / math.log1p(self.day)
        return self.trip_in(time_features(scaled.clamp(0, 1)))

    def _nll(self, name: str, logits: Tensor, target: Tensor) -> Tensor:
        """Cross-entropy of masked logits [N, L, C] against bins [N, L],
        with the target spread over neighbouring allowed bins when smoothing."""
        log_p = logits.log_softmax(-1)
        if not hasattr(self, f"{name}_kernel"):
            return -log_p.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        q = getattr(self, f"{name}_kernel")[target] * (logits > MASKED / 2)
        q = q / q.sum(-1, keepdim=True).clamp(min=1e-12)
        return -(q * log_p).sum(-1)

    # ------------------------------------------------------------ training

    def nll(
        self, hidden: Tensor, plan: dict[str, Tensor], start: Tensor
    ) -> dict[str, Tensor]:
        """Teacher-forced NLL of every field, summed over each plan's steps
        [N] (the trip fields of a plan's last step are not scored).

        Args:
            hidden (Tensor): States [N, L, d], state j having seen steps < j.
            plan (dict): Encoded plans [N, L] (see `PlanEncoder.encode`).
            start (Tensor): Steps' start minutes [N, L] (`step_starts`).
        """
        trip_mode = self.cfg.trip
        act, zone, mode = (plan[k].long() for k in ("act", "zone", "mode"))
        act_duration = plan["act_duration"].float()
        distance = plan["distance"].float()
        trip_duration = plan["trip_duration"].float()
        mask = plan["mask"].float()
        trip = mask * (mode != EOS)
        rest = self.day - start
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        last = (positions == self.max_length - 1).expand_as(rest)
        speed = 60 * distance / trip_duration.clamp(min=self.min_trip)

        ctx = hidden
        logits = {"act": self._act(ctx)}
        ctx = ctx + self.act_in(act)
        logits["zone"] = self._zone(ctx)
        ctx = ctx + self.zone_in(zone)
        logits["mode"] = self._mode(ctx, rest, last)
        ctx = ctx + self.mode_in(mode)
        logits["act_duration"] = self._budget(
            self._logits("act_duration", ctx), self.act_edges, rest - self.min_trip
        )
        ctx = ctx + self._duration_in(start, act_duration)
        cap = rest - act_duration
        targets = {
            "act": act,
            "zone": zone,
            "mode": mode,
            "act_duration": to_bins(act_duration, self.act_edges),
        }
        # (field reported, head, target bins) of the trip's two values
        if trip_mode == "speed_last":
            logits["trip_duration"] = self._budget(
                self._logits("trip_duration", ctx), self.trip_edges, cap
            )
            ctx = ctx + self._trip_in(trip_duration)
            logits["distance"] = self._logits("speed", ctx)
            targets["trip_duration"] = to_bins(trip_duration, self.trip_edges)
            targets["distance"] = to_bins(speed, self.speed_edges)
            heads = {"trip_duration": "trip_duration", "distance": "speed"}
        else:
            logits["distance"] = self._logits("distance", ctx)
            ctx = ctx + self._distance_in(distance)
            targets["distance"] = to_bins(distance, self.distance_edges)
            if trip_mode == "speed":
                logits["trip_duration"] = self._speed_budget(
                    self._logits("speed", ctx), distance, cap
                )
                targets["trip_duration"] = to_bins(speed, self.speed_edges)
                heads = {"distance": "distance", "trip_duration": "speed"}
            else:
                logits["trip_duration"] = self._budget(
                    self._logits("trip_duration", ctx), self.trip_edges, cap
                )
                targets["trip_duration"] = to_bins(trip_duration, self.trip_edges)
                heads = {"distance": "distance", "trip_duration": "trip_duration"}
        heads["act_duration"] = "act_duration"
        weights = {
            "act": mask,
            "zone": mask,
            "mode": mask,
            "act_duration": trip,
            "distance": trip,
            "trip_duration": trip,
        }
        return {
            name: (
                self._nll(heads.get(name, name), logits[name], targets[name])
                * weights[name]
            ).sum(-1)
            for name in FIELDS
        }

    # ------------------------------------------------------------ sampling

    def sample(
        self,
        hidden: Tensor,
        start: Tensor,
        position: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Draw one step per row from states [N, d], given the steps' start
        minutes [N] and their position in the plan.

        Returns:
            dict: act, zone, mode (long) and act_duration, trip_duration
            (whole minutes) and distance (float) [N]. Without a trip the
            activity lasts the rest of the day and trip values are 0.
        """
        t = self.temperature
        rest = (self.day - start).clamp(min=0)
        last = torch.full_like(rest, position >= self.max_length - 1, dtype=torch.bool)
        act = gumbel_argmax(self._act(hidden), t * self._t("act"), generator)
        ctx = hidden + self.act_in(act)
        zone = gumbel_argmax(self._zone(ctx), t * self._t("zone"), generator)
        ctx = ctx + self.zone_in(zone)
        mode = gumbel_argmax(
            self._mode(ctx, rest, last), t * self._t("mode"), generator
        )
        trip = mode != EOS
        ctx = ctx + self.mode_in(mode)

        cap = rest - self.min_trip
        logits = self._budget(self._logits("act_duration", ctx), self.act_edges, cap)
        k = gumbel_argmax(logits, t * self._t("act_duration"), generator)
        act_duration = self._time_value(k, self.act_edges, cap, generator)
        if self.cfg.duration_sampling == "empirical":
            act_duration = torch.minimum(
                self._snap_duration("act_duration", act_duration, generator),
                cap.floor(),
            ).clamp(min=0)
        act_duration = torch.where(trip, act_duration, rest)
        ctx = ctx + self._duration_in(start, act_duration)
        cap = rest - act_duration

        if self.cfg.trip == "speed_last":
            logits = self._budget(
                self._logits("trip_duration", ctx), self.trip_edges, cap
            )
            k = gumbel_argmax(logits, t * self._t("trip_duration"), generator)
            trip_duration = self._trip_snap(
                self._time_value(k, self.trip_edges, cap, generator), cap, generator
            )
            ctx = ctx + self._trip_in(trip_duration)
            k = gumbel_argmax(
                self._logits("speed", ctx), t * self._t("speed"), generator
            )
            speed = self._log_value(k, self.speed_edges, generator)
            distance = (speed * trip_duration / 60).clamp(max=self.max_distance)
            distance = self._snap(distance)
        else:
            k = gumbel_argmax(
                self._logits("distance", ctx), t * self._t("distance"), generator
            )
            distance = self._snap(self._log_value(k, self.distance_edges, generator))
            ctx = ctx + self._distance_in(distance)
            if self.cfg.trip == "speed":
                logits = self._speed_budget(self._logits("speed", ctx), distance, cap)
                k = gumbel_argmax(logits, t * self._t("speed"), generator)
                speed = self._log_value(k, self.speed_edges, generator)
                minutes = torch.round(60 * distance / speed)
                trip_duration = self._trip_snap(minutes, cap, generator, derived=True)
            else:
                logits = self._budget(
                    self._logits("trip_duration", ctx), self.trip_edges, cap
                )
                k = gumbel_argmax(logits, t * self._t("trip_duration"), generator)
                trip_duration = self._trip_snap(
                    self._time_value(k, self.trip_edges, cap, generator),
                    cap,
                    generator,
                )
        zero = torch.zeros_like(rest)
        return {
            "act": act,
            "zone": zone,
            "mode": mode,
            "act_duration": act_duration,
            "distance": torch.where(trip, distance, zero),
            "trip_duration": torch.where(trip, trip_duration, zero),
        }

    def _t(self, field: str) -> float:
        """The sampling temperature multiplier of a field."""
        return float(self.cfg.temperatures.get(field, 1.0))

    def _snap_duration(
        self, name: str, minutes: Tensor, generator: torch.Generator | None
    ) -> Tensor:
        """With empirical durations, the training duration at the value's
        quantile within its coarse bin (whole minutes jittered uniformly
        within their minute first), else the value."""
        if self.cfg.duration_sampling != "empirical":
            return minutes
        edges = getattr(self, f"{name}_snap_edges")
        values = getattr(self, f"{name}_snap_values")
        k = to_bins(minutes, edges)
        lo, hi = edges[k], edges[k + 1]
        u = ((minutes - lo + uniform(minutes, generator)) / (hi - lo)).clamp(0, 1)
        q = values.shape[1]
        return values[k, (u * q).long().clamp(max=q - 1)]

    def _trip_snap(
        self,
        minutes: Tensor,
        cap: Tensor,
        generator: torch.Generator | None,
        derived: bool = False,
    ) -> Tensor:
        """A trip's duration (snapped, with empirical durations) between the
        minimum trip and `cap`; drawn bin values (not `derived` from a speed)
        are already in range, so pass unchanged without snapping."""
        if not derived and self.cfg.duration_sampling != "empirical":
            return minutes
        minutes = self._snap_duration("trip_duration", minutes, generator)
        return torch.minimum(minutes.clamp(min=self.min_trip), cap.floor()).clamp(
            min=min(self.min_trip, 1.0)
        )

    def _snap(self, distance: Tensor) -> Tensor:
        """With empirical distances, the training distance at the value's
        quantile within its bin (its log position), else the value."""
        if self.quantiles is None:
            return distance
        edges = self.distance_edges
        k = to_bins(distance.clamp(min=float(edges[0])), edges)
        lo, hi = edges[k].log(), edges[k + 1].log()
        u = ((distance.clamp(min=float(edges[0])).log() - lo) / (hi - lo)).clamp(0, 1)
        q = self.quantiles.shape[1]
        return self.quantiles[k, (u * q).long().clamp(max=q - 1)]

    def _log_value(
        self, k: Tensor, edges: Tensor, generator: torch.Generator | None
    ) -> Tensor:
        """A value drawn log-uniformly within bin k."""
        lo, hi = edges[k].log(), edges[k + 1].log()
        return torch.exp(lo + uniform(lo, generator) * (hi - lo))

    def _time_value(
        self,
        k: Tensor,
        edges: Tensor,
        cap: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Whole minutes in bin k: its lower edge, or (uniform) a minute drawn
        within it; at most `cap`, but never below the bin."""
        lo, hi = edges[k], edges[k + 1]
        value = lo
        if self.uniform_times:
            value = lo + torch.floor(uniform(lo, generator) * (hi - lo))
        return torch.maximum(torch.minimum(value, cap.floor()), lo.clamp(max=cap))


def _rename_old_heads(state_dict: dict[str, Any], prefix: str, *args: Any) -> None:
    """Checkpoints from before `field_heads` named the binned heads
    `<field>_head`."""
    for name in ("act_duration", "distance", "trip_duration"):
        old = f"{prefix}{name}_head."
        for key in [k for k in state_dict if k.startswith(old)]:
            new = f"{prefix}field_heads.{name}." + key[len(old) :]
            state_dict[new] = state_dict.pop(key)


def plan_loss(
    nll: dict[str, Tensor], weights: Tensor, cfg: PlanLossConfig
) -> dict[str, Tensor]:
    """Weighted sum of the per-field NLLs (each a person mean), plus each
    term (detached) for logging."""
    terms = {
        name: getattr(cfg, name) * person_mean(value, weights)
        for name, value in nll.items()
    }
    out = {"loss": sum(terms.values(), torch.zeros((), device=weights.device))}
    out.update({f"nll_{name}": term.detach() for name, term in terms.items()})
    return out


def empty_outputs(n: int, length: int, device: torch.device) -> dict[str, Tensor]:
    """Padding outputs [n, length] of every field (tokens long, values float)."""
    return {
        name: torch.zeros(
            n,
            length,
            device=device,
            dtype=torch.long if name in ("act", "zone", "mode") else torch.float32,
        )
        for name in FIELDS
    }
