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

from plangen.config import PlanLossConfig
from plangen.encoding.plan import EOS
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
    _pad: Tensor

    def __init__(
        self, plan_spec: dict[str, Any], d: int, temperature: float = 1.0
    ) -> None:
        """Output heads of one step, chained within the step (see module doc)."""
        super().__init__()
        sizes = plan_spec["vocab_sizes"]
        edges = plan_spec["edges"]
        self.max_length = int(plan_spec["max_length"])
        self.day = float(plan_spec["day"])
        self.uniform_times = plan_spec.get("time_sampling", "edge") == "uniform"
        self.temperature = temperature
        for name, key in [
            ("act_edges", "act_duration"),
            ("trip_edges", "trip_duration"),
            ("distance_edges", "distance"),
        ]:
            self.register_buffer(
                name, torch.tensor(edges[key], dtype=torch.float32), persistent=False
            )
        self.register_buffer("_pad", torch.tensor([EOS]), persistent=False)
        self.min_trip = float(edges["trip_duration"][0])
        self.log_distance_range = math.log(edges["distance"][-1] / edges["distance"][0])
        self.act_head = head(d, sizes["act"])
        self.zone_head = head(d, sizes["zone"])
        self.mode_head = head(d, sizes["mode"])
        self.act_duration_head = head(d, len(edges["act_duration"]) - 1)
        self.distance_head = head(d, len(edges["distance"]) - 1)
        self.trip_duration_head = head(d, len(edges["trip_duration"]) - 1)
        self.act_in = nn.Embedding(sizes["act"], d)
        self.zone_in = nn.Embedding(sizes["zone"], d)
        self.mode_in = nn.Embedding(sizes["mode"], d)
        self.act_duration_in = nn.Linear(2 * TIME_FEATURES, d)
        self.distance_in = nn.Linear(TIME_FEATURES, d)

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

    def _budget(self, logits: Tensor, edges: Tensor, cap: Tensor) -> Tensor:
        """Mask bins whose lower edge exceeds `cap` (bin 0 never is)."""
        k = torch.arange(logits.shape[-1], device=logits.device)
        allowed = (edges[:-1] <= cap.unsqueeze(-1) + 1e-3) | (k == 0)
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
        act, zone, mode = (plan[k].long() for k in ("act", "zone", "mode"))
        act_duration = plan["act_duration"].float()
        distance = plan["distance"].float()
        mask = plan["mask"].float()
        trip = mask * (mode != EOS)
        rest = self.day - start
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        last = (positions == self.max_length - 1).expand_as(rest)

        ctx = hidden
        logits = {"act": self._act(ctx)}
        ctx = ctx + self.act_in(act)
        logits["zone"] = self._zone(ctx)
        ctx = ctx + self.zone_in(zone)
        logits["mode"] = self._mode(ctx, rest, last)
        ctx = ctx + self.mode_in(mode)
        logits["act_duration"] = self._budget(
            self.act_duration_head(ctx).float(), self.act_edges, rest - self.min_trip
        )
        ctx = ctx + self._duration_in(start, act_duration)
        logits["distance"] = self.distance_head(ctx).float()
        ctx = ctx + self._distance_in(distance)
        logits["trip_duration"] = self._budget(
            self.trip_duration_head(ctx).float(),
            self.trip_edges,
            rest - act_duration,
        )
        targets = {
            "act": act,
            "zone": zone,
            "mode": mode,
            "act_duration": to_bins(act_duration, self.act_edges),
            "distance": to_bins(distance, self.distance_edges),
            "trip_duration": to_bins(plan["trip_duration"], self.trip_edges),
        }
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
                F.cross_entropy(
                    logits[name].transpose(1, 2), targets[name], reduction="none"
                )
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
        act = gumbel_argmax(self._act(hidden), t, generator)
        ctx = hidden + self.act_in(act)
        zone = gumbel_argmax(self._zone(ctx), t, generator)
        ctx = ctx + self.zone_in(zone)
        mode = gumbel_argmax(self._mode(ctx, rest, last), t, generator)
        trip = mode != EOS
        ctx = ctx + self.mode_in(mode)

        cap = rest - self.min_trip
        logits = self._budget(self.act_duration_head(ctx).float(), self.act_edges, cap)
        k = gumbel_argmax(logits, t, generator)
        act_duration = self._time_value(k, self.act_edges, cap, generator)
        act_duration = torch.where(trip, act_duration, rest)
        ctx = ctx + self._duration_in(start, act_duration)

        k = gumbel_argmax(self.distance_head(ctx).float(), t, generator)
        lo, hi = self.distance_edges[k].log(), self.distance_edges[k + 1].log()
        distance = torch.exp(lo + uniform(lo, generator) * (hi - lo))
        ctx = ctx + self._distance_in(distance)

        cap = rest - act_duration
        logits = self._budget(
            self.trip_duration_head(ctx).float(), self.trip_edges, cap
        )
        k = gumbel_argmax(logits, t, generator)
        trip_duration = self._time_value(k, self.trip_edges, cap, generator)
        zero = torch.zeros_like(rest)
        return {
            "act": act,
            "zone": zone,
            "mode": mode,
            "act_duration": act_duration,
            "distance": torch.where(trip, distance, zero),
            "trip_duration": torch.where(trip, trip_duration, zero),
        }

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
