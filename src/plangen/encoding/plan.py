"""Plans (activities and the trips between them) <-> tensors: the E1 encoding.

One step per activity. Step j holds

    act_j, zone_j, mode_j, act_duration_j, distance_j, trip_duration_j

where mode, distance and trip duration describe the trip that leaves activity
j. A plan ends at its first step whose mode is "none" (index 0): that activity
lasts the rest of the day, so there is no separate end token, a day with no
trips is a single step, and activities and trips always alternate. Steps after
the end are padding (every token 0, `mask` 0).

Times are whole minutes from midnight; the encoding keeps minutes and
kilometres (not bins), and `model_spec` carries the bin edges models use to
turn them into categoricals:

- activity and trip durations: piecewise-uniform minute bins (`act_bins`,
  `trip_bins`), fine where short durations are common;
- distances: log-spaced bins.

Each step's activity starts when the previous trip ends, so start times follow
from the durations; models mask duration bins that would overrun the day, so
decoded plans always last exactly `day` minutes.
"""

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from plangen.data.loaders import PLAN_COLUMNS, UNKNOWN_ZONE

# padding token of every categorical plan feature; for `mode` it is also "no
# trip": the plan's last activity
EOS = 0
NO_TRIP = "<none>"
PAD = "<pad>"
# index of the unknown zone: modelled like any other zone (where the data does
# not record zones, generated plans leave them unknown too)
UNKNOWN_ZONE_INDEX = 1
CATEGORICAL = ("act", "zone", "mode")
CONTINUOUS = ("act_duration", "distance", "trip_duration")


def piecewise_edges(spec: list[list[int]], start: int, day: int) -> list[int]:
    """Bin edges (lower edges, then `day` + 1) from [step, until] pieces starting
    at `start`: [[1, 60], [5, 180]] from 1 is 1, 2, ..., 59, 60, 65, ..., 175,
    then day + 1. The last bin runs to the end of the day."""
    edges, value = [], start
    for step, until in spec:
        if step < 1:
            raise ValueError(f"bin steps must be at least 1 minute, got {spec}")
        while value < min(until, day + 1):
            edges.append(value)
            value += step
    if not edges:
        raise ValueError(f"no bins from {spec} starting at {start}")
    return [*edges, day + 1]


def log_edges(bins: int, low: float, high: float) -> list[float]:
    """`bins` + 1 log-spaced edges from `low` to `high`."""
    if not 0 < low < high or bins < 1:
        raise ValueError(f"need 0 < low < high and bins >= 1, got {low}, {high}")
    return np.geomspace(low, high, bins + 1).tolist()


class PlanEncoder:
    def __init__(
        self,
        max_length: int = 24,
        day: int = 1440,
        act_bins: list[list[int]] | None = None,
        trip_bins: list[list[int]] | None = None,
        distance_bins: int = 64,
        min_distance: float = 0.1,
        max_distance: float = 1000.0,
        time_sampling: str = "edge",
        vocabularies: dict[str, list[str]] | None = None,
    ) -> None:
        """Encode plans (see `plangen.data.loaders.load_plans`) as fixed-length
        tensors, and decode model outputs back to plans. See
        `plangen.config.PlanEncoderConfig` for the arguments.

        `vocabularies` fixes the values of act, zone and mode (without the
        padding token, which is added, nor the unknown zone or "none" mode,
        which always exist); otherwise `fit` learns them, sorted.
        """
        if max_length < 1:
            raise ValueError(f"max_length must be at least 1, got {max_length}")
        if time_sampling not in ("edge", "uniform"):
            raise ValueError(f"time_sampling must be edge or uniform: {time_sampling}")
        self.max_length = max_length
        self.day = day
        self.act_bins = act_bins or [[1, 30], [5, 1440]]
        self.trip_bins = trip_bins or [[1, 60], [5, 180], [15, 720]]
        self.distance_bins = distance_bins
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.time_sampling = time_sampling
        self.fixed_vocabularies = vocabularies
        self.edges  # noqa: B018 (validates the bins now)
        # categorical vocabularies {"act": [...], "zone": [...], "mode": [...]},
        # padding (or "no trip") at index 0; set by `fit`
        self.vocabularies: dict[str, list[str]] = {}

    @property
    def edges(self) -> dict[str, list[float]]:
        """Bin edges of the continuous features (each bin's lower edge, then
        the upper edge of the last)."""
        return {
            "act_duration": [
                float(e) for e in piecewise_edges(self.act_bins, 0, self.day)
            ],
            "trip_duration": [
                float(e) for e in piecewise_edges(self.trip_bins, 1, self.day)
            ],
            "distance": log_edges(
                self.distance_bins, self.min_distance, self.max_distance
            ),
        }

    # ---------------------------------------------------------------- fitting

    def fit(self, plans: pd.DataFrame) -> None:
        """Learn the vocabularies from plans (or check them against fixed ones)."""
        _check_columns(plans)
        found = {
            "act": set(plans["act"].astype(str)),
            "zone": set(plans["zone"].astype(str)) - {UNKNOWN_ZONE},
            "mode": set(plans["mode"].dropna().astype(str)),
        }
        fixed = self.fixed_vocabularies or {}
        vocabularies = {}
        for name, values in found.items():
            if name in fixed:
                unlisted = values - set(fixed[name])
                if unlisted:
                    raise ValueError(
                        f"{name} values {sorted(unlisted)} are not in the fixed "
                        f"vocabulary {fixed[name]}"
                    )
                listed = [str(v) for v in fixed[name] if v != UNKNOWN_ZONE]
            else:
                listed = sorted(values)
            head = {"act": [PAD], "zone": [PAD, UNKNOWN_ZONE], "mode": [NO_TRIP]}
            vocabularies[name] = head[name] + listed
        self.vocabularies = vocabularies

    # ---------------------------------------------------------------- encoding

    def encode(self, plans: pd.DataFrame) -> tuple[dict[str, Tensor], Tensor]:
        """Encode plans, one row of each tensor per person in pid order.

        Returns:
            (tensors, weights): tokens act, zone, mode [N, L] (uint8), minutes
            act_duration and trip_duration and kilometres distance [N, L]
            (float32; 0 where there is no trip), mask [N, L] (1 on the plan's
            steps), and unit per-person weights [N, 1].
        """
        if not self.vocabularies:
            raise ValueError("the plan encoder has not been fitted")
        _check_columns(plans)
        plans = plans.sort_values(["pid", "seq"], kind="stable")
        pids, person = np.unique(plans["pid"].to_numpy(), return_inverse=True)
        step = plans.groupby("pid", sort=False).cumcount().to_numpy()
        if len(step) and step.max() >= self.max_length:
            raise ValueError(
                f"plans have up to {step.max() + 1} activities, more than "
                f"max_length {self.max_length}: drop them first (load_data does)"
            )
        n, length = len(pids), self.max_length
        tensors: dict[str, Tensor] = {}
        for name in CATEGORICAL:
            column = plans[name]
            if name == "mode":
                column = column.fillna(NO_TRIP)
            tokens = self._tokens(name, column.astype(str))
            grid = np.zeros((n, length), dtype=np.uint8)
            grid[person, step] = tokens
            tensors[name] = torch.from_numpy(grid)
        values = {
            "act_duration": (plans["end"] - plans["start"]).to_numpy(np.float32),
            "trip_duration": plans["trip_duration"].fillna(0).to_numpy(np.float32),
            "distance": plans["distance"].fillna(0).to_numpy(np.float32),
        }
        for name, value in values.items():
            grid = np.zeros((n, length), dtype=np.float32)
            grid[person, step] = value
            tensors[name] = torch.from_numpy(grid)
        mask = np.zeros((n, length), dtype=np.uint8)
        mask[person, step] = 1
        tensors["mask"] = torch.from_numpy(mask)
        self._check_plans(tensors)
        return tensors, torch.ones(n, 1)

    def fit_and_encode(self, plans: pd.DataFrame) -> tuple[dict[str, Tensor], Tensor]:
        self.fit(plans)
        return self.encode(plans)

    def _tokens(self, name: str, values: pd.Series) -> np.ndarray:
        index = {v: i for i, v in enumerate(self.vocabularies[name])}
        tokens = values.map(index)
        if tokens.isna().any():
            unknown = sorted(set(values[tokens.isna()]))
            raise ValueError(f"{name} values {unknown} are not in the vocabulary")
        return tokens.to_numpy(np.uint8)

    def _check_plans(self, tensors: dict[str, Tensor]) -> None:
        """Each plan's trips end with its last step, and its times fill the day."""
        mask = tensors["mask"].bool()
        trips = tensors["mode"] != EOS
        lengths = mask.sum(1)
        last = (lengths - 1).clamp(min=0).unsqueeze(1)
        trip_steps = trips & mask
        if (trip_steps.sum(1) != lengths - 1).any() or trips.gather(1, last).any():
            raise ValueError(
                "every activity but each plan's last needs a trip (mode), and "
                "the last none"
            )
        total = (tensors["act_duration"] + tensors["trip_duration"]).sum(1)
        if (total != self.day).any():
            bad = int((total != self.day).sum())
            raise ValueError(f"{bad} plans do not last exactly {self.day} minutes")

    # ---------------------------------------------------------------- decoding

    def decode(self, outputs: dict[str, Tensor]) -> pd.DataFrame:
        """Sampler outputs -> plans (see `load_plans`), `pid` the output row.

        Outputs hold act, zone and mode tokens and act_duration, trip_duration
        (minutes) and distance [N, L]. A plan runs to its first step without a
        trip (or its last step); its last activity ends at `day`.
        """
        act = outputs["act"].long().numpy()
        zone = outputs["zone"].long().numpy()
        mode = outputs["mode"].long().numpy()
        n, length = act.shape
        ended = np.cumsum(mode == EOS, axis=1)
        # steps up to and including the first without a trip
        keep = (ended - (mode == EOS)) == 0
        act_duration = outputs["act_duration"].double().numpy()
        trip_duration = outputs["trip_duration"].double().numpy()
        distance = outputs["distance"].double().numpy()
        trip_duration = np.where(mode == EOS, 0.0, trip_duration)
        start = np.cumsum(act_duration + trip_duration, axis=1)
        start = np.concatenate([np.zeros((n, 1)), start[:, :-1]], axis=1)
        start = np.clip(np.round(start), 0, self.day)
        end = np.clip(np.round(start + act_duration), start, self.day)
        last = keep & ~np.concatenate([keep[:, 1:], np.zeros((n, 1), bool)], axis=1)
        end = np.where(last, self.day, end)
        rows, steps = np.nonzero(keep)
        vocab = {k: np.asarray(v, dtype=object) for k, v in self.vocabularies.items()}
        has_trip = ~last[rows, steps]
        modes = vocab["mode"][mode[rows, steps]]
        plans = pd.DataFrame(
            {
                "pid": rows,
                "seq": steps,
                "act": vocab["act"][act[rows, steps]],
                "zone": vocab["zone"][zone[rows, steps]],
                "start": start[rows, steps].astype(np.int64),
                "end": end[rows, steps].astype(np.int64),
                "mode": np.where(has_trip, modes, None),
                "trip_duration": np.where(
                    has_trip, np.round(trip_duration[rows, steps]), np.nan
                ),
                "distance": np.where(has_trip, distance[rows, steps], np.nan),
            }
        )
        return plans[PLAN_COLUMNS]

    # ---------------------------------------------------------------- state

    @property
    def model_spec(self) -> dict[str, Any]:
        """What a model needs to size itself: max_length, day, vocabulary sizes
        and bin edges."""
        return {
            "max_length": self.max_length,
            "day": self.day,
            "vocab_sizes": {k: len(v) for k, v in self.vocabularies.items()},
            "edges": self.edges,
            "time_sampling": self.time_sampling,
        }

    def state_dict(self) -> dict[str, Any]:
        """Plain data (JSON-serialisable) to rebuild the fitted encoder."""
        return {
            "max_length": self.max_length,
            "day": self.day,
            "act_bins": self.act_bins,
            "trip_bins": self.trip_bins,
            "distance_bins": self.distance_bins,
            "min_distance": self.min_distance,
            "max_distance": self.max_distance,
            "time_sampling": self.time_sampling,
            "vocabularies": self.vocabularies,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "PlanEncoder":
        state = dict(state)
        vocabularies = state.pop("vocabularies")
        encoder = cls(**state)
        encoder.vocabularies = vocabularies
        return encoder


def _check_columns(plans: pd.DataFrame) -> None:
    missing = set(PLAN_COLUMNS) - set(plans.columns)
    if missing:
        raise ValueError(f"plans are missing columns {sorted(missing)}")
