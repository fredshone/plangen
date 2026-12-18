"""Heaping: reported values rounded to coarse grids (survey artefacts).

Survey respondents round: NTS distances are reported in tenths of a mile but
pile up on half and whole miles; trip durations pile up on 5 and 15 minutes.
`fit_heaping` learns the rounding levels from the values alone, so it carries
over to other surveys with other habits:

1. the base unit: the largest unit (from the gaps between distinct values)
   that nearly all values are multiples of, e.g. 0.16 km or 1 minute;
2. heaped levels: multiples L of the unit holding clearly more values than
   rounding at a finer level P (dividing L) would put there by chance (a share
   P / L of the values on P's grid).

`deheap` spreads each value uniformly over +- half the coarsest level whose
grid it is on: the reported values as they might have been before rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# a value is on a grid when within this share of the grid's unit of a multiple
TOLERANCE = 1e-3
# a level's grid points must stand above their neighbours more often than
# chance would give at this significance (one-sided sign test)
SIGNIFICANCE = 0.02


@dataclass
class Heaping:
    """Fitted rounding levels of one variable (see `fit_heaping`)."""

    # grid widths, finest (the base unit) first
    levels: list[float]

    def widths(self, values: np.ndarray) -> np.ndarray:
        """The coarsest level whose grid each value is on (0 if none, for
        zeros and missing values)."""
        x = np.asarray(values, dtype=float)
        ok = np.isfinite(x) & (x > 0)
        return np.where(ok, _coarsest(np.where(ok, x, 0), self.levels), 0.0)


def fit_heaping(
    values: np.ndarray,
    min_share: float = 0.97,
    min_points: int = 5,
    excess: float = 1.15,
    min_count: int = 30,
    max_multiple: int = 200,
) -> Heaping | None:
    """Rounding levels of positive `values` (zeros and missing values are
    ignored), or None when there is no base unit (continuous values).

    Args:
        values: Reported values.
        min_share: The base unit is the largest candidate unit at least this
            share of the values are multiples of.
        excess: A multiple L of the unit is a heaped level when the share of
            values on its grid, among those on its parent level's grid (the
            coarsest selected level dividing L), is at least `excess` times
            the share rounding at the parent alone would give (parent / L).
        min_count: Values a level's grid must hold to be considered.
        max_multiple: Levels considered: 2 .. this many times the unit.
        min_points: Only levels whose grid has at least this many points
            across the central 98% of the values: on a coarser grid, a few
            popular values (e.g. 8:00 departures) look like rounding.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < min_count:
        return None
    unit = _base_unit(x, min_share)
    if unit is None:
        return None
    levels = [unit]
    lo, hi = np.quantile(x, [0.01, 0.99])
    for m in range(2, max_multiple + 1):
        width = m * unit
        if (hi - lo) / width < min_points:
            break
        on = _on_grid(x, width)
        if on.sum() < min_count:
            continue
        parent = max(lv for lv in levels if _divides(lv, width))
        share = on.sum() / max(_on_grid(x, parent).sum(), 1)
        if share >= excess * parent / width:
            levels.append(width)
    # the screen also passes levels whose grid merely contains another level's
    # heaps (e.g. 0.2 when values pile up on whole numbers) or a few density
    # peaks (e.g. 8:30 departures on a 170-minute grid). Check each again:
    # its grid points must stand above the nearest points of its parent's
    # grid. Drop the weakest level and check again until all pass
    while len(levels) > 1:
        local = [
            _local_excess(x, width, levels, lo, hi, min_count) for width in levels[1:]
        ]
        weakest = int(np.argmin(local))
        if local[weakest] >= excess:
            break
        del levels[weakest + 1]
    return Heaping(levels)


def deheap(
    values: np.ndarray, heaping: Heaping | None, rng: np.random.Generator
) -> np.ndarray:
    """Values spread uniformly over +- half the coarsest rounding level whose
    grid each is on. Values on no level's grid, zeros and missing values are
    unchanged."""
    x = np.asarray(values, dtype=float).copy()
    if heaping is None:
        return x
    width = heaping.widths(x)
    changed = width > 0
    jitter = (rng.random(changed.sum()) - 0.5) * width[changed]
    x[changed] = np.maximum(x[changed] + jitter, x[changed] * 1e-3)
    return x


# ---------------------------------------------------------------- helpers


def _on_grid(x: np.ndarray, width: float) -> np.ndarray:
    """Whether each value is a (nonzero) multiple of `width`."""
    k = np.round(x / width)
    return (k >= 1) & (np.abs(x - k * width) <= TOLERANCE * width)


def _local_excess(
    x: np.ndarray,
    width: float,
    levels: list[float],
    lo: float,
    hi: float,
    min_count: int,
) -> float:
    """The values at `width`'s grid points in [lo, hi] over those expected from
    the mean at the nearest points either side on its parent's grid (the
    coarsest level of `levels` dividing it). Points on another level's grid
    are left out (a point on a level that does not divide `width`, or a
    neighbour on any level but the parent's divisors, is explained by that
    level). 0 when those points hold fewer than `min_count` values, or fewer
    than chance would let stand above their neighbours (sign test at
    SIGNIFICANCE: a few popular values are not rounding)."""
    unit = levels[0]
    on_unit = _on_grid(x, unit)
    counts = np.bincount(np.round(x[on_unit] / unit).astype(np.int64))
    points = np.arange(1, len(counts)) * unit
    counts = counts[1:]
    parent = max(lv for lv in levels if lv < width and _divides(lv, width))

    def only(level: float) -> np.ndarray:
        """Points on `level`'s grid and no grid of a level not dividing it."""
        keep = _on_grid(points, level)
        for lv in levels:
            if not _divides(lv, level):
                keep &= ~_on_grid(points, lv)
        return np.flatnonzero(keep)

    here = only(width)
    here = here[(points[here] >= lo) & (points[here] <= hi)]
    around = np.setdiff1d(only(parent), here)
    if not len(here) or len(around) < 2:
        return 0.0
    right = np.searchsorted(around, here).clip(1, len(around) - 1)
    neighbours = (counts[around[right - 1]] + counts[around[right]]) / 2
    seen = counts[here] + neighbours > 0
    n, above = int(seen.sum()), int((counts[here] > neighbours)[seen].sum())
    chance = sum(math.comb(n, k) for k in range(above, n + 1)) / 2**n
    if counts[here].sum() < min_count or chance > SIGNIFICANCE:
        return 0.0
    return float(counts[here].sum() / max(neighbours.sum(), 1.0))


def _coarsest(x: np.ndarray, levels: list[float]) -> np.ndarray:
    """The coarsest of `levels` whose grid each value is on (0 if none)."""
    width = np.zeros(len(x))
    for level in sorted(levels):  # finest first: coarser levels overwrite
        width[_on_grid(x, level)] = level
    return width


def _divides(a: float, b: float) -> bool:
    k = round(b / a)
    return k >= 1 and abs(b - k * a) <= TOLERANCE * a


def _base_unit(x: np.ndarray, min_share: float) -> float | None:
    """The largest candidate unit (a common gap between distinct values) that
    at least `min_share` of the values are multiples of."""
    distinct = np.unique(np.round(x, 9))
    gaps = np.round(np.diff(distinct), 9)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return None
    candidates, counts = np.unique(gaps, return_counts=True)
    # the most common gaps, and their small multiples
    top = candidates[np.argsort(-counts)[:10]]
    units = sorted({float(g * m) for g in top for m in (1, 2, 5, 10)}, reverse=True)
    for unit in units:
        if _on_grid(x, unit).mean() >= min_share:
            return unit
    return None


# ---------------------------------------------------------------- plans


@dataclass
class PlanHeaping:
    """Rounding of a plan table's departure times, trip durations and trip
    distances, and each mode's plausible speeds."""

    time: Heaping | None
    duration: Heaping | None
    distance: Heaping | None
    # mode -> (min, max) speed, km per minute; modes not listed use "*"
    speeds: dict[str, tuple[float, float]]

    def speed_range(self, modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each trip's mode's (min, max) speed, km per minute."""
        ranges = [self.speeds.get(str(m), self.speeds["*"]) for m in modes]
        low, high = np.array(ranges).reshape(-1, 2).T
        return low, high


# speeds outside these percentiles of a mode's reported speeds are implausible
SPEED_PERCENTILES = (1.0, 99.0)
# modes with fewer trips use the speed range of all trips
MIN_MODE_TRIPS = 50


def fit_plan_heaping(plans: pd.DataFrame, day: int = 1440) -> PlanHeaping:
    """Fit the rounding of reported departure times, trip durations and trip
    distances from observed plans (see `load_plans`), and each mode's
    plausible speeds (SPEED_PERCENTILES of its reported speeds). Durations
    are fitted on their own (people report how long a trip took, so a trip's
    two clock times are not rounded independently)."""
    trips = plans[plans["mode"].notna()]
    ok = trips[(trips["distance"] > 0) & (trips["trip_duration"] > 0)]
    speed = ok["distance"] / ok["trip_duration"]
    speeds = {"*": tuple(np.percentile(speed, SPEED_PERCENTILES).tolist())}
    for mode, group in speed.groupby(ok["mode"]):
        if len(group) >= MIN_MODE_TRIPS:
            speeds[str(mode)] = tuple(np.percentile(group, SPEED_PERCENTILES).tolist())
    return PlanHeaping(
        time=fit_heaping(_times(plans, day)),
        duration=fit_heaping(trips["trip_duration"].to_numpy()),
        distance=fit_heaping(trips["distance"].to_numpy()),
        speeds=speeds,
    )


def trip_rectangles(
    distance: np.ndarray,
    duration: np.ndarray,
    modes: np.ndarray,
    heaping: PlanHeaping,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each trip's de-heaping rectangle (distance low, high; duration low,
    high), clipped to its mode's plausible speeds.

    The rectangle is +- half the coarsest rounding level of each value. Its
    corner-to-corner diagonal is what `deheap_trips` samples, and speeds along
    it run monotonically between the bottom-left and top-right corners, so
    clipping those corners keeps every sample's speed plausible: a
    bottom-left that is too fast raises the minimum duration (to min distance
    / max speed), too slow raises the minimum distance (to min duration * min
    speed); a top-right that is too fast lowers the maximum distance (to max
    duration * max speed), too slow lowers the maximum duration (to max
    distance / min speed). A trip whose reported speed is itself implausible
    first has its distance moved to the nearest plausible one at its maximum
    duration (and is then not spread in distance).
    """
    d = np.asarray(distance, dtype=float)
    t = np.asarray(duration, dtype=float)
    low, high = heaping.speed_range(modes)
    half_d = _width(d, heaping.distance) / 2
    half_t = _width(t, heaping.duration) / 2
    d_lo, d_hi = d - half_d, d + half_d
    t_lo, t_hi = t - half_t, t + half_t
    # implausible reported speeds: distance made plausible at the max duration
    bad = (d < t * low) | (d > t * high)
    fixed = np.clip(d, t_hi * low, t_hi * high)
    d_lo, d_hi = np.where(bad, fixed, d_lo), np.where(bad, fixed, d_hi)
    # bottom-left corner
    fast = d_lo > t_lo * high
    t_lo = np.where(fast, d_lo / high, t_lo)
    slow = d_lo < t_lo * low
    d_lo = np.where(slow, t_lo * low, d_lo)
    # top-right corner
    fast = d_hi > t_hi * high
    d_hi = np.where(fast, t_hi * high, d_hi)
    slow = d_hi < t_hi * low
    t_hi = np.where(slow, d_hi / low, t_hi)
    return d_lo, np.maximum(d_hi, d_lo), t_lo, np.maximum(t_hi, t_lo)


def deheap_plans(
    plans: pd.DataFrame,
    heaping: PlanHeaping,
    rng: np.random.Generator,
    day: int = 1440,
) -> pd.DataFrame:
    """Observed plans with each trip's departure time spread over the interval
    it was rounded from (see `deheap`), and its distance and duration drawn
    together on the corner-to-corner diagonal of its rounding rectangle
    (one uniform draw for both: both pushed up or both down, so speeds stay
    close to the reported one), clipped to the mode's plausible speeds (see
    `trip_rectangles`); a person's trips between the same two places that
    report the same distance share their draw, so out-and-back trips stay
    alike. Times stay whole minutes, trips last at least a
    minute, and each plan is walked forward so a trip never departs before
    the previous one arrives and the last arrives by `day`: activity
    durations follow consistently. A trip whose duration changes in that
    walk keeps its drawn speed."""
    plans = plans.sort_values(["pid", "seq"]).reset_index(drop=True).copy()
    rows = np.flatnonzero(plans["mode"].notna().to_numpy())
    if not len(rows):
        return plans
    distance = plans.loc[rows, "distance"].to_numpy(float).copy()
    reported = plans.loc[rows, "trip_duration"].to_numpy(float).copy()
    known = np.isfinite(distance) & (distance > 0) & (reported > 0)
    d_lo, d_hi, t_lo, t_hi = trip_rectangles(
        distance[known],
        reported[known],
        plans.loc[rows, "mode"].to_numpy()[known],
        heaping,
    )
    u = _shared_draws(plans, rows, rng)[known]
    drawn = reported.copy()
    drawn[known] = t_lo + u * (t_hi - t_lo)
    distance[known] = d_lo + u * (d_hi - d_lo)
    depart = plans.loc[rows, "end"].to_numpy(float).copy()
    inside = (depart > 0) & (depart < day)
    depart[inside] = deheap(depart[inside], heaping.time, rng)
    depart = np.clip(np.round(depart), 0, day - 1)
    duration = np.maximum(np.round(drawn), 1)
    # walk each plan's trips in order (rank = trip number within the plan)
    pid = plans.loc[rows, "pid"].to_numpy()
    rank = plans.loc[rows].groupby("pid").cumcount().to_numpy()
    arrive = np.zeros(len(rows))
    previous = dict.fromkeys(np.unique(pid), 0.0)
    for k in range(int(rank.max()) + 1):
        at = np.flatnonzero(rank == k)
        before = np.array([previous[p] for p in pid[at]])
        depart[at] = np.maximum(depart[at], before)
        arrive[at] = np.minimum(depart[at] + duration[at], day)
        depart[at] = np.minimum(depart[at], arrive[at] - 1).clip(min=before)
        for p, a in zip(pid[at], arrive[at], strict=True):
            previous[p] = a
    plans.loc[rows, "end"] = depart.astype(np.int64)
    plans.loc[rows, "trip_duration"] = arrive - depart
    # whole minutes and the walk change durations: keep the drawn speed
    scale = np.divide(arrive - depart, drawn, out=np.ones(len(rows)), where=drawn > 0)
    plans.loc[rows, "distance"] = np.where(known, distance * scale, distance)
    starts = plans["start"].to_numpy().copy()
    starts[rows + 1] = arrive.astype(np.int64)
    plans["start"] = starts
    return plans


def _shared_draws(
    plans: pd.DataFrame, rows: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """A uniform draw per trip (`rows` of pid- and seq-sorted `plans`), shared
    by a person's trips between the same two places (see `facilities`, either
    direction) that report the same distance: an out-and-back pair stays the
    same distance both ways (independent draws would break tours, see
    `inconsistent_tours`)."""
    from plangen.evaluation import facilities

    facility = facilities(plans).astype(str)
    origin, destination = facility[rows], facility[rows + 1]
    pair = np.where(
        origin < destination, origin + "|" + destination, destination + "|" + origin
    )
    key = pd.DataFrame(
        {
            "pid": plans["pid"].to_numpy()[rows],
            "pair": pair,
            "distance": plans["distance"].to_numpy(float)[rows].round(6),
        }
    )
    group = key.groupby(["pid", "pair", "distance"], dropna=False, sort=False).ngroup()
    return rng.random(int(group.max()) + 1)[group.to_numpy()]


def _width(x: np.ndarray, heaping: Heaping | None) -> np.ndarray:
    return np.zeros(len(x)) if heaping is None else heaping.widths(x)


def _times(plans: pd.DataFrame, day: int) -> np.ndarray:
    """Departure times strictly inside the day."""
    times = plans.loc[plans["mode"].notna(), "end"].to_numpy(float)
    return times[(times > 0) & (times < day)]
