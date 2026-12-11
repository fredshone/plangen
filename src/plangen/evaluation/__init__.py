"""Comparing synthetic plans with observed ones.

Lower is better in every domain. Categorical domains are Jensen-Shannon
divergences (base 2, so in [0, 1]) between target and synthetic frequencies.
Continuous domains (durations, distances, speeds) are earth mover's distances
(1-Wasserstein) between the raw values, divided by the target values' standard
deviation so they are unitless and on a similar scale (a whole distribution
shifted by one standard deviation scores 1):

- trips: trips per person;
- activities, modes: activity and trip mode shares;
- zones: activity zones (e.g. urban, suburban, rural), per activity type,
  where the zone is known;
- sequences: activity sequences (the target's 50 most common, the rest pooled);
- timing: what people are doing (each activity, or travelling) at each minute
  of the day, averaged over minutes;
- act_durations: activity durations (minutes), per activity type (EMD);
- trip_durations: trip durations (minutes), per mode (EMD);
- distances: trip distances (log10 km, from 0.1 km), per mode (EMD);
- speeds: trip distance / duration (log10 km/h, from 0.5 km/h), per mode:
  whether durations and distances agree (EMD);
- correctness, each the share of synthetic people breaking a rule (so 0 is
  best, though observed plans need not reach it; see `correctness`):
  - not_home_based: the plan does not start and end at home;
  - consecutive: home, work or education directly follows itself;
  - spatial: trip distances that cannot close a tour (e.g. a home-shop-home
    tour must go out and back the same distance), with work and education
    one facility per zone and home a single facility;
  - invalid: times are inconsistent (not starting at 0 and ending at the
    day's end, or activities and trips overlapping or leaving gaps);
  - vehicle: a private vehicle (car, van, motorbike) is driven from where
    there is none, or taken from home on a tour that comes back without it
    (every private trip counted as driven, none as a passenger).

Per-type domains average over types, weighted by the target's counts. An EMD
type's scale is the target's standard deviation for that type, or over all
types where that is 0 or the type has fewer than MIN_TYPE_VALUES target values
(a handful of values can have an arbitrarily small spread, e.g. a rare mode in
a small slice); a type the synthetic plans never have scores 1.
"""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DAY = 1440
HOME = "home"
UNKNOWN_ZONE = "unknown"
TOP_SEQUENCES = 50
DOMAINS = (
    "trips",
    "activities",
    "modes",
    "zones",
    "sequences",
    "timing",
    "act_durations",
    "trip_durations",
    "distances",
    "speeds",
    "not_home_based",
    "consecutive",
    "spatial",
    "invalid",
    "vehicle",
)
CORRECTNESS = ("not_home_based", "consecutive", "spatial", "invalid", "vehicle")
# EMD types with fewer target values are scaled by the pooled std
MIN_TYPE_VALUES = 10
# continuous values below these are pooled at them before taking logs
MIN_DISTANCE = 0.1  # km
MIN_SPEED = 0.5  # km/h
# split_on columns already warned about having a single group
_WARNED_SINGLE: set[str] = set()


def compare(
    target: pd.DataFrame,
    synthetic: pd.DataFrame,
    target_attributes: pd.DataFrame | None = None,
    synthetic_attributes: pd.DataFrame | None = None,
    split_on: list[str] | None = None,
) -> pd.Series:
    """Distances between synthetic and target plans, by evaluation domain.

    Args:
        target (pd.DataFrame): Observed plans (see `load_plans`).
        synthetic (pd.DataFrame): Generated plans.
        target_attributes, synthetic_attributes (pd.DataFrame, optional): Person
            attributes, to evaluate by group with `split_on`.
        split_on (list[str], optional): Attribute columns to split by: each
            domain is then the mean over columns of the target-weighted mean
            over that column's groups. A column with one group in the target
            (which would only repeat the unsplit score) is skipped.

    Returns:
        pd.Series: one distance per domain (lower is better).
    """
    if not split_on:
        return domains(target, synthetic)
    if target_attributes is None or synthetic_attributes is None:
        raise ValueError("split_on needs target and synthetic attributes")
    useful = [c for c in split_on if target_attributes[c].nunique() > 1]
    for column in sorted(set(split_on) - set(useful) - _WARNED_SINGLE):
        logger.warning(f"not splitting on {column!r}: the target has one group")
        _WARNED_SINGLE.add(column)
    if not useful:
        return domains(target, synthetic)
    per_column = []
    for column in useful:
        scores, weights = [], []
        for value, people in target_attributes.groupby(column, observed=True):
            others = synthetic_attributes.loc[
                synthetic_attributes[column] == value, "pid"
            ]
            scores.append(
                domains(
                    target[target["pid"].isin(people["pid"])],
                    synthetic[synthetic["pid"].isin(others)],
                )
            )
            weights.append(len(people))
        frame = pd.DataFrame(scores)
        per_column.append(frame.mul(weights, axis=0).sum() / sum(weights))
    return pd.concat(per_column, axis=1).mean(axis=1)


def score(domains: pd.Series, objective: str = "mean") -> float:
    """One number from `compare`'s domains: their "mean", or one domain."""
    if objective == "mean":
        return float(domains.mean())
    if objective in domains.index:
        return float(domains[objective])
    raise ValueError(
        f"objective must be 'mean' or one of {list(domains.index)}, got {objective!r}"
    )


def domains(target: pd.DataFrame, synthetic: pd.DataFrame) -> pd.Series:
    """Every domain's distance (see the module doc)."""
    t_trips, s_trips = _trips(target), _trips(synthetic)
    scores = {
        "trips": jsd(
            target.groupby("pid").size() - 1, synthetic.groupby("pid").size() - 1
        ),
        "activities": jsd(target["act"], synthetic["act"]),
        "modes": jsd(t_trips["mode"], s_trips["mode"]),
        "zones": zones(target, synthetic),
        "sequences": jsd(*_top(_sequences(target), _sequences(synthetic))),
        "timing": timing(target, synthetic),
        "act_durations": by_type(target, synthetic, "act", _act_duration),
        "trip_durations": by_type(t_trips, s_trips, "mode", _trip_duration),
        "distances": by_type(t_trips, s_trips, "mode", _log_distance),
        "speeds": by_type(t_trips, s_trips, "mode", _log_speed),
    }
    if len(synthetic):
        rates = correctness(synthetic).mean()
        scores.update({str(k): float(v) for k, v in rates.items()})
    else:
        scores.update(dict.fromkeys(CORRECTNESS, 1.0))
    return pd.Series(scores)[list(DOMAINS)]


def jsd(target: pd.Series | np.ndarray, synthetic: pd.Series | np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2) of two samples' value frequencies, or
    of two count vectors (numpy arrays of the same length)."""
    if isinstance(target, np.ndarray) and isinstance(synthetic, np.ndarray):
        p, q = target.astype(float), synthetic.astype(float)
    else:
        p_counts = pd.Series(target).value_counts()
        q_counts = pd.Series(synthetic).value_counts()
        index = p_counts.index.union(q_counts.index)
        p = p_counts.reindex(index, fill_value=0).to_numpy(float)
        q = q_counts.reindex(index, fill_value=0).to_numpy(float)
    if p.sum() == 0 or q.sum() == 0:
        return 0.0 if p.sum() == q.sum() else 1.0
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray) -> float:
        nonzero = a > 0
        return float((a[nonzero] * np.log2(a[nonzero] / m[nonzero])).sum())

    return max(0.0, (kl(p) + kl(q)) / 2)


def emd(target: np.ndarray, synthetic: np.ndarray) -> float:
    """Earth mover's distance (1-Wasserstein) between two samples of values: the
    area between their empirical CDFs, in the values' units."""
    u, v = np.sort(target), np.sort(synthetic)
    if not len(u) or not len(v):
        return 0.0 if len(u) == len(v) else float("inf")
    points = np.sort(np.concatenate([u, v]))
    cdf_u = np.searchsorted(u, points[:-1], side="right") / len(u)
    cdf_v = np.searchsorted(v, points[:-1], side="right") / len(v)
    return float(np.sum(np.abs(cdf_u - cdf_v) * np.diff(points)))


def by_type(
    target: pd.DataFrame,
    synthetic: pd.DataFrame,
    column: str,
    values: Callable[[pd.DataFrame], pd.Series | np.ndarray],
) -> float:
    """Target-weighted mean over types (values of `column`) of the EMD of
    `values(rows)` (missing values dropped), in standard deviations of the
    target's values for the type (or over all types, where a type's are all
    equal or fewer than MIN_TYPE_VALUES). A type the synthetic plans lack
    scores 1."""

    def known(rows: pd.DataFrame) -> np.ndarray:
        x = np.asarray(values(rows), dtype=float)
        return x[~np.isnan(x)]

    pooled = float(np.std(known(target))) if len(target) else 0.0
    total, weight = 0.0, 0
    for kind, rows in target.groupby(column, observed=True):
        t, s = known(rows), known(synthetic[synthetic[column] == kind])
        if not len(t):
            continue
        own = float(np.std(t)) if len(t) >= MIN_TYPE_VALUES else 0.0
        scale = own or pooled
        if not len(s):
            score = 1.0
        elif scale == 0:  # every target value equal: any difference is total
            score = float(emd(t, s) > 0)
        else:
            score = emd(t, s) / scale
        total += len(t) * score
        weight += len(t)
    return total / weight if weight else 0.0


def zones(target: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    """Target-weighted mean over activity types of the JSD of known zones (0
    when the target knows none)."""
    target = target[target["zone"] != UNKNOWN_ZONE]
    synthetic = synthetic[synthetic["zone"] != UNKNOWN_ZONE]
    total, weight = 0.0, 0
    for act, rows in target.groupby("act", observed=True):
        total += len(rows) * jsd(
            rows["zone"], synthetic.loc[synthetic["act"] == act, "zone"]
        )
        weight += len(rows)
    return total / weight if weight else 0.0


def timing(target: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    """Mean over minutes of the JSD of what people are doing (each activity,
    or travelling)."""
    states = sorted(set(target["act"]) | set(synthetic["act"])) + ["<travel>"]
    p, q = occupancy(target, states), occupancy(synthetic, states)
    return float(np.mean([jsd(p[:, t], q[:, t]) for t in range(DAY)]))


def occupancy(plans: pd.DataFrame, states: list[str]) -> np.ndarray:
    """People in each state [states, DAY] at each minute."""
    diff = np.zeros((len(states), DAY + 1))
    index = {s: i for i, s in enumerate(states)}
    acts = plans["act"].map(index).to_numpy(int)
    start = plans["start"].clip(0, DAY).to_numpy(int)
    end = plans["end"].clip(0, DAY).to_numpy(int)
    np.add.at(diff, (acts, start), 1)
    np.add.at(diff, (acts, end), -1)
    trips = plans["trip_duration"].notna().to_numpy()
    trip_end = (end + plans["trip_duration"].fillna(0).to_numpy(int)).clip(0, DAY)
    travel = index["<travel>"]
    np.add.at(diff[travel], end[trips], 1)
    np.add.at(diff[travel], trip_end[trips], -1)
    return np.cumsum(diff, axis=1)[:, :DAY]


def valid(plans: pd.DataFrame) -> pd.Series:
    """Per person: starts at 0, ends at DAY, and each activity starts when the
    previous trip ends."""
    groups = plans.groupby("pid")
    arrival = plans["end"] + plans["trip_duration"]
    gaps = (groups["start"].shift(-1) - arrival).fillna(0)
    chained = (gaps == 0) & (plans["end"] >= plans["start"])
    ok = chained.groupby(plans["pid"]).all()
    ok &= groups["start"].first() == 0
    ok &= groups["end"].last() == DAY
    return ok


# ---------------------------------------------------------------- correctness

# activities at a fixed facility per zone: returning to one closes a tour
FIXED_FACILITIES = ("work", "education")
# activities that should never follow themselves
NO_REPEAT = ("home", "work", "education")
# modes of a private vehicle the traveller drives and leaves at the destination
# (bikes are left out: they are not tracked)
PRIVATE_MODES = ("car", "van", "motorbike", "motorcycle", "moped")
# tour legs may exceed the sum of the others by this much (relative, km)
TOUR_REL_TOL = 0.2
TOUR_ABS_TOL = 0.5


def facilities(plans: pd.DataFrame) -> np.ndarray:
    """A facility id per plan row (pid-sorted, in seq order): home is one
    facility; work and education one per zone; any other activity a new
    facility each time. Ids are unique within a person only."""
    act = plans["act"].astype(str).to_numpy()
    zone = plans["zone"].astype(str).to_numpy()
    fixed = np.isin(act, FIXED_FACILITIES)
    row = np.arange(len(plans)).astype(str)
    return np.where(
        act == HOME, HOME, np.where(fixed, act + "@" + zone, "#" + row)
    ).astype(object)


def tours(plans: pd.DataFrame) -> pd.DataFrame:
    """Closed tours: every return to a facility (see `facilities`) closes a
    tour of the trips since the last visit to it. Tours of one trip (straight
    back to the same facility) are left to the consecutive-activity check.

    Returns:
        pd.DataFrame: one row per tour: pid, legs (trips), longest (km) and
            rest (sum of the other legs, km); distances NaN if any is missing.
    """
    plans = plans.sort_values(["pid", "seq"], kind="stable")
    pid = plans["pid"].to_numpy()
    distance = plans["distance"].to_numpy(float)
    facility = facilities(plans)
    rows = []
    start = 0
    for end in np.r_[np.flatnonzero(pid[1:] != pid[:-1]) + 1, len(pid)]:
        seen: dict[object, int] = {}
        for k in range(start, end):
            i = seen.get(facility[k])
            if i is not None and k - i > 1:
                legs = distance[i:k]
                longest = legs.max()
                rows.append((pid[k], k - i, longest, legs.sum() - longest))
            seen[facility[k]] = k
        start = end
    return pd.DataFrame(rows, columns=["pid", "legs", "longest", "rest"])


def inconsistent_tours(
    tours: pd.DataFrame, rel_tol: float = TOUR_REL_TOL, abs_tol: float = TOUR_ABS_TOL
) -> pd.Series:
    """Per tour: a leg is longer than all the others together (beyond the
    tolerances), so the trip distances cannot close the tour. A two-trip tour
    must go out and back the same distance. Tours with missing distances pass."""
    return tours["longest"] > tours["rest"] * (1 + rel_tol) + abs_tol


def inconsistent_vehicles(
    plans: pd.DataFrame, private: tuple[str, ...] = PRIVATE_MODES
) -> pd.Series:
    """Per person (index pid): True where private vehicles cannot be where they
    are used. Every vehicle starts at home (as many as needed) and moves with
    its driver, staying at a trip's destination until driven again; places are
    `facilities`. A plan is inconsistent if

    - a private trip leaves somewhere other than home without a vehicle left
      there (e.g. driving from work after arriving on foot, or from a plan's
      first activity away from home), or
    - it arrives home while a vehicle taken from home that day is still
      elsewhere (e.g. driving to work and taking the bus back).

    Plans that never return home are only checked by the first rule.
    """
    plans = plans.sort_values(["pid", "seq"], kind="stable")
    pid = plans["pid"].to_numpy()
    mode = plans["mode"].astype(object).to_numpy()
    driven = np.isin(mode, list(private))
    facility = facilities(plans)
    bad: dict[object, bool] = {}
    if not len(pid):
        return pd.Series(bad, dtype=bool)
    start = 0
    for end in np.r_[np.flatnonzero(pid[1:] != pid[:-1]) + 1, len(pid)]:
        parked: dict[object, int] = {}  # vehicles left away from home
        broken = False
        for k in range(start, end - 1):
            here, there = facility[k], facility[k + 1]
            if driven[k]:
                if here != HOME:
                    if not parked.get(here):
                        broken = True
                        break
                    parked[here] -= 1
                if there != HOME:
                    parked[there] = parked.get(there, 0) + 1
            if there == HOME and any(parked.values()):
                broken = True
                break
        bad[pid[start]] = broken
        start = end
    return pd.Series(bad, dtype=bool)


def correctness(plans: pd.DataFrame) -> pd.DataFrame:
    """Per person (index pid), True where a rule is broken:

    - not_home_based: the plan does not start, or does not end, at home;
    - consecutive: home, work or education directly follows itself;
    - spatial: a tour's trip distances are inconsistent (`inconsistent_tours`);
    - invalid: the plan's times are inconsistent (see `valid`);
    - vehicle: private vehicles are used where there are none
      (`inconsistent_vehicles`).
    """
    plans = plans.sort_values(["pid", "seq"], kind="stable")
    groups = plans.groupby("pid", sort=True)
    act = plans["act"].astype(str)
    following = (act == groups["act"].shift().astype(str)) & act.isin(NO_REPEAT)
    found = tours(plans)
    spatial = inconsistent_tours(found).groupby(found["pid"]).any()
    flags = pd.DataFrame(
        {
            "not_home_based": (groups["act"].first() != HOME)
            | (groups["act"].last() != HOME),
            "consecutive": following.groupby(plans["pid"]).any(),
            "invalid": ~valid(plans),
        }
    )
    flags["spatial"] = spatial.reindex(flags.index, fill_value=False).astype(bool)
    flags["vehicle"] = inconsistent_vehicles(plans).reindex(flags.index)
    return flags[list(CORRECTNESS)]


def _trips(plans: pd.DataFrame) -> pd.DataFrame:
    return plans[plans["mode"].notna()]


def _act_duration(plans: pd.DataFrame) -> pd.Series:
    return plans["end"] - plans["start"]


def _trip_duration(trips: pd.DataFrame) -> pd.Series:
    return trips["trip_duration"]


def _log_distance(trips: pd.DataFrame) -> np.ndarray:
    return np.log10(trips["distance"].clip(lower=MIN_DISTANCE).to_numpy(float))


def _log_speed(trips: pd.DataFrame) -> np.ndarray:
    speed = trips["distance"] / (trips["trip_duration"].clip(lower=1) / 60)
    return np.log10(speed.clip(lower=MIN_SPEED).to_numpy(float))


def _sequences(plans: pd.DataFrame) -> pd.Series:
    return plans.groupby("pid")["act"].agg(lambda acts: "-".join(map(str, acts)))


def _top(target: pd.Series, synthetic: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Pool values outside the target's most common."""
    top = set(target.value_counts().index[:TOP_SEQUENCES])
    return (
        target.where(target.isin(top), "<other>"),
        synthetic.where(synthetic.isin(top), "<other>"),
    )
