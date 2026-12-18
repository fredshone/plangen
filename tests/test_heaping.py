import numpy as np
import pandas as pd

from plangen.evaluation import correctness
from plangen.evaluation.heaping import (
    deheap,
    deheap_plans,
    fit_heaping,
    fit_plan_heaping,
)


def rounded(n: int, levels: list[float], p: list[float], seed: int = 0) -> np.ndarray:
    """Lognormal values, each rounded at a level drawn with probabilities p."""
    rng = np.random.default_rng(seed)
    true = rng.lognormal(1.5, 0.8, n)
    level = rng.choice(levels, size=n, p=p)
    values = np.round(true / level) * level
    return values[values > 0]


def test_recovers_levels():
    values = rounded(50_000, [0.1, 0.5, 1.0], [0.3, 0.3, 0.4])
    heaping = fit_heaping(values)
    assert heaping is not None
    assert np.allclose(heaping.levels, [0.1, 0.5, 1.0])


def test_unrounded_values_have_no_heaping():
    values = np.random.default_rng(0).lognormal(1, 1, 20_000)
    assert fit_heaping(values) is None


def test_no_spurious_levels_without_heaping():
    # whole minutes, no preference for round values
    values = np.random.default_rng(0).integers(1, 120, 20_000).astype(float)
    heaping = fit_heaping(values)
    assert heaping is not None and heaping.levels == [1.0]


def test_deheap_spreads_heaps_within_their_intervals():
    values = rounded(50_000, [0.1, 1.0], [0.5, 0.5])
    heaping = fit_heaping(values)
    spread = deheap(values, heaping, np.random.default_rng(1))
    on_whole = np.isclose(values, np.round(values))
    assert np.isclose(spread, np.round(spread)).mean() < 0.01
    # a reported whole number moves at most half the coarsest level
    assert np.abs(spread - values)[on_whole].max() <= 0.5 + 1e-9
    assert (spread > 0).all()


def test_deheap_plans_keeps_plans_valid():
    rng = np.random.default_rng(0)
    rows: list[tuple] = []
    for pid in range(300):
        t, seq = 0, 0
        for _ in range(int(rng.integers(1, 4))):
            end = t + int(rng.choice([30, 60, 90, 120, 125]))
            trip = int(rng.choice([5, 10, 15, 30, 7]))
            rows.append(
                (
                    pid,
                    seq,
                    "home" if seq == 0 else "other",
                    t,
                    end,
                    "car",
                    trip,
                    float(rng.choice([1.6, 3.2, 4.8, 2.08])),
                )
            )
            t, seq = end + trip, seq + 1
        rows.append((pid, seq, "home", t, 1440, None, np.nan, np.nan))
    plans = pd.DataFrame(
        rows,
        columns=[
            "pid",
            "seq",
            "act",
            "start",
            "end",
            "mode",
            "trip_duration",
            "distance",
        ],
    )
    plans["zone"] = "unknown"
    out = deheap_plans(plans, fit_plan_heaping(plans), np.random.default_rng(1))
    assert correctness(out)["invalid"].sum() == 0
    trips = out[out["mode"].notna()]
    assert (trips["trip_duration"] >= 1).all()
    days = out.groupby("pid").apply(
        lambda g: (g["end"] - g["start"]).sum() + g["trip_duration"].fillna(0).sum()
    )
    assert (days == 1440).all()


def _trip_plans(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """One-trip plans: walks and car trips, NTS-like rounding, and a few
    implausible reports."""
    rng = np.random.default_rng(seed)
    rows: list[tuple] = []
    for pid in range(n):
        mode = "walk" if pid % 2 else "car"
        speed = (4.5 if mode == "walk" else 30) * rng.lognormal(0, 0.3) / 60
        duration = float(rng.integers(2, 40))
        distance = speed * duration
        if pid % 3 == 0:
            duration = max(round(duration / 5), 1) * 5.0
        distance = (
            max(round(distance / 1.6), 1) * 1.6
            if pid % 2
            else round(max(distance, 0.16) / 0.16) * 0.16
        )
        if pid % 97 == 0:
            distance = 30.4  # implausibly fast
        rows += [
            (pid, 0, "home", 0, 480, mode, duration, distance),
            (pid, 1, "work", 480 + int(duration), 1440, None, np.nan, np.nan),
        ]
    cols = ["pid", "seq", "act", "start", "end", "mode", "trip_duration", "distance"]
    return pd.DataFrame(rows, columns=cols).assign(zone="unknown")


def test_deheap_plans_keeps_speeds_plausible():
    plans = _trip_plans()
    heaping = fit_plan_heaping(plans)
    out = deheap_plans(plans, heaping, np.random.default_rng(1))
    trips = out[out["mode"].notna()]
    speed = trips["distance"] / trips["trip_duration"]
    low, high = heaping.speed_range(trips["mode"].to_numpy())
    assert (speed >= low * (1 - 1e-9)).all() and (speed <= high * (1 + 1e-9)).all()
    # distances leave their rounded values
    on_mile = np.isclose(trips["distance"] / 1.6, np.round(trips["distance"] / 1.6))
    assert on_mile.mean() < 0.05


def test_out_and_back_trips_stay_alike():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(300):
        # mostly whole miles, some tenths; car speeds ~30 km/h
        tenths = int(rng.integers(1, 100))
        distance = 0.16 * (tenths if pid % 3 == 0 else max(round(tenths / 10), 1) * 10)
        out = float(max(round(distance * 2), 1))
        back = out + float(rng.integers(0, 3))
        rows += [
            (pid, 0, "home", 0, 480, "car", out, distance),
            (pid, 1, "shop", 480 + int(out), 900, "car", back, distance),
            (pid, 2, "home", 900 + int(back), 1440, None, np.nan, np.nan),
        ]
    cols = ["pid", "seq", "act", "start", "end", "mode", "trip_duration", "distance"]
    plans = pd.DataFrame(rows, columns=cols).assign(zone="unknown")
    out = deheap_plans(plans, fit_plan_heaping(plans), np.random.default_rng(0))
    legs = out[out["mode"].notna()].groupby("pid")["distance"]
    # alike (the clipping to plausible speeds uses each leg's own duration)
    ratio = np.abs(legs.first() / legs.last() - 1)
    assert ratio.median() < 0.01
    assert not np.isclose(legs.first() / 1.6, np.round(legs.first() / 1.6)).all()
    # tours still close (the evaluation's tolerance)
    assert correctness(out)["spatial"].mean() < 0.01


def test_trip_rectangles_clip_corners():
    from plangen.evaluation.heaping import Heaping, PlanHeaping, trip_rectangles

    heaping = PlanHeaping(
        None, Heaping([1.0, 5.0]), Heaping([0.16, 1.6]), {"*": (0.08, 0.12)}
    )
    # 1.6 km in 15 min (6.4 km/h, plausible): rectangle 0.8-2.4 km x
    # 12.5-17.5 min; bottom-left 3.8 km/h too slow, top-right 8.2 too fast
    d_lo, d_hi, t_lo, t_hi = trip_rectangles(
        np.array([1.6]), np.array([15.0]), np.array(["walk"]), heaping
    )
    assert np.allclose([d_lo[0], t_lo[0]], [12.5 * 0.08, 12.5])
    assert np.allclose([d_hi[0], t_hi[0]], [17.5 * 0.12, 17.5])
    # implausibly fast report: distance moved to max speed at max duration
    d_lo, d_hi, t_lo, t_hi = trip_rectangles(
        np.array([4.8]), np.array([15.0]), np.array(["walk"]), heaping
    )
    assert np.allclose([d_lo[0], d_hi[0]], [17.5 * 0.12] * 2)
    assert t_lo[0] == t_hi[0] == 17.5


def test_by_type_scales_small_types_by_the_pooled_spread():
    from plangen.evaluation import by_type

    target = pd.DataFrame(
        {"mode": ["car"] * 100 + ["bike"] * 2, "x": [*range(100), 50.0, 50.001]}
    )
    synthetic = pd.DataFrame(
        {"mode": ["car"] * 100 + ["bike"] * 2, "x": [*range(100), 60.0, 60.0]}
    )
    value = by_type(target, synthetic, "mode", lambda rows: rows["x"])
    # bike: EMD ~10 over the pooled std (~29), not over its own (0.0005)
    assert value < 0.01
