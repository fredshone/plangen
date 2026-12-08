import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)


def read_table(path: Path | str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a CSV or parquet table, chosen by file suffix. If `columns` is given,
    only those of them that exist are read."""
    path = Path(path).expanduser()
    if path.suffix == ".parquet":
        if columns is not None:
            present = set(pq.read_schema(path).names)
            columns = [c for c in columns if c in present]
        return pd.read_parquet(path, columns=columns)
    usecols = None if columns is None else (lambda c: c in columns)
    return pd.read_csv(path, low_memory=False, usecols=usecols)


def write_table(data: pd.DataFrame, path: Path | str) -> None:
    """Write a CSV or parquet table, chosen by file suffix."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        data.to_parquet(path, index=False)
    else:
        data.to_csv(path, index=False)


# columns of a plan table: one row per activity, with the trip that follows it
# (mode, trip_duration, distance; missing on a plan's last activity)
PLAN_COLUMNS = [
    "pid",
    "seq",
    "act",
    "zone",
    "start",
    "end",
    "mode",
    "trip_duration",
    "distance",
]
# columns of a trip table (e.g. foundata's trips.parquet), converted on loading
TRIP_COLUMNS = ["pid", "seq", "oact", "dact", "mode", "tst", "tet", "distance"]
HOME = "home"
UNKNOWN_ZONE = "unknown"
DAY = 1440


def load_plans(path: Path | str, day: int = DAY) -> pd.DataFrame:
    """Plans from a plan table or a trip table (by its columns), sorted by pid
    and then by their order through the day.

    A plan table has one row per activity, in order:

        pid, seq, act, zone, start, end, mode, trip_duration, distance

    `start` and `end` are the activity's minutes from midnight (0 to `day`); the
    trip that follows it leaves at `end` and lasts `trip_duration` minutes, so
    the next activity starts at `end + trip_duration`. The last activity ends at
    `day` and has no trip (mode, trip_duration and distance missing). `zone` is
    the activity's location class (e.g. urban, suburban, rural, or "unknown").

    A trip table (pid, seq, oact, dact, mode, tst, tet, distance, and
    optionally ozone, dzone) is converted with `trips_to_plans`.
    """
    data = read_table(path)
    if set(TRIP_COLUMNS) <= set(data.columns):
        return trips_to_plans(data, day)
    _require_columns(data, set(PLAN_COLUMNS) - {"zone"}, "plans")
    if "zone" not in data.columns:
        data["zone"] = UNKNOWN_ZONE
    data = data[PLAN_COLUMNS].sort_values(["pid", "seq"], kind="stable")
    return typed(data.reset_index(drop=True))


def typed(plans: pd.DataFrame) -> pd.DataFrame:
    """Plan columns as strings (act, zone, mode; mode missing without a trip),
    integers (seq, start, end) and floats (trip_duration, distance)."""
    return plans.astype(
        {
            "seq": np.int64,
            "act": "str",
            "zone": "str",
            "start": np.int64,
            "end": np.int64,
            "mode": "str",
            "trip_duration": np.float64,
            "distance": np.float64,
        }
    )


def trips_to_plans(trips: pd.DataFrame, day: int = DAY) -> pd.DataFrame:
    """Plans (see `load_plans`) from trips, one row per activity: the activity
    before each trip (its origin) plus the destination of each plan's last
    trip. The first activity starts at 0 and the last ends at `day`.

    People whose trips do not chain (a trip's origin activity is not the
    previous trip's destination, trips overlap or run backwards, or times fall
    outside the day) are dropped, with a warning.
    """
    _require_columns(trips, set(TRIP_COLUMNS), "trips")
    trips = trips.sort_values(["pid", "seq"], kind="stable").reset_index(drop=True)
    for column in ("ozone", "dzone"):
        if column not in trips.columns:
            trips[column] = UNKNOWN_ZONE
        trips[column] = trips[column].fillna(UNKNOWN_ZONE).astype(str)
    pid = trips["pid"].to_numpy()
    first = np.r_[True, pid[1:] != pid[:-1]]
    last = np.r_[pid[1:] != pid[:-1], True]
    tst = trips["tst"].to_numpy(dtype=np.int64)
    tet = trips["tet"].to_numpy(dtype=np.int64)
    prev_tet = np.r_[0, tet[:-1]]
    start = np.where(first, 0, prev_tet)

    bad = (tst < start) | (tet < tst) | (tst < 0) | (tet > day)
    prev_dact = np.r_[None, trips["dact"].to_numpy()[:-1]]
    bad |= ~first & (trips["oact"].to_numpy() != prev_dact)
    if bad.any():
        bad_pids = np.unique(pid[bad])
        logger.warning(
            f"Dropping {len(bad_pids)} people whose trips do not chain "
            "(activities, times or the day's bounds)"
        )
        keep = ~np.isin(pid, bad_pids)
        trips = trips[keep].reset_index(drop=True)
        return trips_to_plans(trips, day) if len(trips) else _empty_plans()

    origins = pd.DataFrame(
        {
            "pid": pid,
            "act": trips["oact"].astype(str).to_numpy(),
            "zone": trips["ozone"].to_numpy(),
            "start": start,
            "end": tst,
            "mode": trips["mode"].astype(str).to_numpy(),
            "trip_duration": tet - tst,
            "distance": trips["distance"].to_numpy(dtype=np.float64),
        }
    )
    ends = trips[last]
    destinations = pd.DataFrame(
        {
            "pid": ends["pid"].to_numpy(),
            "act": ends["dact"].astype(str).to_numpy(),
            "zone": ends["dzone"].to_numpy(),
            "start": ends["tet"].to_numpy(dtype=np.int64),
            "end": day,
            "mode": None,
            "trip_duration": np.nan,
            "distance": np.nan,
        }
    )
    # stable sort on pid: each person's origins (in order), then their last
    # destination
    plans = pd.concat([origins, destinations], ignore_index=True)
    plans = plans.sort_values("pid", kind="stable").reset_index(drop=True)
    plans.insert(1, "seq", plans.groupby("pid").cumcount().astype(np.int64))
    return typed(plans[PLAN_COLUMNS])


# output tables, as foundata's: trips, and activity schedules in which each
# activity includes the trip that reaches it. plangen generates zone classes,
# not locations, so codes and locations are left missing.
OUTPUT_TRIP_COLUMNS = [
    "pid",
    "seq",
    "ozone",
    "dzone",
    "ocode",
    "dcode",
    "oact",
    "dact",
    "mode",
    "tst",
    "tet",
    "distance",
]
SCHEDULE_COLUMNS = ["pid", "seq", "act", "zone", "start", "end", "location"]


def plans_to_trips(plans: pd.DataFrame) -> pd.DataFrame:
    """Plans -> a trip table (the inverse of `trips_to_plans`): one row per
    trip, from each activity with a trip to the next. People who stay home all
    day have no trips."""
    plans = plans.sort_values(["pid", "seq"], kind="stable").reset_index(drop=True)
    following = plans.groupby("pid").shift(-1)
    leaving = plans["mode"].notna().to_numpy()
    origin, destination = plans[leaving], following[leaving]
    trips = pd.DataFrame(
        {
            "pid": origin["pid"].to_numpy(),
            "ozone": origin["zone"].to_numpy(),
            "dzone": destination["zone"].to_numpy(),
            "ocode": np.nan,
            "dcode": np.nan,
            "oact": origin["act"].to_numpy(),
            "dact": destination["act"].to_numpy(),
            "mode": origin["mode"].to_numpy(),
            "tst": origin["end"].to_numpy(np.int64),
            "tet": (origin["end"] + origin["trip_duration"]).to_numpy(np.int64),
            "distance": origin["distance"].to_numpy(float),
        }
    )
    trips.insert(1, "seq", trips.groupby("pid").cumcount().astype(np.int64))
    return trips[OUTPUT_TRIP_COLUMNS]


def plans_to_schedules(plans: pd.DataFrame) -> pd.DataFrame:
    """Plans -> activity schedules: one row per activity, which starts when the
    trip reaching it starts (the previous activity's end), so schedules tile
    the day with activities only."""
    plans = plans.sort_values(["pid", "seq"], kind="stable").reset_index(drop=True)
    previous_end = plans.groupby("pid")["end"].shift()
    schedules = pd.DataFrame(
        {
            "pid": plans["pid"].to_numpy(),
            "seq": plans["seq"].to_numpy(np.int64),
            "act": plans["act"].to_numpy(),
            "zone": plans["zone"].to_numpy(),
            "start": previous_end.fillna(0).to_numpy(np.int64),
            "end": plans["end"].to_numpy(np.int64),
            "location": np.nan,
        }
    )
    return schedules[SCHEDULE_COLUMNS]


def write_outputs(
    plans: pd.DataFrame, out_dir: Path | str, suffix: str = ".parquet"
) -> None:
    """Write plans as `trips` and `activity_schedules` tables in `out_dir`."""
    out_dir = Path(out_dir).expanduser()
    write_table(plans_to_trips(plans), out_dir / f"trips{suffix}")
    write_table(plans_to_schedules(plans), out_dir / f"activity_schedules{suffix}")


def stay_home_plans(
    pids: np.ndarray, zones: np.ndarray | None = None, day: int = DAY
) -> pd.DataFrame:
    """One all-day home activity per pid."""
    n = len(pids)
    plans = pd.DataFrame(
        {
            "pid": pids,
            "seq": np.zeros(n, dtype=np.int64),
            "act": HOME,
            "zone": UNKNOWN_ZONE if zones is None else zones,
            "start": np.zeros(n, dtype=np.int64),
            "end": np.full(n, day, dtype=np.int64),
            "mode": None,
            "trip_duration": np.nan,
            "distance": np.nan,
        }
    )
    return typed(plans)


def _empty_plans() -> pd.DataFrame:
    return stay_home_plans(np.zeros(0, dtype=np.int64))


def filter_people(attributes: pd.DataFrame, filters: dict | None) -> pd.DataFrame:
    """People whose attribute values are among those listed per column."""
    if not filters:
        return attributes
    _require_columns(attributes, set(filters), "attributes")
    keep = np.ones(len(attributes), dtype=bool)
    for column, values in filters.items():
        keep &= attributes[column].isin(list(values)).to_numpy()
    logger.info(f"Kept {keep.sum()} of {len(attributes)} people by {filters}")
    return attributes[keep].reset_index(drop=True)


def complete_plans(
    plans: pd.DataFrame,
    attributes: pd.DataFrame,
    stay_home: bool = True,
    home_zone: str | None = None,
    max_length: int | None = None,
    day: int = DAY,
) -> pd.DataFrame:
    """Plans for the people in `attributes`: with `stay_home`, those without a
    plan stay at home all day; with `home_zone`, home activities of unknown zone
    take that attribute's value; with `max_length`, plans of more activities
    are dropped (with a warning)."""
    plans = plans[plans["pid"].isin(attributes["pid"])]
    if stay_home:
        missing = attributes.loc[~attributes["pid"].isin(plans["pid"]), "pid"]
        if len(missing):
            logger.info(f"{len(missing)} people without a plan stay at home all day")
            plans = pd.concat(
                [plans, stay_home_plans(missing.to_numpy(), day=day)],
                ignore_index=True,
            )
            plans = plans.sort_values(["pid", "seq"], kind="stable")
    plans = plans.reset_index(drop=True)
    if home_zone is not None:
        _require_columns(attributes, {home_zone}, "attributes")
        zones = attributes.set_index("pid")[home_zone].astype(str)
        fill = (plans["act"] == HOME) & (plans["zone"] == UNKNOWN_ZONE)
        filled = plans.loc[fill, "pid"].map(zones).fillna(UNKNOWN_ZONE)
        plans.loc[fill, "zone"] = filled.to_numpy()
    if max_length is not None:
        lengths = plans.groupby("pid")["seq"].transform("size")
        long = lengths > max_length
        if long.any():
            n = plans.loc[long, "pid"].nunique()
            logger.warning(f"Dropping {n} plans of more than {max_length} activities")
            plans = plans[~long].reset_index(drop=True)
    return plans


def align_people(
    plans: pd.DataFrame, attributes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plans and person attributes for the people in both tables.

    Attributes are sorted by pid, so row i matches row i of the (pid-ordered)
    plan encoding.
    """
    if attributes.empty:
        raise ValueError("No attributes found")
    _require_columns(plans, {"pid"}, "plans")
    _require_columns(attributes, {"pid"}, "attributes")
    if plans.pid.dtype != attributes.pid.dtype:
        raise ValueError(
            f"Plans and attributes pid types differ ({plans.pid.dtype}, "
            f"{attributes.pid.dtype}), so they cannot be aligned"
        )
    # hashed unique/isin: Python sets of ~10^7 pids take tens of seconds
    plan_pids = pd.unique(plans["pid"])
    attribute_pids = pd.unique(attributes["pid"])
    in_attributes = plans["pid"].isin(attribute_pids)
    in_plans = attributes["pid"].isin(plan_pids)
    common = attributes.loc[in_plans, "pid"].nunique()
    if not common:
        raise ValueError("No common pids found between plans and attributes")
    for name, pids in [("plans", plan_pids), ("attributes", attribute_pids)]:
        if len(pids) > common:
            logger.warning(f"Removing {len(pids) - common} pids only in {name}")
    plans = plans[in_attributes]
    attributes = attributes[in_plans]
    attributes = attributes.sort_values("pid", kind="stable").reset_index(drop=True)
    return plans, attributes


def load_data(
    plans_path: Path | str,
    attributes_path: Path | str,
    stay_home: bool = True,
    home_zone: str | None = None,
    filters: dict | None = None,
    max_length: int | None = None,
    day: int = DAY,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plans and person attributes for the people in both tables, after
    `filter_people` and `complete_plans` (see `align_people`)."""
    attributes = filter_people(read_table(attributes_path), filters)
    plans = complete_plans(
        load_plans(plans_path, day),
        attributes,
        stay_home=stay_home,
        home_zone=home_zone,
        max_length=max_length,
        day=day,
    )
    plans, attributes = align_people(plans, attributes)
    logger.info(f"Loaded {len(attributes)} people from {attributes_path}")
    return plans, attributes


def _require_columns(data: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"{name} are missing columns {sorted(missing)}; found {list(data.columns)}"
        )
