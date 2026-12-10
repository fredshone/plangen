import numpy as np
import pandas as pd
import pytest

from plangen.baselines import HotDeck


def donors(rows: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pid, day, age, weight) rows -> (one-row plans, attributes)."""
    attributes = pd.DataFrame(rows, columns=["pid", "day", "age", "weight"])
    plans = pd.DataFrame(
        {"pid": attributes["pid"], "seq": 0, "act": "home", "start": 0, "end": 1440}
    )
    return plans, attributes


def recipients(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["pid", "day", "age"])


def test_exact_match_when_enough_donors() -> None:
    plans, attributes = donors(
        [(i, "mon", "young", 1.0) for i in range(3)]
        + [(10 + i, "mon", "old", 1.0) for i in range(3)]
    )
    hotdeck = HotDeck(plans, attributes, ["day", "age"], min_donors=3)
    pids, matched_on = hotdeck.match(
        recipients([(100, "mon", "old")] * 50), np.random.default_rng(0)
    )
    assert set(pids) == {10, 11, 12} and (matched_on == 2).all()


def test_relaxes_lowest_priority_first_then_min_donors() -> None:
    plans, attributes = donors(
        [(1, "mon", "old", 1.0)] + [(10 + i, "mon", "young", 1.0) for i in range(5)]
    )
    hotdeck = HotDeck(plans, attributes, ["day", "age"], min_donors=3)
    # one exact donor is too few: age is dropped, any monday donor will do
    pids, matched_on = hotdeck.match(
        recipients([(100, "mon", "old")] * 200), np.random.default_rng(0)
    )
    assert (matched_on == 1).all() and len(set(pids)) == 6
    # with day mandatory, but no monday donors, the single-donor pass then
    # the whole pool
    hotdeck = HotDeck(plans, attributes, ["day", "age"], mandatory=1, min_donors=3)
    pids, matched_on = hotdeck.match(
        recipients([(100, "tue", "old"), (101, "mon", "old")]),
        np.random.default_rng(0),
    )
    assert matched_on.tolist() == [0, 1]
    hotdeck = HotDeck(plans, attributes, ["day", "age"], mandatory=2, min_donors=3)
    pids, matched_on = hotdeck.match(
        recipients([(101, "mon", "old")]), np.random.default_rng(0)
    )
    # mandatory day and age: too few for min_donors, so the exact single donor
    assert pids.tolist() == [1] and matched_on.tolist() == [2]


def test_donors_drawn_by_weight_and_plans_relabelled() -> None:
    plans, attributes = donors([(1, "mon", "old", 3.0), (2, "mon", "old", 1.0)])
    hotdeck = HotDeck(plans, attributes, ["day", "age"], min_donors=2)
    people = recipients([(100 + i, "mon", "old") for i in range(4000)])
    pids, _ = hotdeck.match(people, np.random.default_rng(0))
    assert (pids == 1).mean() == pytest.approx(0.75, abs=0.03)
    sampled = hotdeck.sample(people.head(3), seed=1)
    assert sampled["pid"].tolist() == [100, 101, 102]
    assert (sampled["act"] == "home").all()
