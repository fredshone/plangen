import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from plangen.config import LoaderConfig
from plangen.data.split import (
    equal_allocation,
    make_strata,
    matched_sample,
    split_indices,
)

# the test attributes' strata: source 700 nts, 250 ltds, 50 tus; year 2019-2022
ATTRIBUTES = pd.read_csv(Path(__file__).parent / "data" / "attributes.csv")


def counts(indices: torch.Tensor, column: str = "source") -> dict:
    return ATTRIBUTES[column].iloc[indices.numpy()].value_counts().to_dict()


def test_make_strata() -> None:
    assert (make_strata(ATTRIBUTES, []).codes == 0).all()
    source = make_strata(ATTRIBUTES, ["source"])
    assert source.names == ["source=ltds", "source=nts", "source=tus"]
    assert (np.array(source.names)[source.codes] == "source=" + ATTRIBUTES.source).all()
    # several columns: every observed joint combination, values kept exact
    joint = make_strata(ATTRIBUTES, ["source", "year"])
    assert len(joint.names) == 12 and joint.names[0] == "source=ltds, year=2019"
    assert len(np.unique(joint.codes)) == 12
    with pytest.raises(ValueError, match="strata columns \\['region'\\]"):
        make_strata(ATTRIBUTES, ["region"])


def test_equal_allocation() -> None:
    rng = np.random.default_rng(0)
    assert equal_allocation(3, 300, rng).tolist() == [100, 100, 100]
    assert sorted(equal_allocation(3, 10, rng).tolist()) == [3, 3, 4]


def test_split_is_equal_per_stratum_without_replacement() -> None:
    strata = make_strata(ATTRIBUTES, ["source"])
    cfg = LoaderConfig(val_split=0.03, test_split=0.03)
    train, val, test = split_indices(len(ATTRIBUTES), cfg, strata)
    assert counts(val) == counts(test) == {"nts": 10, "ltds": 10, "tus": 10}
    assert counts(train) == {"nts": 680, "ltds": 230, "tus": 30}
    for split in (val, test):
        assert len(split.unique()) == len(split)  # no stratum needed repeats
    together = torch.cat([train, val, test])
    assert len(together) == len(together.unique()) == len(ATTRIBUTES)
    # deterministic from the seed
    again = split_indices(len(ATTRIBUTES), cfg, strata)
    assert all(
        torch.equal(a, b) for a, b in zip((train, val, test), again, strict=True)
    )
    # round-robin order: every prefix is balanced across strata
    assert counts(val[:15]) == {"nts": 5, "ltds": 5, "tus": 5}


def test_strata_hold_out_at_most_half_and_oversample(caplog) -> None:
    strata = make_strata(ATTRIBUTES, ["source"])
    cfg = LoaderConfig(val_split=0.3, test_split=0.1)
    with caplog.at_level(logging.WARNING):
        train, val, test = split_indices(len(ATTRIBUTES), cfg, strata)
    assert counts(val) == {"nts": 100, "ltds": 100, "tus": 100}
    is_tus = ATTRIBUTES.source.iloc[val.numpy()].to_numpy() == "tus"
    tus = val[torch.from_numpy(is_tus)]
    # half the 50 tus people, each exactly 4 times; the other half train
    assert len(tus.unique()) == 25 and torch.bincount(tus).max() == 4
    assert counts(train)["tus"] == 25
    assert (
        "'source=tus' (50 people): 50% are held out of training after the "
        "validation sample; its share of 100 is oversampled from 25 people"
    ) in caplog.text
    # over 10% held out warns, without oversampling
    assert "'source=ltds' (250 people): 40% are held out" in caplog.text
    assert "'source=nts' (700 people): 14% are held out" in caplog.text
    # tus is at its cap, so the test split skips it and shares among the rest
    assert counts(test) == {"nts": 50, "ltds": 50}
    assert "1 strata are skipped in the test sample" in caplog.text
    # repeats stay within a split
    assert not set(val.tolist()) & (set(test.tolist()) | set(train.tolist()))


def test_stratum_fractions_are_configurable(caplog) -> None:
    strata = make_strata(ATTRIBUTES, ["source"])
    cfg = LoaderConfig(
        val_split=0.15, max_stratum_fraction=1.0, warn_stratum_fraction=0.5
    )
    with caplog.at_level(logging.WARNING):
        train, val, _ = split_indices(len(ATTRIBUTES), cfg, strata)
    assert counts(val) == {"nts": 50, "ltds": 50, "tus": 50}
    assert len(val.unique()) == 150  # every tus person, no repeats
    assert "tus" not in counts(train)
    # only tus (100% held out) is over the 50% warning level
    assert "'source=tus' (50 people): 100% are held out" in caplog.text
    assert "ltds" not in caplog.text


def test_matched_sample_matches_strata_from_the_pool(caplog) -> None:
    strata = make_strata(ATTRIBUTES, ["source"])
    cfg = LoaderConfig(val_split=0.1, strata=["source"])
    train, val, _ = split_indices(len(ATTRIBUTES), cfg, strata)
    like = np.unique(val.numpy())
    picked = matched_sample(strata, train.numpy(), like, np.random.default_rng(0))
    assert len(np.unique(picked)) == len(picked) == len(like)
    assert set(picked) <= set(train.numpy())
    assert (
        np.bincount(strata.codes[picked]).tolist()
        == np.bincount(strata.codes[like]).tolist()
    )
    # a stratum the pool cannot fill gives what it has, with a warning
    pool = train.numpy()[ATTRIBUTES["source"].iloc[train.numpy()].ne("tus").to_numpy()]
    pool = np.r_[
        pool,
        train.numpy()[ATTRIBUTES["source"].iloc[train.numpy()].eq("tus").to_numpy()][
            :2
        ],
    ]
    with caplog.at_level(logging.WARNING):
        short = matched_sample(strata, pool, like, np.random.default_rng(0))
    assert "short" in caplog.text
    assert (np.array(strata.names)[strata.codes[short]] == "source=tus").sum() == 2
    # and the rest are filled at random from the pool, keeping the size
    assert len(np.unique(short)) == len(short) == len(like)
    assert set(short) <= set(pool)
