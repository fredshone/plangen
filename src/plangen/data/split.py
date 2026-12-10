"""Train/validation/test splits, with validation and test sampled stratified by
person attributes."""

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from plangen.config import LoaderConfig

logger = logging.getLogger(__name__)


class Strata(NamedTuple):
    codes: np.ndarray  # [N] stratum id of each person
    names: list[str]  # name of each stratum id, e.g. "source=nts, year=2019"


def make_strata(attributes: pd.DataFrame, columns: list[str]) -> Strata:
    """Strata from attribute columns: each distinct joint combination of their
    values (missing values included) is a stratum. No columns give one stratum."""
    if not columns:
        return Strata(np.zeros(len(attributes), dtype=np.int64), ["all"])
    missing = [c for c in columns if c not in attributes.columns]
    if missing:
        raise ValueError(
            f"strata columns {missing} not found in attributes "
            f"{list(attributes.columns)}; set data.loader.strata to existing "
            "columns, or [] for an unstratified split"
        )
    groups = attributes.groupby(columns, dropna=False, sort=True)
    keys = [k if isinstance(k, tuple) else (k,) for k in groups.size().index]
    names = [
        ", ".join(f"{c}={v}" for c, v in zip(columns, key, strict=True)) for key in keys
    ]
    return Strata(groups.ngroup().to_numpy(), names)


def equal_allocation(strata: int, total: int, rng: np.random.Generator) -> np.ndarray:
    """An equal share of `total` for each of `strata` strata; division
    remainders go to random strata."""
    share, extra = divmod(total, strata)
    alloc = np.full(strata, share)
    alloc[rng.permutation(strata)[:extra]] += 1
    return alloc


def stratified_sample(
    strata: Strata,
    available: np.ndarray,
    size: int,
    rng: np.random.Generator,
    max_fraction: float = 0.5,
    warn_fraction: float = 0.1,
    split: str = "validation",
) -> np.ndarray:
    """Indices of `size` people from the `available` ones, the same number from
    each stratum (see `equal_allocation`), drawn without replacement.

    Held-out samples (this and earlier ones: people no longer `available`) take
    at most `max_fraction` of a stratum's people, so the rest stay in training.
    A stratum whose share is more than that is oversampled from the people it
    may give (repeats, each pass a fresh permutation). A warning is given for
    every stratum oversampled, or with more than `warn_fraction` of its people
    held out; strata that can give nobody are skipped, with a warning. The
    sample is ordered round-robin across strata, so any prefix (e.g. an
    evaluation subset) is balanced too.
    """
    names = strata.names
    population = np.bincount(strata.codes, minlength=len(names))
    left = np.bincount(strata.codes[available], minlength=len(names))
    held_out = population - left
    # people each stratum may still give without exceeding max_fraction
    cap = np.floor(max_fraction * population).astype(np.int64)
    limit = np.minimum(cap - held_out, left).clip(min=0)
    eligible = np.flatnonzero(limit > 0)
    skipped = np.flatnonzero((population > 0) & (limit == 0))
    if len(skipped):
        logger.warning(
            f"{len(skipped)} strata are skipped in the {split} sample: they cannot "
            f"give anyone without holding out over {max_fraction:.0%} of their "
            f"people: {[names[g] for g in skipped][:10]}"
        )
    if len(eligible) > size:
        logger.warning(
            f"{len(eligible)} strata but a {split} sample of {size}: "
            f"{len(eligible) - size} strata get nobody"
        )
    alloc = np.zeros(len(names), dtype=np.int64)
    if len(eligible):
        alloc[eligible] = equal_allocation(len(eligible), size, rng)
    unique = np.minimum(alloc, limit)

    # group the shuffled available people by stratum and rank them within it
    ids = rng.permutation(np.flatnonzero(available))
    codes = strata.codes[ids]
    order = np.argsort(codes, kind="stable")
    ids, codes = ids[order], codes[order]
    start = np.searchsorted(codes, np.arange(len(names)))
    rank = np.arange(len(ids)) - start[codes]
    keep = rank < unique[codes]
    picked, picked_codes, picked_rank = [ids[keep]], [codes[keep]], [rank[keep]]
    for g in np.flatnonzero(alloc > unique):
        members, extra = ids[start[g] : start[g] + unique[g]], alloc[g] - unique[g]
        passes = -(-extra // unique[g])
        repeats = np.concatenate([rng.permutation(members) for _ in range(passes)])
        picked.append(repeats[:extra])
        picked_codes.append(np.full(extra, g))
        picked_rank.append(np.arange(unique[g], alloc[g]))

    for g in np.flatnonzero(unique):
        fraction = (held_out[g] + unique[g]) / population[g]
        oversampled = alloc[g] > unique[g]
        if fraction <= warn_fraction and not oversampled:
            continue
        message = (
            f"Stratum {names[g]!r} ({population[g]} people): {fraction:.0%} are "
            f"held out of training after the {split} sample"
        )
        if oversampled:
            message += (
                f"; its share of {alloc[g]} is oversampled from {unique[g]} people "
                f"(each {alloc[g] / unique[g]:.1f} times on average), as at most "
                f"{max_fraction:.0%} of a stratum is held out"
            )
        logger.warning(message)

    sample_ids = np.concatenate(picked)
    sample_codes, sample_rank = (
        np.concatenate(picked_codes),
        np.concatenate(picked_rank),
    )
    stratum_order = rng.permutation(len(names))
    sample = sample_ids[np.lexsort((stratum_order[sample_codes], sample_rank))]
    logger.info(
        f"{split.capitalize()} sample: {len(sample)} people from {len(eligible)} "
        f"strata ({int(alloc[eligible].max()) if len(eligible) else 0} each at most)"
    )
    return sample


def matched_sample(
    strata: Strata, pool: np.ndarray, like: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Sorted indices of as many people from `pool` as `like` holds, as many
    from each stratum as `like` has, drawn without replacement. Where a
    stratum's pool runs short, the rest are drawn at random from the pool's
    other people (with a warning), so the sample keeps `like`'s size."""
    n_strata = len(strata.names)
    want = np.bincount(strata.codes[like], minlength=n_strata)
    ids = rng.permutation(pool)
    codes = strata.codes[ids]
    order = np.argsort(codes, kind="stable")
    ids, codes = ids[order], codes[order]
    start = np.searchsorted(codes, np.arange(n_strata))
    rank = np.arange(len(ids)) - start[codes]
    chosen = rank < want[codes]
    short = int(len(like) - chosen.sum())
    if short:
        short_strata = np.flatnonzero(
            want > np.bincount(codes[chosen], minlength=n_strata)
        )
        logger.warning(
            f"Matched sample is {short} people short in strata "
            f"{[strata.names[g] for g in short_strata][:10]}: filled at random"
        )
        rest = np.flatnonzero(~chosen)
        chosen[rng.choice(rest, min(short, len(rest)), replace=False)] = True
    return np.sort(ids[chosen])


def split_indices(
    n: int, cfg: LoaderConfig, strata: Strata | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """(train, val, test) row indices, deterministic from `split_seed`.

    Validation, then test (from the people left), are stratified samples
    (`stratified_sample`) of `val_split` and `test_split` of all `n` people
    (None strata: one stratum, i.e. random). Together they hold out at most
    `max_stratum_fraction` of each stratum's people; oversampled strata repeat
    people within a split, never across splits. Test reuses val when there is
    no test split; train is everyone not in either.
    """
    rng = np.random.default_rng(cfg.split_seed)
    if strata is None:
        strata = Strata(np.zeros(n, dtype=np.int64), ["all"])
    available = np.ones(n, dtype=bool)

    def sample(size: float, split: str) -> np.ndarray:
        return stratified_sample(
            strata,
            available,
            int(n * size),
            rng,
            max_fraction=cfg.max_stratum_fraction,
            warn_fraction=cfg.warn_stratum_fraction,
            split=split,
        )

    val = sample(cfg.val_split, "validation")
    available[val] = False
    if cfg.test_split is None:
        test = val
    else:
        test = sample(cfg.test_split, "test")
        available[test] = False
    train = np.flatnonzero(available)
    return (
        torch.from_numpy(train.astype(np.int64)),
        torch.from_numpy(val.astype(np.int64)),
        torch.from_numpy(test.astype(np.int64)),
    )
