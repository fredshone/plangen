"""Recursive hot-deck matching (RHDM): a non-learned conditional baseline.

Each recipient gets the complete observed plan of a donor (a training person)
whose attributes match theirs. The search starts with every matching
attribute and needs `min_donors` donors; while too few match, the
lowest-priority non-mandatory attribute is dropped. Once only mandatory
attributes are left, a single donor is enough; failing that, mandatory
attributes are dropped too, lowest priority first, down to the whole pool.
Within the accepted pool the donor is drawn with probability proportional to
their weight (with replacement: a donor may serve many recipients).

This follows the default diary assignment of eqasim as described by Dib and
Balac (2026, arXiv:2611.41212), whose exact attribute order and fallback
details live in the eqasim code; here the order is given, or ranked from the
data by `rank_attributes`.
"""

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from plangen.evaluation import domains, score

logger = logging.getLogger(__name__)


def _keys(attributes: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """One integer key per row for the joint values of `columns` (all rows one
    key when there are none); missing values are a value like any other."""
    if not columns:
        return np.zeros(len(attributes), dtype=np.int64)
    return (
        attributes[list(columns)]
        .astype("string")
        .fillna("<missing>")
        .groupby(list(columns), sort=False)
        .ngroup()
        .to_numpy()
    )


class HotDeck:
    def __init__(
        self,
        plans: pd.DataFrame,
        attributes: pd.DataFrame,
        columns: Sequence[str],
        mandatory: int = 0,
        min_donors: int = 10,
        weight: str | None = "weight",
    ) -> None:
        """Donors' plans and attributes, matched on `columns`.

        Args:
            plans (pd.DataFrame): Donors' plans (see `load_plans`), one or more
                rows per donor pid.
            attributes (pd.DataFrame): Donors' attributes: pid, every column in
                `columns`, and `weight` if given.
            columns (Sequence[str]): Matching attributes, highest priority first.
            mandatory (int): How many of the first `columns` must match while a
                single donor can be found with them.
            min_donors (int): Donors wanted before non-mandatory attributes are
                dropped.
            weight (str, optional): Donor weight column (absent or None: equal
                weights).
        """
        if not 0 <= mandatory <= len(columns):
            raise ValueError(f"mandatory must be in 0..{len(columns)}, got {mandatory}")
        missing = {"pid", *columns} - set(attributes.columns)
        if missing:
            raise ValueError(f"donor attributes are missing columns {sorted(missing)}")
        donors = attributes[attributes["pid"].isin(plans["pid"])].reset_index(drop=True)
        if donors.empty:
            raise ValueError("no donor has a plan")
        self.donors = donors
        self.columns = list(columns)
        self.mandatory = mandatory
        self.min_donors = min_donors
        self.weights = (
            donors[weight].to_numpy(dtype=float)
            if weight is not None and weight in donors.columns
            else np.ones(len(donors))
        )
        self.plans = {pid: plan for pid, plan in plans.groupby("pid", sort=False)}

    def levels(self) -> list[tuple[int, int]]:
        """The search, in order: (number of leading columns matched, donors
        needed)."""
        n, m = len(self.columns), self.mandatory
        strict = [(k, self.min_donors) for k in range(n, m - 1, -1)]
        relaxed = [(k, 1) for k in range(n, -1, -1)]
        return strict + relaxed

    def match(
        self, attributes: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Donor pid for each recipient row, and the number of leading columns
        it was matched on."""
        n = len(attributes)
        donor_rows = np.full(n, -1)
        matched_on = np.full(n, -1)
        u = rng.random(n)
        for k, need in self.levels():
            todo = np.flatnonzero(donor_rows < 0)
            if not len(todo):
                break
            columns = self.columns[:k]
            both = pd.concat(
                [self.donors[columns], attributes.iloc[todo][columns]],
                ignore_index=True,
            )
            keys = _keys(both, columns)
            donor_keys, recipient_keys = (
                keys[: len(self.donors)],
                keys[len(self.donors) :],
            )
            # donors sorted by key, with each key's span and cumulative weight
            order = np.argsort(donor_keys, kind="stable")
            sorted_keys = donor_keys[order]
            cum = np.cumsum(self.weights[order])
            first = np.searchsorted(sorted_keys, recipient_keys, side="left")
            last = np.searchsorted(sorted_keys, recipient_keys, side="right")
            ok = (last - first) >= need
            if not ok.any():
                continue
            first, last, rows = first[ok], last[ok], todo[ok]
            below = np.where(first > 0, cum[np.maximum(first - 1, 0)], 0.0)
            target = below + u[rows] * (cum[last - 1] - below)
            pick = np.searchsorted(cum, target, side="right").clip(first, last - 1)
            donor_rows[rows] = order[pick]
            matched_on[rows] = k
        return self.donors["pid"].to_numpy()[donor_rows], matched_on

    def sample(self, attributes: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
        """A donor's plan for each recipient (attributes with a pid column and
        every matching column), under the recipient's pid."""
        donors, matched_on = self.match(attributes, np.random.default_rng(seed))
        full = int((matched_on == len(self.columns)).sum())
        logger.info(
            f"RHDM: {full} of {len(attributes)} matched on all {len(self.columns)} "
            f"attributes; mean {matched_on.mean():.1f}"
        )
        plans = []
        for donor, recipient in zip(donors, attributes["pid"], strict=True):
            plan = self.plans[donor].copy()
            plan["pid"] = recipient
            plans.append(plan)
        return pd.concat(plans, ignore_index=True)


def rank_attributes(
    plans: pd.DataFrame,
    attributes: pd.DataFrame,
    columns: Sequence[str],
    seed: int = 0,
    reference_size: int = 20000,
) -> pd.Series:
    """How much each attribute tells about plans, highest first: the
    person-weighted mean over its categories of the distance (mean over
    evaluation domains) between the category's plans and everyone's, less the
    distance a random sample of the category's size gets (the sample-size
    bias). "Everyone" is a random `reference_size` of them. Rank on donors,
    not on the people to be evaluated."""
    rng = np.random.default_rng(seed)
    pids = attributes["pid"].to_numpy()
    plan_pids = plans["pid"].to_numpy()

    def plans_of(people: np.ndarray) -> pd.DataFrame:
        return plans[np.isin(plan_pids, people)]

    everyone = plans_of(rng.choice(pids, min(reference_size, len(pids)), replace=False))
    gains = {}
    for column in columns:
        total, weight = 0.0, 0
        for _, group in attributes.groupby(column, observed=True, dropna=False):
            n = len(group)
            if n < 30 or n == len(attributes):
                continue
            own = plans_of(group["pid"].to_numpy())
            random = plans_of(rng.choice(pids, n, replace=False))
            gain = score(domains(everyone, own)) - score(domains(everyone, random))
            total += n * gain
            weight += n
        gains[column] = total / weight if weight else 0.0
    return pd.Series(gains).sort_values(ascending=False)
