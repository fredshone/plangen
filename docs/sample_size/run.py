"""RHDM with a shrinking donor pool: evaluation distance against sample size.

python docs/sample_size/run.py [--fractions 1 0.5 ...] [--seeds 0 1 2 3 4]

Donors are every NTS 2024 training person (the split of configs/nts_ar.yaml,
rebuilt here and checked against the cached test people), randomly
subsampled to each fraction (a fresh subset per seed). RHDM (matched on
MATCH_ON, min_donors 10) gives one plan per test person; plans are
de-heaped and scored against de-heaped test plans as in
logs/continuous/score.py (correctness rules on the plans as copied). The
floor (test_reference against test) is scored with the same seeds.
With --real, no RHDM: the real plans of a random n of the training people
(the same subsets) are scored against the test people as they are (name
"real"): how close n real people get, which meets the floor (itself a random
11k of training people) at n ~ 11k.
Appends to logs/sample_size/results.csv, skipping (name, fraction, seed) done.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from plangen.baselines.hotdeck import HotDeck
from plangen.config import LoaderConfig
from plangen.data.loaders import load_data
from plangen.data.split import make_strata, split_indices
from plangen.evaluation import compare, score
from plangen.evaluation.heaping import deheap_plans, fit_plan_heaping

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/sample_size/results.csv"  # git-ignored data
CACHE = Path("~/.cache/plangen/8fb6af88f83f8297").expanduser()
SPLIT = ["age", "sex", "employment", "employed_type", "hh_income", "hh_size",
         "hh_children", "vehicles", "has_licence", "hh_zone", "day"]
# RHDM matching order: rank_attributes on all training donors (fixed across
# fractions, so only the donor pool changes); reproduces outputs/rhdm_test
MATCH_ON = ["hh_zone", "employment", "age", "employed_type", "hh_size", "hh_children",
            "vehicles", "has_licence", "hh_income", "sex", "day"]
RULES = ["not_home_based", "consecutive", "spatial", "invalid", "vehicle"]
DEFAULT_FRACTIONS = [1, 1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 64, 1 / 128, 1 / 256]

p = argparse.ArgumentParser()
p.add_argument("--fractions", type=float, nargs="+", default=DEFAULT_FRACTIONS)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--min-donors", type=int, default=10)
p.add_argument("--no-floor", action="store_true")
p.add_argument("--real", action="store_true", help="score n real people's plans, not RHDM")
o = p.parse_args()

# ---------------------------------------------------------------- donors
plans, attributes = load_data(
    "~/Projects/foundata/output/nts/trips.parquet",
    "~/Projects/foundata/output/nts/binned_attributes.parquet",
    stay_home=True, home_zone="hh_zone", filters={"year": [2024]},
    max_length=24, day=1440,
)
loader = LoaderConfig(val_split=0.1, test_split=0.1, strata=[], split_seed=0,
                      warn_stratum_fraction=0.25)
train_rows, _, test_rows = (t.numpy() for t in split_indices(len(attributes), loader, make_strata(attributes, [])))
test = pd.read_parquet(CACHE / "test_plans.parquet")
test_attr = pd.read_parquet(CACHE / "test_attributes.parquet")
rebuilt = set(attributes["pid"].iloc[test_rows])
assert rebuilt == set(test_attr["pid"]), "rebuilt split does not match the cached test people"
donor_attr = attributes.iloc[train_rows].reset_index(drop=True)
assert not set(donor_attr["pid"]) & rebuilt
donor_plans = plans[plans["pid"].isin(donor_attr["pid"])]
print(f"{len(donor_attr)} training donors, {len(test_attr)} test people")

HEAPING = fit_plan_heaping(test)


def row(candidate: pd.DataFrame, cand_attr: pd.DataFrame, seed: int, **meta) -> dict:
    rng = np.random.default_rng(1000 + seed)
    target = deheap_plans(test, HEAPING, rng)
    smooth = deheap_plans(candidate, HEAPING, rng)
    pop = compare(target, smooth)
    sl = compare(target, smooth, test_attr, cand_attr, split_on=SPLIT)
    pop[RULES] = compare(target, candidate)[RULES]
    sl[RULES] = compare(target, candidate, test_attr, cand_attr, split_on=SPLIT)[RULES]
    r = meta | {"seed": seed, "pop_score": score(pop), "sl_score": score(sl)}
    r |= {f"pop_{k}": v for k, v in pop.items()}
    r |= {f"sl_{k}": v for k, v in sl.items()}
    return r


done = set()
if OUT.exists():
    prev = pd.read_csv(OUT)
    done = set(zip(prev["name"], prev["fraction"].round(8), prev["seed"]))


def save(r: dict) -> None:
    pd.DataFrame([r]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)


if not o.no_floor:
    ref = pd.read_parquet(CACHE / "test_reference_plans.parquet")
    ref_attr = pd.read_parquet(CACHE / "test_reference_attributes.parquet")
    for seed in o.seeds:
        if ("floor", 1.0, seed) in done:
            continue
        save(row(ref, ref_attr, seed, name="floor", fraction=1.0, donors=len(ref_attr))
             | {"mean_matched_on": np.nan})

for fraction in o.fractions:
    for seed in o.seeds:
        name = "real" if o.real else "rhdm"
        if (name, round(fraction, 8), seed) in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng([seed, int(round(fraction * 1e6))])
        n = max(1, int(round(fraction * len(donor_attr))))
        sub = donor_attr.iloc[np.sort(rng.choice(len(donor_attr), n, replace=False))]
        if o.real:
            real = donor_plans[donor_plans["pid"].isin(sub["pid"])]
            r = row(real, sub, seed, name="real", fraction=fraction, donors=n) | {"mean_matched_on": np.nan}
            save(r)
            print(f"real n={n} seed={seed} pop={r['pop_score']*1000:.2f} sl={r['sl_score']*1000:.2f} "
                  f"{time.time()-t0:.0f}s", flush=True)
            continue
        hotdeck = HotDeck(donor_plans[donor_plans["pid"].isin(sub["pid"])], sub,
                          MATCH_ON, min_donors=o.min_donors)
        _, matched_on = hotdeck.match(test_attr, np.random.default_rng(seed))
        gen = hotdeck.sample(test_attr, seed)
        r = row(gen, test_attr, seed, name="rhdm", fraction=fraction, donors=n)
        r["mean_matched_on"] = float(matched_on.mean())
        save(r)
        print(f"f={fraction:.5f} n={n} seed={seed} pop={r['pop_score']*1000:.2f} "
              f"sl={r['sl_score']*1000:.2f} matched={r['mean_matched_on']:.1f} "
              f"{time.time()-t0:.0f}s", flush=True)
