"""Score the README's de-heaped models (and saved RHDM plans) on the test
people with the current de-heaping code and the sweep's seeds, so model
scores, the floor and the RHDM sweep (run.py) share one scoring.

python docs/sample_size/models.py [--seeds 0 1 2 3 4] [--device cuda]
Appends to logs/sample_size/models.csv, skipping (name, seed) done.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plangen.bundle import load_checkpoint
from plangen.data.loaders import complete_plans, load_plans, read_table
from plangen.evaluation import compare, score
from plangen.evaluation.heaping import deheap_plans, fit_plan_heaping
from plangen.sample import generate

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "logs/sample_size/models.csv"  # git-ignored data
CACHE = Path("~/.cache/plangen/8fb6af88f83f8297").expanduser()
SPLIT = ["age", "sex", "employment", "employed_type", "hh_income", "hh_size",
         "hh_children", "vehicles", "has_licence", "hh_zone", "day"]
RULES = ["not_home_based", "consecutive", "spatial", "invalid", "vehicle"]
RUNS = {  # name: (model label, checkpoint or saved plans dir)
    "dh4_s2": ("AR transformer, prefix", "logs/plangen/ihjx53ix/checkpoints/best-eval.ckpt"),
    "dh4_s3": ("AR transformer, prefix", "logs/plangen/u3civf4l/checkpoints/best-eval.ckpt"),
    "nts_ar_transformer_dh": ("AR transformer, cross-attention", "logs/plangen/n3dz71rk/checkpoints/best-eval.ckpt"),
    "nts_ar_rnn_dh": ("AR RNN", "logs/plangen/erku47fa/checkpoints/best-eval.ckpt"),
    "nts_cvae_dh": ("CVAE", "logs/plangen/feuocrwz/checkpoints/best-eval.ckpt"),
    "rhdm_test": ("RHDM (outputs/rhdm_test)", "outputs/rhdm_test"),
}

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
p.add_argument("--device", default="cuda")
o = p.parse_args()

test = pd.read_parquet(CACHE / "test_plans.parquet")
test_attr = pd.read_parquet(CACHE / "test_attributes.parquet")
HEAPING = fit_plan_heaping(test)
done = set()
if OUT.exists():
    prev = pd.read_csv(OUT)
    done = set(zip(prev["name"], prev["seed"]))


def row(candidate, cand_attr, seed, real, **meta):
    rng = np.random.default_rng(1000 + seed)
    target = deheap_plans(test, HEAPING, rng)
    smooth = deheap_plans(candidate, HEAPING, rng) if real else candidate
    pop = compare(target, smooth)
    sl = compare(target, smooth, test_attr, cand_attr, split_on=SPLIT)
    if real:
        pop[RULES] = compare(target, candidate)[RULES]
        sl[RULES] = compare(target, candidate, test_attr, cand_attr, split_on=SPLIT)[RULES]
    r = meta | {"seed": seed, "pop_score": score(pop), "sl_score": score(sl)}
    r |= {f"pop_{k}": v for k, v in pop.items()}
    r |= {f"sl_{k}": v for k, v in sl.items()}
    return r


for name, (model, path) in RUNS.items():
    seeds = [s for s in o.seeds if (name, s) not in done]
    if not seeds:
        continue
    if Path(path).is_dir():
        attr = read_table(Path(path) / "held_out/attributes.parquet")
        plans = complete_plans(load_plans(Path(path) / "held_out/trips.parquet"), attr, home_zone="hh_zone")
    else:
        sampler, pe, le = load_checkpoint(path, o.device)
    for seed in seeds:
        if not Path(path).is_dir():
            attr = test_attr
            plans = generate(sampler, pe, le, test_attr, generator=torch.Generator().manual_seed(seed))
        r = row(plans, attr, seed, Path(path).is_dir(), name=name, model=model, path=path)
        pd.DataFrame([r]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        print(name, seed, f"pop={r['pop_score']*1000:.2f} sl={r['sl_score']*1000:.2f}", flush=True)
