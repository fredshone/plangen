"""Build docs/summary.html: a one-page summary of the continuous
detail work (inline SVG charts, no dependencies). Re-run to refresh."""

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

from plangen.evaluation.heaping import deheap_plans, fit_plan_heaping

HERE = Path(__file__).parent
ROOT = HERE.parent
# inputs (git-ignored): run results under logs/ and outputs/
DATA = ROOT / "logs/continuous"
CACHE = Path("~/.cache/plangen/8fb6af88f83f8297").expanduser()

# ------------------------------------------------------------------ data
results = pd.read_csv(DATA / "results.csv")
results = results[results.snap == "none+deheap"]
# masked diffusion (logs/masked_diffusion): test seeds 0-2 like the others, and
# its validation sliced score at the test-time sampler (sampler_val_ngxkvnhs.txt)
_md = pd.read_csv(ROOT / "logs/masked_diffusion/scores.csv")
_md = _md[(_md.name == "nts_masked_diffusion_dh") & (_md.seed < 3)].drop(columns=["model", "path"])
_md = _md.assign(name="masked_diffusion_dh", split="test", snap="none+deheap")
_md_val = pd.DataFrame([{"name": "masked_diffusion_dh", "split": "val", "seed": 0, "snap": "none+deheap",
                         "sl_score": 0.02791}])
results = pd.concat([results, _md, _md_val], ignore_index=True)
results = results.groupby(["name", "split"]).tail(3)

GROUPS = [  # label, runs, trained on de-heaped plans
    ("Real people (floor)", ["floor"], None),
    ("Previous best", ["base_s2"], False),
    ("Mixture + residual head", ["mixres"], False),
    ("De-heaped training", ["dh3_s2", "dh3_s3"], True),
    ("De-heaped, mixture head", ["dh3_mix"], True),
    ("De-heaped + tour fix", ["dh4_s2", "dh4_s3"], True),
]


def metric(runs: list[str], col: str, split: str = "val") -> float | None:
    rows = results[results.name.isin(runs) & (results.split == split)]
    return float(rows[col].mean() * 1000) if len(rows) else None


groups = [g for g in GROUPS if metric(g[1], "sl_score") is not None]
floor = {c: metric(["floor"], c) for c in results.columns if c.startswith("sl_")}

# heaping example: validation trips as reported and de-heaped
plans = pd.read_parquet(CACHE / "eval_plans.parquet")
heaping = fit_plan_heaping(plans)
smooth = deheap_plans(plans, heaping, np.random.default_rng(0))
trips, smooth_trips = plans[plans["mode"].notna()], smooth[smooth["mode"].notna()]


def shares(values: pd.Series, edges: np.ndarray) -> list[float]:
    counts, _ = np.histogram(values.dropna(), edges)
    return (counts / max(len(values.dropna()), 1) * 100).tolist()


dur_edges = np.arange(0.5, 61.5, 1.0)
dist_edges = np.arange(0.0, 8.01, 0.16)
heap = {
    "dur": (dur_edges, shares(trips.trip_duration, dur_edges), shares(smooth_trips.trip_duration, dur_edges)),
    "dist": (dist_edges, shares(trips.distance, dist_edges), shares(smooth_trips.distance, dist_edges)),
}

# age slices (validation, minus floor)
text = (DATA / "age_slices_dh.txt").read_text()


def age_table(domain: str) -> pd.DataFrame:
    block = text.split(f"{domain}: minus floor (x1000)\n")[1].split("\n\n")[0]
    lines = [ln.split() for ln in block.strip().splitlines()]
    header, body = lines[0], lines[1:]
    return pd.DataFrame({r[0]: list(map(float, r[1:])) for r in body}, index=header).T


AGES = ["0-8", "8-16", "16-26", "26-35", "35-42", "42-50", "50-57", "57-65", "65-74", "74-100"]
ages = {d: age_table(d).loc[AGES] for d in ("trip_durations", "speeds", "distances")}

# ------------------------------------------------------------------ svg helpers
W = 640
REPORTED, DEHEAPED = "var(--series-2)", "var(--series-1)"


def esc(s: object) -> str:
    return html.escape(str(s))


def hbars(rows: list[tuple[str, float, str, str]], ref: float | None, unit: str, title: str,
          W: int = W) -> str:
    """Horizontal bars: (label, value, colour, tooltip); a dashed floor line."""
    left, right, bar, gap, top = (190, 70, 18, 10, 26) if W >= 600 else (166, 46, 16, 8, 26)
    h = top + len(rows) * (bar + gap) + 26
    vmax = max([v for _, v, _, _ in rows] + [ref or 0]) * 1.08
    x = lambda v: left + (W - left - right) * v / vmax  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(title)}">']
    for i, (label, v, colour, tip) in enumerate(rows):
        y = top + i * (bar + gap)
        w = max(x(v) - left, 1)
        out.append(
            f'<g class="mark"><title>{esc(tip)}</title>'
            f'<rect x="{left - 4}" y="{y - gap / 2}" width="{W - left}" height="{bar + gap}" fill="transparent"/>'
            f'<path d="M{left},{y} h{w - 4} a4,4 0 0 1 4,4 v{bar - 8} a4,4 0 0 1 -4,4 h{-(w - 4)} z" fill="{colour}"/>'
            f'<text x="{left - 10}" y="{y + bar / 2 + 4}" text-anchor="end" class="lab">{esc(label)}</text>'
            f'<text x="{x(v) + 6}" y="{y + bar / 2 + 4}" class="val">{v:.1f}{unit}</text></g>'
        )
    if ref is not None:
        out.append(
            f'<line x1="{x(ref)}" x2="{x(ref)}" y1="{top - 8}" y2="{h - 18}" class="ref"/>'
            f'<text x="{x(ref)}" y="{top - 12}" text-anchor="middle" class="note">real people {ref:.1f}{unit}</text>'
        )
    out.append(f'<line x1="{left}" x2="{left}" y1="{top - 6}" y2="{h - 18}" class="axis"/></svg>')
    return "".join(out)


def model_rows(col: str, scale: float = 1.0) -> list[tuple[str, float, str, str]]:
    rows = []
    for label, runs, deheaped in groups:
        if runs == ["floor"]:
            continue
        v = metric(runs, col) * scale
        colour = DEHEAPED if deheaped else REPORTED
        seeds = ", ".join(runs)
        rows.append((label, v, colour, f"{label}: {v:.1f} ({seeds}; mean of 3 sampling seeds each)"))
    return rows


def lines(series: list[tuple[str, list[float], str, str]], xs: list[str] | np.ndarray, title: str,
          ylab: str, zero: bool = False, xlab: str = "", ticks: list[int] | None = None,
          W: int = 420, tick_labels: list[str] | None = None) -> str:
    """Line chart: (name, values, colour, dash) per series; one y axis."""
    left, right, top, bottom, h = 44, 118, 14, 40, 250
    n = len(xs)
    vals = [v for _, s, _, _ in series for v in s]
    lo, hi = (min(vals + [0]), max(vals + [0])) if zero else (0, max(vals))
    pad = (hi - lo) * 0.08
    lo, hi = (lo - pad if zero else 0), hi + pad
    X = lambda i: left + (W - left - right) * i / (n - 1)  # noqa: E731
    Y = lambda v: top + (h - top - bottom) * (hi - v) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(title)}">']
    for t in np.linspace(lo, hi, 5)[1:-1] if not zero else [v for v in np.arange(-60, 80, 20) if lo < v < hi]:
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" class="tick">{t:.0f}</text>')
    if zero:
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" class="ref"/>'
                   f'<text x="{W - right + 6}" y="{Y(0) + 4:.1f}" class="note">real people</text>')
    out.append(f'<line x1="{left}" x2="{W - right}" y1="{h - bottom}" y2="{h - bottom}" class="axis"/>')
    for i in ticks if ticks is not None else range(n):
        label = tick_labels[(ticks or []).index(i)] if tick_labels else xs[i]
        out.append(f'<text x="{X(i):.1f}" y="{h - bottom + 16}" text-anchor="middle" class="tick">{esc(label)}</text>')
    if xlab:
        out.append(f'<text x="{(left + W - right) / 2}" y="{h - 6}" text-anchor="middle" class="tick">{esc(xlab)}</text>')
    out.append(f'<text x="12" y="{(top + h - bottom) / 2}" transform="rotate(-90 12 {(top + h - bottom) / 2})" '
               f'text-anchor="middle" class="tick">{esc(ylab)}</text>')
    ends = []
    for name, s, colour, dash in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(s))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2" '
                   f'stroke-dasharray="{dash}" stroke-linejoin="round"/>')
        if zero:
            for i, v in enumerate(s):
                out.append(f'<g class="mark"><title>{esc(name)}, age {esc(xs[i])}: {v:+.1f}</title>'
                           f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="9" fill="transparent"/>'
                           f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" fill="{colour}" stroke="var(--surface-1)" stroke-width="2"/></g>')
        ends.append([Y(s[-1]), name, colour])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    for y, name, colour in ends:
        out.append(f'<text x="{W - right + 6}" y="{y + 4:.1f}" class="lab">{esc(name)}</text>')
    if not zero:  # hover columns
        for i in range(n):
            tip = f"{xs[i]}: " + "; ".join(f"{nm} {s[i]:.1f}%" for nm, s, _, _ in series)
            w = (W - left - right) / (n - 1)
            out.append(f'<g class="col"><title>{esc(tip)}</title><rect x="{X(i) - w / 2:.1f}" y="{top}" '
                       f'width="{w:.1f}" height="{h - top - bottom}" fill="transparent"/></g>')
    out.append("</svg>")
    return "".join(out)


def legend(items: list[tuple[str, str]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{c}"></i>{esc(t)}</span>' for t, c in items) + "</div>"


# ------------------------------------------------------------------ charts
model_legend = legend([("trained on reported plans", REPORTED), ("trained on de-heaped plans", DEHEAPED)])

centres_d = ((heap["dur"][0][:-1] + heap["dur"][0][1:]) / 2).astype(int).tolist()
chart_dur = lines(
    [("as reported", heap["dur"][1], REPORTED, ""), ("de-heaped", heap["dur"][2], DEHEAPED, "")],
    [str(c) for c in centres_d], "Trip durations, reported vs de-heaped", "% of trips",
    xlab="trip duration (minutes)", ticks=[i for i, c in enumerate(centres_d) if c % 10 == 0 or c == 1])
centres_k = (heap["dist"][0][:-1] + heap["dist"][0][1:]) / 2
chart_dist = lines(
    [("as reported", heap["dist"][1], REPORTED, ""), ("de-heaped", heap["dist"][2], DEHEAPED, "")],
    [f"{c:.1f}" for c in centres_k], "Trip distances, reported vs de-heaped", "% of trips",
    xlab="trip distance (km); ticks at whole miles",
    ticks=[int(np.argmin(np.abs(centres_k - m * 1.6))) for m in range(1, 6)],
    tick_labels=[f"{m * 1.6:.1f}" for m in range(1, 6)])

score_rows = model_rows("sl_score")
chart_score = hbars(score_rows, floor["sl_score"], "", "Overall sliced score by model")

domain_charts = []
for col, title, scale, unit in [
    ("sl_trip_durations", "Trip durations", 1, ""),
    ("sl_distances", "Trip distances", 1, ""),
    ("sl_speeds", "Trip speeds", 1, ""),
    ("sl_spatial", "People with a tour that cannot close", 0.1, "%"),
]:
    domain_charts.append(
        f"<figure><figcaption>{title}</figcaption>"
        + hbars(model_rows(col, scale), floor[col] * scale, unit, title, W=420) + "</figure>")

ages_series = []
for d, title in [("trip_durations", "Trip durations"), ("speeds", "Trip speeds")]:
    t = ages[d]
    ages_series.append(
        f"<figure><figcaption>{title}: gap to real people by age (×1000; 0 = as good as real data)</figcaption>"
        + lines([("Previous best", t["base_s2"].tolist(), REPORTED, ""),
                 ("De-heaped", ((t["dh3_s2"] + t["dh3_s3"]) / 2).tolist(), DEHEAPED, "")],
                AGES, title, "gap to real people", zero=True, xlab="age group",
                ticks=[0, 2, 4, 6, 9])
        + "</figure>")

# ------------------------------------------------------------------ numbers
prev = metric(["base_s2"], "sl_score")
best_label, best_runs, _ = min((g for g in groups if g[2]), key=lambda g: metric(g[1], "sl_score"))
best = metric(best_runs, "sl_score")
closed = (prev - best) / (prev - floor["sl_score"]) * 100
test = {lab: metric(runs, "sl_score", "test") for lab, runs, _ in groups}
on_mile = lambda x: np.isclose(x / 1.6, np.round(x / 1.6), atol=1e-3).mean() * 100  # noqa: E731
rep_mile, deh_mile = on_mile(trips.distance.dropna()), on_mile(smooth_trips.distance.dropna())
rep5 = (trips.trip_duration % 5 == 0).mean() * 100
deh5 = (smooth_trips.trip_duration % 5 == 0).mean() * 100

table_rows = "".join(
    f"<tr><td>{esc(lab)}</td><td>{metric(runs, 'sl_score'):.1f}</td><td>{test[lab]:.1f}</td>"
    f"<td>{metric(runs, 'sl_trip_durations'):.0f}</td><td>{metric(runs, 'sl_distances'):.0f}</td>"
    f"<td>{metric(runs, 'sl_speeds'):.0f}</td><td>{metric(runs, 'sl_spatial') / 10:.1f}%</td></tr>"
    for lab, runs, _ in groups)

VARIATIONS = [
    ("Categorical bins (baseline)", "Each value predicted as a bin (1-15 minute or ~15% distance bins), sampled within the bin.", "The reference model."),
    ("Mixture output head", "Values as a smooth mixture of distributions instead of bins.", "Worse on reported data. With de-heaped data: no better than bins."),
    ("Mixture + residual head", "Smooth mixture plus a free adjustment per bin.", "Best on reported data, mostly by smoothing over rounding. Superseded by de-heaping."),
    ("Smoothed training labels", "Spread each target over neighbouring bins.", "Mixed: helped on test, hurt on validation."),
    ("Weight averaging (EMA)", "Average model weights over training steps.", "No gain."),
    ("Label skip connection", "Feed the person's attributes straight to the output.", "No gain."),
    ("Predict speed, not duration", "Predict trip speed; derive duration from distance.", "Worse."),
    ("Sampling temperature", "Sharpen or flatten sampling per field.", "Not robust: gains on test reversed on validation."),
    ("Sampling from observed values", "Draw values from real data within each bin.", "Rejected: would not generalise to other surveys."),
    ("De-heaped training data", "Train on plans with survey rounding undone.", "The step change (section 3)."),
]
var_rows = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(c)}</td></tr>" for a, b, c in VARIATIONS)


# ------------------------------------------------------------------ architectures (test, reported plans)
arch = pd.read_csv(ROOT / "outputs/breakdown/domains.csv", header=[0, 1], index_col=0) * 1000
ARCH = [  # key, label, description
    ("rhdm", "RHDM (hot-deck)", "Not learned. Each test person gets the complete real plan of a training person with "
     "matching attributes, drawn by survey weight. Attributes are matched in order of how much they tell about plans "
     "(home zone, employment, age, ...); the least informative is dropped until at least 10 donors match."),
    ("prefix", "AR transformer, prefix", "Autoregressive: a causal transformer generates the plan one step at a "
     "time, each step attending to all earlier ones. The person's attributes are embedded as tokens placed before the "
     "first step, so every step can attend to them."),
    ("transformer", "AR transformer, cross-attention", "The same step-by-step transformer, but the attributes are "
     "encoded separately (2 attention layers) and read by each step through cross-attention, as in an "
     "encoder-decoder model."),
    ("rnn", "AR RNN", "The same step-by-step generation with a recurrent network (LSTM). Its state starts from the "
     "attribute embedding, and the attributes are fed in again at every step. Each step sees earlier ones only through "
     "the recurrent state, not by attention."),
    ("cvae", "CVAE", "Conditional variational autoencoder. An encoder (transformer) compresses a whole real plan into a "
     "small latent code (8 numbers), a prior predicts that code from the attributes, and an LSTM decoder generates the "
     "plan from the code and attributes. To generate, a code is drawn from the prior; the variety between plans comes "
     "from the code as well as from sampling."),
    ("md", "Masked diffusion", "After DiaryBridge (arXiv:2610.17109). Not step by step: the whole plan is a fixed "
     "grid of tokens (length, then each step's activity, zone, mode, departure time, distance and trip duration). "
     "Training hides a random share of tokens and a bidirectional transformer learns to fill them in. Generation "
     "starts fully hidden and reveals tokens a few at a time, length first, with the attributes held fixed. "
     "Probably undertrained (see above)."),
]
# trained settings (from the evaluated checkpoints; sweep-best configs)
ARCH_SIZE = {
    "rhdm": "no parameters; 88k training donors",
    "prefix": "6 layers, width 192, 4 heads · 3.6M parameters · 2 training seeds",
    "transformer": "6 layers, width 192, 8 heads · 4.8M parameters",
    "rnn": "3-layer LSTM, width 384 · 5.8M parameters",
    "cvae": "latent 8, width 256, 2 encoder and 3 decoder layers · 6.0M parameters",
    "md": "6 layers, width 384, 8 heads · 12.1M parameters · sampled one token per step",
}
DOMAIN_GROUPS = [
    ("Plan structure", [("trips", "trips per person"), ("activities", "activity shares"), ("modes", "mode shares"),
                        ("zones", "activity zones"), ("sequences", "activity sequences"), ("timing", "time of day")]),
    ("Continuous detail", [("act_durations", "activity durations"), ("trip_durations", "trip durations"),
                           ("distances", "trip distances"), ("speeds", "trip speeds")]),
    ("Correctness", [("not_home_based", "not home-based"), ("consecutive", "repeated activity"),
                     ("spatial", "tours that cannot close"), ("invalid", "invalid timing"), ("vehicle", "vehicle use")]),
]
DOMAINS = [d for _, items in DOMAIN_GROUPS for d, _ in items]
CAP = 30.0
# de-heaped comparison (test): runs per architecture, from results.csv
ARCH_RUNS = {"floor": ["floor"], "rhdm": ["rhdm"], "prefix": ["dh4_s2", "dh4_s3"],
             "transformer": ["nts_ar_transformer_dh"], "rnn": ["nts_ar_rnn_dh"], "cvae": ["nts_cvae_dh"],
             "md": ["masked_diffusion_dh"]}


def from_results(prefix: str, split: str = "test") -> pd.DataFrame:
    table = {k: {d: metric(r, f"{prefix}_{d}", split) for d in DOMAINS} | {"score": metric(r, f"{prefix}_score", split)}
             for k, r in ARCH_RUNS.items()}
    return pd.DataFrame(table).dropna(axis=1, how="any")


new_sl, new_pop = from_results("sl"), from_results("pop")
old_sl, old_pop = arch["sliced"], arch["population"]


def cell(v: float) -> str:
    share = min(abs(v) / CAP, 1) * 100
    pole = "var(--div-pos)" if v > 0 else "var(--div-neg)"
    strong = " strong" if share > 55 else ""
    return (f'<td class="hc{strong}" style="background:color-mix(in oklab, {pole} {share:.0f}%, var(--div-mid))" '
            f'title="{v:+.1f} vs real people">{v:+.1f}</td>')


def arch_views(sl: pd.DataFrame, pop: pd.DataFrame) -> tuple[str, str, str]:
    """Bar chart, description table and domain heat table for the
    architectures present in `sl` (columns: floor + architecture keys)."""
    present = sorted([(k, lab, d) for k, lab, d in ARCH if k in sl.columns], key=lambda p: sl.loc["score", p[0]])
    floor_score = sl.loc["score", "floor"]
    bars = hbars([(lab, sl.loc["score", k], DEHEAPED if k == "prefix" else "var(--neutral)",
                   f"{lab}: sliced {sl.loc['score', k]:.1f}, population {pop.loc['score', k]:.1f}")
                  for k, lab, _ in present], floor_score, "", "Sliced score by architecture")
    desc = "".join(
        f"<tr><td><b>{esc(lab)}</b></td><td>{esc(d)}<br><small style='color:var(--text-secondary)'>"
        f"{esc(ARCH_SIZE.get(k, ''))}</small></td><td class='num'>{pop.loc['score', k]:.1f}</td>"
        f"<td class='num'>{sl.loc['score', k]:.1f}</td><td class='num'>{sl.loc['score', k] - floor_score:+.1f}</td></tr>"
        for k, lab, d in present)
    heat = ['<table class="heat"><tr><th>Domain</th><th class="num">Real people</th>'
            + "".join(f'<th class="num">{esc(lab)}</th>' for _, lab, _ in present) + "</tr>"]
    for group, items in DOMAIN_GROUPS:
        heat.append(f'<tr class="grp"><td colspan="{len(present) + 2}">{group}</td></tr>')
        for key, name in items:
            heat.append(f"<tr><td>{esc(name)}</td><td class='num'>{sl.loc[key, 'floor']:.1f}</td>"
                        + "".join(cell(sl.loc[key, k] - sl.loc[key, 'floor']) for k, _, _ in present) + "</tr>")
    heat.append(f"<tr class='tot'><td>Overall (mean of 15)</td><td class='num'>{floor_score:.1f}</td>"
                + "".join(cell(sl.loc['score', k] - floor_score) for k, _, _ in present) + "</tr></table>")
    return bars, desc, "".join(heat)


chart_arch, arch_desc, heat_table = arch_views(new_sl, new_pop)
old_chart, old_desc, old_heat = arch_views(old_sl, old_pop)
afloor = new_sl.loc["score", "floor"]
dh_test = metric(["dh4_s2", "dh4_s3"], "sl_score", "test")
dh_floor_test = metric(["floor"], "sl_score", "test")
missing = [lab for k, lab, _ in ARCH if k not in new_sl.columns]

def score_of(k: str) -> float:
    return new_sl.loc["score", k]


learned = [k for k in ("prefix", "transformer", "rnn", "cvae", "md") if k in new_sl.columns]
ranking = sorted(learned, key=score_of)
label = {k: lab for k, lab, _ in ARCH}
STANDS = "\n".join([
    f"<li><b>{esc(label[ranking[0]])} is the best learned model</b>: {score_of(ranking[0]):.1f} against "
    f"{afloor:.1f} for real people on test (sliced). Ranking: "
    + ", ".join(f"{esc(label[k])} {score_of(k):.1f}" for k in ranking)
    + ". On validation, where models are selected: "
    + ", ".join(f"{esc(label[k])} {metric(ARCH_RUNS[k], 'sl_score', 'val'):.1f}"
                for k in sorted(learned, key=lambda k: metric(ARCH_RUNS[k], 'sl_score', 'val')))
    + f" (real people {metric(['floor'], 'sl_score', 'val'):.1f}).</li>",
    "<li><b>The continuous-detail gap was mostly survey rounding.</b> Trained and scored with rounding undone, the AR "
    "models' trip durations and distances reach real-data level; before, these were their weakest domains (collapsed "
    "comparison below; deep dive further down).</li>",
    f"<li><b>RHDM</b> ({score_of('rhdm'):.1f}) sits at the floor because it copies real plans; learned models must earn their "
    "place on new plans and unseen attribute combinations.</li>" if "rhdm" in new_sl.columns else "",
    f"<li><b>The CVAE</b> ({score_of('cvae'):.1f}) trails the AR models, most of all on activity durations and tours "
    "that cannot close.</li>" if "cvae" in new_sl.columns else "",
    f"<li><b>Masked diffusion</b> ({score_of('md'):.1f}), a new baseline after DiaryBridge (arXiv:2610.17109), lands "
    f"between the AR RNN and the CVAE; it is weakest on speeds ({new_sl.loc['speeds', 'md']:.0f} against "
    f"{new_sl.loc['speeds', 'floor']:.0f} for real people) and tours that cannot close "
    f"({new_sl.loc['spatial', 'md'] / 10:.1f}%). <b>It probably needs more training</b>: its best checkpoint came at about "
    "49k of 50k steps (it never early-stopped), and its 7-run sweep picked the largest model tried, so a longer "
    "retrain or a bigger model may close some of the gap.</li>" if "md" in new_sl.columns else "",
])
MISSING = ('<p class="note-box">Still training on de-heaped data: ' + ", ".join(map(esc, missing))
           + ". They appear here once scored.</p>") if missing else ""

dh4_note = "" if any(g[0] == "De-heaped + tour fix" for g in groups) else (
    '<p class="note-box">The retrained “tour fix” models are still running; this page will include them once scored.</p>')


# ------------------------------------------------------------------ scoring domains
DOMAIN_TEXT = [
    ("Plan structure", "Jensen-Shannon divergence between real and generated frequencies (0 = identical, 1 = no overlap)", [
        ("trips per person", "how many trips each person makes"),
        ("activity shares", "the share of each activity type (home, work, shop, ...)"),
        ("mode shares", "the share of trips by each mode"),
        ("activity zones", "urban/suburban/rural class of each activity's location, per activity type. In the NTS data "
         "we have, only the home zone is known (every other activity's zone is missing), and it is the person's own home "
         "zone attribute, so for NTS this domain only checks that the people compared share a home-zone mix: models and "
         "RHDM, which generate for the test people themselves, score about 0, while the real-people floor (different "
         "people) does not. We are waiting for access to fuller NTS data with activity locations, which will make it "
         "meaningful."),
        ("activity sequences", "whole-day activity sequences (the 50 most common real ones, the rest pooled)"),
        ("time of day", "what people are doing (each activity, or travelling) at every minute, averaged over the day"),
    ]),
    ("Continuous detail", "earth mover's distance between value distributions, in standard deviations of the real values (a whole distribution shifted by one standard deviation scores 1, shown ×1000)", [
        ("activity durations", "minutes spent at each activity, per activity type"),
        ("trip durations", "minutes per trip, per mode"),
        ("trip distances", "log distance per trip, per mode"),
        ("trip speeds", "log distance / duration, per mode: whether durations and distances agree"),
    ]),
    ("Correctness", "share of generated people breaking a rule (×1000, so 31 = 3.1%); real plans do not all pass", [
        ("not home-based", "the day does not start and end at home"),
        ("repeated activity", "home, work or education directly follows itself"),
        ("tours that cannot close", "trip distances that cannot make a closed tour (e.g. out and back by different distances)"),
        ("invalid timing", "times that do not chain into a 24-hour day"),
        ("vehicle use", "a car, van or motorbike driven from where there is none, or not brought home"),
    ]),
]
domain_text = "".join(
    f'<tr class="grp"><td colspan="2">{esc(g)}<span style="font-weight:400">: {esc(how)}</span></td></tr>'
    + "".join(f"<tr><td>{esc(n)}</td><td>{esc(d)}</td></tr>" for n, d in items)
    for g, how, items in DOMAIN_TEXT)

# ------------------------------------------------------------------ sample-size equivalence
SS = ROOT / "logs/sample_size"
ss_res = pd.read_csv(SS / "results.csv")
ss_base = {b: ss_res[ss_res.name == b] for b in ("real", "rhdm")}
ss_rhdm, ss_floor = ss_base["rhdm"], ss_res[ss_res.name == "floor"]
ss_fits = pd.read_csv(SS / "fits.csv").set_index(["baseline", "metric", "form"])
ss_neff = pd.read_csv(SS / "n_eff.csv")
ss_neff = ss_neff[ss_neff.form == "raw"]
ss_models = pd.concat([pd.read_csv(SS / "models.csv"),
                       pd.read_csv(ROOT / "logs/masked_diffusion/scores.csv")
                       .query("name == 'nts_masked_diffusion_dh'").assign(model="Masked diffusion")])
N_POOL = int(ss_rhdm.donors.max())
N_MIN = int(ss_rhdm.donors.min())
N_TEST = 11013
EQ_MODELS = [("AR transformer, prefix", "var(--series-1)"), ("AR transformer, cross-attention", "var(--series-3)"),
             ("AR RNN", "var(--series-2)"), ("Masked diffusion", "var(--series-4)"), ("CVAE", "var(--series-5)")]
EQ_MODELS.sort(key=lambda m: ss_models[ss_models.model == m[0]].sl_score.mean())
fracs = sorted(ss_rhdm.fraction.unique(), reverse=True)
BASE_STYLE = {  # stroke, dash, filled model dots
    "real": ("var(--text-primary)", "", True),
    "rhdm": ("var(--neutral)", "6 4", False),
}
BASE_NAME = {"real": "real people", "rhdm": "RHDM donors"}


def fmt_n(v: float) -> str:
    if not np.isfinite(v):
        return f"≥ {N_POOL / 1000:.0f}k"
    if v < 1000:
        return f"{v:.0f}"
    return f"{v / 1000:.1f}k" if v < 10000 else f"{v / 1000:.0f}k"


def fitted(baseline: str, metric: str) -> tuple[float, float, float]:
    c, b, a = ss_fits.loc[(baseline, metric, "raw"), ["c", "b", "a"]]
    return float(c), float(b), float(a)


def n_of(d: float, cba: tuple[float, float, float]) -> float:
    c, b, a = cba
    return (b / (d - c)) ** (1 / a) if d > c and b > 0 else np.inf


def curve(metric: str, title: str, W: int = 420, h: int = 260, labels: bool = True, x_min: float = 1000) -> str:
    """Both baselines' seed means (±2 SE) against sample size (log) with their
    raw fits, the floor, and each model's score as a line, marked where it
    meets each curve (filled: real people; hollow: RHDM)."""
    data = {}
    for base in ("real", "rhdm"):
        g = ss_base[base].groupby("donors")[metric]
        n, y = np.array(g.mean().index, float), g.mean().to_numpy() * 1000
        se = (g.std(ddof=1) / np.sqrt(g.size())).to_numpy() * 1000
        shown = n >= x_min  # every size is fitted; the chart shows x_min up
        data[base] = (n[shown], y[shown], se[shown], fitted(base, metric))
    fl = ss_floor[metric].mean() * 1000
    ms = [(m, col, ss_models[ss_models.model == m][metric].mean() * 1000) for m, col in EQ_MODELS]
    left, right, top, bottom = 46, (195 if labels else 12), 14, 40
    vals = np.concatenate([np.concatenate([y + 2 * se, y - 2 * se]) for n, y, se, _ in data.values()]
                          + [[fl], [v for _, _, v in ms]])
    lo, hi = vals.min(), vals.max()
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    x0, x1 = np.log10(x_min / 1.15), np.log10(N_POOL * 1.3)
    X = lambda v: left + (W - left - right) * (np.log10(v) - x0) / (x1 - x0)  # noqa: E731
    Y = lambda v: top + (h - top - bottom) * (hi - v) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-label="{esc(title)}">']
    for t in np.linspace(lo, hi, 6)[1:-1]:
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                   f'<text x="{left - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" class="tick">{t:.{0 if hi - lo > 8 else 1 if hi - lo > 0.8 else 2}f}</text>')
    out.append(f'<line x1="{left}" x2="{W - right}" y1="{h - bottom}" y2="{h - bottom}" class="axis"/>')
    for v in [v for v in [1000, 3000, 11000, 30000, 88000] if v >= x_min]:
        out.append(f'<text x="{X(v):.1f}" y="{h - bottom + 16}" text-anchor="middle" class="tick">{fmt_n(v)}</text>')
    out.append(f'<text x="{(left + W - right) / 2}" y="{h - 6}" text-anchor="middle" class="tick">'
               f'real people, or RHDM donors (log scale)</text>')
    out.append(f'<line x1="{X(N_TEST):.1f}" x2="{X(N_TEST):.1f}" y1="{top}" y2="{h - bottom}" class="grid"/>')
    if lo < fl < hi:
        out.append(f'<line x1="{left}" x2="{W - right}" y1="{Y(fl):.1f}" y2="{Y(fl):.1f}" class="ref"/>')
    grid = np.geomspace(x_min / 1.15, N_POOL * 1.3, 100)
    for base, (n, y, se, (c, b, a)) in data.items():
        stroke, dash, _ = BASE_STYLE[base]
        pts = " ".join(f"{X(v):.1f},{Y(c * 1000 + b * 1000 * v ** -a):.1f}" for v in grid
                       if lo <= c * 1000 + b * 1000 * v ** -a <= hi)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
        for ni, yi, si in zip(n, y, se):
            fill = stroke if base == "real" else "var(--surface-1)"
            out.append(f'<g class="mark"><title>{ni:,.0f} {BASE_NAME[base]}: {yi:.1f} ± {2 * si:.1f}</title>'
                       f'<line x1="{X(ni):.1f}" x2="{X(ni):.1f}" y1="{Y(max(yi - 2 * si, lo)):.1f}" y2="{Y(min(yi + 2 * si, hi)):.1f}" stroke="{stroke}"/>'
                       f'<circle cx="{X(ni):.1f}" cy="{Y(yi):.1f}" r="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/></g>')
    ends = []
    for m, col, v in ms:
        nr, nh = n_of(v / 1000, data["real"][3]), n_of(v / 1000, data["rhdm"][3])
        out.append(f'<g class="mark"><title>{esc(m)}: {v:.1f}; as {fmt_n(nr)} real people, or RHDM with {fmt_n(nh)} donors</title>'
                   f'<line x1="{left}" x2="{W - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{col}" stroke-width="1.2" opacity=".85"/>')
        for ne, filled in ((nh, False), (nr, True)):
            if np.isfinite(ne) and x_min / 1.15 < ne < N_POOL * 1.3:
                out.append(f'<circle cx="{X(ne):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{col if filled else "var(--surface-1)"}" '
                           f'stroke="{"var(--surface-1)" if filled else col}" stroke-width="2"/>')
        out.append("</g>")
        ends.append([Y(v), m, col])
    if labels and lo < fl < hi:
        ends.append([Y(fl), "real people (floor)", "var(--text-secondary)"])
    if labels:
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
        shift = max(0, ends[-1][0] - (h - bottom + 4)) if ends else 0  # keep the stack above the axis
        for e in ends:
            e[0] -= shift
        for yy, m, col in ends:
            out.append(f'<text x="{W - right + 6}" y="{yy + 4:.1f}" class="lab" style="fill:{col}">{esc(m)}</text>')
    out.append("</svg>")
    return "".join(out)


eq_combined = "".join(
    f"<figure><figcaption>{t} score (×1000)</figcaption>{curve(m, t + ' score', W=800, h=360)}</figure>"
    for m, t in [("pop_score", "Population"), ("sl_score", "Sliced")])
EQ_DOMAINS = [("trips", "trips per person"), ("activities", "activity shares"), ("modes", "mode shares"),
              ("zones", "activity zones"), ("sequences", "activity sequences"), ("timing", "time of day"),
              ("act_durations", "activity durations"), ("trip_durations", "trip durations"),
              ("distances", "trip distances"), ("speeds", "trip speeds")]


ZONES_NOTE = (" <span style='font-weight:400;color:var(--text-secondary)'>(NTS: home zone only, so not meaningful "
              "yet; see the domain notes)</span>")


def domain_grid(prefix: str) -> str:
    return '<div class="grid2">' + "".join(
        f"<figure><figcaption>{esc(t)}{ZONES_NOTE if d == 'zones' else ''}</figcaption>"
        f"{curve(f'{prefix}_{d}', t, W=420, h=320, labels=False, x_min=3000)}</figure>"
        for d, t in EQ_DOMAINS) + "</div>"


eq_domains_sl, eq_domains_pop = domain_grid("sl"), domain_grid("pop")
eq_legend = (legend([(m, col) for m, col in EQ_MODELS])
             + '<div class="legend"><span><svg width="34" height="10" style="display:inline;width:34px;vertical-align:0">'
             '<line x1="0" x2="34" y1="5" y2="5" stroke="var(--text-primary)" stroke-width="1.5"/>'
             '<circle cx="17" cy="5" r="3" fill="var(--text-primary)"/></svg> n real people (filled model dots)</span>'
             '<span><svg width="34" height="10" style="display:inline;width:34px;vertical-align:0">'
             '<line x1="0" x2="34" y1="5" y2="5" stroke="var(--neutral)" stroke-width="1.5" stroke-dasharray="6 4"/>'
             '<circle cx="17" cy="5" r="3" fill="var(--surface-1)" stroke="var(--neutral)" stroke-width="1.3"/></svg>'
             ' RHDM with n donors (hollow model dots)</span>'
             '<span><svg width="34" height="10" style="display:inline;width:34px;vertical-align:0">'
             '<line x1="0" x2="34" y1="5" y2="5" class="ref"/></svg> real-people floor</span></div>')


def neff_cell(baseline: str, metric: str, model: str, ci: bool = True) -> str:
    r = ss_neff[(ss_neff.baseline == baseline) & (ss_neff.metric == metric) & (ss_neff.model == model)]
    if r.empty:
        return "<td></td>"
    r = r.iloc[0]
    if not np.isfinite(r.n_eff):
        main = "≥ any"
    elif r.n_eff > N_POOL:
        main = f"> {N_POOL / 1000:.0f}k"
    elif r.n_eff < N_MIN:
        main = f"< {N_MIN}"
    else:
        main = fmt_n(r.n_eff)
    hi_ = "any" if not np.isfinite(r.n_eff_p95) else fmt_n(r.n_eff_p95)
    rng = f"<br><small>{fmt_n(r.n_eff_p05)}–{hi_}</small>" if ci else ""
    return f"<td class='num'>{main}{rng}</td>"


def mean_of(frame: pd.DataFrame, col: str) -> str:
    return f"<td class='num'>{frame[col].mean() * 1000:.1f}</td>"


eq_rows = "".join(
    f"<tr><td><i class='sw' style='background:{col}'></i>{esc(m)}</td>"
    + mean_of(ss_models[ss_models.model == m], "pop_score")
    + neff_cell("real", "pop_score", m) + neff_cell("rhdm", "pop_score", m)
    + mean_of(ss_models[ss_models.model == m], "sl_score")
    + neff_cell("real", "sl_score", m) + neff_cell("rhdm", "sl_score", m) + "</tr>"
    for m, col in EQ_MODELS)
full_rhdm = ss_rhdm[ss_rhdm.donors == N_POOL]
eq_rows = (f"<tr><td>Real people (floor, {N_TEST:,})</td>{mean_of(ss_floor, 'pop_score')}<td class='num'>{fmt_n(N_TEST)}</td><td></td>"
           f"{mean_of(ss_floor, 'sl_score')}<td class='num'>{fmt_n(N_TEST)}</td><td></td></tr>"
           f"<tr><td>RHDM, all {N_POOL:,} donors</td>{mean_of(full_rhdm, 'pop_score')}<td></td><td class='num'>{fmt_n(N_POOL)}</td>"
           f"{mean_of(full_rhdm, 'sl_score')}<td></td><td class='num'>{fmt_n(N_POOL)}</td></tr>") + eq_rows


def domain_neff_table(baseline: str, prefix: str) -> str:
    head = "<tr><th>Domain</th>" + "".join(f"<th class='num'>{esc(m)}</th>" for m, _ in EQ_MODELS) + "</tr>"
    body = "".join(f"<tr><td>{esc(t)}</td>" + "".join(neff_cell(baseline, f"{prefix}_{d}", m, ci=False) for m, _ in EQ_MODELS) + "</tr>"
                   for d, t in EQ_DOMAINS)
    return f"<table>{head}{body}</table>"


eq_dom = {(b, p): domain_neff_table(b, p) for b in ("real", "rhdm") for p in ("sl", "pop")}
domain_grid_note = ("<p>The same fits for each distance domain (×1000; sizes of 3,000 and up). Correctness rates are left out: they are "
                    "shares of people breaking a rule, not distances that shrink with sample size.</p>")
chi = ss_fits.loc[[("rhdm", "sl_score", "raw"), ("rhdm", "sl_score", "relative")], "chi2_dof"].to_numpy()
_real = ss_base["real"]
real11 = _real[_real.donors.sub(N_TEST).abs() < 10].sl_score.mean() * 1000  # fresh samples of the test size
real_at = {m: ss_neff[(ss_neff.baseline == "real") & (ss_neff.metric == "sl_score") & (ss_neff.model == m)].n_eff.iloc[0]
           for m, _ in EQ_MODELS}

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>plangen: progress summary</title>
<style>
.viz-root {{ color-scheme: light; --surface-1:#ffffff; --surface-2:#f6f6f4; --text-primary:#191919; --text-secondary:#666666;
  --grid:#e6e6e6; --series-1:#257de0; --series-2:#f47230; --neutral:#a3a3a3;
  --div-neg:#257de0; --div-pos:#ec4647; --div-mid:#f3f3f3; --series-3:#1a9e77; --series-4:#8a52d1; --series-5:#d6334d; }}
@media (prefers-color-scheme: dark) {{ .viz-root {{ color-scheme: dark; --surface-1:#191919; --surface-2:#222221;
  --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333; --series-1:#338ced; --series-2:#e76624;
  --neutral:#6b6b6b; --div-neg:#338ced; --div-pos:#eb6263; --div-mid:#2a2a2a; --series-3:#2bb58c; --series-4:#a274e3;
  --series-5:#e8566c; }} }}
body {{ margin:0; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;
  min-height:100vh; }}
main {{ max-width:860px; margin:0 auto; padding:40px 24px 80px; }}
h1 {{ font-size:26px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:44px 0 8px; }}
.sub {{ color:var(--text-secondary); margin:0 0 28px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:20px 0; }}
.tile {{ background:var(--surface-2); border-radius:10px; padding:14px 16px; }}
.tile b {{ display:block; font-size:28px; font-weight:600; }} .tile span {{ color:var(--text-secondary); font-size:13px; }}
figure {{ margin:18px 0; }} figcaption {{ font-weight:600; margin-bottom:6px; }}
svg {{ width:100%; height:auto; display:block; }}
.lab {{ font-size:12px; fill:var(--text-primary); }} .val, .tick, .note {{ font-size:11px; fill:var(--text-secondary); }}
.axis {{ stroke:var(--text-secondary); stroke-width:1; }} .grid {{ stroke:var(--grid); stroke-width:1; }}
.ref {{ stroke:var(--text-secondary); stroke-width:1.5; stroke-dasharray:4 3; }}
.mark:hover path, .mark:hover circle:last-child {{ opacity:.8; }} .col:hover rect {{ fill:var(--grid); fill-opacity:.35; }}
.legend {{ display:flex; gap:18px; font-size:13px; color:var(--text-secondary); margin:6px 0 2px; flex-wrap:wrap; }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(380px,1fr)); gap:4px 24px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; margin:10px 0; }}
th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--grid); vertical-align:top; }}
th {{ color:var(--text-secondary); font-weight:600; }} td:nth-child(n+2) {{ font-variant-numeric:tabular-nums; }}
.note-box {{ background:var(--surface-2); border-radius:8px; padding:10px 14px; color:var(--text-secondary); }}
details {{ margin:8px 0; }} summary {{ cursor:pointer; color:var(--text-secondary); }}
ul {{ padding-left:20px; }}
.grid3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:0 18px; }}
.grid3 figcaption {{ font-weight:500; font-size:13px; margin-bottom:0; }}
.sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }}
td.num, th.num {{ text-align:right; }}
.heat {{ table-layout:fixed; }} .heat th:first-child {{ width:24%; }} .heat td, .heat th {{ padding:5px 8px; }} .heat .num, .heat .hc {{ text-align:right; font-variant-numeric:tabular-nums; }}
.heat .hc {{ border-bottom:2px solid var(--surface-1); border-left:2px solid var(--surface-1); }}
.heat .hc.strong {{ color:#fff; }}
.heat .grp td {{ font-weight:600; color:var(--text-secondary); padding-top:12px; border-bottom:none; }}
.heat .tot td {{ font-weight:600; }}
.part {{ font-size:13px; letter-spacing:.06em; text-transform:uppercase; color:var(--text-secondary); margin:56px 0 -24px;
  border-top:1px solid var(--grid); padding-top:18px; }} li {{ margin:4px 0; }}
</style></head>
<body class="viz-root"><main>
<h1>plangen: progress summary</h1>
<p class="sub">Generating daily travel plans conditioned on person attributes · NTS 2024 · progress to {pd.Timestamp.now():%d %B %Y}</p>

<p class="part" style="margin-top:8px;border-top:none;padding-top:0">Overview: architectures</p>
<h2>Where the project stands</h2>
<ul>
{STANDS}
</ul>

<h2>Architectures compared</h2>
<p>Test people, every model trained on and scored against plans with survey rounding undone (de-heaped; see the deep
dive). Population scores everyone together; sliced scores within each category of 11 attributes, then averages.
Lower is better; the dashed line is real people scored the same way. AR transformer (prefix): mean of 2 training seeds;
others 1; each over 3 sampling seeds. Masked diffusion: sampled at the step limit (one token per step, chosen on
validation), checkpoint picked at 64 steps; best checkpoint near the end of a 50k-step run, so likely undertrained.</p>
{MISSING}
<p><b>What the learned models share.</b> A plan is a sequence of steps, one per activity: the activity, its zone
class, then the trip that follows (mode, distance and trip duration) and how long the activity lasts. Mode "none" ends
the day. Durations and distances are predicted as bins (minutes; log-spaced distances) and sampled within the bin. Except
for masked diffusion, which has its own tokens, all models share the same output heads, which predict a step's fields
in a chain (activity → zone → mode → activity duration → distance → trip duration) and rule out any duration that would
overrun the day. So every plan lasts exactly 24 hours. They differ in how they summarise the person and the plan so far.
The learned models condition on 12 attributes (the 11 used for slicing, plus occupation): age, sex,
employment and its type, occupation, household income, size and children, vehicles, licence, home zone and day of the week.
RHDM matches on the 11. Each was tuned by a Bayesian hyperparameter sweep, then its best config retrained for up
to 50k steps with checkpoints picked on the sliced validation score.</p>
{legend([("AR transformer, prefix (chosen model)", DEHEAPED), ("other architectures", "var(--neutral)")])}
<figure>{chart_arch}</figure>
<table><tr><th>Model</th><th>How it works</th><th class="num">Population</th><th class="num">Sliced</th><th class="num">vs real</th></tr>
{arch_desc}</table>

<h2>Scores by evaluation domain</h2>
<p>Sliced score of each domain minus real people's (×1000; de-heaped, test). Red is worse than real data, blue better,
grey level; colour saturates at ±{CAP:.0f}. Structure domains are distribution distances, continuous domains are
distances between value distributions (in standard deviations), and correctness domains are the share of people
breaking a rule (×1000, so 31 = 3.1%).</p>
{heat_table}
<details><summary>Before de-heaping: the same comparison against reported plans</summary>
<figure>{old_chart}</figure>
{old_heat}
</details>

<h2>What the scoring domains measure</h2>
<p>Each model generates one plan for each of the 11,013 test people, and the plans are compared with the same
people's real plans in 15 domains. <b>Population</b> scores compare everyone at once. <b>Sliced</b> scores make the
comparison within each category of 11 attributes (age, sex, employment, household income, home zone, ...), average
over each attribute's categories weighted by size and then over attributes, so they reward plans that fit the person.
The overall score is the mean of the 15 domains. Lower is better everywhere. Even real people do not score 0, because
two finite samples always differ; the "real people" floor is what other real people score.</p>
<table><tr><th style="width:24%">Domain</th><th>What it compares</th></tr>{domain_text}</table>

<h2>Sample-size equivalence</h2>
<p>A distance of 21.9 is hard to read on its own. This section turns scores into an <b>equivalent sample size</b>:
how many real people's plans would be as close to the test people's as the model's plans are. A second measure
asks how many donors a simple copying method (RHDM) would need to do as well.</p>
<p><b>How it is calculated.</b></p>
<ul>
<li><b>Real people</b> (the headline): the real plans of a random <i>n</i> training people, from {N_MIN:,} up to all
{N_POOL:,}, are scored against the {N_TEST:,} test people. Small samples score worse only because they are small. At
<i>n</i> = {N_TEST:,} this is the real-people floor's setting. The floor is one such random sample
({ss_floor.sl_score.mean() * 1000:.1f} sliced), and five fresh samples of that size average {real11:.1f}, so the curve passes
close to the floor rather than exactly through it.</li>
<li><b>RHDM donors</b>: recursive hot-deck matching gives each test person the plan of a training person with matching
attributes, dropping the least informative attribute until at least 10 donors match. Its donor pool is shrunk over the
same sizes. With fewer donors, matches get coarser and plans repeat. Even with every donor, RHDM stays above the floor:
it often has to drop attributes (only 16% of test people match on all 11), and sliced scoring notices.</li>
<li>Each size uses a fresh random sample for each of 5 seeds, and is scored like the models: de-heaped, against
de-heaped test plans, with the test set fixed at {N_TEST:,} people.</li>
<li>For each score, a curve <i>D</i>(<i>n</i>) = <i>c</i> + <i>b</i>·<i>n</i><sup>−<i>a</i></sup> is fitted to the
seed means, weighted by their standard errors. A model's equivalent size is the <i>n</i> at which the curve equals its
score. The ranges are 5–95% bootstrap intervals, from resampling the seeds of the sweep and of the model scores.</li>
</ul>
<p>How to read it: "{esc(EQ_MODELS[0][0])} ≈ {fmt_n(real_at[EQ_MODELS[0][0]])} real people" means its {N_TEST:,} generated plans
are as close to the test set as the real plans of {fmt_n(real_at[EQ_MODELS[0][0]])} people would be. Below {fmt_n(N_TEST)}, the model
is worse than having real data for everyone. The model's error is mostly systematic, while a small real sample's is random,
so the size describes how large the error is, not where it comes from.</p>
<p>For RHDM, a curve pinned to the floor was also tried; it fits worse (χ²/dof {chi[1]:.1f} against {chi[0]:.1f}
sliced), so the free ("raw") fit is used for both measures. Model scores here are means of 5 sampling seeds under the
current de-heaping (floor {ss_floor.sl_score.mean() * 1000:.1f} sliced), so they differ slightly from the 3-seed
figures above.</p>
{eq_legend}
{eq_combined}
<p>Charts show sizes of 1,000 and up (the fits use every size, down to {N_MIN:,}); the thin vertical line marks
{N_TEST:,}, the size of the test set. The gap between the two curves is what copying loses against real data of the
same size, because attributes are dropped when matching and plans are reused.</p>

<h3>By domain (sliced)</h3>
{domain_grid_note}
{eq_domains_sl}
<details><summary>By domain (population)</summary>{eq_domains_pop}</details>

<h3>Equivalent sample sizes</h3>
<table><tr><th>Model</th><th class="num">Population</th><th class="num">≈ real people</th><th class="num">≈ RHDM donors</th>
<th class="num">Sliced</th><th class="num">≈ real people</th><th class="num">≈ RHDM donors</th></tr>{eq_rows}</table>
<p>Scores ×1000; the range below each size is the 5–95% bootstrap interval. &gt; {N_POOL / 1000:.0f}k: the curve
reaches the model's score only beyond the swept range (extrapolated). ≥ any: the model scores at or below the curve's
asymptote, as well as any number of people or donors would.</p>
<p><b>By domain, as real people</b> (sliced). A domain whose curve is nearly flat, or where a model beats real data, gives a
size that is very uncertain or beyond the range. Read those as "short of", "level with" or "better than" real data
rather than as precise sizes.</p>
{eq_dom[("real", "sl")]}
<details><summary>By domain, as RHDM donors (sliced)</summary>{eq_dom[("rhdm", "sl")]}</details>
<details><summary>By domain (population): real people, then RHDM donors</summary>{eq_dom[("real", "pop")]}{eq_dom[("rhdm", "pop")]}</details>

<p class="part">Deep dive: continuous detail</p>
<h2>The continuous-detail gap</h2>
<p><b>Problem.</b> The AR models matched real plans on structure (trip counts, activities, modes, sequences, timing)
but lagged on continuous detail: activity and trip durations, distances and speeds, especially for older people
and young children.</p>
<p><b>Answer so far.</b> Most of that gap came from <b>survey rounding</b>. People report round numbers (whole miles,
5 or 15 minutes), the models learned to reproduce those piles, and the evaluation rewarded it. Undoing the
rounding in the training data and the evaluation closes nearly all of the gap: the models now score as well as
real people on validation.</p>

<div class="tiles">
<div class="tile"><b>{prev:.1f} → {best:.1f}</b><span>overall score, previous best → de-heaped (validation; lower is better)</span></div>
<div class="tile"><b>{floor['sl_score']:.1f}</b><span>real people scored the same way: the floor</span></div>
<div class="tile"><b>{closed:.0f}%</b><span>of the gap to real data closed</span></div>
<div class="tile"><b>{rep_mile:.0f}% → {deh_mile:.0f}%</b><span>trip distances on a whole mile, reported → de-heaped</span></div>
</div>

<h2>1. Survey data is heavily rounded</h2>
<p>{rep5:.0f}% of reported trip durations are multiples of 5 minutes ({deh5:.0f}% after de-heaping), and {rep_mile:.0f}% of
distances are whole miles. A model trained on these values learns the spikes.</p>
{legend([("as reported", REPORTED), ("de-heaped", DEHEAPED)])}
<div class="grid2">
<figure><figcaption>Trip durations (validation trips)</figcaption>{chart_dur}</figure>
<figure><figcaption>Trip distances (validation trips)</figcaption>{chart_dist}</figure>
</div>

<h2>2. How the de-heaping works</h2>
<ul>
<li><b>Detect the rounding from the data</b>, per survey, with no hand-set levels. It finds the recording unit, then
coarser grids holding more values than chance would put there (a local test rules out popular values such as 8:30
departures). NTS: durations at 1, 5 and 15 minutes; departure times at 5, 10, 15, 30 and 60 minutes; distances at
tenths, halves and whole miles.</li>
<li><b>Spread each value</b> over the interval it was probably rounded from (± half its coarsest rounding level).</li>
<li><b>Distance and duration move together</b>, both up or both down along the diagonal of their rounding
rectangle. Each trip's speed is clipped to its mode's plausible range (the 1st–99th percentile of observed speeds).</li>
<li><b>Out-and-back trips</b> share one draw so their distances stay equal. Plans are kept valid (24 hours, no
overlapping trips).</li>
<li>Training uses 8 de-heaped copies of each plan, one drawn per batch. Evaluation and checkpoint selection compare
against de-heaped real plans.</li>
</ul>

<h2>3. Results</h2>
<p>Overall sliced score: the mean of 15 measures, each scored within every category of 11 attributes
(validation, 3 sampling seeds; lower is better). The dashed line is real people scored the same way.</p>
{model_legend}
<figure>{chart_score}</figure>
<div class="grid2">{''.join(domain_charts)}</div>
<details><summary>Table view (validation and test)</summary>
<table><tr><th>Model</th><th>Overall (val)</th><th>Overall (test)</th><th>Trip durations</th><th>Distances</th><th>Speeds</th><th>Tours that cannot close</th></tr>
{table_rows}</table></details>
{dh4_note}

<h2>4. Older people and young children</h2>
<p>The gap to real data by age group: above 0 is worse than real data (validation; de-heaped models before the tour
fix). Groups are small, so swings of ±20 are noise.</p>
{model_legend}
<div class="grid2">{''.join(ages_series)}</div>

<h2>5. Model variations tried</h2>
<p>Earlier variations were scored against reported data. Only the mixture + residual head helped, and its gain
turned out to be smoothing over rounding.</p>
<table><tr><th>Variation</th><th>What it does</th><th>Outcome</th></tr>{var_rows}</table>

<h2>Conclusions</h2>
<ul>
<li>The continuous-detail gap was mostly <b>survey rounding</b>, not model capacity. De-heaped training brings trip
durations and distances to real-data level and speeds close to it.</li>
<li>De-heaping each trip on its own broke out-and-back distances (tours that cannot close doubled to ~7%). Sharing
one draw per out-and-back pair fixed it (3.4%), and the overall score reached the floor.</li>
<li>Once data is de-heaped, the output head matters little: bins are as good as smooth mixtures.</li>
<li>The method is data-driven, so it should carry over to other surveys with different rounding habits.</li>
<li>De-heaping is now the default for NTS training and evaluation.</li>
<li><b>Open:</b> distances for ages 50–57 remain above the floor; speeds for the oldest group vary between seeds;
other configs (RNN, CVAE, KTDB) have not been switched yet.</li>
</ul>
</main></body></html>"""

(HERE / "summary.html").write_text(page)
print("wrote", HERE / "summary.html", "groups:", [g[0] for g in groups])
