"""Fit evaluation distance against sample size, and map model scores to an
equivalent sample size (n_eff), for two baselines (run.py):

  real: the real plans of n training people (n_eff: "as close as n real
        people"; meets the floor at n ~ 11k);
  rhdm: RHDM copying from a pool of n donors ("what hot-deck copying needs").

python docs/sample_size/fit.py   (after run.py)

For each metric (population and sliced score, and each distance domain) two
curve forms are fitted to the per-fraction seed means, weighted by their
standard errors:

  raw:      D(n) = c + b n^-a          (asymptote c free)
  relative: D(n) - floor = b n^-a      (asymptote pinned at the floor: what
                                        real plans score at this test size)

each by a grid over a with weighted least squares for (c, b) or b. Forms are
compared by leave-one-fraction-out prediction error (in seed standard errors)
on the interior fractions. n_eff inverts a fitted curve at a model's mean
score: inf when the score is at or below the asymptote. Uncertainty: 500
bootstrap resamples of seeds (sweep and model runs), refitting each time.

Writes fits.csv and n_eff.csv (both with a baseline column) and summary.html
(inline SVG, RHDM only; the main page is docs/summary.html) in logs/sample_size.
"""

import html
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "logs/sample_size"  # git-ignored data: inputs and outputs
DOMAINS = ["trips", "activities", "modes", "zones", "sequences", "timing",
           "act_durations", "trip_durations", "distances", "speeds"]
METRICS = ["pop_score", "sl_score"] + [f"{s}_{d}" for s in ("pop", "sl") for d in DOMAINS]
FORMS = ["raw", "relative"]
ALPHAS = np.concatenate([np.linspace(0.02, 1.5, 149), np.linspace(1.6, 4, 25)])
MODELS = ["AR transformer, prefix", "AR transformer, cross-attention", "AR RNN",
          "CVAE", "Masked diffusion"]
# scored by models.py (its RHDM row is one draw of the 100% point); masked
# diffusion by logs/masked_diffusion/score.py (same scoring, step-limit sampler)
B = 500
pd.set_option("display.width", 200)

sweep = pd.read_csv(HERE / "results.csv")
rhdm = sweep[sweep.name == "rhdm"]
floor_rows = sweep[sweep.name == "floor"]
N_FULL = int(rhdm.donors.max())
BASELINES = [b for b in ("rhdm", "real") if (sweep.name == b).any()]
scored = pd.read_csv(HERE / "models.csv")
_md = pd.read_csv(ROOT / "logs/masked_diffusion/scores.csv")
_md = _md[_md.name == "nts_masked_diffusion_dh"].assign(model="Masked diffusion")
scored = pd.concat([scored, _md], ignore_index=True)
model_rows = {m: scored[scored.model == m].reset_index(drop=True) for m in MODELS}


def fit(n: np.ndarray, y: np.ndarray, se: np.ndarray, form: str, floor: float):
    """(c, b, a, weighted SSE) minimising sum(((y - f(n)) / se)^2), b >= 0;
    weighted least squares for (c, b) at every a of the grid."""
    w2 = 1 / se**2
    x = n[None, :] ** -ALPHAS[:, None]  # [A, N]
    if form == "relative":
        c = np.full(len(ALPHAS), floor)
        b = np.maximum((w2 * x * (y - floor)).sum(1) / (w2 * x * x).sum(1), 0)
    else:
        sw, sx, sxx = w2.sum(), (w2 * x).sum(1), (w2 * x * x).sum(1)
        sy, sxy = (w2 * y).sum(), (w2 * x * y).sum(1)
        det = sw * sxx - sx**2
        b = (sw * sxy - sx * sy) / det
        c = (sy - b * sx) / sw
        flat = b < 0
        b = np.where(flat, 0.0, b)
        c = np.where(flat, sy / sw, c)
    sse = (w2 * (y - c[:, None] - b[:, None] * x) ** 2).sum(1)
    i = int(np.argmin(sse))
    return float(c[i]), float(b[i]), float(ALPHAS[i]), float(sse[i])


def invert(d: float, c: float, b: float, a: float) -> float:
    if not np.isfinite(d) or b <= 0 or d <= c:
        return np.inf
    return (b / (d - c)) ** (1 / a)


def summarise(frame: pd.DataFrame, metric: str):
    g = frame.groupby("donors")[metric]
    n = np.array(g.mean().index, dtype=float)
    y = g.mean().to_numpy()
    se = (g.std(ddof=1) / np.sqrt(g.size())).to_numpy()
    # guard against degenerate (constant) metrics
    se = np.maximum(se, max(np.median(se[se > 0]) if (se > 0).any() else 1e-9, 1e-12) * 0.25)
    return n, y, se


rng = np.random.default_rng(0)
fit_rows, neff_rows, curves = [], [], {}
for baseline in BASELINES:
    base = sweep[sweep.name == baseline]
    _groups = [g.index.to_numpy() for _, g in base.groupby("donors")]
    BOOT_SWEEP = [np.concatenate([rng.choice(ix, len(ix)) for ix in _groups]) for _ in range(B)]
    BOOT_FLOOR = [rng.choice(len(floor_rows), len(floor_rows)) for _ in range(B)]
    BOOT_MODEL = {m: [rng.choice(len(r), len(r)) for _ in range(B)] for m, r in model_rows.items()}
    for metric in METRICS:
        floor = float(floor_rows[metric].mean())
        n, y, se = summarise(base, metric)
        for form in FORMS:
            c, b, a, sse = fit(n, y, se, form, floor)
            # leave one (interior) fraction out
            errs = []
            for i in range(1, len(n) - 1):
                keep = np.arange(len(n)) != i
                ci, bi, ai, _ = fit(n[keep], y[keep], se[keep], form, floor)
                errs.append((y[i] - ci - bi * n[i] ** -ai) / se[i])
            k = 3 if form == "raw" else 2
            fit_rows.append({"baseline": baseline, "metric": metric, "form": form, "c": c, "b": b, "a": a,
                             "floor": floor, "chi2_dof": sse / max(len(n) - k, 1),
                             "loo_rmse_se": float(np.sqrt(np.mean(np.square(errs))))})
            curves[(baseline, metric, form)] = (c, b, a)
            # bootstrap: resample seeds within each fraction, and model seeds
            boot = []
            fv = floor_rows[metric].to_numpy()
            for i in range(B):
                res = base.loc[BOOT_SWEEP[i]]
                fl = float(fv[BOOT_FLOOR[i]].mean())
                nb, yb, seb = summarise(res, metric)
                boot.append(fit(nb, yb, seb, form, fl)[:3])
            for model, rows in model_rows.items():
                if rows.empty:
                    continue
                d = float(rows[metric].mean())
                draws = []
                mv = rows[metric].to_numpy()
                for (cb, bb, ab), ix in zip(boot, BOOT_MODEL[model]):
                    db = float(mv[ix].mean())
                    draws.append(invert(db, cb, bb, ab))
                draws = np.array(draws)
                big = 1e15  # inf draws, kept ordered for the quantiles

                def q(p: float) -> float:
                    v = float(np.quantile(np.where(np.isinf(draws), big, draws), p))
                    return np.inf if v >= big else v
                neff_rows.append({
                    "baseline": baseline, "metric": metric, "form": form, "model": model, "score": d,
                    "n_eff": invert(d, c, b, a),
                    "n_eff_p05": q(0.05),
                    "n_eff_p95": q(0.95),
                    "share_inf": float(np.isinf(draws).mean()),
                })
        print(baseline, metric, "done", flush=True)


fits = pd.DataFrame(fit_rows)
neff = pd.DataFrame(neff_rows)
neff["fraction"] = neff.n_eff / N_FULL
lo, hi = rhdm.donors.min(), N_FULL
neff["extrapolated"] = (neff.n_eff < lo) | (neff.n_eff > hi)
fits.to_csv(HERE / "fits.csv", index=False)
neff.to_csv(HERE / "n_eff.csv", index=False)
all_fits, all_neff = fits, neff
for baseline in BASELINES:
    print(f"==== {baseline}")
    f = fits[fits.baseline == baseline]
    print(f.pivot(index="metric", columns="form", values=["loo_rmse_se", "chi2_dof", "a"]).round(2).to_string())
    for metric in ["pop_score", "sl_score"]:
        t = neff[(neff.baseline == baseline) & (neff.metric == metric) & (neff.form == "raw")]
        print(metric)
        print(t[["model", "score", "n_eff", "n_eff_p05", "n_eff_p95"]].round(4).to_string(index=False))
# the html below is RHDM's
fits, neff = fits[fits.baseline == "rhdm"], neff[neff.baseline == "rhdm"]
curves = {k[1:]: v for k, v in curves.items() if k[0] == "rhdm"}

pd.set_option("display.width", 200)

# ------------------------------------------------------------------ html
COLORS = {"AR transformer, prefix": "#2a6fdb", "AR transformer, cross-attention": "#14a37f",
          "AR RNN": "#d98b1e", "CVAE": "#c4314b", "Masked diffusion": "#8a4fd0"}


def chart(metric: str, w=460, h=280) -> str:
    n, y, se = summarise(rhdm, metric)
    floor = float(floor_rows[metric].mean())
    models = {m: float(r[metric].mean()) for m, r in model_rows.items() if not r.empty}
    ys = np.concatenate([y + 2 * se, y - 2 * se, [floor], list(models.values())]) * 1000
    y0, y1 = ys.min(), ys.max()
    pad = (y1 - y0) * 0.08 or 1
    y0, y1 = y0 - pad, y1 + pad
    x0, x1 = np.log10(n.min() / 1.3), np.log10(n.max() * 1.3)
    L, R, T, Bm = 48, 10, 22, 30
    X = lambda v: L + (np.log10(v) - x0) / (x1 - x0) * (w - L - R)
    Y = lambda v: T + (1 - (v * 1000 - y0) / (y1 - y0)) * (h - T - Bm)
    s = [f'<svg width="{w}" height="{h}" font-family="sans-serif" font-size="10">',
         f'<text x="{L}" y="14" font-size="12" font-weight="bold">{metric} (×1000)</text>']
    for t in np.linspace(y0, y1, 5):
        yy = Y(t / 1000)
        s.append(f'<line x1="{L}" x2="{w-R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#eee"/>'
                 f'<text x="{L-4}" y="{yy+3:.1f}" text-anchor="end">{t:.1f}</text>')
    for v in [300, 1000, 3000, 10000, 30000, 88000]:
        if n.min() / 1.3 <= v <= n.max() * 1.3:
            s.append(f'<text x="{X(v):.1f}" y="{h-12}" text-anchor="middle">{v:,}</text>')
    s.append(f'<text x="{(L+w-R)/2}" y="{h-1}" text-anchor="middle">RHDM donors (log)</text>')
    s.append(f'<line x1="{L}" x2="{w-R}" y1="{Y(floor):.1f}" y2="{Y(floor):.1f}" stroke="#000" stroke-dasharray="4 3"/>'
             f'<text x="{w-R}" y="{Y(floor)-3:.1f}" text-anchor="end">floor</text>')
    grid = np.geomspace(n.min() / 1.3, n.max() * 1.3, 120)
    for form, dash in (("raw", ""), ("relative", "5 3")):
        c, b, a = curves[(metric, form)]
        pts = " ".join(f"{X(g):.1f},{Y(c + b * g ** -a):.1f}" for g in grid)
        s.append(f'<polyline points="{pts}" fill="none" stroke="#333" stroke-width="1.3" stroke-dasharray="{dash}"/>')
    for ni, yi, si in zip(n, y, se):
        s.append(f'<line x1="{X(ni):.1f}" x2="{X(ni):.1f}" y1="{Y(yi-2*si):.1f}" y2="{Y(yi+2*si):.1f}" stroke="#999"/>'
                 f'<circle cx="{X(ni):.1f}" cy="{Y(yi):.1f}" r="3" fill="#333"/>')
    for m, d in models.items():
        s.append(f'<line x1="{L}" x2="{w-R}" y1="{Y(d):.1f}" y2="{Y(d):.1f}" stroke="{COLORS[m]}" stroke-width="1" opacity="0.8"/>')
    s.append("</svg>")
    return "".join(s)


def table(metric: str) -> str:
    t = neff[neff.metric == metric]
    rows = []
    for m in MODELS:
        cells = []
        for form in FORMS:
            r = t[(t.model == m) & (t.form == form)]
            if r.empty:
                cells.append("<td></td>")
                continue
            r = r.iloc[0]
            fmt = lambda v: "≥ all" if np.isinf(v) else f"{v:,.0f}"
            flag = " *" if r.extrapolated else ""
            cells.append(f"<td>{fmt(r.n_eff)}{flag}<br><small>{fmt(r.n_eff_p05)}–{fmt(r.n_eff_p95)}</small></td>")
        rows.append(f'<tr><td><span style="color:{COLORS[m]}">■</span> {html.escape(m)}</td>'
                    f'<td>{t[t.model == m].score.iloc[0]*1000:.2f}</td>{"".join(cells)}</tr>')
    return ("<table><tr><th>model</th><th>score ×1000</th><th>n_eff raw</th><th>n_eff relative</th></tr>"
            + "".join(rows) + "</table>")


fit_tbl = fits.pivot(index="metric", columns="form", values=["loo_rmse_se", "chi2_dof", "a"]).round(2)
parts = [f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Sample-size equivalence</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:2em auto;color:#222}}
table{{border-collapse:collapse;margin:0.5em 0 1.5em}}td,th{{border-bottom:1px solid #ddd;padding:3px 8px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.grid{{display:flex;flex-wrap:wrap;gap:8px}}</style></head><body>
<h1>Sample-size equivalence (RHDM donor pool)</h1>
<p>RHDM with a random {', '.join(f'{f:g}' for f in sorted(rhdm.fraction.unique(), reverse=True))} of the {N_FULL:,} training donors,
5 seeds each, scored (de-heaped) against the 11,013 test people. Points: seed means ± 2 SE; solid: raw fit
(asymptote free), dashed: relative fit (asymptote = floor); coloured lines: model scores. n_eff: donors RHDM needs
to score as the model does (5–95% bootstrap interval below; * outside the swept range).</p>"""]
for metric in ["pop_score", "sl_score"]:
    parts.append(f"<h2>{metric}</h2>{chart(metric)}{table(metric)}")
parts.append("<h2>Fit quality</h2><p>loo_rmse_se: leave-one-fraction-out error in seed SEs (lower is better); "
             "chi2_dof ≈ 1 when the curve fits within noise.</p>" + fit_tbl.to_html())
parts.append("<h2>Domains</h2><div class='grid'>" + "".join(
    f"<div>{chart(m, 320, 220)}</div>" for m in METRICS[2:]) + "</div>")
parts.append("<h2>n_eff by domain (relative / raw)</h2>")
dom = neff[neff.metric.isin(METRICS[2:])].copy()
dom["v"] = dom.n_eff.map(lambda v: "≥ all" if np.isinf(v) else f"{v:,.0f}") + np.where(dom.extrapolated, "*", "")
parts.append(dom.pivot_table(index=["metric"], columns=["model", "form"], values="v", aggfunc="first").to_html())
parts.append("</body></html>")
(HERE / "summary.html").write_text("\n".join(parts))
print("wrote", HERE / "summary.html")
