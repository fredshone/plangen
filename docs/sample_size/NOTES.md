# Sample-size equivalence

Scripts here; their data (results.csv, models.csv, fits.csv, n_eff.csv) is
written to the git-ignored logs/sample_size/. Run from the repo root, e.g.
`UV_NO_SYNC=1 uv run python docs/sample_size/fit.py`, then
`UV_NO_SYNC=1 uv run python docs/make_summary.py` to rebuild docs/summary.html.

How many real donors would RHDM need to score as a model does?

- `run.py`: RHDM, matched on the ranked order (hh_zone, employment, age, ...,
  as `rank_attributes` on all training donors; reproduces outputs/rhdm_test),
  min_donors 10, donors a random 1, 1/2, ..., 1/256 of the 88,108 training
  people (344 to 88,108), 5 seeds (fresh subset each). One plan per test
  person (11,013), de-heaped, scored against de-heaped test plans. Floor:
  test_reference, same seeds. -> results.csv
- `models.py`: the README de-heaped models rescored with the current code and
  seeds 0-4 (the earlier floor rows in logs/continuous were ~0.3 lower than
  the current scoring gives). -> models.csv
- `fit.py`: per metric, raw D(n) = c + b n^-a and relative
  D(n) - floor = b n^-a, weighted by seed SEs; leave-one-fraction-out error;
  n_eff inverted at model scores, 500-draw bootstrap. -> fits.csv, n_eff.csv,
  summary.html

## Findings (December 2026)

| | population | n_eff (raw) | sliced | n_eff (raw) |
|---|---|---|---|---|
| floor | 11.1 | | 20.6 | |
| RHDM, all 88k donors | 11.8 | 88,108 | 21.4 | 88,108 |
| AR transformer, prefix | 13.5 | 12.8k (9.6-19.4k) | 21.9 | 67k (52-92k) |
| AR transformer, cross-attention | 13.8 | 10.5k (7.1-18.1k) | 22.0 | 64k (48-86k) |
| AR RNN | 14.8 | 6.7k (5.5-8.5k) | 23.6 | 26k (23-31k) |
| CVAE | 17.8 | 2.9k (2.5-3.4k) | 27.0 | 8.5k (7.9-10.3k) |

- Use the raw form for the aggregate scores. RHDM does not reach the floor
  even with every donor (+0.8 sliced: copying with replacement duplicates
  plans, and it varies much more between seeds than the floor does, e.g.
  population distance EMD 21-46 across seeds). So pinning the asymptote at
  the floor is misspecified: the relative fit's chi2/dof is 4.9 on sliced,
  against 1.9 for raw, and 5-10+ on most structural domains. The two forms
  agree on population and on the weaker models. They diverge only where a
  model is near the top of the range (the transformers, sliced: 67k raw
  against 114k relative, extrapolated).
- Population and sliced disagree by ~5x: with few donors RHDM falls back to
  coarse matching cells, which the sliced score punishes and the population
  score barely notices. So "n_eff" is metric-specific. Sliced is the one the
  models are selected on.
- Per-domain n_eff is noisy. Several domains are at or beyond the full pool
  (inf or extrapolated: e.g. trip durations, distances, zones for the
  transformers), and the CI is wide. Read them as "short of / level with
  full RHDM", not as precise sizes.
- RHDM weights: unweighted donor draws score slightly worse (sliced 21.3 vs
  21.0, seeds 0-2), so survey weights are not why RHDM sits above the floor.

## Real-sample baseline (December 2026)

`run.py --real`: instead of RHDM, the real plans of a random n training people
(same sizes, same subsets) scored against the 11,013 test people, de-heaped.
`fit.py` now fits both baselines (`baseline` column in fits.csv / n_eff.csv).
This is the headline equivalence on docs/summary.html: "as close
as n real people". Random samples of 11k average 21.2 sliced (SD 0.4); the
cached floor is one such sample at 20.6.

| | population | ≈ real people | sliced | ≈ real people |
|---|---|---|---|---|
| AR transformer, prefix | 13.5 | 5.8k (4.7-6.9k) | 21.9 | 9.8k (9.1-10.8k) |
| AR transformer, cross-attention | 13.8 | 5.2k (4.0-6.5k) | 22.0 | 9.6k (8.9-10.6k) |
| AR RNN | 14.8 | 3.9k (3.3-4.5k) | 23.6 | 7.0k (6.6-7.8k) |
| Masked diffusion | 16.9 | 2.5k (2.1-2.9k) | 25.3 | 5.4k (5.1-6.0k) |
| CVAE | 17.8 | 2.1k (1.9-2.4k) | 27.0 | 4.3k (4.1-4.7k) |

The free ("raw") fit suits this baseline too (sliced chi2/dof 4.4, against
784 pinned to the floor). The two measures order the models the same way, and
population and sliced now differ by under 2x (RHDM: about 5x), as the real
curve has no matching artefacts.
