# plangen

Generate synthetic daily activity plans for people with given attributes:
sequences of activities (type, timing and optionally location) and the trips
between them (mode, duration and distance).

## Status

- **Plans** (`plangen.data.loaders`): a plan table has one row per activity
  with the trip that follows it (`pid, seq, act, zone, start, end, mode,
  trip_duration, distance`). Trip tables (foundata's `trips.parquet`) are
  converted on loading. People with no trips stay at home all day, and home
  zones can be filled from an attribute (e.g. `hh_zone`). Attributes can be
  filtered (e.g. `{year: [2024]}`).
- **Encoding** (`plangen.encoding.plan`): one step per activity (act,
  zone, mode, activity duration, distance, trip duration). Mode "none" ends
  the plan. Durations go into minute bins and distances into log bins, and
  models mask bins that would overrun the day, so every sampled plan lasts
  exactly 24 hours.
- **Models**, sharing the step heads in `plangen.models.steps`:
  - `ar_transformer`: a causal transformer over steps, cross-attending to
    label tokens;
  - `cvae`: a conditional VAE with a conditional prior p(z | labels), a
    transformer posterior and an LSTM decoder fed z and the labels at every
    step.
- **Evaluation** (`plangen.evaluation`): Jensen-Shannon divergences of trip
  counts, activity and mode shares, sequences and time-of-day occupancy;
  earth mover's distances (in standard deviations of the observed values) of
  activity and trip durations, distances and speeds; plus the share of
  plans breaking correctness rules (not starting and ending at home;
  consecutive home, work or education; trip distances that cannot close a
  tour; inconsistent times; private vehicles (car, van, motorbike) driven
  from where there is none, or left away from home at the end of a tour).
  During training, plans are also generated for
  training people (`eval_train/*`: close to `eval/*` unless the model copies
  its training plans), and observed training plans are scored against the
  held-out ones (`baseline/*`: what real plans score).
- **Splits and early stopping**: validation (`data.loader.val_split`) and test
  (`data.loader.test_split`) people are held out, each with a matched sample
  of as many training people (the reference). Evaluation distances are biased
  by sample size (two real samples of 1,000 people score 0.038, of 11,000
  0.013), so every comparison is between equal-sized samples: give validation
  and test the same split size, and generate one plan per person. During
  training, the validation score picks `best-eval.ckpt`, stops training
  early (`eval.patience`, on a moving average, `eval.smoothing`, as one
  evaluation is noisy) and is the sweep objective (`eval/best_score`). With
  `eval.split_on` (the labels, in the NTS and KTDB configs) that is the
  sliced score, `eval_sliced/score`: distances within each category of each
  label, averaged, which rewards using the labels (a model ignoring them
  can match real plans on the population score; a label with one category is
  skipped, as it would only repeat the population score). The non-learned baseline
  to beat is recursive hot-deck matching (`plangen eval rhdm`), which copies
  real plans of matched people and sits at the real-data floor.
  Validation loss is not used: it bottoms out after a few thousand steps,
  long before generated plans stop improving. Test people are kept for the
  final `plangen eval` only: the data cache holds them and their reference
  as `test_plans`, `test_attributes`, `test_reference_plans` and
  `test_reference_attributes` (`.parquet`).
- **Outputs**: generated plans are written like the inputs: a `trips` table
  and an `activity_schedules` table, in which each activity includes the trip
  that reaches it. Zone classes are generated; location codes are left missing.
- **Labels, data plumbing, training and serving**: as in actgen.

Still to do: plan augmentation (`plangen.data.augment`).

## Latest results

NTS 2024 (December 2026). Each architecture is the best config from its
sweep, retrained with checkpoints picked on the sliced validation score
(every 1000 steps, patience 10, up to 50k steps). Results are for the
11,013 test people, with one generated plan per person. Lower is better; scores are the
mean over the 15 domains (×1000). Population scores everyone together;
sliced scores within each category of the 11 attributes, then averages. The
floor is as many real training people's plans, so it is what real data
scores; RHDM copies the plans of matched training people.

| | population | sliced | sliced − floor | spatial | vehicle |
|---|---|---|---|---|---|
| real floor | 11.4 | 21.1 | 0 | 3.1% | 2.2% |
| RHDM | 10.9 | 21.0 | −0.1 | 3.2% | 2.1% |
| AR transformer, prefix | **14.0** | **23.2** | **+2.0** | 3.9% | 1.8% |
| AR RNN | 14.8 | 23.5 | +2.4 | 3.7% | 1.6% |
| AR transformer, cross-attention | 16.0 | 24.8 | +3.6 | 3.6% | 1.9% |
| CVAE | 25.0 | 33.7 | +12.6 | 10.6% | 3.3% |

- The AR models are close to real data on plan structure (trip counts,
  activity and mode shares, sequences, time of day). The gap is in
  continuous detail (activity durations, trip distances and speeds), most
  of all for older people and young children.
- RHDM sits at the floor, as it copies real plans. The learned models must
  earn their place on what copying cannot do (new plans, unseen attribute
  combinations).
- The CVAE's trip distances often cannot close a tour (spatial 10.6%).
- About 2% of real people break the vehicle rule, mostly car passengers
  (every car trip is counted as driven), so models can score below the real
  rate.

## Install

plangen uses [uv](https://docs.astral.sh/uv/). The torch build is chosen by a
dependency group: `cpu` (default) or `cuda`.

```bash
uv sync                                                    # development: CPU torch, training + serving + tests
uv sync --no-default-groups --group cuda --extra train     # GPU training (CUDA 12.6 build)
uv sync --no-default-groups --group cpu --extra serve      # inference / API only (no lightning or wandb)
```

## Usage

```bash
plangen train  --config configs/nts_ar.yaml     # or configs/nts_cvae.yaml
plangen sample CKPT ATTRIBUTES OUT_DIR [--seed N]      # OUT_DIR/trips + activity_schedules
plangen eval   CKPT PLANS ATTRIBUTES [--train PLANS ATTRIBUTES] [--repeat N] [--out DIR]
plangen export CKPT OUT_DIR
PLANGEN_BUNDLE=OUT_DIR uvicorn plangen.serve:create_app --factory
```

## Adding a model

A model is a subpackage of `plangen.models` with:

- `network.py`: a `Sampler` (pure torch) whose `sample(labels)` returns named
  output tensors for `PlanEncoder.decode`, and whose `kwargs` rebuild it;
- `module.py`: a `PlanModel` (Lightning) taking `plan_spec` and `label_specs`
  (linked from the datamodule) and implementing `loss` and `sampler`.

Register the sampler in `plangen.models.SAMPLERS` so checkpoints and bundles
load without the training stack, and select the model in the config with
`model.class_path`.

## Development

```bash
uv run pytest
uv run ruff check && uv run ruff format --check && uv run mypy
```
