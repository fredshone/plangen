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

## Heaping (survey rounding)

Survey respondents round what they report, so observed values pile up on
round numbers ("heaping"): NTS distances are recorded in tenths of a mile but
most are whole or half miles, and departure times and trip durations pile up
on 5 and 15 minutes. These piles are reporting artefacts, not travel
behaviour, so a model should not have to reproduce them.
`plangen.evaluation.heaping` learns each survey's rounding levels from the
values alone (nothing is specific to NTS) and can undo it ("de-heap"):

1. **Base unit**: the largest unit, among the common gaps between distinct
   values, that at least 97% of the values are multiples of (the recording
   precision: 1 minute, or 0.16 km, a tenth of a mile at 1.6 km/mile).
   Values with no base unit (e.g. GPS-measured distances) have no heaping.
2. **Candidate levels**: multiples L of the unit whose grid holds clearly
   more values than chance. If values were rounded only at a finer level P
   (the coarsest level found so far dividing L), a share P / L of the values on
   P's grid would also be on L's; a candidate needs 1.15 times that, and at
   least 5 grid points across the central 98% of the values.
3. **Local check**: the screen also passes grids that merely contain other
   levels' heaps (e.g. 0.2 when values pile up on whole numbers) or a few
   popular values (e.g. 8:30 departures on a 170-minute grid). So each level's
   grid points (leaving out those explained by another level) are compared
   with the nearest points either side on its parent's grid: together they
   must hold 1.15 times as many values, and more of them must stand above
   their neighbours than chance allows (sign test, p <= 0.02). The weakest
   failing level is dropped and the rest checked again.
4. **De-heaping** a value: spread it uniformly over +- half the coarsest level
   whose grid it is on (a reported 15 minutes becomes 7.5-22.5; 17 minutes,
   on no level but the unit, becomes 16.5-17.5).

Plans are de-heaped as a whole (`deheap_plans`):

- each trip's **departure time** is spread as above;
- its **distance and duration** are drawn together on the corner-to-corner
  diagonal of their rounding rectangle (one uniform draw for both, so both are
  pushed up or both down, and the speed stays close to the reported one);
- the rectangle is first clipped to the mode's plausible speeds: the 1st to
  99th percentiles of its reported speeds (all trips' for modes with fewer
  than 50). Speeds along the diagonal run monotonically between its corners,
  so it is enough to clip those. If the bottom-left corner is too fast, the
  minimum duration is raised to min distance / max speed; if too slow, the
  minimum distance is raised to min duration * min speed. If the top-right
  corner is too fast, the maximum distance is lowered to max duration * max
  speed; if too slow, the maximum duration is lowered to max distance / min
  speed. A trip whose reported speed is itself implausible first has its
  distance moved to the nearest plausible one at its maximum duration;
- the plan is then walked forward (whole minutes, trips of at least a
  minute, no trip departing before the previous one arrives), so activity
  durations follow and the day still lasts 24 hours. A trip whose duration
  changes in that walk keeps its drawn speed.

In a simulation with known true trips, this recovers distances and durations
about as well as spreading them independently, while leaving speeds as close
to the truth as the reported ones (spreading independently makes them far
more variable). On NTS 2024 it finds departure times rounded to 1, 5, 10, 15,
30 (and 60) minutes, trip durations to 1, 5 and 15 minutes, and distances to
tenth, half and whole miles; after de-heaping, 2% of distances are whole
miles (60% as reported) and 17% of durations multiples of 5 minutes (83%).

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

### With survey rounding undone

Every architecture retrained on de-heaped plans (see Heaping; now the
default in `configs/nts_*.yaml`) and scored against de-heaped test plans;
RHDM's copied plans and the floor's are de-heaped the same way. Sliced and
population scores ×1000, mean of 3 sampling seeds (AR transformer, prefix:
also 2 training seeds); spatial and vehicle are the share of people breaking
the rule.

| | population | sliced | sliced − floor | trip durations | distances | speeds | spatial | vehicle |
|---|---|---|---|---|---|---|---|---|
| real floor | 10.9 | 20.3 | 0 | 63 | 67 | 61 | 3.1% | 2.2% |
| RHDM | 10.6 | 20.5 | +0.2 | 69 | 65 | 57 | 3.2% | 2.1% |
| AR transformer, prefix | **13.5** | **21.9** | **+1.6** | 65 | 65 | 71 | 3.5% | 1.8% |
| AR transformer, cross-attention | 14.1 | 22.0 | +1.7 | 66 | 70 | 74 | 3.2% | 1.8% |
| AR RNN | 14.7 | 23.6 | +3.3 | 68 | 74 | 75 | 4.0% | 1.5% |
| CVAE | 17.7 | 26.9 | +6.6 | 67 | 73 | 77 | 7.3% | 2.7% |

- Most of the earlier gap in continuous detail was the models reproducing
  survey rounding (whole miles, 5- and 15-minute durations): with it undone,
  the AR transformers' trip durations and distances score as real data does.
- The two AR transformers tie on test; on validation, where models are
  selected, the prefix one is ahead (21.9 against 23.4; floor 21.6).
- What is left is mostly activity durations and speeds; the CVAE also
  breaks tours more than twice as often as real plans.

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
