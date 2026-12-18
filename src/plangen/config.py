"""Typed configuration sections, built by LightningCLI from the YAML config.

The label, loader and optimiser sections are carried over from actgen.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Any, Literal


@dataclass
class PlanDataConfig:
    """Which people and plans are loaded (before encoding)."""

    # people in the attributes table with no plan (e.g. no trips that day)
    # stay at home all day; False drops them instead
    stay_home: bool = True
    # attribute column whose value fills the zone of home activities whose zone
    # is unknown (e.g. hh_zone), or None
    home_zone: str | None = "hh_zone"
    # keep only people whose attribute values are listed, e.g. {year: [2024]}
    filters: dict[str, list[Any]] | None = None


@dataclass
class AugmentConfig:
    """Training augmentation of plans."""

    # de-heaped copies of each training plan (`plangen.evaluation.heaping`,
    # rounding fitted on the training people): survey rounding (e.g. whole
    # miles, 5-minute times) is a reporting artefact, so training batches draw
    # one copy per person instead of the reported plan. 0: off
    deheap_copies: int = 0
    seed: int = 0


@dataclass
class PlanEncoderConfig:
    """The E1 plan encoding: one step per activity, carrying the activity, its
    zone, its duration and the trip that follows it (mode, distance, duration);
    the last activity's mode is "none" and it lasts until the end of the day.
    See `plangen.encoding.plan`.
    """

    # activities kept per plan; longer plans are dropped (not truncated, which
    # would break them), with a warning
    max_length: int = 24
    # minutes in a plan
    day: int = 1440
    # duration bins as [step, until] pieces from 0 (activities) or 1 (trips)
    # minutes: e.g. [[1, 60], [5, 180]] is 1-minute bins to 60, then 5-minute
    # bins to 180; the last bin runs to the end of the day
    act_bins: list[list[int]] = field(default_factory=lambda: [[1, 30], [5, 1440]])
    trip_bins: list[list[int]] = field(
        default_factory=lambda: [[1, 60], [5, 180], [15, 720]]
    )
    # distances: this many log-spaced bins from min_distance to max_distance
    # (data units, e.g. km); values outside are clipped
    distance_bins: int = 64
    min_distance: float = 0.1
    max_distance: float = 1000.0
    # a sampled duration is its bin's lower edge ("edge", which keeps the
    # heaping of reported times when bin edges fall on it, e.g. 5 minutes) or
    # a whole minute drawn uniformly within the bin ("uniform")
    time_sampling: Literal["edge", "uniform"] = "edge"
    # fixed vocabularies (e.g. {act: [home, work, ...]}) instead of fitting them
    # from the data; values in the data that are not listed are an error
    vocabularies: dict[str, list[str]] | None = None


@dataclass
class PlanLossConfig:
    """Weights of the plan NLL terms, each summed over a plan's steps."""

    act: float = 1.0
    zone: float = 1.0
    mode: float = 1.0
    act_duration: float = 1.0
    distance: float = 1.0
    trip_duration: float = 1.0


@dataclass
class HeadsConfig:
    """How a step's durations and distance are modelled (`StepHeads`)."""

    # each binned field's distribution: "categorical" (a free logit per bin) or
    # "mixture" (a mixture of logistics on log1p minutes or log km, integrated
    # over each bin: smooth, so neighbouring bins share what is learnt)
    # "mixture_residual": the mixture plus a free logit per bin (starting at
    # 0), so it can still learn heaping on round values
    continuous: Literal["categorical", "mixture", "mixture_residual"] = "categorical"
    components: int = 8
    # training only: spread each binned target over neighbouring bins with a
    # Gaussian kernel of this many bins (0: one-hot), so near misses cost less
    smoothing: float = 0.0
    # the binned fields smoothed (None: all), e.g. [act_duration], whose bins
    # are 5 minutes wide past 30 minutes, so smoothing keeps its heaping
    smooth_fields: list[str] | None = None
    # the trip's chain after the activity duration: "duration" (distance, then
    # its duration bins), "speed" (distance, then log speed bins; duration =
    # distance / speed) or "speed_last" (duration bins, then log speed bins;
    # distance = speed * duration)
    trip: Literal["duration", "speed", "speed_last"] = "duration"
    # a sampled distance within its bin: "log_uniform", or "empirical": the
    # training distance at the same within-bin quantile (plan_spec's
    # `distance_quantiles`), which keeps reported heaping (half-mile multiples)
    distance_sampling: Literal["log_uniform", "empirical"] = "log_uniform"
    # a sampled duration: as drawn ("edge"), or "empirical": the training
    # duration at the same quantile within its coarse bin (plan_spec's
    # `duration_quantiles`), for heaping on 5 minutes when the model's
    # durations are smooth (mixtures, target smoothing, speeds)
    duration_sampling: Literal["edge", "empirical"] = "edge"
    # sampling only: per-field multipliers of the temperature, e.g.
    # {distance: 0.8} (fields: act, zone, mode, act_duration, distance,
    # trip_duration, speed)
    temperatures: dict[str, float] = field(default_factory=dict)
    speed_bins: int = 64
    # km/h
    min_speed: float = 0.5
    max_speed: float = 500.0


@dataclass
class ARConfig:
    """Autoregressive transformer (`plangen.models.ar_transformer`)."""

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    # feed-forward width = ff_mult * d_model
    ff_mult: int = 4
    dropout: float = 0.1
    # transformer encoder layers over the label tokens (label interactions)
    # before the decoder cross-attends to them; 0 = none
    label_layers: int = 0
    # continuous label tokens: "linear", "mlp" or "periodic" (see LabelEncoder)
    numeric_embedding: Literal["linear", "mlp", "periodic"] = "linear"
    numeric_hidden: int = 64
    periodic_sigma: float = 1.0
    temperature: float = 1.0
    # how steps see the labels: "cross" (decoder layers cross-attend to the
    # label tokens) or "prefix" (decoder-only: label tokens lead the causal
    # sequence, attending to each other; steps attend to them and earlier steps)
    conditioning: Literal["cross", "prefix"] = "cross"
    heads: HeadsConfig = field(default_factory=HeadsConfig)
    # add a projection of the pooled label tokens to every step's state before
    # the heads (a skip past the decoder, starting at zero), so the step's
    # values see the attributes directly
    label_skip: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.heads, dict):
            self.heads = HeadsConfig(**self.heads)


@dataclass
class ARRNNConfig:
    """Autoregressive RNN (`plangen.models.ar_rnn`): a GRU or LSTM over plan
    steps, started from the labels and fed them at every step."""

    hidden_size: int = 128
    layers: int = 2
    cell: Literal["gru", "lstm"] = "gru"
    # label embedding: "sum" (one summed embedding) or "attention" (self-
    # attention over one token per label, pooled)
    labels: Literal["sum", "attention"] = "sum"
    label_layers: int = 2
    n_heads: int = 4
    numeric_embedding: Literal["linear", "mlp", "periodic"] = "linear"
    numeric_hidden: int = 64
    periodic_sigma: float = 1.0
    dropout: float = 0.1
    temperature: float = 1.0


@dataclass
class CVAEConfig:
    """Conditional VAE (`plangen.models.cvae`): a conditional prior p(z|labels),
    a transformer posterior q(z|plan, labels) and an LSTM decoder fed z and the
    labels at every step."""

    latent_dim: int = 32
    hidden_size: int = 128
    # label embedding: "sum" (one summed embedding) or "attention" (self-
    # attention over one token per label, pooled)
    labels: Literal["sum", "attention"] = "sum"
    label_layers: int = 2
    numeric_embedding: Literal["linear", "mlp", "periodic"] = "linear"
    numeric_hidden: int = 64
    periodic_sigma: float = 1.0
    # posterior: transformer encoder layers over the plan's steps
    encoder_layers: int = 2
    n_heads: int = 4
    # decoder LSTM layers
    decoder_layers: int = 2
    dropout: float = 0.1
    # training only: replace the previous step fed to the decoder by a learned
    # "unknown" step with this probability, so the decoder leans on z
    input_dropout: float = 0.0
    temperature: float = 1.0


@dataclass
class CVAELossConfig(PlanLossConfig):
    kld_weight: float = 1.0
    # the KL weight ramps linearly from 0 over this many steps
    kld_warmup_steps: int = 0
    # per-person, per-dimension KL below this is not penalised
    free_bits: float = 0.0


@dataclass
class MaskedDiffusionConfig:
    """Masked (absorbing-state) discrete diffusion over a fixed-length plan
    encoding (`plangen.models.masked_diffusion`), after DiaryBridge
    (Jutras-Dube et al., arXiv:2610.17109)."""

    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.1
    numeric_embedding: Literal["linear", "mlp", "periodic"] = "linear"
    numeric_hidden: int = 64
    periodic_sigma: float = 1.0
    # transformer positions: "field" (one per token, as in the paper: 1 + 6 *
    # max_length of them) or "step" (one per step, summing its fields'
    # embeddings, each field still masked and predicted on its own: ~6x
    # shorter sequences)
    tokens: Literal["field", "step"] = "step"
    # departure time bins (minutes); the departure is drawn within its bin
    # (uniformly with `time_sampling: uniform`, else its lower edge)
    departure_bin: int = 5
    # reverse (denoising) steps after the plan length is drawn; 0: their limit,
    # one token per plan per step, in random order (as many network passes as
    # the longest plan in a batch has tokens)
    sampling_steps: int = 64
    # sampling only: mask departure and trip duration bins that cannot fit
    # between the times already unmasked (departures in order, trips ending
    # before the next departure and the end of the day)
    time_constraints: bool = True
    temperature: float = 1.0


@dataclass
class MaskedDiffusionLossConfig(PlanLossConfig):
    """NLL term weights (act_duration weights the departure time tokens) and
    the plan length token's."""

    length: float = 1.0
    # smallest masking level t drawn (the loss weight is 1 / t)
    min_t: float = 1e-3


LABEL_TYPES = ("auto", "categorical", "ordinal", "continuous")
LABEL_TYPE_ALIASES = {"numeric": "continuous", "category": "categorical"}
LABEL_OPTIONS = ("type", "order", "unknown", "min", "max", "log", "dropout")
# the value label dropout (and `unknown` without values) uses for categorical and
# ordinal labels; continuous labels use NaN
UNKNOWN = "unknown"


@dataclass(frozen=True)
class LabelSpec:
    """How to encode one attribute column as a conditioning label.

    type:
        "auto" (default): ordered pandas categoricals are ordinal, numeric
        (non-bool, non-constant) columns continuous, anything else categorical.
        "categorical": one learned embedding per category.
        "ordinal": ordered categories; each level's embedding is the previous
        level's plus a learned step, so neighbouring levels share parameters.
        "continuous" (or "numeric"): min-max scaled to [-1, 1].
    order: categories in order (categorical or ordinal). Required for ordinal
        labels of non-numeric values (numbers sort themselves); other values in
        the data are an error.
    unknown: False (default): missing values (NaN/None) are an error.
        True: missing values are encoded as "unknown", with their own learned
        embedding. A list: these values (e.g. [-9, "unknown"]) are unknown too.
    min, max: fixed continuous range (default: the training data's range).
    log: continuous only: scale log1p(value) (for skewed, non-negative values
        such as income or distance).
    dropout: label dropout, a training augmentation: the probability that a
        training batch sees this label as unknown, so the model learns to
        sample with it unspecified. Default: `LabelEncoderConfig.dropout`.
        Turns on `unknown` (with the value "unknown" for categorical and
        ordinal labels, NaN for continuous ones) if it is not set.
    """

    name: str
    type: str = "auto"
    order: tuple[Any, ...] | None = None
    unknown: bool | tuple[Any, ...] = False
    min: float | None = None
    max: float | None = None
    log: bool = False
    dropout: float | None = None

    @property
    def unknown_values(self) -> list[Any] | None:
        """Values (besides NaN/None) encoded as unknown; None if unknown is off."""
        if self.unknown is False:
            return None
        return [] if self.unknown is True else list(self.unknown)

    def problems(self) -> list[str]:
        """Inconsistent options, as messages (empty when valid)."""
        problems = []
        where = f"label '{self.name}'"
        if self.type not in LABEL_TYPES:
            hint = get_close_matches(str(self.type), LABEL_TYPES, n=1)
            problems.append(
                f"{where}: unknown type {self.type!r}"
                + (f" (did you mean {hint[0]!r}?)" if hint else "")
                + f"; types are {list(LABEL_TYPES)} (or 'numeric')"
            )
        continuous_only = [
            key
            for key, value in (("min", self.min), ("max", self.max), ("log", self.log))
            if value not in (None, False)
        ]
        if continuous_only and self.type not in ("continuous", "auto"):
            problems.append(
                f"{where}: {continuous_only} only apply to continuous labels, "
                f"not {self.type}"
            )
        if self.order is not None:
            if self.type == "continuous":
                problems.append(f"{where}: 'order' does not apply to continuous labels")
            elif not self.order:
                problems.append(f"{where}: 'order' is empty")
            elif len(set(self.order)) < len(self.order):
                problems.append(f"{where}: 'order' has repeated values")
            unknown = set(self.unknown_values or [])
            if unknown & set(self.order):
                problems.append(
                    f"{where}: values {sorted(map(str, unknown & set(self.order)))} "
                    "are both in 'order' and 'unknown'"
                )
        if continuous_only and self.order is not None:
            problems.append(f"{where}: give either 'order' or {continuous_only}")
        if self.min is not None and self.max is not None and self.min >= self.max:
            problems.append(f"{where}: min ({self.min}) must be below max ({self.max})")
        if self.dropout is not None and not 0 <= self.dropout < 1:
            problems.append(f"{where}: dropout must be in [0, 1), got {self.dropout}")
        if self.log and self.min is not None and self.min < 0:
            problems.append(f"{where}: log scaling needs min >= 0")
        return problems


def parse_labels(labels: Any) -> list[LabelSpec]:
    """Label specs from config, in order. Accepts:

    - a list of column names: [age, sex] (every type inferred);
    - a mapping of column name to nothing (inferred), a type, or options:
      {sex: null, age: numeric, income: {type: ordinal, order: [low, high]}};
    - a list mixing names, options with a `name`, and LabelSpecs.

    Raises a ValueError listing every problem.
    """
    if isinstance(labels, Mapping):
        items = list(labels.items())
    elif isinstance(labels, str) or not isinstance(labels, Sequence):
        raise ValueError(
            f"labels must be a list of column names or a mapping of name to "
            f"options, got {labels!r}"
        )
    else:
        items = []
        for entry in labels:
            if isinstance(entry, Mapping):
                if "name" not in entry:
                    raise ValueError(f"label options {dict(entry)} need a 'name'")
                options = {k: v for k, v in entry.items() if k != "name"}
                items.append((entry["name"], options))
            else:
                items.append((entry, None))
    specs, problems = [], []
    for name, options in items:
        if isinstance(name, LabelSpec):
            specs.append(name)
            continue
        if not isinstance(name, str) or not name:
            problems.append(f"label names must be non-empty strings, got {name!r}")
            continue
        if options is None:
            options = {}
        elif isinstance(options, str):
            options = {"type": options}
        elif not isinstance(options, Mapping):
            problems.append(
                f"label '{name}': expected a type or options, got {options!r}"
            )
            continue
        unexpected = [key for key in options if key not in LABEL_OPTIONS]
        for key in unexpected:
            hint = get_close_matches(str(key), LABEL_OPTIONS, n=1)
            problems.append(
                f"label '{name}': unknown option {key!r}"
                + (f" (did you mean {hint[0]!r}?)" if hint else "")
                + f"; options are {list(LABEL_OPTIONS)}"
            )
        if unexpected:
            continue
        kwargs = dict(options)
        kind = str(kwargs.get("type", "auto")).lower()
        kwargs["type"] = LABEL_TYPE_ALIASES.get(kind, kind)
        if kwargs.get("order") is not None:
            kwargs["order"] = tuple(kwargs["order"])
        unknown = kwargs.get("unknown", False)
        if isinstance(unknown, (list, tuple)):
            kwargs["unknown"] = tuple(unknown)
        elif not isinstance(unknown, bool):
            # a single sentinel value, e.g. `unknown: -9`
            kwargs["unknown"] = (unknown,)
        spec = LabelSpec(name=name, **kwargs)
        problems.extend(spec.problems())
        specs.append(spec)
    names = [spec.name for spec in specs]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        problems.append(f"labels {repeated} are listed more than once")
    if not specs and not problems:
        problems.append("no labels given")
    if problems:
        raise ValueError("Invalid label config:\n  - " + "\n  - ".join(problems))
    return specs


@dataclass
class LabelEncoderConfig:
    """Person attributes used as conditioning labels.

    `labels` is a list of attribute columns (types inferred), or a mapping of
    column to its type or options; see `LabelSpec`:

        labels:
          sex:                     # inferred
          age: numeric             # min-max scaled
          income: {type: ordinal, order: [low, mid, high], unknown: [refused]}
          distance: {type: numeric, log: true, unknown: true}
          day: {dropout: 0}        # never dropped (overrides `dropout`)
    """

    labels: list[str | dict[str, Any]] | dict[str, Any]
    # per-person loss weights by joint label combination (continuous labels are
    # binned into quantiles); "tempered" is 1 / count^tempered_power
    joint_weighting: Literal[
        "unit", "inverse", "tempered", "effective", "inverse_first"
    ] = "inverse"
    tempered_power: float = 0.5
    # label dropout (training augmentation): each label of each training person
    # is replaced by unknown with this probability (per label: `dropout`), so the
    # model learns to sample with labels unspecified. Labels with dropout always
    # have an unknown embedding.
    dropout: float = 0.0
    # labels the joint weighting is computed over (None = all of them), e.g. to
    # keep the weighting of a smaller label set when adding context labels
    weight_labels: list[str] | None = None

    def __post_init__(self) -> None:
        # fail on a bad label config now, not after loading the data
        parse_labels(self.labels)
        if not 0 <= self.dropout < 1:
            raise ValueError(f"labels.dropout must be in [0, 1), got {self.dropout}")

    @property
    def specs(self) -> list[LabelSpec]:
        return parse_labels(self.labels)


@dataclass
class LoaderConfig:
    train_batch_size: int = 1024
    # no gradients at evaluation, so larger batches fit
    val_batch_size: int = 8192
    test_batch_size: int = 8192
    # validation (and test) people as a share of everyone, sampled stratified:
    # the same number from each stratum (a distinct joint combination of the
    # `strata` attribute columns' values), without replacement, so small strata
    # are as well represented as large ones. [] = random.
    val_split: float = 0.01
    # if None, the validation split is also used for testing
    test_split: float | None = None
    strata: list[str] = field(default_factory=lambda: ["source"])
    # the observed reference samples (training people scored against the
    # validation and test people, see `PlanDataModule`) match their target's
    # count in each joint combination of these attribute columns, e.g. [day,
    # age, employment], so they differ from the target only within those
    # groups, as plans generated for the target's own attributes do. None: the
    # `strata` columns. Unlike `strata`, this leaves the splits alone.
    reference_strata: list[str] | None = None
    # validation and test together hold out at most this share of a stratum's
    # people (the rest stay in training); a stratum whose share needs more is
    # oversampled from those it may give, with a warning
    max_stratum_fraction: float = 0.5
    # warn about strata with more than this share of their people held out
    warn_stratum_fraction: float = 0.1
    split_seed: int = 0
    # training batches: "weighted" draws people with replacement in proportion
    # to their person weight, with unit loss weights (the same expected loss,
    # with lower variance); "uniform" shuffles everyone once per epoch and
    # weights their losses. Validation and test always weight their losses.
    sampling: Literal["weighted", "uniform"] = "weighted"
    # move the encoded dataset to the training GPU once, so batches are sliced
    # there (no per-step host-to-device copies); turn off if it does not fit
    on_device: bool = True


@dataclass
class OptimConfig:
    lr: float = 0.001
    weight_decay: float = 0.01
    # per optimiser step: linear warmup over `warmup_steps`, then "cosine"
    # (to lr * min_lr_ratio at the end of training) or "constant";
    # "exponential" decays by `scheduler_gamma` per epoch (no warmup)
    scheduler: Literal["cosine", "constant", "exponential"] = "cosine"
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.01
    scheduler_gamma: float = 0.98
    # exponential moving average of the weights, used for evaluation and saved
    # in best-eval.ckpt (0: off), e.g. 0.999
    ema_decay: float = 0.0


def coerce[T](cls: type[T], value: T | dict | None) -> T:
    """A config section from itself, a dict (as stored in checkpoints) or None
    (defaults)."""
    if value is None:
        return cls()
    if isinstance(value, dict):
        return cls(**value)
    return value
