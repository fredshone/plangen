"""Person attributes -> conditioning labels [N, n_labels], one column per label.

Categorical and ordinal labels are integer tokens (an unknown value, when
allowed, is the last token); continuous labels are scaled to [-1, 1], with NaN
for unknown. `TableEncoder.embed_specs` tells the network how to embed each
column.
"""

import logging
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
import pandas.api.types as ptypes
import torch
from pandas.api.types import pandas_dtype
from torch import Tensor

from plangen.config import UNKNOWN, LabelSpec, parse_labels
from plangen.encoding.label_weighting import (
    joint_weight_library,
    tempered_weight,
)

if TYPE_CHECKING:
    from plangen.data.augment import LabelDropout

logger = logging.getLogger(__name__)

# continuous labels are binned into quantiles to count joint label combinations
CONTINUOUS_BINS = 5


class LabelError(ValueError):
    """A problem with one label column (collected across columns)."""


class CategoricalEncoder:
    encoding: ClassVar[str] = "categorical"
    # label dropout rate (a training augmentation; see `TableEncoder.augmentation`)
    dropout: float = 0.0

    def __init__(
        self,
        name: str,
        order: list[Any] | None = None,
        unknown: list[Any] | None = None,
    ) -> None:
        """Categories as integer tokens 0..n-1, sorted (or in `order`), plus
        an unknown token n if `unknown` is not None (it lists the values, besides
        NaN/None, that mean unknown)."""
        self.name = name
        self.order = None if order is None else list(order)
        self.unknown = None if unknown is None else list(unknown)
        self.mapping: dict[Any, int] = {}
        self.dtype: Any = None

    @property
    def size(self) -> int:
        """Tokens, including the unknown token."""
        return len(self.mapping) + (self.unknown is not None)

    def fit(self, data: pd.Series) -> None:
        self.dtype = data.dtype
        unknown = _unknown_mask(data, self.unknown)
        known = data[~unknown]
        if self.order is not None:
            unexpected = set(known.unique()) - set(self.order)
            if unexpected:
                raise LabelError(
                    f"'{self.name}': values {_show(unexpected)} are not in its "
                    f"order {self.order}; add them to 'order' or 'unknown'"
                )
            categories = self.order
            unused = [c for c in categories if c not in set(known.unique())]
            if unused:
                logger.warning(
                    f"label {self.name}: categories {unused} are not in the "
                    "training data (their embeddings stay untrained)"
                )
        else:
            categories = list(self._categories(known))
        self.mapping = {_to_python(c): i for i, c in enumerate(categories)}
        _check_unknown_fit(self.name, data, unknown, self.unknown, self.dropout)

    def _categories(self, known: pd.Series) -> Any:
        return pd.Categorical(known).categories

    def encode(self, data: pd.Series) -> Tensor:
        codes = pd.Categorical(data, categories=list(self.mapping)).codes.astype(
            np.int64
        )
        invalid = codes < 0
        if invalid.any():
            unknown = _unknown_mask(data, self.unknown) & invalid
            if self.unknown is not None:
                codes[unknown] = len(self.mapping)
                invalid &= ~unknown
            elif unknown.any():
                raise LabelError(_missing_message(self.name, int(unknown.sum())))
            if invalid.any():
                bad = set(data[invalid].unique())
                raise LabelError(
                    f"'{self.name}': unknown categories {_show(bad)}; "
                    f"expected one of {list(self.mapping)}"
                    + ("" if self.unknown is None else f" or unknown {self.unknown}")
                )
        return torch.from_numpy(codes).float()

    def decode(self, data: Tensor) -> pd.Series:
        # map integer tokens before casting: casting float tokens to the column
        # dtype first breaks with pandas 3 string columns ("0.0" != 0)
        reverse: dict[int, Any] = {i: c for c, i in self.mapping.items()}
        if self.unknown is not None:
            reverse[len(self.mapping)] = self.unknown[0] if self.unknown else None
        return _cast(pd.Series(data.long().numpy()).map(reverse), self.dtype)

    def schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": self.encoding,
            "categories": list(self.mapping),
        }
        if self.unknown is not None:
            schema["unknown"] = self.unknown
        return schema

    @property
    def unknown_code(self) -> float:
        """The encoded unknown value: the last token."""
        return float(len(self.mapping))

    def embed_spec(self) -> dict[str, Any]:
        return {
            "type": self.encoding,
            "size": self.size,
            "unknown": self.unknown is not None,
        }

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "type": self.encoding,
            "name": self.name,
            "dtype": str(self.dtype),
            "categories": list(self.mapping),
        }
        # only when set, so states written before unknowns existed still match
        if self.unknown is not None:
            state["unknown"] = self.unknown
        if self.dropout:
            state["dropout"] = self.dropout
        return state

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "CategoricalEncoder":
        encoder = cls(state["name"], unknown=state.get("unknown"))
        encoder.dtype = pandas_dtype(state["dtype"])
        encoder.dropout = state.get("dropout", 0.0)
        encoder.mapping = {c: i for i, c in enumerate(state["categories"])}
        return encoder


class OrdinalEncoder(CategoricalEncoder):
    encoding: ClassVar[str] = "ordinal"

    def __init__(
        self,
        name: str,
        order: list[Any] | None = None,
        unknown: list[Any] | None = None,
    ) -> None:
        """Ordered categories as tokens 0..n-1 (lowest first), plus an unknown
        token n if `unknown` is not None. The order is `order`, an ordered pandas
        categorical's, or sorted numbers."""
        super().__init__(name, order, unknown)

    def _categories(self, known: pd.Series) -> Any:
        dtype = known.dtype
        if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
            return dtype.categories
        if ptypes.is_numeric_dtype(dtype):
            return np.sort(known.unique())
        values = known.unique()
        raise LabelError(
            f"'{self.name}': ordinal labels of non-numeric values need an 'order'; "
            f"its values are {_show(values)}"
        )


class MinMaxEncoder:
    encoding: ClassVar[str] = "continuous"
    size = 1
    # label dropout rate (a training augmentation; see `TableEncoder.augmentation`)
    dropout: float = 0.0

    def __init__(
        self,
        name: str,
        unknown: list[Any] | None = None,
        mini: float | None = None,
        maxi: float | None = None,
        log: bool = False,
    ) -> None:
        """Numbers min-max scaled to [-1, 1] over the training range (or
        `mini`, `maxi`), after log1p if `log`. Unknown values (NaN/None, plus
        `unknown` if not None) are encoded as NaN."""
        self.name = name
        self.unknown = None if unknown is None else list(unknown)
        self.mini: Any = mini
        self.maxi: Any = maxi
        self.log = log
        self.dtype: Any = None

    def fit(self, data: pd.Series) -> None:
        unknown = _unknown_mask(data, self.unknown)
        values = self._numbers(data, unknown)
        known = values[~unknown]
        if self.log and (known < 0).any():
            raise LabelError(
                f"'{self.name}': log scaling needs values >= 0, found "
                f"{_show(set(known[known < 0]))}"
            )
        self.mini = known.min() if self.mini is None else self.mini
        self.maxi = known.max() if self.maxi is None else self.maxi
        if not self.maxi > self.mini:
            raise LabelError(
                f"'{self.name}' has no range ({self.mini} to {self.maxi}), cannot "
                "scale it; make it categorical or give min and max"
            )
        outside = ((known < self.mini) | (known > self.maxi)).sum()
        if outside:
            logger.warning(
                f"label {self.name}: {outside} values outside its range "
                f"[{self.mini}, {self.maxi}] scale beyond [-1, 1]"
            )
        self.dtype = data.dtype
        _check_unknown_fit(self.name, data, unknown, self.unknown, self.dropout)

    def _numbers(self, data: pd.Series, unknown: np.ndarray) -> pd.Series:
        """Values as numbers, raising on missing (when not allowed) and
        non-numeric values."""
        if self.unknown is None and unknown.any():
            raise LabelError(_missing_message(self.name, int(unknown.sum())))
        if ptypes.is_bool_dtype(data):
            raise LabelError(
                f"'{self.name}': expected numbers, got booleans; make it categorical"
            )
        if ptypes.is_numeric_dtype(data):
            return data
        values = pd.to_numeric(data.where(~unknown), errors="coerce")
        bad = values.isna().to_numpy() & ~unknown
        if bad.any():
            raise LabelError(
                f"'{self.name}': expected numbers, got {_show(set(data[bad]))}"
                + ("" if self.unknown is None else f" (unknown: {self.unknown})")
            )
        return values

    def _bounds(self) -> tuple[float, float]:
        mini, maxi = float(self.mini), float(self.maxi)
        return (np.log1p(mini), np.log1p(maxi)) if self.log else (mini, maxi)

    def encode(self, data: pd.Series) -> Tensor:
        unknown = _unknown_mask(data, self.unknown)
        numbers = self._numbers(data, unknown).to_numpy(dtype=np.float64, na_value=0)
        if self.log:
            known = numbers[~unknown]
            if (known < 0).any():
                raise LabelError(
                    f"'{self.name}': log scaling needs values >= 0, found "
                    f"{_show(set(known[known < 0]))}"
                )
            numbers = np.log1p(np.where(unknown, 0, numbers))
        values = torch.tensor(numbers.astype(np.float32))
        mini, maxi = self._bounds()
        scaled = 2 * (values - mini) / (maxi - mini) - 1
        if unknown.any():
            scaled[torch.from_numpy(unknown)] = float("nan")
        return scaled

    def decode(self, data: Tensor) -> pd.Series:
        mini, maxi = self._bounds()
        values = (pd.Series(data.numpy()) + 1.0) * (maxi - mini) / 2.0 + mini
        if self.log:
            values = np.expm1(values)
        if self.unknown:
            values = values.astype(object).where(values.notna(), self.unknown[0])
        return _cast(values, self.dtype)

    def schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": self.encoding,
            "min": _to_python(self.mini),
            "max": _to_python(self.maxi),
        }
        if self.log:
            schema["log"] = True
        if self.unknown is not None:
            schema["unknown"] = self.unknown
        return schema

    @property
    def unknown_code(self) -> float:
        """The encoded unknown value: NaN."""
        return float("nan")

    def embed_spec(self) -> dict[str, Any]:
        return {"type": self.encoding, "size": 1, "unknown": self.unknown is not None}

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "type": self.encoding,
            "name": self.name,
            "dtype": str(self.dtype),
            "min": _to_python(self.mini),
            "max": _to_python(self.maxi),
        }
        # only when set, so states written before these options still match
        if self.log:
            state["log"] = True
        if self.unknown is not None:
            state["unknown"] = self.unknown
        if self.dropout:
            state["dropout"] = self.dropout
        return state

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "MinMaxEncoder":
        encoder = cls(
            state["name"],
            unknown=state.get("unknown"),
            mini=state["min"],
            maxi=state["max"],
            log=state.get("log", False),
        )
        encoder.dtype = pandas_dtype(state["dtype"])
        encoder.dropout = state.get("dropout", 0.0)
        return encoder


ColumnEncoder = CategoricalEncoder | MinMaxEncoder
COLUMN_ENCODERS: dict[str, type[ColumnEncoder]] = {
    "categorical": CategoricalEncoder,
    "ordinal": OrdinalEncoder,
    "continuous": MinMaxEncoder,
}


def resolve_type(spec: LabelSpec, data: pd.Series) -> str:
    """The spec's type, or for "auto": continuous if continuous options are set;
    ordinal for an ordered pandas categorical; continuous for numbers (not
    booleans) with more than one known value; otherwise categorical."""
    if spec.type != "auto":
        return spec.type
    if spec.min is not None or spec.max is not None or spec.log:
        return "continuous"
    dtype = data.dtype
    if isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
        return "ordinal"
    if ptypes.is_numeric_dtype(dtype) and not ptypes.is_bool_dtype(dtype):
        known = data[~_unknown_mask(data, spec.unknown_values)]
        if known.nunique() > 1:
            return "continuous"
    return "categorical"


def make_encoder(spec: LabelSpec, kind: str, dropout: float = 0.0) -> ColumnEncoder:
    """An unfitted encoder of `kind`. With label `dropout`, unknown is on: if the
    spec does not set it, "unknown" (categorical, ordinal) and missing values
    mean unknown."""
    order = None if spec.order is None else list(spec.order)
    unknown = spec.unknown_values
    if dropout and unknown is None:
        unknown = [] if kind == "continuous" else [UNKNOWN]
        if order is not None and UNKNOWN in order:
            raise LabelError(
                f"'{spec.name}': label dropout encodes {UNKNOWN!r} as unknown, so "
                "it cannot be in 'order'; remove it"
            )
    encoder: ColumnEncoder
    if kind == "continuous":
        if spec.order is not None:
            raise LabelError(f"'{spec.name}': 'order' does not apply to continuous")
        encoder = MinMaxEncoder(spec.name, unknown, spec.min, spec.max, spec.log)
    elif spec.min is not None or spec.max is not None or spec.log:
        raise LabelError(
            f"'{spec.name}': min, max and log only apply to continuous labels, "
            f"but it is {kind}"
        )
    elif kind == "ordinal":
        encoder = OrdinalEncoder(spec.name, order, unknown)
    else:
        encoder = CategoricalEncoder(spec.name, order, unknown)
    encoder.dropout = dropout
    return encoder


class TableEncoder:
    def __init__(
        self,
        labels: Any,
        joint_weighting: str = "inverse",
        tempered_power: float = 0.5,
        dropout: float = 0.0,
        weight_labels: list[str] | None = None,
    ) -> None:
        """Encode a table of person attributes as conditioning labels.

        Args:
            labels: Attribute columns to encode, in order: names, or a mapping
                of name to type or options (see `plangen.config.LabelSpec`).
            joint_weighting (str): Per-person loss weighting by joint label
                combination (continuous labels binned into quantiles).
            tempered_power (float): Power of the "tempered" weighting.
            dropout (float): Label dropout rate of labels that do not set their
                own `dropout` (see `augmentation`).
            weight_labels (list[str], optional): The labels the joint weighting
                is computed over; None = all.
        """
        if joint_weighting not in joint_weight_library:
            raise ValueError(
                f"Unknown joint_weighting {joint_weighting!r}, "
                f"should be one of {list(joint_weight_library)}"
            )
        self.specs = parse_labels(labels)
        self.labels = [spec.name for spec in self.specs]
        self.joint_weighting = joint_weighting
        self.tempered_power = tempered_power
        if not 0 <= dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.dropout = dropout
        if weight_labels is not None:
            unknown = set(weight_labels) - set(self.labels)
            if unknown:
                raise ValueError(f"weight_labels {sorted(unknown)} are not labels")
            weight_labels = list(weight_labels)
        self.weight_labels = weight_labels
        self.encoders: list[ColumnEncoder] = []

    @property
    def names(self) -> list[str]:
        return [e.name for e in self.encoders]

    @property
    def sizes(self) -> list[int]:
        """Per-label sizes: tokens (including unknown), 1 for continuous."""
        return [e.size for e in self.encoders]

    @property
    def embed_specs(self) -> list[dict[str, Any]]:
        """Per label, how the network embeds it: {"type", "size", "unknown"}."""
        return [e.embed_spec() for e in self.encoders]

    @property
    def schema(self) -> dict[str, dict[str, Any]]:
        """Per label: type and categories (in token order) or training range,
        and the values accepted as unknown (besides null), if any."""
        return {e.name: e.schema() for e in self.encoders}

    def fit_and_encode(self, data: pd.DataFrame) -> tuple[Tensor, Tensor]:
        """Fit to the attributes and encode them.

        Returns:
            tuple: encoded labels [N, n_labels] and joint weights [N, 1].
        """
        _check_columns(data, self.labels)
        encoders, problems = [], []
        for spec in self.specs:
            values = data[spec.name]
            try:
                kind = resolve_type(spec, values)
                rate = self.dropout if spec.dropout is None else spec.dropout
                encoder = make_encoder(spec, kind, rate)
                encoder.fit(values)
            except LabelError as e:
                problems.append(str(e))
                continue
            encoders.append(encoder)
            how = "inferred" if spec.type == "auto" else "configured"
            unknown = "" if encoder.unknown is None else ", with unknown"
            if encoder.dropout:
                unknown += f", dropout {encoder.dropout:g}"
            logger.info(
                f"label {spec.name}: {kind} ({how}), size {encoder.size}{unknown}"
            )
        _raise(problems, "Cannot fit labels")
        self.encoders = encoders
        encoded = self.encode(data)
        return encoded, self.joint_weights(encoded)

    def validate(self, data: pd.DataFrame) -> list[str]:
        """Problems that stop `data` being encoded (empty when it can be)."""
        missing = [name for name in self.names if name not in data.columns]
        problems = [f"missing label '{name}'" for name in missing]
        for encoder in self.encoders:
            if encoder.name in missing:
                continue
            try:
                encoder.encode(data[encoder.name])
            except LabelError as e:
                problems.append(str(e))
        return problems

    def encode(self, data: pd.DataFrame) -> Tensor:
        """Encode attributes [N, n_labels] (other columns are ignored).

        Raises a ValueError listing every problem."""
        _check_columns(data, self.names)
        columns, problems = [], []
        for encoder in self.encoders:
            try:
                columns.append(encoder.encode(data[encoder.name]))
            except LabelError as e:
                problems.append(str(e))
        _raise(problems, "Invalid labels")
        return torch.stack(columns, dim=-1)

    @property
    def dropout_rates(self) -> list[float]:
        """Per label, its label dropout rate."""
        return [e.dropout for e in self.encoders]

    def augmentation(self) -> "LabelDropout | None":
        """Label dropout of training batches' encoded labels (None if no label
        has dropout)."""
        from plangen.data.augment import LabelDropout  # augment imports encoding

        if not any(self.dropout_rates):
            return None
        return LabelDropout(self.dropout_rates, [e.unknown_code for e in self.encoders])

    def joint_weights(self, encoded: Tensor) -> Tensor:
        """Per-person loss weights [N, 1] from the joint label combination."""
        keys = encoded.clone()
        quantiles = np.linspace(0, 1, CONTINUOUS_BINS + 1)[1:-1]
        for i, encoder in enumerate(self.encoders):
            if encoder.encoding == "continuous":
                column = encoded[:, i].contiguous()
                unknown = column.isnan()
                known = column[~unknown].numpy()
                edges = torch.tensor(
                    np.quantile(known, quantiles) if len(known) else []
                )
                binned = torch.bucketize(column, edges.to(column.dtype)).float()
                # unknown values are their own bin
                keys[:, i] = torch.where(unknown, -1.0, binned)
        if self.weight_labels is not None:
            keys = keys[:, [self.names.index(name) for name in self.weight_labels]]
        if self.joint_weighting == "tempered":
            return tempered_weight(keys, power=self.tempered_power)
        return joint_weight_library[self.joint_weighting](keys)

    def decode(self, data: Tensor) -> pd.DataFrame:
        """Decode labels [N, n_labels] back into attributes."""
        decoded = pd.DataFrame(
            {e.name: e.decode(data[:, i]) for i, e in enumerate(self.encoders)}
        )
        decoded.index.name = "pid"
        return decoded

    def state_dict(self) -> dict[str, Any]:
        """Plain-data state (JSON/weights_only safe) of a fitted encoder."""
        return {
            "labels": self.labels,
            "joint_weighting": self.joint_weighting,
            "tempered_power": self.tempered_power,
            # only when set, so earlier checkpoints' state still matches
            **({"weight_labels": self.weight_labels} if self.weight_labels else {}),
            "encoders": [e.state_dict() for e in self.encoders],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "TableEncoder":
        """Rebuild a fitted encoder from `state_dict()`."""
        encoder = cls(
            labels=state["labels"],
            joint_weighting=state["joint_weighting"],
            tempered_power=state["tempered_power"],
            weight_labels=state.get("weight_labels"),
        )
        encoder.encoders = [
            COLUMN_ENCODERS[s["type"]].from_state(s) for s in state["encoders"]
        ]
        return encoder


def _unknown_mask(data: pd.Series, unknown: list[Any] | None) -> np.ndarray:
    """Missing values, plus the `unknown` values."""
    mask = data.isna().to_numpy()
    if unknown:
        mask = mask | data.isin(unknown).to_numpy()
    return mask


def _check_unknown_fit(
    name: str,
    data: pd.Series,
    mask: np.ndarray,
    unknown: list[Any] | None,
    dropout: float = 0.0,
) -> None:
    if unknown is None:
        if mask.any():
            raise LabelError(_missing_message(name, int(mask.sum())))
        return
    count = int(mask.sum())
    if count == 0 and not dropout:
        logger.warning(
            f"label {name}: no unknown values in the training data, so its "
            "unknown embedding stays untrained"
        )
    else:
        logger.info(f"label {name}: {count:,} unknown values ({count / len(data):.1%})")


def _missing_message(name: str, count: int) -> str:
    return (
        f"'{name}': {count:,} missing values; fill or drop them, or set "
        f"'unknown: true' on the label to encode them as unknown"
    )


def _check_columns(data: pd.DataFrame, names: list[str]) -> None:
    missing = [name for name in names if name not in data.columns]
    if not missing:
        return
    hints = []
    for name in missing:
        close = get_close_matches(name, [str(c) for c in data.columns], n=1)
        if close:
            hints.append(f"'{name}' -> '{close[0]}'?")
    raise ValueError(
        f"Columns {missing} not found in attributes"
        + (f" (did you mean: {', '.join(hints)})" if hints else "")
        + f"; columns are {list(data.columns)}"
    )


def _raise(problems: list[str], title: str) -> None:
    if problems:
        raise ValueError(f"{title}:\n  - " + "\n  - ".join(problems))


def _show(values: Any, limit: int = 10) -> str:
    """A few of `values`, sorted, for messages."""
    values = sorted(map(repr, values))
    more = f" and {len(values) - limit} more" if len(values) > limit else ""
    return f"[{', '.join(values[:limit])}]{more}"


def _cast(values: pd.Series, dtype: Any) -> pd.Series:
    """Cast decoded values to the training dtype where they fit (unknown
    values may not, e.g. None in an integer column)."""
    try:
        return values.astype(dtype)
    except (TypeError, ValueError):
        return values


def _to_python(value: Any) -> Any:
    """Numpy scalars to Python scalars, for plain-data state."""
    return value.item() if hasattr(value, "item") else value
