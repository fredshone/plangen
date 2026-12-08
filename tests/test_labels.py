"""Label config, label encoding (categorical, ordinal, continuous, unknown) and
the label embeddings. Carried over from actgen."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from plangen.config import LabelEncoderConfig, LabelSpec, parse_labels
from plangen.data.augment import LabelDropout
from plangen.encoding import TableEncoder
from plangen.models.labels import LabelAttention, LabelEncoder

# ------------------------------------------------------------------ config


def test_label_config_forms() -> None:
    names = parse_labels(["sex", "age"])
    assert names == [LabelSpec("sex"), LabelSpec("age")]
    mapping = parse_labels(
        {
            "sex": None,
            "age": "numeric",
            "income": {"type": "ordinal", "order": ["lo", "hi"], "unknown": -9},
        }
    )
    assert [s.type for s in mapping] == ["auto", "continuous", "ordinal"]
    assert mapping[2].order == ("lo", "hi")
    assert mapping[2].unknown_values == [-9]
    mixed = parse_labels(["sex", {"name": "age", "type": "numeric", "unknown": True}])
    assert mixed[1] == LabelSpec("age", type="continuous", unknown=True)
    assert mixed[1].unknown_values == []
    assert mixed[0].unknown_values is None


def test_label_config_reports_every_problem() -> None:
    with pytest.raises(ValueError) as error:
        parse_labels(
            {
                "sex": "categoric",
                "age": {"type": "numeric", "ordr": [1, 2]},
                "income": {"type": "categorical", "log": True},
                "dist": {"min": 5, "max": 1},
                "hh": {"order": ["a", "b"], "unknown": ["a"]},
            }
        )
    message = str(error.value)
    assert "unknown type 'categoric' (did you mean 'categorical'?)" in message
    assert "unknown option 'ordr' (did you mean 'order'?)" in message
    assert "['log'] only apply to continuous labels" in message
    assert "min (5) must be below max (1)" in message
    assert "both in 'order' and 'unknown'" in message
    with pytest.raises(ValueError, match="listed more than once"):
        parse_labels(["sex", {"name": "sex"}])
    with pytest.raises(ValueError, match="no labels"):
        parse_labels([])


def test_bad_label_config_fails_on_construction() -> None:
    with pytest.raises(ValueError, match="unknown option"):
        LabelEncoderConfig(labels={"age": {"scale": "log"}})


# ------------------------------------------------------------------ data encoding


def people() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": range(8),
            "sex": ["F", "M", None, "F", "M", "unknown", "F", "M"],
            "age": [20, 35, np.nan, 80, 50, -9, 64, 5],
            "cars": [0, 1, 2, 3, 1, 0, 2, 1],
            "income": ["lo", "mid", "hi", "lo", "refused", "mid", "hi", "lo"],
        }
    )


LABELS = {
    "sex": {"unknown": ["unknown"]},
    "age": {"unknown": [-9]},
    "cars": "ordinal",
    "income": {"type": "ordinal", "order": ["lo", "mid", "hi"], "unknown": "refused"},
}


def test_mixed_label_encoding() -> None:
    encoder = TableEncoder(LABELS)
    encoded, weights = encoder.fit_and_encode(people())
    assert encoder.sizes == [3, 1, 4, 4]
    assert encoder.embed_specs == [
        {"type": "categorical", "size": 3, "unknown": True},
        {"type": "continuous", "size": 1, "unknown": True},
        {"type": "ordinal", "size": 4, "unknown": False},
        {"type": "ordinal", "size": 4, "unknown": True},
    ]
    sex, age, cars, income = encoded.T
    # missing and listed values are the unknown (last) token
    assert sex.tolist() == [0, 1, 2, 0, 1, 2, 0, 1]
    # min-max over known values only; unknown is NaN
    assert age[[0, 3, 7]].tolist() == pytest.approx([-0.6, 1.0, -1.0])
    assert age[[2, 5]].isnan().all()
    assert cars.tolist() == [0, 1, 2, 3, 1, 0, 2, 1]
    assert income.tolist() == [0, 1, 2, 0, 3, 1, 2, 0]
    assert torch.isfinite(weights).all()

    decoded = encoder.decode(encoded)
    assert decoded["sex"].tolist() == [
        "F",
        "M",
        "unknown",
        "F",
        "M",
        "unknown",
        "F",
        "M",
    ]
    assert decoded["income"][4] == "refused"
    assert decoded["age"].tolist() == pytest.approx([20, 35, -9, 80, 50, -9, 64, 5])


def test_unknown_values_at_inference() -> None:
    encoder = TableEncoder(LABELS)
    encoder.fit_and_encode(people())
    new = pd.DataFrame(
        {"sex": [None], "age": [None], "cars": [3], "income": [None]}
    ).astype({"age": float})
    sex, age, cars, income = encoder.encode(new)[0]
    assert (sex, cars, income) == (2, 3, 3)
    assert age.isnan()


def test_label_errors_are_collected_and_explained() -> None:
    attributes = people()
    attributes.loc[0, "cars"] = None
    with pytest.raises(ValueError) as error:
        TableEncoder(
            {"sex": None, "age": None, "cars": None, "income": "ordinal"}
        ).fit_and_encode(attributes)
    message = str(error.value)
    assert "'sex': 1 missing values" in message
    assert "set 'unknown: true'" in message
    assert "'age': 1 missing values" in message
    assert "'cars': 1 missing values" in message
    assert "'income': ordinal labels of non-numeric values need an 'order'" in message

    encoder = TableEncoder(LABELS)
    encoder.fit_and_encode(people())
    bad = people().assign(sex="X", income="huge", age="old")
    with pytest.raises(ValueError) as error:
        encoder.encode(bad)
    message = str(error.value)
    assert "'sex': unknown categories ['X']" in message
    assert "'income': unknown categories ['huge']" in message
    assert "'age': expected numbers, got ['old']" in message
    assert len(encoder.validate(bad)) == 3
    assert encoder.validate(people()) == []


def test_order_and_type_errors() -> None:
    with pytest.raises(ValueError, match=r"values \['refused'\] are not in its order"):
        TableEncoder(
            {"income": {"type": "ordinal", "order": ["lo", "mid", "hi"]}}
        ).fit_and_encode(people())
    with pytest.raises(ValueError, match=r"'sex': expected numbers"):
        TableEncoder({"sex": "numeric"}).fit_and_encode(people().fillna("F"))
    flags = pd.DataFrame({"car": [True, False, True]})
    with pytest.raises(ValueError, match="got booleans"):
        TableEncoder({"car": "numeric"}).fit_and_encode(flags)
    with pytest.raises(ValueError, match="has no range"):
        TableEncoder({"n": "numeric"}).fit_and_encode(pd.DataFrame({"n": [3, 3]}))
    with pytest.raises(
        ValueError, match=r"not found.*did you mean: 'incme' -> 'income'"
    ):
        TableEncoder(["incme"]).fit_and_encode(people())


def test_type_inference() -> None:
    attributes = pd.DataFrame(
        {
            "age": [20, 30, 40],
            "flag": [True, False, True],
            "const": [1, 1, 1],
            "band": pd.Categorical(["b", "a", "c"], ["c", "b", "a"], ordered=True),
            "city": ["x", "y", "x"],
            "dist": [1.0, 2.0, 3.0],
        }
    )
    encoder = TableEncoder({**{c: None for c in attributes}, "dist": {"log": True}})
    encoded, _ = encoder.fit_and_encode(attributes)
    kinds = [s["type"] for s in encoder.embed_specs]
    assert kinds == [
        "continuous",
        "categorical",
        "categorical",
        "ordinal",
        "categorical",
        "continuous",
    ]
    # ordered categorical: its own order (c < b < a)
    assert encoded[:, 3].tolist() == [1, 2, 0]
    logged = np.log1p([1.0, 2.0, 3.0])
    scaled = 2 * (logged - logged[0]) / (logged[2] - logged[0]) - 1
    assert encoded[:, 5].tolist() == pytest.approx(scaled)


def test_fixed_range_and_log() -> None:
    data = pd.DataFrame({"dist": [0.0, 10.0, 100.0]})
    encoder = TableEncoder({"dist": {"min": 0, "max": 200}})
    encoded, _ = encoder.fit_and_encode(data)
    assert encoded[:, 0].tolist() == pytest.approx([-1, -0.9, 0])
    logged = TableEncoder({"dist": {"type": "numeric", "log": True}})
    encoded, _ = logged.fit_and_encode(data)
    assert encoded[:, 0].tolist()[::2] == pytest.approx([-1, 1])
    decoded = logged.decode(encoded)["dist"]
    assert decoded.tolist() == pytest.approx([0, 10, 100], rel=1e-5)
    with pytest.raises(ValueError, match="log scaling needs values >= 0"):
        logged.encode(pd.DataFrame({"dist": [-1.0]}))


def test_state_round_trip_and_legacy_state() -> None:
    encoder = TableEncoder(LABELS)
    encoded, weights = encoder.fit_and_encode(people())
    state = json.loads(json.dumps(encoder.state_dict()))
    restored = TableEncoder.from_state(state)
    assert restored.embed_specs == encoder.embed_specs
    assert restored.schema == encoder.schema
    torch.testing.assert_close(restored.encode(people()), encoded, equal_nan=True)
    torch.testing.assert_close(restored.joint_weights(encoded), weights)

    # labels without the new options keep the state they had before them
    plain = TableEncoder(["cars", "income"])
    plain.fit_and_encode(people().assign(cars=people().cars + 0.5))
    assert plain.state_dict()["encoders"] == [
        {
            "type": "continuous",
            "name": "cars",
            "dtype": "float64",
            "min": 0.5,
            "max": 3.5,
        },
        {
            "type": "categorical",
            "name": "income",
            "dtype": plain.state_dict()["encoders"][1]["dtype"],
            "categories": ["hi", "lo", "mid", "refused"],
        },
    ]


def test_joint_weights_bin_unknown_separately() -> None:
    attributes = pd.DataFrame({"age": [10.0, 10.0, 90.0, 90.0, np.nan, np.nan]})
    encoder = TableEncoder({"age": {"unknown": True}}, joint_weighting="inverse")
    _, weights = encoder.fit_and_encode(attributes)
    # three groups of two: equal weights
    torch.testing.assert_close(weights, torch.ones(6, 1))


# ------------------------------------------------------------------ network


SPECS = [
    {"type": "categorical", "size": 3, "unknown": True},
    {"type": "continuous", "size": 1, "unknown": True},
    {"type": "ordinal", "size": 4, "unknown": False},
    {"type": "continuous", "size": 1, "unknown": False},
    {"type": "ordinal", "size": 4, "unknown": True},
]


def random_labels(n: int) -> torch.Tensor:
    torch.manual_seed(1)
    labels = torch.stack(
        [
            torch.randint(0, 3, (n,)).float(),
            torch.rand(n) * 2 - 1,
            torch.randint(0, 4, (n,)).float(),
            torch.rand(n) * 2 - 1,
            torch.randint(0, 4, (n,)).float(),
        ],
        dim=1,
    )
    labels[::3, 1] = float("nan")
    return labels


def looped(encoder: LabelEncoder, labels: torch.Tensor) -> torch.Tensor:
    """Reference: embed one label at a time."""
    table = encoder.token_table()
    out = encoder.bias.expand(len(labels), -1)
    offset = numeric = unknown = 0
    for i, spec in enumerate(encoder.specs):
        if spec["type"] == "continuous":
            value = labels[:, i : i + 1]
            out = out + value.nan_to_num(0) * encoder.numeric_weight[numeric]
            if spec["unknown"]:
                out = out + value.isnan() * encoder.unknown_weight[unknown]
                unknown += 1
            numeric += 1
        else:
            out = out + table[offset + labels[:, i].long()]
            offset += spec["size"]
    return out


def test_label_embedding_matches_per_label_loop() -> None:
    torch.manual_seed(0)
    encoder = LabelEncoder(SPECS, hidden_size=8)
    labels = random_labels(64)
    embedded = encoder(labels)
    torch.testing.assert_close(embedded, looped(encoder, labels))
    # unknown (NaN) continuous values: finite outputs and gradients
    embedded.sum().backward()
    assert torch.isfinite(embedded).all()
    grads = [p.grad for p in encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert encoder.unknown_weight.grad is not None
    assert encoder.unknown_weight.grad.abs().sum() > 0


@pytest.mark.parametrize("numeric", ["mlp", "periodic"])
def test_nonlinear_numeric_embeddings_are_summed(numeric: str) -> None:
    torch.manual_seed(0)
    encoder = LabelEncoder(SPECS, hidden_size=8, numeric=numeric, numeric_hidden=4)
    assert not hasattr(encoder, "numeric_weight")
    labels = random_labels(64)
    embedded = encoder(labels)
    # the summing encoder's continuous part is the sum of the per-label tokens
    tokens = labels[:, encoder.token_columns].long() + encoder.token_offsets
    values = labels[:, encoder.numeric_columns]
    expected = (
        encoder.bias
        + encoder.token_table()[tokens].sum(1)
        + encoder.numeric_tokens(values).sum(1)
    )
    torch.testing.assert_close(embedded, expected)
    embedded.sum().backward()
    assert torch.isfinite(embedded).all()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters())  # type: ignore[arg-type]
    # an unknown value's token is its unknown vector alone
    unknown = values[:, 0].isnan()
    assert unknown.any()
    torch.testing.assert_close(
        encoder.numeric_tokens(values)[unknown, 0],
        encoder.unknown_weight[0].expand(int(unknown.sum()), -1),
    )


def test_label_attention_mixes_labels() -> None:
    torch.manual_seed(0)
    attention = LabelAttention(SPECS, hidden_size=8, size=16, layers=2, heads=2)
    labels = random_labels(16)
    out = attention(labels)
    assert out.shape == (16, 8)
    assert torch.isfinite(out).all()
    out.sum().backward()
    # every label changes the pooled output
    for i in range(len(SPECS)):
        other = labels.clone()
        other[:, i] = labels[:, i].flip(0)
        assert not torch.allclose(attention(other), attention(labels))


def test_ordinal_levels_are_cumulative() -> None:
    encoder = LabelEncoder(SPECS, hidden_size=8)
    table, weight = encoder.token_table(), encoder.token_weight
    # label 2: levels at rows 3..6; label 4: levels at rows 7..9, unknown at 10
    for start, levels in ((3, 4), (7, 3)):
        for k in range(levels):
            torch.testing.assert_close(
                table[start + k], weight[start : start + k + 1].sum(0)
            )
    torch.testing.assert_close(table[10], weight[10])  # unknown: not chained
    torch.testing.assert_close(table[:3], weight[:3])  # categorical


# ------------------------------------------------------------------ label dropout


def test_label_dropout_config() -> None:
    assert parse_labels({"age": {"dropout": 0.2}})[0].dropout == 0.2
    with pytest.raises(ValueError, match=r"dropout must be in \[0, 1\)"):
        parse_labels({"age": {"dropout": 1.5}})
    with pytest.raises(ValueError, match=r"labels.dropout must be in \[0, 1\)"):
        LabelEncoderConfig(labels=["age"], dropout=-0.1)


def test_label_dropout_turns_on_unknown(caplog: pytest.LogCaptureFixture) -> None:
    attributes = pd.DataFrame(
        {
            "sex": ["F", "M", "unknown", "F"],
            "age": [20.0, 35.0, 50.0, 80.0],
            "cars": [0, 1, 2, 1],
            "day": ["mon", "tue", "mon", "sun"],
        }
    )
    encoder = TableEncoder(
        {"sex": None, "age": None, "cars": "ordinal", "day": {"dropout": 0}},
        dropout=0.1,
    )
    with caplog.at_level("WARNING"):
        encoded, _ = encoder.fit_and_encode(attributes)
    # trained by the augmentation, so no "untrained unknown" warning
    assert "untrained" not in caplog.text
    assert encoder.dropout_rates == [0.1, 0.1, 0.1, 0.0]
    # the literal "unknown" category is the unknown token
    assert encoder.schema["sex"] == {
        "type": "categorical",
        "categories": ["F", "M"],
        "unknown": ["unknown"],
    }
    assert encoded[2, 0] == 2
    assert encoder.schema["age"]["unknown"] == []  # NaN
    assert encoder.schema["cars"]["unknown"] == ["unknown"]
    assert "unknown" not in encoder.schema["day"]  # no dropout: no unknown

    restored = TableEncoder.from_state(json.loads(json.dumps(encoder.state_dict())))
    assert restored.dropout_rates == encoder.dropout_rates
    dropout = restored.augmentation()
    assert isinstance(dropout, LabelDropout)
    assert dropout.unknown[:3].tolist()[0] == 2  # sex's unknown token
    assert dropout.unknown[1].isnan()  # age
    assert dropout.unknown[2] == 3  # cars: levels 0, 1, 2, then unknown
    assert TableEncoder(["sex"]).augmentation() is None


def test_label_dropout_cannot_have_unknown_in_order() -> None:
    attributes = pd.DataFrame({"band": ["lo", "hi", "unknown"]})
    with pytest.raises(ValueError, match="cannot be in 'order'"):
        TableEncoder(
            {"band": {"type": "ordinal", "order": ["lo", "hi", "unknown"]}},
            dropout=0.1,
        ).fit_and_encode(attributes)


def test_label_dropout_augmentation() -> None:
    torch.manual_seed(0)
    labels = torch.tensor([[1.0, 0.5, 2.0]]).repeat(20000, 1)
    original = labels.clone()
    dropped = LabelDropout([0.2, 0.5, 0.0], [3.0, float("nan"), 4.0])(labels)
    assert torch.equal(labels, original)  # input unchanged
    sex, age, cars = dropped.T
    assert set(sex.tolist()) == {1.0, 3.0}
    assert (sex == 3).float().mean().item() == pytest.approx(0.2, abs=0.02)
    assert age.isnan().float().mean().item() == pytest.approx(0.5, abs=0.02)
    assert torch.equal(age[~age.isnan()], torch.full_like(age, 0.5)[~age.isnan()])
    assert torch.equal(cars, original[:, 2])  # rate 0: never dropped
