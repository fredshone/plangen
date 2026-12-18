"""Plans: loading trips, the E1 encoding, both models (AR transformer and CVAE),
evaluation, and training -> sampling -> bundle end to end."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from plangen.bundle import export_bundle
from plangen.callbacks import EvalCallback
from plangen.cli import main
from plangen.config import LabelEncoderConfig, LoaderConfig, PlanEncoderConfig
from plangen.data.datamodule import PlanDataModule
from plangen.data.dataset import Batch
from plangen.data.loaders import (
    OUTPUT_TRIP_COLUMNS,
    SCHEDULE_COLUMNS,
    complete_plans,
    load_plans,
    plans_to_schedules,
    plans_to_trips,
    trips_to_plans,
)
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.encoding.plan import piecewise_edges
from plangen.evaluation import (
    CORRECTNESS,
    DOMAINS,
    by_type,
    compare,
    correctness,
    emd,
    inconsistent_vehicles,
    tours,
    valid,
)
from plangen.models.ar_rnn.module import ARRNN
from plangen.models.ar_transformer.module import ARTransformer
from plangen.models.cvae.module import CVAE
from plangen.models.masked_diffusion.module import MaskedDiffusion
from plangen.predictor import Predictor
from plangen.sample import generate

DATA_DIR = Path(__file__).parent / "data"
ACTS = ["work", "shop", "escort", "education"]
MODES = ["car", "walk", "bus"]
ZONES = ["urban", "rural", "unknown"]


def make_trips(pids: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Home-based tours: no trips, one tour or two, chained in time."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in pids:
        tours = int(rng.choice([0, 1, 2]))
        if not tours:
            continue
        acts = ["home"]
        for _ in range(tours):
            acts += [str(rng.choice(ACTS)), "home"]
        # home zones unknown (as in NTS), others drawn
        zones = ["unknown" if act == "home" else str(rng.choice(ZONES)) for act in acts]
        t = int(rng.integers(360, 600))
        for seq in range(len(acts) - 1):
            duration = int(rng.integers(1, 60))
            rows.append(
                {
                    "pid": pid,
                    "seq": seq,
                    "ozone": zones[seq],
                    "dzone": zones[seq + 1],
                    "oact": acts[seq],
                    "dact": acts[seq + 1],
                    "mode": str(rng.choice(MODES)),
                    "tst": t,
                    "tet": t + duration,
                    "distance": float(rng.choice([0.8, 1.6, 3.2, 8.0, 40.0])),
                }
            )
            t += duration + int(rng.integers(0, 240))
    return pd.DataFrame(rows)


@pytest.fixture
def attributes() -> pd.DataFrame:
    data = pd.read_csv(DATA_DIR / "attributes.csv")
    rng = np.random.default_rng(0)
    data["hh_zone"] = rng.choice(["urban", "rural"], len(data))
    return data


@pytest.fixture
def plans(attributes: pd.DataFrame) -> pd.DataFrame:
    trips = make_trips(attributes["pid"].to_numpy())
    return complete_plans(trips_to_plans(trips), attributes, home_zone="hh_zone")


# ------------------------------------------------------------------ loading


def test_trips_to_plans() -> None:
    trips = pd.DataFrame(
        {
            "pid": [7, 7],
            "seq": [0, 1],
            "oact": ["home", "work"],
            "dact": ["work", "home"],
            "ozone": ["urban", "rural"],
            "dzone": ["rural", "urban"],
            "mode": ["car", "bus"],
            "tst": [480, 1020],
            "tet": [500, 1070],
            "distance": [5.0, 6.0],
        }
    )
    plans = trips_to_plans(trips)
    assert plans["act"].tolist() == ["home", "work", "home"]
    assert plans["zone"].tolist() == ["urban", "rural", "urban"]
    assert plans["start"].tolist() == [0, 500, 1070]
    assert plans["end"].tolist() == [480, 1020, 1440]
    assert plans["mode"].tolist()[:2] == ["car", "bus"]
    assert pd.isna(plans["mode"].iloc[2])
    assert plans["trip_duration"].tolist()[:2] == [20, 50]
    assert plans["seq"].tolist() == [0, 1, 2]


def test_trips_that_do_not_chain_are_dropped() -> None:
    trips = make_trips(np.arange(20))
    broken = trips["pid"].iloc[0]
    trips.loc[trips["pid"] == broken, "oact"] = "shop"
    plans = trips_to_plans(trips)
    assert broken not in set(plans["pid"])
    assert plans["pid"].nunique() == trips["pid"].nunique() - 1


def test_load_plans_reads_trip_or_plan_tables(tmp_path: Path) -> None:
    trips = make_trips(np.arange(30))
    trips.to_csv(tmp_path / "trips.csv", index=False)
    plans = load_plans(tmp_path / "trips.csv")
    plans.to_parquet(tmp_path / "plans.parquet", index=False)
    pd.testing.assert_frame_equal(load_plans(tmp_path / "plans.parquet"), plans)


def test_complete_plans(attributes: pd.DataFrame) -> None:
    trips = make_trips(attributes["pid"].to_numpy())
    plans = complete_plans(trips_to_plans(trips), attributes, home_zone="hh_zone")
    assert set(plans["pid"]) == set(attributes["pid"])
    stay = plans.groupby("pid").size() == 1
    assert stay.sum() == len(attributes) - trips["pid"].nunique()
    homes = plans[plans["act"] == "home"].merge(attributes, on="pid")
    assert (homes["zone"] == homes["hh_zone"]).all()
    short = complete_plans(trips_to_plans(trips), attributes, max_length=3)
    assert short.groupby("pid").size().max() == 3
    assert (
        not complete_plans(trips_to_plans(trips), attributes, stay_home=False)["pid"]
        .isin(stay[stay].index)
        .any()
    )


# ------------------------------------------------------------------ encoding


def test_piecewise_edges() -> None:
    assert piecewise_edges([[1, 3], [5, 20]], 1, 1440) == [1, 2, 3, 8, 13, 18, 1441]
    assert piecewise_edges([[1, 30], [5, 1440]], 0, 1440)[-2:] == [1435, 1441]


def test_encode_decode_round_trip(plans: pd.DataFrame) -> None:
    encoder = PlanEncoder(max_length=8)
    tensors, weights = encoder.fit_and_encode(plans)
    assert encoder.vocabularies["zone"][:2] == ["<pad>", "unknown"]
    assert encoder.vocabularies["mode"][0] == "<none>"
    assert weights.shape == (plans["pid"].nunique(), 1)
    decoded = encoder.decode({k: v for k, v in tensors.items() if k != "mask"})
    expected = plans.reset_index(drop=True).copy()
    expected["pid"] = np.unique(expected["pid"], return_inverse=True)[1]
    for column in ["pid", "seq", "act", "zone", "start", "end"]:
        assert decoded[column].tolist() == expected[column].tolist(), column
    assert decoded["mode"].isna().tolist() == expected["mode"].isna().tolist()
    np.testing.assert_allclose(
        decoded["distance"].fillna(-1), expected["distance"].fillna(-1), rtol=1e-6
    )


def test_encoder_checks(plans: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="max_length"):
        PlanEncoder(max_length=2).fit_and_encode(plans)
    with pytest.raises(ValueError, match="not in the fixed vocabulary"):
        PlanEncoder(vocabularies={"act": ["home"]}).fit(plans)
    encoder = PlanEncoder(vocabularies={"mode": ["walk", "car", "bus", "rail"]})
    encoder.fit(plans)
    assert encoder.vocabularies["mode"] == ["<none>", "walk", "car", "bus", "rail"]
    restored = PlanEncoder.from_state(encoder.state_dict())
    assert restored.model_spec == encoder.model_spec


# ------------------------------------------------------------------ models

TRANSFORMER = {"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0}
# tiny variants of every model: (class, model config)
TINY: dict[str, tuple[type, dict[str, Any]]] = {
    "ar_transformer": (ARTransformer, TRANSFORMER),
    "ar_transformer_prefix": (ARTransformer, {**TRANSFORMER, "conditioning": "prefix"}),
    "ar_rnn": (ARRNN, {"hidden_size": 16, "layers": 1}),
    "ar_rnn_lstm": (
        ARRNN,
        {"hidden_size": 16, "cell": "lstm", "labels": "attention", "n_heads": 2},
    ),
    "cvae": (
        CVAE,
        {
            "hidden_size": 16,
            "latent_dim": 4,
            "n_heads": 2,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "input_dropout": 0.2,
        },
    ),
    "masked_diffusion": (
        MaskedDiffusion,
        {**TRANSFORMER, "sampling_steps": 8},
    ),
}


@pytest.mark.parametrize("variant", list(TINY))
@pytest.mark.parametrize("time_sampling", ["edge", "uniform"])
def test_model_trains_and_samples_valid_plans(
    variant: str, time_sampling: str, plans: pd.DataFrame, attributes
) -> None:
    model_class, config = TINY[variant]
    torch.manual_seed(0)
    encoder = PlanEncoder(max_length=6, time_sampling=time_sampling)
    tensors, _ = encoder.fit_and_encode(plans)
    labels = TableEncoder(["gender", "age", "employment"])
    encoded, _ = labels.fit_and_encode(attributes)
    model = model_class(encoder.model_spec, labels.embed_specs, config)
    idx = torch.arange(64)
    batch = Batch({k: v[idx] for k, v in tensors.items()}, torch.ones(64), encoded[idx])
    losses = model.loss(batch, train=True)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert all(
        p.grad is not None
        for n, p in model.sampler.named_parameters()
        if n.startswith("heads.")
    )

    synthetic = generate(
        model.sampler,
        encoder,
        labels,
        attributes.iloc[:200],
        generator=torch.Generator().manual_seed(1),
    )
    assert synthetic["pid"].nunique() == 200
    assert valid(synthetic).all()
    assert synthetic.groupby("pid").size().max() <= 6
    trips = synthetic[synthetic["mode"].notna()]
    assert (trips["trip_duration"] >= 1).all()
    # zones are generated as recorded: unknown away from home in the test data
    assert set(synthetic["zone"]) <= set(ZONES) | {"urban", "rural"}
    again = generate(
        model.sampler,
        encoder,
        labels,
        attributes.iloc[:200],
        generator=torch.Generator().manual_seed(1),
    )
    pd.testing.assert_frame_equal(synthetic, again)


def test_compare(plans: pd.DataFrame, attributes: pd.DataFrame) -> None:
    same = compare(plans, plans)
    rates = correctness(plans).mean()
    assert (same.drop(list(CORRECTNESS)) == 0).all()
    # correctness domains are the synthetic plans' own rates
    assert same[list(CORRECTNESS)].tolist() == rates.tolist()
    other = make_trips(attributes["pid"].to_numpy(), seed=1)
    different = compare(plans, complete_plans(trips_to_plans(other), attributes))
    assert different["trips"] > 0
    assert different["zones"] > 0
    assert different["invalid"] == 0
    split = compare(plans, plans, attributes, attributes, split_on=["gender"])
    assert (split.drop(list(CORRECTNESS)) == 0).all()
    # a group the synthetic people lack scores as missing, not an error
    lacking = attributes[attributes["gender"] != attributes["gender"].iloc[0]]
    lacking_plans = plans[plans["pid"].isin(lacking["pid"])]
    split = compare(plans, lacking_plans, attributes, lacking, split_on=["gender"])
    assert split["trips"] > 0
    # a column with one group is skipped rather than repeating the unsplit score
    single = attributes.assign(country="uk")
    unsplit = compare(plans, lacking_plans)
    assert compare(
        plans, lacking_plans, single, lacking.assign(country="uk"), ["country"]
    ).equals(unsplit)
    assert compare(
        plans,
        lacking_plans,
        single,
        lacking.assign(country="uk"),
        ["gender", "country"],
    ).equals(split)
    broken = plans.copy()
    broken.loc[broken.index[0], "end"] += 5
    assert compare(plans, broken)["invalid"] > 0


def test_reference_sample_and_baseline(
    tmp_path: Path, attributes: pd.DataFrame
) -> None:
    trips = make_trips(attributes["pid"].to_numpy())
    trips.to_parquet(tmp_path / "trips.parquet", index=False)
    attributes.to_csv(tmp_path / "attributes.csv", index=False)
    kwargs = dict(
        plans_path=tmp_path / "trips.parquet",
        attributes_path=tmp_path / "attributes.csv",
        labels=LabelEncoderConfig(labels=["gender", "age"]),
        plans=PlanEncoderConfig(max_length=8),
        loader=LoaderConfig(
            val_split=0.1,
            test_split=0.1,
            strata=["gender"],
            reference_strata=["gender", "hh_zone"],
        ),
        eval_size=60,
        cache_dir=tmp_path / "cache",
    )
    data = PlanDataModule(**kwargs)  # type: ignore[arg-type]
    eval_pids = set(data.eval_attributes["pid"])
    reference_pids = set(data.reference_attributes["pid"])
    train_pids = set(attributes["pid"].iloc[data.train_indices.numpy()])
    # as many training people as evaluation people, matched by stratum
    assert len(reference_pids) == len(eval_pids) == 60
    assert reference_pids <= train_pids and not reference_pids & eval_pids
    # matched on the reference strata, not the split strata
    for reference, target in [
        (data.reference_attributes, data.eval_attributes),
        (data.test_reference_attributes, data.test_attributes),
    ]:
        assert (
            reference.value_counts(["gender", "hh_zone"]).to_dict()
            == target.value_counts(["gender", "hh_zone"]).to_dict()
        )
    assert set(data.reference_plans["pid"]) == reference_pids
    # as many test people, apart from validation and training, with a matched
    # training reference of their own
    test_pids = set(data.test_attributes["pid"])
    assert len(test_pids) == 60
    assert set(data.test_plans["pid"]) == test_pids
    assert not test_pids & (eval_pids | train_pids)
    test_reference_pids = set(data.test_reference_attributes["pid"])
    assert len(test_reference_pids) == len(test_pids)
    assert test_reference_pids <= train_pids
    assert set(data.test_reference_plans["pid"]) == test_reference_pids
    # the cache keeps them
    cached = PlanDataModule(**kwargs)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(cached.reference_plans, data.reference_plans)
    pd.testing.assert_frame_equal(cached.test_plans, data.test_plans)

    callback = EvalCallback()
    baseline = callback._score(
        (data.eval_plans, data.eval_attributes),
        (data.reference_plans, data.reference_attributes),
        "baseline",
    )
    assert set(baseline) == {f"baseline/{d}" for d in DOMAINS} | {"baseline/score"}
    assert 0 < baseline["baseline/score"] < 1
    assert baseline["baseline/invalid"] == 0
    # by attribute too: the objective, and further from the target than the
    # population score at these sizes
    callback = EvalCallback(split_on=["gender", "hh_zone"])
    both = callback._score(
        (data.eval_plans, data.eval_attributes),
        (data.reference_plans, data.reference_attributes),
        "baseline",
        sliced=True,
    )
    assert set(both) == set(baseline) | {
        f"baseline_sliced/{d}" for d in [*DOMAINS, "score"]
    }
    assert both["baseline_sliced/score"] > both["baseline/score"]
    assert callback.objective_key == "eval_sliced/score"


def test_early_stopping_on_smoothed_score() -> None:
    callback = EvalCallback(patience=2, smoothing=0.5)
    # a lucky low draw moves the smoothed score only halfway
    assert callback.track(0.04) and callback.track(0.02)
    assert callback.smooth == pytest.approx(0.03)
    assert callback.track(0.025) and callback.track(0.02)
    assert callback.best_score == pytest.approx(0.02375)
    # stops after `patience` evaluations without improving
    assert not callback.track(0.05) and not callback.should_stop
    assert not callback.track(0.05) and callback.should_stop
    assert callback.best_score == pytest.approx(0.02375)
    # and resumes from its state
    resumed = EvalCallback(patience=2, smoothing=0.5)
    resumed.load_state_dict(callback.state_dict())
    assert resumed.should_stop and resumed.smooth == callback.smooth


def plan(pid: int, *steps: tuple) -> pd.DataFrame:
    """A plan from (act, zone, distance of the trip after it[, its mode])
    steps (by car unless given), an hour per activity and 10 minutes per trip,
    the last activity to midnight."""
    rows, t = [], 0
    for seq, (act, zone, distance, *mode) in enumerate(steps):
        last = seq == len(steps) - 1
        end = 1440 if last else t + 60
        rows.append(
            {
                "pid": pid,
                "seq": seq,
                "act": act,
                "zone": zone,
                "start": t,
                "end": end,
                "mode": None if last else (mode[0] if mode else "car"),
                "trip_duration": np.nan if last else 10.0,
                "distance": np.nan if last else distance,
            }
        )
        t = end + 10
    return pd.DataFrame(rows)


def test_vehicle_consistency() -> None:
    plans = pd.concat(
        [
            # driven out and back, or on through other stops
            plan(0, ("home", "u", 2), ("shop", "u", 2), ("home", "u", None)),
            plan(
                1,
                ("home", "u", 2),
                ("work", "u", 1),
                ("shop", "u", 2),
                ("home", "u", None),
            ),
            # car left at work while walking to lunch, then driven home
            plan(
                2,
                ("home", "u", 5),
                ("work", "u", 1, "walk"),
                ("shop", "u", 1, "walk"),
                ("work", "u", 5),
                ("home", "u", None),
            ),
            # (ii) driven to work, back by bus: the car is not home
            plan(3, ("home", "u", 5), ("work", "u", 5, "bus"), ("home", "u", None)),
            # (i) bus to work, driven home: no car at work
            plan(4, ("home", "u", 5, "bus"), ("work", "u", 5), ("home", "u", None)),
            # (i) walked on from where the car was left, then driven
            plan(
                5,
                ("home", "u", 5),
                ("work", "u", 1, "walk"),
                ("shop", "u", 5),
                ("home", "u", None),
            ),
            # work in another zone is another place
            plan(
                6,
                ("home", "u", 5),
                ("work", "u", 1, "walk"),
                ("work", "r", 5),
                ("home", "u", None),
            ),
            # vans and motorbikes are private too; bikes and the rest are not
            plan(
                7, ("home", "u", 5, "van"), ("work", "u", 5, "bus"), ("home", "u", None)
            ),
            plan(8, ("home", "u", 5, "bike"), ("work", "u", 5), ("home", "u", None)),
            plan(
                9,
                ("home", "u", 5, "bike"),
                ("work", "u", 5, "bike"),
                ("home", "u", None),
            ),
            # a car left out, then another taken from home: the first tour fails
            plan(
                10,
                ("home", "u", 5),
                ("shop", "u", 5, "walk"),
                ("home", "u", 5),
                ("work", "u", 5),
                ("home", "u", None),
            ),
            # never back home: a car left out is not checked
            plan(11, ("home", "u", 5), ("work", "u", None)),
            plan(12, ("home", "u", None)),
        ],
        ignore_index=True,
    )
    bad = inconsistent_vehicles(plans)
    assert bad[bad].index.tolist() == [3, 4, 5, 6, 7, 8, 10]
    assert correctness(plans)["vehicle"].equals(bad.rename("vehicle"))
    assert inconsistent_vehicles(plans.iloc[:0]).empty


def test_correctness_rules() -> None:
    plans = pd.concat(
        [
            plan(0, ("home", "u", 2.0), ("shop", "u", 2.1), ("home", "u", None)),
            plan(1, ("home", "u", 2.0), ("shop", "u", 5.0), ("home", "u", None)),
            # a triangle closes; a leg longer than the others together does not
            plan(
                2,
                ("home", "u", 5),
                ("work", "u", 3),
                ("shop", "u", 4),
                ("home", "u", None),
            ),
            plan(
                3,
                ("home", "u", 10),
                ("work", "u", 3),
                ("shop", "u", 4),
                ("home", "u", None),
            ),
            # back to work (same zone): the work-shop-work tour must close
            plan(
                4,
                ("home", "u", 5),
                ("work", "u", 1),
                ("shop", "u", 9),
                ("work", "u", 5),
                ("home", "u", None),
            ),
            # work in another zone is another facility
            plan(
                5,
                ("home", "u", 5),
                ("work", "u", 5),
                ("home", "u", 9),
                ("work", "r", 9),
                ("home", "u", None),
            ),
            plan(
                6,
                ("home", "u", 1),
                ("work", "u", 1),
                ("work", "u", 1),
                ("home", "u", None),
            ),
            plan(7, ("shop", "u", 1), ("home", "u", None)),
        ],
        ignore_index=True,
    )
    flags = correctness(plans)
    assert flags["spatial"].tolist() == [
        False,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
    ]
    assert flags["consecutive"].tolist() == [False] * 6 + [True, False]
    assert flags["not_home_based"].tolist() == [False] * 7 + [True]
    assert not flags["invalid"].any()
    # all by car: only the plan starting away from home has no car to drive
    assert flags["vehicle"].tolist() == [False] * 7 + [True]
    # tours: one per return to a facility, single-trip loops left out
    found = tours(plans)
    assert found.groupby("pid").size().to_dict() == {
        0: 1,
        1: 1,
        2: 1,
        3: 1,
        4: 2,
        5: 2,
        6: 1,
    }


def test_output_tables(plans: pd.DataFrame) -> None:
    trips = plans_to_trips(plans)
    assert list(trips.columns) == OUTPUT_TRIP_COLUMNS
    moving = plans[plans["pid"].isin(trips["pid"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        trips_to_plans(trips), moving, check_dtype=False, check_like=True
    )
    schedules = plans_to_schedules(plans)
    assert list(schedules.columns) == SCHEDULE_COLUMNS
    # activities (with their inbound trips) tile the day
    groups = schedules.groupby("pid")
    assert (groups["start"].first() == 0).all() and (groups["end"].last() == 1440).all()
    assert (schedules["start"].shift(-1) == schedules["end"])[
        schedules["pid"].eq(schedules["pid"].shift(-1))
    ].all()
    inbound = trips.set_index(["pid", "seq"])
    second = schedules[schedules["seq"] == 1].set_index("pid")
    first_trips = inbound.xs(0, level="seq")
    assert (second["start"] == first_trips.loc[second.index, "tst"]).all()


def test_emd() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    assert emd(x, x) == 0
    assert emd(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == pytest.approx(2)
    assert emd(x, x + 0.5) == pytest.approx(0.5)
    assert emd(x, x[::-1]) == 0  # order does not matter
    assert emd(x, np.array([])) == np.inf


def test_by_type_scales_by_target_spread() -> None:
    target = pd.DataFrame({"mode": ["car"] * 4 + ["walk"] * 4, "v": [1.0, 3.0] * 4})
    synthetic = target.assign(v=target["v"] + 1)  # shifted by one std
    values = lambda d: d["v"]  # noqa: E731
    assert by_type(target, target, "mode", values) == 0
    assert by_type(target, synthetic, "mode", values) == pytest.approx(1)
    # units do not matter
    scaled = by_type(
        target.assign(v=target["v"] * 60),
        synthetic.assign(v=synthetic["v"] * 60),
        "mode",
        values,
    )
    assert scaled == pytest.approx(1)
    # a type the synthetic plans lack scores 1
    assert by_type(
        target, synthetic[synthetic["mode"] == "car"], "mode", values
    ) == pytest.approx(1)


# ------------------------------------------------------------------ end to end


@pytest.mark.parametrize(
    "class_path",
    [
        "ar_transformer.module.ARTransformer",
        "ar_rnn.module.ARRNN",
        "cvae.module.CVAE",
        "masked_diffusion.module.MaskedDiffusion",
    ],
)
def test_train_sample_export(
    class_path: str, tmp_path: Path, attributes: pd.DataFrame
) -> None:
    trips = make_trips(attributes["pid"].to_numpy())
    trips.to_parquet(tmp_path / "trips.parquet", index=False)
    attributes.to_csv(tmp_path / "attributes.csv", index=False)
    model = TINY[class_path.split(".")[0]][1]
    model_args = [f"--model.init_args.model.{k}={v}" for k, v in model.items()]
    main(
        [
            "train",
            f"--model.class_path=plangen.models.{class_path}",
            *model_args,
            f"--data.plans_path={tmp_path / 'trips.parquet'}",
            f"--data.attributes_path={tmp_path / 'attributes.csv'}",
            "--data.labels.labels=[gender, age, employment]",
            "--data.people.home_zone=hh_zone",
            "--data.plans.max_length=8",
            "--data.loader.train_batch_size=64",
            "--data.loader.val_split=0.1",
            "--data.loader.strata=[]",
            "--data.eval_size=50",
            "--eval.split_on=[gender]",
            "--trainer.max_steps=3",
            "--trainer.accelerator=cpu",
            "--trainer.logger=false",
            f"--trainer.default_root_dir={tmp_path}",
            "--trainer.enable_progress_bar=false",
            f"--checkpoint.dirpath={tmp_path / 'ckpt'}",
        ]
    )
    ckpt = tmp_path / "ckpt" / "last.ckpt"
    assert ckpt.exists()
    main(
        [
            "sample",
            str(ckpt),
            str(tmp_path / "attributes.csv"),
            str(tmp_path / "out"),
        ]
    )
    schedules = pd.read_parquet(tmp_path / "out" / "activity_schedules.parquet")
    trips = pd.read_parquet(tmp_path / "out" / "trips.parquet")
    assert set(schedules["pid"]) == set(attributes["pid"])
    assert set(trips["pid"]) <= set(attributes["pid"])
    sampled = complete_plans(trips_to_plans(trips), attributes)
    assert valid(sampled).all()

    observed = complete_plans(
        trips_to_plans(make_trips(attributes["pid"].to_numpy())), attributes
    )
    observed.to_csv(tmp_path / "observed.csv", index=False)
    held_out, train = attributes.iloc[:100], attributes.iloc[100:200]
    held_out.to_csv(tmp_path / "held_out.csv", index=False)
    train.to_csv(tmp_path / "train.csv", index=False)
    main(
        [
            "eval",
            str(ckpt),
            str(tmp_path / "observed.csv"),
            str(tmp_path / "held_out.csv"),
            "--train",
            str(tmp_path / "observed.csv"),
            str(tmp_path / "train.csv"),
            "--repeat=2",
            f"--out={tmp_path / 'report'}",
            "--format=csv",
        ]
    )
    summary = pd.read_csv(tmp_path / "report" / "summary.csv", index_col="domain")
    assert list(summary.columns) == ["held_out", "train", "baseline"]
    assert set(summary.index) == {*DOMAINS, "score"}
    people = pd.read_csv(tmp_path / "report" / "held_out" / "attributes.csv")
    assert len(people) == 200 and set(people["source_pid"]) == set(held_out["pid"])
    schedules = pd.read_csv(tmp_path / "report" / "train" / "activity_schedules.csv")
    assert schedules["pid"].nunique() == 200

    # the recursive hot-deck baseline, scored the same way, also by attribute
    main(
        [
            "eval",
            "rhdm",
            str(tmp_path / "observed.csv"),
            str(tmp_path / "held_out.csv"),
            "--train",
            str(tmp_path / "observed.csv"),
            str(tmp_path / "train.csv"),
            "--split-on",
            "gender",
            "employment",
            "--min-donors=3",
            f"--out={tmp_path / 'rhdm'}",
            "--format=csv",
        ]
    )
    for name in ("summary", "summary_sliced"):
        table = pd.read_csv(tmp_path / "rhdm" / f"{name}.csv", index_col="domain")
        assert list(table.columns) == ["held_out", "train", "baseline"]
        assert table.loc["invalid"].eq(0).all()
    copied = pd.read_csv(tmp_path / "rhdm" / "held_out" / "activity_schedules.csv")
    assert copied["pid"].nunique() == 100
    main(
        [
            "rank-attributes",
            str(tmp_path / "observed.csv"),
            str(tmp_path / "train.csv"),
            "gender",
            "employment",
        ]
    )

    bundle = export_bundle(ckpt, tmp_path / "bundle")
    predictor = Predictor.load(bundle)
    assert predictor.vocabularies["act"] == sorted(["home", *ACTS])
    out = predictor.sample({"gender": "F", "age": 30, "employment": "FTW"}, n=5, seed=0)
    assert out["row"].eq(0).all() and out["pid"].nunique() == 5
