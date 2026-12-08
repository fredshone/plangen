"""The plan-agnostic plumbing: batching, alignment, losses, LR schedule, and a
template model round-tripping through checkpoints, bundles and the API."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from plangen.bundle import DATAMODULE_KEY, export_bundle, load_bundle
from plangen.cli import main
from plangen.data.dataset import PlanDataset, TensorBatches
from plangen.data.loaders import align_people
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.models.base import lr_factor
from plangen.models.losses import gaussian_kl, person_mean
from plangen.models.sampler import CHECKPOINT_KEY
from plangen.models.template.network import TemplateNet
from plangen.predictor import Predictor
from plangen.serve import create_app

DATA_DIR = Path(__file__).parent / "data"

# ------------------------------------------------------------------ batching


def dataset(n: int = 10) -> PlanDataset:
    return PlanDataset(
        plan={
            "acts": torch.arange(n).unsqueeze(1).repeat(1, 4),
            "durations": torch.rand(n, 4),
        },
        weights=torch.linspace(0.1, 1.9, n),
        labels=torch.arange(n, dtype=torch.float32).unsqueeze(1),
    )


def test_batches_slice_every_plan_tensor_together() -> None:
    data = dataset()
    batches = list(TensorBatches(data, torch.arange(10), batch_size=4, shuffle=True))
    assert [len(b.labels) for b in batches] == [4, 4, 2]
    for batch in batches:
        rows = batch.labels[:, 0].long()
        assert torch.equal(batch.plan["acts"][:, 0], rows)
        assert torch.equal(batch.plan["durations"], data.plan["durations"][rows])
        assert torch.equal(batch.weights, data.weights[rows])


def test_weighted_batches_have_unit_weights_and_augment() -> None:
    data = dataset()
    data.augment = lambda plan: {**plan, "durations": plan["durations"] * 0}
    batches = TensorBatches(
        data, torch.arange(10), batch_size=5, weighted=True, augment=True
    )
    for batch in batches:
        assert torch.equal(batch.weights, torch.ones(5))
        assert not batch.plan["durations"].any()


def test_dataset_lengths_must_agree() -> None:
    with pytest.raises(ValueError, match="differ in length"):
        PlanDataset({"acts": torch.zeros(3, 2)}, torch.ones(4), torch.zeros(4, 1))


def test_align_people() -> None:
    plans = pd.DataFrame({"pid": [3, 3, 1, 7], "act": ["h", "w", "h", "h"]})
    attributes = pd.DataFrame({"pid": [9, 3, 1], "age": [1, 2, 3]})
    plans, attributes = align_people(plans, attributes)
    assert attributes.pid.tolist() == [1, 3]
    assert set(plans.pid) == {1, 3}


# ------------------------------------------------------------------ training


def test_losses() -> None:
    mu, log_var = torch.randn(4, 3), torch.randn(4, 3)
    torch.testing.assert_close(gaussian_kl(mu, log_var, mu, log_var), torch.zeros(4))
    with pytest.raises(ValueError, match="shapes differ"):
        person_mean(torch.ones(4), torch.ones(4, 1))


def test_lr_schedule() -> None:
    factor = lr_factor("cosine", total_steps=110, warmup_steps=10, min_ratio=0.01)
    assert factor(0) == pytest.approx(0.1)
    assert factor(10) == pytest.approx(1.0)
    assert factor(110) == pytest.approx(0.01)


# ------------------------------------------------------------------ inference


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A bundle of an untrained template model, from a hand-built checkpoint."""
    attributes = pd.read_csv(DATA_DIR / "attributes.csv")
    labels = TableEncoder(["gender", "age", "employment"])
    labels.fit_and_encode(attributes)
    plans = PlanEncoder()
    plans.vocabularies = {"act": ["<eos>", "home", "work"], "mode": ["<eos>", "car"]}
    net = TemplateNet(plans.model_spec, labels.embed_specs, hidden_size=8)
    checkpoint = {
        CHECKPOINT_KEY: {"model": "template", "kwargs": net.kwargs, "prefix": "net."},
        "state_dict": {f"net.{k}": v for k, v in net.state_dict().items()},
        DATAMODULE_KEY: {
            "plan_encoder": plans.state_dict(),
            "label_encoder": labels.state_dict(),
        },
    }
    torch.save(checkpoint, tmp_path / "model.ckpt")
    return export_bundle(tmp_path / "model.ckpt", tmp_path / "bundle")


def test_bundle_round_trip(bundle: Path) -> None:
    sampler, plans, labels, metadata = load_bundle(bundle)
    assert isinstance(sampler, TemplateNet)
    assert plans.model_spec["vocab_sizes"] == {"act": 3, "mode": 2}
    assert labels.names == ["gender", "age", "employment"]
    assert metadata["model"] == "template"


def test_api_schema(bundle: Path) -> None:
    client = TestClient(create_app(str(bundle)))
    assert client.get("/health").json() == {"status": "ok"}
    schema = client.get("/schema").json()
    assert schema["plan"] == {"act": ["home", "work"], "mode": ["car"]}
    assert client.get("/version").json()["bundle"]["plangen_version"] == "0.1.0"
    assert Predictor.load(bundle).version == "0.1.0"
    assert set(schema["labels"]) == {"gender", "age", "employment"}
    assert Predictor.load(bundle).vocabularies == schema["plan"]


# ------------------------------------------------------------------ stubs


def test_template_does_not_sample(bundle: Path) -> None:
    with pytest.raises(NotImplementedError):
        Predictor.load(bundle).sample({"gender": "F", "age": 30, "employment": "FTW"})


def test_cli_usage() -> None:
    with pytest.raises(SystemExit) as exit_code:
        main(["--help"])
    assert exit_code.value.code == 0
    with pytest.raises(SystemExit) as exit_code:
        main(["nope"])
    assert exit_code.value.code == 2
