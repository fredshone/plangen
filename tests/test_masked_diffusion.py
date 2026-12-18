"""The masked diffusion model: its token encoding, count-first sampler and
time legality, and a few training steps on tiny data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from plangen.data.dataset import Batch
from plangen.data.loaders import complete_plans, trips_to_plans
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.evaluation import valid
from plangen.models import SAMPLERS
from plangen.models.masked_diffusion.module import MaskedDiffusion
from plangen.models.masked_diffusion.network import (
    DEPARTURE,
    MODE,
    STEP_FIELDS,
    MaskedDiffusionNet,
)
from plangen.sample import generate

DATA_DIR = Path(__file__).parent / "data"
CONFIG = {"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0}


def make_trips(pids: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Home-based tours of 0-2 activities with whole-minute trips under an
    hour (so trip bins are one minute wide)."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in pids:
        tours = int(rng.choice([0, 1, 2]))
        acts = ["home"]
        for _ in range(tours):
            acts += [str(rng.choice(["work", "shop"])), "home"]
        t = int(rng.integers(360, 600))
        for seq in range(len(acts) - 1):
            duration = int(rng.integers(1, 60))
            rows.append(
                {
                    "pid": pid,
                    "seq": seq,
                    "ozone": "unknown",
                    "dzone": "unknown",
                    "oact": acts[seq],
                    "dact": acts[seq + 1],
                    "mode": str(rng.choice(["car", "walk"])),
                    "tst": t,
                    "tet": t + duration,
                    "distance": float(rng.choice([0.8, 3.2, 40.0])),
                }
            )
            t += duration + int(rng.integers(30, 240))
    return pd.DataFrame(rows)


@pytest.fixture
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    attributes = pd.read_csv(DATA_DIR / "attributes.csv")
    attributes["hh_zone"] = "urban"
    trips = make_trips(attributes["pid"].to_numpy())
    plans = complete_plans(trips_to_plans(trips), attributes, home_zone="hh_zone")
    return plans, attributes


def model_for(plans, attributes, **config):
    torch.manual_seed(0)
    encoder = PlanEncoder(max_length=6, time_sampling="edge")
    tensors, _ = encoder.fit_and_encode(plans)
    labels = TableEncoder(["gender", "age", "employment"])
    encoded, _ = labels.fit_and_encode(attributes)
    model = MaskedDiffusion(encoder.model_spec, labels.embed_specs, CONFIG | config)
    return model, encoder, labels, tensors, encoded


def test_tokens_round_trip(data) -> None:
    """Encoding a plan as tokens and reading the values back (1-minute
    departure bins, trips in 1-minute bins) gives the same times."""
    plans, attributes = data
    model, encoder, _, tensors, _ = model_for(plans, attributes, departure_bin=1)
    net = model.net
    x = net.encode(tensors)
    assert x.shape == (len(attributes), 1 + 6 * len(STEP_FIELDS))
    length = tensors["mask"].sum(1)
    assert torch.equal(x[:, 0] + 1, length)
    steps = x[:, 1:].view(len(x), 6, len(STEP_FIELDS))
    # the last activity has no trip: mode and the trip fields are 0
    last = steps[torch.arange(len(x)), length - 1]
    assert not last[:, MODE:].any()
    values = net._values(steps, length, None)
    assert not net.repaired.any()
    for name in ("act", "zone", "mode", "act_duration", "trip_duration"):
        torch.testing.assert_close(
            values[name].float(), tensors[name].float(), msg=name
        )
    decoded = encoder.decode(values)
    assert valid(decoded).all()


def test_departures_are_kept_in_order(data) -> None:
    """With a departure unmasked at step 2, step 1's departure bins stop before
    it and step 3's start after it."""
    plans, attributes = data
    model, *_ = model_for(plans, attributes, departure_bin=60)
    net = model.net
    steps = net.mask_tokens[1:].view(6, len(STEP_FIELDS)).unsqueeze(0).clone()
    steps[0, 2, DEPARTURE] = 1 + 12  # 12:00-12:59
    allowed = net._allowed(steps)["act_duration"][0, :, 1:]
    hours = torch.arange(24)
    assert torch.equal(allowed[1], hours <= 12)
    assert torch.equal(allowed[3], hours >= 12)
    assert not allowed[0, 13:].any()
    assert not net._allowed(steps)["act_duration"][..., 0].any()


@pytest.mark.parametrize(
    ("tokens", "constraints", "steps"),
    [("step", True, 16), ("step", False, 16), ("field", True, 16), ("step", True, 0)],
)
def test_trains_and_samples_valid_plans(
    data, tokens: str, constraints: bool, steps: int
) -> None:
    plans, attributes = data
    model, encoder, labels, tensors, encoded = model_for(
        plans,
        attributes,
        tokens=tokens,
        time_constraints=constraints,
        sampling_steps=steps,
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    batch = Batch(tensors, torch.ones(len(encoded)), encoded)
    losses = []
    for _ in range(40):
        loss = model.loss(batch, train=True)["loss"]
        losses.append(float(loss))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    # the NELBO is noisy (random masking levels): compare averages
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    assert SAMPLERS["masked_diffusion"] is MaskedDiffusionNet
    synthetic = generate(
        model.sampler,
        encoder,
        labels,
        attributes,
        generator=torch.Generator().manual_seed(0),
    )
    assert synthetic["pid"].nunique() == len(attributes)
    assert valid(synthetic).all()
    assert synthetic.groupby("pid").size().max() <= 6
    again = generate(
        model.sampler,
        encoder,
        labels,
        attributes,
        generator=torch.Generator().manual_seed(0),
    )
    pd.testing.assert_frame_equal(synthetic, again)
