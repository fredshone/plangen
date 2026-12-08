"""Sampling plans from a trained model's sampler."""

import pandas as pd
import torch
from torch import Tensor

from plangen.encoding import PlanEncoder, TableEncoder
from plangen.models import Sampler


def sample(
    sampler: Sampler, labels: Tensor, generator: torch.Generator | None = None
) -> dict[str, Tensor]:
    """`sampler.sample` in eval and inference mode, on the sampler's device;
    the training mode is restored afterwards."""
    was_training = sampler.training
    sampler.eval()
    try:
        with torch.inference_mode():
            device = next(sampler.parameters()).device
            return sampler.sample(labels.to(device), generator=generator)
    finally:
        sampler.train(was_training)


def generate(
    sampler: Sampler,
    plan_encoder: PlanEncoder,
    label_encoder: TableEncoder,
    attributes: pd.DataFrame,
    batch_size: int = 4096,
    generator: torch.Generator | None = None,
) -> pd.DataFrame:
    """Generate one plan per person in `attributes`.

    Args:
        sampler (Sampler): A trained model's sampler.
        plan_encoder (PlanEncoder): Fitted plan encoder.
        label_encoder (TableEncoder): Fitted label encoder.
        attributes (pd.DataFrame): `pid` plus the label columns.
        batch_size (int): Sampling batch size.
        generator (torch.Generator, optional): RNG for reproducible samples.

    Returns:
        pd.DataFrame: Plans (see `load_plans`) keyed by the attributes' pids.
    """
    labels = label_encoder.encode(attributes)
    chunks = [
        sample(sampler, labels[i : i + batch_size], generator=generator)
        for i in range(0, len(labels), batch_size)
    ]
    outputs = {k: torch.cat([c[k].cpu() for c in chunks]) for k in chunks[0]}
    plans = plan_encoder.decode(outputs)
    pids = attributes["pid"].to_numpy()
    plans["pid"] = pids[plans["pid"].to_numpy()]
    return plans
