"""Inference from an exported bundle. Imports only torch/numpy/pandas and plangen's
inference modules (no lightning or wandb)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from plangen.bundle import load_bundle
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.models import Sampler
from plangen.sample import generate

Labels = pd.DataFrame | Sequence[Mapping[str, Any]] | Mapping[str, Any]


class Predictor:
    def __init__(
        self,
        sampler: Sampler,
        plan_encoder: PlanEncoder,
        label_encoder: TableEncoder,
        metadata: dict[str, Any],
    ) -> None:
        self.sampler = sampler.eval()
        self.plan_encoder = plan_encoder
        self.label_encoder = label_encoder
        self.metadata = metadata

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> "Predictor":
        """Load an exported bundle directory."""
        return cls(*load_bundle(path, device))

    @property
    def version(self) -> str:
        return str(self.metadata["plangen_version"])

    @property
    def label_schema(self) -> dict[str, dict[str, Any]]:
        """Per label: {"type": "categorical" | "ordinal", "categories": [...]}
        (ordinal lowest first) or {"type": "continuous", "min": ..., "max": ...}
        (training range; "log": true if log-scaled). Labels that accept unknown
        values (null, or one of the listed values) also have "unknown": [...]."""
        return self.label_encoder.schema

    @property
    def vocabularies(self) -> dict[str, list[str]]:
        """Categorical plan features (e.g. activities, modes) and their values,
        without the EOS token."""
        return {k: v[1:] for k, v in self.plan_encoder.vocabularies.items()}

    def validate(self, labels: pd.DataFrame) -> None:
        """Raise ValueError listing missing columns, unknown categories,
        non-numeric continuous values and missing values (where unknown is not
        allowed)."""
        problems = self.label_encoder.validate(labels)
        if problems:
            raise ValueError("Invalid labels: " + "; ".join(problems))

    def sample(
        self,
        labels: Labels,
        n: int = 1,
        seed: int | None = None,
        batch_size: int = 4096,
        generator: torch.Generator | None = None,
    ) -> pd.DataFrame:
        """Sample `n` plans for each row of `labels`.

        Args:
            labels: A table (DataFrame or list of records) or a single record with a
                value for every label in `label_schema`; other columns are ignored.
            n (int): Plans per row.
            seed (int, optional): For reproducible samples.
            batch_size (int): Sampling batch size.
            generator (torch.Generator, optional): RNG to draw from (overrides
                `seed`), e.g. shared across chunks of one request.

        Returns:
            pd.DataFrame: pid (0..rows*n-1), row (input row), then the plan
            columns (see `load_plans`).
        """
        if n < 1:
            raise ValueError("n must be at least 1")
        frame = _to_frame(labels).reset_index(drop=True)
        self.validate(frame)
        names = list(self.label_schema)
        attributes = frame.loc[frame.index.repeat(n), names].reset_index(drop=True)
        attributes.insert(0, "pid", np.arange(len(attributes)))
        if generator is None and seed is not None:
            generator = torch.Generator().manual_seed(seed)
        plans = generate(
            self.sampler,
            self.plan_encoder,
            self.label_encoder,
            attributes,
            batch_size=batch_size,
            generator=generator,
        )
        plans.insert(1, "row", plans["pid"] // n)
        return plans


def _to_frame(labels: Labels) -> pd.DataFrame:
    if isinstance(labels, pd.DataFrame):
        return labels
    if isinstance(labels, Mapping):
        return pd.DataFrame([dict(labels)])
    return pd.DataFrame([dict(row) for row in labels])
