"""Lightning datamodules: split and batch an encoded dataset."""

import hashlib
import json
import logging
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import LightningDataModule
from torch import Tensor

from plangen import __version__
from plangen.config import (
    AugmentConfig,
    LabelEncoderConfig,
    LoaderConfig,
    PlanDataConfig,
    PlanEncoderConfig,
)
from plangen.data.augment import deheaped_copies
from plangen.data.dataset import PlanDataset, PlanTensors, TensorBatches
from plangen.data.loaders import load_data
from plangen.data.split import Strata, make_strata, matched_sample, split_indices
from plangen.encoding import PlanEncoder, TableEncoder
from plangen.encoding.plan import EOS, piecewise_edges

logger = logging.getLogger(__name__)
# values per distance bin in `distance_quantiles`
QUANTILES = 128
# coarse duration bins ([step, until] minute pieces from 0) of `duration_quantiles`
DURATION_SNAP_BINS = {
    "act_duration": [[5, 60], [15, 240], [30, 1440]],
    "trip_duration": [[5, 60], [10, 180], [30, 1440]],
}

# bump when the encoded data or the cache layout changes
CACHE_VERSION = 6


def effective_sample_size(weights: Tensor) -> float:
    """Kish's effective sample size (sum w)^2 / sum w^2: how many equally
    weighted people the weighted people are worth (all of them when the weights
    are equal, fewer the more a few people dominate)."""
    weights = weights.double()
    return float(weights.sum() ** 2 / weights.pow(2).sum())


class DataModule(LightningDataModule):
    def __init__(
        self,
        dataset: PlanDataset,
        loader: LoaderConfig | None = None,
        strata: Strata | None = None,
    ):
        """Serve an encoded dataset as fixed train/validation/test splits, with
        validation and test sampled stratified by `strata` (None: random; see
        `split_indices`). The last partial training batch is dropped."""
        super().__init__()
        self.dataset = dataset
        self.loader = loader or LoaderConfig()
        self.train_indices, self.val_indices, self.test_indices = split_indices(
            len(dataset), self.loader, strata
        )
        weights = dataset.weights[self.train_indices.to(dataset.device)]
        self.train_ess = effective_sample_size(weights)
        logger.info(
            f"Training person weights: effective sample size {self.train_ess:,.0f} "
            f"of {len(weights):,} people ({self.train_ess / len(weights):.1%}); "
            f"largest weight {float(weights.max() / weights.mean()):.1f}x the mean"
        )

    def setup(self, stage: str) -> None:
        """With `loader.on_device`, move the dataset to the training GPU once."""
        trainer = self.trainer
        if not self.loader.on_device or trainer is None:
            return
        device = trainer.strategy.root_device
        if device.type != "cpu" and self.dataset.device != device:
            self.dataset = self.dataset.to(device)

    def train_dataloader(self) -> TensorBatches:
        return TensorBatches(
            self.dataset,
            self.train_indices,
            self.loader.train_batch_size,
            shuffle=True,
            drop_last=True,
            weighted=self.loader.sampling == "weighted",
            augment=True,
        )

    def val_dataloader(self) -> TensorBatches:
        return TensorBatches(self.dataset, self.val_indices, self.loader.val_batch_size)

    def test_dataloader(self) -> TensorBatches:
        return TensorBatches(
            self.dataset, self.test_indices, self.loader.test_batch_size
        )


class PlanDataModule(DataModule):
    def __init__(
        self,
        plans_path: Path,
        attributes_path: Path,
        labels: LabelEncoderConfig,
        plans: PlanEncoderConfig | None = None,
        loader: LoaderConfig | None = None,
        eval_size: int | None = None,
        cache_dir: Path | None = None,
        people: PlanDataConfig | None = None,
        augment: AugmentConfig | None = None,
    ) -> None:
        """Load and encode plans and attributes (eagerly, so the model can be
        sized from the data), then split for training/validation.

        Args:
            plans_path (Path): Plans (see `load_plans`), CSV or parquet.
            attributes_path (Path): Person attributes (pid + label columns).
            labels (LabelEncoderConfig): Conditioning labels.
            plans (PlanEncoderConfig): Plan encoding.
            people (PlanDataConfig): Which people are loaded (filters, people
                without plans, home zones).
            loader (LoaderConfig): Batching and splits.
            eval_size (int, optional): How many validation people's raw plans
                and attributes are kept for evaluation during training
                (`eval_plans`, `eval_attributes`: checkpoint selection, early
                stopping, sweep objectives), and as many test people's for the
                final evaluation only (`test_plans`, `test_attributes`; with no
                test split, the test people are the validation ones). None:
                every one. Each has a reference of as many training people,
                matched by stratum (`reference_*`, `test_reference_*`): how far
                real plans sit from them. Evaluation distances are biased by
                sample size, so compare only equal-sized samples: give
                validation and test the same split size, and generate one plan
                per person.
            augment (AugmentConfig): Training augmentation of plans (e.g.
                de-heaped copies, built after loading: not cached).
            cache_dir (Path, optional): Cache the encoded data here, keyed by the
                input files (path, size, mtime) and every setting that changes
                it, so later runs (e.g. sweep trials) skip loading and encoding.
        """
        plans = plans or PlanEncoderConfig()
        loader = loader or LoaderConfig()
        people = people or PlanDataConfig()
        cache = None
        if cache_dir is not None:
            key = cache_key(
                plans_path, attributes_path, labels, plans, loader, eval_size, people
            )
            cache = Path(cache_dir).expanduser() / key
        if cache is not None and (cache / ENCODERS).exists():
            logger.info(f"Loading encoded data from {cache}")
            tensors, encoders, tables, strata = read_cache(cache)
            self.plan_encoder = PlanEncoder.from_state(encoders["plan_encoder"])
            self.label_encoder = TableEncoder.from_state(encoders["label_encoder"])
        else:
            tensors, tables, strata = self._encode(
                plans_path, attributes_path, labels, plans, loader, eval_size, people
            )
            if cache is not None:
                write_cache(cache, tensors, self.state_dict(), tables, strata)
                logger.info(f"Cached encoded data in {cache}")
        dataset = PlanDataset(
            plan={
                k.removeprefix(PLAN_PREFIX): v
                for k, v in tensors.items()
                if k.startswith(PLAN_PREFIX)
            },
            weights=tensors["weights"],
            labels=tensors["labels"],
            # TODO: plan augmentation (see plangen.data.augment)
            augment=None,
            label_augment=self.label_encoder.augmentation(),
        )
        super().__init__(dataset, loader, strata)
        augment = augment or AugmentConfig()
        if augment.deheap_copies > 0:
            self.dataset.alternatives = self._deheaped(augment)
        self.eval_attributes = tables["eval_attributes"]
        self.eval_plans = tables["eval_plans"]
        self.reference_attributes = tables["reference_attributes"]
        self.reference_plans = tables["reference_plans"]
        self.test_attributes = tables["test_attributes"]
        self.test_plans = tables["test_plans"]
        self.test_reference_attributes = tables["test_reference_attributes"]
        self.test_reference_plans = tables["test_reference_plans"]

    def _encode(
        self,
        plans_path: Path,
        attributes_path: Path,
        labels: LabelEncoderConfig,
        plans: PlanEncoderConfig,
        loader: LoaderConfig,
        eval_size: int | None,
        people: PlanDataConfig,
    ) -> tuple[dict[str, Tensor], dict[str, pd.DataFrame], Strata]:
        """Fit the encoders and encode: (flat dataset tensors, evaluation and
        reference tables (see `TABLES`), strata)."""
        plans_df, attributes = load_data(
            plans_path,
            attributes_path,
            stay_home=people.stay_home,
            home_zone=people.home_zone,
            filters=people.filters,
            max_length=plans.max_length,
            day=plans.day,
        )
        self.label_encoder = TableEncoder(
            labels=labels.labels,
            joint_weighting=labels.joint_weighting,
            tempered_power=labels.tempered_power,
            dropout=labels.dropout,
            weight_labels=labels.weight_labels,
        )
        encoded_labels, joint_weights = self.label_encoder.fit_and_encode(attributes)
        self.plan_encoder = PlanEncoder(**asdict(plans))
        plan_tensors, plan_weights = self.plan_encoder.fit_and_encode(plans_df)
        # each weighting has mean 1, their product need not: rescale so the loss
        # scale does not depend on the weighting config
        weights = (plan_weights * joint_weights).squeeze(-1)
        tensors = {
            **flatten_plan(plan_tensors),
            "weights": weights / weights.mean(),
            "labels": encoded_labels,
        }
        # attributes are pid-sorted, so row i is dataset row i
        strata = make_strata(attributes, loader.strata)
        # the validation sample is ordered round-robin across strata, so its
        # first eval_size people are balanced too; oversampling repeats people,
        # but each is evaluated once (pids must be unique)
        train_indices, val_indices, test_indices = split_indices(
            len(attributes), loader, strata
        )
        eval_rows = np.unique(val_indices[:eval_size].numpy())
        test_rows = np.unique(test_indices[:eval_size].numpy())
        if len(test_rows) != len(eval_rows):
            logger.warning(
                f"{len(eval_rows)} validation and {len(test_rows)} test people "
                "are evaluated: their scores are not comparable (evaluation "
                "distances depend on sample size); use equal split sizes"
            )
        # observed training people in the same strata proportions: the baseline
        # a perfect model would reach (sampling noise, not model error)
        reference_strata = (
            strata
            if loader.reference_strata is None
            else make_strata(attributes, loader.reference_strata)
        )
        reference_rows = matched_sample(
            reference_strata,
            train_indices.numpy(),
            eval_rows,
            np.random.default_rng([loader.split_seed, 1]),
        )
        test_reference_rows = matched_sample(
            reference_strata,
            train_indices.numpy(),
            test_rows,
            np.random.default_rng([loader.split_seed, 2]),
        )
        tables = {}
        for name, rows in (
            ("eval", eval_rows),
            ("test", test_rows),
            ("reference", reference_rows),
            ("test_reference", test_reference_rows),
        ):
            chosen = attributes.iloc[rows].reset_index(drop=True)
            tables[f"{name}_attributes"] = chosen
            tables[f"{name}_plans"] = plans_df[
                plans_df["pid"].isin(chosen["pid"])
            ].reset_index(drop=True)
        return tensors, tables, strata

    def _deheaped(self, augment: AugmentConfig) -> dict[str, Tensor]:
        """De-heaped copies of the training plans' fields [N, copies, L], other
        rows (never augmented) keeping their own values."""
        plan = self.dataset.plan
        rows = self.train_indices.cpu()
        copies = deheaped_copies(
            self.plan_encoder, plan, rows, augment.deheap_copies, augment.seed
        )
        out = {}
        for name, values in copies.items():
            full = plan[name].cpu().float().unsqueeze(1)
            full = full.repeat(1, augment.deheap_copies, 1)
            full[rows] = values.float()
            out[name] = full
        return out

    @property
    def plan_spec(self) -> dict[str, Any]:
        """The plan encoder's model spec, plus `distance_quantiles`: for each
        distance bin, QUANTILES values of the training people's distances in
        it (empirical within-bin sampling, which keeps reported heaping such
        as half-mile multiples)."""
        return self.plan_encoder.model_spec | {
            "distance_quantiles": self.distance_quantiles(),
            "duration_quantiles": self.duration_quantiles(),
        }

    def duration_quantiles(self) -> dict[str, dict[str, list]]:
        """For activity and trip durations: coarse bin `edges` (minutes) and,
        per bin, QUANTILES values of the training people's durations in it
        (empirical sampling within coarse bins keeps reported heaping, e.g. on
        5 minutes, for models whose durations are smooth)."""
        plan = self.dataset.plan
        rows = self.train_indices.to(plan["mode"].device)
        trips = ((plan["mode"][rows] != EOS) & (plan["mask"][rows] > 0)).cpu().numpy()
        day = self.plan_encoder.day
        out = {}
        for name, pieces in DURATION_SNAP_BINS.items():
            edges = np.asarray(piecewise_edges(pieces, 0, day), dtype=float)
            values = plan[name][rows].cpu().numpy()[trips]
            bins = np.clip(
                np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2
            )
            u = (np.arange(QUANTILES) + 0.5) / QUANTILES
            table = []
            for k in range(len(edges) - 1):
                inside = np.sort(values[bins == k])
                if len(inside):
                    table.append(inside[(u * len(inside)).astype(int)].tolist())
                else:  # uniform within the bin
                    table.append((edges[k] + u * (edges[k + 1] - edges[k])).tolist())
            out[name] = {"edges": edges.tolist(), "values": table}
        return out

    def distance_quantiles(self) -> list[list[float]]:
        edges = np.asarray(self.plan_encoder.edges["distance"])
        plan = self.dataset.plan
        rows = self.train_indices.to(plan["distance"].device)
        distance = plan["distance"][rows].cpu().numpy().ravel()
        trips = ((plan["mode"][rows] != EOS) & (plan["mask"][rows] > 0)).cpu().numpy()
        distance = distance[trips.ravel()]
        bins = np.clip(
            np.searchsorted(edges, distance, side="right") - 1, 0, len(edges) - 2
        )
        u = (np.arange(QUANTILES) + 0.5) / QUANTILES
        out = []
        for k in range(len(edges) - 1):
            values = np.sort(
                distance[
                    (bins == k) & (distance >= edges[k]) & (distance < edges[k + 1])
                ]
            )
            if len(values):
                out.append(values[(u * len(values)).astype(int)].tolist())
            else:  # log-uniform within the bin
                out.append(
                    np.exp(
                        np.log(edges[k]) + u * np.log(edges[k + 1] / edges[k])
                    ).tolist()
                )
        return out

    @property
    def label_specs(self) -> list[dict[str, Any]]:
        return self.label_encoder.embed_specs

    def state_dict(self) -> dict[str, Any]:
        """Encoder state, saved in checkpoints so they can be sampled from."""
        return {
            "plan_encoder": self.plan_encoder.state_dict(),
            "label_encoder": self.label_encoder.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """On resume, the encoders refitted from the data must match the checkpoint."""
        if state_dict != self.state_dict():
            raise ValueError(
                "Data encoders differ from the checkpoint's; resume with the same data"
            )


# ---------------------------------------------------------------- cache

PLAN_PREFIX = "plan."
TENSORS = "tensors.pt"
ENCODERS = "encoders.json"  # written last: its presence marks a complete cache
# raw tables kept for evaluation, each cached as <name>.parquet
TABLES = (
    "eval_attributes",
    "eval_plans",
    "test_attributes",
    "test_plans",
    "reference_attributes",
    "reference_plans",
    "test_reference_attributes",
    "test_reference_plans",
)
STRATA = "strata.json"


def flatten_plan(plan: PlanTensors) -> dict[str, Tensor]:
    return {f"{PLAN_PREFIX}{k}": v for k, v in plan.items()}


def cache_key(
    plans_path: Path,
    attributes_path: Path,
    labels: LabelEncoderConfig,
    plans: PlanEncoderConfig,
    loader: LoaderConfig,
    eval_size: int | None,
    people: PlanDataConfig | None = None,
) -> str:
    """Hash of the inputs and settings that determine the encoded data (not
    batch sizes or augmentation, which apply at batching time)."""

    def file_id(path: Path) -> list[Any]:
        path = Path(path).expanduser().resolve()
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns]

    spec = {
        "cache_version": CACHE_VERSION,
        "plangen": __version__,
        "plans": file_id(plans_path),
        "attributes": file_id(attributes_path),
        # specs as a list: label order matters (a mapping's keys would be sorted)
        "labels": {
            **asdict(labels),
            "labels": [asdict(spec) for spec in labels.specs],
        },
        "encoding": asdict(plans),
        "split": [
            loader.val_split,
            loader.test_split,
            loader.split_seed,
            loader.strata,
            loader.reference_strata,
        ],
        "eval_size": eval_size,
        "people": asdict(people or PlanDataConfig()),
    }
    blob = json.dumps(spec, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def write_cache(
    path: Path,
    tensors: dict[str, Tensor],
    encoders: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    strata: Strata,
) -> None:
    """Write to a temporary directory, then rename it into place."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tensors = {**tensors, "strata": torch.from_numpy(strata.codes)}
    torch.save({k: v.contiguous() for k, v in tensors.items()}, tmp / TENSORS)
    (tmp / STRATA).write_text(json.dumps(strata.names))
    for name in TABLES:
        tables[name].to_parquet(tmp / f"{name}.parquet", index=False)
    (tmp / ENCODERS).write_text(json.dumps(encoders))
    try:
        tmp.rename(path)
    except OSError:  # another process cached it first
        shutil.rmtree(tmp, ignore_errors=True)


def read_cache(
    path: Path,
) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, pd.DataFrame], Strata]:
    # memory-mapped: pages load as batches touch them (or once, when moved to GPU)
    tensors = torch.load(path / TENSORS, mmap=True, weights_only=True)
    strata = Strata(
        tensors.pop("strata").numpy(), json.loads((path / STRATA).read_text())
    )
    encoders = json.loads((path / ENCODERS).read_text())
    tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in TABLES}
    return tensors, encoders, tables, strata
