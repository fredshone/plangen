"""plangen command line.

    plangen train  --config configs/example.yaml [LightningCLI overrides]
    plangen sample CKPT ATTRIBUTES OUT_DIR [--format parquet|csv] [--seed N]
                   [--batch-size N] [--device D]
    plangen eval   CKPT PLANS ATTRIBUTES [--train PLANS ATTRIBUTES] [--repeat N]
                   [--home-zone COL] [--split-on COL ...] [--out DIR]
    plangen export CKPT OUT_DIR

Input tables are CSV or parquet (by suffix); plans may be given as trip
tables. Generated plans are written as `trips` and `activity_schedules`
tables (see `plangen.data.loaders.write_outputs`).
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from jsonargparse import lazy_instance
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import (
    LightningArgumentParser,
    LightningCLI,
    SaveConfigCallback,
)
from lightning.pytorch.loggers import WandbLogger

from plangen.bundle import export_bundle, load_checkpoint
from plangen.callbacks import EvalCallback
from plangen.data.datamodule import PlanDataModule
from plangen.data.loaders import (
    complete_plans,
    load_plans,
    read_table,
    write_outputs,
    write_table,
)
from plangen.evaluation import compare, score
from plangen.models.base import PlanModel
from plangen.models.template.module import Template
from plangen.sample import generate

logger = logging.getLogger(__name__)


class LogConfigCallback(SaveConfigCallback):
    """Log the resolved config to wandb (run config + config.yaml file); other
    loggers fall back to Lightning's config.yaml in the log dir."""

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if self.already_saved:
            return
        if not isinstance(trainer.logger, WandbLogger):
            super().setup(trainer, pl_module, stage)
            return
        if trainer.is_global_zero:
            run = trainer.logger.experiment
            config_yaml = self.parser.dump(self.config, skip_none=False)
            path = Path(run.dir) / "config.yaml"
            path.write_text(config_yaml)
            run.config.update(yaml.safe_load(config_yaml), allow_val_change=True)
            run.save(str(path), base_path=run.dir, policy="now")
        self.already_saved = True


class PlangenCLI(LightningCLI):
    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        # wandb logging; the final checkpoints are logged as artifacts (not every
        # periodic save: those stay local)
        parser.set_defaults(
            {
                "trainer.logger": lazy_instance(
                    WandbLogger, project="plangen", save_dir="logs", log_model=True
                )
            }
        )
        # always-on step-based checkpointing, configured under `checkpoint:`
        parser.add_lightning_class_args(ModelCheckpoint, "checkpoint")
        parser.set_defaults(
            {"checkpoint.every_n_train_steps": 1000, "checkpoint.save_last": True}
        )
        # always-on evaluation of the validation subset, configured under `eval:`
        parser.add_lightning_class_args(EvalCallback, "eval")
        # the model is chosen by `model.class_path` (default: the template) and
        # sized from the fitted data encoders
        parser.set_defaults(
            {"model": {"class_path": f"{Template.__module__}.{Template.__name__}"}}
        )
        for name in ("plan_spec", "label_specs"):
            parser.link_arguments(
                f"data.{name}", f"model.init_args.{name}", apply_on="instantiate"
            )

    def _parse_ckpt_path(self) -> None:
        # Lightning re-parses the checkpoint's hparams into the config, but ours
        # carry no `_class_path`, so they land on the default model class
        # and resuming any other model fails. The resumed run's config is given
        # in full anyway; `ckpt_path` still restores the weights and state.
        pass


def train(args: Sequence[str]) -> None:
    cli = PlangenCLI(
        PlanModel,
        PlanDataModule,
        subclass_mode_model=True,
        args=["fit", *args],
        save_config_callback=LogConfigCallback,
    )
    # finish the run so files/artifacts are flushed even when called in-process
    if isinstance(cli.trainer.logger, WandbLogger):
        cli.trainer.logger.experiment.finish()


def sample_command(args: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="plangen sample",
        description="Sample one plan per person, written as trips and activity "
        "schedules.",
    )
    parser.add_argument("ckpt", type=Path, help="training checkpoint")
    parser.add_argument("attributes", type=Path, help="pid + label columns")
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cpu")
    opts = parser.parse_args(args)

    sampler, plan_encoder, label_encoder = load_checkpoint(opts.ckpt, opts.device)
    attributes = read_table(opts.attributes)
    plans = generate(
        sampler,
        plan_encoder,
        label_encoder,
        attributes,
        batch_size=opts.batch_size,
        generator=torch.Generator().manual_seed(opts.seed),
    )
    write_outputs(plans, opts.out, f".{opts.format}")
    logger.info(
        f"Wrote {plans.pid.nunique()} people's trips and schedules to {opts.out}"
    )


def repeat_people(attributes: pd.DataFrame, n: int) -> pd.DataFrame:
    """Each person `n` times, with new pids (0, 1, ...) and their original
    pid as `source_pid`."""
    repeated = pd.concat([attributes] * n, ignore_index=True)
    repeated.insert(0, "source_pid", repeated["pid"])
    repeated["pid"] = np.arange(len(repeated))
    return repeated


def eval_command(args: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="plangen eval",
        description="Sample for held-out people and compare with their observed "
        "plans; with --train, also for training people (a model that copies its "
        "training plans scores clearly better there) and observed training "
        "plans against held-out ones (the baseline a perfect model would reach).",
    )
    parser.add_argument("ckpt", type=Path, help="training checkpoint")
    parser.add_argument("plans", type=Path, help="held-out observed plans or trips")
    parser.add_argument("attributes", type=Path, help="held-out people's attributes")
    parser.add_argument(
        "--train",
        nargs=2,
        type=Path,
        metavar=("PLANS", "ATTRIBUTES"),
        help="training people's observed plans (or trips) and attributes",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="plans to generate per person"
    )
    parser.add_argument(
        "--home-zone",
        default=None,
        help="attribute giving home's zone where unknown (as trained with)",
    )
    parser.add_argument("--split-on", nargs="*", default=None, help="attribute columns")
    parser.add_argument("--objective", default="mean")
    parser.add_argument("--out", type=Path, default=None, help="report directory")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cpu")
    opts = parser.parse_args(args)

    sampler, plan_encoder, label_encoder = load_checkpoint(opts.ckpt, opts.device)

    def observed(plans_path: Path, attributes_path: Path) -> tuple:
        attributes = read_table(attributes_path)
        plans = complete_plans(
            load_plans(plans_path), attributes, home_zone=opts.home_zone
        )
        return plans, attributes

    def synthetic(attributes: pd.DataFrame, seed: int) -> tuple:
        people = repeat_people(attributes, opts.repeat)
        plans = generate(
            sampler,
            plan_encoder,
            label_encoder,
            people,
            batch_size=opts.batch_size,
            generator=torch.Generator().manual_seed(seed),
        )
        return plans, people

    def score_against(target: tuple, candidate: tuple) -> pd.Series:
        domains = compare(
            target[0],
            candidate[0],
            target_attributes=target[1] if opts.split_on else None,
            synthetic_attributes=candidate[1] if opts.split_on else None,
            split_on=opts.split_on,
        )
        return pd.concat(
            [domains, pd.Series({"score": score(domains, opts.objective)})]
        )

    held_out = observed(opts.plans, opts.attributes)
    generated = {"held_out": synthetic(held_out[1], opts.seed)}
    columns = {"held_out": score_against(held_out, generated["held_out"])}
    if opts.train is not None:
        train = observed(*opts.train)
        generated["train"] = synthetic(train[1], opts.seed + 1)
        columns["train"] = score_against(train, generated["train"])
        columns["baseline"] = score_against(held_out, train)
    summary = pd.DataFrame(columns)
    summary.index.name = "domain"
    print(summary.to_string())
    if opts.out is not None:
        suffix = f".{opts.format}"
        opts.out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(opts.out / "summary.csv")
        for name, (plans, people) in generated.items():
            write_outputs(plans, opts.out / name, suffix)
            write_table(people, opts.out / name / f"attributes{suffix}")
        logger.info(f"Wrote report to {opts.out}")


def export_command(args: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="plangen export",
        description="Write a self-contained inference bundle from a checkpoint.",
    )
    parser.add_argument("ckpt", type=Path, help="training checkpoint")
    parser.add_argument("out", type=Path, help="bundle directory")
    opts = parser.parse_args(args)
    export_bundle(opts.ckpt, opts.out)
    logger.info(f"Wrote bundle to {opts.out}")


COMMANDS = {
    "train": train,
    "sample": sample_command,
    "eval": eval_command,
    "export": export_command,
}


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        print(__doc__)
        raise SystemExit(0 if args and args[0] in {"-h", "--help"} else 2)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    COMMANDS[args[0]](args[1:])


if __name__ == "__main__":
    main()
