"""Training callbacks."""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from lightning.pytorch import Callback, LightningModule, Trainer

from plangen.data.datamodule import PlanDataModule
from plangen.evaluation import compare, score
from plangen.models.base import PlanModel
from plangen.sample import generate

logger = logging.getLogger(__name__)


class EvalCallback(Callback):
    def __init__(
        self,
        every_n_steps: int | None = None,
        objective: str = "mean",
        split_on: list[str] | None = None,
        seed: int = 0,
        batch_size: int = 4096,
        save_best: bool = True,
    ) -> None:
        """Evaluate generated plans against the datamodule's fixed validation
        subset with `plangen.evaluation.compare`, and log `eval/<domain>`
        distances plus `eval/score` (lower is better) to the trainer's loggers.

        Alongside, `baseline/<domain>` and `baseline/score` score the
        datamodule's observed reference plans (training people, matched by
        stratum) the same way: what a model generating real plans would get,
        so the floor that `eval/` can reach at this evaluation size. They are
        computed once and logged with every evaluation.

        `eval_train/<domain>` and `eval_train/score` score plans generated for
        those reference (training) people against their own observed plans: a
        model that reproduces training plans rather than generalising scores
        clearly better here than on `eval/`.

        Args:
            every_n_steps (int, optional): Also evaluate every N training steps
                (needed for sweep early termination); always at the end of training.
            objective (str): `eval/score`: "mean" of the domain distances, or a
                single domain name (e.g. "timing").
            split_on (list[str], optional): Attribute columns to split evaluation by.
            seed (int): Sampling seed, fixed so evaluations are comparable.
            batch_size (int): Sampling batch size.
            save_best (bool): Save the checkpoint with the lowest `eval/score`
                so far as `best-eval.ckpt`, next to the trainer's periodic
                checkpoints (skipped when checkpointing is off).
        """
        self.every_n_steps = every_n_steps
        self.objective = objective
        self.split_on = split_on
        self.seed = seed
        self.batch_size = batch_size
        self.save_best = save_best
        self.last_metrics: dict[str, float] = {}
        self.best_score = float("inf")
        self.baseline: dict[str, float] | None = None
        self._last_step = -1

    def state_dict(self) -> dict[str, Any]:
        return {"best_score": self.best_score}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.best_score = state_dict.get("best_score", float("inf"))

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, *args, **kwargs
    ) -> None:
        step = trainer.global_step
        if self.every_n_steps and step > 0 and step % self.every_n_steps == 0:
            self.evaluate(trainer, pl_module)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.evaluate(trainer, pl_module)

    def evaluate(self, trainer: Trainer, pl_module: LightningModule) -> None:
        datamodule = trainer.datamodule  # type: ignore[attr-defined]
        if not trainer.is_global_zero or trainer.global_step == self._last_step:
            return
        if not isinstance(datamodule, PlanDataModule) or not isinstance(
            pl_module, PlanModel
        ):
            return
        if datamodule.eval_attributes.empty:
            return
        self._last_step = trainer.global_step

        def sample(attributes: pd.DataFrame, seed: int) -> pd.DataFrame:
            return generate(
                pl_module.sampler,
                datamodule.plan_encoder,
                datamodule.label_encoder,
                attributes,
                batch_size=self.batch_size,
                generator=torch.Generator().manual_seed(seed),
            )

        held_out = (datamodule.eval_plans, datamodule.eval_attributes)
        reference = (datamodule.reference_plans, datamodule.reference_attributes)
        try:
            synthetic = sample(held_out[1], self.seed)
        except NotImplementedError:  # the template model does not sample
            logger.warning(f"{type(pl_module).__name__} cannot sample: skipping eval")
            return
        metrics = self._score(held_out, (synthetic, held_out[1]), "eval")
        if not reference[1].empty:
            # the same for training people: close to eval/ unless the model
            # reproduces its training plans rather than generalising
            trained = sample(reference[1], self.seed + 1)
            metrics |= self._score(reference, (trained, reference[1]), "eval_train")
        if self.baseline is None:
            self.baseline = (
                self._score(held_out, reference, "baseline")
                if not reference[1].empty
                else {}
            )
            logger.info(f"observed baseline: {self.baseline}")
        for lightning_logger in trainer.loggers:
            lightning_logger.log_metrics(
                {**metrics, **self.baseline}, step=trainer.global_step
            )
        self.last_metrics = metrics
        summary = {k: round(v, 4) for k, v in metrics.items() if k.endswith("score")}
        if self.baseline:
            summary["baseline/score"] = round(self.baseline["baseline/score"], 4)
        logger.info(f"eval at step {trainer.global_step}: {metrics} ({summary})")
        if metrics["eval/score"] < self.best_score:
            self.best_score = metrics["eval/score"]
            self._save_best(trainer)

    def _score(
        self,
        target: tuple[pd.DataFrame, pd.DataFrame],
        candidate: tuple[pd.DataFrame, pd.DataFrame],
        prefix: str,
    ) -> dict[str, float]:
        """`<prefix>/<domain>` distances of the candidate (plans, attributes)
        from the target's, plus `<prefix>/score` (see `score`)."""
        domains = compare(
            target[0],
            candidate[0],
            target_attributes=target[1] if self.split_on else None,
            synthetic_attributes=candidate[1] if self.split_on else None,
            split_on=self.split_on,
        )
        return {
            **{f"{prefix}/{domain}": float(v) for domain, v in domains.items()},
            f"{prefix}/score": score(domains, self.objective),
        }

    def _save_best(self, trainer: Trainer) -> None:
        checkpoint = trainer.checkpoint_callback
        dirpath = getattr(checkpoint, "dirpath", None)
        if not self.save_best or dirpath is None:
            return
        path = Path(dirpath) / "best-eval.ckpt"
        trainer.save_checkpoint(path)
        logger.info(f"best eval/score {self.best_score:.4f}: saved {path}")
