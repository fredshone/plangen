"""Training callbacks."""

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import Callback, LightningModule, Trainer

from plangen.data.datamodule import PlanDataModule
from plangen.evaluation import CORRECTNESS, compare, score
from plangen.evaluation.heaping import deheap_plans, fit_plan_heaping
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
        patience: int | None = None,
        min_delta: float = 0.0,
        smoothing: float = 0.0,
        split_train: bool = False,
        deheap: bool = False,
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

        With `split_on`, the validation and baseline plans are also scored
        within each category of those attributes (`eval_sliced/`,
        `baseline_sliced/`; see `compare`), which rewards using the
        attributes: a model that ignores them can score as well as real plans
        on the population (`eval/`). The sliced score is then the objective:
        it picks `best-eval.ckpt`, stops early and is `eval/best_score`. It
        costs about 8 s per evaluation for 11,000 people and the 12 NTS
        labels (on CPU), so evaluate less often.

        Args:
            every_n_steps (int, optional): Also evaluate every N training steps
                (needed for sweep early termination); always at the end of training.
            objective (str): `eval/score`: "mean" of the domain distances, or a
                single domain name (e.g. "timing").
            split_on (list[str], optional): Attribute columns to also score
                within the categories of (the objective when given).
            split_train (bool): Also score `eval_train/` within categories
                (`eval_train_sliced/`; doubles the sliced cost).
            seed (int): Sampling seed, fixed so evaluations are comparable.
            batch_size (int): Sampling batch size.
            save_best (bool): Save the checkpoint with the lowest (smoothed)
                `eval/score` so far as `best-eval.ckpt`, next to the trainer's periodic
                checkpoints (skipped when checkpointing is off).
            patience (int, optional): Early stopping: stop training after this
                many evaluations in a row without `eval/score` improving on the
                best by more than `min_delta` (needs `every_n_steps`). The
                validation people this scores are not the test people, so the
                final evaluation (on `test_plans`) stays unbiased.
            min_delta (float): The smallest decrease that counts as improving.
            deheap (bool): Score against de-heaped observed plans (survey
                rounding undone, see `plangen.evaluation.heaping`, fitted on
                the validation people; one fixed draw), so a model is not
                rewarded for reproducing reporting artefacts. The baseline
                de-heaps its reference plans too (its correctness rates are
                those of the plans as reported).
            smoothing (float): Select the best checkpoint and stop early on an
                exponential moving average of `eval/score` (logged as
                `eval/score_smooth`), with this weight on the previous average:
                a single evaluation's score is noisy (a few thousand sampled
                plans), so the raw minimum is often a lucky draw. 0: raw.
                Validation loss is no substitute: it overfits long before
                generated plans stop improving.
        """
        self.every_n_steps = every_n_steps
        self.objective = objective
        self.split_on = split_on
        self.split_train = split_train
        self.deheap = deheap
        self._deheaped: tuple[pd.DataFrame, pd.DataFrame] | None = None
        self.seed = seed
        self.batch_size = batch_size
        self.save_best = save_best
        self.patience = patience
        self.min_delta = min_delta
        self.wait = 0
        self.smoothing = smoothing
        self.smooth: float | None = None
        self.last_metrics: dict[str, float] = {}
        self.best_score = float("inf")
        self.baseline: dict[str, float] | None = None
        self._last_step = -1

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_score": self.best_score,
            "wait": self.wait,
            "smooth": self.smooth,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.best_score = state_dict.get("best_score", float("inf"))
        self.wait = state_dict.get("wait", 0)
        self.smooth = state_dict.get("smooth")

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, *args, **kwargs
    ) -> None:
        step = trainer.global_step
        if self.every_n_steps and step > 0 and step % self.every_n_steps == 0:
            self.evaluate(trainer, pl_module)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.evaluate(trainer, pl_module)

    def evaluate(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Evaluate (with the averaged weights, when the model keeps them)."""
        if isinstance(pl_module, PlanModel):
            with pl_module.averaged():
                self._evaluate(trainer, pl_module)
        else:
            self._evaluate(trainer, pl_module)

    def _evaluate(self, trainer: Trainer, pl_module: LightningModule) -> None:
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
        started = time.perf_counter()

        def sample(attributes: pd.DataFrame, seed: int) -> pd.DataFrame:
            return generate(
                pl_module.sampler,
                datamodule.plan_encoder,
                datamodule.label_encoder,
                attributes,
                batch_size=self.batch_size,
                generator=torch.Generator().manual_seed(seed),
            )

        eval_plans, reference_plans = self._targets(datamodule)
        held_out = (eval_plans, datamodule.eval_attributes)
        reference = (reference_plans, datamodule.reference_attributes)
        try:
            synthetic = sample(held_out[1], self.seed)
        except NotImplementedError:  # the template model does not sample
            logger.warning(f"{type(pl_module).__name__} cannot sample: skipping eval")
            return
        sliced = bool(self.split_on)
        metrics = self._score(held_out, (synthetic, held_out[1]), "eval", sliced)
        if not reference[1].empty:
            # the same for training people: close to eval/ unless the model
            # reproduces its training plans rather than generalising
            trained = sample(reference[1], self.seed + 1)
            metrics |= self._score(
                reference,
                (trained, reference[1]),
                "eval_train",
                sliced and self.split_train,
            )
        if self.baseline is None:
            self.baseline = (
                self._score(held_out, reference, "baseline", sliced)
                if not reference[1].empty
                else {}
            )
            if self.deheap and self.baseline:
                # correctness of the reference plans as reported (de-heaping
                # each trip separately breaks e.g. equal out-and-back distances)
                reported = self._score(
                    held_out,
                    (datamodule.reference_plans, reference[1]),
                    "baseline",
                    sliced,
                )
                rules = [k for k in reported if k.split("/")[-1] in CORRECTNESS]
                self.baseline |= {k: reported[k] for k in rules}
                for prefix in {k.split("/")[0] for k in rules}:
                    self.baseline[f"{prefix}/score"] = score(
                        pd.Series(
                            {
                                k.split("/")[1]: v
                                for k, v in self.baseline.items()
                                if k.startswith(f"{prefix}/")
                                and not k.endswith("/score")
                            }
                        ),
                        self.objective,
                    )
            logger.info(f"observed baseline: {self.baseline}")
        improved = self.track(metrics[self.objective_key])
        assert self.smooth is not None
        # eval/best_score: the sweep objective, the score of best-eval.ckpt
        metrics |= {
            "eval/score_smooth": self.smooth,
            "eval/best_score": self.best_score,
        }
        for lightning_logger in trainer.loggers:
            lightning_logger.log_metrics(
                {**metrics, **self.baseline}, step=trainer.global_step
            )
        self.last_metrics = metrics
        summary = {k: round(v, 4) for k, v in metrics.items() if "score" in k}
        for key in ("baseline/score", "baseline_sliced/score"):
            if key in (self.baseline or {}):
                summary[key] = round(self.baseline[key], 4)
        logger.info(
            f"eval at step {trainer.global_step} "
            f"({time.perf_counter() - started:.1f}s): {metrics} ({summary})"
        )
        if improved:
            self._save_best(trainer)
        if self.should_stop:
            logger.info(
                f"early stopping at step {trainer.global_step}: no {self.objective_key} "
                f"improvement in {self.wait} evaluations "
                f"(best {self.best_score:.4f})"
            )
            trainer.should_stop = True

    def _targets(self, datamodule: PlanDataModule) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The validation and reference plans scored against: as observed, or
        de-heaped once (fitted on the validation people)."""
        if not self.deheap:
            return datamodule.eval_plans, datamodule.reference_plans
        if self._deheaped is None:
            heaping = fit_plan_heaping(datamodule.eval_plans)
            rng = np.random.default_rng(self.seed)
            self._deheaped = (
                deheap_plans(datamodule.eval_plans, heaping, rng),
                deheap_plans(datamodule.reference_plans, heaping, rng),
            )
        return self._deheaped

    def track(self, score: float) -> bool:
        """Update the smoothed score, the best and the evaluations waited
        since it improved by `min_delta`; whether the best improved."""
        smooth = (
            score
            if self.smooth is None
            else self.smoothing * self.smooth + (1 - self.smoothing) * score
        )
        self.smooth = smooth
        if smooth < self.best_score - self.min_delta:
            self.wait = 0
        else:
            self.wait += 1
        improved = smooth < self.best_score
        if improved:
            self.best_score = smooth
        return improved

    @property
    def should_stop(self) -> bool:
        return self.patience is not None and self.wait >= self.patience

    @property
    def objective_key(self) -> str:
        """The metric selected on: the sliced score when splitting."""
        return "eval_sliced/score" if self.split_on else "eval/score"

    def _score(
        self,
        target: tuple[pd.DataFrame, pd.DataFrame],
        candidate: tuple[pd.DataFrame, pd.DataFrame],
        prefix: str,
        sliced: bool = False,
    ) -> dict[str, float]:
        """`<prefix>/<domain>` distances of the candidate (plans, attributes)
        from the target's over the population, plus `<prefix>/score` (see
        `score`); with `sliced`, also within the categories of `split_on`
        (`<prefix>_sliced/...`)."""
        out: dict[str, float] = {}
        for name, split_on in [(prefix, None)] + (
            [(f"{prefix}_sliced", self.split_on)] if sliced else []
        ):
            domains = compare(
                target[0],
                candidate[0],
                target_attributes=target[1] if split_on else None,
                synthetic_attributes=candidate[1] if split_on else None,
                split_on=split_on,
            )
            out |= {f"{name}/{domain}": float(v) for domain, v in domains.items()}
            out[f"{name}/score"] = score(domains, self.objective)
        return out

    def _save_best(self, trainer: Trainer) -> None:
        checkpoint = trainer.checkpoint_callback
        dirpath = getattr(checkpoint, "dirpath", None)
        if not self.save_best or dirpath is None:
            return
        path = Path(dirpath) / "best-eval.ckpt"
        trainer.save_checkpoint(path)
        logger.info(f"best {self.objective_key} {self.best_score:.4f}: saved {path}")
