"""Validation scheduling and checkpoint selection for the benchmark runners."""

from dataclasses import dataclass, field
from typing import Literal

from quark_attention.benchmarks.gnn.common.train import resolve_min_steps_between_validations
from quark_attention.utils.logs import logger_qa

ValidationKind = Literal["step", "epoch"]
ValidationMetric = Literal["accuracy", "normalized_mae"]


@dataclass(frozen=True, kw_only=True)
class ValidationSchedule:
    """Schedule validation at optimizer steps and at the end of epochs."""

    step_interval: int | None
    min_steps_between_validations: int

    @classmethod
    def from_config(cls, experiment_config: object) -> "ValidationSchedule":
        """Read the interval and spacing options used by Products and OpenABC-D.

        Args:
            experiment_config: Resolved benchmark configuration.

        Returns:
            Validation schedule. A nonpositive interval disables step validation.
        """
        interval = getattr(experiment_config, "validate_every_steps", None)
        step_interval = int(interval) if interval is not None else None
        if step_interval is not None and step_interval <= 0:
            step_interval = None

        return cls(
            step_interval=step_interval,
            min_steps_between_validations=resolve_min_steps_between_validations(
                experiment_config=experiment_config,
                validate_every_steps=step_interval,
            ),
        )

    def step_due(self, *, global_step: int) -> bool:
        """Report whether the completed optimizer step schedules validation.

        Args:
            global_step: Number of completed optimizer steps.

        Returns:
            Whether this positive step falls on an enabled step interval.
        """
        return self.step_interval is not None and global_step > 0 and global_step % self.step_interval == 0

    def epoch_end_due(self, *, global_step: int, last_validation_step: int | None) -> bool:
        """Check whether epoch-end validation is due and log why it was skipped.

        Args:
            global_step: Number of completed optimizer steps.
            last_validation_step: Optimizer step of the previous check, if any.

        Returns:
            Whether to evaluate the validation split at the end of the epoch.
        """
        if last_validation_step is None:
            return True

        steps_since_validation = global_step - last_validation_step
        if steps_since_validation == 0:
            logger_qa.info("Skipping epoch-end validation because step %d was already validated.", last_validation_step)
            return False

        if steps_since_validation < self.min_steps_between_validations:
            logger_qa.info(
                "Skipping epoch-end validation at step %d because only %d optimizer "
                "steps elapsed since the previous validation; minimum is %d.",
                global_step,
                steps_since_validation,
                self.min_steps_between_validations,
            )
            return False

        return True


@dataclass(frozen=True)
class ValidationDecision:
    """Actions requested by a completed validation check."""

    is_best: bool
    should_stop: bool


@dataclass(kw_only=True)
class ValidationProgress:
    """Track the best validation check and the consecutive patience count.

    Accuracy selects every strict improvement and resets patience for scores
    within tolerance below the best. A tied accuracy can either reset or count
    against patience. Normalized MAE selects decreases larger
    than the tolerance and counts every other check after the initial epochs.
    Epoch-based patience instead measures elapsed training since the best check.
    """

    metric: ValidationMetric
    patience: int | None
    patience_delta: float
    patience_min_epochs: int
    patience_epochs: int | None = None
    reset_patience_on_ties: bool = True
    best_metric: float = field(init=False)
    best_epoch: int | None = field(init=False, default=None)
    best_global_step: int | None = field(init=False, default=None)
    best_kind: ValidationKind | None = field(init=False, default=None)
    last_global_step: int | None = field(init=False, default=None)
    checks_without_improvement: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.best_metric = 0.0 if self.metric == "accuracy" else float("inf")

    def epoch_patience_due(self, *, epoch: int) -> bool:
        """Check whether training has reached the latest validation deadline.

        Args:
            epoch: Number of completed training epochs.

        Returns:
            Whether the elapsed-epoch limit requires a validation check.
        """
        if self.patience_epochs is None or self.best_epoch is None:
            return False
        start = max(self.best_epoch, self.patience_min_epochs)
        return epoch - start >= self.patience_epochs

    def record(
        self,
        *,
        value: float,
        epoch: int,
        global_step: int,
        kind: ValidationKind,
    ) -> ValidationDecision:
        """Record one validation result and update selection and patience.

        Args:
            value: Measured validation accuracy or mean normalized MAE.
            epoch: One-based training epoch.
            global_step: Number of completed optimizer steps.
            kind: Whether validation was triggered by a step or an epoch.

        Returns:
            Whether to snapshot the model and whether to stop training.
        """
        self.last_global_step = global_step
        if self.metric == "accuracy":
            is_best = value > self.best_metric
            within_tolerance = self.best_metric - value <= self.patience_delta and (
                self.reset_patience_on_ties or value != self.best_metric
            )
        else:
            is_best = value + self.patience_delta < self.best_metric
            within_tolerance = False

        if is_best:
            self.best_metric = value
            self.best_epoch = epoch
            self.best_global_step = global_step
            self.best_kind = kind

        if self.patience_epochs is not None:
            return ValidationDecision(is_best=is_best, should_stop=self.epoch_patience_due(epoch=epoch))

        if is_best or within_tolerance or epoch <= self.patience_min_epochs:
            self.checks_without_improvement = 0
            return ValidationDecision(is_best=is_best, should_stop=False)

        self.checks_without_improvement += 1
        return ValidationDecision(
            is_best=False,
            should_stop=self.patience is not None and self.checks_without_improvement >= self.patience,
        )
