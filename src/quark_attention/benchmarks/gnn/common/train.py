from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from math import ceil, cos, pi
from time import perf_counter
from typing import Any, Iterator, List, Optional, Sequence

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from quark_attention.utils import tensorboard_logger
from quark_attention.utils.logs import logger_qa


class TrainingEpochTimer:
    """Measure training-loop time while excluding interleaved validation."""

    def __init__(self) -> None:
        self._started_at: Optional[float] = perf_counter()
        self._elapsed: float = 0.0

    def elapsed_seconds(self) -> float:
        """
        Returns:
            Seconds accumulated outside validation pauses.
        """
        if self._started_at is None:
            return self._elapsed

        return self._elapsed + (perf_counter() - self._started_at)

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Pause the training timer for one validation check.

        Yields:
            Control while the timer is paused.

        Raises:
            RuntimeError: If the timer is already paused.
        """
        if self._started_at is None:
            raise RuntimeError("Training epoch timer is already paused.")

        self._elapsed = self.elapsed_seconds()
        self._started_at = None

        try:
            yield
        finally:
            self._started_at = perf_counter()


def summarize_training_timing(
    *,
    train_epoch_times: Sequence[float],
    validation_pass_times: Sequence[float],
    optimizer_steps: int,
) -> dict[str, float | int]:
    """Summarize separate training and validation timers for a completed run.

    Args:
        train_epoch_times: Training-loop durations excluding validation checks.
        validation_pass_times: Evaluation durations, excluding checkpoint writes.
        optimizer_steps: Number of optimizer updates completed in the run.

    Returns:
        Timing totals, counts, rates, and the legacy average fields.
    """
    train_seconds = sum(train_epoch_times, start=0.0)
    validation_seconds = sum(validation_pass_times, start=0.0)
    validation_passes = len(validation_pass_times)
    seconds_per_pass = validation_seconds / validation_passes if validation_passes else 0.0

    return {
        "train_seconds": train_seconds,
        "optimizer_steps": optimizer_steps,
        "train_seconds_per_100_steps": (100.0 * train_seconds / optimizer_steps if optimizer_steps else 0.0),
        "validation_seconds": validation_seconds,
        "validation_passes": validation_passes,
        "validation_seconds_per_pass": seconds_per_pass,
        "train_epoch_time_avg_seconds": (train_seconds / len(train_epoch_times) if train_epoch_times else 0.0),
        "validation_epoch_time_avg_seconds": seconds_per_pass,
    }


@dataclass
class ContextLengthStats:
    """Accumulate exact unpadded context lengths without retaining observations."""

    count: int = 0
    total_nodes: int = 0
    max_nodes: int = 0

    def update(self, *, batch: Any) -> None:
        """Observe a CPU batch before device transfer or attention padding.

        Args:
            batch: A packed PyG graph batch or a sampled Products subgraph.

        Raises:
            ValueError: If graph boundaries are not on CPU or counts are invalid.
        """
        ptr: Optional[torch.Tensor] = getattr(batch, "ptr", None)
        lengths: List[int]

        if ptr is None:
            lengths = [batch.num_nodes]
        else:
            if ptr.device.type != "cpu":
                raise ValueError("Context lengths must be recorded before device transfer.")

            boundaries: List[int] = ptr.tolist()
            lengths = [right - left for left, right in zip(boundaries, boundaries[1:])]

        for length in lengths:
            if type(length) is not int or length < 0:
                raise ValueError("Context node counts must be non-negative integers.")

            if length == 0:
                continue

            self.count += 1
            self.total_nodes += length
            self.max_nodes = max(self.max_nodes, length)

    def log(self, *, phase: str, global_step: int) -> None:
        """Write one summary to the ordinary experiment log.

        Args:
            phase: Training or evaluation pass name.
            global_step: Training step identifying the completed pass.
        """
        if self.count > 0:
            logger_qa.info(
                "%s attention contexts at step %d: count=%d, mean_nodes=%.2f, max_nodes=%d",
                phase,
                global_step,
                self.count,
                self.total_nodes / self.count,
                self.max_nodes,
            )


def resolve_min_steps_between_validations(
    *,
    experiment_config: Any,
    validate_every_steps: Optional[int],
) -> int:
    """
    Resolve the minimum optimizer-step gap between validation checks.

    Args:
        experiment_config: Experiment configuration with optional `min_steps_between_validations` and
            `min_steps_between_validations_fraction` fields.
        validate_every_steps: Optional configured step-validation interval.

    Returns:
        Minimum number of optimizer steps required between validation checks.

    Raises:
        ValueError: If the explicit or fractional spacing setting is negative.
    """
    explicit_steps: Optional[int] = getattr(
        experiment_config,
        "min_steps_between_validations",
        None,
    )

    if explicit_steps is not None:
        min_steps: int = int(explicit_steps)

        if min_steps < 0:
            raise ValueError("min_steps_between_validations must be non-negative.")

        return min_steps

    if validate_every_steps is None:
        return 0

    fraction: float = float(getattr(experiment_config, "min_steps_between_validations_fraction", 0.25))

    if fraction < 0:
        raise ValueError("min_steps_between_validations_fraction must be non-negative.")

    return max(1, int(ceil(validate_every_steps * fraction)))


def bf16_amp_autocast(
    *,
    device: torch.device,
    enabled: bool,
) -> AbstractContextManager:
    """
    Return the official mixed-precision context for experiment forward/loss work.

    BF16 autocast/AMP is the only supported mixed-precision mode for experiments. Backward and optimizer steps should
    run outside this context. CUDA BF16-capable hardware is the intended target; CPU BF16 autocast is used only by tests
    as a smoke fallback.

    Args:
        device: Device used by the experiment.
        enabled: Whether BF16 AMP should be enabled.

    Returns:
        A torch autocast context manager.
    """
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=enabled,
    )


def log_step_to_tensorboard(
    log_to_tensorboard: bool,
    tensorboard_log_steps: int,
    global_step: int,
) -> bool:
    """
    Decide whether to log this step to TensorBoard.

    Args:
        log_to_tensorboard: Whether logging is enabled.
        tensorboard_log_steps: Step interval for logging.
        global_step: Current global step.

    Returns:
        True when the runner should emit step logs.
    """
    return (
        tensorboard_log_steps > 0
        and log_to_tensorboard
        and (global_step % tensorboard_log_steps == tensorboard_log_steps - 1)
        and tensorboard_logger.writer is not None
    )


def learning_rate_is_zero(
    *,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
) -> bool:
    """
    Return true when every scheduled optimizer learning rate has reached zero.

    Training loops use this as a guard before starting the next update. That
    avoids additional forward/backward passes, optimizer steps, scheduler steps,
    and global-step increments once a finite schedule is exhausted.
    """
    if scheduler is not None:
        num_training_steps = getattr(scheduler, "_quark_num_training_steps", None)

        if num_training_steps is not None:
            return int(scheduler.last_epoch) >= int(num_training_steps)

        return all(float(lr) <= 0.0 for lr in scheduler.get_last_lr())

    return all(float(group.get("lr", 0.0)) <= 0.0 for group in optimizer.param_groups)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
) -> LRScheduler:
    """
    Build a linear-warmup plus cosine-decay scheduler.

    Args:
        optimizer: Optimizer to schedule.
        num_warmup_steps: Number of warmup steps.
        num_training_steps: Total number of training steps.
        last_epoch: Last epoch index when resuming.

    Returns:
        The learning-rate scheduler.
    """
    if num_training_steps <= 0:
        raise ValueError("num_training_steps must be positive.")

    num_warmup_steps = max(0, int(num_warmup_steps))

    def lr_lambda(current_step: int) -> float:
        if current_step >= num_training_steps:
            return 0.0

        if num_warmup_steps >= num_training_steps:
            return float(current_step) / float(max(1, num_training_steps))

        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))

        decay_steps = max(1, num_training_steps - num_warmup_steps)
        progress = float(current_step - num_warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + cos(pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)
    scheduler._quark_num_training_steps = int(num_training_steps)  # type: ignore[attr-defined]
    return scheduler
