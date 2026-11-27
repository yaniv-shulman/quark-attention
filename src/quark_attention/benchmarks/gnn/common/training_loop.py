"""Epoch orchestration for benchmarks that validate at steps and epoch boundaries."""

from dataclasses import dataclass, field
from typing import Callable, Protocol

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from quark_attention.benchmarks.gnn.common.run_graph_prop import CudaMemoryProbe
from quark_attention.benchmarks.gnn.common.train import TrainingEpochTimer, learning_rate_is_zero
from quark_attention.benchmarks.gnn.common.validation import ValidationKind, ValidationProgress, ValidationSchedule
from quark_attention.utils.logs import logger_qa
from quark_attention.utils.tensorboard_logger import tensorboard_logs


class TrainEpoch(Protocol):
    """Train one epoch and stop early if an optimizer-step check requests it."""

    def __call__(self, *, validation_callback: Callable[[float], bool]) -> tuple[float, bool]: ...


class CheckValidation(Protocol):
    """Evaluate the validation split and report whether to stop training."""

    def __call__(
        self,
        *,
        epoch: int,
        global_step: int,
        train_loss: float,
        train_epoch_time: float,
        validation_kind: ValidationKind,
    ) -> bool: ...


@dataclass
class TrainingHistory:
    """Completed training epochs, including an epoch stopped by validation."""

    completed_epochs: int = 0
    last_train_loss: float = 0.0
    train_epoch_times: list[float] = field(default_factory=list)


def run_training_epochs(
    *,
    num_epochs: int,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    train: TrainEpoch,
    validate: CheckValidation,
    validation_schedule: ValidationSchedule,
    validation: ValidationProgress,
    memory_probe: CudaMemoryProbe,
) -> TrainingHistory:
    """Run training epochs with optional interleaved validation.

    Args:
        num_epochs: Maximum number of training epochs.
        optimizer: Optimizer used by the training callback.
        scheduler: Its finite learning-rate schedule.
        train: Benchmark-specific epoch training function.
        validate: Benchmark-specific validation and checkpoint function. It records the completed check in validation.
        validation_schedule: Rules for scheduling optimizer-step and epoch-end checks.
        validation: Validation progress used to avoid repeating recent checks.
        memory_probe: Recorder for epoch-start and post-training memory samples.

    Returns:
        Epoch count, last training loss, and epoch durations excluding validation
        and checkpointing.
    """
    history = TrainingHistory()
    for epoch in range(1, num_epochs + 1):
        if learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler):
            logger_qa.info(
                "Stopping training before epoch %d because learning rate schedule is exhausted.",
                epoch,
            )
            break

        logger_qa.info("\n--- Epoch %d/%d", epoch, num_epochs)
        memory_probe.record(label=f"epoch_{epoch}_start", step=epoch)
        epoch_timer = TrainingEpochTimer()

        def validate_at_step(train_loss: float) -> bool:
            """Pause training timing for a scheduled step validation."""
            global_step = int(tensorboard_logs["global_step"])
            if not validation_schedule.step_due(global_step=global_step):
                return False

            with epoch_timer.paused():
                return validate(
                    epoch=epoch,
                    global_step=global_step,
                    train_loss=train_loss,
                    train_epoch_time=epoch_timer.elapsed_seconds(),
                    validation_kind="step",
                )

        train_loss, stopped_during_train = train(validation_callback=validate_at_step)
        train_epoch_time = epoch_timer.elapsed_seconds()
        memory_probe.record(label=f"epoch_{epoch}_after_train", step=epoch)

        history.train_epoch_times.append(train_epoch_time)
        history.completed_epochs = epoch
        history.last_train_loss = train_loss
        if stopped_during_train:
            break

        global_step = int(tensorboard_logs["global_step"])
        if validation_schedule.epoch_end_due(
            global_step=global_step,
            last_validation_step=validation.last_global_step,
        ) and validate(
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            train_epoch_time=train_epoch_time,
            validation_kind="epoch",
        ):
            break

    return history
