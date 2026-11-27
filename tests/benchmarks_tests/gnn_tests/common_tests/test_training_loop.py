"""Regressions for interleaved validation, training time, and optimizer exhaustion."""

from typing import Callable

import torch
from pytest_mock import MockerFixture
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR

from quark_attention.benchmarks.gnn.common import train, training_loop
from quark_attention.benchmarks.gnn.common.run_graph_prop import CudaMemoryProbe
from quark_attention.benchmarks.gnn.common.validation import ValidationKind, ValidationProgress, ValidationSchedule


def test_epoch_loop_uses_both_validation_cadences_and_pauses_training_time(mocker: MockerFixture) -> None:
    """Skip duplicate checks and stop immediately when step validation reaches patience."""
    logs = {"global_step": 0}
    mocker.patch.object(training_loop, "tensorboard_logs", logs)
    now = 0.0
    mocker.patch.object(train, "perf_counter", side_effect=lambda: now)
    probe = mocker.create_autospec(CudaMemoryProbe, instance=True)
    optimizer = SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    epoch_sizes = iter((4, 3, 3))
    validation_scores = iter((0.75, 0.875, 0.5))
    validation = ValidationProgress(metric="accuracy", patience=1, patience_delta=0.0, patience_min_epochs=0)

    def train_for_test(*, validation_callback: Callable[[float], bool]) -> tuple[float, bool]:
        """Consume two seconds per simulated optimizer step."""
        nonlocal now
        for _ in range(next(epoch_sizes)):
            logs["global_step"] += 1
            now += 2.0
            if validation_callback(float(logs["global_step"])):
                return float(logs["global_step"]), True
        return float(logs["global_step"]), False

    def validate_for_test(
        *,
        epoch: int,
        global_step: int,
        train_loss: float,
        train_epoch_time: float,
        validation_kind: ValidationKind,
    ) -> bool:
        """Consume five seconds for validation and saving and record the score."""
        nonlocal now
        now += 5.0
        return validation.record(
            value=next(validation_scores), epoch=epoch, global_step=global_step, kind=validation_kind
        ).should_stop

    evaluate = mocker.Mock(side_effect=validate_for_test)
    history = training_loop.run_training_epochs(
        num_epochs=4,
        optimizer=optimizer,
        scheduler=scheduler,
        train=train_for_test,
        validate=evaluate,
        validation_schedule=ValidationSchedule(step_interval=4, min_steps_between_validations=2),
        validation=validation,
        memory_probe=probe,
    )

    assert history.completed_epochs == 3
    assert history.train_epoch_times == [8.0, 6.0, 2.0]
    assert history.last_train_loss == 8.0
    assert now == 31.0
    assert validation.best_global_step == 7
    assert evaluate.call_args_list == [
        mocker.call(epoch=1, global_step=4, train_loss=4.0, train_epoch_time=8.0, validation_kind="step"),
        mocker.call(epoch=2, global_step=7, train_loss=7.0, train_epoch_time=6.0, validation_kind="epoch"),
        mocker.call(epoch=3, global_step=8, train_loss=8.0, train_epoch_time=2.0, validation_kind="step"),
    ]
    assert probe.record.call_args_list == [
        mocker.call(label=f"epoch_{epoch}_{phase}", step=epoch)
        for epoch in (1, 2, 3)
        for phase in ("start", "after_train")
    ]


def test_epoch_loop_does_no_work_after_the_learning_rate_is_exhausted(mocker: MockerFixture) -> None:
    """Leave the history empty if the finite schedule is exhausted at entry."""
    optimizer = SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 0.0)
    train_epoch = mocker.Mock()
    validate = mocker.Mock()
    memory_probe = mocker.create_autospec(CudaMemoryProbe, instance=True)
    history = training_loop.run_training_epochs(
        num_epochs=2,
        optimizer=optimizer,
        scheduler=scheduler,
        train=train_epoch,
        validate=validate,
        validation_schedule=ValidationSchedule(step_interval=None, min_steps_between_validations=0),
        validation=ValidationProgress(metric="accuracy", patience=None, patience_delta=0.0, patience_min_epochs=0),
        memory_probe=memory_probe,
    )

    assert history == training_loop.TrainingHistory()
    train_epoch.assert_not_called()
    validate.assert_not_called()
    memory_probe.record.assert_not_called()


def test_epoch_end_validation_can_stop_before_the_next_epoch(mocker: MockerFixture) -> None:
    """Respect a stop requested by epoch-end validation even without step validation."""
    mocker.patch.object(training_loop, "tensorboard_logs", {"global_step": 1})
    optimizer = SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    train_epoch = mocker.Mock(return_value=(0.25, False))
    validate = mocker.Mock(return_value=True)
    history = training_loop.run_training_epochs(
        num_epochs=2,
        optimizer=optimizer,
        scheduler=scheduler,
        train=train_epoch,
        validate=validate,
        validation_schedule=ValidationSchedule(step_interval=None, min_steps_between_validations=0),
        validation=ValidationProgress(metric="accuracy", patience=1, patience_delta=0.0, patience_min_epochs=0),
        memory_probe=mocker.create_autospec(CudaMemoryProbe, instance=True),
    )

    train_epoch.assert_called_once()
    validate.assert_called_once()
    assert validate.call_args.kwargs["validation_kind"] == "epoch"
    assert validate.call_args.kwargs["global_step"] == 1
    assert history.completed_epochs == 1
    assert history.last_train_loss == 0.25
