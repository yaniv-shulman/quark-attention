"""Regression tests for benchmark validation cadence and checkpoint selection."""

from types import SimpleNamespace

import pytest

from quark_attention.benchmarks.gnn.common.validation import (
    ValidationDecision,
    ValidationKind,
    ValidationProgress,
    ValidationSchedule,
)


@pytest.mark.parametrize(
    ("interval", "expected_interval", "expected_gap"),
    [(None, None, 0), (0, None, 0), (-2, None, 0), (9, 9, 3)],
)
def test_validation_schedule_normalizes_interval_and_defaults_gap(
    interval: int | None,
    expected_interval: int | None,
    expected_gap: int,
) -> None:
    """Round the default gap up and disable step validation for nonpositive intervals."""
    schedule = ValidationSchedule.from_config(SimpleNamespace(validate_every_steps=interval))
    assert schedule.step_interval == expected_interval
    assert schedule.min_steps_between_validations == expected_gap


@pytest.mark.parametrize(("step", "due"), [(-4, False), (0, False), (3, False), (4, True), (8, True)])
def test_step_validation_only_runs_on_positive_interval_multiples(step: int, due: bool) -> None:
    """Validate only at the configured optimizer steps."""
    schedule = ValidationSchedule(step_interval=4, min_steps_between_validations=2)
    assert schedule.step_due(global_step=step) is due


@pytest.mark.parametrize(
    ("last_step", "gap", "due"),
    [(None, 2, True), (8, 0, False), (7, 2, False), (6, 2, True), (7, 0, True)],
)
def test_epoch_end_validation_respects_previous_check(
    last_step: int | None,
    gap: int,
    due: bool,
) -> None:
    """Avoid duplicate evaluation even if an explicit gap of zero allows adjacent checks."""
    schedule = ValidationSchedule.from_config(
        SimpleNamespace(validate_every_steps=4, min_steps_between_validations=gap)
    )
    assert schedule.epoch_end_due(global_step=8, last_validation_step=last_step) is due


def test_accuracy_patience_resets_for_near_best_scores_and_initial_epochs() -> None:
    """Save strict improvements and reset patience even for nearby scores below the best."""
    progress = ValidationProgress(metric="accuracy", patience=2, patience_delta=0.125, patience_min_epochs=2)
    expected = [
        (0.0, 1, False, False, 0),
        (0.75, 1, True, False, 0),
        (0.5, 2, False, False, 0),
        (0.5, 3, False, False, 1),
        (0.625, 3, False, False, 0),
        (0.75, 3, False, False, 0),
        (0.8125, 4, True, False, 0),
        (0.5, 4, False, False, 1),
        (0.5, 4, False, True, 2),
    ]
    for step, (value, epoch, is_best, should_stop, checks) in enumerate(expected, start=1):
        decision = progress.record(value=value, epoch=epoch, global_step=step, kind="epoch")
        assert decision == ValidationDecision(is_best=is_best, should_stop=should_stop)
        assert progress.checks_without_improvement == checks

    assert progress.best_metric == 0.8125
    assert progress.best_epoch == 4
    assert progress.best_global_step == 7
    assert progress.best_kind == "epoch"
    assert progress.last_global_step == 9


def test_normalized_mae_requires_a_decrease_strictly_above_delta() -> None:
    """Count ties and decreases at or below the tolerance against patience."""
    progress = ValidationProgress(metric="normalized_mae", patience=2, patience_delta=0.125, patience_min_epochs=1)
    expected: list[tuple[float, int, ValidationKind, bool, bool, int]] = [
        (1.0, 1, "step", True, False, 0),
        (0.9375, 1, "epoch", False, False, 0),
        (0.9375, 2, "step", False, False, 1),
        (0.8125, 2, "epoch", True, False, 0),
        (0.8125, 3, "step", False, False, 1),
        (0.6875, 3, "epoch", False, True, 2),
    ]
    for step, (value, epoch, kind, is_best, should_stop, checks) in enumerate(expected, start=1):
        decision = progress.record(value=value, epoch=epoch, global_step=step, kind=kind)
        assert decision == ValidationDecision(is_best=is_best, should_stop=should_stop)
        assert progress.checks_without_improvement == checks

    assert progress.best_metric == 0.8125
    assert progress.best_epoch == 2
    assert progress.best_global_step == 4
    assert progress.best_kind == "epoch"
    assert progress.last_global_step == 6


def test_disabled_patience_still_selects_best_checkpoint() -> None:
    """Continue training despite regressions and preserve the earlier best step."""
    progress = ValidationProgress(metric="accuracy", patience=None, patience_delta=0.0, patience_min_epochs=0)
    assert progress.record(value=0.75, epoch=1, global_step=3, kind="step").is_best is True
    assert progress.record(value=0.5, epoch=2, global_step=6, kind="step").should_stop is False
    assert progress.checks_without_improvement == 1
    assert progress.best_global_step == 3


def test_epoch_patience_counts_from_strict_improvement() -> None:
    """Check at the deadline and restart the clock only when accuracy improves."""
    progress = ValidationProgress(
        metric="accuracy", patience=None, patience_delta=0.1, patience_min_epochs=0, patience_epochs=50
    )
    progress.record(value=0.2, epoch=25, global_step=25, kind="epoch")
    progress.record(value=0.2, epoch=50, global_step=50, kind="epoch")
    assert not progress.epoch_patience_due(epoch=74)
    assert progress.epoch_patience_due(epoch=75)
    assert progress.record(value=0.21, epoch=75, global_step=75, kind="epoch").is_best
    assert not progress.epoch_patience_due(epoch=124)
    assert progress.record(value=0.205, epoch=125, global_step=125, kind="epoch").should_stop
    assert progress.best_epoch == 75


def test_accuracy_ties_can_count_against_check_patience() -> None:
    """Count validation checks while preserving the first checkpoint at a tied accuracy."""
    progress = ValidationProgress(
        metric="accuracy", patience=2, patience_delta=0, patience_min_epochs=0, reset_patience_on_ties=False
    )
    assert progress.record(value=0.5, epoch=1, global_step=1, kind="epoch").is_best
    assert not progress.record(value=0.5, epoch=100, global_step=100, kind="epoch").should_stop
    assert progress.record(value=0.5, epoch=200, global_step=200, kind="epoch").should_stop
    assert progress.best_global_step == 1
