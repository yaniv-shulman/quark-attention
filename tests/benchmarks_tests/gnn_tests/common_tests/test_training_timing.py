"""Tests for benchmark timing with interleaved validation."""

import pytest

from quark_attention.benchmarks.gnn.common import train


def test_training_epoch_timer_excludes_validation_and_saving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep training time frozen while evaluation and checkpointing run."""
    now = 10.0
    monkeypatch.setattr(train, "perf_counter", lambda: now)
    timer = train.TrainingEpochTimer()

    now += 3.0
    with timer.paused():
        now += 2.0  # Evaluate.
        now += 1.0  # Save the checkpoint.
        assert timer.elapsed_seconds() == 3.0
    now += 4.0
    with timer.paused():
        now += 5.0
    now += 1.0

    assert timer.elapsed_seconds() == 8.0


def test_summarize_training_timing_uses_steps_and_passes() -> None:
    """Normalize by actual updates and evaluations, not the number of epochs."""
    assert train.summarize_training_timing(
        train_epoch_times=[10.0, 6.0],
        validation_pass_times=[1.0, 3.0, 2.0],
        optimizer_steps=40,
    ) == {
        "train_seconds": 16.0,
        "optimizer_steps": 40,
        "train_seconds_per_100_steps": 40.0,
        "validation_seconds": 6.0,
        "validation_passes": 3,
        "validation_seconds_per_pass": 2.0,
        "train_epoch_time_avg_seconds": 8.0,
        "validation_epoch_time_avg_seconds": 2.0,
    }


def test_summarize_training_timing_handles_no_steps_or_passes() -> None:
    """Keep rates defined when no training or validation has run."""
    timing = train.summarize_training_timing(train_epoch_times=[], validation_pass_times=[], optimizer_steps=0)

    assert all(value == 0 for value in timing.values())
