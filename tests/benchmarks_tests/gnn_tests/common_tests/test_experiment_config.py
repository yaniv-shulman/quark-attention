"""Regression tests for the shared options of the three benchmark entry points."""

from pathlib import Path
from typing import Callable, Sequence

import pytest

from quark_attention.benchmarks.gnn.common.experiment_config import ExperimentConfig
from quark_attention.benchmarks.gnn.run_scripts import (
    run_malnet_tiny_exp,
    run_openabc_d_ml_ready_exp,
    run_products_exp,
)


@pytest.mark.parametrize(
    ("get_config", "default_patience", "default_wait"),
    [
        (run_malnet_tiny_exp.get_experiment_config, 12, 0.5),
        (run_openabc_d_ml_ready_exp.get_experiment_config, 6, 0.4),
        (run_products_exp.get_experiment_config, 7, 0.5),
    ],
)
def test_shared_overrides_preserve_defaults_in_other_invocations(
    get_config: Callable[[Sequence[str] | None], ExperimentConfig],
    default_patience: int,
    default_wait: float,
) -> None:
    """Apply zero and explicit overrides without leaking them through the module cache."""
    before = get_config([])
    selected = get_config(
        [
            "--num-experiments",
            "2",
            "--num-epochs",
            "3",
            "--seed",
            "0",
            "--disable-early-stopping",
            "--patience",
            "4",
            "--patience-delta",
            "0",
            "--patience-min-epochs",
            "0",
            "--patience-min-epoch-fraction",
            "0",
            "--use-bf16-amp",
            "--disable-tqdm",
            "--disable-tensorboard",
            "--experiments-dir",
            "relative results",
            "--unique-postfix",
            "test-series",
        ]
    )
    after = get_config([])

    assert selected.num_experiments == 2
    assert selected.num_epochs == 3
    assert selected.seed == 0
    assert selected.patience is None
    assert selected.patience_delta == 0
    assert selected.patience_min_epochs == 0
    assert selected.patience_min_epoch_fraction == 0
    assert selected.use_bf16_amp is True
    assert selected.disable_tqdm is True
    assert selected.log_to_tensorboard_global is False
    assert selected.tensorboard_log_steps == 0
    assert selected.experiments_dir == Path("relative results").absolute()
    assert selected.unique_postfix == "test-series"
    assert selected.dataset_name == before.dataset_name == after.dataset_name
    assert selected.experiment_base_name == before.experiment_base_name == after.experiment_base_name
    assert after.patience == before.patience == default_patience
    assert after.patience_min_epoch_fraction == before.patience_min_epoch_fraction == default_wait
    for name in (
        "num_experiments",
        "num_epochs",
        "seed",
        "patience_delta",
        "patience_min_epochs",
        "use_bf16_amp",
        "disable_tqdm",
        "log_to_tensorboard_global",
        "tensorboard_log_steps",
        "experiments_dir",
        "unique_postfix",
    ):
        assert getattr(after, name) == getattr(before, name)
