"""Test the shared experiment entry point against real serialized run artifacts."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from pytest_mock import MockerFixture

from quark_attention.benchmarks.gnn.common import experiment_series
from quark_attention.benchmarks.gnn.common.experiment_config import ExperimentConfig


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    """Create a benchmark config with a source file and two fixed seeds."""
    cfg = ExperimentConfig("fixture_config")
    cfg.config_file = tmp_path / "benchmark_settings.py"
    cfg.config_file.write_text('dataset_name = "fixture"\n')
    cfg.experiment_base_name = "quark"
    cfg.unique_postfix = "regression"
    cfg.experiments_dir = tmp_path / "experiments"
    cfg.num_experiments = 2
    cfg.seed = 52
    return cfg


@pytest.mark.parametrize(("cuda_available", "device_name"), [(False, "cpu"), (True, "cuda:0")])
def test_series_reseeds_and_persists_each_completed_run(
    config: ExperimentConfig,
    mocker: MockerFixture,
    tmp_path: Path,
    cuda_available: bool,
    device_name: str,
) -> None:
    """Pass the one-based run directories, selected device, and exact seeds to each job."""
    mocker.patch.object(experiment_series, "setup_local_logging")
    mocker.patch.object(torch.cuda, "is_available", return_value=cuda_available)
    set_device = mocker.patch.object(torch.cuda, "set_device")
    seed_cuda = mocker.patch.object(torch.cuda, "manual_seed_all")
    seed_torch = mocker.patch.object(torch, "manual_seed")
    seed_numpy = mocker.patch.object(experiment_series.np.random, "seed")
    destination = tmp_path / "experiments" / "quark_regression"

    def run(**kwargs: Any) -> dict[str, float]:
        """Require persistence of the previous run before starting the next seed."""
        if kwargs["experiment_dir"].name == "run_02":
            assert "1/2 completed runs" in (destination / "summary_stats.txt").read_text()
        assert seed_torch.call_args == seed_numpy.call_args
        return {"test_acc": 0.75}

    def effective_config(
        *,
        experiment_config: ExperimentConfig,
        run_id: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Expose a subset of the series and run-specific settings."""
        return {"base_seed": experiment_config.seed, "run_id": run_id, "run_seed": seed}

    runner = mocker.Mock(side_effect=run)
    experiment_series.run_experiment_series(config=config, run_experiment=runner, effective_config=effective_config)

    device = torch.device(device_name)
    if cuda_available:
        set_device.assert_called_once_with(device)
        assert seed_cuda.call_args_list == [mocker.call(52), mocker.call(53)]
    else:
        set_device.assert_not_called()
        seed_cuda.assert_not_called()

    assert seed_torch.call_args_list == seed_numpy.call_args_list == [mocker.call(52), mocker.call(53)]
    assert (destination / config.config_file.name).read_text() == config.config_file.read_text()
    assert json.loads((destination / "effective_config.json").read_text()) == {
        "base_seed": 52,
        "run_id": None,
        "run_seed": None,
    }
    for run_id, seed in ((1, 52), (2, 53)):
        run_dir = destination / f"run_{run_id:02d}"
        assert runner.call_args_list[run_id - 1] == mocker.call(
            experiment_dir=run_dir,
            experiment_config=config,
            device=device,
            best_model_checkpoint_path=run_dir / "best_model_checkpoint.pt",
        )
        assert json.loads((run_dir / "run_result.json").read_text()) == {
            "test_acc": 0.75,
            "run_id": run_id,
            "seed": seed,
        }
        assert json.loads((run_dir / "effective_config.json").read_text()) == {
            "base_seed": 52,
            "run_id": run_id,
            "run_seed": seed,
        }


def test_series_keeps_partial_results_when_the_next_run_fails(
    config: ExperimentConfig,
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    """Keep completed run output available even if a later seed raises."""
    mocker.patch.object(experiment_series, "setup_local_logging")
    mocker.patch.object(torch.cuda, "is_available", return_value=False)
    mocker.patch.object(torch, "manual_seed")
    mocker.patch.object(experiment_series.np.random, "seed")
    runner = mocker.Mock(side_effect=[{"test_acc": 0.8}, RuntimeError("training failed")])

    with pytest.raises(RuntimeError, match="training failed"):
        experiment_series.run_experiment_series(config=config, run_experiment=runner)

    destination = tmp_path / "experiments" / "quark_regression"
    assert (destination / "run_01" / "run_result.json").is_file()
    assert not (destination / "run_02" / "run_result.json").exists()
    assert not (destination / "effective_config.json").exists()
    assert not (destination / "run_01" / "effective_config.json").exists()
    assert pd.read_csv(destination / "all_run_results.csv").to_dict(orient="records") == [
        {"test_acc": 0.8, "run_id": 1, "seed": 52}
    ]
