import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    persist_experiment_results,
    save_best_model_checkpoint,
    save_effective_config,
    save_run_result,
)


@dataclass
class _NestedConfig:
    """Small dataclass used to exercise config serialization."""

    value: int


def test_save_best_model_checkpoint_writes_state_and_metadata(tmp_path) -> None:
    """Best-model checkpoint persistence stores weights and JSON-safe metadata."""
    checkpoint_path = tmp_path / "run_01" / "best_model_checkpoint.pt"
    state_dict = {"linear.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)}

    save_best_model_checkpoint(
        checkpoint_path=checkpoint_path,
        model_state_dict=state_dict,
        metadata={
            "best_val_metric": torch.tensor(0.75),
            "run_dir": checkpoint_path.parent,
        },
    )

    assert checkpoint_path.exists()
    assert not checkpoint_path.with_name("best_model_checkpoint.pt.tmp").exists()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert torch.equal(checkpoint["model_state_dict"]["linear.weight"], state_dict["linear.weight"])
    assert checkpoint["metadata"]["best_val_metric"] == 0.75
    assert checkpoint["metadata"]["run_dir"] == checkpoint_path.parent.as_posix()


def test_save_run_result_writes_json_safe_values(tmp_path: Path) -> None:
    """Per-run result persistence writes a standalone JSON result file."""
    run_result_path = tmp_path / "run_01" / "run_result.json"

    save_run_result(
        run_result_path=run_result_path,
        result={
            "run_id": 1,
            "test_acc": torch.tensor(0.8),
            "epochs_trained": 100,
        },
    )

    with open(run_result_path) as handle:
        result = json.load(handle)

    assert result == {
        "epochs_trained": 100,
        "run_id": 1,
        "test_acc": 0.800000011920929,
    }
    assert run_result_path.read_text() == json.dumps(result, indent=2, sort_keys=True) + "\n"
    assert not run_result_path.with_name("run_result.json.tmp").exists()


def test_save_effective_config_writes_dataclasses_and_paths(tmp_path) -> None:
    """Effective config persistence writes nested dataclasses as JSON."""
    effective_config_path = tmp_path / "effective_config.json"

    save_effective_config(
        effective_config_path=effective_config_path,
        config={
            "path": tmp_path,
            "nested": _NestedConfig(value=7),
            "tensor": torch.tensor(3.0),
        },
    )

    with open(effective_config_path) as handle:
        result = json.load(handle)

    assert result == {
        "nested": {"value": 7},
        "path": tmp_path.as_posix(),
        "tensor": 3.0,
    }


def test_persist_experiment_results_updates_partial_aggregate(tmp_path) -> None:
    """Aggregate CSV/statistics are valid after each completed run."""
    first_result = {"run_id": 1, "test_acc": 0.81, "epochs_trained": 98}
    second_result = {"run_id": 2, "test_acc": 0.83, "epochs_trained": 100}

    persist_experiment_results(
        experiment_dir=tmp_path,
        experiment_name="example_experiment",
        results=[first_result],
        expected_runs=3,
    )

    results_df = pd.read_csv(tmp_path / "all_run_results.csv")
    assert results_df.to_dict(orient="records") == [first_result]
    summary_text = (tmp_path / "summary_stats.txt").read_text()
    assert "over 1/3 completed runs" in summary_text

    persist_experiment_results(
        experiment_dir=tmp_path,
        experiment_name="example_experiment",
        results=[first_result, second_result],
        expected_runs=3,
    )

    results_df = pd.read_csv(tmp_path / "all_run_results.csv")
    assert results_df.to_dict(orient="records") == [first_result, second_result]
    summary_text = (tmp_path / "summary_stats.txt").read_text()
    assert "over 2/3 completed runs" in summary_text
