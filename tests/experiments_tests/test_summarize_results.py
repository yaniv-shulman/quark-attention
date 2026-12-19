"""Check experiment result aggregation on small fixtures."""

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.summarize_results import summarize


def test_openabc_d_diagnostic_seed_only_excluded_from_timing(tmp_path: Path) -> None:
    """Aggregate task metrics and memory across seeds and time without diagnostics."""
    for seed, seconds in ((52, 150), (53, 100), (54, 102)):
        label = "quark_seed52_diagnostics" if seed == 52 else "quark"
        folder = tmp_path / f"run_{label}" / f"run_{seed}"
        folder.mkdir(parents=True)
        result = {
            "seed": seed,
            "train_seconds_per_100_steps": seconds,
            "validation_seconds_per_pass": seconds / 2,
            "model_parameters": 1000,
            "gpu_memory_peak_allocated_max_mib": 1024 if seed == 52 else 512,
            "val_mean_normalized_mae": seed / 100,
            "test_mean_normalized_mae": seed / 100,
            "test_node_count_mae": seed,
            "test_delay_mae": seed,
        }
        (folder / "run_result.json").write_text(json.dumps(result))
    result = summarize(tmp_path, suite="openabc-d", labels=("quark",))["quark"]
    assert result["train_seconds_per_100_steps"] == 101
    assert result["peak_allocated_gib"] == 1.0
    assert result["test_delay_mae"] == {"min": 52, "median": 53, "max": 54}


def _write_city_run(tmp_path: Path, *, seed: int, **overrides: object) -> None:
    """Write a synthetic record with the standard City-Networks result schema.

    Args:
        tmp_path: Temporary root for the run group.
        seed: Training seed stored in the result.
        **overrides: Result fields to replace in the fixture.
    """
    method = overrides.get("method", "quark")
    folder = tmp_path / f"city_networks_paris_{method}" / f"run_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "dataset": "city-networks",
        "city": "paris",
        "method": "quark",
        "phase": "comparison",
        "context_mode": "full_graph",
        "context_nodes": 114127,
        "padded_context_nodes": 114176,
        "device": "cuda",
        "split_source": "released",
        "split_sha256": "fixed-split",
        "precision": "fp32",
        "instrumented": False,
        "protocol": {"num_epochs": 500},
        "seed": seed,
        "train_epoch_time_avg_seconds": (seed - 50) * 2,
        "validation_seconds_per_pass": seed - 50,
        "model_parameters": 1000,
        "gpu_memory_peak_allocated_max_mib": (seed - 50) * 512,
        "val_acc": seed / 100,
        "test_acc": (seed + 1) / 100,
    }
    result.update(overrides)
    (folder / "run_result.json").write_text(json.dumps(result))


def test_city_summary_keeps_exact_seed_scores_and_timing(tmp_path: Path) -> None:
    """Summarize the three fixed-split classification runs and preserve raw scores."""
    for seed in (52, 53, 54):
        _write_city_run(tmp_path, seed=seed)
    row = summarize(tmp_path, suite="city-networks-paris", labels=("quark",))["quark"]
    assert row["val_acc"] == {"min": 0.52, "median": 0.53, "max": 0.54}
    assert row["test_acc"] == {"min": 0.53, "median": 0.54, "max": 0.55}
    assert row["train_epoch_time_avg_seconds"] == 6
    assert row["validation_seconds_per_pass"] == 3
    assert row["peak_allocated_gib"] == 2
    assert row["seeds"] == {
        "52": {"val_acc": 0.52, "test_acc": 0.53},
        "53": {"val_acc": 0.53, "test_acc": 0.54},
        "54": {"val_acc": 0.54, "test_acc": 0.55},
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"phase": "smoke"}, "ordinary full-graph comparison"),
        ({"phase": "preliminary"}, "ordinary full-graph comparison"),
        ({"instrumented": True}, "ordinary full-graph comparison"),
        ({"split_sha256": "different-split"}, "disagree"),
        ({"protocol": {"num_epochs": 1000}}, "disagree"),
    ),
)
def test_city_summary_rejects_incomparable_runs(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    """Refuse to combine a smoke run, diagnostics or a mismatched split or protocol."""
    _write_city_run(tmp_path, seed=52)
    _write_city_run(tmp_path, seed=53)
    _write_city_run(tmp_path, seed=54, **changes)
    with pytest.raises(ValueError, match=message):
        summarize(tmp_path, suite="city-networks-paris", labels=("quark",))


def test_graphgps_summary_compares_same_graph_with_method_specific_padding(tmp_path: Path) -> None:
    """Combine Performer and QuARK results when only the kernel padding differs.

    Args:
        tmp_path: Temporary root for the saved GraphGPS seed results.
    """
    protocol = {"backbone": "graphgps", "chunk_length": 64, "num_epochs": 10_000}
    for seed in (52, 53, 54):
        _write_city_run(tmp_path, seed=seed, method="performer", padded_context_nodes=114127, protocol=protocol)
        _write_city_run(tmp_path, seed=seed, protocol=protocol)
    result = summarize(tmp_path, suite="city-networks-paris", labels=("performer", "quark"))
    assert result["performer"]["context_nodes"] == result["quark"]["context_nodes"] == 114127
    assert result["performer"]["padded_context_nodes"] == 114127
    assert result["quark"]["padded_context_nodes"] == 114176
    _write_city_run(tmp_path, seed=54, padded_context_nodes=114127, protocol=protocol)
    with pytest.raises(ValueError, match="inconsistent GraphGPS padding"):
        summarize(tmp_path, suite="city-networks-paris", labels=("performer", "quark"))
