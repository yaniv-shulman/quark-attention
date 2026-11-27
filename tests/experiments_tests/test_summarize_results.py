"""Check experiment result aggregation on small fixtures."""

import json
from pathlib import Path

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
