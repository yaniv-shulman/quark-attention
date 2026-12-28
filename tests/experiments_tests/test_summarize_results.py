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


def _write_city_run(
    tmp_path: Path,
    *,
    seed: int,
    attention_overrides: dict[str, Any] | None = None,
    revision: str = "original",
    patch: str | None = None,
    retry: bool = False,
    **overrides: object,
) -> Path:
    """Write a synthetic record with the standard City-Networks result schema.

    Args:
        tmp_path: Temporary root for the run group.
        seed: Training seed stored in the result.
        attention_overrides: Fields to replace in the per-run attention configuration.
        revision: Source revision recorded for the run.
        patch: Optional fingerprint of tracked changes in the worktree.
        retry: Write a one-seed retry in a separate group for this method.
        **overrides: Result fields to replace in the fixture.

    Returns:
        Directory containing the per-run result and configuration.
    """
    method = overrides.get("method", "quark")
    if retry:
        folder = tmp_path / f"city_networks_paris_retry_{seed}_{method}" / "run_01"
    else:
        folder = tmp_path / f"city_networks_paris_{method}" / f"run_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {
        "dataset": "city-networks",
        "city": "paris",
        "method": "quark",
        "phase": "comparison",
        "context_mode": "full_graph",
        "context_nodes": 114127,
        "padded_context_nodes": 114176 if method in ("quark", "lsh") else 114127,
        "device": "cuda",
        "split_source": "released",
        "split_sha256": "fixed-split",
        "precision": "fp32",
        "instrumented": False,
        "protocol": {"backbone": "graphgps", "chunk_length": 64, "num_epochs": 7_000},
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
    attention: dict[str, Any] = {"attn_head_size": 64, "isab_num_inducing_points": 32}
    if method in ("lsh", "quark"):
        attention["config_bucket_attention"] = {
            "config_lsh_attention": {"num_hashes": 1, "num_buckets": [64, 64]} if method == "lsh" else None,
            "config_quark_attention": {"num_bits": 10, "attention_bucket_uniformity_weight": 2.0}
            if method == "quark"
            else None,
        }
    if attention_overrides is not None:
        attention.update(attention_overrides)

    config = {
        "method": method,
        "run_seed": seed,
        "run_id": 1 if retry else seed - 51,
        "config_file": f"/checkout-{seed}/config.py",
        "git_commit_sha": revision,
        "dataset_version": "1.0",
        "graphgps_config": {"config_attention": attention},
    }
    if "graph_sha256" in result:
        config["graph_sha256"] = result["graph_sha256"]
    if patch is not None:
        config["git_worktree_diff_sha256"] = patch
    (folder / "effective_config.json").write_text(json.dumps(config))
    return folder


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


def test_city_summary_collects_a_completed_seed_from_a_retry_group(tmp_path: Path) -> None:
    """Fill a missing seed from a separate group while retaining the original failure record."""
    original = _write_city_run(tmp_path, seed=52).parent
    _write_city_run(tmp_path, seed=53)
    failed = original / "run_03"
    failed.mkdir()
    (failed / "failure.json").write_text(json.dumps({"seed": 54, "status": "out_of_memory"}))

    with pytest.raises(ValueError, match="must contain exactly seeds 52, 53, and 54"):
        summarize(tmp_path, suite="city-networks-paris", labels=("quark",))

    _write_city_run(tmp_path, seed=54, retry=True)
    row = summarize(tmp_path, suite="city-networks-paris", labels=("quark",))["quark"]
    assert list(row["seeds"]) == ["52", "53", "54"]
    assert row["test_acc"] == {"min": 0.53, "median": 0.54, "max": 0.55}
    assert (failed / "failure.json").is_file()


def test_city_summary_names_both_completed_runs_for_a_duplicate_seed(tmp_path: Path) -> None:
    """Report ambiguous results instead of choosing one completion automatically."""
    for seed in (52, 53, 54):
        original = _write_city_run(tmp_path, seed=seed)
    retry = _write_city_run(tmp_path, seed=54, retry=True)

    with pytest.raises(ValueError, match=r"quark seed 54 has multiple completed results") as error:
        summarize(tmp_path, suite="city-networks-paris", labels=("quark",))

    assert str(original / "run_result.json") in str(error.value)
    assert str(retry / "run_result.json") in str(error.value)


def test_products_summary_requires_one_group_per_method(tmp_path: Path) -> None:
    """Keep the City-Networks retry discovery scoped to City-Networks."""
    (tmp_path / "original_quark").mkdir()
    (tmp_path / "retry_quark").mkdir()

    with pytest.raises(ValueError, match=r"Expected one \*_quark directory"):
        summarize(tmp_path, suite="products", labels=("quark",))


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"phase": "smoke"}, "ordinary full-graph comparison"),
        ({"phase": "preliminary"}, "ordinary full-graph comparison"),
        ({"instrumented": True}, "ordinary full-graph comparison"),
        ({"split_sha256": "different-split"}, "disagree"),
        ({"protocol": {"backbone": "graphgps", "chunk_length": 64, "num_epochs": 1000}}, "disagree"),
        ({"protocol": {"backbone": "products", "chunk_length": 64, "num_epochs": 7_000}}, "GraphGPS backbone"),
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


@pytest.mark.parametrize(
    ("method", "setting", "value"),
    (
        ("isab", "isab_num_inducing_points", 64),
        ("lsh", "config_bucket_attention.config_lsh_attention.num_hashes", 2),
        ("lsh", "config_bucket_attention.config_lsh_attention.num_buckets", [32, 32]),
        ("quark", "config_bucket_attention.config_quark_attention.attention_bucket_uniformity_weight", 1.0),
        ("performer", "performer_num_random_features", 256),
    ),
)
def test_city_summary_rejects_mixed_effective_attention_configs(
    tmp_path: Path, method: str, setting: str, value: object
) -> None:
    """Check a retried seed's attention settings against the other seeds."""
    for seed in (52, 53, 54):
        folder = _write_city_run(tmp_path, seed=seed, method=method, retry=seed == 54)

    config_path = folder / "effective_config.json"
    config = json.loads(config_path.read_text())
    attention = config["graphgps_config"]["config_attention"]
    keys = setting.split(".")
    for key in keys[:-1]:
        attention = attention[key]
    attention[keys[-1]] = value
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=rf"{method} seeds 52 and 54.*{keys[-1]}"):
        summarize(tmp_path, suite="city-networks-paris", labels=(method,))


def test_city_summary_rejects_mixed_parameter_counts(tmp_path: Path) -> None:
    """Reject different model sizes even when all saved settings match."""
    for seed in (52, 53, 54):
        _write_city_run(tmp_path, seed=seed, model_parameters=1100 if seed == 54 else 1000)

    with pytest.raises(ValueError, match=r"quark seeds 52 and 54.*model_parameters \(1000 vs 1100\)"):
        summarize(tmp_path, suite="city-networks-paris", labels=("quark",))


def test_city_summary_reports_revisions_and_accepts_equivalent_older_fields(tmp_path: Path) -> None:
    """Treat revisions as provenance and normalize equivalent recorded defaults."""
    protocol = {"backbone": "graphgps", "chunk_length": 64, "num_epochs": 10_000, "warmup_steps_fraction": 0.01}
    for seed in (52, 53, 54):
        _write_city_run(
            tmp_path,
            seed=seed,
            method="performer",
            padded_context_nodes=114127,
            revision="updated" if seed == 54 else "original",
            attention_overrides={"performer_num_random_features": 266} if seed == 54 else None,
            protocol={**protocol, "warmup_steps": 100} if seed == 54 else protocol,
        )

    with pytest.warns(UserWarning, match=r"different source revisions.*52=original.*54=updated"):
        row = summarize(tmp_path, suite="city-networks-paris", labels=("performer",))["performer"]
    assert row["git_commit_shas"] == {"52": "original", "53": "original", "54": "updated"}


def test_city_summary_requires_per_run_metadata(tmp_path: Path) -> None:
    """Reject missing seed provenance even if a series configuration exists."""
    for seed in (52, 53, 54):
        folder = _write_city_run(tmp_path, seed=seed)
    config_path = folder / "effective_config.json"
    config_path.rename(folder.parent / config_path.name)
    with pytest.raises(ValueError, match=r"quark seed 54 requires its original per-run effective configuration"):
        summarize(tmp_path, suite="city-networks-paris", labels=("quark",))


def test_city_summary_rejects_mixed_graphs(tmp_path: Path) -> None:
    """Use the same graph across different attention methods."""
    for method in ("quark", "lsh"):
        for seed in (52, 53, 54):
            features = "different-graph" if method == "lsh" and seed == 54 else "x"
            _write_city_run(tmp_path, seed=seed, method=method, graph_sha256={"features": features})

    with pytest.raises(ValueError, match=r"quark seed 52 and lsh seed 54: graph_sha256"):
        summarize(tmp_path, suite="city-networks-paris", labels=("quark", "lsh"))


def test_city_summary_retains_effective_settings_and_reports_patch_differences(tmp_path: Path) -> None:
    """Expose reproducibility metadata while comparing results from equivalent settings."""
    for seed in (52, 53, 54):
        _write_city_run(
            tmp_path,
            seed=seed,
            graph_sha256={"features": "x"},
            patch="patch-a" if seed == 52 else "patch-b",
        )

    with pytest.warns(UserWarning, match="different tracked source patches"):
        row = summarize(tmp_path, suite="city-networks-paris", labels=("quark",))["quark"]
    assert row["graph_sha256"] == {"features": "x"}
    assert row["git_worktree_diff_sha256s"] == {"52": "patch-a", "53": "patch-b", "54": "patch-b"}
    assert (
        row["effective_model_config"]
        == json.loads((tmp_path / "city_networks_paris_quark" / "run_52" / "effective_config.json").read_text())[
            "graphgps_config"
        ]
    )
