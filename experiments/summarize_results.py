"""Aggregate the paper's benchmark and ablation runs across seeds."""

import argparse
import json
import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from typing import Any

from quark_attention.context.context import get_out_dir

METHODS = (
    "quark",
    "lsh",
    "performer",
    "linear_transformer",
    "efficient_attention",
    "isab",
)

ABLATIONS = (
    "quark_sorted_chunk",
    "quark_bucket_summary_projected",
    "quark_detached_samples",
    "quark_frozen_router",
)

ROUTER_SHARING_ABLATIONS = (
    "quark_layerwise_param_matched",
    "quark_shared_wide",
    "quark_layerwise",
)

CITY_SUITES = {f"city-networks-{city}": city for city in ("paris", "shanghai", "la", "london")}

SUITE_METHODS = {
    "malnet-tiny": METHODS,
    "openabc-d": METHODS,
    "products": METHODS,
    "malnet-ablations": ABLATIONS,
    "malnet-router-sharing": ("quark", *ROUTER_SHARING_ABLATIONS),
    **dict.fromkeys(CITY_SUITES, METHODS),
}

ACCURACY = ("val_acc", "test_acc")

REGRESSION = (
    "val_mean_normalized_mae",
    "test_mean_normalized_mae",
    "test_node_count_mae",
    "test_delay_mae",
)


def _load_results(
    run_set: Path, label: str, *, allow_multiple_groups: bool = False
) -> list[tuple[Path, dict[str, Any]]]:
    """
    Read saved seed results for one launcher label.

    Args:
        run_set: Directory printed by the experiment launcher.
        label: Run group suffix.
        allow_multiple_groups: Include completed seeds from separate groups with the same suffix.

    Returns:
        Result paths and their saved metrics, ordered by run path.

    Raises:
        ValueError: If no group matches the label or multiple groups match when only one is allowed.
    """
    groups = [group for group in run_set.glob(f"*_{label}") if group.is_dir()]

    if len(groups) == 0 or (not allow_multiple_groups and len(groups) != 1):
        expected = "at least one" if allow_multiple_groups else "one"
        raise ValueError(f"Expected {expected} *_{label} directory in {run_set}, found {len(groups)}.")

    paths = sorted(path for group in groups for path in group.glob("run_*/run_result.json"))
    return [(path, json.loads(path.read_text())) for path in paths]


def _city_protocol_signature(
    run: Mapping[str, object], *, config: Mapping[str, Any], city: str, label: str
) -> dict[str, object]:
    """Validate a City-Networks result and extract its shared comparison settings.

    Args:
        run: One seed's result loaded from a run-result JSON file.
        config: The seed's effective configuration.
        city: Expected City-Networks graph name.
        label: Expected attention method for this run group.

    Returns:
        Split checksum, full context length, shared protocol, device type, and GPU name.
        The method's padded length is validated separately.

    Raises:
        ValueError: If the run is not a comparable full-graph result, lacks provenance,
            or has inconsistent GraphGPS padding.
    """
    identity = f"{label} seed {run.get('seed')}"

    if (
        run.get("dataset") != "city-networks"
        or run.get("city") != city
        or run.get("method") != label
        or run.get("phase") != "comparison"
        or run.get("context_mode") != "full_graph"
        or run.get("split_source") != "released"
        or run.get("precision") != "fp32"
        or run.get("instrumented") is not False
    ):
        raise ValueError(f"{identity} must be an ordinary full-graph comparison run for {city}.")

    split = run.get("split_sha256")
    nodes = run.get("context_nodes")
    padded = run.get("padded_context_nodes")
    protocol = run.get("protocol")

    if split is None or not isinstance(protocol, dict):
        raise ValueError(f"{identity} lacks City-Networks split or protocol provenance.")

    if protocol.get("backbone") != "graphgps":
        raise ValueError(f"{identity} must use the GraphGPS backbone.")

    chunk = protocol.get("chunk_length")

    if not isinstance(nodes, int) or nodes < 1 or not isinstance(chunk, int) or chunk < 1:
        raise ValueError(f"{identity} lacks GraphGPS context or chunk length.")

    expected = nodes + (-nodes % chunk) if label in ("quark", "lsh") else nodes

    if padded != expected:
        raise ValueError(f"{identity} has inconsistent GraphGPS padding for its full-graph context.")

    protocol = protocol.copy()

    if "warmup_steps" not in protocol and "num_epochs" in protocol:
        protocol["warmup_steps"] = int(protocol["num_epochs"] * protocol.get("warmup_steps_fraction", 0))

    recorded_settings = {key: config[key] for key in protocol if key in config}
    result_settings = {key: protocol[key] for key in recorded_settings}

    if recorded_settings != result_settings:
        differences = ", ".join(_setting_differences(result_settings, recorded_settings))

        raise ValueError(
            f"{identity} has different shared settings in run_result.json and effective_config.json: {differences}."
        )

    graph_sha256 = config.get("graph_sha256")
    if graph_sha256 != run.get("graph_sha256"):
        raise ValueError(f"{identity} has different graph fingerprints in run_result.json and effective_config.json.")

    return {
        "dataset_version": config.get("dataset_version"),
        "graph_sha256": graph_sha256,
        "split_sha256": split,
        "context_nodes": nodes,
        "protocol": protocol,
        "device": run.get("device"),
        "gpu": run.get("gpu"),
    }


def _city_effective_config(result_path: Path, *, label: str, seed: int) -> dict[str, Any]:
    """Read and identify the per-seed configuration beside a result.

    Args:
        result_path: Path to one seed's result JSON.
        label: Expected attention method.
        seed: Expected training seed.

    Returns:
        The saved effective configuration for this seed.

    Raises:
        ValueError: If the configuration is missing, unreadable or for a different run.
    """
    path = result_path.with_name("effective_config.json")

    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(
            f"{label} seed {seed} requires its original per-run effective configuration at {path}."
        ) from error

    if not isinstance(config, dict) or (config.get("method", label) != label or config.get("run_seed", seed) != seed):
        raise ValueError(f"{path} does not identify {label} seed {seed}.")

    return config


def _city_method_settings(config: Mapping[str, Any], *, label: str, seed: int, parameters: object) -> dict[str, object]:
    """Extract model settings that must agree across seeds of one method.

    Args:
        config: Saved effective configuration for one seed.
        label: Attention method being summarized.
        seed: Training seed used in error messages.
        parameters: Parameter count measured for this run.

    Returns:
        Model and attention settings and the measured parameter count.

    Raises:
        ValueError: If the per-run model settings or parameter count are missing.
    """
    model = config.get("graphgps_config", config.get("reformer_config"))
    attention = model.get("config_attention") if isinstance(model, dict) else None

    if not isinstance(attention, dict):
        raise ValueError(f"{label} seed {seed} lacks a model attention configuration in effective_config.json.")

    if type(parameters) is not int or parameters < 1:
        raise ValueError(f"{label} seed {seed} lacks a positive model_parameters count in run_result.json.")

    attention = attention.copy()
    features = attention.pop("performer_num_random_features", None)

    if label == "performer":
        if features is None:
            # Pre-override artifacts used this width-dependent default.
            width = attention.get("attn_head_size")

            if type(width) is not int or width < 1:
                raise ValueError(
                    f"{label} seed {seed} lacks the head width needed to resolve its random feature count."
                )

            features = max(1, int(width * math.log(width)))

        attention["performer_num_random_features"] = features

    return {"model": {**model, "config_attention": attention}, "model_parameters": parameters}


def _setting_differences(before: Mapping[str, Any], after: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Name differing settings with their nested paths and recorded values.

    Args:
        before: Settings from the reference run.
        after: Settings from the run being checked.
        prefix: Path to the current nested mapping.

    Returns:
        One description per differing setting.
    """
    differences: list[str] = []

    for key in sorted(before.keys() | after.keys()):
        path = f"{prefix}{key}"

        if key not in before or key not in after:
            left = repr(before[key]) if key in before else "<missing>"
            right = repr(after[key]) if key in after else "<missing>"
            differences.append(f"{path} ({left} vs {right})")
        elif before[key] != after[key]:
            left, right = before[key], after[key]

            if isinstance(left, dict) and isinstance(right, dict):
                differences.extend(_setting_differences(left, right, prefix=f"{path}."))
            else:
                differences.append(f"{path} ({left!r} vs {right!r})")

    return differences


def summarize(run_set: Path, suite: str, labels: tuple[str, ...]) -> dict[str, dict[str, object]]:
    """
    Calculate table statistics while retaining each seed's task scores.

    Args:
        run_set: Directory containing the launcher outputs.
        suite: Name of the benchmark comparison or ablation suite.
        labels: Methods or ablations to summarize.

    Returns:
        A summary indexed by method or ablation label.

    Raises:
        ValueError: If a run group is ambiguous, the three paper seeds are missing, or
            City-Networks results use different splits, devices, or experimental settings.
    """
    regression = suite == "openabc-d"
    task_metrics = REGRESSION if regression else ACCURACY
    train_metric = "train_seconds_per_100_steps" if regression else "train_epoch_time_avg_seconds"
    summary: dict[str, dict[str, object]] = {}
    city = CITY_SUITES.get(suite)
    city_protocol: tuple[str, int, dict[str, object]] | None = None
    revisions: dict[str, dict[str, str | None]] = {}
    source_patches: dict[str, dict[str, str | None]] = {}

    for label in labels:
        records = _load_results(run_set=run_set, label=label, allow_multiple_groups=city is not None)

        if city is not None:
            seed_paths: dict[int, Path] = {}
            for path, run in records:
                seed = run["seed"]
                if seed in seed_paths:
                    raise ValueError(
                        f"{label} seed {seed} has multiple completed results: {seed_paths[seed]} and {path}. "
                        "Keep only one completed result per seed in the run set."
                    )
                seed_paths[seed] = path

            records.sort(key=lambda record: record[1]["seed"])

        runs = [run for _, run in records]
        timed_runs = runs

        if regression and label == "quark":
            runs = [
                *(run for _, run in _load_results(run_set=run_set, label="quark_seed52_diagnostics")),
                *runs,
            ]

        if sorted(run["seed"] for run in runs) != [52, 53, 54]:
            raise ValueError(f"{label} must contain exactly seeds 52, 53, and 54.")

        method_reference: tuple[int, dict[str, object]] | None = None

        if city is not None:
            revisions[label] = {}
            source_patches[label] = {}

            for path, run in records:
                seed = run["seed"]
                config = _city_effective_config(path, label=label, seed=seed)
                shared = _city_protocol_signature(run, config=config, city=city, label=label)

                method_settings = _city_method_settings(
                    config, label=label, seed=seed, parameters=run.get("model_parameters")
                )

                revision = config.get("git_commit_sha")
                revisions[label][str(seed)] = revision if isinstance(revision, str) and len(revision) > 0 else None
                patch = config.get("git_worktree_diff_sha256")
                source_patches[label][str(seed)] = patch if isinstance(patch, str) and len(patch) > 0 else None

                if city_protocol is None:
                    city_protocol = (label, seed, shared)

                reference_label, reference_seed, reference_settings = city_protocol

                if shared != reference_settings:
                    differing = ", ".join(_setting_differences(reference_settings, shared))

                    raise ValueError(
                        f"City-Networks results disagree for {reference_label} seed {reference_seed} and "
                        f"{label} seed {seed}: {differing}. Aggregate runs with matching shared settings."
                    )

                if method_reference is None:
                    method_reference = (seed, method_settings)

                reference_seed, reference_settings = method_reference

                if method_settings != reference_settings:
                    differing = ", ".join(_setting_differences(reference_settings, method_settings))

                    raise ValueError(
                        f"{label} seeds {reference_seed} and {seed} have incompatible settings: {differing}. "
                        "Select runs with matching effective model configurations and parameter counts."
                    )

        row: dict[str, object] = {}

        for metric in task_metrics:
            values = [run[metric] for run in runs]

            row[metric] = {
                "median": median(values),
                "min": min(values),
                "max": max(values),
            }

        row[train_metric] = median(run[train_metric] for run in timed_runs)

        row["validation_seconds_per_pass"] = median(
            run["validation_seconds_per_pass"]
            if "validation_seconds_per_pass" in run
            else run["validation_epoch_time_avg_seconds"]
            for run in timed_runs
        )

        row["peak_allocated_gib"] = max(run["gpu_memory_peak_allocated_max_mib"] for run in runs) / 1024
        row["model_parameters"] = int(runs[0]["model_parameters"])
        row["seeds"] = {str(int(run["seed"])): {metric: run[metric] for metric in task_metrics} for run in runs}

        if city is not None:
            row["git_commit_shas"] = revisions[label]
            row["split_sha256"] = runs[0]["split_sha256"]
            row["context_nodes"] = runs[0]["context_nodes"]
            row["padded_context_nodes"] = runs[0]["padded_context_nodes"]

            if "graph_sha256" in runs[0] and method_reference is not None and city_protocol is not None:
                row["graph_sha256"] = runs[0]["graph_sha256"]
                row["git_worktree_diff_sha256s"] = source_patches[label]
                row["effective_model_config"] = method_reference[1]["model"]
                row["protocol"] = city_protocol[2]["protocol"]

        summary[label] = row

    if len({revision for seeds in revisions.values() for revision in seeds.values() if revision is not None}) > 1:
        provenance = ", ".join(
            f"{label} seed {seed}={revision if revision is not None else 'unknown'}"
            for label, seeds in revisions.items()
            for seed, revision in seeds.items()
        )

        warnings.warn(
            f"City-Networks runs have different source revisions despite matching settings: {provenance}.",
            stacklevel=2,
        )

    if len({patch for seeds in source_patches.values() for patch in seeds.values() if patch is not None}) > 1:
        warnings.warn(
            "City-Networks runs have different tracked source patches despite matching settings.", stacklevel=2
        )

    return summary


def main() -> None:
    """Write the benchmark or ablation summary as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITE_METHODS)
    parser.add_argument("run_set", type=Path)
    parser.add_argument("--method", choices=(*METHODS, *ABLATIONS, *ROUTER_SHARING_ABLATIONS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    labels: tuple[str, ...] = SUITE_METHODS[args.suite]

    if args.method is not None:
        if args.method not in labels:
            parser.error(f"{args.method} does not belong to {args.suite}.")

        labels = (args.method,)

    summary = summarize(run_set=args.run_set, suite=args.suite, labels=labels)
    output = args.output or get_out_dir() / "analysis" / f"{args.run_set.name}-summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
