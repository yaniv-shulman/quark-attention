"""Aggregate the paper's benchmark and ablation runs across seeds."""

import argparse
import json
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


def load_results(run_set: Path, label: str) -> list[dict[str, Any]]:
    """
    Read saved seed results for one launcher label.

    Args:
        run_set: Directory printed by the experiment launcher.
        label: Run group suffix.

    Returns:
        Saved results ordered by run path.

    Raises:
        ValueError: If the launcher label does not identify exactly one group.
    """
    groups = list(run_set.glob(f"*_{label}"))
    groups = [group for group in groups if group.is_dir()]

    if len(groups) != 1:
        raise ValueError(f"Expected one *_{label} directory in {run_set}, found {len(groups)}.")

    return [json.loads(path.read_text()) for path in sorted(groups[0].glob("run_*/run_result.json"))]


def _city_protocol_signature(run: Mapping[str, object], *, city: str, label: str) -> tuple[object, ...]:
    """Validate a City-Networks result and extract its shared comparison settings.

    Args:
        run: One seed's result loaded from a run-result JSON file.
        city: Expected City-Networks graph name.
        label: Expected attention method for this run group.

    Returns:
        Split checksum, full context length, comparable padding value, shared protocol,
        device type, and GPU name. GraphGPS uses None for comparable padding after
        validating the method's recorded padded context length.

    Raises:
        ValueError: If the run is not a comparable full-graph result, lacks provenance,
            or has inconsistent GraphGPS padding.
    """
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
        raise ValueError(f"{label} must contain ordinary full-graph comparison runs for {city}.")

    split = run.get("split_sha256")
    nodes = run.get("context_nodes")
    padded = run.get("padded_context_nodes")
    protocol = run.get("protocol")

    if split is None or not isinstance(protocol, dict):
        raise ValueError(f"{label} lacks City-Networks split or protocol provenance.")

    if protocol.get("backbone") == "graphgps":
        chunk = protocol.get("chunk_length")

        if not isinstance(nodes, int) or nodes < 1 or not isinstance(chunk, int) or chunk < 1:
            raise ValueError(f"{label} lacks GraphGPS context or chunk length.")

        expected = nodes + (-nodes % chunk) if label in ("quark", "lsh") else nodes

        if padded != expected:
            raise ValueError(f"{label} has inconsistent GraphGPS padding for its full-graph context.")
        # GraphGPS gives every method the same nodes. Only chunked operators have internal padding.
        padded = None

    return split, nodes, padded, protocol, run.get("device"), run.get("gpu")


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
    city_protocol: tuple[object, ...] | None = None

    for label in labels:
        runs = load_results(run_set=run_set, label=label)
        timed_runs = runs

        if regression and label == "quark":
            runs = [
                *load_results(run_set=run_set, label="quark_seed52_diagnostics"),
                *runs,
            ]

        if sorted(run["seed"] for run in runs) != [52, 53, 54]:
            raise ValueError(f"{label} must contain exactly seeds 52, 53, and 54.")

        if city is not None:
            for run in runs:
                shared = _city_protocol_signature(run, city=city, label=label)

                if city_protocol is None:
                    city_protocol = shared

                if shared != city_protocol:
                    raise ValueError("City-Networks results disagree on the split, context, device or shared protocol.")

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
            row["split_sha256"] = runs[0]["split_sha256"]
            row["context_nodes"] = runs[0]["context_nodes"]
            row["padded_context_nodes"] = runs[0]["padded_context_nodes"]

        summary[label] = row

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
