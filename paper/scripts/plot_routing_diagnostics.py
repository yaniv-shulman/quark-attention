"""Summarize and plot the paper's TensorBoard routing diagnostic runs."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import NamedTuple

import matplotlib
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

from quark_attention.context.context import get_out_dir

matplotlib.use("Agg")

LAYER_TAG = re.compile(r"train/step/bucket_attention/layer_(\d+)/(\w+)")
CONTROLLER_PREFIX = "train/step/attention_bucket_uniformity_controller/"
VALIDATION = "validate/epoch/acc"
PAIR_FRACTION = "actual_selected_pair_fraction_baseline"
MASS_LIFT = "actual_attention_mass_lift"
RETAINED_MASS = "actual_retained_attention_mass"

SWEEP_METRICS = (
    "positive_edge_fraction",
    "received_attention_effective_key_fraction",
    "max_received_attention_share",
    "largest_positive_component_fraction",
    "positive_hard_same_bucket_rate",
    "same_bucket_pair_fraction_baseline",
    "same_bucket_attention_mass_lift",
    "top1_same_bucket_lift",
    "simpson_effective_bucket_count",
    "max_bucket_occupancy_fraction",
)

ABLATION_METRICS = (
    "simpson_effective_bucket_count",
    "positive_hard_same_bucket_rate",
    "same_bucket_pair_fraction_baseline",
    PAIR_FRACTION,
    RETAINED_MASS,
    MASS_LIFT,
)

SWEEP_PANELS = {
    VALIDATION: "Validation accuracy",
    "same_bucket_pair_fraction_baseline": "Same-bucket pair baseline",
    "positive_hard_same_bucket_rate": "Positive-pair co-location",
    "same_bucket_attention_mass_lift": "Same-bucket attention-mass lift",
    "received_attention_effective_key_fraction": "Teacher effective attended-key fraction",
    "simpson_effective_bucket_count": "Simpson effective bucket count",
}

PRODUCTS_PANELS = {
    VALIDATION: "Validation accuracy",
    "same_bucket_pair_fraction_baseline": "Hard same-bucket pair fraction",
    "simpson_effective_bucket_count": "Simpson effective bucket count",
    "positive_hard_same_bucket_rate": "Positive hard same-bucket rate",
    "same_bucket_attention_mass_lift": "Same-bucket attention-mass lift",
    MASS_LIFT: "Actual-selected attention-mass lift",
}

ABLATION_PANELS = {
    VALIDATION: "Validation accuracy",
    "simpson_effective_bucket_count": "Simpson effective bucket count",
    "positive_hard_same_bucket_rate": "Positive-pair co-location",
    PAIR_FRACTION: "Directly selected pair fraction",
    RETAINED_MASS: "Retained attention mass",
    MASS_LIFT: "Attention-mass lift",
}

Series = dict[str, list[tuple[int, float]]]


class DiagnosticSuite(NamedTuple):
    """Parameters for one paper figure and its corresponding table."""

    variants: dict[str, str]
    metrics: tuple[str, ...]
    panels: dict[str, str]
    tail: int
    cadence: int
    figure: str
    title: str
    steps_in_thousands: bool = False


def sweep_variants(targets: tuple[str, ...]) -> dict[str, str]:
    """
    Map paper utilization targets to the launcher groups.

    Args:
        targets: Target strings as used by the launcher.

    Returns:
        A mapping from run group suffix to plot label.
    """
    return {
        **{f"quark_target_{target.replace('.', '_')}": f"QuARK target {target}" for target in targets},
        "lsh": "LSH / Reformer",
    }


SUITES = {
    "malnet-sweep": DiagnosticSuite(
        sweep_variants(("0.02", "0.05", "0.10", "0.25")),
        SWEEP_METRICS,
        SWEEP_PANELS,
        50,
        20,
        "malnet_tiny_quark_lsh_diagnostics_dynamics",
        "MalNetTiny routing diagnostic dynamics",
    ),
    "malnet-router": DiagnosticSuite(
        {
            "quark_target_0_05": "Learned / attached",
            "quark_detached_samples": "Learned / detached",
            "quark_frozen_router": "Frozen / detached",
        },
        ABLATION_METRICS,
        ABLATION_PANELS,
        50,
        20,
        "malnet_tiny_routing_ablation_dynamics",
        "MalNetTiny routing-ablation dynamics",
    ),
    "products-sweep": DiagnosticSuite(
        sweep_variants(("0.015", "0.025", "0.0375", "0.05", "0.10", "0.20")),
        (*SWEEP_METRICS, MASS_LIFT),
        PRODUCTS_PANELS,
        10,
        1000,
        "products_quark_lsh_diagnostics_dynamics",
        "OGBN-Products routing diagnostic dynamics, seed 52",
        steps_in_thousands=True,
    ),
}


def read_diagnostics(run: Path, suite: DiagnosticSuite) -> Series:
    """
    Align complete eight-layer samples and average them within each step.

    Args:
        run: One seed directory containing the TensorBoard event files.
        suite: Required metrics and late-training sample cadence.

    Returns:
        Unsmoothed scalar series ordered by epoch or optimizer step.

    Raises:
        ValueError: If the run does not contain the required complete samples.
    """
    layers: dict[str, dict[int, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    scalars: dict[str, dict[int, float]] = defaultdict(dict)
    metrics = set(suite.metrics)

    if RETAINED_MASS in metrics:
        metrics.remove(RETAINED_MASS)
        metrics.update((PAIR_FRACTION, MASS_LIFT))

    for path in sorted((run / "tensorboard_logs").glob("events.*")):
        for event in LegacyEventFileLoader(str(path)).Load():
            for scalar in event.summary.value:
                if not scalar.HasField("simple_value") or not math.isfinite(scalar.simple_value):
                    continue

                match = LAYER_TAG.fullmatch(scalar.tag)

                if match and match[2] in metrics:
                    layers[match[2]][event.step][int(match[1])] = scalar.simple_value
                elif scalar.tag == VALIDATION or scalar.tag.startswith(CONTROLLER_PREFIX):
                    scalars[scalar.tag][event.step] = scalar.simple_value
    steps = sorted(
        set.intersection(
            *({step for step, values in layers[metric].items() if values.keys() == set(range(8))} for metric in metrics)
        )
    )

    tail = steps[-suite.tail :]

    if (
        len(tail) != suite.tail
        or any(current - previous != suite.cadence for previous, current in zip(tail, tail[1:]))
        or not scalars[VALIDATION]
    ):
        raise ValueError(f"{run} is missing complete late-training diagnostic measurements.")

    series = {metric: [(step, mean(layers[metric][step].values())) for step in steps] for metric in metrics}

    if RETAINED_MASS in suite.metrics:
        series[RETAINED_MASS] = [
            (
                step,
                mean(layers[PAIR_FRACTION][step][i] * layers[MASS_LIFT][step][i] for i in range(8)),
            )
            for step in steps
        ]

    series.update((tag, sorted(values.items())) for tag, values in scalars.items())
    return series


def plot(suite: DiagnosticSuite, data: dict[str, Series], output: Path) -> None:
    """
    Plot the paper's six routing panels using lightly smoothed step diagnostics.

    Args:
        suite: Panel titles and scalar tags.
        data: Time series keyed by legend label.
        output: Destination PNG path.
    """

    figure, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), layout="constrained")
    figure.suptitle(suite.title, fontsize=16)

    for axis, (metric, title) in zip(axes.flat, suite.panels.items(), strict=True):
        step_scale = 1000 if suite.steps_in_thousands and metric != VALIDATION else 1

        for label, series in data.items():
            points = series[metric]
            values = [value for _, value in points]

            if metric != VALIDATION:
                values = [mean(values[max(0, i - 2) : i + 3]) for i in range(len(values))]

            axis.plot(
                [step / step_scale for step, _ in points],
                values,
                label=label,
                linestyle="--" if label == "LSH / Reformer" else "-",
                linewidth=1.5,
            )

        axis.set_title(title)

        if metric == VALIDATION:
            axis.set_xlabel("Epoch")
        elif step_scale == 1000:
            axis.set_xlabel("Training step (thousands)")
        else:
            axis.set_xlabel("Training step")

        axis.grid(alpha=0.2)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(labels), fontsize=9)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def main() -> None:
    """Write the diagnostic figure and the underlying per-step and table values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("run_set", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    suite = SUITES[args.suite]
    output = args.output_dir or get_out_dir() / "analysis" / args.run_set.name
    output.mkdir(parents=True, exist_ok=True)
    data: dict[str, Series] = {}
    summary: dict[str, dict[str, float]] = {}

    for suffix, label in suite.variants.items():
        folders = list(args.run_set.glob(f"*_{suffix}/run_01"))

        if len(folders) != 1:
            parser.error(f"Expected exactly one *_{suffix}/run_01 in {args.run_set}.")

        run = folders[0]
        series = read_diagnostics(run=run, suite=suite)
        data[label] = series
        result = json.loads((run / "run_result.json").read_text())

        summary[label] = {
            "val_acc": result["val_acc"],
            "test_acc": result["test_acc"],
            **{key: mean(value for _, value in series[key][-suite.tail :]) for key in suite.metrics},
            **{
                tag.removeprefix(CONTROLLER_PREFIX): values[-1][1]
                for tag, values in series.items()
                if tag.startswith(CONTROLLER_PREFIX)
            },
        }

    for suffix, values in (("summary", summary), ("timeseries", data)):
        (output / f"{suite.figure}_{suffix}.json").write_text(json.dumps(values, indent=2) + "\n")

    figure = output / f"{suite.figure}.png"
    plot(suite=suite, data=data, output=figure)
    print(figure)


if __name__ == "__main__":
    main()
