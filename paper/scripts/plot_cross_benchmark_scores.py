"""Generate the paper scorecard and scatter plots from the main results tables.

Run with ``poetry run python paper/scripts/plot_cross_benchmark_scores.py``.
Use ``--check`` to verify the saved rows and figure against the current tables.
Matplotlib >= 3.7 is needed to generate the figure; no experiment data is sampled.
"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import fmean
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib

from quark_attention.context.context import get_out_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = (
    "LSH / Reformer",
    "Performer",
    "Linear Transformer",
    "Efficient Attention",
    "ISAB",
    "QuARK",
)

TABLES = (
    ("malnet", "tab:malnet-main-results", "Test acc.", "Train s/epoch", True),
    (
        "openabcd",
        "tab:openabcd-main-results",
        "Test norm. MAE",
        "Train s/100 steps",
        False,
    ),
    ("products", "tab:products-main-results", "Test acc.", "Train s/epoch", True),
    ("paris", "tab:paris-results", "Test acc.", None, True),
)

TABLE_FILE = "cross_benchmark_scorecard.tex"
FIGURE_FILE = "cross_benchmark_scores.png"
MetricTriple = Tuple[float, float, float]
BenchmarkResults = Dict[str, Dict[str, tuple[float, ...]]]


def normalize(values: Sequence[float], *, higher_is_better: bool) -> List[float]:
    """Min--max normalize a metric, assigning 0.5 when every method ties.

    Args:
        values: Finite observations for one benchmark and metric.
        higher_is_better: Whether larger observations should receive larger scores.

    Returns:
        Scores in [0, 1], with higher scores always preferable.

    Raises:
        ValueError: If values are empty or non-finite.
    """
    if len(values) == 0 or not all(math.isfinite(value) for value in values):
        raise ValueError("Normalization requires nonempty, finite values.")

    low, high = min(values), max(values)

    if high == low:
        return [0.5] * len(values)

    if higher_is_better:
        return [(value - low) / (high - low) for value in values]

    return [(high - value) / (high - low) for value in values]


def read_results(manuscript: Path) -> BenchmarkResults:
    """Read median task metrics, training time, and peak memory from the paper.

    Args:
        manuscript: LaTeX source containing the four named results tables.

    Returns:
        Benchmark/method mappings to task metric, training seconds, and peak GiB. Paris has only a task metric.

    Raises:
        ValueError: If a table, column, method, or finite numeric value is missing.
    """
    source = manuscript.read_text()
    results: BenchmarkResults = {}

    for dataset, label, task_column, time_column, _ in TABLES:
        marker = rf"\label{{{label}}}"

        if source.count(marker) != 1:
            raise ValueError(f"Expected one table labeled {label}.")

        label_position = source.index(marker)
        start = source.rfind(r"\begin{table}", 0, label_position)
        end = source.find(r"\end{table}", label_position)

        if start < 0 or end < 0:
            raise ValueError(f"Missing table boundaries for {label}.")

        rows = [
            [cell.strip() for cell in line.strip()[:-2].split("&")]
            for line in source[start:end].splitlines()
            if "&" in line and line.strip().endswith(r"\\")
        ]

        if len(rows) != len(METHODS) + 1:
            raise ValueError(f"Expected a header and six method rows in {label}.")

        header = [cell.removeprefix(r"\shortstack{").split(r"\\", 1)[0].split(" $", 1)[0] for cell in rows[0]]
        columns = (task_column,) if time_column is None else (task_column, time_column, "Peak alloc. GiB")

        try:
            indices = [header.index(column) for column in columns]
        except ValueError as error:
            raise ValueError(f"Missing metric column in {label}: {header}") from error

        methods: Dict[str, tuple[float, ...]] = {}

        for row in rows[1:]:
            if len(row) != len(header):
                raise ValueError(f"Malformed row in {label}: {row}")

            method = "QuARK" if row[0].startswith(r"\quark{}") else row[0]
            if method == "LSH":
                method = "LSH / Reformer"

            if method not in METHODS or method in methods:
                raise ValueError(f"Unexpected or duplicate method in {label}: {method}")

            values = []

            for index in indices:
                cell = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", row[index])
                token = cell.split("(", maxsplit=1)[0].replace(r"\,", "").strip()
                try:
                    value = float(token)
                except ValueError as error:
                    raise ValueError(f"Invalid metric in {label}: {row[index]}") from error

                if not math.isfinite(value):
                    raise ValueError(f"Non-finite metric in {label}: {row[index]}")

                values.append(value)

            methods[method] = tuple(values)

        results[dataset] = methods

    return results


def aggregate_scores(results: BenchmarkResults) -> Dict[str, MetricTriple]:
    """Average independently normalized metrics with equal benchmark weights.

    Args:
        results: All six methods on four benchmarks, with resource metrics for benchmarks without offload.

    Returns:
        Method mappings to (task quality, training efficiency, memory efficiency).

    Raises:
        ValueError: If a benchmark, method, or metric is missing or extraneous.
    """
    if set(results) != {table[0] for table in TABLES}:
        raise ValueError("Expected exactly MalNetTiny, OpenABC-D, Products, and City-Networks Paris.")

    scores: Dict[str, List[List[float]]] = {method: [[], [], []] for method in METHODS}

    for dataset, _, _, time_column, task_higher in TABLES:
        methods = results[dataset]
        if set(methods) != set(METHODS):
            raise ValueError(f"Expected all six methods for {dataset}.")

        metric_count = 1 if time_column is None else 3
        if any(len(values) != metric_count for values in methods.values()):
            raise ValueError(f"Expected {metric_count} metrics per method for {dataset}.")

        for metric in range(metric_count):
            column = normalize(
                [methods[method][metric] for method in METHODS],
                higher_is_better=task_higher if metric == 0 else False,
            )
            for method, value in zip(METHODS, column, strict=True):
                scores[method][metric].append(value)

    return {
        method: (fmean(task), fmean(training), fmean(memory)) for method, (task, training, memory) in scores.items()
    }


def scorecard_table(scores: Mapping[str, MetricTriple]) -> str:
    """Format the same aggregate scores used in the figure as a LaTeX table.

    Args:
        scores: Unrounded aggregate scores, in the three named dimensions.

    Returns:
        Generated tabular environment with three decimals and maxima in bold.
    """
    best = [max(row[index] for row in scores.values()) for index in range(3)]

    rows = [
        "% Generated by paper/scripts/plot_cross_benchmark_scores.py; do not edit.",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & Task quality $\uparrow$ & Training efficiency $\uparrow$ & Memory efficiency $\uparrow$ \\",
        r"\midrule",
    ]

    for method in METHODS:
        cells = []

        for index, value in enumerate(scores[method]):
            cell = f"{value:.3f}"

            if value == best[index]:
                cell = rf"\textbf{{{cell}}}"

            cells.append(cell)

        label = r"\quark{}" if method == "QuARK" else method
        rows.append(label + " & " + " & ".join(cells) + r" \\")

    rows.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(rows) + "\n"


def write_figure(scores: Mapping[str, MetricTriple], output: Path) -> None:
    """Plot all three pairwise score comparisons with a shared method legend.

    Args:
        scores: The exact unrounded scores used to generate the table rows.
        output: PNG destination; its metadata also records the plotted values.
    """

    colors = ("#7B61A8", "#6B7280", "#009E73", "#D55E00", "#B58B00", "#0072B2")
    markers = ("o", "s", "^", "D", "v", "*")

    panels = (
        (2, 0, "(a) Task vs. memory"),
        (1, 0, "(b) Task vs. training"),
        (2, 1, "(c) Training vs. memory"),
    )

    labels = (
        r"Task quality $\uparrow$",
        "Training-time\nefficiency $\\uparrow$",
        r"Memory efficiency $\uparrow$",
    )

    with plt.rc_context({"font.size": 8, "font.family": "DejaVu Sans"}):
        figure, axes = plt.subplots(1, 3, figsize=(8.2, 3.8), layout="constrained")

        for axis, (x, y, title) in zip(axes, panels):
            for method, color, marker in zip(METHODS, colors, markers):
                axis.scatter(
                    scores[method][x],
                    scores[method][y],
                    color=color,
                    marker=marker,
                    s=100 if method == "QuARK" else 46,
                    edgecolor="white",
                    linewidth=0.6,
                    clip_on=False,
                    label=method,
                    zorder=3,
                )

            axis.set(xlim=(0, 1), ylim=(0, 1), xlabel=labels[x], ylabel=labels[y])
            axis.set_title(title, loc="left", fontsize=8, pad=8)
            axis.set_aspect("equal", adjustable="box")
            axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            axis.tick_params(labelsize=7)
            axis.grid(color="#E2E2E2", linewidth=0.6, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)

        handles, names = axes[0].get_legend_handles_labels()

        legend = figure.legend(
            handles,
            names,
            loc="outside lower center",
            ncol=6,
            frameon=False,
            fontsize=8,
            columnspacing=1.2,
            handletextpad=0.4,
        )

        legend.get_texts()[-1].set_fontweight("bold")

        figure.savefig(
            output,
            dpi=320,
            facecolor="white",
            metadata={"Description": json.dumps(scores, sort_keys=True)},
        )

        plt.close(figure)


def main() -> None:
    """Generate or validate the scorecard and figure using the current paper tables."""
    paper_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=paper_dir / "quark_attention.tex")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scores = aggregate_scores(read_results(manuscript=args.manuscript))
    rows = scorecard_table(scores=scores)

    output_dir = args.output_dir or (paper_dir / "graphics" if args.check else get_out_dir() / "paper/graphics")
    row_path = output_dir / TABLE_FILE
    figure_path = output_dir / FIGURE_FILE

    if args.check:
        from PIL import Image

        if row_path.read_text() != rows:
            raise ValueError("Saved scorecard differs from current results tables.")

        with Image.open(figure_path) as image:
            plotted = json.loads(image.info["Description"])

        if plotted != {method: list(values) for method, values in scores.items()}:
            raise ValueError("Saved figure differs from current results tables.")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        row_path.write_text(rows)
        write_figure(scores=scores, output=figure_path)

    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
