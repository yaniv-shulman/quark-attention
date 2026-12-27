"""Render the reported task-metric ranges as a plot and exact appendix values."""

import argparse
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from quark_attention.context.context import get_out_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

PAPER_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = "task_metric_ranges.csv"
FIGURE_FILE = "task_metric_ranges.png"
ENDPOINTS_FILE = "task_metric_range_endpoints.tex"
GROUPS = (
    ("MalNetTiny", "malnet-main-results", ("Val. accuracy", "Test accuracy")),
    ("OpenABC-D", "openabcd-main-results", ("Val. norm. MAE", "Test norm. MAE", "Node MAE", "Delay MAE")),
    ("OGBN-Products", "products-main-results", ("Val. accuracy", "Test accuracy")),
    ("City-Networks Paris", "paris-results", ("Val. accuracy", "Test accuracy")),
    ("MalNetTiny backends", "malnet-quark-ablations", ("Val. accuracy", "Test accuracy")),
)
# Use the method colors from Figure 3 (plot_cross_benchmark_scores.py).
METHOD_COLORS = {
    "LSH / Reformer": "#7B61A8",
    "LSH": "#7B61A8",
    "Performer": "#6B7280",
    "Linear Transformer": "#009E73",
    "Efficient Attention": "#D55E00",
    "ISAB": "#B58B00",
    "QuARK": "#0072B2",
}
BACKEND_LABELS = {
    "SC": "Sorted chunks",
    "CS": "Chunk summaries",
    "PBS": "Projected bucket summaries",
}
type MetricRange = tuple[float, float, float]
type Results = dict[str, dict[str, dict[str, MetricRange]]]


def read_results(paper_dir: Path) -> Results:
    """Load the saved ranges and verify their medians against the manuscript.

    Args:
        paper_dir: Directory containing the manuscript and graphics data.

    Returns:
        Minimum, median, and maximum for each group, method, and task metric.

    Raises:
        ValueError: If a range is invalid, duplicate, or inconsistent with the tables.
    """
    data: Results = {}
    with (paper_dir / "graphics" / DATA_FILE).open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source)
        if next(rows, None) != ["group", "method", "metric", "minimum", "median", "maximum"]:
            raise ValueError(f"Unexpected columns in {DATA_FILE}.")

        for group, method, metric, minimum, median, maximum in rows:
            low, middle, high = float(minimum), float(median), float(maximum)
            ranges = data.setdefault(group, {}).setdefault(method, {})
            finite = all(isfinite(value) for value in (low, middle, high))
            if metric in ranges or not finite or not (low <= middle <= high):
                raise ValueError(f"Invalid or duplicate range for {group}, {method}, {metric}.")
            ranges[metric] = (low, middle, high)

    manuscript = (paper_dir / "quark_attention.tex").read_text()
    if set(data) != {group for group, _, _ in GROUPS}:
        raise ValueError("Range data must cover the four benchmarks and execution-backend ablation.")
    for group, label, metrics in GROUPS:
        marker = rf"\label{{tab:{label}}}"
        if manuscript.count(marker) != 1:
            raise ValueError(f"Expected one table labeled tab:{label}.")

        end = manuscript.index(marker)
        start = manuscript.rindex(r"\midrule", 0, end) + len(r"\midrule")
        stop = manuscript.index(r"\bottomrule", start, end)
        method_names = []
        for row in manuscript[start:stop].strip().splitlines():
            method, _, *cells = row.split(" & ")
            name = "QuARK" if method.startswith(r"\quark{}") else BACKEND_LABELS.get(method, method)
            method_ranges = data[group].get(name)
            if method_ranges is None or set(method_ranges) != set(metrics):
                raise ValueError(f"Missing ranges for {group}, {name}.")

            method_names.append(name)
            values = [
                float(cell.removeprefix(r"\textbf{").removesuffix("}").replace(r"\,", ""))
                for cell in cells[: len(metrics)]
            ]
            if values != [method_ranges[metric][1] for metric in metrics]:
                raise ValueError(f"Plotted medians differ from the manuscript for {group}, {name}.")
        if method_names != list(data[group]):
            raise ValueError(f"Plotted methods differ from the manuscript for {group}.")
    return data


def endpoint_tables(results: Results) -> str:
    """Format exact observed ranges at their original reported precision.

    Args:
        results: Observed minimum, median, and maximum for each task metric.

    Returns:
        LaTeX with the endpoint tables in appendix order.
    """
    accuracy = ("Val. accuracy", "Test accuracy")
    regression = ("Val. norm. MAE", "Test norm. MAE", "Node MAE", "Delay MAE")
    panels = (
        (
            r"& \multicolumn{2}{c}{MalNetTiny} & \multicolumn{2}{c}{OGBN-Products} \\"
            "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
            "\n"
            r"Method & Val. accuracy & Test accuracy & Val. accuracy & Test accuracy \\",
            (("MalNetTiny", accuracy, (3, 3)), ("OGBN-Products", accuracy, (4, 4))),
        ),
        (
            r"& \multicolumn{4}{c}{OpenABC-D} \\"
            "\n"
            r"\cmidrule(lr){2-5}"
            "\n"
            r"Method & Val. norm. MAE & Test norm. MAE & Node MAE & Delay MAE \\",
            (("OpenABC-D", regression, (3, 3, 0, 0)),),
        ),
        (
            r"& \multicolumn{2}{c}{City-Networks Paris} \\"
            "\n"
            r"\cmidrule(lr){2-3}"
            "\n"
            r"Attention & Val. accuracy & Test accuracy \\",
            (("City-Networks Paris", accuracy, (4, 4)),),
        ),
        (
            r"& \multicolumn{2}{c}{MalNetTiny backend ablation} \\"
            "\n"
            r"\cmidrule(lr){2-3}"
            "\n"
            r"Backend & Val. accuracy & Test accuracy \\",
            (("MalNetTiny backends", accuracy, (3, 3)),),
        ),
    )
    lines = [
        "% Generated by paper/scripts/plot_task_metric_ranges.py; do not edit.",
        r"\begin{center}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
    ]

    for index, (header, groups) in enumerate(panels):
        metrics_count = sum(len(metrics) for _, metrics, _ in groups)
        if index > 0:
            lines.extend(("", r"\medskip"))
        lines.extend((r"\begin{tabular}{@{}l" + "r" * metrics_count + r"@{}}", r"\toprule", header, r"\midrule"))
        for method in results[groups[0][0]]:
            cells = [r"\quark{}" if method == "QuARK" else method]
            for group, metrics, places in groups:
                for metric, digits in zip(metrics, places, strict=True):
                    low, _, high = results[group][method][metric]
                    cells.append(f"{low:,.{digits}f}--{high:,.{digits}f}".replace(",", r"\,"))
            lines.append(" & ".join(cells) + r" \\")
        lines.extend((r"\bottomrule", r"\end{tabular}"))

    lines.append(r"\end{center}")
    return "\n".join(lines) + "\n"


def plot_results(results: Results, destination: Path, *, data_hash: str) -> None:
    """Draw one group of horizontal interval plots per result table.

    Args:
        results: Observed minimum, median, and maximum for each reported task metric.
        destination: PNG path.
        data_hash: SHA-256 of the CSV used for the figure.
    """
    figure = plt.figure(figsize=(6.5, 8.1), layout=None)
    grid = figure.add_gridspec(
        len(GROUPS),
        4,
        left=0.276,
        right=0.98,
        top=0.93,
        bottom=0.09,
        hspace=0.95,
        wspace=0.72,
        height_ratios=(6, 6, 6, 6, 3.8),
    )

    for row, (group, _, metrics) in enumerate(GROUPS):
        methods = results[group]
        colors = [METHOD_COLORS.get(method, METHOD_COLORS["QuARK"]) for method in methods]
        positions = np.arange(len(methods))
        span = 4 // len(metrics)
        for column, metric in enumerate(metrics):
            axis = figure.add_subplot(grid[row, column * span : (column + 1) * span])
            lows, medians, highs = np.array([values[metric] for values in methods.values()]).T
            axis.hlines(positions, lows, highs, colors=colors, linewidth=1.2)
            axis.vlines(lows, positions - 0.15, positions + 0.15, colors=colors, linewidth=1.0)
            axis.vlines(highs, positions - 0.15, positions + 0.15, colors=colors, linewidth=1.0)
            axis.scatter(medians, positions, s=12, color=colors, zorder=3)
            axis.margins(x=0.12)
            axis.set_ylim(len(methods) - 0.5, -0.5)
            axis.set_title(metric, fontsize=8, pad=5)
            axis.set_yticks(positions, list(methods) if column == 0 else [""] * len(methods))
            axis.tick_params(axis="y", length=0, labelsize=8)
            axis.tick_params(axis="x", length=2, pad=2, labelsize=7.5)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            if metric in ("Node MAE", "Delay MAE"):
                axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
            else:
                axis.ticklabel_format(axis="x", style="plain", useOffset=False)
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#E1E7EC", linewidth=0.65)
            axis.spines[["left", "right", "top"]].set_visible(False)
            axis.spines["bottom"].set_color("#8C9AA6")
            if column == 0:
                figure.text(0.025, axis.get_position().y1 + 0.036, group, fontsize=10, fontweight="bold")

    legend = [
        Line2D([], [], color="#333333", marker="o", markersize=4, linestyle="none", label="Median"),
        Line2D([], [], color="#333333", label="Minimum to maximum"),
    ]
    figure.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.62, 0.012), ncols=2, frameon=False, fontsize=8.5
    )
    figure.savefig(destination, dpi=350, metadata={"Description": f"SHA-256 of {DATA_FILE}: {data_hash}"})
    plt.close(figure)


def main() -> None:
    """Generate or check the figure and exact appendix values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the table medians, exact appendix values, and saved figure provenance.",
    )
    args = parser.parse_args()
    results = read_results(PAPER_DIR)
    data_hash = sha256((PAPER_DIR / "graphics" / DATA_FILE).read_bytes()).hexdigest()
    endpoints = endpoint_tables(results)
    if args.check:
        if (PAPER_DIR / "graphics" / ENDPOINTS_FILE).read_text() != endpoints:
            raise SystemExit("The exact appendix ranges need to be regenerated.")

        with Image.open(PAPER_DIR / "graphics" / FIGURE_FILE) as figure:
            if figure.info.get("Description") != f"SHA-256 of {DATA_FILE}: {data_hash}":
                raise SystemExit("The saved range figure needs to be regenerated.")
        return

    destination = get_out_dir() / "paper" / "graphics" / FIGURE_FILE
    destination.parent.mkdir(parents=True, exist_ok=True)
    plot_results(results, destination, data_hash=data_hash)
    destination.with_name(ENDPOINTS_FILE).write_text(endpoints)


if __name__ == "__main__":
    main()
