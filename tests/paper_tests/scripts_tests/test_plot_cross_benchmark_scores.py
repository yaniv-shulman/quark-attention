"""Focused checks for the paper-only cross-benchmark summary generator."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from paper.scripts import plot_cross_benchmark_scores as summary

PAPER_DIR = Path(__file__).resolve().parents[3] / "paper"


@pytest.mark.parametrize("higher, expected", [(True, [0, 0.25, 1]), (False, [1, 0.75, 0])])
def test_normalization_direction(higher: bool, expected: list[float]) -> None:
    """Verify that scores always favor the intended metric direction."""
    assert summary.normalize([2, 3, 6], higher_is_better=higher) == expected


@pytest.mark.parametrize("higher", [True, False])
def test_zero_range_is_neutral(higher: bool) -> None:
    """Assign a common neutral score instead of dividing by zero."""
    assert summary.normalize([4, 4, 4], higher_is_better=higher) == [0.5] * 3


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")]])
def test_invalid_normalization_fails(values: list[float]) -> None:
    """Reject missing or non-finite observations."""
    with pytest.raises(ValueError, match="finite"):
        summary.normalize(values, higher_is_better=True)


def test_reads_final_metrics_without_changing_them() -> None:
    """Read medians, TeX thousands separators, and bold cells from all tables."""
    results = summary.read_results(PAPER_DIR / "quark_attention.tex")
    assert set(results) == {"malnet", "openabcd", "products", "paris"}
    assert all(set(methods) == set(summary.METHODS) for methods in results.values())
    assert results["malnet"]["QuARK"] == (0.863, 54.66, 2.50)
    assert results["openabcd"]["QuARK"] == (1.064, 101.4, 8.17)
    assert results["products"]["Performer"] == (0.7075, 11690, 11.64)
    assert results["paris"]["QuARK"] == (0.5038,)
    assert results["paris"]["LSH / Reformer"] == (0.4910,)


@pytest.mark.parametrize("damage", ["missing_method", "duplicate_method", "invalid_metric"])
def test_malformed_table_fails(tmp_path: Path, damage: str) -> None:
    """Fail clearly when the source tables no longer meet the expected contract."""
    source = (PAPER_DIR / "quark_attention.tex").read_text()
    line = next(line for line in source.splitlines() if line.startswith("Performer &"))
    if damage == "missing_method":
        source = source.replace(line + "\n", "", 1)
    elif damage == "duplicate_method":
        source = source.replace("Performer &", "LSH / Reformer &", 1)
    else:
        cells = line.split("&")
        cells[3] = " NaN "
        source = source.replace(line, "&".join(cells), 1)
    manuscript = tmp_path / "paper.tex"
    manuscript.write_text(source)
    with pytest.raises(ValueError):
        summary.read_results(manuscript)


def test_aggregate_matches_independent_decimal_reference() -> None:
    """Independently recompute each dimension with exact decimal arithmetic."""
    results = summary.read_results(PAPER_DIR / "quark_attention.tex")
    scores = summary.aggregate_scores(results)
    for method in summary.METHODS:
        for metric in range(3):
            reference = []
            datasets = (
                ("malnet", "openabcd", "products", "paris") if metric == 0 else ("malnet", "openabcd", "products")
            )
            for dataset in datasets:
                values = {key: Decimal(str(row[metric])) for key, row in results[dataset].items()}
                low, high = min(values.values()), max(values.values())
                if metric == 0 and dataset != "openabcd":
                    reference.append((values[method] - low) / (high - low))
                else:
                    reference.append((high - values[method]) / (high - low))
            assert scores[method][metric] == pytest.approx(float(sum(reference) / len(datasets)))
            assert 0 <= scores[method][metric] <= 1
    assert max(scores, key=lambda method: scores[method][0]) == "QuARK"


def test_aggregation_is_equal_per_dataset() -> None:
    """Do not pool datasets by scale or mix the three score dimensions."""
    results = {
        dataset: {method: (float(index), float(index), float(index)) for index, method in enumerate(summary.METHODS)}
        for dataset in ("malnet", "openabcd", "products")
    }
    results["paris"] = {method: (float(index),) for index, method in enumerate(summary.METHODS)}
    scores = summary.aggregate_scores(results)
    assert scores["LSH / Reformer"] == pytest.approx((1 / 4, 1, 1))
    assert scores["QuARK"] == pytest.approx((3 / 4, 0, 0))
    del results["products"]["Performer"]
    with pytest.raises(ValueError, match="six methods"):
        summary.aggregate_scores(results)


def test_saved_table_and_figure_use_identical_scores() -> None:
    """Verify the generated LaTeX and embedded PNG values against the same source."""
    from PIL import Image

    scores = summary.aggregate_scores(summary.read_results(PAPER_DIR / "quark_attention.tex"))
    graphics = PAPER_DIR / "graphics"
    assert (graphics / summary.TABLE_FILE).read_text() == summary.scorecard_table(scores)
    with Image.open(graphics / summary.FIGURE_FILE) as image:
        metadata = json.loads(image.info["Description"])
        assert image.width >= 2000
    assert metadata == {method: list(values) for method, values in scores.items()}
