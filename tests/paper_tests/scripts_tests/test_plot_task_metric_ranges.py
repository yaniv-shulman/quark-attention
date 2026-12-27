"""Check the source data for the reported task-metric ranges."""

from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from paper.scripts import plot_task_metric_ranges as ranges


def test_ranges_match_manuscript_medians() -> None:
    """Check the benchmark and backend ranges, including Paris."""
    results = ranges.read_results(ranges.PAPER_DIR)
    assert sum(len(metrics) for methods in results.values() for metrics in methods.values()) == 66
    assert results["OpenABC-D"]["QuARK"]["Node MAE"] == (20004, 24450, 27416)
    assert results["City-Networks Paris"]["QuARK"]["Test accuracy"] == (0.5024, 0.5038, 0.5078)
    assert results["City-Networks Paris"]["LSH"]["Val. accuracy"] == (0.4898, 0.4949, 0.4952)
    assert results["MalNetTiny backends"]["Sorted chunks"]["Val. accuracy"] == (0.874, 0.874, 0.888)


@pytest.mark.parametrize(
    ("values", "message"),
    [("0.804,0.817,0.822", "medians differ"), ("0.820,0.816,0.822", "Invalid or duplicate range")],
)
def test_invalid_range_data_fails(tmp_path: Path, values: str, message: str) -> None:
    """Reject invalid ranges and medians that diverge from the manuscript.

    Args:
        tmp_path: Temporary directory for the manuscript and modified CSV.
        values: Replacement minimum, median, and maximum CSV cell values.
        message: Expected validation error text.
    """
    graphics = tmp_path / "graphics"
    graphics.mkdir()
    original = ranges.PAPER_DIR / "graphics" / ranges.DATA_FILE
    changed = original.read_text().replace("0.804,0.816,0.822", values, 1)
    (graphics / ranges.DATA_FILE).write_text(changed)
    manuscript = "quark_attention.tex"
    (tmp_path / manuscript).write_text((ranges.PAPER_DIR / manuscript).read_text())
    with pytest.raises(ValueError, match=message):
        ranges.read_results(tmp_path)


def test_check_verifies_shipped_figure_and_endpoints(mocker: MockerFixture) -> None:
    """Check the shipped figure hash and exact appendix against the CSV.

    Args:
        mocker: Pytest fixture for replacing the command-line arguments.
    """
    mocker.patch("sys.argv", ["plot_task_metric_ranges.py", "--check"])
    ranges.main()
