from pathlib import Path

import pytest

from quark_attention.context.context import (
    dataset_local_root_dir,
    get_data_dir,
    get_out_dir,
)


def test_context_uses_qua_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify repository paths are resolved from Quark Attention environment names.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary path used for isolated environment values.
    """
    out_dir: Path = tmp_path / "out"
    data_dir: Path = tmp_path / "datasets"

    monkeypatch.setenv("QUA_OUT_DIR", str(out_dir))
    monkeypatch.setenv("QUA_DATA_DIR", str(data_dir))

    assert get_out_dir() == out_dir.absolute()
    assert (
        dataset_local_root_dir(
            dataset_name="example",
            dataset_version="1.0",
            derived=False,
        )
        == (data_dir / "raw" / "example" / "1.0").absolute()
    )


@pytest.mark.parametrize("override", [None, "custom"])
def test_context_anchors_defaults_and_relative_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, override: str | None
) -> None:
    """
    Resolve the data and output directories relative to the configured checkout.

    Args:
        monkeypatch: Fixture for setting process environment variables.
        tmp_path: Temporary checkout location.
        override: Optional relative override for both directories.
    """
    monkeypatch.setenv("QUA_REPO_DIR", str(tmp_path))
    for variable in ("QUA_DATA_DIR", "QUA_OUT_DIR"):
        if override is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, override)
    assert get_out_dir() == tmp_path / (override or "out")
    assert get_data_dir() == tmp_path / (override or "data")
