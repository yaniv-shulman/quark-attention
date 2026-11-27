import os
from datetime import datetime as dt
from datetime import timezone
from pathlib import Path
from typing import Optional

dt_now = dt.now
REPO_ROOT = Path(__file__).resolve().parents[3]


def _configured_path(variable: str, default: str) -> Path:
    """
    Resolve a configurable directory relative to the checkout.

    Args:
        variable: Environment variable holding an optional path override.
        default: Directory name to use if the variable is unset or empty.

    Returns:
        The configured absolute path.
    """
    default_root = REPO_ROOT if (REPO_ROOT / "pyproject.toml").is_file() else Path.cwd()
    root = Path(os.environ.get("QUA_REPO_DIR") or default_root).expanduser()
    configured = Path(os.environ.get(variable) or default).expanduser()
    return (root / configured).absolute()


def get_out_dir() -> Path:
    """
    Return the output directory configured to use.

    Returns:
        The output directory.
    """
    return _configured_path(variable="QUA_OUT_DIR", default="out")


def get_data_dir() -> Path:
    """
    Return the base data directory configured to use.

    Returns:
        The data directory.
    """
    return _configured_path(variable="QUA_DATA_DIR", default="data")


def get_experiments_dir(out_dir: Optional[Path] = None) -> Path:
    """
    Return the experiments root directory.

    Args:
        out_dir: The output directory. If None, uses the configured output directory.

    Returns:
        The experiments directory.
    """
    if out_dir is None:
        out_dir = get_out_dir()
    return out_dir.joinpath("experiments").absolute()


def get_experiment_name(experiment_base_name: str, unique_postfix: Optional[str] = None) -> str:
    """
    Build a unique experiment name.

    Args:
        experiment_base_name: The base experiment name.
        unique_postfix: Optional unique postfix. If None, uses a UTC timestamp.

    Returns:
        The unique experiment name.
    """
    postfix: str = unique_postfix if unique_postfix is not None else str(int(dt_now(timezone.utc).timestamp()))
    separator: str = "_" if len(postfix) > 0 else ""
    return f"{experiment_base_name}{separator}{postfix}"


def get_experiment_dir(experiment_name: str, experiments_dir: Optional[Path] = None) -> Path:
    """
    Return the output directory for one experiment.

    Args:
        experiment_name: The experiment name.
        experiments_dir: Optional experiments root directory.

    Returns:
        The experiment directory path.
    """
    if experiments_dir is None:
        experiments_dir = get_experiments_dir()
    return experiments_dir.joinpath(experiment_name).absolute()


def dataset_local_root_dir(
    dataset_name: str,
    dataset_version: Optional[str],
    derived: bool,
    data_dir: Optional[Path] = None,
) -> Path:
    """
    Build the local dataset root directory path.

    Args:
        dataset_name: The dataset name.
        dataset_version: Optional dataset version.
        derived: Whether to use the derived datasets folder.
        data_dir: Optional base data directory. Defaults to `get_data_dir()`.

    Returns:
        The dataset local root directory.
    """
    if data_dir is None:
        data_dir = get_data_dir()

    datasets_dir: Path = data_dir if data_dir.name == "datasets" else data_dir.joinpath("datasets")
    split_dir: str = "derived" if derived else "raw"
    dataset_dir: Path = datasets_dir.joinpath(split_dir, dataset_name)

    if dataset_version is not None:
        dataset_dir = dataset_dir.joinpath(dataset_version)

    return dataset_dir.absolute()
