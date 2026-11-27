import dataclasses
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from quark_attention.utils.logs import logger_qa


def git_commit_sha() -> Optional[str]:
    """
    Return the current Git commit SHA when available.

    Returns:
        Current `HEAD` commit SHA, or `None` when Git metadata cannot be read.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return completed.stdout.strip()


def _json_safe(value: Any) -> Any:
    """
    Convert common experiment values to JSON-serializable Python objects.

    Args:
        value: Arbitrary metric, path, tensor, or nested container.

    Returns:
        A JSON-serializable representation suitable for metadata files.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))

    if isinstance(value, Path):
        return value.as_posix()

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()

        return value.detach().cpu().tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]

    return value


def _replace_path_atomically(source_path: Path, target_path: Path) -> None:
    """
    Move a fully written temporary file into place.

    Args:
        source_path: Temporary file path.
        target_path: Final destination path.
    """
    source_path.replace(target_path)


def save_best_model_checkpoint(
    *,
    checkpoint_path: Path,
    model_state_dict: Mapping[str, torch.Tensor],
    metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Persist a best-validation model checkpoint atomically.

    Args:
        checkpoint_path: Destination `.pt` checkpoint path.
        model_state_dict: CPU state dict for the best validation model.
        metadata: Optional run metadata saved next to the state dict.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp")

    payload: Dict[str, Dict[str, Any]] = {
        "model_state_dict": dict(model_state_dict),
        "metadata": _json_safe(metadata or {}),
    }

    torch.save(payload, temporary_path)
    _replace_path_atomically(source_path=temporary_path, target_path=checkpoint_path)
    logger_qa.info("Saved best model checkpoint to: %s", checkpoint_path)


def save_run_result(
    *,
    run_result_path: Path,
    result: Mapping[str, Any],
) -> None:
    """
    Persist one completed run result as JSON.

    Args:
        run_result_path: Destination JSON path inside the run directory.
        result: Completed run result dictionary.
    """
    run_result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path = run_result_path.with_name(f"{run_result_path.name}.tmp")

    with open(temporary_path, "w") as handle:
        json.dump(_json_safe(result), handle, indent=2, sort_keys=True)
        handle.write("\n")

    _replace_path_atomically(source_path=temporary_path, target_path=run_result_path)
    logger_qa.info("Saved run result JSON to: %s", run_result_path)


def save_effective_config(
    *,
    effective_config_path: Path,
    config: Mapping[str, Any],
) -> None:
    """
    Persist a materialized experiment configuration as JSON.

    Args:
        effective_config_path: Destination JSON path inside the experiment directory.
        config: Effective configuration values for the run or experiment.
    """
    effective_config_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path = effective_config_path.with_name(f"{effective_config_path.name}.tmp")

    with open(temporary_path, "w") as handle:
        json.dump(_json_safe(config), handle, indent=2, sort_keys=True)
        handle.write("\n")

    _replace_path_atomically(
        source_path=temporary_path,
        target_path=effective_config_path,
    )

    logger_qa.info("Saved effective config JSON to: %s", effective_config_path)


def persist_experiment_results(
    *,
    experiment_dir: Path,
    experiment_name: str,
    results: Sequence[Mapping[str, Any]],
    expected_runs: int,
) -> None:
    """
    Write aggregate result files for all runs completed so far.

    This function is intentionally safe to call after every run. If a later run crashes or the host reboots,
    `all_run_results.csv` and `summary_stats.txt` still contain every completed run.

    Args:
        experiment_dir: Root directory for the experiment series.
        experiment_name: Human-readable experiment name.
        results: Results completed so far.
        expected_runs: Total intended number of runs.
    """
    if not results:
        return

    experiment_dir.mkdir(parents=True, exist_ok=True)
    results_df: pd.DataFrame = pd.DataFrame(results)
    results_csv_path: Path = experiment_dir / "all_run_results.csv"

    temporary_csv_path: Path = results_csv_path.with_name(f"{results_csv_path.name}.tmp")

    results_df.to_csv(temporary_csv_path, index=False)

    _replace_path_atomically(
        source_path=temporary_csv_path,
        target_path=results_csv_path,
    )

    logger_qa.info(
        "Saved raw results for %d/%d completed runs to: %s",
        len(results),
        expected_runs,
        results_csv_path,
    )

    stats: pd.DataFrame = results_df.describe().loc[["mean", "std"]]
    stats_txt_path: Path = experiment_dir / "summary_stats.txt"
    temporary_stats_path: Path = stats_txt_path.with_name(f"{stats_txt_path.name}.tmp")

    with open(temporary_stats_path, "w") as handle:
        handle.write(f"Summary Statistics for '{experiment_name}' over {len(results)}/{expected_runs} completed runs\n")
        handle.write("=" * 50 + "\n")
        handle.write(stats.to_string())
        handle.write("\n")

    _replace_path_atomically(
        source_path=temporary_stats_path,
        target_path=stats_txt_path,
    )

    logger_qa.info("Saved summary statistics to: %s", stats_txt_path)
    logger_qa.info("\n--- Summary Statistics")
    logger_qa.info(stats)
