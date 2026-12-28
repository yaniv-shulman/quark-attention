"""Run benchmark seed series and persist results as each seed completes."""

import shutil
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np
import torch

from quark_attention.benchmarks.gnn.common.experiment_config import ExperimentConfig
from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    persist_experiment_results,
    save_effective_config,
    save_run_result,
)
from quark_attention.context.context import get_experiment_dir, get_experiment_name
from quark_attention.utils.gnn_common import setup_single_device
from quark_attention.utils.logs import logger_qa, setup_local_logging


class RunExperiment(Protocol):
    """Run one training, validation, and test job for a benchmark."""

    def __call__(
        self,
        *,
        experiment_dir: Path,
        experiment_config: ExperimentConfig,
        device: torch.device,
        best_model_checkpoint_path: Path,
    ) -> dict[str, Any]: ...


class EffectiveConfig(Protocol):
    """Produce the effective configuration for a series or an individual run."""

    def __call__(
        self,
        *,
        experiment_config: ExperimentConfig,
        run_id: int | None = None,
        seed: int | None = None,
    ) -> Mapping[str, Any]: ...


def run_experiment_series(
    *,
    config: ExperimentConfig,
    run_experiment: RunExperiment,
    effective_config: EffectiveConfig | None = None,
    public_config: Mapping[str, Any] | None = None,
    device_name: str | None = None,
) -> None:
    """Run consecutive seeds and write per-run and aggregate results.

    Each completed run is persisted before the next seed begins, so a
    training failure leaves the completed runs available for analysis.

    Args:
        config: Resolved benchmark configuration, including the base seed.
        run_experiment: Benchmark-specific function that runs one seed.
        effective_config: Optional serializer for the series and each completed run.
        public_config: Optional configuration values to include in the series log.
        device_name: Explicit compute device, or automatic CUDA/CPU selection.

    Raises:
        FileExistsError: If the experiment directory has already been used.
    """
    experiment_name = get_experiment_name(
        experiment_base_name=config.experiment_base_name,
        unique_postfix=config.unique_postfix,
    )
    experiment_dir = get_experiment_dir(experiment_name=experiment_name, experiments_dir=config.experiments_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    collision = f"Experiment directory is already in use: {experiment_dir}. Choose a different --unique-postfix."
    if next(experiment_dir.iterdir(), None) is not None:
        raise FileExistsError(collision)

    # Reserve the first run directory before writing metadata, even if another process found the directory empty.
    try:
        (experiment_dir / "run_01").mkdir()
    except FileExistsError as error:
        raise FileExistsError(collision) from error

    shutil.copyfile(config.config_file, experiment_dir / config.config_file.name)

    if effective_config is not None:
        save_effective_config(
            effective_config_path=experiment_dir / "effective_config.json",
            config=effective_config(experiment_config=config),
        )

    setup_local_logging(logs_dir=experiment_dir)
    if public_config is not None:
        logger_qa.info(public_config)

    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = setup_single_device(device_name=device_name, device_id=0)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    logger_qa.info("Running on %s", device)

    results: list[dict[str, Any]] = []
    for run_id in range(1, config.num_experiments + 1):
        run_dir = experiment_dir / f"run_{run_id:02d}"
        if run_id > 1:
            run_dir.mkdir()
        logger_qa.info("\n--- Experiment run %d/%d", run_id, config.num_experiments)

        seed = config.seed + run_id - 1
        torch.manual_seed(seed)
        np.random.seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        result = run_experiment(
            experiment_dir=run_dir,
            experiment_config=config,
            device=device,
            best_model_checkpoint_path=run_dir / "best_model_checkpoint.pt",
        )
        result.update(run_id=run_id, seed=seed)
        results.append(result)

        if effective_config is not None:
            save_effective_config(
                effective_config_path=run_dir / "effective_config.json",
                config=effective_config(experiment_config=config, run_id=run_id, seed=seed),
            )

        save_run_result(run_result_path=run_dir / "run_result.json", result=result)
        persist_experiment_results(
            experiment_dir=experiment_dir,
            experiment_name=experiment_name,
            results=results,
            expected_runs=config.num_experiments,
        )

    logger_qa.info("\nDone.")
