"""Argument parsing and configuration overrides shared by the benchmark CLIs."""

import argparse
import copy
import importlib
from pathlib import Path
from types import ModuleType
from typing import cast

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder
from quark_attention.utils.gnn_common import DEFAULT_PATIENCE_DELTA
from quark_attention.utils.logs import logger_qa


class ExperimentConfig(ModuleType):
    """A resolved copy of a benchmark module and its common runner options."""

    config_file: Path
    experiment_base_name: str
    experiments_dir: Path | None
    unique_postfix: str | None
    num_epochs: int
    num_experiments: int
    seed: int
    use_bf16_amp: bool
    disable_tqdm: bool
    log_to_tensorboard_global: bool
    tensorboard_log_steps: int
    patience: int | None
    patience_delta: float
    patience_min_epochs: int | None
    patience_min_epoch_fraction: float


def make_experiment_parser(
    *,
    description: str,
    default_config: str,
    default_patience: int | None,
    default_patience_fraction: float,
    config_help: str = "Config module below quark_attention.benchmarks.gnn.configs.",
) -> argparse.ArgumentParser:
    """Define the arguments shared by all three benchmark entry points.

    Args:
        description: Help text describing the benchmark.
        default_config: Dotted path below the benchmark config package.
        default_patience: Default patience in validation checks, or None to disable early stopping.
        default_patience_fraction: Fraction of epochs before patience counts.
        config_help: Help text for the configuration name.

    Returns:
        Argument parser to extend with the benchmark's own options.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=default_config, help=config_help)
    parser.add_argument("--num-experiments", type=int, help="Override the number of runs.")
    parser.add_argument("--num-epochs", type=int, help="Override the number of training epochs.")

    parser.add_argument(
        "--seed",
        type=int,
        help=("Override the base seed. With --num-experiments 1, use the original run's seed to reproduce that run."),
    )

    parser.add_argument(
        "--use-bf16-amp",
        action="store_true",
        help="Enable BF16 autocast/AMP for training forward and loss computation.",
    )

    parser.add_argument("--disable-tqdm", action="store_true", help="Disable training and evaluation progress bars.")
    parser.add_argument("--disable-tensorboard", action="store_true", help="Disable TensorBoard logging.")

    parser.add_argument(
        "--experiments-dir",
        type=Path,
        help="Optional experiments root directory. Defaults to QUA_OUT_DIR/experiments.",
    )

    parser.add_argument("--unique-postfix", help="Use an exact postfix for the experiment directory name.")

    parser.add_argument(
        "--patience",
        type=int,
        default=default_patience,
        help="Number of validation checks to tolerate without improvement (default: %(default)s).",
    )

    parser.add_argument(
        "--disable-early-stopping",
        action="store_true",
        help="Run all configured epochs without early stopping.",
    )

    parser.add_argument(
        "--patience-delta",
        type=float,
        default=DEFAULT_PATIENCE_DELTA,
        help="Validation metric tolerance for checkpoint selection or patience, depending on the benchmark.",
    )

    parser.add_argument("--patience-min-epochs", type=int, help="Completed epochs before patience counts.")

    parser.add_argument(
        "--patience-min-epoch-fraction",
        type=float,
        default=default_patience_fraction,
        help="Fraction of epochs before patience counts if --patience-min-epochs is omitted (default: %(default)s).",
    )

    return parser


def load_experiment_config(*, name: str) -> ExperimentConfig:
    """Load a fresh configuration namespace for one invocation.

    Args:
        name: Dotted module name relative to the benchmark config package.

    Returns:
        A copy of the module namespace, including its inherited settings.
        Callers must copy nested settings before applying overrides to them.
    """
    module = importlib.import_module(f"quark_attention.benchmarks.gnn.configs.{name}")
    config = ExperimentConfig(module.__name__, module.__doc__)
    vars(config).update(vars(module))
    logger_qa.info("Successfully loaded configuration from: %s", module.__name__)
    return config


def apply_common_overrides(*, config: ExperimentConfig, args: argparse.Namespace) -> None:
    """Apply parsed overrides common to the benchmark experiment commands.

    Args:
        config: Configuration namespace for the current run series.
        args: Values parsed by a benchmark argument parser.
    """
    for name in ("num_experiments", "num_epochs", "seed", "unique_postfix"):
        value = getattr(args, name)

        if value is not None:
            setattr(config, name, value)
            logger_qa.info("Overriding %s to %s.", name, value)

    if args.use_bf16_amp:
        config.use_bf16_amp = True
        logger_qa.info("Enabling BF16 autocast/AMP from command line argument.")

    if args.disable_tqdm:
        config.disable_tqdm = True
        logger_qa.info("Disabling tqdm progress bars from command line argument.")

    if args.disable_tensorboard:
        config.log_to_tensorboard_global = False
        config.tensorboard_log_steps = 0
        logger_qa.info("Disabling TensorBoard logging from command line argument.")

    if args.experiments_dir is not None:
        config.experiments_dir = args.experiments_dir.absolute()
        logger_qa.info("Overriding experiments directory to %s.", config.experiments_dir)

    config.patience = None if args.disable_early_stopping else args.patience
    config.patience_delta = args.patience_delta
    config.patience_min_epochs = args.patience_min_epochs
    config.patience_min_epoch_fraction = args.patience_min_epoch_fraction


def copy_attention_settings(*, config: ExperimentConfig) -> ConfigCustomReformerEncoder:
    """Copy the model and its named attention settings as one object graph.

    Args:
        config: Configuration namespace that will receive an attention override.

    Returns:
        Independent encoder config. The named attention settings in the
        invocation's namespace share the same copies as the nested encoder.
    """
    names = ("reformer_config", "config_attention", "config_bucket_attention", "config_quark_attention")
    settings = copy.deepcopy({name: getattr(config, name) for name in names if hasattr(config, name)})
    vars(config).update(settings)
    return cast(ConfigCustomReformerEncoder, settings["reformer_config"])
