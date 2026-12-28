"""CLI for full-context, transductive City-Networks attention experiments."""

import argparse
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Sequence, cast

import torch

from quark_attention.benchmarks.gnn.city_networks_data import (
    CITY_SIZES,
    DATASET_VERSION,
    SMOKE_SPLIT_SEED,
    CityGraph,
    city_networks_root,
    load_city_network,
    synthetic_city_graph,
)
from quark_attention.benchmarks.gnn.common.experiment_config import (
    ExperimentConfig,
    apply_common_overrides,
    copy_attention_settings,
    load_experiment_config,
    make_experiment_parser,
)
from quark_attention.benchmarks.gnn.common.experiment_series import run_experiment_series
from quark_attention.benchmarks.gnn.common.run_city_networks import (
    CityExperimentConfig,
    CityRunResult,
    protocol_settings,
    run_city_networks_experiment,
)
from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.context.context import get_experiments_dir
from quark_attention.models.transformer.custom_reformer.config import MAX_QUARK_NUM_BITS, ConfigCustomReformerEncoder
from quark_attention.utils.git import git_commit_sha, git_worktree_diff_sha256

CITY_PHASES = ("preliminary", "profile", "diagnostics", "comparison", "smoke")
COMPARISON_METHODS = ("quark", "lsh", "performer", "linear_transformer", "efficient_attention", "isab")


def _parser() -> argparse.ArgumentParser:
    """Build the City-Networks command-line parser.

    Returns:
        Parser with shared experiment options and City-Networks protocol and attention overrides.
    """
    parser = make_experiment_parser(
        description=__doc__ or "City-Networks runner",
        default_config="city_networks.city_networks_quark",
        default_patience=None,
        default_patience_fraction=0.0,
    )

    parser.add_argument("--city", choices=CITY_SIZES, default="paris")
    parser.add_argument("--phase", choices=CITY_PHASES, default="preliminary")
    # Accept the GraphGPS argument in saved comparison commands.
    parser.add_argument("--backbone", choices=("graphgps",), help=argparse.SUPPRESS)

    parser.add_argument(
        "--offload-saved-tensors",
        action=argparse.BooleanOptionalAction,
        help="Store GraphGPS backward tensors on CPU. Enabled by default for GraphGPS on CUDA.",
    )

    parser.add_argument("--evaluate-test", action="store_true", help="Score test once using the selected checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CPU for smoke and CUDA otherwise.")
    parser.add_argument("--split-seed", type=int, help="Only for synthetic smoke runs. Real cities use released masks.")
    parser.add_argument("--learning-rate", type=float)
    warmup = parser.add_mutually_exclusive_group()
    warmup.add_argument("--warmup-steps-fraction", type=float, help="Fraction of the optimizer budget used for warmup.")
    warmup.add_argument("--warmup-steps", type=int, help="Exact number of GraphGPS optimizer updates used for warmup.")
    parser.add_argument("--validate-every-epochs", type=int)
    parser.add_argument("--patience-epochs", type=int, help="Stop after this many epochs without a new best.")
    parser.add_argument("--timing-warmup-steps", type=int)

    parser.add_argument(
        "--tensorboard-log-steps",
        type=int,
        help="Interval for full step diagnostics. Use 0 to keep epoch metrics only.",
    )

    parser.add_argument("--quark-controller-interval-steps", type=int)
    parser.add_argument("--quark-auto-uniformity", action="store_true", help="Enable the QuARK uniformity controller.")
    parser.add_argument("--quark-target-utilization", type=float)
    parser.add_argument("--quark-uniformity-weight", type=float)
    parser.add_argument("--quark-fixed-uniformity-weight", type=float, help="Set a fixed weight and disable feedback.")
    parser.add_argument("--quark-num-bits", type=int, help="Number of routing bits per attention head.")
    parser.add_argument("--quark-per-layer-router", action="store_true")

    parser.add_argument(
        "--quark-detach-samples", action="store_true", help="Restrict auxiliary gradients to the router."
    )

    parser.add_argument("--quark-routing-loss-weight", type=float, help="Weight of the full QuARK routing loss.")
    parser.add_argument("--lsh-bucket-factors", nargs="+", type=int, help="Override LSH bucket factorization.")
    parser.add_argument("--lsh-num-hashes", type=int, help="Override the number of independent LSH hash rounds.")
    parser.add_argument("--isab-num-inducing-points", type=int, help="Override the number of learned inducing points.")
    parser.set_defaults(patience_delta=0.0)
    return parser


def _quark_overrides(config: CityExperimentConfig, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Apply routing overrides to this invocation's QuARK configuration.

    Args:
        config: Resolved method configuration with its own copy of the attention settings.
        args: Parsed routing options, including the optional fixed uniformity weight `lambda_U`.
        parser: Parser used to report invalid or conflicting routing settings.

    Raises:
        SystemExit: If the overrides require QuARK or conflict with its controller settings,
            or if a value is outside its supported range.
    """
    routing_weight: float | None = args.quark_routing_loss_weight
    fixed_weight: float | None = args.quark_fixed_uniformity_weight
    num_bits: int | None = args.quark_num_bits
    controller_interval: int | None = args.quark_controller_interval_steps
    target_utilization: float | None = args.quark_target_utilization
    initial_weight: float | None = args.quark_uniformity_weight

    controller_override = args.quark_auto_uniformity or any(
        value is not None for value in (controller_interval, target_utilization, initial_weight)
    )

    if (
        routing_weight is None
        and fixed_weight is None
        and num_bits is None
        and not controller_override
        and not args.quark_per_layer_router
        and not args.quark_detach_samples
    ):
        return

    attention = config.reformer_config.config_attention
    bucket = attention.config_bucket_attention if attention is not None else None
    router = bucket.config_quark_attention if bucket is not None else None

    if router is None:
        parser.error("Routing overrides require QuARK attention.")

    if fixed_weight is not None:
        if controller_override or not math.isfinite(fixed_weight) or fixed_weight < 0:
            parser.error("Fixed uniformity must be finite, nonnegative, and used without controller overrides.")

        router.attention_bucket_auto_uniformity = False
        router.attention_bucket_uniformity_weight = fixed_weight

    if num_bits is not None:
        if not 1 <= num_bits <= MAX_QUARK_NUM_BITS:
            parser.error(f"--quark-num-bits must be in [1, {MAX_QUARK_NUM_BITS}].")

        router.num_bits = num_bits

    if args.quark_per_layer_router:
        router.share_routing_encoder = False

    if args.quark_detach_samples:
        router.quark_auxiliary_detach_samples = True

    if args.quark_auto_uniformity:
        router.attention_bucket_auto_uniformity = True

    if controller_override and not router.attention_bucket_auto_uniformity:
        parser.error("Uniformity overrides require the QuARK controller.")

    if routing_weight is not None:
        if not math.isfinite(routing_weight) or routing_weight < 0:
            parser.error("--quark-routing-loss-weight must be finite and nonnegative.")
        router.attention_bucket_routing_loss_weight = routing_weight

    if controller_interval is not None:
        if controller_interval <= 0:
            parser.error("--quark-controller-interval-steps must be positive.")

        router.attention_bucket_uniformity_controller_interval_steps = controller_interval

    if target_utilization is not None:
        if not 0 <= target_utilization <= 1:
            parser.error("--quark-target-utilization must be in [0, 1].")

        router.attention_bucket_target_utilization = target_utilization

    if initial_weight is not None:
        if not (
            router.attention_bucket_uniformity_weight_min
            <= initial_weight
            <= router.attention_bucket_uniformity_weight_max
        ):
            parser.error("--quark-uniformity-weight must be within the controller bounds.")

        router.attention_bucket_uniformity_weight = initial_weight


def _lsh_overrides(config: CityExperimentConfig, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Apply explicit LSH bucket and hash-round settings to the run configuration.

    Args:
        config: Resolved method configuration to update in place.
        args: Overrides for even bucket factors and a positive number of hash rounds.
        parser: Parser used to report invalid or incompatible overrides.

    Raises:
        SystemExit: If an override is invalid or applied to a method without LSH.
    """
    factors, hashes = args.lsh_bucket_factors, args.lsh_num_hashes

    if factors is None and hashes is None:
        return

    attention = config.reformer_config.config_attention
    bucket = attention.config_bucket_attention if attention is not None else None
    lsh = bucket.config_lsh_attention if bucket is not None else None

    if config.method != "lsh" or bucket is None or lsh is None:
        parser.error("--lsh-bucket-factors and --lsh-num-hashes require LSH.")

    try:
        bucket.config_lsh_attention = replace(
            lsh,
            num_buckets=factors if factors is not None else lsh.num_buckets,
            num_hashes=hashes if hashes is not None else lsh.num_hashes,
        )
    except ValueError as error:
        parser.error(f"Invalid LSH settings: {error}")


def _validate_options(config: CityExperimentConfig, parser: argparse.ArgumentParser) -> None:
    """Check the resolved precision, seed range, schedule, and diagnostic settings.

    Args:
        config: Fully resolved experiment settings after CLI overrides.
        parser: Parser used to report invalid settings.

    Raises:
        SystemExit: If a setting is out of range or incompatible with the run phase.
    """
    if config.use_bf16_amp:
        parser.error("City-Networks uses FP32 without autocast.")

    if config.num_experiments < 1 or config.num_epochs < 1:
        parser.error("The epoch and run counts must be positive.")

    if not 0 <= config.seed <= 2**32 - config.num_experiments:
        parser.error("Training seeds must be in the NumPy uint32 range.")

    if config.split_seed is not None and not 0 <= config.split_seed < 2**63:
        parser.error("The synthetic split seed must be in [0, 2**63).")

    if config.validation_every_epochs < 1 or config.timing_warmup_steps < 0:
        parser.error("Validation cadence must be positive and timing warmup must be nonnegative.")

    if config.tensorboard_log_steps < 0:
        parser.error("Diagnostic logging cadence must be nonnegative.")

    if config.tensorboard_log_steps > 0 and (
        config.phase not in ("diagnostics", "smoke") or not config.log_to_tensorboard_global
    ):
        parser.error("Step diagnostics require TensorBoard and a diagnostics or smoke run.")

    if not math.isfinite(config.learning_rate) or config.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive.")

    if config.patience is not None and config.patience < 1:
        parser.error("Early-stopping patience must be positive.")

    if not math.isfinite(config.patience_delta) or config.patience_delta < 0:
        parser.error("Patience tolerance must be finite and nonnegative.")

    if config.patience_min_epochs is not None and config.patience_min_epochs < 0:
        parser.error("Minimum epochs before stopping must be nonnegative.")

    if not 0 <= config.patience_min_epoch_fraction <= 1:
        parser.error("Minimum-epoch fraction must be in [0, 1].")


def _set_warmup(config: CityExperimentConfig, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Resolve the warmup count and fraction for the planned optimizer budget.

    Args:
        config: Experiment settings with the validated number of optimizer updates.
        args: Optional exact or fractional warmup override.
        parser: Parser used to report invalid or incompatible overrides.

    Raises:
        SystemExit: If the warmup is invalid or changes the GraphGPS comparison schedule.
    """
    steps: int | None = args.warmup_steps
    fraction: float | None = args.warmup_steps_fraction

    if steps is not None and not 0 <= steps <= config.num_epochs:
        parser.error("--warmup-steps must be between zero and the planned number of updates.")

    if fraction is not None and not 0 <= fraction < 1:
        parser.error("Warmup fraction must be in [0, 1).")

    default_steps = min(config.num_warmup_steps, config.num_epochs)
    default_fraction = default_steps / config.num_epochs

    if config.phase == "comparison" and (
        steps not in (None, default_steps) or fraction not in (None, default_fraction)
    ):
        parser.error(f"The GraphGPS comparison uses exactly {default_steps} warmup updates.")

    if steps is not None:
        config.num_warmup_steps = steps
        config.warmup_steps_fraction = steps / config.num_epochs
    elif fraction is not None and fraction != default_fraction:
        config.num_warmup_steps = int(config.num_epochs * fraction)
        config.warmup_steps_fraction = fraction
    else:
        config.num_warmup_steps = default_steps
        config.warmup_steps_fraction = default_fraction


def _validate_comparison(
    config: CityExperimentConfig, default_model: ConfigCustomReformerEncoder, parser: argparse.ArgumentParser
) -> None:
    """Require the fixed comparison protocol while allowing individual paper seeds.

    Args:
        config: Resolved settings for a final comparison run.
        default_model: Unmodified attention configuration from the selected method module.
        parser: Parser used to report a protocol override.

    Raises:
        SystemExit: If the command changes a comparison setting or uses a seed outside the paper series.
    """
    if config.seed < base.seed or config.seed + config.num_experiments > base.seed + base.num_experiments:
        parser.error("Comparison runs must use a subset of seeds 52, 53, and 54.")

    for actual, expected, option in (
        (config.learning_rate, base.learning_rate, "--learning-rate"),
        (config.validation_every_epochs, base.validation_every_epochs, "--validate-every-epochs"),
        (config.timing_warmup_steps, base.timing_warmup_steps, "--timing-warmup-steps"),
        (config.patience_delta, 0.0, "--patience-delta"),
        (config.patience_min_epochs, None, "--patience-min-epochs"),
        (config.patience_min_epoch_fraction, 0.0, "--patience-min-epoch-fraction"),
        (config.device_name, "cuda", "--device"),
        (config.offload_saved_tensors, True, "--no-offload-saved-tensors"),
        (config.log_to_tensorboard_global, True, "--disable-tensorboard"),
    ):
        if actual != expected:
            parser.error(f"Comparison requires the default for {option}. Use --phase preliminary for overrides.")

    if config.reformer_config != default_model:
        parser.error(f"Comparison requires the default {config.method} attention settings. Use --phase preliminary.")


def get_experiment_config(argv: Sequence[str] | None = None) -> CityExperimentConfig:
    """Load an independent method configuration and validate the CLI choices.

    Args:
        argv: Arguments without the executable name.

    Returns:
        Resolved City-Networks settings for one run series.

    Raises:
        SystemExit: If the requested configuration or one of the CLI options is invalid.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    name = args.config if "." in args.config else f"city_networks.{args.config}"
    prefix = "city_networks.city_networks_"

    if not name.startswith(prefix):
        parser.error("Choose a City-Networks attention configuration.")

    if args.phase == "comparison" and name.removeprefix(prefix) not in COMPARISON_METHODS:
        parser.error("Choose one of the six City-Networks comparison configurations.")

    try:
        config = cast(CityExperimentConfig, load_experiment_config(name=name))
    except ModuleNotFoundError as error:
        if error.name != f"quark_attention.benchmarks.gnn.configs.{name}":
            raise

        parser.error(f"Unknown City-Networks configuration {name!r}.")

    default_model = config.reformer_config
    copy_attention_settings(config=config)

    if args.phase == "comparison" and args.num_epochs not in (None, config.num_epochs):
        parser.error(f"The GraphGPS comparison uses exactly {config.num_epochs} optimizer steps.")

    if args.phase != "comparison":
        config.num_experiments = 1

    apply_common_overrides(config=config, args=args)
    config.patience_epochs = args.patience_epochs

    if config.patience_epochs is not None:
        if args.disable_early_stopping or config.patience_epochs < 1:
            parser.error("--patience-epochs requires a positive interval and early stopping enabled.")

        config.patience = None

    config.city = args.city
    config.phase = args.phase
    config.evaluate_test = args.evaluate_test
    config.device_name = args.device if args.device is not None else ("cpu" if args.phase == "smoke" else "cuda")

    config.offload_saved_tensors = (
        args.offload_saved_tensors if args.offload_saved_tensors is not None else config.device_name == "cuda"
    )

    config.split_seed = args.split_seed

    if config.phase == "smoke":
        if config.split_seed is None:
            config.split_seed = SMOKE_SPLIT_SEED

        if args.num_epochs is None:
            config.num_epochs = 2
    elif config.split_seed is not None:
        parser.error("A split seed is only supported for synthetic smoke runs. Real cities use official masks.")

    if config.phase == "profile" and args.num_epochs is None:
        config.num_epochs = 5

    if config.phase == "comparison" and (config.patience is not None or config.patience_epochs is not None):
        parser.error("GraphGPS comparisons require early stopping to be disabled.")

    if config.phase == "diagnostics" and args.tensorboard_log_steps is None and not args.disable_tensorboard:
        config.tensorboard_log_steps = base.diagnostic_every_steps

    for argument, setting in (
        ("learning_rate", "learning_rate"),
        ("validate_every_epochs", "validation_every_epochs"),
        ("tensorboard_log_steps", "tensorboard_log_steps"),
        ("timing_warmup_steps", "timing_warmup_steps"),
    ):
        value = getattr(args, argument)

        if value is not None:
            setattr(config, setting, value)

    city = "synthetic" if config.phase == "smoke" else config.city
    config.experiment_base_name = f"city_networks_{city}_graphgps_{config.method}"

    if config.experiments_dir is None:
        config.experiments_dir = get_experiments_dir() / "city-networks" / city / config.phase

    _quark_overrides(config, args, parser)
    _lsh_overrides(config, args, parser)

    if args.isab_num_inducing_points is not None:
        attention = config.reformer_config.config_attention

        if config.method != "isab" or attention is None or args.isab_num_inducing_points < 1:
            parser.error("--isab-num-inducing-points requires ISAB and a positive integer.")

        attention.isab_num_inducing_points = args.isab_num_inducing_points

    _validate_options(config, parser)
    _set_warmup(config, args, parser)

    if config.phase == "comparison":
        _validate_comparison(config, default_model, parser)

    return config


def set_context_length(*, config: CityExperimentConfig, nodes: int) -> int:
    """Set the model's padded length based on the complete graph size.

    Args:
        config: Independent method config to update.
        nodes: Unpadded number of nodes in the full graph.

    Returns:
        Sequence length after the configured model's chunk padding.

    Raises:
        ValueError: If the graph is empty or attention settings are missing.
    """
    attention = config.reformer_config.config_attention

    if nodes < 1 or attention is None:
        raise ValueError("A nonempty graph and attention settings are required.")

    pad_to_chunk = config.method in ("quark", "lsh")
    padded = nodes + (-nodes % attention.attn_chunk_length) if pad_to_chunk else nodes
    config.reformer_config.max_sequence_length = padded
    return padded


def _effective_config(
    *,
    graph: CityGraph,
    git_revision: str | None,
    git_patch_sha256: str | None,
    experiment_config: ExperimentConfig,
    run_id: int | None = None,
    seed: int | None = None,
) -> dict[str, object]:
    """Record the effective configuration and provenance for reproduction.

    Args:
        graph: Full graph whose dimensions and split metadata were resolved before training.
        git_revision: Source commit at series launch, if available.
        git_patch_sha256: Digest of the tracked source changes at series launch, if available.
        experiment_config: Resolved City-Networks configuration for the series.
        run_id: One-based run identifier, omitted for the series-level record.
        seed: Actual training seed, omitted for the series-level record.

    Returns:
        Settings and provenance to serialize to the effective configuration file.
    """
    config = cast(CityExperimentConfig, experiment_config)
    city = "synthetic" if config.phase == "smoke" else config.city

    return {
        "dataset_name": "city-networks",
        "dataset_version": DATASET_VERSION,
        "dataset_root_dir": city_networks_root() if graph.split_source == "released" else None,
        "city": city,
        "augmented": True,
        "phase": config.phase,
        "method": config.method,
        "config_file": config.config_file,
        "git_commit_sha": git_revision,
        "git_worktree_diff_sha256": git_patch_sha256,
        "graph_sha256": graph.graph_sha256,
        "split_source": graph.split_source,
        "split_counts": graph.split_counts,
        "split_sha256": graph.split_sha256,
        "split_seed": graph.split_seed,
        "context_mode": "full_graph",
        "context_nodes": graph.features.shape[0],
        "input_features": graph.features.shape[1],
        "padded_context_nodes": config.reformer_config.max_sequence_length,
        "seed": config.seed,
        "run_id": run_id,
        "run_seed": seed,
        "num_experiments": config.num_experiments,
        "precision": "fp32",
        "device": config.device_name,
        "log_to_tensorboard": config.log_to_tensorboard_global,
        "tensorboard_log_steps": config.tensorboard_log_steps,
        "graphgps_config": config.reformer_config,
        **protocol_settings(config),
    }


def _run(
    *,
    graph: CityGraph,
    experiment_dir: Path,
    experiment_config: ExperimentConfig,
    device: torch.device,
    best_model_checkpoint_path: Path,
) -> CityRunResult:
    """Adapt the shared experiment-series callback to train one City-Networks seed.

    Args:
        graph: Full graph with the same split masks for every seed in the series.
        experiment_dir: Directory for this seed's logs and outputs.
        experiment_config: Resolved City-Networks training configuration.
        device: Training and evaluation device.
        best_model_checkpoint_path: Destination for the weights selected by validation accuracy.

    Returns:
        Per-seed metrics, timing, and provenance for the shared result writer.
    """
    return run_city_networks_experiment(
        graph=graph,
        config=cast(CityExperimentConfig, experiment_config),
        experiment_dir=experiment_dir,
        device=device,
        best_model_checkpoint_path=best_model_checkpoint_path,
    )


def main() -> None:
    """Load the fixed graph and launch the configured City-Networks seed series.

    Raises:
        RuntimeError: If CUDA is requested but unavailable.
    """
    config = get_experiment_config()

    if config.device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --phase smoke for CPU validation.")

    torch.set_float32_matmul_precision("highest")

    if config.phase == "smoke":
        graph = synthetic_city_graph(
            split_seed=config.split_seed if config.split_seed is not None else SMOKE_SPLIT_SEED
        )
    else:
        graph = load_city_network(city=config.city)

    set_context_length(config=config, nodes=graph.features.shape[0])

    run_experiment_series(
        config=config,
        run_experiment=partial(_run, graph=graph),
        effective_config=partial(
            _effective_config,
            graph=graph,
            git_revision=git_commit_sha(),
            git_patch_sha256=git_worktree_diff_sha256(),
        ),
        device_name=config.device_name,
    )


if __name__ == "__main__":
    main()
