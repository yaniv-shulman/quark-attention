"""CLI for full-context, transductive City-Networks attention experiments."""

import argparse
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Sequence, cast

import torch

from quark_attention.benchmarks.gnn.city_networks_data import (
    CITY_SIZES,
    DATASET_VERSION,
    SMOKE_SPLIT_SEED,
    CityGraph,
    append_random_walk_encoding,
    city_networks_root,
    load_city_network,
    random_walk_cache_dir,
    synthetic_city_graph,
)
from quark_attention.benchmarks.gnn.common.experiment_config import (
    ExperimentConfig,
    apply_common_overrides,
    copy_attention_settings,
    load_experiment_config,
    make_experiment_parser,
)
from quark_attention.benchmarks.gnn.common.experiment_persistence import git_commit_sha
from quark_attention.benchmarks.gnn.common.experiment_series import run_experiment_series
from quark_attention.benchmarks.gnn.common.run_city_networks import (
    CityExperimentConfig,
    protocol_settings,
    run_city_networks_experiment,
)
from quark_attention.context.context import get_experiments_dir
from quark_attention.models.transformer.custom_reformer.config import MAX_QUARK_NUM_BITS
from quark_attention.utils.gnn_common import DEFAULT_PATIENCE_DELTA

CITY_PHASES = ("preliminary", "profile", "diagnostics", "comparison", "smoke")
GRAPHGPS_LAYERS = 16
GRAPHGPS_HEADS = 1


def _parser() -> argparse.ArgumentParser:
    parser = make_experiment_parser(
        description=__doc__ or "City-Networks runner",
        default_config="city_networks.city_networks_quark",
        default_patience=10,
        default_patience_fraction=0.5,
    )
    parser.add_argument("--city", choices=CITY_SIZES, default="paris")
    parser.add_argument("--phase", choices=CITY_PHASES, default="preliminary")
    parser.add_argument("--backbone", choices=("products", "graphgps"), default="products")
    parser.add_argument("--graphgps-width", type=int, help="GraphGPS hidden width (released Paris setting: 32).")
    parser.add_argument("--offload-saved-tensors", action="store_true", help="Store GraphGPS backward tensors on CPU.")
    parser.add_argument("--evaluate-test", action="store_true", help="Score test once using the selected checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Defaults to CPU for smoke and CUDA otherwise.")
    parser.add_argument("--split-seed", type=int, help="Only for synthetic smoke runs. Real cities use released masks.")
    parser.add_argument("--random-walk-pe", action="store_true", help="Append 16 unweighted random-walk features.")
    parser.add_argument("--no-gcn", action="store_false", dest="use_gcn", help="Bypass graph convolution.")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--warmup-steps-fraction", type=float)
    parser.add_argument("--validate-every-epochs", type=int)
    parser.add_argument("--patience-epochs", type=int, help="Stop after this many epochs without a new best.")
    parser.add_argument("--timing-warmup-steps", type=int)
    parser.add_argument(
        "--tensorboard-log-steps",
        type=int,
        help="Interval for full step diagnostics. Use 0 to keep epoch metrics only.",
    )
    parser.add_argument("--quark-controller-interval-steps", type=int)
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
    parser.set_defaults(patience=None, patience_delta=None, patience_min_epoch_fraction=None)
    return parser


def _set_protocol_defaults(
    config: CityExperimentConfig, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """Set the backbone's protocol before applying explicitly supplied CLI overrides."""
    graphgps = args.backbone == "graphgps"
    config.backbone = args.backbone
    config.offload_saved_tensors = args.offload_saved_tensors
    config.evaluate_test = args.evaluate_test
    if not graphgps and (args.graphgps_width is not None or config.offload_saved_tensors):
        parser.error("--graphgps-width and CPU offload require the GraphGPS backbone.")
    if args.patience_delta is None:
        args.patience_delta = 0.0 if graphgps else DEFAULT_PATIENCE_DELTA
    if args.patience_min_epoch_fraction is None:
        args.patience_min_epoch_fraction = 0.0 if graphgps else 0.5
    if not graphgps:
        if args.patience is None:
            args.patience = 10
        return
    if args.random_walk_pe or not args.use_gcn:
        parser.error("GraphGPS requires graph convolution and the released features without positional encodings.")
    if args.warmup_steps_fraction is not None:
        parser.error("The GraphGPS protocol uses a constant learning rate without warmup.")
    width = args.graphgps_width if args.graphgps_width is not None else 32
    if width < 1:
        parser.error("GraphGPS width must be positive.")
    model = config.reformer_config
    attention = model.config_attention
    if attention is None:
        parser.error("GraphGPS requires attention settings.")
    model.hidden_size = width
    model.hidden_dropout_prob = 0.0
    model.attn_layers = [config.method] * GRAPHGPS_LAYERS
    attention.num_attn_heads = GRAPHGPS_HEADS
    attention.attn_head_size = width // GRAPHGPS_HEADS
    attention.attn_probs_dropout_prob = 0.0
    config.graphgps_dropout = 0.2
    config.use_batch_norm = True
    config.learning_rate = 5e-4
    config.weight_decay = 1e-5
    config.warmup_steps_fraction = 0.0
    config.grad_clip_norm = None
    config.num_epochs = 20_000
    config.validation_every_epochs = 100
    config.seed = 0


def _quark_overrides(config: CityExperimentConfig, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    routing_weight: float | None = args.quark_routing_loss_weight
    fixed_weight: float | None = args.quark_fixed_uniformity_weight
    num_bits: int | None = args.quark_num_bits
    controller_override = any(
        value is not None
        for value in (args.quark_controller_interval_steps, args.quark_target_utilization, args.quark_uniformity_weight)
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
    if controller_override and not router.attention_bucket_auto_uniformity:
        parser.error("Uniformity overrides require the QuARK controller.")
    if routing_weight is not None:
        if not math.isfinite(routing_weight) or routing_weight < 0:
            parser.error("--quark-routing-loss-weight must be finite and nonnegative.")
        router.attention_bucket_routing_loss_weight = routing_weight
    if args.quark_controller_interval_steps is not None:
        if args.quark_controller_interval_steps <= 0:
            parser.error("--quark-controller-interval-steps must be positive.")
        router.attention_bucket_uniformity_controller_interval_steps = args.quark_controller_interval_steps
    if args.quark_target_utilization is not None:
        if not 0 <= args.quark_target_utilization <= 1:
            parser.error("--quark-target-utilization must be in [0, 1].")
        router.attention_bucket_target_utilization = args.quark_target_utilization
    if args.quark_uniformity_weight is not None:
        if not (
            router.attention_bucket_uniformity_weight_min
            <= args.quark_uniformity_weight
            <= router.attention_bucket_uniformity_weight_max
        ):
            parser.error("--quark-uniformity-weight must be within the controller bounds.")
        router.attention_bucket_uniformity_weight = args.quark_uniformity_weight


def _lsh_overrides(config: CityExperimentConfig, factors: list[int] | None, parser: argparse.ArgumentParser) -> None:
    """Replace the LSH factorization when the command explicitly supplies a bucket count."""
    if factors is None:
        return
    attention = config.reformer_config.config_attention
    bucket = attention.config_bucket_attention if attention is not None else None
    lsh = bucket.config_lsh_attention if bucket is not None else None
    if bucket is None or lsh is None or any(factor < 2 or factor % 2 != 0 for factor in factors):
        parser.error("--lsh-bucket-factors requires LSH and positive even factors.")
    bucket.config_lsh_attention = replace(lsh, num_buckets=factors)


def _validate_options(config: CityExperimentConfig, parser: argparse.ArgumentParser) -> None:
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
    if not 0 <= config.warmup_steps_fraction < 1:
        parser.error("Warmup fraction must be in [0, 1).")
    if config.patience is not None and config.patience < 1:
        parser.error("Early-stopping patience must be positive.")
    if not math.isfinite(config.patience_delta) or config.patience_delta < 0:
        parser.error("Patience tolerance must be finite and nonnegative.")
    if config.patience_min_epochs is not None and config.patience_min_epochs < 0:
        parser.error("Minimum epochs before stopping must be nonnegative.")
    if not 0 <= config.patience_min_epoch_fraction <= 1:
        parser.error("Minimum-epoch fraction must be in [0, 1].")


def get_experiment_config(argv: Sequence[str] | None = None) -> CityExperimentConfig:
    """Load an independent method configuration and validate the CLI choices.

    Args:
        argv: Arguments without the executable name.

    Returns:
        Resolved City-Networks settings for one run series.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    name = args.config if "." in args.config else f"city_networks.{args.config}"
    if not name.startswith("city_networks.city_networks_"):
        parser.error("Choose a City-Networks attention configuration.")
    try:
        config = cast(CityExperimentConfig, load_experiment_config(name=name))
    except ModuleNotFoundError as error:
        if error.name != f"quark_attention.benchmarks.gnn.configs.{name}":
            raise
        parser.error(f"Unknown City-Networks configuration {name!r}.")
    copy_attention_settings(config=config)
    _set_protocol_defaults(config, args, parser)
    apply_common_overrides(config=config, args=args)
    config.patience_epochs = args.patience_epochs
    if config.patience_epochs is not None:
        if args.disable_early_stopping or config.patience_epochs < 1:
            parser.error("--patience-epochs requires a positive interval and early stopping enabled.")
        config.patience = None
    config.city = args.city
    config.phase = args.phase
    config.device_name = args.device if args.device is not None else ("cpu" if args.phase == "smoke" else "cuda")
    config.split_seed = args.split_seed
    config.random_walk_pe = args.random_walk_pe
    config.use_gcn = args.use_gcn
    if config.phase == "smoke":
        if config.split_seed is None:
            config.split_seed = SMOKE_SPLIT_SEED
        if args.num_epochs is None:
            config.num_epochs = 2
    elif config.split_seed is not None:
        parser.error("A split seed is only supported for synthetic smoke runs. Real cities use official masks.")
    if config.phase == "comparison" and args.num_epochs is None:
        parser.error("A comparison requires an explicitly chosen --num-epochs.")
    if config.phase == "diagnostics" and args.tensorboard_log_steps is None and not args.disable_tensorboard:
        config.tensorboard_log_steps = 1
    for argument, setting in (
        ("learning_rate", "learning_rate"),
        ("warmup_steps_fraction", "warmup_steps_fraction"),
        ("validate_every_epochs", "validation_every_epochs"),
        ("tensorboard_log_steps", "tensorboard_log_steps"),
        ("timing_warmup_steps", "timing_warmup_steps"),
    ):
        value = getattr(args, argument)
        if value is not None:
            setattr(config, setting, value)

    city = "synthetic" if config.phase == "smoke" else config.city
    backbone_suffix = "_graphgps" if config.backbone == "graphgps" else ""
    config.experiment_base_name = f"city_networks_{city}{backbone_suffix}_{config.method}"
    if config.experiments_dir is None:
        config.experiments_dir = get_experiments_dir() / "city-networks" / city / config.phase
    _quark_overrides(config, args, parser)
    _lsh_overrides(config, args.lsh_bucket_factors, parser)
    _validate_options(config, parser)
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
    pad_to_chunk = config.backbone == "products" or config.method in ("quark", "lsh")
    padded = nodes + (-nodes % attention.attn_chunk_length) if pad_to_chunk else nodes
    config.reformer_config.max_sequence_length = padded
    return padded


def _effective_config(
    *,
    graph: CityGraph,
    experiment_config: ExperimentConfig,
    run_id: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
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
        "git_commit_sha": git_commit_sha(),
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
        "reformer_config": config.reformer_config,
        **protocol_settings(config),
    }


def _run(
    *,
    graph: CityGraph,
    experiment_dir: Path,
    experiment_config: ExperimentConfig,
    device: torch.device,
    best_model_checkpoint_path: Path,
) -> dict[str, Any]:
    return run_city_networks_experiment(
        graph=graph,
        config=cast(CityExperimentConfig, experiment_config),
        experiment_dir=experiment_dir,
        device=device,
        best_model_checkpoint_path=best_model_checkpoint_path,
    )


def main() -> None:
    """Run one fixed-split City-Networks experiment series."""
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
    if config.random_walk_pe:
        cache_dir = random_walk_cache_dir() if graph.split_source == "released" else None
        graph = append_random_walk_encoding(graph, cache_dir=cache_dir)
    set_context_length(config=config, nodes=graph.features.shape[0])
    run_experiment_series(
        config=config,
        run_experiment=partial(_run, graph=graph),
        effective_config=partial(_effective_config, graph=graph),
        device_name=config.device_name,
    )


if __name__ == "__main__":
    main()
