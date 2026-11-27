import argparse
import copy
import math
from argparse import Namespace
from functools import partial
from types import ModuleType
from typing import Any, Dict, Optional, Sequence

import torch
from ogb.nodeproppred import PygNodePropPredDataset  # type: ignore[import-untyped]
from torch_geometric.data.data import (  # type: ignore[import-untyped]
    DataEdgeAttr,
    DataTensorAttr,
)
from torch_geometric.data.storage import (  # type: ignore[import-untyped]
    EdgeStorage,
    GlobalStorage,
    NodeStorage,
)

from quark_attention.benchmarks.gnn.common.experiment_config import (
    ExperimentConfig,
    apply_common_overrides,
    copy_attention_settings,
    load_experiment_config,
    make_experiment_parser,
)
from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    git_commit_sha,
)
from quark_attention.benchmarks.gnn.common.experiment_series import run_experiment_series
from quark_attention.benchmarks.gnn.common.run_node_prop import (
    run_single_experiment,
)
from quark_attention.benchmarks.gnn.models.products_custom_reformer import NodeReformer
from quark_attention.utils.gnn_common import (
    log_worker_info,
)
from quark_attention.utils.logs import logger_qa

torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, NodeStorage, EdgeStorage, GlobalStorage])


def node_reformer_model_factory(
    experiment_config: Any,
    dataset: PygNodePropPredDataset,
    device: torch.device,
) -> NodeReformer:
    """
    Build an OGBN-Products node-classification Reformer model.

    Args:
        experiment_config: Imported Products experiment configuration module.
        dataset: Loaded OGBN-Products dataset object.
        device: Target device for model parameters.

    Returns:
        A `NodeReformer` instance moved to `device`.
    """
    logger_qa.info("Creating NodeReformer model")

    reformer_config = copy.deepcopy(experiment_config.reformer_config)

    model: NodeReformer = NodeReformer(
        config=reformer_config,
        in_channels=dataset.num_features,
        num_classes=dataset.num_classes,
    ).to(device)

    return model


def _make_argument_parser() -> argparse.ArgumentParser:
    """Return the common parser with Products sampling and diagnostic options."""
    parser = make_experiment_parser(
        description="NodeReformer OGBN-Products Experiment Runner",
        default_config="products.products_quark",
        default_patience=7,
        default_patience_fraction=0.5,
        config_help=(
            "Config module below quark_attention.benchmarks.gnn.configs. "
            "Bare Products names such as 'products_lsh' are also accepted."
        ),
    )
    parser.add_argument("--quark-target-utilization", type=float)
    parser.add_argument("--quark-uniformity-weight-max", type=float)

    parser.add_argument(
        "--tensorboard-log-steps",
        type=int,
        default=None,
        help=(
            "Optional step-summary logging interval override. Use 0 to keep "
            "TensorBoard epoch logging while disabling expensive step diagnostics."
        ),
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help=("Optional cap on training batches per epoch. Intended for smoke tests; omitted for full benchmark runs."),
    )

    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help=("Optional cap on validation/test batches. Intended for smoke tests; omitted for full benchmark runs."),
    )

    parser.add_argument(
        "--validate-every-steps",
        type=int,
        default=None,
        help=("Optional validation interval in optimizer steps. Use 0 to disable mid-epoch validation."),
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional NeighborLoader worker count override.",
    )

    parser.add_argument(
        "--dataloader-prefetch-factor",
        type=int,
        default=None,
        help="Optional NeighborLoader prefetch factor when workers are enabled.",
    )

    return parser


def _apply_products_overrides(*, cfg: ExperimentConfig, args: Namespace, parser: argparse.ArgumentParser) -> None:
    """Apply the Products controller, loader, cadence, and batch overrides.

    Args:
        cfg: Configuration namespace for this invocation.
        args: Parsed Products command-line arguments.
        parser: Argument parser used to report incompatible controller settings.
    """
    target: float | None = args.quark_target_utilization
    max_weight: float | None = args.quark_uniformity_weight_max

    if target is not None or max_weight is not None:
        reformer_config = copy_attention_settings(config=cfg)
        attention = reformer_config.config_attention
        bucket = attention.config_bucket_attention if attention is not None else None
        router = bucket.config_quark_attention if bucket is not None else None

        if router is None or not router.attention_bucket_auto_uniformity:
            parser.error("Uniformity overrides require an enabled QuARK controller.")

        if target is not None:
            if not 0.0 <= target <= 1.0:
                parser.error("--quark-target-utilization must be in [0, 1].")
            router.attention_bucket_target_utilization = target

        if max_weight is not None:
            if not math.isfinite(max_weight) or max_weight < max(
                router.attention_bucket_uniformity_weight_min,
                router.attention_bucket_uniformity_weight,
            ):
                parser.error(
                    "--quark-uniformity-weight-max must be finite and at least the initial and minimum weights."
                )

            router.attention_bucket_uniformity_weight_max = max_weight

    settings = vars(cfg)

    if args.tensorboard_log_steps is not None:
        if args.tensorboard_log_steps < 0:
            raise ValueError("--tensorboard-log-steps must be nonnegative.")

        settings["tensorboard_log_steps"] = args.tensorboard_log_steps

        logger_qa.info(
            "Overriding TensorBoard step-summary interval to %d.",
            args.tensorboard_log_steps,
        )

    if args.max_train_batches is not None:
        if args.max_train_batches <= 0:
            raise ValueError("--max-train-batches must be positive when provided.")

        settings["max_train_batches"] = args.max_train_batches
        logger_qa.info("Limiting training to %d batches.", args.max_train_batches)

    if args.max_eval_batches is not None:
        if args.max_eval_batches <= 0:
            raise ValueError("--max-eval-batches must be positive when provided.")

        settings["max_eval_batches"] = args.max_eval_batches
        logger_qa.info("Limiting evaluation to %d batches.", args.max_eval_batches)

    if args.validate_every_steps is not None:
        if args.validate_every_steps < 0:
            raise ValueError("--validate-every-steps must be nonnegative.")

        settings["validate_every_steps"] = args.validate_every_steps

        logger_qa.info(
            "Overriding validation interval to %d optimizer steps.",
            args.validate_every_steps,
        )

    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError("--num-workers must be nonnegative.")

        settings["num_workers"] = args.num_workers
        logger_qa.info("Overriding num_workers to %d.", args.num_workers)

    if args.dataloader_prefetch_factor is not None:
        if args.dataloader_prefetch_factor <= 0:
            raise ValueError("--dataloader-prefetch-factor must be positive.")

        settings["dataloader_prefetch_factor"] = args.dataloader_prefetch_factor

        logger_qa.info(
            "Overriding dataloader_prefetch_factor to %d.",
            args.dataloader_prefetch_factor,
        )


def get_experiment_config(argv: Sequence[str] | None = None) -> ExperimentConfig:
    """Load a fresh benchmark config and apply command-line overrides.

    Args:
        argv: Command-line arguments without the executable name. Defaults to the process arguments.

    Returns:
        Benchmark configuration with overrides for this invocation.
    """
    parser = _make_argument_parser()
    args = parser.parse_args(argv)
    name = args.config if "." in args.config else f"products.{args.config}"
    cfg = load_experiment_config(name=name)
    apply_common_overrides(config=cfg, args=args)
    _apply_products_overrides(cfg=cfg, args=args, parser=parser)
    return cfg


def _public_config_items(experiment_config: Any) -> Dict[str, Any]:
    """
    Return public config values suitable for concise experiment logging.

    Args:
        experiment_config: Imported experiment config module.

    Returns:
        Dictionary of non-dunder, non-module, non-callable config attributes.
    """
    config_items: Dict[str, Any] = {}

    for name, value in vars(experiment_config).items():
        if name.startswith("__"):
            continue

        if isinstance(value, ModuleType) or callable(value):
            continue

        config_items[name] = value

    return config_items


def _effective_products_config(
    *,
    experiment_config: Any,
    run_id: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a self-contained Products config record.

    Products method modules inherit most values through module `__getattr__`. This helper materializes the base and
    method-specific values that define a run so the persisted JSON does not depend on importing live Python modules.

    Args:
        experiment_config: Imported Products experiment configuration module.
        run_id: Optional one-indexed run identifier.
        seed: Optional actual seed used for the run.

    Returns:
        Dictionary of effective configuration and reproducibility metadata.
    """
    config_names: Sequence[str] = (
        "config_file",
        "dataset_name",
        "dataset_version",
        "dataset_root_dir",
        "experiment_base_name",
        "unique_postfix",
        "learning_rate",
        "weight_decay",
        "num_epochs",
        "num_experiments",
        "hidden_size_global",
        "attention_head_size",
        "num_hidden_layers",
        "num_attention_heads",
        "feed_forward_size",
        "attn_chunk_length",
        "num_chunks_before",
        "num_chunks_after",
        "chunk_size_feed_forward_global",
        "layer_norm_eps_global",
        "dropout_global",
        "grad_clip_norm",
        "warmup_steps_fraction",
        "use_bf16_amp",
        "seed",
        "num_workers",
        "dataloader_pin_memory",
        "dataloader_persistent_workers",
        "dataloader_prefetch_factor",
        "log_to_tensorboard_global",
        "tensorboard_log_steps",
        "validate_every_steps",
        "min_steps_between_validations",
        "min_steps_between_validations_fraction",
        "disable_tqdm",
        "experiments_dir",
        "batch_size",
        "inference_batch_size",
        "num_neighbors",
        "total_nodes_upper_bound",
        "num_expected_nodes",
        "patience",
        "patience_delta",
        "patience_min_epochs",
        "patience_min_epoch_fraction",
        "max_train_batches",
        "max_eval_batches",
        "reformer_config",
        "config_lsh_attention",
        "config_bucket_attention",
        "config_attention",
        "config_quark_attention",
    )

    config: Dict[str, Any] = {
        name: getattr(experiment_config, name) for name in config_names if hasattr(experiment_config, name)
    }

    config["git_commit_sha"] = git_commit_sha()

    if run_id is not None:
        config["run_id"] = run_id

    if seed is not None:
        config["run_seed"] = seed

    return config


def main() -> None:
    """Run the configured OGBN-Products classification series."""
    log_worker_info()
    config = get_experiment_config()
    run_experiment_series(
        config=config,
        run_experiment=partial(run_single_experiment, model_factory=node_reformer_model_factory),
        effective_config=_effective_products_config,
        public_config=_public_config_items(config),
    )


if __name__ == "__main__":
    main()
