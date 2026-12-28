import copy
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch
from torch.optim.lr_scheduler import SequentialLR
from torch_geometric.data.data import (  # type: ignore[import-untyped]
    DataEdgeAttr,
    DataTensorAttr,
)
from torch_geometric.data.storage import (  # type: ignore[import-untyped]
    EdgeStorage,
    GlobalStorage,
    NodeStorage,
)
from torch_geometric.loader import DataLoader  # type: ignore[import-untyped]
from tqdm import tqdm

from quark_attention.benchmarks.gnn.common.experiment_config import (
    ExperimentConfig,
    apply_common_overrides,
    load_experiment_config,
    make_experiment_parser,
)
from quark_attention.benchmarks.gnn.common.experiment_persistence import save_best_model_checkpoint
from quark_attention.benchmarks.gnn.common.experiment_series import run_experiment_series
from quark_attention.benchmarks.gnn.common.run_graph_prop import (
    CudaMemoryProbe,
    DynamicBatchSampler,
)
from quark_attention.benchmarks.gnn.common.train import (
    ContextLengthStats,
    bf16_amp_autocast,
    get_cosine_schedule_with_warmup,
    learning_rate_is_zero,
    log_step_to_tensorboard,
    summarize_training_timing,
)
from quark_attention.benchmarks.gnn.common.training_loop import run_training_epochs
from quark_attention.benchmarks.gnn.common.validation import ValidationKind, ValidationProgress, ValidationSchedule
from quark_attention.benchmarks.gnn.models.openabc_d_custom_reformer import (
    GraphReformerOpenABCD,
)
from quark_attention.benchmarks.gnn.openabc_d_data import (
    OpenABCDDatasetInfo,
    load_openabc_d_datasets,
    metric_dict_for_predictions,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.git import git_commit_sha
from quark_attention.utils.gnn_common import (
    clone_state_dict_to_cpu,
    require_config_bool,
    require_config_float,
    require_config_int,
    resolve_patience,
    resolve_patience_delta,
    resolve_patience_min_epochs,
    zero_loss,
)
from quark_attention.utils.logs import logger_qa
from quark_attention.utils.tensorboard_logger import (
    close_and_destroy_summary_writer,
    create_summary_writer,
    tensorboard_logs,
    write_summaries,
)

torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, NodeStorage, EdgeStorage, GlobalStorage])


def graph_reformer_openabc_d_model_factory(
    experiment_config: Any,
    dataset_info: OpenABCDDatasetInfo,
    device: torch.device,
) -> GraphReformerOpenABCD:
    """
    Build an OpenABC-D graph-regression Reformer model.

    Args:
        experiment_config: Imported OpenABC-D experiment configuration module.
        dataset_info: Loaded OpenABC-D dataset metadata.
        device: Target device for model parameters.

    Returns:
        A `GraphReformerOpenABCD` instance moved to `device`.
    """
    logger_qa.info("Creating graph_reformer_openabc_d model")

    reformer_config = copy.deepcopy(experiment_config.reformer_config)

    return GraphReformerOpenABCD(
        reformer_config=reformer_config,
        node_feature_dim=dataset_info.num_node_features,
        recipe_feature_dim=dataset_info.recipe_feature_dim,
        num_targets=len(dataset_info.target_names),
    ).to(device)


def get_experiment_config(argv: Sequence[str] | None = None) -> ExperimentConfig:
    """Load a fresh benchmark config and apply command-line overrides.

    Args:
        argv: Command-line arguments without the executable name. Defaults to the process arguments.

    Returns:
        Benchmark configuration with overrides for this invocation.
    """
    parser = make_experiment_parser(
        description="Graph Reformer OpenABC-D ML-ready Regression Experiment Runner",
        default_config="openabc_d.openabc_d_quark",
        default_patience=6,
        default_patience_fraction=0.4,
    )
    parser.add_argument("--max-graphs", type=int, default=None)
    parser.add_argument("--max-nodes-per-graph", type=int, default=None)
    parser.add_argument("--max-graphs-per-design", type=int, default=None)
    parser.add_argument("--max-nodes-per-batch", type=int, default=None)
    parser.add_argument("--graph-metadata-num-workers", type=int, default=None)
    parser.add_argument("--graph-metadata-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--dataloader-prefetch-factor", type=int, default=None)
    parser.add_argument("--validate-every-steps", type=int, default=None)

    args = parser.parse_args(argv)
    cfg = load_experiment_config(name=args.config)
    apply_common_overrides(config=cfg, args=args)

    for arg_name in (
        "max_graphs",
        "max_nodes_per_graph",
        "max_graphs_per_design",
        "max_nodes_per_batch",
        "graph_metadata_num_workers",
        "graph_metadata_batch_size",
        "num_workers",
        "dataloader_prefetch_factor",
        "validate_every_steps",
    ):
        arg_value: int | None = getattr(args, arg_name)

        if arg_value is not None:
            setattr(cfg, arg_name, arg_value)
            logger_qa.info("Overriding %s to %d.", arg_name, arg_value)

    return cfg


def _effective_openabc_d_config(
    *,
    experiment_config: Any,
    run_id: Optional[int] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a self-contained OpenABC-D config record.

    OpenABC-D method modules inherit base values through module `__getattr__`.
    This helper materializes the base and method-specific values that define a
    run so persisted JSON does not depend on importing live Python modules.

    Args:
        experiment_config: Imported OpenABC-D experiment configuration module.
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
        "target_names",
        "split_mode",
        "split_seed",
        "loss_function_type",
        "learning_rate",
        "weight_decay",
        "num_epochs",
        "num_experiments",
        "posenc_type",
        "random_walk_pe_steps",
        "laplacian_pe_dim",
        "laplacian_pe_max_nodes",
        "max_graphs",
        "max_graphs_per_design",
        "min_nodes_per_graph",
        "max_nodes_per_graph",
        "graph_metadata_num_workers",
        "graph_metadata_batch_size",
        "max_nodes_per_batch",
        "sort_batches_by_num_nodes",
        "sort_batches_descending",
        "shuffle_sorted_train_batches",
        "sort_num_nodes_jitter_std",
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
        "patience",
        "patience_delta",
        "patience_min_epochs",
        "patience_min_epoch_fraction",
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


def _model_uses_quark_attention(model: Any) -> bool:
    """
    Return whether a model configuration contains any QuARK attention layers.

    Args:
        model: Graph Reformer model or compatible object exposing `config`.

    Returns:
        True when at least one configured attention layer is QuARK.
    """
    config: Any = getattr(model, "config", None)
    attn_layers: Tuple[Any, ...] = getattr(config, "attn_layers", ())
    return any(attn_layer == "quark" for attn_layer in attn_layers)


def _quark_auxiliary_loss_weight(model: Any) -> float:
    """
    Read the QuARK routing-loss weight from the model configuration.

    Args:
        model: Graph Reformer model configured with QuARK bucket attention.

    Returns:
        Routing-loss weight.
    """
    attention_config: Any = model.config.config_attention
    bucket_config: Any = attention_config.config_bucket_attention
    quark_config: Any = bucket_config.config_quark_attention
    return float(quark_config.attention_bucket_routing_loss_weight)


def _quark_auxiliary_loss(
    *,
    model: Any,
    encoder_outputs: Any,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute weighted QuARK routing loss for one training batch.

    Args:
        model: Graph Reformer model.
        encoder_outputs: Reformer encoder output containing QuARK loss tensors.
        device: Device used to allocate zero losses when QuARK is inactive.

    Returns:
        Weighted routing loss. Non-QuARK models receive a differentiable zero-valued loss.
    """
    if not _model_uses_quark_attention(model=model):
        return zero_loss(device=device)

    routing_weight: float = _quark_auxiliary_loss_weight(model=model)

    routing_loss: torch.Tensor = encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]

    return routing_weight * routing_loss


def _log_split_stats(dataset_info: OpenABCDDatasetInfo) -> None:
    """
    Log OpenABC-D dataset filtering, target, and split statistics.

    Args:
        dataset_info: Loaded OpenABC-D dataset metadata.
    """
    logger_qa.info(
        "OpenABC-D records: before_filter=%d, after_filter=%d",
        dataset_info.graph_count_before_filtering,
        dataset_info.graph_count_after_filtering,
    )

    logger_qa.info(
        "OpenABC-D targets: %s mean=%s std=%s",
        dataset_info.target_names,
        dataset_info.target_mean.tolist(),
        dataset_info.target_std.tolist(),
    )

    split_name: str
    split_size: int

    for split_name, split_size in dataset_info.split_sizes.items():
        node_stats: Dict[str, float] = dataset_info.split_node_stats[split_name]
        edge_stats: Dict[str, float] = dataset_info.split_edge_stats[split_name]

        logger_qa.info(
            "OpenABC-D %s split: graphs=%d, nodes mean/max=%.2f/%.0f, edges mean/max=%.2f/%.0f",
            split_name,
            split_size,
            node_stats["mean"],
            node_stats["max"],
            edge_stats["mean"],
            edge_stats["max"],
        )


def _materialize_openabc_d_processed_caches(
    *,
    datasets: Dict[str, Any],
    disable_tqdm: bool,
) -> None:
    """
    Populate lazy processed-graph caches before timed benchmark work begins.

    Args:
        datasets: Mapping from split name to OpenABC-D split dataset.
        disable_tqdm: Whether progress bars should be disabled.
    """
    cache_is_complete: bool = True

    for split_name in ("train", "valid", "test"):
        dataset: Any = datasets[split_name]
        completion_fn: Optional[Callable[[], Tuple[int, int]]] = getattr(
            dataset,
            "processed_cache_completion",
            None,
        )

        if completion_fn is None:
            cache_is_complete = False
            logger_qa.info(
                "OpenABC-D %s processed graph cache status is unavailable; materializing before timing.",
                split_name,
            )
            continue

        existing_count, total_count = completion_fn()

        logger_qa.info(
            "OpenABC-D %s processed graph cache files: %d/%d.",
            split_name,
            existing_count,
            total_count,
        )

        if existing_count != total_count:
            cache_is_complete = False

    if cache_is_complete:
        logger_qa.info("OpenABC-D processed graph caches are complete; skipping pre-timing materialization pass.")
        return

    for split_name in ("train", "valid", "test"):
        split_dataset: Any = datasets[split_name]

        logger_qa.info(
            "Materializing OpenABC-D %s processed graph cache before timing.",
            split_name,
        )

        for index in tqdm(
            range(len(split_dataset)),
            desc=f"Preparing {split_name} graph cache",
            disable=disable_tqdm,
        ):
            _ = split_dataset[index]


def _make_loaders(
    *,
    datasets: dict[str, Any],
    experiment_config: Any,
) -> dict[str, DataLoader]:
    """
    Build dynamic-batch data loaders for OpenABC-D train/valid/test splits.

    Args:
        datasets: Mapping from split name to OpenABC-D split dataset.
        experiment_config: Imported OpenABC-D experiment configuration module.

    Returns:
        Mapping from split name to configured `DataLoader`.
    """
    sort_batches_by_num_nodes: bool = require_config_bool(
        experiment_config,
        "sort_batches_by_num_nodes",
    )

    sort_batches_descending: bool = require_config_bool(
        experiment_config,
        "sort_batches_descending",
    )

    shuffle_sorted_train_batches: bool = require_config_bool(
        experiment_config,
        "shuffle_sorted_train_batches",
    )

    sort_num_nodes_jitter_std: float = require_config_float(
        experiment_config,
        "sort_num_nodes_jitter_std",
    )

    num_workers: int = require_config_int(experiment_config, "num_workers")

    dataloader_pin_memory: bool = require_config_bool(
        experiment_config,
        "dataloader_pin_memory",
    )

    dataloader_persistent_workers: bool = require_config_bool(
        experiment_config,
        "dataloader_persistent_workers",
    )

    dataloader_prefetch_factor: int = require_config_int(
        experiment_config,
        "dataloader_prefetch_factor",
    )

    max_nodes_per_batch: int = require_config_int(
        experiment_config,
        "max_nodes_per_batch",
    )

    max_padded_nodes_per_batch: int = max_nodes_per_batch

    logger_qa.info(
        "Dynamic batching: max_nodes_per_batch=%d real nodes and padded dense tokens, sort_by_num_nodes=%s, "
        "sort_descending=%s, shuffle_sorted_train_batches=%s, "
        "sort_num_nodes_jitter_std=%.3f, num_workers=%d, pin_memory=%s, "
        "persistent_workers=%s, prefetch_factor=%s",
        max_nodes_per_batch,
        sort_batches_by_num_nodes,
        sort_batches_descending,
        shuffle_sorted_train_batches,
        sort_num_nodes_jitter_std,
        num_workers,
        dataloader_pin_memory,
        dataloader_persistent_workers if num_workers > 0 else False,
        dataloader_prefetch_factor if num_workers > 0 else "disabled",
    )

    samplers: dict[str, DynamicBatchSampler] = {
        "train": DynamicBatchSampler(
            datasets["train"],
            max_num=max_nodes_per_batch,
            max_padded_num=max_padded_nodes_per_batch,
            shuffle=True,
            sort_by_num_nodes=sort_batches_by_num_nodes,
            sort_descending=sort_batches_descending,
            shuffle_batches=shuffle_sorted_train_batches,
            sort_num_nodes_jitter_std=sort_num_nodes_jitter_std,
            num_nodes=datasets["train"].graph_num_nodes,
        ),
        "valid": DynamicBatchSampler(
            datasets["valid"],
            max_num=max_nodes_per_batch,
            max_padded_num=max_padded_nodes_per_batch,
            shuffle=False,
            sort_by_num_nodes=sort_batches_by_num_nodes,
            sort_descending=sort_batches_descending,
            shuffle_batches=False,
            sort_num_nodes_jitter_std=0.0,
            num_nodes=datasets["valid"].graph_num_nodes,
        ),
        "test": DynamicBatchSampler(
            datasets["test"],
            max_num=max_nodes_per_batch,
            max_padded_num=max_padded_nodes_per_batch,
            shuffle=False,
            sort_by_num_nodes=sort_batches_by_num_nodes,
            sort_descending=sort_batches_descending,
            shuffle_batches=False,
            sort_num_nodes_jitter_std=0.0,
            num_nodes=datasets["test"].graph_num_nodes,
        ),
    }

    dataloader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": dataloader_pin_memory,
    }

    if num_workers > 0:
        dataloader_kwargs["persistent_workers"] = dataloader_persistent_workers
        dataloader_kwargs["prefetch_factor"] = dataloader_prefetch_factor

    return {
        split: DataLoader(
            datasets[split],
            batch_sampler=sampler,
            **dataloader_kwargs,
        )
        for split, sampler in samplers.items()
    }


def train_epoch(
    *,
    model: GraphReformerOpenABCD,
    device: torch.device,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: SequentialLR,
    criterion: torch.nn.MSELoss,
    log_to_tensorboard: bool,
    tensorboard_log_steps: int,
    grad_clip_norm: float,
    use_bf16_amp: bool,
    disable_tqdm: bool,
    validation_callback: Optional[Callable[[float], bool]] = None,
) -> tuple[float, bool]:
    """
    Run one OpenABC-D training epoch.

    Args:
        model: OpenABC-D graph Reformer model.
        device: Training device.
        train_loader: Dynamic-batch training data loader.
        optimizer: Optimizer to step.
        scheduler: Learning-rate scheduler to step after each optimizer update.
        criterion: Regression loss for normalized OpenABC-D targets.
        log_to_tensorboard: Whether TensorBoard step logging is enabled.
        tensorboard_log_steps: Logging interval in optimizer steps.
        grad_clip_norm: Maximum gradient norm.
        use_bf16_amp: Whether to use BF16 autocast for forward/loss computation.
        disable_tqdm: Whether to disable tqdm progress bars.
        validation_callback: Optional callback run after optimizer steps; returning
            true stops the epoch early.

    Returns:
        Pair of running average training loss and whether training stopped early.
    """
    model.train()
    running_avg_loss: float = 0.0
    pbar: tqdm = tqdm(train_loader, desc="Training", disable=disable_tqdm)
    stopped_early: bool = False
    context_lengths = ContextLengthStats()

    for batch_idx, batch in enumerate(pbar):
        if learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler):
            logger_qa.info("Stopping training epoch because learning rate schedule is exhausted.")

            stopped_early = True
            break

        global_step: int = int(tensorboard_logs["global_step"])

        should_log_step: bool = log_step_to_tensorboard(
            log_to_tensorboard=log_to_tensorboard,
            tensorboard_log_steps=tensorboard_log_steps,
            global_step=global_step,
        )

        context_lengths.update(batch=batch)
        batch = batch.to(device)
        optimizer.zero_grad()
        tensorboard_logger.should_record_step_summaries = should_log_step

        with bf16_amp_autocast(device=device, enabled=use_bf16_amp):
            try:
                pred, encoder_outputs = model(data=batch)
            finally:
                tensorboard_logger.should_record_step_summaries = False

            loss_pred: torch.Tensor = criterion(
                pred.to(torch.float32),
                batch.y.to(torch.float32),
            )

            loss_routing: torch.Tensor = _quark_auxiliary_loss(
                model=model,
                encoder_outputs=encoder_outputs,
                device=device,
            )

            loss: torch.Tensor = loss_pred + loss_routing

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
        scheduler.step()

        running_avg_loss = (running_avg_loss * batch_idx + loss.item()) / (batch_idx + 1)

        pbar.set_postfix(loss=f"{running_avg_loss:.4f}")

        if should_log_step:
            tensorboard_logger.record_summary(
                key="train/step/lr",
                value=scheduler.get_last_lr()[0],
            )

            tensorboard_logger.record_summary(key="train/step/loss", value=loss)

            tensorboard_logger.record_summary(
                key="train/step/loss_pred",
                value=loss_pred,
            )

            if loss_routing.item() != 0.0:
                tensorboard_logger.record_summary(
                    key="train/step/loss_attention_bucket_routing",
                    value=loss_routing,
                )

            write_summaries(global_step=global_step)

        tensorboard_logs["global_step"] += 1

        if validation_callback is not None and validation_callback(running_avg_loss):
            stopped_early = True
            break

        model.train()

    context_lengths.log(phase="Training", global_step=int(tensorboard_logs["global_step"]))
    return running_avg_loss, stopped_early


@torch.no_grad()
def eval_epoch(
    *,
    model: GraphReformerOpenABCD,
    device: torch.device,
    loader: DataLoader,
    dataset_info: OpenABCDDatasetInfo,
    prefix: str,
    global_step: int,
    criterion: torch.nn.MSELoss,
    disable_tqdm: bool,
) -> Dict[str, float]:
    """
    Evaluate an OpenABC-D split and compute normalized regression metrics.

    Args:
        model: OpenABC-D graph Reformer model.
        device: Evaluation device.
        loader: Dynamic-batch evaluation data loader.
        dataset_info: OpenABC-D metadata with target normalization statistics.
        prefix: Metric prefix, usually `valid` or `test`.
        global_step: Optimizer step used to label the evaluation context-length log.
        criterion: Regression loss for normalized OpenABC-D targets.
        disable_tqdm: Whether to disable tqdm progress bars.

    Returns:
        Dictionary of split-prefixed normalized and denormalized regression
        metrics.
    """
    model.eval()
    y_true: List[torch.Tensor] = []
    y_pred: List[torch.Tensor] = []
    losses: list[float] = []
    context_lengths = ContextLengthStats()

    for batch in tqdm(loader, desc=f"Evaluating {prefix}", disable=disable_tqdm):
        context_lengths.update(batch=batch)
        batch = batch.to(device)
        pred, _ = model(batch)
        loss = criterion(pred.to(torch.float32), batch.y.to(torch.float32))
        losses.append(float(loss.item()))
        y_true.append(batch.y.detach().cpu())
        y_pred.append(pred.detach().cpu())

    y_true_tensor: torch.Tensor = torch.cat(y_true, dim=0)
    y_pred_tensor: torch.Tensor = torch.cat(y_pred, dim=0)

    metrics: Dict[str, float] = metric_dict_for_predictions(
        y_true_normalized=y_true_tensor,
        y_pred_normalized=y_pred_tensor,
        dataset_info=dataset_info,
        prefix=prefix,
    )

    metrics[f"{prefix}_normalized_mse"] = float(np.mean(losses)) if losses else 0.0
    context_lengths.log(phase=f"{prefix} evaluation", global_step=global_step)
    return metrics


def run_single_openabc_d_experiment(
    *,
    experiment_dir: Path,
    experiment_config: Any,
    device: torch.device,
    best_model_checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate one OpenABC-D regression experiment run.

    Args:
        experiment_dir: Output directory for this seed/run.
        experiment_config: Imported OpenABC-D experiment configuration module.
        device: Device used for training and evaluation.
        best_model_checkpoint_path: Optional path for atomic best-validation
            checkpoint persistence.

    Returns:
        Dictionary containing train, validation, test, timing, memory, model-size,
        target-normalization, and dataset summary metrics for the completed run.
    """
    logger_qa.info("Starting OpenABC-D experiment run in: %s", experiment_dir)

    logger_qa.info(
        "BF16 AMP training forward/loss autocast: %s",
        getattr(experiment_config, "use_bf16_amp", False),
    )

    patience: Optional[int] = resolve_patience(experiment_config)
    patience_delta: float = resolve_patience_delta(experiment_config)
    patience_min_epochs: int = resolve_patience_min_epochs(experiment_config)

    validation_schedule = ValidationSchedule.from_config(experiment_config)

    logger_qa.info(
        "Early stopping patience: %s",
        (
            "disabled"
            if patience is None
            else (
                f"{patience} validation "
                f"{'checks' if validation_schedule.step_interval is not None else 'epochs'}, "
                f"delta={patience_delta:g}, "
                f"counting after epoch {patience_min_epochs}"
            )
        ),
    )

    log_to_tensorboard: bool = bool(getattr(experiment_config, "log_to_tensorboard_global", True))

    if log_to_tensorboard:
        tensorboard_logs_dir: Path = experiment_dir.joinpath("tensorboard_logs")
        tensorboard_logs_dir.mkdir(parents=True, exist_ok=True)
        create_summary_writer(tensorboard_logs_dir=tensorboard_logs_dir)
    else:
        tensorboard_logger.writer = None

    tensorboard_logger.tensorboard_logs.clear()
    tensorboard_logger.tensorboard_logs["global_step"] = 0

    datasets: dict[str, Any]
    dataset_info: OpenABCDDatasetInfo
    disable_tqdm: bool = bool(getattr(experiment_config, "disable_tqdm", False))

    datasets, dataset_info = load_openabc_d_datasets(experiment_config=experiment_config)

    _materialize_openabc_d_processed_caches(
        datasets=datasets,
        disable_tqdm=disable_tqdm,
    )

    _log_split_stats(dataset_info=dataset_info)

    loaders: dict[str, DataLoader] = _make_loaders(
        datasets=datasets,
        experiment_config=experiment_config,
    )

    model: GraphReformerOpenABCD = graph_reformer_openabc_d_model_factory(
        experiment_config,
        dataset_info,
        device,
    )

    model_parameters: int = sum(p.numel() for p in model.parameters())
    logger_qa.info("Model parameters: %s", f"{model_parameters:,}")

    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=experiment_config.learning_rate,
        weight_decay=experiment_config.weight_decay,
    )
    # Dynamic node-budget batching with shuffled/jittered graph order can make
    # `len(loaders["train"])` an estimate rather than an exact update count.
    # Use it as the finite LR-schedule budget; training stops when that budget
    # expires.
    num_training_steps: int = len(loaders["train"]) * experiment_config.num_epochs

    num_warmup_steps: int = int(experiment_config.warmup_steps_fraction * num_training_steps)

    scheduler: SequentialLR = cast(
        SequentialLR,
        get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        ),
    )

    criterion: torch.nn.MSELoss = torch.nn.MSELoss()
    start_time: float = time.time()
    validation = ValidationProgress(
        metric="normalized_mae",
        patience=patience,
        patience_delta=patience_delta,
        patience_min_epochs=patience_min_epochs,
    )
    best_model_state: Optional[Dict[str, torch.Tensor]] = None
    memory_probe: CudaMemoryProbe = CudaMemoryProbe(device=device)
    memory_probe.record(label="run_start", step=0)
    validation_pass_times: List[float] = []

    if validation_schedule.step_interval is not None:
        logger_qa.info(
            "Running validation every %d optimizer steps; patience counts validation checks.",
            validation_schedule.step_interval,
        )

        logger_qa.info(
            "Skipping epoch-end validation when fewer than %d optimizer steps elapsed since the previous validation.",
            validation_schedule.min_steps_between_validations,
        )

    def run_validation_check(
        *,
        epoch: int,
        global_step: int,
        train_loss: float,
        train_epoch_time: float,
        validation_kind: ValidationKind,
    ) -> bool:
        """
        Run validation, update best checkpoint state, and apply patience.

        Args:
            epoch: Current epoch number.
            global_step: Number of completed optimizer steps.
            train_loss: Current running training loss.
            train_epoch_time: Training time elapsed for the current epoch/check.
            validation_kind: Label identifying step-level or epoch-level validation.

        Returns:
            True when patience requests stopping training.
        """
        nonlocal best_model_state

        validation_epoch_start_time: float = time.perf_counter()

        valid_result: Dict[str, float] = eval_epoch(
            model=model,
            device=device,
            loader=loaders["valid"],
            dataset_info=dataset_info,
            prefix="valid",
            global_step=global_step,
            criterion=criterion,
            disable_tqdm=disable_tqdm,
        )

        validation_epoch_time: float = time.perf_counter() - validation_epoch_start_time
        validation_pass_times.append(validation_epoch_time)
        valid_metric: float = valid_result["valid_mean_normalized_mae"]

        memory_probe.record(
            label=f"epoch_{epoch}_{validation_kind}_validation",
            step=epoch,
        )

        logger_qa.info(
            "Epoch %d/%s step %d: Train Loss: %.4f, Validation normalized MAE: %.4f, "
            "Train Time: %.2fs, Validation Time: %.2fs",
            epoch,
            validation_kind,
            global_step,
            train_loss,
            valid_metric,
            train_epoch_time,
            validation_epoch_time,
        )

        if tensorboard_logger.writer is not None:
            step_or_epoch: str = "step" if validation_kind == "step" else "epoch"
            summary_step: int = global_step if validation_kind == "step" else epoch

            tensorboard_logger.writer.add_scalar(
                tag=f"train/{step_or_epoch}/loss",
                scalar_value=train_loss,
                global_step=summary_step,
            )

            for metric_name, metric_value in valid_result.items():
                tensorboard_logger.writer.add_scalar(
                    tag=(f"validate/{step_or_epoch}/{metric_name.replace('valid_', '')}"),
                    scalar_value=metric_value,
                    global_step=summary_step,
                )

            tensorboard_logger.writer.flush()

        decision = validation.record(value=valid_metric, epoch=epoch, global_step=global_step, kind=validation_kind)

        if decision.is_best:
            logger_qa.info("New best validation normalized MAE: %.4f.", valid_metric)
            best_model_state = clone_state_dict_to_cpu(model=model)

            if best_model_checkpoint_path is not None:
                save_best_model_checkpoint(
                    checkpoint_path=best_model_checkpoint_path,
                    model_state_dict=best_model_state,
                    metadata={
                        "best_val_metric": validation.best_metric,
                        "best_epoch": validation.best_epoch,
                        "best_validation_kind": validation.best_kind,
                        "global_step": validation.best_global_step,
                    },
                )

        if decision.should_stop:
            logger_qa.info(
                "Stopping early after %d validation checks without improvement.",
                validation.checks_without_improvement,
            )

        return decision.should_stop

    history = run_training_epochs(
        num_epochs=experiment_config.num_epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        train=partial(
            train_epoch,
            model=model,
            device=device,
            train_loader=loaders["train"],
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            log_to_tensorboard=experiment_config.log_to_tensorboard_global,
            tensorboard_log_steps=experiment_config.tensorboard_log_steps,
            grad_clip_norm=experiment_config.grad_clip_norm,
            use_bf16_amp=getattr(experiment_config, "use_bf16_amp", False),
            disable_tqdm=disable_tqdm,
        ),
        validate=run_validation_check,
        validation_schedule=validation_schedule,
        validation=validation,
        memory_probe=memory_probe,
    )

    wall_clock_time: float = time.time() - start_time
    logger_qa.info("\n--- Final Evaluation")
    final_model: GraphReformerOpenABCD

    if best_model_state is not None:
        del optimizer
        del scheduler
        del model

        final_model = graph_reformer_openabc_d_model_factory(
            experiment_config,
            dataset_info,
            device,
        )

        final_model.load_state_dict(best_model_state)
        logger_qa.info("Loaded cold model from best validation snapshot.")
    else:
        final_model = model
        logger_qa.info("No best model found, using last model state.")

    test_result: Dict[str, float] = eval_epoch(
        model=final_model,
        device=device,
        loader=loaders["test"],
        dataset_info=dataset_info,
        prefix="test",
        global_step=int(tensorboard_logs["global_step"]),
        criterion=criterion,
        disable_tqdm=disable_tqdm,
    )

    memory_probe.record(label="after_test", step=history.completed_epochs)
    memory_summary: Dict[str, float] = memory_probe.summary()

    timing = summarize_training_timing(
        train_epoch_times=history.train_epoch_times,
        validation_pass_times=validation_pass_times,
        optimizer_steps=int(tensorboard_logs["global_step"]),
    )

    result: Dict[str, Any] = {
        "train_loss": history.last_train_loss,
        "val_mean_normalized_mae": validation.best_metric,
        "model_parameters": model_parameters,
        "wall_time_seconds": wall_clock_time,
        "epochs_trained": history.completed_epochs,
        **timing,
        **test_result,
        **memory_summary,
    }

    split_name: str
    split_size: int
    for split_name, split_size in dataset_info.split_sizes.items():
        result[f"{split_name}_graphs"] = split_size
        result[f"{split_name}_nodes_mean"] = dataset_info.split_node_stats[split_name]["mean"]
        result[f"{split_name}_nodes_max"] = dataset_info.split_node_stats[split_name]["max"]
        result[f"{split_name}_edges_mean"] = dataset_info.split_edge_stats[split_name]["mean"]
        result[f"{split_name}_edges_max"] = dataset_info.split_edge_stats[split_name]["max"]

    target_index: int
    target_name: str

    for target_index, target_name in enumerate(dataset_info.target_names):
        result[f"target_{target_name}_mean"] = float(dataset_info.target_mean[target_index].item())

        result[f"target_{target_name}_std"] = float(dataset_info.target_std[target_index].item())

    logger_qa.info(
        "Best validation normalized MAE: %.4f",
        validation.best_metric,
    )

    logger_qa.info(
        "Final test normalized MAE: %.4f",
        test_result["test_mean_normalized_mae"],
    )

    logger_qa.info(
        "Average timing: train %.2f s/epoch, %.2f s/100 steps (%d steps), validation %.2f s/pass (%d passes)",
        timing["train_epoch_time_avg_seconds"],
        timing["train_seconds_per_100_steps"],
        timing["optimizer_steps"],
        timing["validation_seconds_per_pass"],
        timing["validation_passes"],
    )

    if best_model_checkpoint_path is not None:
        checkpoint_state: Dict[str, torch.Tensor] = (
            best_model_state if best_model_state is not None else clone_state_dict_to_cpu(model=final_model)
        )

        save_best_model_checkpoint(
            checkpoint_path=best_model_checkpoint_path,
            model_state_dict=checkpoint_state,
            metadata={
                "best_val_metric": validation.best_metric,
                "best_epoch": validation.best_epoch,
                "best_validation_kind": validation.best_kind,
                "global_step": validation.best_global_step,
                "completed_epoch": history.completed_epochs,
                "result": result,
            },
        )

    close_and_destroy_summary_writer()
    del final_model

    return result


def main() -> None:
    """Run the configured OpenABC-D regression series."""
    run_experiment_series(
        config=get_experiment_config(),
        run_experiment=run_single_openabc_d_experiment,
        effective_config=_effective_openabc_d_config,
    )


if __name__ == "__main__":
    main()
