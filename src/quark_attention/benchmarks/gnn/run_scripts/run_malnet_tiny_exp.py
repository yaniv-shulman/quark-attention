import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, cast

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import SequentialLR
from torch.utils.data import Dataset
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

from quark_attention.benchmarks.gnn.common.experiment_config import (
    ExperimentConfig,
    apply_common_overrides,
    copy_attention_settings,
    load_experiment_config,
    make_experiment_parser,
)
from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    save_best_model_checkpoint,
)
from quark_attention.benchmarks.gnn.common.experiment_series import run_experiment_series
from quark_attention.benchmarks.gnn.common.run_graph_prop import (
    CudaMemoryProbe,
    DynamicBatchSampler,
    eval_epoch,
    train_epoch,
)
from quark_attention.benchmarks.gnn.common.train import (
    get_cosine_schedule_with_warmup,
    learning_rate_is_zero,
)
from quark_attention.benchmarks.gnn.common.validation import ValidationProgress
from quark_attention.benchmarks.gnn.malnet_tiny_data import (
    MalNetTinyDatasetInfo,
    load_malnet_tiny_datasets,
)
from quark_attention.benchmarks.gnn.models.malnet_tiny_custom_reformer import (
    GraphReformerMalNetTiny,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import (
    clone_state_dict_to_cpu,
    require_config_bool,
    require_config_float,
    require_config_int,
    resolve_patience,
    resolve_patience_delta,
    resolve_patience_min_epochs,
)
from quark_attention.utils.logs import logger_qa
from quark_attention.utils.tensorboard_logger import (
    close_and_destroy_summary_writer,
    create_summary_writer,
    tensorboard_logs,
)

torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, NodeStorage, EdgeStorage, GlobalStorage])


class MalNetAccuracyEvaluator:
    """OGB-style evaluator wrapper for graph-classification accuracy."""

    eval_metric: str = "acc"

    def eval(self, input_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Compute graph-classification accuracy from true and predicted labels.

        Args:
            input_dict: Dictionary containing `y_true` and `y_pred` NumPy arrays.
                Both arrays are flattened before comparison.

        Returns:
            Dictionary containing the scalar accuracy under `eval_metric`.

        Raises:
            ValueError: If the flattened true and predicted labels have different
                shapes.
        """
        y_true: np.ndarray = input_dict["y_true"].reshape(-1)
        y_pred: np.ndarray = input_dict["y_pred"].reshape(-1)

        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same flattened shape.")

        return {self.eval_metric: float(np.mean(y_true == y_pred))}


def graph_reformer_malnet_tiny_model_factory(
    experiment_config: Any,
    dataset_info: MalNetTinyDatasetInfo,
    device: torch.device,
) -> GraphReformerMalNetTiny:
    """
    Build a MalNetTiny graph-classification Reformer model.

    Args:
        experiment_config: Imported MalNetTiny experiment configuration module.
        dataset_info: Loaded MalNetTiny dataset metadata.
        device: Target device for model parameters.

    Returns:
        A `GraphReformerMalNetTiny` instance moved to `device`.

    Raises:
        ValueError: If router freezing is requested without detached QuARK samples.
    """
    logger_qa.info("Creating graph_reformer_malnet_tiny model")
    reformer_config = copy.deepcopy(experiment_config.reformer_config)

    model = GraphReformerMalNetTiny(
        reformer_config=reformer_config,
        node_feature_dim=dataset_info.num_node_features,
        num_classes=dataset_info.num_classes,
    )

    if getattr(experiment_config, "freeze_quark_router", False):
        encoder = model.reformer_encoder
        settings = encoder.quark_auxiliary_settings
        shared_router = encoder.quark_encoder

        if (
            settings is None
            or not settings.detach_samples
            or (shared_router is None and len(encoder.quark_layer_encoders) == 0)
        ):
            raise ValueError("Freezing the routing encoder requires detached QuARK samples.")

        if shared_router is not None:
            shared_router.requires_grad_(False)
        else:
            encoder.quark_layer_encoders.requires_grad_(False)

        logger_qa.info("QuARK routing encoder is frozen at its random initialization.")

    return model.to(device)


def get_experiment_config(argv: Sequence[str] | None = None) -> ExperimentConfig:
    """Load a fresh benchmark config and apply command-line overrides.

    Args:
        argv: Command-line arguments without the executable name. Defaults to the process arguments.

    Returns:
        Benchmark configuration with overrides for this invocation.
    """
    parser = make_experiment_parser(
        description="Graph Reformer MalNetTiny Classification Experiment Runner",
        default_config="malnet_tiny.malnet_tiny_quark",
        default_patience=12,
        default_patience_fraction=0.5,
    )

    parser.add_argument(
        "--quark-target-utilization",
        type=float,
        help="Override the target of an enabled QuARK uniformity controller.",
    )

    args = parser.parse_args(argv)
    cfg = load_experiment_config(name=args.config)

    if args.quark_target_utilization is not None:
        target: float = args.quark_target_utilization

        if not 0.0 <= target <= 1.0:
            parser.error("--quark-target-utilization must be in [0, 1].")

        attention_config = copy_attention_settings(config=cfg).config_attention
        bucket_config = attention_config.config_bucket_attention if attention_config is not None else None
        quark_config = bucket_config.config_quark_attention if bucket_config is not None else None

        if quark_config is None or not quark_config.attention_bucket_auto_uniformity:
            parser.error("--quark-target-utilization requires an enabled QuARK controller.")

        quark_config.attention_bucket_target_utilization = target
        logger_qa.info("Overriding QuARK controller target utilization to %g.", target)

    apply_common_overrides(config=cfg, args=args)
    return cfg


def _log_split_stats(dataset_info: MalNetTinyDatasetInfo) -> None:
    """
    Log graph, node, and edge summary statistics for each MalNetTiny split.

    Args:
        dataset_info: MalNetTiny metadata with per-split graph counts and node and edge statistics.
    """
    split_name: str
    split_size: int

    for split_name, split_size in dataset_info.split_sizes.items():
        node_stats: Dict[str, float] = dataset_info.split_node_stats[split_name]
        edge_stats: Dict[str, float] = dataset_info.split_edge_stats[split_name]

        logger_qa.info(
            "MalNetTiny %s split: graphs=%d, nodes mean/max=%.2f/%.0f, edges mean/max=%.2f/%.0f",
            split_name,
            split_size,
            node_stats["mean"],
            node_stats["max"],
            edge_stats["mean"],
            edge_stats["max"],
        )


def _make_loaders(
    *,
    datasets: dict[str, Dataset],
    experiment_config: Any,
) -> tuple[dict[str, DataLoader], DynamicBatchSampler]:
    """Create graph loaders and the seeded sampler used to plan training batches.

    Args:
        datasets: Preprocessed train, validation, and test datasets.
        experiment_config: MalNetTiny options for graph packing and data loading.

    Returns:
        The split loaders and the training sampler.
    """
    logger_qa.info("Creating data loaders...")

    sort_batches_by_num_nodes: bool = require_config_bool(
        experiment_config=experiment_config,
        name="sort_batches_by_num_nodes",
    )

    sort_batches_descending: bool = require_config_bool(
        experiment_config=experiment_config,
        name="sort_batches_descending",
    )

    shuffle_sorted_train_batches: bool = require_config_bool(
        experiment_config=experiment_config,
        name="shuffle_sorted_train_batches",
    )

    sort_num_nodes_jitter_std: float = require_config_float(
        experiment_config=experiment_config,
        name="sort_num_nodes_jitter_std",
    )

    max_nodes_per_batch: int = require_config_int(
        experiment_config=experiment_config,
        name="max_nodes_per_batch",
    )

    attention_config = experiment_config.reformer_config.config_attention

    if attention_config is None:
        raise ValueError("MalNetTiny requires config_attention for batch padding.")

    chunk_length: int = attention_config.attn_chunk_length

    logger_qa.info(
        "Dynamic batching: max_nodes_per_batch=%d, max_padded_nodes_per_batch=%d, "
        "pad_to_multiple=%d, sort_by_num_nodes=%s, "
        "sort_descending=%s, shuffle_sorted_train_batches=%s, "
        "sort_num_nodes_jitter_std=%.3f",
        max_nodes_per_batch,
        max_nodes_per_batch,
        chunk_length,
        sort_batches_by_num_nodes,
        sort_batches_descending,
        shuffle_sorted_train_batches,
        sort_num_nodes_jitter_std,
    )

    samplers: dict[str, DynamicBatchSampler] = {}

    for split in ("train", "valid", "test"):
        is_training = split == "train"
        samplers[split] = DynamicBatchSampler(
            dataset=datasets[split],
            max_num=max_nodes_per_batch,
            max_padded_num=max_nodes_per_batch,
            pad_to_multiple=chunk_length,
            shuffle=is_training,
            sort_by_num_nodes=sort_batches_by_num_nodes,
            sort_descending=sort_batches_descending,
            shuffle_batches=is_training and shuffle_sorted_train_batches,
            sort_num_nodes_jitter_std=sort_num_nodes_jitter_std if is_training else 0.0,
            generator=torch.Generator().manual_seed(torch.initial_seed()) if is_training else None,
        )

    num_workers = require_config_int(experiment_config, "num_workers")

    loaders = {
        split: DataLoader(dataset=datasets[split], batch_sampler=sampler, num_workers=num_workers)
        for split, sampler in samplers.items()
    }

    return loaders, samplers["train"]


def run_single_malnet_tiny_experiment(
    *,
    experiment_dir: Path,
    experiment_config: Any,
    device: torch.device,
    best_model_checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate one MalNetTiny graph-classification experiment run.

    Args:
        experiment_dir: Output directory for this seed/run.
        experiment_config: Imported MalNetTiny experiment configuration module.
        device: Device used for training and evaluation.
        best_model_checkpoint_path: Optional path for atomic best-validation checkpoint persistence.

    Returns:
        Dictionary containing train, validation, test, timing, memory, model-size, and dataset summary metrics for
        the completed run.
    """
    logger_qa.info("Starting MalNetTiny experiment run in: %s", experiment_dir)

    logger_qa.info(
        "BF16 AMP training forward/loss autocast: %s",
        getattr(experiment_config, "use_bf16_amp", False),
    )

    patience: Optional[int] = resolve_patience(experiment_config=experiment_config)
    patience_delta: float = resolve_patience_delta(experiment_config=experiment_config)

    patience_min_epochs: int = resolve_patience_min_epochs(experiment_config=experiment_config)

    logger_qa.info(
        "Early stopping patience: %s",
        (
            "disabled"
            if patience is None
            else (f"{patience} validation epochs, delta={patience_delta:g}, counting after epoch {patience_min_epochs}")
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

    datasets: Dict[str, Dataset]
    dataset_info: MalNetTinyDatasetInfo

    datasets, dataset_info = load_malnet_tiny_datasets(experiment_config=experiment_config)

    _log_split_stats(dataset_info=dataset_info)
    loaders, train_sampler = _make_loaders(datasets=datasets, experiment_config=experiment_config)

    model = graph_reformer_malnet_tiny_model_factory(
        experiment_config=experiment_config,
        dataset_info=dataset_info,
        device=device,
    )

    model_parameters: int = sum(p.numel() for p in model.parameters())
    logger_qa.info("Model parameters: %s", f"{model_parameters:,}")

    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        model.parameters(),
        lr=experiment_config.learning_rate,
        weight_decay=experiment_config.weight_decay,
    )

    # Jitter changes the batch count. Count the seeded packings without consuming
    # the sampler's random state so the finite schedule covers every epoch.
    num_training_steps: int = train_sampler.count_planned_batches(num_epochs=experiment_config.num_epochs)
    logger_qa.info("Planned optimizer steps: %d", num_training_steps)
    num_warmup_steps: int = int(experiment_config.warmup_steps_fraction * num_training_steps)

    scheduler: SequentialLR = cast(
        SequentialLR,
        get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        ),
    )

    criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
    evaluator: MalNetAccuracyEvaluator = MalNetAccuracyEvaluator()

    start_time: float = time.time()
    last_train_loss: float = 0.0
    validation = ValidationProgress(
        metric="accuracy",
        patience=patience,
        patience_delta=patience_delta,
        patience_min_epochs=patience_min_epochs,
    )

    best_model_state: Optional[Dict[str, torch.Tensor]] = None
    memory_probe: CudaMemoryProbe = CudaMemoryProbe(device=device)
    memory_probe.record(label="run_start", step=0)
    train_epoch_times: List[float] = []
    validation_epoch_times: List[float] = []
    completed_epoch: int = 0
    disable_tqdm: bool = bool(getattr(experiment_config, "disable_tqdm", False))

    epoch: int

    for epoch in range(1, experiment_config.num_epochs + 1):
        if learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler):
            logger_qa.info(
                "Stopping training before epoch %d because learning rate schedule is exhausted.",
                epoch,
            )

            break

        logger_qa.info("\n--- Epoch %d/%d", epoch, experiment_config.num_epochs)
        memory_probe.record(label=f"epoch_{epoch}_start", step=epoch)
        train_epoch_start_time: float = time.perf_counter()

        train_loss: float = train_epoch(
            model=model,
            device=device,
            train_loader=loaders["train"],
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            log_to_tensorboard=log_to_tensorboard,
            tensorboard_log_steps=experiment_config.tensorboard_log_steps,
            grad_clip_norm=experiment_config.grad_clip_norm,
            use_bf16_amp=getattr(experiment_config, "use_bf16_amp", False),
            disable_tqdm=disable_tqdm,
        )

        train_epoch_time: float = time.perf_counter() - train_epoch_start_time
        train_epoch_times.append(train_epoch_time)
        last_train_loss = train_loss
        memory_probe.record(label=f"epoch_{epoch}_after_train", step=epoch)

        logger_qa.info("Evaluating on validation set...")
        validation_epoch_start_time: float = time.perf_counter()

        valid_result: Dict[str, float] = eval_epoch(
            model=model,
            device=device,
            loader=loaders["valid"],
            evaluator=evaluator,
            global_step=int(tensorboard_logs["global_step"]),
            disable_tqdm=disable_tqdm,
        )

        validation_epoch_time: float = time.perf_counter() - validation_epoch_start_time

        validation_epoch_times.append(validation_epoch_time)
        valid_metric: float = valid_result[evaluator.eval_metric]
        completed_epoch = epoch

        memory_probe.record(label=f"epoch_{epoch}_after_validation", step=epoch)

        logger_qa.info(
            "Epoch %d: Train Loss: %.4f, Validation %s: %.4f, Train Time: %.2fs, Validation Time: %.2fs",
            epoch,
            train_loss,
            evaluator.eval_metric.upper(),
            valid_metric,
            train_epoch_time,
            validation_epoch_time,
        )

        if tensorboard_logger.writer is not None:
            tensorboard_logger.writer.add_scalar(
                tag="train/epoch/loss",
                scalar_value=train_loss,
                global_step=epoch,
            )

            tensorboard_logger.writer.add_scalar(
                tag=f"validate/epoch/{evaluator.eval_metric}",
                scalar_value=valid_metric,
                global_step=epoch,
            )

            tensorboard_logger.writer.flush()

        decision = validation.record(
            value=valid_metric,
            epoch=epoch,
            global_step=int(tensorboard_logs["global_step"]),
            kind="epoch",
        )

        if decision.is_best:
            logger_qa.info("New best validation score: %.4f.", valid_metric)
            best_model_state = clone_state_dict_to_cpu(model=model)

            if best_model_checkpoint_path is not None:
                save_best_model_checkpoint(
                    checkpoint_path=best_model_checkpoint_path,
                    model_state_dict=best_model_state,
                    metadata={
                        "best_val_metric": validation.best_metric,
                        "best_epoch": validation.best_epoch,
                        "global_step": validation.best_global_step,
                    },
                )

        if decision.should_stop:
            logger_qa.info(
                "Stopping early after %d validation epochs without improvement.",
                validation.checks_without_improvement,
            )
            break

    wall_clock_time: float = time.time() - start_time
    logger_qa.info("\n--- Final Evaluation")
    final_model: GraphReformerMalNetTiny

    if best_model_state is not None:
        del optimizer
        del scheduler
        del model

        final_model = graph_reformer_malnet_tiny_model_factory(
            experiment_config=experiment_config,
            dataset_info=dataset_info,
            device=device,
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
        evaluator=evaluator,
        global_step=int(tensorboard_logs["global_step"]),
        disable_tqdm=disable_tqdm,
    )

    test_metric: float = test_result[evaluator.eval_metric]
    memory_probe.record(label="after_test", step=completed_epoch)
    memory_summary: Dict[str, float] = memory_probe.summary()

    train_epoch_time_avg_seconds: float = float(np.mean(train_epoch_times)) if train_epoch_times else 0.0

    validation_epoch_time_avg_seconds: float = float(np.mean(validation_epoch_times)) if validation_epoch_times else 0.0

    logger_qa.info("Best validation %s: %.4f", evaluator.eval_metric.upper(), validation.best_metric)

    logger_qa.info("Final test %s: %.4f", evaluator.eval_metric.upper(), test_metric)

    logger_qa.info(
        "Average epoch time seconds: train=%.2f, validation=%.2f",
        train_epoch_time_avg_seconds,
        validation_epoch_time_avg_seconds,
    )

    result: Dict[str, Any] = {
        "train_loss": last_train_loss,
        f"val_{evaluator.eval_metric}": validation.best_metric,
        f"test_{evaluator.eval_metric}": test_metric,
        "model_parameters": model_parameters,
        "wall_time_seconds": wall_clock_time,
        "epochs_trained": completed_epoch,
        "train_epoch_time_avg_seconds": train_epoch_time_avg_seconds,
        "validation_epoch_time_avg_seconds": validation_epoch_time_avg_seconds,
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
                "global_step": validation.best_global_step,
                "completed_epoch": completed_epoch,
                "result": result,
            },
        )

    if tensorboard_logger.writer is not None:
        close_and_destroy_summary_writer()

    del final_model

    return result


def main() -> None:
    """Run the configured MalNetTiny classification series."""
    run_experiment_series(
        config=get_experiment_config(),
        run_experiment=run_single_malnet_tiny_experiment,
    )


if __name__ == "__main__":
    main()
