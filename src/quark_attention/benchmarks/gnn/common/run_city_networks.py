"""Train node classifiers on one complete City-Networks graph."""

import json
import platform
import statistics
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import torch
import torch_geometric
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch_geometric.data import Data
from tqdm import trange

from quark_attention.benchmarks.gnn.city_networks_data import CLASSES, RANDOM_WALK_STEPS, CityGraph
from quark_attention.benchmarks.gnn.common.experiment_config import ExperimentConfig
from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    save_best_model_checkpoint,
    save_run_result,
)
from quark_attention.benchmarks.gnn.common.run_node_prop import _weighted_quark_auxiliary_losses
from quark_attention.benchmarks.gnn.common.train import get_cosine_schedule_with_warmup, log_step_to_tensorboard
from quark_attention.benchmarks.gnn.common.validation import ValidationProgress
from quark_attention.benchmarks.gnn.models.city_networks_graphgps import CityGraphGPS
from quark_attention.benchmarks.gnn.models.products_custom_reformer import NodeReformer
from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder
from quark_attention.models.transformer.custom_reformer.model import ReformerEncoderOutput
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import clone_state_dict_to_cpu, resolve_patience_min_epochs
from quark_attention.utils.logs import logger_qa
from quark_attention.utils.tensorboard_logger import (
    close_and_destroy_summary_writer,
    create_summary_writer,
    record_summary,
    tensorboard_logs,
    write_scalar_summaries,
    write_summaries,
)

MIB = 1024**2
CityNodeModel = NodeReformer | CityGraphGPS
CityResultScalar = str | int | float | bool | None
CityRunResult = dict[str, CityResultScalar | Mapping[str, CityResultScalar]]


class CityExperimentConfig(ExperimentConfig):
    """Store the resolved settings for a full-graph City-Networks experiment.

    Attributes:
        city: Released road network to load.
        phase: Run purpose, which controls split use and diagnostic logging.
        method: Global attention operator.
        backbone: Products-style Reformer or GraphGPS.
        learning_rate: Base AdamW learning rate. GraphGPS holds this rate after any warmup.
        weight_decay: AdamW weight decay coefficient.
        warmup_steps_fraction: Fraction of planned optimizer steps used for linear learning-rate warmup.
        num_warmup_steps: Number of optimizer updates in the resolved learning-rate warmup.
        grad_clip_norm: Maximum global gradient L2 norm. None disables clipping.
        use_batch_norm: Whether the backbone uses batch normalization.
        use_gcn: Whether the backbone uses graph convolution.
        validation_every_epochs: Number of full-graph training epochs between scheduled validation checks.
        patience_epochs: Optional number of epochs without a strict validation improvement before early stopping.
        timing_warmup_steps: Number of initial optimizer steps omitted from steady-state timing.
        random_walk_pe: Whether to append random-walk positional features.
        split_seed: Seed for the synthetic split. Released graphs use fixed masks.
        device_name: Explicit compute device, or None for automatic selection.
        reformer_config: Encoder dimensions and attention settings.
        graphgps_dropout: Dropout probability on GraphGPS residual branches.
        offload_saved_tensors: Whether to store tensors saved for backward in host memory.
        evaluate_test: Whether to evaluate the test split even in phases that normally use only validation.
    """

    city: str
    phase: str
    method: str
    backbone: str
    learning_rate: float
    weight_decay: float
    warmup_steps_fraction: float
    num_warmup_steps: int
    grad_clip_norm: float | None
    use_batch_norm: bool
    use_gcn: bool
    validation_every_epochs: int
    patience_epochs: int | None
    timing_warmup_steps: int
    random_walk_pe: bool
    split_seed: int | None
    device_name: str | None
    reformer_config: ConfigCustomReformerEncoder
    graphgps_dropout: float
    offload_saved_tensors: bool
    evaluate_test: bool


@dataclass(frozen=True)
class SplitTargets:
    """Node identifiers and class labels for one split.

    Attributes:
        indices: Release-order node indices of shape [split_nodes], stored as int64.
        labels: Class indices of shape [split_nodes] in the same order as `indices`.
    """

    indices: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class NodeMetrics:
    """Classification metrics for one labeled subset.

    Attributes:
        loss: Mean supervised cross-entropy over the split.
        accuracy: Fraction of nodes with a correct top-1 prediction, in [0, 1].
    """

    loss: float
    accuracy: float


def split_targets(graph: CityGraph, *, device: torch.device) -> tuple[SplitTargets, SplitTargets, SplitTargets]:
    """Move each split's indices and corresponding labels to the compute device.

    Args:
        graph: Validated CPU graph in release node order.
        device: Training and evaluation device.

    Returns:
        Training, validation, and test targets in that order.
    """
    train, val, test = (
        SplitTargets(mask.nonzero(as_tuple=True)[0].to(device), graph.labels[mask].to(device)) for mask in graph.masks
    )
    return train, val, test


def model_input(graph: CityGraph, *, device: torch.device) -> Data:
    """Build the label-free input for one full-graph forward pass.

    Args:
        graph: Validated graph with features of shape [nodes, features] and connectivity of shape
            [2, directed_edges].
        device: Training and evaluation device.

    Returns:
        PyG input with every node treated as an output node in release order.
    """
    return Data(x=graph.features.to(device), edge_index=graph.edges.to(device), batch_size=graph.features.shape[0])


def masked_metrics(logits: torch.Tensor, targets: SplitTargets) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cross-entropy and top-1 accuracy over one split.

    Args:
        logits: Predictions with shape [all_nodes, classes] in release order.
        targets: Indices into the full graph and their matching labels.

    Returns:
        Scalar cross-entropy and scalar fraction of correct predictions.
    """
    selected = logits.index_select(0, targets.indices)
    loss = F.cross_entropy(selected, targets.labels)
    accuracy = (selected.detach().argmax(dim=-1) == targets.labels).float().mean()
    return loss, accuracy


def train_step(
    *,
    model: CityNodeModel,
    data: Data,
    targets: SplitTargets,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler | None,
    grad_clip_norm: float | None,
    record_diagnostics: bool,
    offload_saved_tensors: bool = False,
) -> tuple[NodeMetrics, float, float]:
    """Update once from the full graph and the training labels.

    Args:
        model: Common node-classification Transformer.
        data: Label-free full graph with one output per node.
        targets: Training node indices and labels.
        optimizer: Optimizer to step once.
        scheduler: Learning-rate schedule to step after the optimizer, if configured.
        grad_clip_norm: Maximum global gradient norm, if clipping is configured.
        record_diagnostics: Enable the existing routing summaries for this step.
        offload_saved_tensors: Store tensors needed for backward in host memory.

    Returns:
        A tuple of supervised metrics, weighted routing loss, and total training loss.

    Raises:
        FloatingPointError: If the combined training loss is nonfinite.
        RuntimeError: If gradient clipping encounters a nonfinite gradient norm.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    tensorboard_logger.should_record_step_summaries = record_diagnostics

    saved_tensors = (
        torch.autograd.graph.save_on_cpu(pin_memory=data.x.device.type == "cuda")
        if offload_saved_tensors
        else nullcontext()
    )

    try:
        with saved_tensors:
            logits: torch.Tensor
            outputs: ReformerEncoderOutput
            logits, outputs = model(data=data)
            supervised, accuracy = masked_metrics(logits, targets)
            auxiliary = _weighted_quark_auxiliary_losses(model=model, encoder_outputs=outputs, device=logits.device)
            total = supervised + auxiliary
    finally:
        tensorboard_logger.should_record_step_summaries = False

    if not torch.isfinite(total.detach()).item():
        raise FloatingPointError("Nonfinite City-Networks objective.")

    total.backward()

    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, error_if_nonfinite=True)

    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    return NodeMetrics(supervised.item(), accuracy.item()), auxiliary.item(), total.item()


@torch.no_grad()
def evaluate(model: CityNodeModel, data: Data, targets: SplitTargets) -> NodeMetrics:
    """Run a label-free full-graph forward pass and score one held-out split.

    Args:
        model: Common node-classification Transformer.
        data: Label-free full graph in release order.
        targets: Validation or test indices and labels.

    Returns:
        Loss and accuracy over the requested split.
    """
    model.eval()
    logits: torch.Tensor
    logits, _ = model(data=data)
    loss, accuracy = masked_metrics(logits, targets)
    return NodeMetrics(loss.item(), accuracy.item())


def restore_best_checkpoint(*, model: CityNodeModel, checkpoint_path: Path) -> dict[str, object]:
    """Restore saved weights and controller state without requiring the original device.

    Args:
        model: A model with the same attention config and dimensions.
        checkpoint_path: Saved validation-selected checkpoint.

    Returns:
        Selection metadata from the checkpoint.
    """
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model_state_dict"])
    metadata: dict[str, object] = payload["metadata"]
    return metadata


def protocol_settings(config: CityExperimentConfig) -> dict[str, CityResultScalar]:
    """Collect the settings that define a comparable City-Networks run.

    Args:
        config: Resolved model and optimization settings.

    Returns:
        Shared architecture, optimization, evaluation, and timing settings for result aggregation.

    Raises:
        ValueError: If the encoder is missing its attention configuration.
    """
    model = config.reformer_config
    attention = model.config_attention

    if attention is None:
        raise ValueError("City-Networks requires an attention configuration.")

    settings: dict[str, CityResultScalar] = {
        "num_epochs": config.num_epochs,
        "validation_every_epochs": config.validation_every_epochs,
        "patience": config.patience,
        "patience_epochs": config.patience_epochs,
        "patience_delta": config.patience_delta,
        "patience_min_epochs": resolve_patience_min_epochs(config),
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps_fraction": config.warmup_steps_fraction,
        "grad_clip_norm": config.grad_clip_norm,
        "timing_warmup_steps": config.timing_warmup_steps,
        "hidden_size": model.hidden_size,
        "feed_forward_size": model.feed_forward_size,
        "num_layers": len(model.attn_layers),
        "num_heads": attention.num_attn_heads,
        "head_dim": attention.attn_head_size,
        "chunk_length": attention.attn_chunk_length,
        "trunk_dropout": model.hidden_dropout_prob,
        "use_batch_norm": config.use_batch_norm,
        "use_gcn": config.use_gcn,
        "random_walk_pe_steps": RANDOM_WALK_STEPS if config.random_walk_pe else 0,
    }

    if config.backbone == "graphgps":
        settings.update(
            backbone=config.backbone,
            hidden_activation="relu",
            trunk_dropout=config.graphgps_dropout,
            learning_rate_schedule="linear_warmup_then_constant" if config.num_warmup_steps > 0 else "constant",
            warmup_steps=config.num_warmup_steps,
            offload_saved_tensors=config.offload_saved_tensors,
            validation_at_first_step=True,
            evaluate_test=config.evaluate_test or config.phase in ("comparison", "smoke"),
        )

    return settings


def _synchronize(device: torch.device) -> None:
    """Wait for CUDA work before sampling elapsed wall time.

    Args:
        device: Compute device. CPU execution needs no synchronization.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_mib(device: torch.device) -> float:
    """Read the peak allocation since the run's CUDA memory reset.

    Args:
        device: Compute device whose peak allocation to read.

    Returns:
        Peak allocated memory in MiB, or zero for a CPU run.
    """
    return torch.cuda.max_memory_allocated(device) / MIB if device.type == "cuda" else 0.0


def _write_history(history: TextIO, row: Mapping[str, int | float]) -> None:
    """Append a step's metrics to the history and flush the record to disk.

    Args:
        history: Open text stream for the run's JSON Lines history.
        row: Optimizer step and numeric training or validation metrics.
    """
    history.write(json.dumps(row) + "\n")
    history.flush()


def _build_model(config: CityExperimentConfig, *, in_channels: int) -> CityNodeModel:
    """Construct the configured full-graph node classifier.

    Args:
        config: Resolved backbone and attention configuration.
        in_channels: Number of input features per node.

    Returns:
        A node classifier that produces logits for every graph node.
    """
    if config.backbone == "graphgps":
        return CityGraphGPS(
            config=config.reformer_config,
            method=config.method,
            in_channels=in_channels,
            num_classes=CLASSES,
            dropout=config.graphgps_dropout,
        )

    return NodeReformer(
        config=config.reformer_config,
        in_channels=in_channels,
        num_classes=CLASSES,
        use_batch_norm=config.use_batch_norm,
        use_gcn=config.use_gcn,
    )


def _fit(
    *,
    graph: CityGraph,
    config: CityExperimentConfig,
    device: torch.device,
    checkpoint_path: Path,
    history: TextIO,
    status: CityRunResult,
) -> CityRunResult:
    """Train one seed and restore the checkpoint with the best validation accuracy.

    Each epoch performs one optimizer step over the whole graph. Training and
    validation times are measured separately, with checkpoint writes outside
    the timed intervals.

    Args:
        graph: Full graph in release order with fixed labels and split masks.
        config: Resolved settings shared across the run series.
        device: Training and evaluation device.
        checkpoint_path: Destination for the validation-selected model state.
        history: Open stream for the per-step metrics in JSON Lines format.
        status: Mutable result record updated as training and evaluation progress.

    Returns:
        The supplied result record with final timings, metrics, and checkpoint selection.
    """
    data = model_input(graph, device=device)
    train, val, test = split_targets(graph, device=device)
    model = _build_model(config, in_channels=graph.features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    graphgps = config.backbone == "graphgps"

    warmup_steps = config.num_warmup_steps
    scheduler: LRScheduler | None = None
    if not graphgps:
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, config.num_epochs)
    elif warmup_steps > 0:
        scheduler = LambdaLR(optimizer, lr_lambda=lambda step: min((step + 1) / warmup_steps, 1.0))

    validation = ValidationProgress(
        metric="accuracy",
        patience=config.patience,
        patience_delta=config.patience_delta,
        patience_min_epochs=resolve_patience_min_epochs(config),
        patience_epochs=config.patience_epochs,
        reset_patience_on_ties=not graphgps,
    )

    validation.best_metric = float("-inf")  # A first validation of exactly zero still selects a checkpoint.
    step_times: list[float] = []
    validation_times: list[float] = []
    best_val_loss = float("nan")
    training = NodeMetrics(float("nan"), float("nan"))
    routing_loss = float("nan")
    total_loss = float("nan")

    for epoch in trange(1, config.num_epochs + 1, desc="City-Networks", disable=config.disable_tqdm):
        status["stage"] = "train"

        diagnostic_step = log_step_to_tensorboard(
            log_to_tensorboard=config.log_to_tensorboard_global,
            tensorboard_log_steps=config.tensorboard_log_steps,
            global_step=epoch - 1,
        )

        tensorboard_logs["global_step"] = epoch - 1
        learning_rate = config.learning_rate if scheduler is None else scheduler.get_last_lr()[0]
        _synchronize(device)
        start = time.perf_counter()

        training, routing_loss, total_loss = train_step(
            model=model,
            data=data,
            targets=train,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_clip_norm=config.grad_clip_norm,
            record_diagnostics=diagnostic_step,
            offload_saved_tensors=config.offload_saved_tensors,
        )

        _synchronize(device)
        step_times.append(time.perf_counter() - start)
        status["optimizer_steps"] = epoch

        write_scalar_summaries(
            step=epoch,
            scalars={
                "train/epoch/loss": total_loss,
                "train/epoch/loss_pred": training.loss,
                "train/epoch/acc": training.accuracy,
                "train/epoch/loss_attention_bucket_routing": routing_loss,
                "train/epoch/lr": learning_rate,
            },
        )

        row: dict[str, int | float] = {
            "epoch": epoch,
            "optimizer_step": epoch,
            "train_loss": training.loss,
            "train_accuracy": training.accuracy,
            "weighted_routing_loss": routing_loss,
            "total_loss": total_loss,
            "train_seconds": step_times[-1],
        }

        if diagnostic_step:
            for name, value in row.items():
                record_summary(f"train/step/{name}", value)

            write_summaries(global_step=epoch - 1)

        should_validate = (
            epoch % config.validation_every_epochs == 0
            or epoch == config.num_epochs
            or (graphgps and epoch == 1)
            or validation.epoch_patience_due(epoch=epoch)
        )

        if not should_validate:
            _write_history(history, row)
            continue

        status["stage"] = "validation"
        _synchronize(device)
        start = time.perf_counter()
        measured = evaluate(model, data, val)
        _synchronize(device)
        validation_times.append(time.perf_counter() - start)

        write_scalar_summaries(
            step=epoch,
            scalars={"validate/epoch/loss": measured.loss, "validate/epoch/acc": measured.accuracy},
            flush=True,
        )

        row.update(val_loss=measured.loss, val_acc=measured.accuracy, val_seconds=validation_times[-1])
        _write_history(history, row)

        logger_qa.info(
            "Step %d: train loss %.5f, train acc %.4f, val loss %.5f, val acc %.4f, train %.3fs, val %.3fs",
            epoch,
            training.loss,
            training.accuracy,
            measured.loss,
            measured.accuracy,
            step_times[-1],
            validation_times[-1],
        )

        decision = validation.record(value=measured.accuracy, epoch=epoch, global_step=epoch, kind="epoch")

        if decision.is_best:
            best_val_loss = measured.loss

            save_best_model_checkpoint(
                checkpoint_path=checkpoint_path,
                model_state_dict=clone_state_dict_to_cpu(model=model),
                metadata={
                    "city": config.city,
                    "method": config.method,
                    "split_sha256": status["split_sha256"],
                    "best_epoch": epoch,
                    "global_step": epoch,
                    "best_val_metric": measured.accuracy,
                    "best_val_loss": measured.loss,
                },
            )
        if decision.should_stop and epoch < config.num_epochs:
            logger_qa.info("Early stopping at epoch %d (best validation epoch %s).", epoch, validation.best_epoch)
            break

    status["stage"] = "restore"
    # Release gradient and optimizer buffers before evaluating the restored checkpoint.
    optimizer.zero_grad(set_to_none=True)
    del scheduler, optimizer
    restore_best_checkpoint(model=model, checkpoint_path=checkpoint_path)

    if config.evaluate_test or config.phase in ("comparison", "smoke"):
        status["stage"] = "test"
        tested = evaluate(model, data, test)
        status.update(test_acc=tested.accuracy, test_loss=tested.loss)

    timing_steps = step_times[config.timing_warmup_steps :]
    average_train = sum(step_times) / len(step_times)
    steady = sum(timing_steps) / len(timing_steps) if len(timing_steps) > 0 else None

    status.update(
        stage="completed",
        optimizer_steps=len(step_times),
        epochs_trained=len(step_times),
        stopped_early=len(step_times) < config.num_epochs,
        best_epoch=validation.best_epoch,
        best_global_step=validation.best_global_step,
        best_validation_kind="epoch",
        train_loss=training.loss,
        train_acc=training.accuracy,
        train_total_loss=total_loss,
        weighted_routing_loss=routing_loss,
        val_acc=validation.best_metric,
        val_loss=best_val_loss,
        model_parameters=sum(parameter.numel() for parameter in model.parameters()),
        train_epoch_time_avg_seconds=average_train,
        train_seconds_per_step=average_train,
        steady_state_train_seconds_per_step=steady,
        measured_steady_state_steps=len(timing_steps),
        validation_seconds_per_pass=sum(validation_times) / len(validation_times),
        validation_passes=len(validation_times),
        gpu_memory_peak_allocated_max_mib=_peak_mib(device),
    )

    if graphgps:
        status["train_seconds_per_step_median"] = statistics.median(step_times)

    return status


def run_city_networks_experiment(
    *,
    graph: CityGraph,
    config: CityExperimentConfig,
    experiment_dir: Path,
    device: torch.device,
    best_model_checkpoint_path: Path,
) -> CityRunResult:
    """Run one seed and persist metrics, timing, and any GPU OOM failure.

    Args:
        graph: Validated full CPU graph and immutable split.
        config: Resolved City-Networks settings for this run series.
        experiment_dir: Output directory for this seed.
        device: CPU or CUDA device.
        best_model_checkpoint_path: Destination for the validation-selected weights.

    Returns:
        Result metadata and metrics in the repository's run-result format.

    Raises:
        torch.cuda.OutOfMemoryError: If CUDA cannot allocate memory. Failure metadata is saved before reraising.
    """
    started = time.perf_counter()
    properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None

    if properties is not None:
        torch.cuda.reset_peak_memory_stats(device)

    split_masks_file = "split_masks.pt"

    output: CityRunResult = {
        "dataset": "city-networks",
        "city": "synthetic" if config.phase == "smoke" else config.city,
        "method": config.method,
        "phase": config.phase,
        "context_mode": "full_graph",
        "context_nodes": graph.features.shape[0],
        "input_features": graph.features.shape[1],
        "padded_context_nodes": config.reformer_config.max_sequence_length,
        "split_source": graph.split_source,
        "split_seed": graph.split_seed,
        "split_counts": graph.split_counts,
        "split_sha256": graph.split_sha256,
        "split_masks_file": split_masks_file,
        "precision": "fp32",
        "instrumented": config.tensorboard_log_steps > 0,
        "protocol": protocol_settings(config),
        "device": device.type,
        "gpu": properties.name if properties is not None else None,
        "gpu_memory_total_mib": properties.total_memory / MIB if properties is not None else None,
        "torch": str(torch.__version__),
        "torch_geometric": torch_geometric.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "stage": "construction",
        "optimizer_steps": 0,
    }

    if config.log_to_tensorboard_global:
        create_summary_writer(tensorboard_logs_dir=experiment_dir / "tensorboard_logs")

    try:
        with (experiment_dir / "history.jsonl").open("x") as history:
            split_path = experiment_dir / split_masks_file
            temporary_split_path = split_path.with_suffix(".tmp")
            torch.save(dict(zip(graph.split_names, graph.masks, strict=True)), temporary_split_path)
            temporary_split_path.replace(split_path)

            _fit(
                graph=graph,
                config=config,
                device=device,
                checkpoint_path=best_model_checkpoint_path,
                history=history,
                status=output,
            )
    except torch.cuda.OutOfMemoryError as error:
        save_run_result(
            run_result_path=experiment_dir / "failure.json",
            result={
                **output,
                "status": "out_of_memory",
                "gpu_memory_peak_allocated_max_mib": _peak_mib(device),
                "error": str(error),
            },
        )
        raise
    finally:
        tensorboard_logs.clear()
        tensorboard_logs["global_step"] = 0

        if tensorboard_logger.writer is not None:
            close_and_destroy_summary_writer()

    output["wall_time_seconds"] = time.perf_counter() - started
    return output
