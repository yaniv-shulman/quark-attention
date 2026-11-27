import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, cast

import torch
import torch_geometric.data.data  # type: ignore[import-untyped]
from ogb.nodeproppred import (  # type: ignore[import-untyped]
    Evaluator,
    PygNodePropPredDataset,
)
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch_geometric.loader import NeighborLoader  # type: ignore[import-untyped]
from tqdm import tqdm

from quark_attention.benchmarks.gnn.common.experiment_persistence import (
    save_best_model_checkpoint,
)
from quark_attention.benchmarks.gnn.common.run_graph_prop import CudaMemoryProbe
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
from quark_attention.benchmarks.gnn.models.products_custom_reformer import NodeReformer
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigQuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.model import (
    ReformerEncoderOutput,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import (
    clone_state_dict_to_cpu,
    require_config_bool,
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

_QUARK_ROUTING_LOSS_KEY: str = "loss_attention_bucket_routing"


def _unwrap_products_model(model: nn.Module) -> nn.Module:
    """
    Return the underlying Products model for wrapped training modules.

    Args:
        model: Products model or a wrapper such as DistributedDataParallel.

    Returns:
        The wrapped module when `model.module` is an `nn.Module`, otherwise
        `model` itself.
    """
    wrapped_module: Any = getattr(model, "module", None)

    if isinstance(wrapped_module, nn.Module):
        return wrapped_module

    return model


def _quark_config_for_model(model: nn.Module) -> Optional[ConfigQuarkAttention]:
    """
    Return the QuARK config for a Products model when QuARK attention is active.

    Args:
        model: Products model used by the runner.

    Returns:
        The model's `ConfigQuarkAttention` when the attention type is QuARK,
        otherwise `None`.

    Raises:
        ValueError: If a model reports QuARK attention but does not expose the
            required nested QuARK configuration.
    """
    products_model: nn.Module = _unwrap_products_model(model=model)

    if getattr(products_model, "attn_type", None) != "quark":
        return None

    model_config: Any = getattr(products_model, "config", None)

    if model_config is None:
        raise ValueError("QuARK Products model requires config.")

    attention_config = model_config.config_attention

    if attention_config is None:
        raise ValueError("QuARK Products model requires config_attention.")

    bucket_config = attention_config.config_bucket_attention

    if bucket_config is None:
        raise ValueError("QuARK Products model requires config_bucket_attention.")

    quark_config = bucket_config.config_quark_attention

    if quark_config is None:
        raise ValueError("QuARK Products model requires config_quark_attention.")

    return quark_config


def _required_encoder_loss(
    *,
    losses: Any,
    key: str,
    loss_group_name: str,
) -> torch.Tensor:
    """
    Read a required QuARK auxiliary loss tensor from encoder outputs.

    Args:
        losses: Loss mapping taken from `ReformerEncoderOutput`.
        key: Required loss key.
        loss_group_name: Human-readable loss group used in error messages.

    Returns:
        The requested loss tensor.

    Raises:
        ValueError: If the loss group is not a dictionary or the key is absent.
    """
    if not isinstance(losses, dict):
        raise ValueError(f"QuARK encoder output {loss_group_name} must be a dict.")

    if key not in losses:
        raise ValueError(f"QuARK encoder output {loss_group_name} missing {key!r}.")

    return losses[key]


def _weighted_quark_auxiliary_losses(
    *,
    model: nn.Module,
    encoder_outputs: ReformerEncoderOutput,
    device: torch.device,
) -> torch.Tensor:
    """
    Resolve weighted QuARK auxiliary losses for the Products objective.

    Args:
        model: Products model that produced `encoder_outputs`.
        encoder_outputs: Encoder outputs containing optional auxiliary losses.
        device: Device used for zero-valued non-QuARK loss tensors.

    Returns:
        Weighted routing loss. Non-QuARK models receive a zero tensor.
    """
    quark_config: Optional[ConfigQuarkAttention] = _quark_config_for_model(model)

    if quark_config is None:
        return zero_loss(device=device)

    routing_loss: torch.Tensor = _required_encoder_loss(
        losses=encoder_outputs.quark_objective_losses,
        key=_QUARK_ROUTING_LOSS_KEY,
        loss_group_name="quark_objective_losses",
    )

    return quark_config.attention_bucket_routing_loss_weight * routing_loss


def train_epoch(
    model: NodeReformer,
    device: torch.device,
    train_loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    criterion: torch.nn.CrossEntropyLoss,
    log_to_tensorboard: bool,
    tensorboard_log_steps: int,
    grad_clip_norm: float,
    use_bf16_amp: bool = False,
    disable_tqdm: bool = False,
    max_train_batches: Optional[int] = None,
    validation_callback: Optional[Callable[[float], bool]] = None,
) -> tuple[float, bool]:
    """
    Train one Products node-classification epoch.

    Args:
        model: Products model.
        device: Device for batch tensors and model execution.
        train_loader: Neighbor-sampling train loader.
        optimizer: Optimizer updated after every mini-batch.
        scheduler: Learning-rate scheduler stepped after every mini-batch.
        criterion: Node-label prediction loss.
        log_to_tensorboard: Whether to record TensorBoard summaries.
        tensorboard_log_steps: Step interval for TensorBoard summaries.
        grad_clip_norm: Maximum gradient norm.
        use_bf16_amp: Whether to enable BF16 forward/loss autocast.
        disable_tqdm: Whether to suppress progress bars.
        max_train_batches: Optional maximum number of training batches to run. `None` runs the full epoch.
        validation_callback: Optional callback run after optimizer steps; returning true stops the epoch early.

    Returns:
        Pair of running average training loss and whether training stopped early.
    """
    model.train()
    running_avg_loss: float = 0.0
    stopped_early: bool = False
    context_lengths = ContextLengthStats()

    pbar: tqdm = tqdm(
        train_loader,
        desc="Training",
        disable=disable_tqdm,
    )

    i: int
    batch: torch_geometric.data.data.Data

    for i, batch in enumerate(pbar):
        if max_train_batches is not None and i >= max_train_batches:
            break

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
        pred: torch.Tensor
        encoder_outputs: ReformerEncoderOutput

        tensorboard_logger.should_record_step_summaries = should_log_step

        with bf16_amp_autocast(device=device, enabled=use_bf16_amp):
            try:
                pred, encoder_outputs = model(data=batch)
            finally:
                tensorboard_logger.should_record_step_summaries = False

            loss_pred: torch.Tensor = criterion(pred, batch.y[: batch.batch_size].view(-1))

            loss: torch.Tensor = loss_pred
            loss_attention_bucket_routing: torch.Tensor = _weighted_quark_auxiliary_losses(
                model=model,
                encoder_outputs=encoder_outputs,
                device=device,
            )

            loss = loss + loss_attention_bucket_routing

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        running_avg_loss = (running_avg_loss * i + loss.item()) / (i + 1)

        pbar.set_postfix(loss=f"{running_avg_loss:.4f}")

        if should_log_step:
            tensorboard_logger.record_summary(
                key="train/step/lr",
                value=(scheduler.get_last_lr()[0] if scheduler is not None else optimizer.param_groups[0]["lr"]),
            )

            tensorboard_logger.record_summary(key="train/step/loss", value=loss)

            tensorboard_logger.record_summary(key="train/step/loss_pred", value=loss_pred)

            if loss_attention_bucket_routing.item() != 0.0:
                tensorboard_logger.record_summary(
                    key="train/step/loss_attention_bucket_routing",
                    value=loss_attention_bucket_routing,
                )

            write_summaries(global_step=global_step)

        scheduler.step()
        tensorboard_logs["global_step"] += 1

        if validation_callback is not None and validation_callback(running_avg_loss):
            stopped_early = True
            break

        model.train()

    context_lengths.log(phase="Training", global_step=int(tensorboard_logs["global_step"]))
    return running_avg_loss, stopped_early


@torch.no_grad()
def eval_epoch(
    model: NodeReformer,
    device: torch.device,
    loader: NeighborLoader,
    evaluator: Evaluator,
    global_step: int,
    disable_tqdm: bool = False,
    use_bf16_amp: bool = False,
    max_eval_batches: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate a Products node-classification split.

    Args:
        model: Products model.
        device: Device for batch tensors and model execution.
        loader: Neighbor-sampling evaluation loader.
        evaluator: OGB node-property evaluator.
        global_step: Optimizer step used to label the evaluation context-length log.
        disable_tqdm: Whether to suppress progress bars.
        use_bf16_amp: Whether to enable BF16 forward autocast.
        max_eval_batches: Optional maximum number of evaluation batches to run. `None` evaluates the full loader.

    Returns:
        Evaluator metric dictionary for the full evaluated split.
    """
    model.eval()
    all_preds: List[torch.Tensor] = []
    all_true: List[torch.Tensor] = []
    context_lengths = ContextLengthStats()

    pbar: tqdm = tqdm(
        loader,
        desc="Evaluating",
        disable=disable_tqdm,
    )

    batch: torch_geometric.data.data.Data

    i: int

    for i, batch in enumerate(pbar):
        if max_eval_batches is not None and i >= max_eval_batches:
            break

        context_lengths.update(batch=batch)
        batch = batch.to(device)
        pred: torch.Tensor

        with bf16_amp_autocast(device=device, enabled=use_bf16_amp):
            pred, _ = model(batch)

        all_preds.append(torch.argmax(pred, dim=1, keepdim=True).cpu())
        all_true.append(batch.y[: batch.batch_size].cpu())

    y_true_total: torch.Tensor = torch.cat(all_true, dim=0)
    y_pred_total: torch.Tensor = torch.cat(all_preds, dim=0)

    input_dict: Dict[str, torch.Tensor] = {
        "y_true": y_true_total,
        "y_pred": y_pred_total,
    }

    context_lengths.log(phase="Evaluation", global_step=global_step)
    return evaluator.eval(input_dict)


def _neighbor_loader_kwargs(*, experiment_config: Any) -> Dict[str, Any]:
    """
    Build common `NeighborLoader` transport keyword arguments.

    Args:
        experiment_config: Imported Products experiment configuration module.

    Returns:
        Keyword arguments shared by train/validation/test `NeighborLoader`
        instances.
    """
    num_workers: int = require_config_int(
        experiment_config=experiment_config,
        name="num_workers",
    )

    dataloader_pin_memory: bool = require_config_bool(
        experiment_config=experiment_config,
        name="dataloader_pin_memory",
    )

    dataloader_persistent_workers: bool = require_config_bool(
        experiment_config=experiment_config,
        name="dataloader_persistent_workers",
    )

    dataloader_prefetch_factor: int = require_config_int(
        experiment_config=experiment_config,
        name="dataloader_prefetch_factor",
    )

    kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": dataloader_pin_memory,
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = dataloader_persistent_workers
        kwargs["prefetch_factor"] = dataloader_prefetch_factor

    return kwargs


def _make_neighbor_loaders(
    *,
    dataset: PygNodePropPredDataset,
    experiment_config: Any,
) -> dict[str, NeighborLoader]:
    """Build the Products loaders for the official splits.

    Args:
        dataset: Products graph with OGB-provided split indices.
        experiment_config: Products sampling, batch size, and worker settings.

    Returns:
        One neighbor loader per split, with shuffling enabled for training.
    """
    data: torch_geometric.data.data.Data = dataset[0]
    split_idx: dict[str, torch.Tensor] = dataset.get_idx_split()
    transport = _neighbor_loader_kwargs(experiment_config=experiment_config)
    logger_qa.info("DL Dataset: %s", dataset.name)
    logger_qa.info("Data: %s", data)
    logger_qa.info("NeighborLoader kwargs: %s", transport)

    return {
        split: NeighborLoader(
            data=data,
            input_nodes=split_idx[split].squeeze(),
            num_neighbors=experiment_config.num_neighbors,
            batch_size=experiment_config.batch_size if split == "train" else experiment_config.inference_batch_size,
            shuffle=split == "train",
            **transport,
        )
        for split in ("train", "valid", "test")
    }


def run_single_experiment(
    model_factory: Callable[[Any, PygNodePropPredDataset, torch.device], NodeReformer],
    experiment_dir: Path,
    experiment_config: Any,
    device: torch.device,
    best_model_checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Train and evaluate one OGBN-Products node-classification experiment run.

    Args:
        model_factory: Callable that constructs the Products model.
        experiment_dir: Output directory for logs and checkpoints.
        experiment_config: Imported Products experiment configuration module.
        device: Device used for training and evaluation.
        best_model_checkpoint_path: Optional path for atomic best-validation checkpoint persistence.

    Returns:
        Dictionary containing train, validation, test, timing, and model-size metrics for the completed run.
    """
    log_to_tensorboard: bool = require_config_bool(
        experiment_config=experiment_config,
        name="log_to_tensorboard_global",
    )

    tensorboard_log_steps: int = require_config_int(
        experiment_config=experiment_config,
        name="tensorboard_log_steps",
    )

    disable_tqdm: bool = require_config_bool(
        experiment_config=experiment_config,
        name="disable_tqdm",
    )

    patience: Optional[int] = resolve_patience(experiment_config)
    patience_delta: float = resolve_patience_delta(experiment_config)
    patience_min_epochs: int = resolve_patience_min_epochs(experiment_config)

    max_train_batches: Optional[int] = getattr(experiment_config, "max_train_batches", None)

    max_eval_batches: Optional[int] = getattr(experiment_config, "max_eval_batches", None)

    validation_schedule = ValidationSchedule.from_config(experiment_config)

    logger_qa.info(f"Starting experiment run in: {experiment_dir}")

    logger_qa.info(
        "BF16 AMP training forward/loss autocast: %s",
        getattr(experiment_config, "use_bf16_amp", False),
    )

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

    if validation_schedule.step_interval is not None:
        logger_qa.info(
            "Running validation every %d optimizer steps; patience counts validation checks.",
            validation_schedule.step_interval,
        )

        logger_qa.info(
            "Skipping epoch-end validation when fewer than %d optimizer steps elapsed since the previous validation.",
            validation_schedule.min_steps_between_validations,
        )

    if max_train_batches is not None or max_eval_batches is not None:
        logger_qa.info(
            "Batch caps: train=%s, eval=%s",
            max_train_batches,
            max_eval_batches,
        )

    if log_to_tensorboard:
        tensorboard_logs_dir: Path = experiment_dir.joinpath("tensorboard_logs")
        tensorboard_logs_dir.mkdir(parents=True, exist_ok=True)
        create_summary_writer(tensorboard_logs_dir=tensorboard_logs_dir)

    tensorboard_logs["global_step"] = 0

    dataset: PygNodePropPredDataset = PygNodePropPredDataset(
        name=experiment_config.dataset_name, root=experiment_config.dataset_root_dir
    )

    loaders = _make_neighbor_loaders(dataset=dataset, experiment_config=experiment_config)
    evaluator: Evaluator = Evaluator(name=experiment_config.dataset_name)

    model: NodeReformer = model_factory(experiment_config, dataset, device)
    model_parameters: int = sum(p.numel() for p in model.parameters())
    logger_qa.info(f"Model: {model}")
    logger_qa.info(f"Model parameters: {model_parameters:,}")

    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        model.parameters(),
        lr=experiment_config.learning_rate,
        weight_decay=experiment_config.weight_decay,
    )

    # Neighbor/dynamic loaders can expose an approximate `__len__` depending on
    # sampling and packing behavior. Treat this as the finite LR-schedule step
    # budget estimate; training stops once that budget is exhausted.
    num_training_steps: int = len(loaders["train"]) * experiment_config.num_epochs
    num_warmup_steps: int = int(experiment_config.warmup_steps_fraction * num_training_steps)

    scheduler: LRScheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    criterion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()

    start_time: float = time.time()
    validation = ValidationProgress(
        metric="accuracy",
        patience=patience,
        patience_delta=patience_delta,
        patience_min_epochs=patience_min_epochs,
    )
    best_model_state: Optional[Dict[str, torch.Tensor]] = None
    memory_probe: CudaMemoryProbe = CudaMemoryProbe(device=device)
    memory_probe.record(label="run_start", step=0)
    validation_pass_times: List[float] = []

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
            evaluator=evaluator,
            global_step=global_step,
            disable_tqdm=disable_tqdm,
            use_bf16_amp=getattr(experiment_config, "use_bf16_amp", False),
            max_eval_batches=max_eval_batches,
        )

        validation_epoch_time: float = time.perf_counter() - validation_epoch_start_time

        memory_probe.record(
            label=f"epoch_{epoch}_{validation_kind}_validation",
            step=epoch,
        )

        validation_pass_times.append(validation_epoch_time)
        valid_metric: float = valid_result[evaluator.eval_metric]

        logger_qa.info(
            "Epoch %d/%s step %d: Train Loss: %.4f, Validation %s: %.4f, Train Time: %.2fs, Validation Time: %.2fs",
            epoch,
            validation_kind,
            global_step,
            train_loss,
            evaluator.eval_metric.upper(),
            valid_metric,
            train_epoch_time,
            validation_epoch_time,
        )

        writer = tensorboard_logger.writer

        if writer is not None:
            step_or_epoch: str = "step" if validation_kind == "step" else "epoch"
            summary_step: int = global_step if validation_kind == "step" else epoch
            writer.add_scalar(f"train/{step_or_epoch}/loss", train_loss, summary_step)

            writer.add_scalar(
                f"validate/{step_or_epoch}/{evaluator.eval_metric}",
                valid_metric,
                summary_step,
            )

            writer.flush()

        decision = validation.record(value=valid_metric, epoch=epoch, global_step=global_step, kind=validation_kind)

        if decision.is_best:
            logger_qa.info(f"New best validation score: {valid_metric:.4f}. Snapshotting model state.")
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
            log_to_tensorboard=log_to_tensorboard,
            tensorboard_log_steps=tensorboard_log_steps,
            grad_clip_norm=experiment_config.grad_clip_norm,
            use_bf16_amp=getattr(experiment_config, "use_bf16_amp", False),
            disable_tqdm=disable_tqdm,
            max_train_batches=max_train_batches,
        ),
        validate=run_validation_check,
        validation_schedule=validation_schedule,
        validation=validation,
        memory_probe=memory_probe,
    )

    if best_model_state is None and history.completed_epochs == 0:
        raise ValueError("Products experiment completed no training epochs.")

    wall_clock_time: float = time.time() - start_time

    logger_qa.info("\n--- Final Evaluation")

    if best_model_state is not None:
        del optimizer
        del scheduler
        del model

        final_model: NodeReformer = model_factory(
            experiment_config,
            dataset,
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
        evaluator=evaluator,
        global_step=cast(int, tensorboard_logs["global_step"]),
        disable_tqdm=disable_tqdm,
        use_bf16_amp=getattr(experiment_config, "use_bf16_amp", False),
        max_eval_batches=max_eval_batches,
    )

    test_metric = test_result[evaluator.eval_metric]
    memory_probe.record(label="after_test", step=history.completed_epochs)
    memory_summary: Dict[str, float] = memory_probe.summary()

    timing = summarize_training_timing(
        train_epoch_times=history.train_epoch_times,
        validation_pass_times=validation_pass_times,
        optimizer_steps=int(tensorboard_logs["global_step"]),
    )

    logger_qa.info("\n===================================")

    logger_qa.info(f"📈 Best Validation {evaluator.eval_metric.upper()}: {validation.best_metric:.4f}")

    logger_qa.info(f"🧪 Final Test {evaluator.eval_metric.upper()}: {test_metric:.4f}")

    logger_qa.info(
        "Average timing: train %.2f s/epoch, %.2f s/100 steps (%d steps), validation %.2f s/pass (%d passes)",
        timing["train_epoch_time_avg_seconds"],
        timing["train_seconds_per_100_steps"],
        timing["optimizer_steps"],
        timing["validation_seconds_per_pass"],
        timing["validation_passes"],
    )

    logger_qa.info(
        "GPU memory MiB: allocated max/mean/std=%.2f/%.2f/%.2f, "
        "reserved max/mean/std=%.2f/%.2f/%.2f, device-used max/mean/std=%.2f/%.2f/%.2f, "
        "peak allocated/reserved max=%.2f/%.2f",
        memory_summary["gpu_memory_allocated_max_mib"],
        memory_summary["gpu_memory_allocated_mean_mib"],
        memory_summary["gpu_memory_allocated_std_mib"],
        memory_summary["gpu_memory_reserved_max_mib"],
        memory_summary["gpu_memory_reserved_mean_mib"],
        memory_summary["gpu_memory_reserved_std_mib"],
        memory_summary["gpu_memory_device_used_max_mib"],
        memory_summary["gpu_memory_device_used_mean_mib"],
        memory_summary["gpu_memory_device_used_std_mib"],
        memory_summary["gpu_memory_peak_allocated_max_mib"],
        memory_summary["gpu_memory_peak_reserved_max_mib"],
    )

    logger_qa.info("===================================")

    close_and_destroy_summary_writer()
    final_results: Dict[str, Any] = {
        "train_loss": history.last_train_loss,
        f"val_{evaluator.eval_metric}": validation.best_metric,
        f"test_{evaluator.eval_metric}": test_metric,
        "model_parameters": model_parameters,
        "wall_time_seconds": wall_clock_time,
        "epochs_trained": history.completed_epochs,
        "best_validation_kind": validation.best_kind,
        **timing,
        **memory_summary,
    }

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
                "result": final_results,
            },
        )

    del final_model
    return final_results
