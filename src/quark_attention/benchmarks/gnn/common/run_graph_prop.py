from typing import Any, Dict, Iterator, List, Optional, Protocol, Sequence

import numpy as np
import torch
from torch import nn as nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.data import Batch, Dataset  # type: ignore[import-untyped]
from torch_geometric.loader import DataLoader  # type: ignore[import-untyped]
from tqdm import tqdm

from quark_attention.benchmarks.gnn.common.train import (
    ContextLengthStats,
    bf16_amp_autocast,
    learning_rate_is_zero,
    log_step_to_tensorboard,
)
from quark_attention.models.transformer.custom_reformer.model import (
    ReformerEncoderOutput,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import (
    zero_loss,
)
from quark_attention.utils.logs import logger_qa
from quark_attention.utils.tensorboard_logger import (
    tensorboard_logs,
    write_summaries,
)

_BYTES_PER_MIB: float = 1024.0 * 1024.0


class CudaMemoryProbe:
    """
    Lightweight CUDA memory sampler for experiment runs.

    The probe records allocator values at a few epoch boundaries. `max_memory_allocated` still captures peaks between
    samples, so this avoids per-batch synchronization while retaining a useful high-water mark.

    PyTorch's `memory_allocated` tracks live tensor allocations only and is expected to be lower than `nvidia-smi`.
    `memory_reserved` includes PyTorch caching-allocator blocks, while `mem_get_info` provides a device-level used
    estimate that is usually closer to `nvidia-smi` because it includes CUDA context and non-PyTorch allocations.
    """

    def __init__(self, device: torch.device) -> None:
        """
        Initialize a CUDA memory probe.

        Args:
            device: Experiment device.
        """
        self.device: torch.device = device
        self.enabled: bool = device.type == "cuda" and torch.cuda.is_available()
        self.allocated_samples_mib: List[float] = []
        self.reserved_samples_mib: List[float] = []
        self.device_used_samples_mib: List[float] = []
        self.peak_allocated_samples_mib: List[float] = []
        self.peak_reserved_samples_mib: List[float] = []

        if self.enabled:
            torch.cuda.reset_peak_memory_stats(device)

    def record(self, label: str, step: int) -> None:
        """
        Record current and peak CUDA memory.

        Args:
            label: Human-readable sample label for logs.
            step: Epoch or global step associated with the sample.
        """
        if not self.enabled:
            return

        allocated_mib: float = float(torch.cuda.memory_allocated(self.device)) / _BYTES_PER_MIB

        reserved_mib: float = float(torch.cuda.memory_reserved(self.device)) / _BYTES_PER_MIB

        free_bytes: int
        total_bytes: int
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)

        device_used_mib: float = float(total_bytes - free_bytes) / _BYTES_PER_MIB
        peak_allocated_mib: float = float(torch.cuda.max_memory_allocated(self.device)) / _BYTES_PER_MIB
        peak_reserved_mib: float = float(torch.cuda.max_memory_reserved(self.device)) / _BYTES_PER_MIB

        self.allocated_samples_mib.append(allocated_mib)
        self.reserved_samples_mib.append(reserved_mib)
        self.device_used_samples_mib.append(device_used_mib)
        self.peak_allocated_samples_mib.append(peak_allocated_mib)
        self.peak_reserved_samples_mib.append(peak_reserved_mib)

        logger_qa.info(
            "CUDA memory sample %s at step %s: allocated=%.2f MiB, reserved=%.2f MiB, "
            "device_used=%.2f MiB, peak_allocated=%.2f MiB, peak_reserved=%.2f MiB",
            label,
            step,
            allocated_mib,
            reserved_mib,
            device_used_mib,
            peak_allocated_mib,
            peak_reserved_mib,
        )

        writer: Optional[SummaryWriter] = tensorboard_logger.writer

        if writer is not None:
            writer.add_scalar(
                "system/gpu_memory_allocated_mib",
                allocated_mib,
                step,
            )

            writer.add_scalar(
                "system/gpu_memory_peak_allocated_mib",
                peak_allocated_mib,
                step,
            )

            writer.add_scalar(
                "system/gpu_memory_reserved_mib",
                reserved_mib,
                step,
            )

            writer.add_scalar(
                "system/gpu_memory_peak_reserved_mib",
                peak_reserved_mib,
                step,
            )

            writer.add_scalar(
                "system/gpu_memory_device_used_mib",
                device_used_mib,
                step,
            )

    def summary(self) -> Dict[str, float]:
        """
        Summarize recorded CUDA memory samples.

        Returns:
            Dictionary with max, mean, and standard deviation of sampled allocated, reserved, and device-used memory,
            plus allocator peaks. Values are MiB. CPU runs return zeros.
        """
        if not self.allocated_samples_mib:
            return {
                "gpu_memory_allocated_max_mib": 0.0,
                "gpu_memory_allocated_mean_mib": 0.0,
                "gpu_memory_allocated_std_mib": 0.0,
                "gpu_memory_reserved_max_mib": 0.0,
                "gpu_memory_reserved_mean_mib": 0.0,
                "gpu_memory_reserved_std_mib": 0.0,
                "gpu_memory_device_used_max_mib": 0.0,
                "gpu_memory_device_used_mean_mib": 0.0,
                "gpu_memory_device_used_std_mib": 0.0,
                "gpu_memory_peak_allocated_max_mib": 0.0,
                "gpu_memory_peak_reserved_max_mib": 0.0,
            }

        allocated_samples: np.ndarray = np.asarray(
            self.allocated_samples_mib,
            dtype=np.float64,
        )

        reserved_samples: np.ndarray = np.asarray(
            self.reserved_samples_mib,
            dtype=np.float64,
        )

        device_used_samples: np.ndarray = np.asarray(
            self.device_used_samples_mib,
            dtype=np.float64,
        )

        peak_samples: np.ndarray = np.asarray(
            self.peak_allocated_samples_mib,
            dtype=np.float64,
        )

        peak_reserved_samples: np.ndarray = np.asarray(
            self.peak_reserved_samples_mib,
            dtype=np.float64,
        )

        return {
            "gpu_memory_allocated_max_mib": float(allocated_samples.max()),
            "gpu_memory_allocated_mean_mib": float(allocated_samples.mean()),
            "gpu_memory_allocated_std_mib": float(allocated_samples.std()),
            "gpu_memory_reserved_max_mib": float(reserved_samples.max()),
            "gpu_memory_reserved_mean_mib": float(reserved_samples.mean()),
            "gpu_memory_reserved_std_mib": float(reserved_samples.std()),
            "gpu_memory_device_used_max_mib": float(device_used_samples.max()),
            "gpu_memory_device_used_mean_mib": float(device_used_samples.mean()),
            "gpu_memory_device_used_std_mib": float(device_used_samples.std()),
            "gpu_memory_peak_allocated_max_mib": float(peak_samples.max()),
            "gpu_memory_peak_reserved_max_mib": float(peak_reserved_samples.max()),
        }


class DynamicBatchSampler(torch.utils.data.sampler.Sampler):
    """
    Dynamically creates mini-batches with a maximum number of nodes.
    This is useful for graph classification tasks where graphs have a wide range of sizes.

    `__len__` is exact only when the ordering is deterministic and batches are built once
    from that order. With random graph order or node-count jitter, each epoch can produce
    a slightly different packing, so `__len__` is an estimate for progress bars and finite
    LR schedules rather than a guaranteed update count.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_num: int,
        max_padded_num: Optional[int] = None,
        shuffle: bool = True,
        sort_by_num_nodes: bool = False,
        sort_descending: bool = True,
        shuffle_batches: bool = False,
        sort_num_nodes_jitter_std: float = 0.0,
        num_nodes: Optional[Sequence[int]] = None,
        pad_to_multiple: int = 1,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        """
        Initialize a dynamic graph mini-batch sampler.

        Args:
            dataset: Graph dataset to sample from.
            max_num: Maximum number of real graph nodes per mini-batch.
            max_padded_num: Optional maximum number of dense padded nodes per mini-batch.
            shuffle: Whether to shuffle graph order when not sorting by node count.
            sort_by_num_nodes: Whether to order graphs by node count before packing batches.
            sort_descending: Sort largest graphs first when node-count sorting is enabled.
            shuffle_batches: Whether to shuffle the final packed batch order.
            sort_num_nodes_jitter_std: Standard deviation of Gaussian jitter added to node counts before sorting. This
                keeps similarly sized graphs from always appearing in the same order.
            num_nodes: Optional precomputed graph node counts. When omitted, read counts from the dataset items.
            pad_to_multiple: Round the largest graph length in each batch up to this multiple when checking the
                padded-node budget.
            generator: Optional generator for graph order, size jitter, and batch shuffling.

        Raises:
            ValueError: If a node budget or padding multiple is nonpositive,
                jitter is negative, or node counts do not match the dataset.
        """
        if max_num <= 0:
            raise ValueError("max_num must be positive.")

        if max_padded_num is not None and max_padded_num <= 0:
            raise ValueError("max_padded_num must be positive when provided.")

        if pad_to_multiple <= 0:
            raise ValueError("pad_to_multiple must be positive.")

        if sort_num_nodes_jitter_std < 0.0:
            raise ValueError("sort_num_nodes_jitter_std must be nonnegative.")

        self.dataset: Dataset = dataset
        self.max_num: int = max_num
        self.max_padded_num: Optional[int] = max_padded_num
        self.pad_to_multiple: int = pad_to_multiple
        self.generator: Optional[torch.Generator] = generator
        self.shuffle: bool = shuffle
        self.sort_by_num_nodes: bool = sort_by_num_nodes
        self.sort_descending: bool = sort_descending
        self.shuffle_batches: bool = shuffle_batches
        self.sort_num_nodes_jitter_std: float = sort_num_nodes_jitter_std

        if num_nodes is None:
            self.num_nodes: List[int] = [g.num_nodes for g in dataset]
        else:
            self.num_nodes = [int(num) for num in num_nodes]

            if len(self.num_nodes) != len(dataset):
                raise ValueError("num_nodes length must match the dynamic batching dataset length.")

        self.num_steps: int = self._calculate_steps()

    def _calculate_steps(self) -> int:
        """
        Estimate batches without consuming RNG.

        For deterministic ordering this is exact. For shuffled or jittered ordering it uses the non-jittered size order
        or original order, so progress bars and finite LR schedules still account for both true-node and dense
        padded-node caps.

        Returns:
            Estimated number of batches produced per epoch.
        """
        return len(self._build_batches_for_indices(self._length_estimate_indices()))

    def count_planned_batches(self, *, num_epochs: int) -> int:
        """Count batches over consecutive epochs without advancing the sampler RNG.

        Args:
            num_epochs: Number of complete epochs to count.

        Returns:
            Total number of batches from the sampler's current random state.

        Raises:
            ValueError: If the sampler has no dedicated generator.
        """
        generator = self.generator

        if generator is None:
            raise ValueError("Counting planned batches requires a dedicated generator.")

        state = generator.get_state()

        try:
            return sum(1 for _ in range(num_epochs) for _batch in self)
        finally:
            generator.set_state(state)

    def __iter__(self) -> Iterator[List[int]]:
        """
        Yield packed mini-batch index lists for one epoch.

        Returns:
            Iterator over dataset-index batches.
        """
        batches: List[List[int]] = self._build_batches()

        if self.shuffle_batches:
            permutation: List[int] = torch.randperm(len(batches), generator=self.generator).tolist()
            batches = [batches[i] for i in permutation]

        yield from batches

    def _ordered_indices(self) -> List[int]:
        """
        Build the per-epoch graph order used for dynamic packing.

        Returns:
            Dataset indices in the order they should be greedily packed.
        """
        if self.sort_by_num_nodes:
            if self.sort_num_nodes_jitter_std > 0.0:
                node_counts: torch.Tensor = torch.tensor(self.num_nodes, dtype=torch.float)

                jitter: torch.Tensor = (
                    torch.randn(
                        node_counts.shape,
                        dtype=node_counts.dtype,
                        device=node_counts.device,
                        generator=self.generator,
                    )
                    * self.sort_num_nodes_jitter_std
                )

                sort_values: torch.Tensor = node_counts + jitter

                return torch.argsort(
                    sort_values,
                    descending=self.sort_descending,
                    stable=True,
                ).tolist()

            sorted_indices: List[int] = sorted(
                range(len(self.dataset)),
                key=lambda index: self.num_nodes[index],
                reverse=self.sort_descending,
            )

            return sorted_indices

        if self.shuffle:
            shuffled_indices: List[int] = torch.randperm(len(self.dataset), generator=self.generator).tolist()
            return shuffled_indices

        return list(range(len(self.dataset)))

    def _length_estimate_indices(self) -> List[int]:
        """
        Build deterministic graph order used to estimate sampler length.

        Returns:
            Dataset indices used for non-RNG batch-count estimation.
        """
        if self.sort_by_num_nodes:
            return sorted(
                range(len(self.dataset)),
                key=lambda index: self.num_nodes[index],
                reverse=self.sort_descending,
            )

        return list(range(len(self.dataset)))

    def _build_batches(self) -> List[List[int]]:
        """
        Build the packed mini-batches for the current epoch.

        Returns:
            List of mini-batches, where each mini-batch contains dataset
            indices.
        """
        return self._build_batches_for_indices(self._ordered_indices())

    def _build_batches_for_indices(self, indices: List[int]) -> List[List[int]]:
        """
        Greedily pack ordered graph indices under true and padded node budgets.

        Args:
            indices: Ordered dataset indices to pack.

        Returns:
            Packed mini-batches. A graph larger than a budget is still emitted
            as a singleton batch so every graph remains reachable.
        """
        batches: List[List[int]] = []

        batch: List[int] = []
        current_num_nodes: int = 0
        current_max_nodes: int = 0
        i: int

        for i in indices:
            num: int = self.num_nodes[i]
            candidate_max_nodes: int = max(current_max_nodes, num)
            padded_length: int = candidate_max_nodes + (-candidate_max_nodes % self.pad_to_multiple)
            candidate_padded_nodes: int = (len(batch) + 1) * padded_length

            exceeds_true_nodes: bool = current_num_nodes + num > self.max_num

            exceeds_padded_nodes: bool = (
                self.max_padded_num is not None and candidate_padded_nodes > self.max_padded_num
            )

            if (exceeds_true_nodes or exceeds_padded_nodes) and len(batch) > 0:
                batches.append(batch)
                batch = []
                current_num_nodes = 0
                candidate_max_nodes = num

            batch.append(i)
            current_num_nodes += num
            current_max_nodes = candidate_max_nodes

        if len(batch) > 0:
            batches.append(batch)

        return batches

    def __len__(self) -> int:
        """
        Return the estimated number of mini-batches per epoch.

        Returns:
            Estimated batch count. See the class docstring for cases where this
            is an estimate rather than an exact per-epoch count.
        """
        return self.num_steps


def _get_quark_auxiliary_loss_weight(model: Any) -> float:
    """
    Read the QuARK routing-loss weight from the model config.

    Args:
        model: Graph model used for the current training epoch.

    Returns:
        Routing-loss weight.

    Raises:
        ValueError: If the model does not expose a QuARK custom-Reformer config
            with the routing-loss weight.
    """
    config = getattr(model, "config", None)
    attention_config = getattr(config, "config_attention", None)
    bucket_config = getattr(attention_config, "config_bucket_attention", None)
    quark_config = getattr(bucket_config, "config_quark_attention", None)

    if quark_config is None:
        raise ValueError(
            "QuARK auxiliary losses require model.config.config_attention."
            "config_bucket_attention.config_quark_attention."
        )

    if not hasattr(quark_config, "attention_bucket_routing_loss_weight"):
        raise ValueError("QuARK config is missing attention_bucket_routing_loss_weight.")

    return float(quark_config.attention_bucket_routing_loss_weight)


def _model_uses_quark_attention(model: Any) -> bool:
    """
    Check whether the model config declares any QuARK attention layers.

    Args:
        model: Graph model used for the current training epoch.

    Returns:
        `True` when at least one configured attention layer is `"quark"`.
    """
    config = getattr(model, "config", None)
    attn_layers = getattr(config, "attn_layers", ())
    return any(attn_layer == "quark" for attn_layer in attn_layers)


def _require_auxiliary_loss(
    encoder_outputs: ReformerEncoderOutput,
    loss_group_name: str,
    loss_name: str,
) -> torch.Tensor:
    """
    Fetch a required auxiliary loss from encoder outputs.

    Args:
        encoder_outputs: Encoder output object returned by the model.
        loss_group_name: Attribute name containing an auxiliary-loss dictionary.
        loss_name: Required loss key inside the dictionary.

    Returns:
        The required loss tensor.

    Raises:
        ValueError: If the loss dictionary or required loss key is missing.
    """
    loss_group = getattr(encoder_outputs, loss_group_name, None)

    if loss_group is None:
        raise ValueError(f"QuARK encoder outputs are missing {loss_group_name}.")

    if loss_name not in loss_group:
        raise ValueError(f"QuARK encoder outputs are missing {loss_name}.")

    return loss_group[loss_name]


def train_epoch(
    model: Any,
    device: torch.device,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    criterion: torch.nn.CrossEntropyLoss,
    log_to_tensorboard: bool,
    tensorboard_log_steps: int,
    grad_clip_norm: float,
    use_bf16_amp: bool = False,
    disable_tqdm: bool = False,
) -> float:
    model.train()
    running_avg_loss: float = 0.0
    context_lengths = ContextLengthStats()
    uses_quark_attention: bool = _model_uses_quark_attention(model)

    quark_auxiliary_loss_weight: float | None = (
        _get_quark_auxiliary_loss_weight(model) if uses_quark_attention else None
    )

    # Create a tqdm object to manually update the postfix
    pbar: tqdm = tqdm(train_loader, desc="Training", disable=disable_tqdm)
    i: int
    batch: Batch

    for i, batch in enumerate(pbar):
        if learning_rate_is_zero(optimizer=optimizer, scheduler=scheduler):
            logger_qa.info("Stopping training epoch because learning rate is zero.")
            break

        global_step: int = int(tensorboard_logs["global_step"])

        should_log_step: bool = log_step_to_tensorboard(
            log_to_tensorboard=log_to_tensorboard,
            tensorboard_log_steps=tensorboard_log_steps,
            global_step=global_step,
        )

        if batch.num_nodes > 1:
            context_lengths.update(batch=batch)

        batch = batch.to(device)

        if batch.num_nodes <= 1:
            logger_qa.warning(f"Skipping training for batch number {i} due to empty batch")
            continue

        optimizer.zero_grad()
        pred: torch.Tensor
        encoder_outputs: ReformerEncoderOutput
        loss_pred: torch.Tensor

        tensorboard_logger.should_record_step_summaries = should_log_step

        with bf16_amp_autocast(device=device, enabled=use_bf16_amp):
            try:
                pred, encoder_outputs = model(data=batch)
            finally:
                tensorboard_logger.should_record_step_summaries = False

            loss_pred = criterion(pred.to(torch.float32), batch.y.to(torch.long).view(-1))

            loss: torch.Tensor = loss_pred

            loss_attention_bucket_routing: torch.Tensor = zero_loss(device=device)

            if uses_quark_attention:
                if quark_auxiliary_loss_weight is None:
                    raise RuntimeError("QuARK auxiliary loss weights were not loaded.")

                loss_attention_bucket_routing = _require_auxiliary_loss(
                    encoder_outputs=encoder_outputs,
                    loss_group_name="quark_objective_losses",
                    loss_name="loss_attention_bucket_routing",
                )

                loss_attention_bucket_routing = quark_auxiliary_loss_weight * loss_attention_bucket_routing

                loss = loss + loss_attention_bucket_routing

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        # Update the running average loss for the progress bar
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

    context_lengths.log(phase="Training", global_step=int(tensorboard_logs["global_step"]))
    return running_avg_loss


class GraphEvaluator(Protocol):
    """Score graph predictions from the evaluation pass."""

    def eval(self, input_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Calculate metrics from the labels and predictions.

        Args:
            input_dict: Arrays keyed by `y_true` and `y_pred`.

        Returns:
            Evaluation metrics keyed by metric name.
        """
        ...


@torch.no_grad()
def eval_epoch(
    model: Any,
    device: torch.device,
    loader: DataLoader,
    evaluator: GraphEvaluator,
    global_step: int,
    disable_tqdm: bool = False,
) -> Dict[str, float]:
    """
    Evaluate a graph model over one split.

    Args:
        model: Trained graph model.
        device: Device used for evaluation.
        loader: Batches from the evaluation split.
        evaluator: Metric implementation for the prediction task.
        global_step: Optimizer step associated with the evaluation.
        disable_tqdm: Whether to suppress the progress bar.

    Returns:
        Metrics computed over the split.
    """
    model.eval()
    y_true_tensors: List[torch.Tensor] = []
    y_pred_tensors: List[torch.Tensor] = []
    context_lengths = ContextLengthStats()
    i: int
    batch: Batch

    for i, batch in tqdm(enumerate(loader), desc="Evaluating", disable=disable_tqdm):
        if batch.num_nodes > 1:
            context_lengths.update(batch=batch)

        batch = batch.to(device)

        if batch.num_nodes <= 1:
            logger_qa.warning(f"Skipping evaluation for batch number {i} due to empty batch")
            continue

        pred: torch.Tensor
        pred, _ = model(batch)

        y_true_tensors.append(batch.y.detach().cpu())
        y_pred_tensors.append(torch.argmax(pred, dim=1, keepdim=True).detach().cpu())

    y_true_array: np.ndarray = torch.cat(y_true_tensors, dim=0).numpy()
    y_pred_array: np.ndarray = torch.cat(y_pred_tensors, dim=0).numpy()

    input_dict: Dict[str, np.ndarray] = {
        "y_true": y_true_array,
        "y_pred": y_pred_array,
    }

    context_lengths.log(phase="Evaluation", global_step=global_step)
    return evaluator.eval(input_dict)
