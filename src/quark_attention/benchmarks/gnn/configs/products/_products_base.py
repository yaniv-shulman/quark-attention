from datetime import datetime as dt
from datetime import timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from quark_attention.context.context import dataset_local_root_dir
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)


def calculate_expected_nodes(
    batch_size_: int,
    num_neighbors_: Sequence[int],
    deduplication_scaler: float,
) -> Tuple[int, int]:
    """
    Calculate node-count bounds for sampled OGBN-Products subgraphs.

    Args:
        batch_size_: Number of seed nodes per sampled batch.
        num_neighbors_: Neighbor fanout for each sampled hop.
        deduplication_scaler: Multiplicative estimate for neighborhood overlap.
            Must be between 0 and 1.

    Returns:
        Tuple `(upper_bound, expected_nodes)`, where `upper_bound` assumes no
        duplicate sampled nodes and `expected_nodes` applies
        `deduplication_scaler`.

    Raises:
        ValueError: If batch size, fanout, or deduplication settings are invalid.
    """
    if batch_size_ <= 0:
        raise ValueError("batch_size_ must be positive.")

    if not 0.0 <= deduplication_scaler <= 1.0:
        raise ValueError("deduplication_scaler must be between 0 and 1.")

    for fanout in num_neighbors_:
        if fanout < 0:
            raise ValueError("num_neighbors_ entries must be nonnegative.")

    nodes_per_level: List[int] = [batch_size_]
    nodes_at_prev_level: int = batch_size_

    k: int

    for k in num_neighbors_:
        nodes_at_current_level: int = nodes_at_prev_level * k
        nodes_per_level.append(nodes_at_current_level)
        nodes_at_prev_level = nodes_at_current_level

    total_nodes_upper_bound: int = sum(nodes_per_level)
    expected_nodes: int = int(deduplication_scaler * total_nodes_upper_bound)
    return total_nodes_upper_bound, expected_nodes


# Path to the current file (will be inherited by specific configs)
config_file: Path = Path(__file__).absolute()

# Basic Experiment Setup
task_model_name: str = "ogbn_products_classifier"  # Name of the model
dataset_name: str = "ogbn-products"
dataset_version: str = "1.0"
num_experiments: int = 1

dataset_root_dir: Path = dataset_local_root_dir(
    dataset_name=dataset_name,
    dataset_version=dataset_version,
    derived=False,
).absolute()

experiment_base_name: str = (
    f"{task_model_name}_{dataset_version.replace('.', '_').replace('-', '_')}"  # Name of the experiment
)

unique_postfix: Optional[str] = str(int(dt.now(timezone.utc).timestamp()))

learning_rate: float = 1e-3
weight_decay: float = 1e-5
num_epochs: int = 13

hidden_size_global: int = 128
attention_head_size: int = 64
num_hidden_layers: int = 8
num_attention_heads: int = 8
feed_forward_size: int = 4 * hidden_size_global
attn_chunk_length: int = 64
num_chunks_before: int = 1
num_chunks_after: int = 1

chunk_size_feed_forward_global: int = 0
layer_norm_eps_global: float = 1e-12
dropout_global: float = 0.0
grad_clip_norm: float = 5.0
warmup_steps_fraction: float = 0.01
use_bf16_amp: bool = False
seed: int = 52
num_workers: int = 2
dataloader_pin_memory: bool = True
dataloader_persistent_workers: bool = True
dataloader_prefetch_factor: int = 2
log_to_tensorboard_global: bool = True
tensorboard_log_steps: int = 1000
validate_every_steps: Optional[int] = None
min_steps_between_validations: Optional[int] = None
min_steps_between_validations_fraction: float = 0.25
disable_tqdm: bool = False
experiments_dir: Optional[Path] = None

batch_size: int = 32  # Number of seed nodes per batch
inference_batch_size: int = 32  # Batch size for validation/testing
num_neighbors: List[int] = [25, 25, 20]  # Number of neighbors to sample for each layer
total_nodes_upper_bound: int
num_expected_nodes: int

total_nodes_upper_bound, num_expected_nodes = calculate_expected_nodes(
    batch_size_=batch_size, num_neighbors_=num_neighbors, deduplication_scaler=0.4
)

# Base Model Hyperparameters
# This ReformerConfig object will be imported and modified by specific configs.
reformer_config: ConfigCustomReformerEncoder = ConfigCustomReformerEncoder(
    attn_layers=[None] * num_hidden_layers,
    chunk_size_feed_forward=chunk_size_feed_forward_global,
    feed_forward_size=feed_forward_size,
    hidden_act="gelu",
    hidden_dropout_prob=dropout_global,
    hidden_size=hidden_size_global,
    layer_norm_eps=layer_norm_eps_global,
    max_sequence_length=total_nodes_upper_bound,
)
