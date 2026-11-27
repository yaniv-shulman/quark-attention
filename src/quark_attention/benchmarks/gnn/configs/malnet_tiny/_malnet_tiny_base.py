"""Shared data, model, and training settings for the MalNetTiny paper protocol."""

from datetime import datetime as dt
from datetime import timezone
from pathlib import Path
from typing import Optional

from quark_attention.context.context import dataset_local_root_dir
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)

config_file: Path = Path(__file__).absolute()

task_model_name: str = "malnet_tiny_classifier"
dataset_name: str = "MalNetTiny"
dataset_version: str = "1.0"
num_experiments: int = 1

dataset_root_dir: Path = dataset_local_root_dir(
    dataset_name="malnet-tiny",
    dataset_version=dataset_version,
    derived=True,
).absolute()

experiment_base_name: str = f"{task_model_name}_{dataset_version.replace('.', '_').replace('-', '_')}"

unique_postfix: Optional[str] = str(int(dt.now(timezone.utc).timestamp()))

loss_function_type: str = "cross_entropy"
learning_rate: float = 3e-4
weight_decay: float = 1e-5
num_epochs: int = 100

posenc_type: str = "random_walk"
random_walk_pe_steps: int = 16
append_posenc_to_x: bool = True

max_graphs: Optional[int] = None
min_nodes_per_graph: Optional[int] = None
max_nodes_per_graph: Optional[int] = None

max_nodes_per_batch: int = 45_000
sort_batches_by_num_nodes: bool = True
sort_batches_descending: bool = True
shuffle_sorted_train_batches: bool = True
sort_num_nodes_jitter_std: float = 50.0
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
num_workers: int = 0

log_to_tensorboard_global: bool = True
tensorboard_log_steps: int = 20
disable_tqdm: bool = False
experiments_dir: Path | None = None

reformer_config: ConfigCustomReformerEncoder = ConfigCustomReformerEncoder(
    attn_layers=[None] * num_hidden_layers,
    chunk_size_feed_forward=chunk_size_feed_forward_global,
    feed_forward_size=feed_forward_size,
    hidden_act="gelu",
    hidden_dropout_prob=dropout_global,
    hidden_size=hidden_size_global,
    layer_norm_eps=layer_norm_eps_global,
)
