from datetime import datetime as dt
from datetime import timezone
from pathlib import Path
from typing import Optional

from quark_attention.context.context import dataset_local_root_dir
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)

config_file: Path = Path(__file__).absolute()

task_model_name: str = "openabc_d_regressor"
dataset_name: str = "OpenABC-D-ML-ready"
dataset_version: str = "1.0"
num_experiments: int = 1

dataset_root_dir: Path = dataset_local_root_dir(
    dataset_name=dataset_name.lower(),
    dataset_version=dataset_version,
    derived=False,
).absolute()

target_names: tuple[str, ...] = ("node_count", "delay")
split_mode: str = "design_holdout"
split_seed: int = 52

experiment_base_name: str = f"{task_model_name}_{dataset_version.replace('.', '_').replace('-', '_')}_{split_mode}"

unique_postfix: Optional[str] = str(int(dt.now(timezone.utc).timestamp()))

loss_function_type: str = "mse"
learning_rate: float = 1e-3
weight_decay: float = 1e-5
num_epochs: int = 5

posenc_type: str = "topological"
random_walk_pe_steps: int = 16
laplacian_pe_dim: int = 16
laplacian_pe_max_nodes: int = 5_000

max_graphs: Optional[int] = None
max_graphs_per_design: Optional[int] = None
min_nodes_per_graph: Optional[int] = None
max_nodes_per_graph: Optional[int] = 140_000
graph_metadata_num_workers: int = 4
graph_metadata_batch_size: int = 256

# Dense transformer batching pads graphs in a batch to the largest graph.
# This user-facing budget is therefore applied both to real nodes and to the
# padded dense token count, which is the memory-critical quantity.
max_nodes_per_batch: int = 140_000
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
num_workers: int = 2
dataloader_pin_memory: bool = True
dataloader_persistent_workers: bool = True
dataloader_prefetch_factor: int = 2

log_to_tensorboard_global: bool = True
tensorboard_log_steps: int = 100
validate_every_steps: Optional[int] = 2_000
# Epoch sizes are approximate with jittered dynamic node-budget batching, and
# validation is expensive on OpenABC-D. Keep epoch-end validation only when a
# meaningful number of optimizer steps has elapsed since the previous check.
min_steps_between_validations: Optional[int] = None
min_steps_between_validations_fraction: float = 0.25
disable_tqdm: bool = False
experiments_dir: Optional[Path] = None

reformer_config: ConfigCustomReformerEncoder = ConfigCustomReformerEncoder(
    attn_layers=[None] * num_hidden_layers,
    chunk_size_feed_forward=chunk_size_feed_forward_global,
    feed_forward_size=feed_forward_size,
    hidden_act="gelu",
    hidden_dropout_prob=dropout_global,
    hidden_size=hidden_size_global,
    layer_norm_eps=layer_norm_eps_global,
)
