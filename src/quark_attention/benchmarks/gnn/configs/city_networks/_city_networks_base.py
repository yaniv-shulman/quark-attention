"""Settings for the full-graph City-Networks GraphGPS comparison in the paper."""

from pathlib import Path

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder

experiment_base_name = "city_networks"
experiments_dir: Path | None = None
unique_postfix: str | None = None
num_experiments = 3
num_epochs = 7_000
seed = 52
hidden_size = 128
num_hidden_layers = 16
num_attention_heads = 1
attention_head_size = hidden_size // num_attention_heads
feed_forward_size = 2 * hidden_size
attn_chunk_length = 64
num_chunks_before = 1
num_chunks_after = 1
attention_dropout = 0.0
graphgps_dropout = 0.2
learning_rate = 5e-4
weight_decay = 1e-5
num_warmup_steps = 100
use_bf16_amp = False
disable_tqdm = False
log_to_tensorboard_global = True
tensorboard_log_steps = 0
validation_every_epochs = 100
diagnostic_every_steps = 100
timing_warmup_steps = 1

# The runner sets the sequence length from the loaded full graph.
reformer_config: ConfigCustomReformerEncoder = ConfigCustomReformerEncoder(
    attn_layers=[None] * num_hidden_layers,
    chunk_size_feed_forward=0,
    feed_forward_size=feed_forward_size,
    hidden_act="relu",
    hidden_dropout_prob=attention_dropout,
    hidden_size=hidden_size,
)
