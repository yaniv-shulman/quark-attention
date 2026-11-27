"""Configure the QuARK execution ablation with projected bucket summaries."""

import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import (
    _malnet_tiny_base as base,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigQuarkAttention,
)

config_file: Path = Path(__file__).absolute()

if base.unique_postfix is None:
    raise ValueError("No unique postfix")

unique_postfix: str = f"{base.unique_postfix}_quark_bucket_summary_projected"

num_bits: int = 5
reformer_config: ConfigCustomReformerEncoder = copy.deepcopy(base.reformer_config)

config_quark_attention: ConfigQuarkAttention = ConfigQuarkAttention(
    attention_bucket_routing_loss_weight=0.10,
    num_bits=num_bits,
    encoder_dropout_prob=0.1,
    quark_attention_backend="sorted_chunk_plus_bucket_summary_projected",
    attention_bucket_auto_uniformity=True,
    attention_bucket_uniformity_weight=0.4,
    attention_bucket_uniformity_controller_interval_steps=50,
    attention_bucket_target_utilization=0.05,
    attention_bucket_uniformity_weight_max=10.0,
)

config_bucket_attention: ConfigBucketAttention = ConfigBucketAttention(
    num_chunks_before=base.num_chunks_before,
    num_chunks_after=base.num_chunks_after,
    config_quark_attention=config_quark_attention,
)

config_attention: ConfigAttention = ConfigAttention(
    attn_head_size=base.attention_head_size,
    attn_chunk_length=base.attn_chunk_length,
    attn_probs_dropout_prob=base.dropout_global,
    num_attn_heads=base.num_attention_heads,
    config_bucket_attention=config_bucket_attention,
)

reformer_config.attn_layers = ["quark"] * base.num_hidden_layers
reformer_config.config_attention = config_attention


def __getattr__(name: str) -> Any:
    return getattr(base, name)
