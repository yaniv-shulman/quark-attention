"""City-Networks QuARK attention configuration."""

import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigQuarkAttention,
)

config_file: Path = Path(__file__).resolve()
method = "quark"
reformer_config = copy.deepcopy(base.reformer_config)

config_quark_attention = ConfigQuarkAttention(
    num_bits=12,
    encoder_dropout_prob=0.1,
    attention_bucket_routing_loss_weight=0.00213333312,
    attention_bucket_uniformity_weight=2.25,
    attention_bucket_auto_uniformity=False,
    attention_bucket_target_utilization=0.025,
    attention_bucket_uniformity_controller_interval_steps=10,
    attention_bucket_uniformity_weight_max=100.0,
)

config_bucket_attention = ConfigBucketAttention(
    num_chunks_before=base.num_chunks_before,
    num_chunks_after=base.num_chunks_after,
    config_quark_attention=config_quark_attention,
)

config_attention = ConfigAttention(
    attn_head_size=base.attention_head_size,
    attn_chunk_length=base.attn_chunk_length,
    attn_probs_dropout_prob=base.attention_dropout,
    num_attn_heads=base.num_attention_heads,
    config_bucket_attention=config_bucket_attention,
)

reformer_config.attn_layers = [method] * base.num_hidden_layers
reformer_config.config_attention = config_attention


def __getattr__(name: str) -> Any:
    return getattr(base, name)
