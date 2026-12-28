"""City-Networks Performer with 266 random features per head, matching the published benchmarks."""

import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.models.transformer.custom_reformer.config import ConfigAttention

config_file: Path = Path(__file__).resolve()
method = "performer"
reformer_config = copy.deepcopy(base.reformer_config)

config_attention = ConfigAttention(
    attn_head_size=base.attention_head_size,
    attn_chunk_length=base.attn_chunk_length,
    attn_probs_dropout_prob=base.attention_dropout,
    num_attn_heads=base.num_attention_heads,
    performer_num_random_features=266,
)

reformer_config.attn_layers = [method] * base.num_hidden_layers
reformer_config.config_attention = config_attention


def __getattr__(name: str) -> Any:
    return getattr(base, name)
