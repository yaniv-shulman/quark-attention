"""Configure the deterministic ELU+1 linear attention baseline."""

import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import (
    _malnet_tiny_base as base,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigCustomReformerEncoder,
)

config_file: Path = Path(__file__).absolute()

if base.unique_postfix is None:
    raise ValueError("No unique postfix")

unique_postfix: str = f"{base.unique_postfix}_linear_transformer"

reformer_config: ConfigCustomReformerEncoder = copy.deepcopy(base.reformer_config)

config_attention: ConfigAttention = ConfigAttention(
    attn_head_size=base.attention_head_size,
    attn_chunk_length=base.attn_chunk_length,
    attn_probs_dropout_prob=base.dropout_global,
    num_attn_heads=base.num_attention_heads,
    config_bucket_attention=None,
)

reformer_config.attn_layers = ["linear_transformer"] * base.num_hidden_layers
reformer_config.config_attention = config_attention


def __getattr__(name: str) -> Any:
    return getattr(base, name)
