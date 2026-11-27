import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.openabc_d import (
    _openabc_d_base as base,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigLshAttention,
)

config_file = Path(__file__).absolute()

if base.unique_postfix is None:
    raise ValueError("No unique postfix")

num_hashes: int = 1
max_sequence_length: int = 140_000
unique_postfix: str = f"{base.unique_postfix}_lsh"

reformer_config = copy.deepcopy(base.reformer_config)

# Explicit factorization of the Reformer bucket heuristic value inferred in the
# final OpenABC-D n140k runs by `LSHSelfAttention._set_num_buckets`, avoiding
# train/test cold-reload drift.
config_lsh_attention: ConfigLshAttention = ConfigLshAttention(
    num_buckets=[32, 32],
    num_hashes=num_hashes,
)

config_bucket_attention: ConfigBucketAttention = ConfigBucketAttention(
    num_chunks_before=base.num_chunks_before,
    num_chunks_after=base.num_chunks_after,
    config_lsh_attention=config_lsh_attention,
)

config_attention: ConfigAttention = ConfigAttention(
    attn_head_size=base.attention_head_size,
    attn_chunk_length=base.attn_chunk_length,
    attn_probs_dropout_prob=base.dropout_global,
    num_attn_heads=base.num_attention_heads,
    config_bucket_attention=config_bucket_attention,
)

reformer_config.attn_layers = ["lsh"] * base.num_hidden_layers
reformer_config.config_attention = config_attention
reformer_config.max_sequence_length = max_sequence_length


def __getattr__(name: str) -> Any:
    return getattr(base, name)
