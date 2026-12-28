"""Configuration for the reversible Reformer encoder."""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Optional

import torch

from quark_attention.models.attention.config import (
    MAX_QUARK_NUM_BITS,
    ConfigAttention,
    ConfigBucketAttention,
    ConfigLshAttention,
    ConfigQuarkAttention,
    _validate_dropout,
    _validate_nonnegative_int,
    _validate_positive_int,
)

__all__ = [
    "MAX_QUARK_NUM_BITS",
    "ConfigAttention",
    "ConfigBucketAttention",
    "ConfigCustomReformerEncoder",
    "ConfigLshAttention",
    "ConfigQuarkAttention",
]


@dataclasses.dataclass
class ConfigCustomReformerEncoder:
    """
    Top-level configuration for `CustomReformerEncoder`.

    Args:
        attn_layers: Attention layer type per encoder layer. Supported values are `"lsh"`, `"quark"`, `"performer"`,
            `"linear_transformer"`, `"isab"`, and `"efficient_attention"`.
        chunk_size_feed_forward: Optional sequence chunk length for the residual feed-forward block. Set to `None` or
            `0` to apply the feed-forward block in one call. Positive values trade speed for lower peak activation
            memory by applying the feed-forward block to multiple chunks along the sequence dimension. Defaults to
            `None`.
        feed_forward_size: Hidden size of the residual feed-forward block.
        hidden_act: Activation used in the residual feed-forward block. String values are looked up in Hugging
            Face `ACT2FN`.
        hidden_dropout_prob: Dropout probability for feed-forward and output projections.
        hidden_size: Encoder hidden size.
        layer_norm_eps: Epsilon used by layer normalization.
        max_sequence_length: Maximum sequence length used by LSH when deriving a default bucket count.
        config_attention: Attention configuration. Required when constructing a full `CustomReformerEncoder`.
        is_decoder: Whether LSH attention applies a causal mask in addition to the supplied attention mask.
    """

    attn_layers: Sequence[Optional[str]] = (
        None,
        None,
        None,
        None,
    )  # Overridden by the specific config

    chunk_size_feed_forward: Optional[int] = None
    feed_forward_size: int = 256  # typically 4 x hidden_size
    hidden_act: str | Callable[[torch.Tensor], torch.Tensor] = "relu"
    hidden_dropout_prob: float = 0.05
    hidden_size: int = 64
    layer_norm_eps: float = 1e-12
    max_sequence_length: int = 4096
    config_attention: Optional[ConfigAttention] = None
    is_decoder: bool = False

    def __post_init__(self) -> None:
        """Validate encoder-level dimensions and dropout settings."""
        if self.chunk_size_feed_forward is not None:
            _validate_nonnegative_int("chunk_size_feed_forward", self.chunk_size_feed_forward)

        _validate_positive_int("feed_forward_size", self.feed_forward_size)
        _validate_positive_int("hidden_size", self.hidden_size)
        _validate_positive_int("max_sequence_length", self.max_sequence_length)
        _validate_dropout("hidden_dropout_prob", self.hidden_dropout_prob)

        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive.")

    @property
    def num_hidden_layers(self) -> int:
        """
        Number of encoder layers implied by `attn_layers`.
        """
        return len(self.attn_layers)
