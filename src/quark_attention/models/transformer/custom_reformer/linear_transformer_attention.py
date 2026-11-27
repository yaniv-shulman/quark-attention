from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn

from quark_attention.models.transformer.custom_reformer.common_attention import (
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)

# Reference:
#   Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, Francois Fleuret.
#   "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention." ICML 2020.
#   arXiv: 2006.16236 -- https://arxiv.org/abs/2006.16236
#
# This module implements deterministic ELU+1 Linear Transformer attention as an independent implementation of the
# attention mechanism, not a vendored copy of the reference implementation.


class LinearTransformerSelfAttentionOutput(NamedTuple):
    """
    Output from deterministic Linear Transformer self-attention.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: Always `None`; deterministic linear attention is not bucket-based.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor] = None


def elu_feature_map(x: torch.Tensor) -> torch.Tensor:
    """
    Apply the deterministic Linear Transformer positive feature map.

    Args:
        x: Query or key tensor.

    Returns:
        Positive features computed as `elu(x) + 1`.
    """
    return F.elu(x) + 1.0


def deterministic_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute deterministic ELU+1 linear attention.

    Args:
        q: Positive query features with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
        k: Positive key features with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
        v: Value vectors with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
        eps: Numerical stability constant added to the normalizer.

    Returns:
        FP32 attention output with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        k = k.float()
        v = v.float()

        context: torch.Tensor = torch.einsum("...nd,...ne->...de", k, v)
        k_sum: torch.Tensor = k.sum(dim=-2)
        normalizer: torch.Tensor = torch.einsum("...nd,...d->...n", q, k_sum)

        out: torch.Tensor = torch.einsum(
            "...nd,...de,...n->...ne",
            q,
            context,
            1.0 / (normalizer + eps),
        )

        return out


class LinearTransformerAttention(nn.Module):
    """
    Deterministic Linear Transformer self-attention using the ELU+1 feature map.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        eps: float = 1e-6,
    ) -> None:
        """
        Initialize deterministic linear self-attention.

        Args:
            dim: Input hidden size.
            heads: Number of attention heads.
            dim_head: Hidden size per attention head.
            dropout: Dropout probability applied after linear attention.
            qkv_bias: Whether Q/K/V projections include bias terms.
            eps: Numerical stability constant added to the normalizer.

        Raises:
            ValueError: If dimensions or `eps` are invalid.
        """
        super().__init__()

        if dim <= 0 or heads <= 0 or dim_head <= 0:
            raise ValueError("dim, heads, and dim_head must be positive.")

        if eps <= 0.0:
            raise ValueError("eps must be positive.")

        inner_dim: int = dim_head * heads
        self.heads: int = heads
        self.dim_head: int = dim_head
        self.eps: float = eps

        self.to_qkv: nn.Linear = nn.Linear(dim, 3 * inner_dim, bias=qkv_bias)
        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
    ) -> LinearTransformerSelfAttentionOutput:
        """
        Apply deterministic Linear Transformer self-attention.

        Args:
            hidden_states: Input tensor with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean or 0/1 mask with shape `[batch_size, sequence_length]`; truthy entries
                are valid tokens and falsey entries are padding.
            head_mask: Optional multiplicative mask for attention heads.

        Returns:
            Linear attention output. Padded query positions are zeroed when `attention_mask` is provided.
        """
        qkv: torch.Tensor = self.to_qkv(hidden_states)
        q: torch.Tensor
        k: torch.Tensor
        v: torch.Tensor
        q, k, v = qkv.chunk(3, dim=-1)
        output_dtype: torch.dtype = v.dtype

        q = split_hidden_size_dim(x=q, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        k = split_hidden_size_dim(x=k, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        v = split_hidden_size_dim(x=v, num_attn_heads=self.heads, attn_head_size=self.dim_head)

        mask: Optional[torch.Tensor] = None

        if attention_mask is not None:
            mask = attention_mask[:, None, :, None].type_as(q)
            q = q * mask
            k = k * mask
            v = v * mask

        q = elu_feature_map(q)
        k = elu_feature_map(k)

        if mask is not None:
            q = q * mask
            k = k * mask

        out: torch.Tensor = deterministic_linear_attention(q=q, k=k, v=v, eps=self.eps)

        if mask is not None:
            out = out * mask

        if head_mask is not None:
            reshaped_head_mask: Optional[torch.Tensor] = reshape_head_mask_for_attention(
                head_mask=head_mask,
                target=out,
            )

            assert reshaped_head_mask is not None
            out = out * reshaped_head_mask

        out = self.dropout(out)
        out = merge_hidden_size_dims(x=out, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        out = out.to(dtype=output_dtype)
        return LinearTransformerSelfAttentionOutput(hidden_states=out)
