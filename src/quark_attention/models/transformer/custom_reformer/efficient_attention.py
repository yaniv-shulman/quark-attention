from typing import NamedTuple, Optional

import torch
from torch import nn

from quark_attention.models.transformer.custom_reformer.common_attention import (
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)

# Reference:
#   Zhuoran Shen et al. "Efficient Attention: Attention with Linear Complexities." WACV 2021.
#   arXiv: 1812.01243 -- https://arxiv.org/abs/1812.01243
#
# This module implements the softmax Efficient Attention variant as an independent implementation of the attention
# mechanism, not a vendored copy of the reference implementation.


class EfficientAttentionOutput(NamedTuple):
    """
    Output from softmax Efficient Attention self-attention.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: Always `None`; Efficient Attention is not bucket-based.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor] = None


def softmax_efficient_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute the softmax Efficient Attention approximation.

    Args:
        q: Query tensor with shape `[batch_size, num_heads, sequence_length, dim_head]`.
        k: Key tensor with shape `[batch_size, num_heads, sequence_length, dim_head]`.
        v: Value tensor with shape `[batch_size, num_heads, sequence_length, dim_head]`.
        attention_mask: Optional boolean or 0/1 mask with shape `[batch_size, sequence_length]`; truthy entries
            are valid tokens and falsey entries are padding.

    Returns:
        FP32 attention output with shape `[batch_size, num_heads, sequence_length, dim_head]`.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        k = k.float()
        v = v.float()

        valid_mask: Optional[torch.Tensor] = None

        if attention_mask is not None:
            valid_mask = attention_mask.to(device=q.device, dtype=torch.bool)
            valid_scale: torch.Tensor = valid_mask[:, None, :, None].to(dtype=k.dtype)
            k = k * valid_scale
            v = v * valid_scale

        q_norm: torch.Tensor = torch.softmax(q, dim=-1)

        if valid_mask is not None:
            invalid_key_mask: torch.Tensor = ~valid_mask[:, None, :, None]
            k = k.masked_fill(invalid_key_mask, torch.finfo(k.dtype).min)

        k_norm: torch.Tensor = torch.softmax(k, dim=-2)

        if valid_mask is not None:
            k_norm = k_norm * valid_mask[:, None, :, None].to(dtype=k_norm.dtype)

        context: torch.Tensor = torch.einsum("...nd,...ne->...de", k_norm, v)
        return torch.einsum("...nd,...de->...ne", q_norm, context)


class EfficientAttention(nn.Module):
    """
    Softmax Efficient Attention self-attention.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        """
        Initialize Efficient Attention.

        Args:
            dim: Input hidden size.
            heads: Number of attention heads.
            dim_head: Hidden size per attention head.
            dropout: Dropout probability applied after Efficient Attention.
            qkv_bias: Whether Q/K/V projections include bias terms.

        Raises:
            ValueError: If dimensions are invalid.
        """
        super().__init__()

        if dim <= 0 or heads <= 0 or dim_head <= 0:
            raise ValueError("dim, heads, and dim_head must be positive.")

        inner_dim: int = dim_head * heads
        self.heads: int = heads
        self.dim_head: int = dim_head

        self.to_qkv: nn.Linear = nn.Linear(dim, 3 * inner_dim, bias=qkv_bias)
        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
    ) -> EfficientAttentionOutput:
        """
        Apply softmax Efficient Attention.

        Args:
            hidden_states: Input tensor with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean or 0/1 mask with shape `[batch_size, sequence_length]`; truthy entries
                are valid tokens and falsey entries are padding.
            head_mask: Optional multiplicative mask for attention heads.

        Returns:
            Efficient Attention output. Padded query positions are zeroed when `attention_mask` is provided.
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

        out: torch.Tensor = softmax_efficient_attention(
            q=q,
            k=k,
            v=v,
            attention_mask=attention_mask,
        )

        if attention_mask is not None:
            query_mask: torch.Tensor = attention_mask[:, None, :, None].to(
                device=out.device,
                dtype=out.dtype,
            )
            out = out * query_mask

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
        return EfficientAttentionOutput(hidden_states=out)
