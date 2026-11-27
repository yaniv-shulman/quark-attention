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
#   Juho Lee et al. "Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks."
#   ICML 2019.
#   arXiv: 1810.00825 -- https://arxiv.org/abs/1810.00825
#
# This module implements ISAB / Set Transformer-style inducing-point attention as an independent implementation of the
# attention mechanism, not a vendored copy of the reference implementation.


class ISABSelfAttentionOutput(NamedTuple):
    """
    Output from ISAB inducing-point self-attention.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: Always `None`; ISAB attention is not bucket-based.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor] = None


class _ProjectedMultiHeadAttention(nn.Module):
    """
    Small cross-attention block used by ISAB's two inducing-point attention stages.
    """

    def __init__(
        self,
        query_dim: int,
        key_value_dim: int,
        heads: int,
        dim_head: int,
        dropout: float,
        qkv_bias: bool,
    ) -> None:
        """
        Initialize projected multi-head cross-attention.

        Args:
            query_dim: Hidden size of the query input.
            key_value_dim: Hidden size of the key/value input.
            heads: Number of attention heads.
            dim_head: Hidden size per attention head.
            dropout: Dropout probability applied by scaled dot-product attention.
            qkv_bias: Whether Q/K/V projections include bias terms.
        """
        super().__init__()
        inner_dim: int = heads * dim_head
        self.heads: int = heads
        self.dim_head: int = dim_head
        self.dropout_p: float = dropout
        self.to_q: nn.Linear = nn.Linear(query_dim, inner_dim, bias=qkv_bias)
        self.to_kv: nn.Linear = nn.Linear(key_value_dim, 2 * inner_dim, bias=qkv_bias)

    @staticmethod
    def _key_padding_attention_mask(
        key_mask: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build an additive mask for padded key positions.

        Args:
            key_mask: Boolean or 0/1 valid-key mask with shape `[batch_size, key_length]`.
            target: Attention query tensor used to match device and dtype.

        Returns:
            Additive SDPA mask with shape `[batch_size, 1, 1, key_length]`.
        """
        valid_key_mask: torch.Tensor = key_mask.to(device=target.device, dtype=torch.bool)

        additive_mask: torch.Tensor = torch.zeros(
            valid_key_mask.shape[0],
            1,
            1,
            valid_key_mask.shape[1],
            device=target.device,
            dtype=target.dtype,
        )

        return additive_mask.masked_fill(~valid_key_mask[:, None, None, :], torch.finfo(target.dtype).min)

    def forward(
        self,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply multi-head attention from `query_states` to `key_value_states`.

        Args:
            query_states: Query tensor with shape `[batch_size, query_length, query_dim]`.
            key_value_states: Key/value source tensor with shape `[batch_size, key_length, key_value_dim]`.
            key_mask: Optional valid-key mask with shape `[batch_size, key_length]`.

        Returns:
            Merged unprojected attention heads with shape `[batch_size, query_length, heads * dim_head]`.
        """
        q: torch.Tensor = self.to_q(query_states)
        kv: torch.Tensor = self.to_kv(key_value_states)
        k: torch.Tensor
        v: torch.Tensor
        k, v = kv.chunk(2, dim=-1)

        q = split_hidden_size_dim(x=q, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        k = split_hidden_size_dim(x=k, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        v = split_hidden_size_dim(x=v, num_attn_heads=self.heads, attn_head_size=self.dim_head)

        attn_mask: Optional[torch.Tensor] = None

        if key_mask is not None:
            key_mask_on_device: torch.Tensor = key_mask.to(device=q.device, dtype=torch.bool)

            key_scale: torch.Tensor = key_mask_on_device[:, None, :, None].type_as(k)
            k = k * key_scale
            v = v * key_scale

            attn_mask = self._key_padding_attention_mask(key_mask=key_mask_on_device, target=q)

        output: torch.Tensor = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )

        return merge_hidden_size_dims(
            x=output,
            num_attn_heads=self.heads,
            attn_head_size=self.dim_head,
        )


class ISABAttention(nn.Module):
    """
    Induced Set Attention Block using learned inducing points.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        num_inducing_points: int = 32,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ) -> None:
        """
        Initialize ISAB self-attention.

        Args:
            dim: Input hidden size.
            heads: Number of attention heads.
            dim_head: Hidden size per attention head.
            num_inducing_points: Number of learned inducing points.
            dropout: Dropout probability applied to attention probabilities.
            qkv_bias: Whether Q/K/V projections include bias terms.

        Raises:
            ValueError: If dimensions or `num_inducing_points` are invalid.
        """
        super().__init__()

        if dim <= 0 or heads <= 0 or dim_head <= 0:
            raise ValueError("dim, heads, and dim_head must be positive.")

        if num_inducing_points <= 0:
            raise ValueError("num_inducing_points must be positive.")

        inner_dim: int = dim_head * heads
        self.heads: int = heads
        self.dim_head: int = dim_head
        self.num_inducing_points: int = num_inducing_points

        self.inducing_points: nn.Parameter = nn.Parameter(torch.empty(num_inducing_points, dim))

        nn.init.normal_(self.inducing_points, mean=0.0, std=0.02)

        self.inducing_attention: _ProjectedMultiHeadAttention = _ProjectedMultiHeadAttention(
            query_dim=dim,
            key_value_dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )

        self.node_attention: _ProjectedMultiHeadAttention = _ProjectedMultiHeadAttention(
            query_dim=dim,
            key_value_dim=inner_dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
    ) -> ISABSelfAttentionOutput:
        """
        Apply ISAB inducing-point self-attention.

        Args:
            hidden_states: Input tensor with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean or 0/1 mask with shape `[batch_size, sequence_length]`; truthy entries
                are valid tokens and falsey entries are padding.
            head_mask: Optional multiplicative mask for attention heads.

        Returns:
            ISAB attention output. Padded query positions are zeroed when `attention_mask` is provided.
        """
        batch_size: int = hidden_states.shape[0]

        inducing_queries: torch.Tensor = self.inducing_points.unsqueeze(0).expand(
            batch_size,
            -1,
            -1,
        )

        induced_states: torch.Tensor = self.inducing_attention(
            query_states=inducing_queries,
            key_value_states=hidden_states,
            key_mask=attention_mask,
        )

        out: torch.Tensor = self.node_attention(
            query_states=hidden_states,
            key_value_states=induced_states,
        )

        output_dtype: torch.dtype = out.dtype

        out = split_hidden_size_dim(
            x=out,
            num_attn_heads=self.heads,
            attn_head_size=self.dim_head,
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

        out = merge_hidden_size_dims(
            x=out,
            num_attn_heads=self.heads,
            attn_head_size=self.dim_head,
        )

        out = out.to(dtype=output_dtype)
        return ISABSelfAttentionOutput(hidden_states=out)
