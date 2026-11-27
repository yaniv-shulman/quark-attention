import math
from functools import partial
from typing import List, NamedTuple, Optional, cast

import torch
from torch import nn

from quark_attention.models.transformer.custom_reformer.common_attention import (
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)

# Reference:
#   Krzysztof Choromanski et al. "Rethinking Attention with Performers." ICLR 2021.
#   arXiv: 2009.14794 -- https://arxiv.org/abs/2009.14794
#
# This module implements FAVOR+ / Performer-style random-feature attention as an independent implementation of the
# attention mechanism, not a vendored copy of the reference implementation.


class PerformerSelfAttentionOutput(NamedTuple):
    """
    Output from Performer self-attention.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: Always `None`; Performer is not bucket-based.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor] = None


def _softmax_kernel(
    data: torch.Tensor,
    *,
    projection_matrix: torch.Tensor,
    is_query: bool,
    normalize_data: bool = True,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Compute FAVOR+ positive random features for softmax kernel.

    Args:
        data: Query or key tensor with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
        projection_matrix: Random projection matrix with shape `[num_features, dim_heads]`.
        is_query: Whether `data` contains query vectors. Query and key features use different numerical stabilizers.
        normalize_data: Whether to apply Performer input normalization before projection.
        eps: Positive offset added to random features for numerical stability.

    Returns:
        FP32 positive random features with shape `[batch_size, num_heads, sequence_length, num_features]`.
    """
    with torch.autocast(device_type=data.device.type, enabled=False):
        data = data.float()
        projection_matrix = projection_matrix.float()

        data_normalizer: float = (data.shape[-1] ** -0.25) if normalize_data else 1.0
        ratio: float = projection_matrix.shape[0] ** -0.5

        # [b,h,n,d] x [m,d] -> [b,h,n,m]
        data_dash: torch.Tensor = torch.einsum("...id,md->...im", data_normalizer * data, projection_matrix)

        # -||x||^2 / 2 * (normalizer^2)
        diag_data: torch.Tensor = torch.sum(data * data, dim=-1, keepdim=True)
        diag_data = (diag_data / 2.0) * (data_normalizer**2)

        if is_query:
            # subtract rowwise max for stability
            data_dash = data_dash - diag_data - torch.amax(data_dash, dim=-1, keepdim=True).detach()
        else:
            # subtract global max across (n,m) per (b,h) for stability
            data_dash = data_dash - diag_data - torch.amax(data_dash, dim=(-1, -2), keepdim=True).detach()

        # positive features
        features: torch.Tensor = ratio * (torch.exp(data_dash) + eps)

    # Keep FAVOR+ features in FP32 so the downstream linear-attention reductions
    # do not run in BF16 under autocast.
    return features


def _orthogonal_matrix_chunk(
    cols: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Sample one square orthogonal projection block.

    Args:
        cols: Number of rows and columns in the square block.
        device: Device on which to create the block.

    Returns:
        Tensor with shape `[cols, cols]` whose rows are orthonormal.

    Raises:
        ValueError: If `cols` is not positive.
    """
    if cols <= 0:
        raise ValueError("cols must be positive.")

    unstructured_block: torch.Tensor = torch.randn((cols, cols), device=device)
    # Do QR on the target device; 'reduced' returns (cols, cols)
    q: torch.Tensor
    q, _ = torch.linalg.qr(unstructured_block, mode="reduced")
    return q.t()


def _gaussian_orthogonal_random_matrix(
    nb_rows: int,
    nb_columns: int,
    scaling: int = 0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Build a Gaussian orthogonal random projection matrix.

    Args:
        nb_rows: Number of random feature rows.
        nb_columns: Input feature dimension.
        scaling: Row scaling mode. `0` samples Gaussian row norms; `1` uses fixed `sqrt(nb_columns)` norms.
        device: Device on which to create the matrix.

    Returns:
        Random projection matrix with shape `[nb_rows, nb_columns]`.

    Raises:
        ValueError: If dimensions are not positive or `scaling` is unsupported.
    """
    if nb_rows <= 0 or nb_columns <= 0:
        raise ValueError("nb_rows and nb_columns must be positive.")

    nb_full_blocks: int = nb_rows // nb_columns
    block_list: List[torch.Tensor] = []
    q: torch.Tensor

    for _ in range(nb_full_blocks):
        q = _orthogonal_matrix_chunk(nb_columns, device=device)
        block_list.append(q)

    remaining_rows: int = nb_rows - nb_full_blocks * nb_columns

    if remaining_rows > 0:
        q = _orthogonal_matrix_chunk(nb_columns, device=device)
        block_list.append(q[:remaining_rows])

    final_matrix: torch.Tensor = torch.cat(block_list)
    multiplier: torch.Tensor

    if scaling == 0:
        multiplier = torch.randn((nb_rows, nb_columns), device=device).norm(dim=1)
    elif scaling == 1:
        multiplier = math.sqrt(float(nb_columns)) * torch.ones((nb_rows,), device=device)
    else:
        raise ValueError(f"Invalid scaling {scaling}")

    # scale rows without constructing a big diagonal
    return final_matrix * multiplier.unsqueeze(1)


def linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute FAVOR+ linear attention from random feature queries and keys.

    Args:
        q: Non-negative query features with shape `[batch_size, num_heads, sequence_length, num_features]`.
        k: Non-negative key features with shape `[batch_size, num_heads, sequence_length, num_features]`.
        v: Value vectors with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
        eps: Numerical stability constant for the denominator.

    Returns:
        FP32 attention output with shape `[batch_size, num_heads, sequence_length, dim_heads]`.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = q.float()
        k = k.float()
        v = v.float()

        # K^T V : [b,h,m,e]
        context: torch.Tensor = torch.einsum("...nm,...ne->...me", k, v)

        # denominator: [b,h,n]; add eps for stability
        k_cumsum: torch.Tensor = k.sum(dim=-2)
        denom: torch.Tensor = torch.einsum("...nm,...m->...n", q, k_cumsum)
        d_inv: torch.Tensor = 1.0 / (denom + eps)

        # out = (Q @ (K^T V)) * D_inv
        out: torch.Tensor = torch.einsum("...me,...nm,...n->...ne", context, q, d_inv)
        return out


class FastAttention(nn.Module):
    """
    Random feature projection helper used by Performer attention.
    """

    def __init__(
        self,
        dim_heads: int,
        nb_features: Optional[int] = None,
        ortho_scaling: int = 0,
    ) -> None:
        """
        Initialize random projection features.

        Args:
            dim_heads: Hidden size per attention head.
            nb_features: Number of random features. Defaults to `dim_heads * log(dim_heads)`, clamped to at least one.
            ortho_scaling: Scaling mode passed to `gaussian_orthogonal_random_matrix`.

        Raises:
            ValueError: If `dim_heads` or `nb_features` is not positive.
        """
        super().__init__()

        if dim_heads <= 0:
            raise ValueError("dim_heads must be positive.")

        resolved_nb_features: int = (
            nb_features if nb_features is not None else max(1, int(dim_heads * math.log(dim_heads)))
        )

        if resolved_nb_features <= 0:
            raise ValueError("nb_features must be positive.")

        # The projection starts on the CPU and moves with the registered buffer.
        projection_matrix = _gaussian_orthogonal_random_matrix(
            nb_rows=resolved_nb_features,
            nb_columns=dim_heads,
            scaling=ortho_scaling,
        )
        self.register_buffer("projection_matrix", projection_matrix)

    @property
    def projection_matrix_tensor(self) -> torch.Tensor:
        """
        Returns:
            Projection matrix with shape `[nb_features, dim_heads]`.
        """
        return cast(torch.Tensor, self.projection_matrix)


class PerformerAttention(nn.Module):
    """
    Performer self-attention using FAVOR+ random feature approximation.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        nb_features: Optional[int] = None,
        dropout: float = 0.0,
        qkv_bias: bool = False,
        ortho_scaling: int = 0,
    ) -> None:
        """
        Initialize Performer self-attention.

        Args:
            dim: Input hidden size.
            heads: Number of attention heads.
            dim_head: Hidden size per attention head.
            nb_features: Number of random features used by the FAVOR+ approximation.
            dropout: Dropout probability applied after linear attention.
            qkv_bias: Whether Q/K/V projections include bias terms.
            ortho_scaling: Scaling mode for the orthogonal random projection matrix.

        Raises:
            ValueError: If dimensions are invalid.
        """
        super().__init__()

        if dim <= 0 or heads <= 0 or dim_head <= 0:
            raise ValueError("dim, heads, and dim_head must be positive.")

        inner_dim: int = dim_head * heads
        self.heads: int = heads
        self.dim_head: int = dim_head

        self.fast_attention: FastAttention = FastAttention(
            dim_head, nb_features=nb_features, ortho_scaling=ortho_scaling
        )

        self.to_qkv: nn.Linear = nn.Linear(dim, 3 * inner_dim, bias=qkv_bias)
        self.dropout: nn.Dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
    ) -> PerformerSelfAttentionOutput:
        """
        Apply Performer self-attention.

        Args:
            hidden_states: Input tensor with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean or 0/1 mask with shape `[batch_size, sequence_length]`; truthy entries
                are valid tokens and falsey entries are padding.
            head_mask: Optional multiplicative mask for attention heads.

        Returns:
            Performer attention output. Padded query positions are zeroed when `attention_mask` is provided.
        """
        # Projections + heads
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

        # Random feature map (compute in fast_attention)
        create_kernel = partial(
            _softmax_kernel,
            projection_matrix=self.fast_attention.projection_matrix_tensor,
        )

        q = create_kernel(q, is_query=True)
        k = create_kernel(k, is_query=False)

        # Apply mask after mapping. Also protect denominator and zero-out padded queries.
        out: torch.Tensor

        if mask is not None:
            q = q * mask
            k = k * mask

            out = linear_attention(q, k, v, eps=1e-6)
            out = out * mask  # zero out outputs at padded positions
        else:
            out = linear_attention(q, k, v, eps=1e-6)

        if head_mask is not None:
            reshaped_head_mask: Optional[torch.Tensor] = reshape_head_mask_for_attention(
                head_mask=head_mask,
                target=out,
            )

            assert reshaped_head_mask is not None
            out = out * reshaped_head_mask

        # Merge heads + out proj
        out = self.dropout(out)
        out = merge_hidden_size_dims(x=out, num_attn_heads=self.heads, attn_head_size=self.dim_head)
        out = out.to(dtype=output_dtype)
        return PerformerSelfAttentionOutput(hidden_states=out)
