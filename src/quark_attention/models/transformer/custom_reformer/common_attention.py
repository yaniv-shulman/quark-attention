from typing import Any, List, Optional, Tuple

import torch
from torch.autograd.function import Function


def reshape_head_mask_for_attention(head_mask: Optional[torch.Tensor], target: torch.Tensor) -> Optional[torch.Tensor]:
    """
    Reshape a head mask so its head dimension aligns with an attention tensor.

    Args:
        head_mask: Optional multiplicative attention-head mask.
        target: Tensor whose second dimension is the attention-head dimension.

    Returns:
        A head mask broadcastable to `target`, or `None`.
    """
    if head_mask is None:
        return None

    if head_mask.ndim == 1:
        return head_mask.view(1, -1, *([1] * (target.ndim - 2)))

    if head_mask.ndim == target.ndim:
        return head_mask

    if target.ndim == 5 and head_mask.ndim == 4:
        return head_mask.unsqueeze(2)

    if target.ndim == 6 and head_mask.ndim == 5:
        return head_mask.unsqueeze(2)

    if target.ndim == 4 and head_mask.ndim == 5 and head_mask.shape[2] == 1:
        return head_mask.squeeze(2)

    if target.ndim == 5 and head_mask.ndim == 6 and head_mask.shape[2] == 1:
        return head_mask.squeeze(2)

    return head_mask


def _stable_argsort(vector: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Sort tensor indices stably along one dimension.

    Args:
        vector: Tensor to sort.
        dim: Dimension along which to sort.

    Returns:
        Indices that sort `vector` along `dim`, preserving original order for equal values.
    """
    normalized_dim: int = dim % vector.ndim
    return torch.argsort(vector, dim=normalized_dim, stable=True)


def split_hidden_size_dim(
    x: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
) -> torch.Tensor:
    """
    Split the hidden-size dimension into attention heads.

    Args:
        x: Tensor with hidden size in its last dimension.
        num_attn_heads: Number of attention heads.
        attn_head_size: Hidden size per attention head.

    Returns:
        Tensor with shape `[batch_size, num_attn_heads, sequence_length, attn_head_size]`.
    """
    new_x_shape: torch.Size = x.size()[:-1] + (
        num_attn_heads,
        attn_head_size,
    )

    x = x.view(*new_x_shape)
    return x.transpose(2, 1)


def merge_hidden_size_dims(
    x: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
) -> torch.Tensor:
    """
    Merge attention-head dimensions back into hidden size.

    Args:
        x: Tensor with shape `[batch_size, num_attn_heads, sequence_length, attn_head_size]`.
        num_attn_heads: Number of attention heads.
        attn_head_size: Hidden size per attention head.

    Returns:
        Tensor with shape `[batch_size, sequence_length, hidden_size]`.
    """
    x = x.permute(0, 2, 1, 3)
    return torch.reshape(x, (x.size()[0], -1, num_attn_heads * attn_head_size))


def get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
    buckets: torch.Tensor,
    stable_sort: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute bucket-sort indices and inverse indices for restoring sequence order.

    Args:
        buckets: Bucket IDs with sequence positions in the last dimension.
        stable_sort: Whether to preserve original order for equal bucket IDs.

    Returns:
        A tuple `(sorted_bucket_idx, undo_sorted_bucket_idx)`. `sorted_bucket_idx`
        gathers tensors from original sequence order into sorted order, and
        `undo_sorted_bucket_idx` gathers sorted tensors back to original order.
    """
    sorted_bucket_idx: torch.Tensor
    undo_sorted_bucket_idx: torch.Tensor

    with torch.no_grad():
        if stable_sort:
            sorted_bucket_idx = _stable_argsort(buckets, dim=-1)
        else:
            sorted_bucket_idx = torch.argsort(buckets, dim=-1)

        indices: torch.Tensor = (
            torch.arange(sorted_bucket_idx.shape[-1], device=buckets.device)
            .view(1, 1, -1)
            .expand(sorted_bucket_idx.shape)
        )

        undo_sorted_bucket_idx = sorted_bucket_idx.new(*sorted_bucket_idx.size())
        undo_sorted_bucket_idx.scatter_(-1, sorted_bucket_idx, indices)

    return sorted_bucket_idx, undo_sorted_bucket_idx


class EfficientChunkedAttentionMixin:
    """
    Shared chunking utilities for efficient sorted/chunked attention implementations.

    LSH and QuARK attention both sort, chunk, gather, and restore per-head tensors. This mixin keeps those chunked
    attention mechanics in one place. Generic attention-head split/merge helpers live as module functions above so
    non-chunked attention implementations can use them without inheriting this mixin.
    """

    def _look_adjacent(
        self,
        vectors: torch.Tensor,
        num_chunks_before: int,
        num_chunks_after: int,
    ) -> torch.Tensor:
        """
        Concatenate neighboring chunks around every chunk.

        Args:
            vectors: Tensor with shape `[batch_size, num_attention_heads, num_chunks, chunk_length, ...]`.
            num_chunks_before: Number of previous chunks to include.
            num_chunks_after: Number of following chunks to include.

        Returns:
            Tensor with neighboring chunks concatenated along the chunk-length dimension.
        """
        if num_chunks_before == 0 and num_chunks_after == 0:
            return vectors

        slices: List[torch.Tensor] = []
        i: int

        for i in range(-num_chunks_before, num_chunks_after + 1):
            slices.append(torch.roll(vectors, shifts=-i, dims=2))

        return torch.cat(slices, dim=3)

    def _split_seq_length_dim_to(
        self,
        vectors: torch.Tensor,
        dim_factor_1: int,
        dim_factor_2: int,
        num_attn_heads: int,
        attn_head_size: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Split the sequence dimension into two factors.

        Args:
            vectors: Rank-3 index tensor or rank-4 per-head vectors.
            dim_factor_1: First sequence factor, or `-1` for inferred size.
            dim_factor_2: Second sequence factor.
            num_attn_heads: Number of attention heads.
            attn_head_size: Required final feature size for rank-4 tensors.

        Returns:
            Reshaped tensor with sequence length split into two dimensions.

        Raises:
            ValueError: If `vectors` has a rank other than 3 or 4, or if rank-4 input omits `attn_head_size`.
        """
        batch_size: int = vectors.shape[0]

        split_dim_shape: Tuple[int, int, int, int] = (
            batch_size,
            num_attn_heads,
            dim_factor_1,
            dim_factor_2,
        )

        if len(vectors.shape) == 4:
            if attn_head_size is None:
                raise ValueError("attn_head_size is required for rank-4 vectors.")

            return torch.reshape(vectors, split_dim_shape + (attn_head_size,))
        elif len(vectors.shape) == 3:
            return torch.reshape(vectors, split_dim_shape)
        else:
            raise ValueError(f"Input vector rank should be one of [3, 4], but is: {len(vectors.shape)}")

    def _get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        self, buckets: torch.Tensor, stable_sort: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute bucket-sort indices and inverse indices for restoring sequence order.

        Args:
            buckets: Bucket IDs with sequence positions in the last dimension.
            stable_sort: Whether to preserve original order for equal bucket IDs.

        Returns:
            A tuple of `(sorted_bucket_idx, undo_sorted_bucket_idx)`.
        """
        return get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
            buckets=buckets,
            stable_sort=stable_sort,
        )

    def _gather_by_expansion(
        self,
        vectors: torch.Tensor,
        idxs: torch.Tensor,
        attn_head_size: int,
    ) -> torch.Tensor:
        """
        Gather vectors along the sequence dimension after expanding indices.

        Args:
            vectors: Tensor with shape `[batch_size, num_heads, sequence_length, attn_head_size]`.
            idxs: Gather indices with shape `[batch_size, num_heads, output_length]`.
            attn_head_size: Size of the final vector dimension.

        Returns:
            Gathered tensor with shape `[batch_size, num_heads, output_length, attn_head_size]`.
        """
        expanded_idxs: torch.Tensor = idxs.unsqueeze(-1).expand(-1, -1, -1, attn_head_size)

        return torch.gather(vectors, 2, expanded_idxs)


class ReverseSort(Function):
    """
    Restore sorted attention outputs to original sequence order. The custom backward applies the corresponding forward
    sort to gradients, which is needed by the reversible Reformer path.
    """

    @staticmethod
    def forward(
        ctx: Any,
        out_vectors: torch.Tensor,
        logits: torch.Tensor,
        sorted_bucket_idx: torch.Tensor,
        undo_sorted_bucket_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Restore vectors and logits from sorted order to original order.

        Args:
            ctx: PyTorch autograd context.
            out_vectors: Sorted vectors.
            logits: Sorted logits.
            sorted_bucket_idx: Indices used to sort the sequence.
            undo_sorted_bucket_idx: Inverse indices that restore original order.

        Returns:
            Restored vectors and logits.
        """
        # save sorted_bucket_idx for backprop
        with torch.no_grad():
            ctx.sorted_bucket_idx = sorted_bucket_idx

            # undo sort to have correct order for next layer
            expanded_undo_sort_indices: torch.Tensor = undo_sorted_bucket_idx.unsqueeze(-1).expand(out_vectors.shape)

            out_vectors = torch.gather(out_vectors, 2, expanded_undo_sort_indices)
            logits = torch.gather(logits, 2, undo_sorted_bucket_idx)

        return out_vectors, logits

    @staticmethod
    def backward(
        ctx: Any,
        grad_out_vectors: torch.Tensor,
        grad_logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        """
        Sort gradients back to the order used by the forward sorted tensors.

        Args:
            ctx: PyTorch autograd context populated by `forward`.
            grad_out_vectors: Gradient for restored vectors.
            grad_logits: Gradient for restored logits.

        Returns:
            Gradients for `out_vectors` and `logits`, followed by `None` for the non-differentiable index arguments.
        """
        # get parameters saved in ctx
        sorted_bucket_idx: torch.Tensor = ctx.sorted_bucket_idx

        expanded_sort_indices: torch.Tensor = sorted_bucket_idx.unsqueeze(-1).expand(grad_out_vectors.shape)

        # reverse sort of forward
        grad_out_vectors = torch.gather(grad_out_vectors, 2, expanded_sort_indices)
        grad_logits = torch.gather(grad_logits, 2, sorted_bucket_idx)

        # return grad and `None` fillers for last 2 forward args
        return grad_out_vectors, grad_logits, None, None


class ReverseSortVectors(Function):
    """
    Restore sorted attention output vectors to original sequence order without carrying logits.
    """

    @staticmethod
    def forward(
        ctx: Any,
        out_vectors: torch.Tensor,
        sorted_bucket_idx: torch.Tensor,
        undo_sorted_bucket_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Restore vectors from sorted order to original order.

        Args:
            ctx: PyTorch autograd context.
            out_vectors: Sorted vectors.
            sorted_bucket_idx: Indices used to sort the sequence.
            undo_sorted_bucket_idx: Inverse indices that restore original order.

        Returns:
            Restored vectors.
        """
        with torch.no_grad():
            ctx.sorted_bucket_idx = sorted_bucket_idx
            expanded_undo_sort_indices: torch.Tensor = undo_sorted_bucket_idx.unsqueeze(-1).expand(out_vectors.shape)
            out_vectors = torch.gather(out_vectors, 2, expanded_undo_sort_indices)

        return out_vectors

    @staticmethod
    def backward(
        ctx: Any,
        grad_out_vectors: torch.Tensor,
    ) -> Tuple[torch.Tensor, None, None]:
        """
        Sort gradients back to the order used by the forward sorted vectors.

        Args:
            ctx: PyTorch autograd context populated by `forward`.
            grad_out_vectors: Gradient for restored vectors.

        Returns:
            Gradient for `out_vectors`, followed by `None` for the non-differentiable index arguments.
        """
        sorted_bucket_idx: torch.Tensor = ctx.sorted_bucket_idx

        expanded_sort_indices: torch.Tensor = sorted_bucket_idx.unsqueeze(-1).expand(grad_out_vectors.shape)

        grad_out_vectors = torch.gather(
            grad_out_vectors,
            2,
            expanded_sort_indices,
        )

        return grad_out_vectors, None, None
