import pytest
import torch

from quark_attention.models.transformer.custom_reformer.common_attention import (
    EfficientChunkedAttentionMixin,
    ReverseSort,
    ReverseSortVectors,
    _stable_argsort,
    get_sorted_bucket_idx_and_undo_sorted_bucket_idx,
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)


class _AttentionMixinProbe(EfficientChunkedAttentionMixin):
    """Concrete probe for testing mixin helper methods."""


def test_reshape_head_mask_for_attention_returns_none_for_missing_mask() -> None:
    target = torch.randn(2, 3, 4, 5)

    reshaped = reshape_head_mask_for_attention(head_mask=None, target=target)

    assert reshaped is None


def test_reshape_head_mask_for_attention_broadcasts_one_dimensional_mask() -> None:
    head_mask = torch.tensor([1.0, 0.0, 0.5])
    target = torch.randn(2, 3, 4, 5)

    reshaped = reshape_head_mask_for_attention(head_mask=head_mask, target=target)

    assert reshaped is not None
    assert reshaped.shape == (1, 3, 1, 1)
    assert torch.equal(reshaped[:, :, 0, 0], head_mask.view(1, 3))


def test_reshape_head_mask_for_attention_inserts_chunk_axis_for_rank_four_mask() -> None:
    head_mask = torch.randn(2, 3, 4, 5)
    target = torch.randn(2, 3, 6, 4, 5)

    reshaped = reshape_head_mask_for_attention(head_mask=head_mask, target=target)

    assert reshaped is not None
    assert reshaped.shape == (2, 3, 1, 4, 5)
    assert torch.equal(reshaped[:, :, 0], head_mask)


def test_reshape_head_mask_for_attention_inserts_chunk_axis_for_rank_five_mask() -> None:
    head_mask = torch.randn(2, 3, 4, 5, 6)
    target = torch.randn(2, 3, 7, 4, 5, 6)

    reshaped = reshape_head_mask_for_attention(head_mask=head_mask, target=target)

    assert reshaped is not None
    assert reshaped.shape == (2, 3, 1, 4, 5, 6)
    assert torch.equal(reshaped[:, :, 0], head_mask)


def test_reshape_head_mask_for_attention_removes_singleton_chunk_axis() -> None:
    head_mask = torch.randn(2, 3, 1, 4, 5)
    target = torch.randn(2, 3, 4, 5)

    reshaped = reshape_head_mask_for_attention(head_mask=head_mask, target=target)

    assert reshaped is not None
    assert reshaped.shape == target.shape
    assert torch.equal(reshaped, head_mask.squeeze(2))


def test_reshape_head_mask_for_attention_keeps_already_matching_mask() -> None:
    head_mask = torch.randn(2, 3, 4, 5)
    target = torch.randn(2, 3, 4, 5)

    reshaped = reshape_head_mask_for_attention(head_mask=head_mask, target=target)

    assert reshaped is head_mask


def test_stable_argsort_preserves_tie_order() -> None:
    values = torch.tensor([[[2.0, 1.0, 1.0, 2.0, 1.0]]])

    sorted_indices = _stable_argsort(values, dim=-1)

    expected = torch.tensor([[[1, 2, 4, 0, 3]]])
    assert torch.equal(sorted_indices, expected)


def test_stable_argsort_sorts_close_fractional_values_correctly() -> None:
    values = torch.tensor([[[1.0, 0.99, 0.98, 0.97]]])

    sorted_indices = _stable_argsort(values, dim=-1)

    assert torch.equal(sorted_indices, torch.tensor([[[3, 2, 1, 0]]]))


def test_stable_argsort_preserves_integer_bucket_tie_order() -> None:
    values = torch.tensor([[[3, 1, 3, 2, 1, 2, 3]]])

    sorted_indices = _stable_argsort(values, dim=-1)

    assert torch.equal(sorted_indices, torch.tensor([[[1, 4, 3, 5, 0, 2, 6]]]))


def test_stable_argsort_handles_large_integer_buckets() -> None:
    values = torch.tensor([[[2**62, 2**61, 2**62, 0]]])

    sorted_indices = _stable_argsort(values, dim=-1)

    assert torch.equal(sorted_indices, torch.tensor([[[3, 1, 0, 2]]]))


def test_look_adjacent_concatenates_wrapped_neighbor_chunks() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.arange(6).view(1, 1, 3, 2)

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=1,
        num_chunks_after=1,
    )

    expected = torch.tensor([[[[4, 5, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 0, 1]]]])
    assert torch.equal(adjacent, expected)


def test_look_adjacent_wraps_radius_larger_than_number_of_chunks() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.arange(4).view(1, 1, 2, 2)

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=3,
        num_chunks_after=3,
    )

    expected = torch.tensor(
        [
            [
                [
                    [2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
                    [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
                ]
            ]
        ]
    )
    assert torch.equal(adjacent, expected)


def test_look_adjacent_wraps_large_previous_radius() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.arange(4).view(1, 1, 2, 2)

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=3,
        num_chunks_after=0,
    )

    expected = torch.tensor([[[[2, 3, 0, 1, 2, 3, 0, 1], [0, 1, 2, 3, 0, 1, 2, 3]]]])
    assert torch.equal(adjacent, expected)


def test_look_adjacent_wraps_large_following_radius() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.arange(4).view(1, 1, 2, 2)

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=0,
        num_chunks_after=3,
    )

    expected = torch.tensor([[[[0, 1, 2, 3, 0, 1, 2, 3], [2, 3, 0, 1, 2, 3, 0, 1]]]])
    assert torch.equal(adjacent, expected)


def test_look_adjacent_single_chunk_repeats_for_large_radius() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.tensor([[[[7, 8]]]])

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=2,
        num_chunks_after=3,
    )

    expected = torch.tensor([[[[7, 8, 7, 8, 7, 8, 7, 8, 7, 8, 7, 8]]]])
    assert torch.equal(adjacent, expected)


def test_look_adjacent_returns_input_when_no_neighbors_requested() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.randn(2, 3, 4, 5)

    adjacent = helper._look_adjacent(
        vectors=vectors,
        num_chunks_before=0,
        num_chunks_after=0,
    )

    assert adjacent is vectors


def test_split_and_merge_hidden_size_dimensions_round_trip() -> None:
    hidden_states = torch.arange(2 * 3 * 8).view(2, 3, 8)

    split = split_hidden_size_dim(
        hidden_states,
        num_attn_heads=2,
        attn_head_size=4,
    )
    merged = merge_hidden_size_dims(
        split,
        num_attn_heads=2,
        attn_head_size=4,
    )

    assert split.shape == (2, 2, 3, 4)
    assert torch.equal(merged, hidden_states)


def test_split_seq_length_dim_handles_rank_three_indices() -> None:
    helper = _AttentionMixinProbe()
    indices = torch.arange(2 * 2 * 6).view(2, 2, 6)

    split = helper._split_seq_length_dim_to(
        indices,
        dim_factor_1=-1,
        dim_factor_2=3,
        num_attn_heads=2,
    )

    assert split.shape == (2, 2, 2, 3)
    assert torch.equal(split.flatten(start_dim=2), indices)


def test_split_seq_length_dim_handles_rank_four_vectors() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.arange(2 * 2 * 6 * 3).view(2, 2, 6, 3)

    split = helper._split_seq_length_dim_to(
        vectors,
        dim_factor_1=-1,
        dim_factor_2=3,
        num_attn_heads=2,
        attn_head_size=3,
    )

    assert split.shape == (2, 2, 2, 3, 3)
    assert torch.equal(split.flatten(start_dim=2, end_dim=3), vectors)


def test_split_seq_length_dim_requires_head_size_for_rank_four_vectors() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.randn(2, 2, 6, 3)

    with pytest.raises(ValueError, match="attn_head_size is required"):
        helper._split_seq_length_dim_to(
            vectors,
            dim_factor_1=-1,
            dim_factor_2=3,
            num_attn_heads=2,
        )


def test_split_seq_length_dim_rejects_unsupported_rank() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.randn(2, 2, 2, 2, 2)

    with pytest.raises(ValueError, match="Input vector rank"):
        helper._split_seq_length_dim_to(
            vectors,
            dim_factor_1=-1,
            dim_factor_2=2,
            num_attn_heads=2,
            attn_head_size=2,
        )


def test_sorted_bucket_indices_restore_original_order() -> None:
    helper = _AttentionMixinProbe()
    buckets = torch.tensor([[[2, 0, 1, 0]]])
    values = torch.tensor([[[10, 20, 30, 40]]])

    sorted_idx, undo_sorted_idx = helper._get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets,
        stable_sort=True,
    )

    sorted_values = torch.gather(values, -1, sorted_idx)
    restored_values = torch.gather(sorted_values, -1, undo_sorted_idx)

    assert torch.equal(sorted_idx, torch.tensor([[[1, 3, 2, 0]]]))
    assert torch.equal(restored_values, values)


def test_sorted_bucket_indices_module_helper_preserves_stable_tie_order() -> None:
    buckets = torch.tensor([[[1, 0, 1, 0, 1]]])
    values = torch.tensor([[[10, 20, 30, 40, 50]]])

    sorted_idx, undo_sorted_idx = get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets=buckets,
        stable_sort=True,
    )

    sorted_values = torch.gather(values, -1, sorted_idx)
    restored_values = torch.gather(sorted_values, -1, undo_sorted_idx)

    assert torch.equal(sorted_idx, torch.tensor([[[1, 3, 0, 2, 4]]]))
    assert torch.equal(sorted_values, torch.tensor([[[20, 40, 10, 30, 50]]]))
    assert torch.equal(restored_values, values)


def test_gather_by_expansion_gathers_per_head_vectors() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.tensor([[[[0, 1], [2, 3], [4, 5]]]])
    indices = torch.tensor([[[2, 0, 1]]])

    gathered = helper._gather_by_expansion(
        vectors=vectors,
        idxs=indices,
        attn_head_size=2,
    )

    expected = torch.tensor([[[[4, 5], [0, 1], [2, 3]]]])
    assert torch.equal(gathered, expected)


def test_gather_by_expansion_gathers_repeated_indices_without_repeating_source() -> None:
    helper = _AttentionMixinProbe()
    vectors = torch.tensor([[[[0, 1], [2, 3], [4, 5]]]])
    indices = torch.tensor([[[0, 0, 1, 1, 2, 2]]])

    gathered = helper._gather_by_expansion(
        vectors=vectors,
        idxs=indices,
        attn_head_size=2,
    )

    # LSH passes repeated modulo sequence indices for multiple hash rounds. The helper should expand only the index
    # tensor and should not allocate a repeated source tensor.
    expected = torch.tensor([[[[0, 1], [0, 1], [2, 3], [2, 3], [4, 5], [4, 5]]]])
    assert torch.equal(gathered, expected)


def test_reverse_sort_matches_gather_forward_and_backward() -> None:
    helper = _AttentionMixinProbe()
    buckets = torch.tensor([[[2, 0, 1]]])
    sorted_idx, undo_sorted_idx = helper._get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets,
        stable_sort=True,
    )

    sorted_vectors = torch.randn(1, 1, 3, 2, requires_grad=True)
    sorted_logits = torch.randn(1, 1, 3, requires_grad=True)
    weights_vectors = torch.randn(1, 1, 3, 2)
    weights_logits = torch.randn(1, 1, 3)

    expected_vectors = sorted_vectors.detach().clone().requires_grad_(True)
    expected_logits = sorted_logits.detach().clone().requires_grad_(True)

    actual_restored_vectors, actual_restored_logits = ReverseSort.apply(
        sorted_vectors,
        sorted_logits,
        sorted_idx,
        undo_sorted_idx,
    )
    actual_loss = (actual_restored_vectors * weights_vectors).sum() + (actual_restored_logits * weights_logits).sum()
    actual_loss.backward()

    expected_restored_vectors = torch.gather(
        expected_vectors,
        2,
        undo_sorted_idx.unsqueeze(-1).expand(expected_vectors.shape),
    )
    expected_restored_logits = torch.gather(expected_logits, 2, undo_sorted_idx)
    expected_loss = (expected_restored_vectors * weights_vectors).sum() + (
        expected_restored_logits * weights_logits
    ).sum()
    expected_loss.backward()

    assert torch.allclose(actual_restored_vectors, expected_restored_vectors)
    assert torch.allclose(actual_restored_logits, expected_restored_logits)
    assert sorted_vectors.grad is not None
    assert expected_vectors.grad is not None
    assert sorted_logits.grad is not None
    assert expected_logits.grad is not None
    assert torch.allclose(sorted_vectors.grad, expected_vectors.grad)
    assert torch.allclose(sorted_logits.grad, expected_logits.grad)


def test_reverse_sort_vectors_matches_gather_forward_and_backward() -> None:
    helper = _AttentionMixinProbe()
    buckets = torch.tensor([[[2, 0, 1, 3]]])
    sorted_idx, undo_sorted_idx = helper._get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets,
        stable_sort=True,
    )

    sorted_vectors = torch.randn(1, 1, 4, 3, requires_grad=True)
    weights = torch.randn(1, 1, 4, 3)
    expected_vectors = sorted_vectors.detach().clone().requires_grad_(True)

    actual_restored_vectors = ReverseSortVectors.apply(
        sorted_vectors,
        sorted_idx,
        undo_sorted_idx,
    )
    actual_loss = (actual_restored_vectors * weights).sum()
    actual_loss.backward()

    expected_restored_vectors = torch.gather(
        expected_vectors,
        2,
        undo_sorted_idx.unsqueeze(-1).expand(expected_vectors.shape),
    )
    expected_loss = (expected_restored_vectors * weights).sum()
    expected_loss.backward()

    assert torch.allclose(actual_restored_vectors, expected_restored_vectors)
    assert sorted_vectors.grad is not None
    assert expected_vectors.grad is not None
    assert torch.allclose(sorted_vectors.grad, expected_vectors.grad)
