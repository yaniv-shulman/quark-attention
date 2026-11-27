import math
from typing import Any, Literal, cast

import pytest
import torch
from torch import nn

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigQuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
)
from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_diagnostics import (
    record_routing_objective_diagnostics,
)
from quark_attention.utils import tensorboard_logger

BATCH_SIZE = 2
SEQUENCE_LENGTH = 8
HIDDEN_SIZE = 16
NUM_HEADS = 2
HEAD_SIZE = 8
CHUNK_LENGTH = 4
NUM_BITS = 3


class PrefixStaticQuarkEncoder(nn.Module):
    """QuARK encoder probe that returns a prefix of predefined routing logits."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.logits)[:, : hidden_states.shape[1]].to(
            hidden_states.device,
            hidden_states.dtype,
        )


class CountingQuarkEncoder(nn.Module):
    """QuARK encoder probe that tracks whether routing was recomputed."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)
        self.calls: int = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return cast(torch.Tensor, self.logits)[:, : hidden_states.shape[1]].to(
            hidden_states.device,
            hidden_states.dtype,
        )


def _config(
    *,
    num_bits: int = NUM_BITS,
    backend: Literal[
        "sorted_chunk",
        "sorted_chunk_plus_chunk_summary",
        "sorted_chunk_plus_bucket_summary_projected",
    ] = "sorted_chunk",
    detach_samples: bool = True,
) -> ConfigCustomReformerEncoder:
    return ConfigCustomReformerEncoder(
        attn_layers=["quark"],
        hidden_size=HIDDEN_SIZE,
        feed_forward_size=32,
        max_sequence_length=SEQUENCE_LENGTH,
        config_attention=ConfigAttention(
            attn_head_size=HEAD_SIZE,
            attn_chunk_length=CHUNK_LENGTH,
            attn_seed=13,
            attn_probs_dropout_prob=0.0,
            num_attn_heads=NUM_HEADS,
            attn_chunk_size_feed_forward=0,
            config_bucket_attention=ConfigBucketAttention(
                num_chunks_before=1,
                num_chunks_after=1,
                config_quark_attention=ConfigQuarkAttention(
                    attention_bucket_routing_loss_weight=1.0,
                    num_bits=num_bits,
                    num_samples=8,
                    min_samples_per_batch_item=2,
                    encoder_dropout_prob=0.0,
                    quark_attention_backend=backend,
                    quark_auxiliary_detach_samples=detach_samples,
                ),
            ),
        ),
    )


def _static_logits(num_bits: int = NUM_BITS) -> torch.Tensor:
    base = torch.linspace(
        -1.5,
        1.5,
        steps=SEQUENCE_LENGTH * NUM_HEADS * num_bits,
    ).view(1, SEQUENCE_LENGTH, NUM_HEADS * num_bits)
    return base.repeat(BATCH_SIZE, 1, 1)


def _attention(
    *,
    config: ConfigCustomReformerEncoder | None = None,
    logits: torch.Tensor | None = None,
) -> QuarkAttention:
    attention = QuarkAttention(
        config=config or _config(),
        quark_encoder=PrefixStaticQuarkEncoder(_static_logits() if logits is None else logits),
    )
    attention.eval()
    return attention


def test_project_qkv_shapes_and_skip_sampling_preserves_existing_samples() -> None:
    attention = _attention()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    attention.sampled_queries = torch.randn(1, 2, HIDDEN_SIZE)

    query_vectors, key_vectors, value_vectors = attention._project_qkv_and_maybe_sample(
        hidden_states=hidden_states,
        attention_mask=None,
        skip_auxiliary_sampling=True,
    )

    assert query_vectors.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert key_vectors.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert value_vectors.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert attention.sampled_queries.shape == (1, 2, HIDDEN_SIZE)


def test_quark_attention_exposes_only_supported_shared_modules() -> None:
    attention = _attention()

    assert set(attention._shared_quark_modules) == {"quark_encoder"}
    assert isinstance(attention.quark_encoder, nn.Module)
    assert not hasattr(attention, "code_query_decoder")
    assert not hasattr(attention, "code_key_decoder")


def test_pad_qkv_and_attention_mask_creates_internal_padding_mask() -> None:
    attention = _attention()
    query_vectors = torch.randn(2, 6, HIDDEN_SIZE)
    key_vectors = torch.randn(2, 6, HIDDEN_SIZE)
    value_vectors = torch.randn(2, 6, HIDDEN_SIZE)

    padded = attention._pad_qkv_and_attention_mask(
        query_vectors=query_vectors,
        key_vectors=key_vectors,
        value_vectors=value_vectors,
        attention_mask=None,
    )

    assert padded.pad_length == 2
    assert padded.query_vectors.shape == (2, 8, HIDDEN_SIZE)
    assert padded.attention_mask is not None
    assert torch.equal(
        padded.attention_mask,
        torch.tensor(
            [
                [True, True, True, True, True, True, False, False],
                [True, True, True, True, True, True, False, False],
            ]
        ),
    )
    assert torch.equal(padded.query_vectors[:, 6:], torch.zeros(2, 2, HIDDEN_SIZE))


def test_pad_qkv_and_attention_mask_extends_existing_mask() -> None:
    attention = _attention()
    query_vectors = torch.randn(1, 6, HIDDEN_SIZE)
    key_vectors = torch.randn(1, 6, HIDDEN_SIZE)
    value_vectors = torch.randn(1, 6, HIDDEN_SIZE)
    attention_mask = torch.tensor([[True, True, False, True, True, False]])

    padded = attention._pad_qkv_and_attention_mask(
        query_vectors=query_vectors,
        key_vectors=key_vectors,
        value_vectors=value_vectors,
        attention_mask=attention_mask,
    )

    assert padded.attention_mask is not None
    assert torch.equal(
        padded.attention_mask,
        torch.tensor([[True, True, False, True, True, False, False, False]]),
    )


def test_hard_routing_uses_strict_zero_threshold() -> None:
    logits = torch.tensor([[[-1.0, 0.0, 2.0, -1.0, -1.0, -1.0]]])
    encoder = CountingQuarkEncoder(logits)
    attention = QuarkAttention(config=_config(), quark_encoder=encoder)

    buckets = attention._resolve_bucket_ids(
        routing_inputs=torch.zeros(1, 1, HIDDEN_SIZE),
        attention_mask=None,
        buckets=None,
        original_sequence_length=1,
        pad_length=0,
    )

    assert torch.equal(buckets, torch.tensor([[[4], [0]]]))


def test_calculate_buckets_from_bits_maps_each_head_bits_to_integer_ids() -> None:
    bits = torch.tensor(
        [
            [
                [False, False, True, False, True, True],
                [True, False, False, True, False, True],
            ]
        ]
    )

    buckets = QuarkAttention.calculate_buckets_from_bits(
        binary_bits=bits,
        num_attn_heads=2,
        num_bits=3,
    )

    assert torch.equal(buckets, torch.tensor([[[4, 1], [6, 5]]]))


def test_resolve_bucket_ids_uses_cached_buckets_without_recomputing() -> None:
    encoder = CountingQuarkEncoder(_static_logits())
    attention = QuarkAttention(config=_config(), quark_encoder=encoder)
    cached_buckets = torch.tensor(
        [
            [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]],
            [[1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2]],
        ],
        dtype=torch.uint8,
    )

    bucket_ids = attention._resolve_bucket_ids(
        routing_inputs=torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE),
        attention_mask=torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool),
        buckets=cached_buckets,
        original_sequence_length=6,
        pad_length=2,
    )

    assert encoder.calls == 0
    assert bucket_ids.dtype == torch.long
    assert torch.equal(bucket_ids[:, :, :6], cached_buckets.long())
    assert torch.equal(
        bucket_ids[:, :, 6:],
        torch.full((BATCH_SIZE, NUM_HEADS, 2), 2**NUM_BITS),
    )


def test_resolve_bucket_ids_rejects_invalid_cached_bucket_shape() -> None:
    attention = _attention()

    with pytest.raises(ValueError, match="Cached QuARK buckets"):
        attention._resolve_bucket_ids(
            routing_inputs=torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE),
            attention_mask=None,
            buckets=torch.zeros(BATCH_SIZE, NUM_HEADS, 7, dtype=torch.long),
            original_sequence_length=6,
            pad_length=2,
        )


def test_forward_assigns_sentinel_bucket_to_padded_tokens() -> None:
    attention = _attention()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    attention_mask[1, -2:] = False

    output = attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )

    assert torch.equal(
        output.buckets[1, :, -2:],
        torch.full((NUM_HEADS, 2), 2**NUM_BITS),
    )


def test_bucket_sort_indices_are_stable_and_inverse_restore_order() -> None:
    bucket_ids = torch.tensor([[[2, 1, 2, 0, 1, 2, 0, 1]]])

    sorted_idx, undo_idx = QuarkAttention._get_bucket_idx_and_undo_idx(bucket_ids)
    sorted_bucket_ids = bucket_ids.gather(dim=-1, index=sorted_idx)
    restored_bucket_ids = sorted_bucket_ids.gather(dim=-1, index=undo_idx)

    assert torch.equal(sorted_bucket_ids, torch.tensor([[[0, 0, 1, 1, 1, 2, 2, 2]]]))
    assert torch.equal(restored_bucket_ids, bucket_ids)


def test_build_sorted_chunks_and_adjacent_selection_shapes() -> None:
    attention = _attention()
    query_vectors = torch.arange(
        BATCH_SIZE * NUM_HEADS * SEQUENCE_LENGTH * HEAD_SIZE,
        dtype=torch.float32,
    ).view(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    key_vectors = query_vectors + 1000.0
    value_vectors = query_vectors + 2000.0
    sorted_bucket_idx = torch.arange(SEQUENCE_LENGTH).view(1, 1, SEQUENCE_LENGTH)
    sorted_bucket_idx = sorted_bucket_idx.expand(BATCH_SIZE, NUM_HEADS, -1)

    chunks = attention._build_sorted_chunks(
        query_vectors=query_vectors,
        key_vectors=key_vectors,
        value_vectors=value_vectors,
        sorted_bucket_idx=sorted_bucket_idx,
    )

    assert chunks.query_chunks.shape == (BATCH_SIZE, NUM_HEADS, 2, 4, HEAD_SIZE)
    assert chunks.adjacent_key_chunks.shape == (BATCH_SIZE, NUM_HEADS, 2, 12, HEAD_SIZE)
    assert chunks.key_value_bucket_idx_chunked.shape == (BATCH_SIZE, NUM_HEADS, 2, 12)
    assert torch.equal(
        chunks.query_chunks.reshape(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE),
        query_vectors,
    )


def test_compute_attention_mask_gathers_sorted_chunked_padding_mask() -> None:
    attention = _attention()
    key_value_bucket_idx = torch.tensor([[[[0, 1, 6, 7]]]])
    attention_mask = torch.tensor([[True, False, True, True, True, True, False, True]])

    mask = attention._compute_attn_mask(
        key_value_bucket_idx=key_value_bucket_idx,
        attention_mask=attention_mask,
    )

    assert mask is not None
    assert mask.shape == (1, 1, 1, 1, 4)
    assert torch.equal(mask[0, 0, 0, 0], torch.tensor([True, False, False, True]))


def test_mutual_attention_teacher_masks_and_normalizes_rows_and_columns() -> None:
    queries = torch.eye(3).view(1, 3, 3)
    keys = torch.eye(3).view(1, 3, 3)
    valid_pair_mask = torch.tensor([[[False, True, True], [True, False, False], [True, True, False]]])

    row_teacher, column_teacher = QuarkAttention._mutual_attention_teacher(
        sampled_queries=queries,
        sampled_keys=keys,
        num_attn_heads=1,
        attn_head_size=3,
        valid_pair_mask=valid_pair_mask,
    )

    assert torch.allclose(row_teacher.sum(dim=-1), torch.tensor([[[1.0, 1.0, 1.0]]]))
    assert torch.allclose(
        column_teacher.sum(dim=-2),
        torch.tensor([[[1.0, 1.0, 1.0]]]),
    )
    assert torch.equal(
        row_teacher.masked_select(~valid_pair_mask[:, None]),
        torch.zeros(4),
    )
    assert torch.equal(
        column_teacher.masked_select(~valid_pair_mask[:, None]),
        torch.zeros(4),
    )


def test_uniform_raw_scores_create_no_strict_above_background_positives() -> None:
    teacher = torch.full((1, 1, 3, 3), 0.5)
    valid_pair_mask = torch.tensor([[[False, True, True], [True, False, True], [True, True, False]]])
    teacher = teacher * valid_pair_mask[:, None]

    positive_mask, _, positive_weights = QuarkAttention._positive_edge_weights_from_mutual_teacher(
        row_teacher=teacher,
        column_teacher=teacher,
        valid_pair_mask=valid_pair_mask,
        eps=1e-6,
    )

    assert not positive_mask.any()
    assert torch.equal(positive_weights, torch.zeros_like(positive_weights))


def test_mutually_strong_pair_survives_but_one_direction_pair_does_not() -> None:
    row_teacher = torch.tensor([[[[0.0, 0.8, 0.2], [0.6, 0.0, 0.4], [0.5, 0.5, 0.0]]]])
    column_teacher = torch.tensor([[[[0.0, 0.8, 0.7], [0.2, 0.0, 0.3], [0.8, 0.2, 0.0]]]])
    valid_pair_mask = torch.tensor([[[False, True, True], [True, False, True], [True, True, False]]])

    positive_mask, harmonic_affinity, positive_weights = QuarkAttention._positive_edge_weights_from_mutual_teacher(
        row_teacher=row_teacher,
        column_teacher=column_teacher,
        valid_pair_mask=valid_pair_mask,
        eps=1e-6,
    )

    assert positive_mask[0, 0, 0, 1]
    assert not positive_mask[0, 0, 0, 2]
    assert torch.allclose(harmonic_affinity[0, 0, 0, 1], torch.tensor(0.8))
    assert torch.allclose(positive_weights.amax(), torch.tensor(1.0))


def test_positive_weight_normalization_preserves_relative_ratios_by_group() -> None:
    row_teacher = torch.tensor(
        [
            [[[[0.0, 0.8, 0.2], [0.6, 0.0, 0.4], [0.5, 0.5, 0.0]]]],
            [[[[0.0, 0.7, 0.3], [0.4, 0.0, 0.6], [0.2, 0.8, 0.0]]]],
        ]
    ).squeeze(1)
    column_teacher = row_teacher.clone()
    valid_pair_mask = torch.tensor(
        [
            [[False, True, True], [True, False, True], [True, True, False]],
            [[False, True, True], [True, False, True], [True, True, False]],
        ]
    )

    _, harmonic_affinity, positive_weights = QuarkAttention._positive_edge_weights_from_mutual_teacher(
        row_teacher=row_teacher,
        column_teacher=column_teacher,
        valid_pair_mask=valid_pair_mask,
        eps=1e-6,
    )

    ratio_before = harmonic_affinity[0, 0, 1, 0] / harmonic_affinity[0, 0, 0, 1]
    ratio_after = positive_weights[0, 0, 1, 0] / positive_weights[0, 0, 0, 1]
    assert torch.allclose(ratio_after, ratio_before)
    assert torch.allclose(positive_weights[0].amax(), torch.tensor(1.0))
    assert torch.allclose(positive_weights[1].amax(), torch.tensor(1.0))


def test_soft_collision_probability_matches_confident_and_zero_logits() -> None:
    query_logits = torch.tensor([[[10.0, 10.0], [0.0, 0.0], [10.0, -10.0]]])
    key_logits = torch.tensor([[[10.0, 10.0], [0.0, 0.0], [-10.0, -10.0]]])

    log_prob = QuarkAttention._same_bucket_log_prob_from_logits(
        query_binary_logits=query_logits,
        key_binary_logits=key_logits,
        num_attn_heads=1,
        num_bits=2,
        temperature=0.25,
        eps=1e-8,
    )
    collision_prob = log_prob.exp()

    assert collision_prob[0, 0, 0, 0] > 0.999
    assert torch.allclose(collision_prob[0, 0, 1, 1], torch.tensor(0.25))
    assert collision_prob[0, 0, 2, 2] < 1e-3


def test_alignment_loss_decreases_with_collision_and_is_rescale_invariant() -> None:
    weights = torch.tensor([[[[1.0, 2.0], [0.0, 0.0]]]])
    low_collision = torch.full_like(weights, math.log(0.25))
    high_collision = torch.full_like(weights, math.log(0.75))

    low_loss = QuarkAttention._alignment_loss(
        positive_weights=weights,
        same_bucket_log_prob=low_collision,
        eps=1e-6,
    )
    high_loss = QuarkAttention._alignment_loss(
        positive_weights=weights,
        same_bucket_log_prob=high_collision,
        eps=1e-6,
    )
    scaled_loss = QuarkAttention._alignment_loss(
        positive_weights=weights * 7.0,
        same_bucket_log_prob=low_collision,
        eps=1e-6,
    )

    assert high_loss < low_loss
    assert torch.allclose(low_loss, scaled_loss)


def test_no_positive_alignment_loss_is_finite_zero() -> None:
    loss = QuarkAttention._alignment_loss(
        positive_weights=torch.zeros(1, 1, 2, 2),
        same_bucket_log_prob=torch.zeros(1, 1, 2, 2),
        eps=1e-6,
    )

    assert torch.equal(loss, torch.tensor(0.0))


def test_uniformity_loss_is_one_sided_and_excludes_positive_pairs() -> None:
    random_pair_mask = torch.tensor(
        [
            [
                [False, True, False],
                [True, False, True],
                [False, False, False],
            ]
        ]
    )
    positive_mask = torch.tensor(
        [
            [
                [
                    [False, True, False],
                    [False, False, False],
                    [False, False, False],
                ]
            ]
        ]
    )

    below_loss, _, _, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=torch.full((1, 1, 3, 3), 0.2),
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )
    at_prior_loss, _, _, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=torch.full((1, 1, 3, 3), 0.25),
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )
    above_loss, random_mean, eligible, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=torch.full((1, 1, 3, 3), 0.9),
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )

    assert torch.equal(below_loss, torch.tensor(0.0))
    assert torch.equal(at_prior_loss, torch.tensor(0.0))
    expected_loss = torch.log(torch.tensor(0.9 / 0.25))
    assert torch.allclose(above_loss, expected_loss)
    assert not torch.allclose(above_loss, expected_loss.square())
    assert torch.equal(random_mean[eligible], torch.tensor([0.9]))


def test_uniformity_log_ratio_uses_exact_prior_below_loss_eps() -> None:
    num_bits = 30
    prior = 2.0 ** (-num_bits)
    random_pair_mask = torch.tensor(
        [
            [
                [False, True],
                [True, False],
            ]
        ]
    )
    positive_mask = torch.zeros(1, 1, 2, 2, dtype=torch.bool)

    loss, random_mean, eligible, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=torch.full((1, 1, 2, 2), 2.0 * prior),
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=num_bits,
        eps=1e-6,
    )

    assert torch.equal(random_mean[eligible], torch.tensor([2.0 * prior]))
    assert torch.allclose(loss, torch.log(torch.tensor(2.0)))


def test_uniformity_log_ratio_gradient_is_one_sided_at_prior() -> None:
    random_pair_mask = torch.tensor(
        [
            [
                [False, True],
                [True, False],
            ]
        ]
    )
    positive_mask = torch.zeros(1, 1, 2, 2, dtype=torch.bool)
    selected_pairs = random_pair_mask[:, None, :, :]

    for collision_value, expected_loss, should_have_positive_grad in (
        (0.2, 0.0, False),
        (0.25, 0.0, False),
        (0.5, math.log(2.0), True),
    ):
        same_bucket_prob = torch.full(
            (1, 1, 2, 2),
            collision_value,
            requires_grad=True,
        )

        loss, _, _, _ = QuarkAttention._uniformity_loss(
            same_bucket_prob=same_bucket_prob,
            random_pair_mask=random_pair_mask,
            positive_mask=positive_mask,
            num_bits=2,
            eps=1e-6,
        )
        loss.backward()

        assert torch.allclose(loss, torch.tensor(expected_loss))
        assert same_bucket_prob.grad is not None
        assert torch.isfinite(same_bucket_prob.grad).all()
        if should_have_positive_grad:
            assert same_bucket_prob.grad[selected_pairs].gt(0.0).all()
        else:
            assert torch.equal(
                same_bucket_prob.grad,
                torch.zeros_like(same_bucket_prob.grad),
            )


def test_uniformity_log_ratio_loss_has_finite_gradients() -> None:
    same_bucket_prob = torch.full((1, 1, 3, 3), 0.9, requires_grad=True)
    random_pair_mask = torch.ones(1, 3, 3, dtype=torch.bool)
    random_pair_mask = random_pair_mask & ~torch.eye(3, dtype=torch.bool).view(
        1,
        3,
        3,
    )
    positive_mask = torch.zeros(1, 1, 3, 3, dtype=torch.bool)

    loss, _, _, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=same_bucket_prob,
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert same_bucket_prob.grad is not None
    assert torch.isfinite(same_bucket_prob.grad).all()


def test_uniformity_excludes_reverse_direction_of_positive_pair() -> None:
    same_bucket_prob = torch.tensor(
        [
            [
                [
                    [0.0, 0.9, 0.0],
                    [0.2, 0.0, 0.8],
                    [0.0, 0.0, 0.0],
                ]
            ]
        ]
    )
    random_pair_mask = torch.tensor(
        [
            [
                [False, False, False],
                [True, False, True],
                [False, False, False],
            ]
        ]
    )
    positive_mask = torch.tensor(
        [
            [
                [
                    [False, True, False],
                    [False, False, False],
                    [False, False, False],
                ]
            ]
        ]
    )

    loss, random_mean, eligible, _ = QuarkAttention._uniformity_loss(
        same_bucket_prob=same_bucket_prob,
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )

    assert eligible.item() is True
    assert torch.allclose(random_mean[eligible], torch.tensor([0.8]))
    assert torch.allclose(loss, torch.log(torch.tensor(0.8 / 0.25)))


def _record_uniformity_diagnostics(
    *,
    same_bucket_prob: torch.Tensor,
    positive_mask: torch.Tensor,
    same_bucket_hard_ids: torch.Tensor | None,
) -> dict[str, int | float | torch.Tensor]:
    random_pair_mask = torch.ones(1, 3, 3, dtype=torch.bool)
    random_pair_mask = random_pair_mask & ~torch.eye(3, dtype=torch.bool).view(1, 3, 3)
    _, random_mean, eligible, background_mask = QuarkAttention._uniformity_loss(
        same_bucket_prob=same_bucket_prob,
        random_pair_mask=random_pair_mask,
        positive_mask=positive_mask,
        num_bits=2,
        eps=1e-6,
    )
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0
        teacher_shape = same_bucket_prob.shape
        record_routing_objective_diagnostics(
            bucket_prior=torch.tensor(0.25),
            alignment_loss=torch.tensor(0.0),
            uniformity_loss=torch.tensor(0.0),
            scaled_uniformity_loss=torch.tensor(0.0),
            routing_loss=torch.tensor(0.0),
            row_teacher=torch.full(teacher_shape, 1.0 / 3.0),
            positive_mask=positive_mask,
            positive_weights=positive_mask.to(dtype=torch.float32),
            same_bucket_prob=same_bucket_prob,
            same_bucket_hard_ids=same_bucket_hard_ids,
            uniformity_background_mask=background_mask,
            random_collision_mean=random_mean,
            uniformity_eligible_mask=eligible,
            active_batch_size=1,
            num_batch_rows=1,
            eps=1e-6,
        )
        return dict(tensorboard_logger.tensorboard_logs)
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_routing_diagnostics_do_not_emit_shared_bucket_attention_metrics() -> None:
    same_bucket_prob = torch.full((1, 2, 3, 3), 0.5)
    valid_pair_mask = torch.ones(1, 3, 3, dtype=torch.bool)
    valid_pair_mask = valid_pair_mask & ~torch.eye(3, dtype=torch.bool).view(1, 3, 3)
    positive_mask = valid_pair_mask[:, None, :, :].expand_as(same_bucket_prob)
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0
        record_routing_objective_diagnostics(
            bucket_prior=torch.tensor(0.25),
            alignment_loss=torch.tensor(0.0),
            uniformity_loss=torch.tensor(0.0),
            scaled_uniformity_loss=torch.tensor(0.0),
            routing_loss=torch.tensor(0.0),
            row_teacher=positive_mask.to(dtype=torch.float32),
            positive_mask=positive_mask,
            positive_weights=positive_mask.to(dtype=torch.float32),
            same_bucket_prob=same_bucket_prob,
            same_bucket_hard_ids=torch.tensor([[[0, 1, 0], [0, 1, 0]]]),
            uniformity_background_mask=torch.zeros_like(positive_mask),
            random_collision_mean=torch.zeros(1, 2),
            uniformity_eligible_mask=torch.zeros(1, 2, dtype=torch.bool),
            active_batch_size=1,
            num_batch_rows=1,
            eps=1e-6,
        )
        for suffix in (
            "above_row_background_fraction",
            "above_column_background_fraction",
            "positive_edge_fraction",
            "positive_hard_same_bucket_rate",
            "largest_positive_component_fraction",
        ):
            assert f"train/step/attention_bucket_routing/{suffix}" not in tensorboard_logger.tensorboard_logs
        assert (
            "train/step/attention_bucket_routing/loss_attention_bucket_routing" in tensorboard_logger.tensorboard_logs
        )
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_routing_relaxed_hard_gap_records_absolute_and_signed_values() -> None:
    same_bucket_prob = torch.tensor([[[[0.0, 0.2], [0.2, 0.0]]]])
    positive_mask = torch.tensor([[[[False, True], [True, False]]]])
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0
        record_routing_objective_diagnostics(
            bucket_prior=torch.tensor(0.25),
            alignment_loss=torch.tensor(0.0),
            uniformity_loss=torch.tensor(0.0),
            scaled_uniformity_loss=torch.tensor(0.0),
            routing_loss=torch.tensor(0.0),
            row_teacher=positive_mask.to(dtype=torch.float32),
            positive_mask=positive_mask,
            positive_weights=positive_mask.to(dtype=torch.float32),
            same_bucket_prob=same_bucket_prob,
            same_bucket_hard_ids=torch.tensor([[[0, 0]]]),
            uniformity_background_mask=torch.zeros_like(positive_mask),
            random_collision_mean=torch.zeros(1, 1),
            uniformity_eligible_mask=torch.zeros(1, 1, dtype=torch.bool),
            active_batch_size=1,
            num_batch_rows=1,
            eps=1e-6,
        )
        assert torch.allclose(
            tensorboard_logger.tensorboard_logs[
                "train/step/attention_bucket_routing/positive_relaxed_minus_hard_collision"
            ],
            torch.tensor(-0.8),
        )
        assert torch.allclose(
            tensorboard_logger.tensorboard_logs[
                "train/step/attention_bucket_routing/positive_relaxed_hard_collision_gap"
            ],
            torch.tensor(0.8),
        )
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_uniformity_diagnostics_exclude_positives_in_either_direction() -> None:
    same_bucket_prob = torch.tensor(
        [
            [
                [
                    [0.0, 0.9, 0.2],
                    [0.7, 0.0, 0.8],
                    [0.3, 0.4, 0.0],
                ]
            ]
        ]
    )
    positive_mask = torch.tensor(
        [
            [
                [
                    [False, True, False],
                    [False, False, False],
                    [False, False, False],
                ]
            ]
        ]
    )
    logs = _record_uniformity_diagnostics(
        same_bucket_prob=same_bucket_prob,
        positive_mask=positive_mask,
        same_bucket_hard_ids=torch.tensor([[[0, 1, 0]]]),
    )

    assert torch.allclose(
        logs["train/step/attention_bucket_routing/random_relaxed_collision_mean"],
        torch.tensor((0.2 + 0.8 + 0.3 + 0.4) / 4.0),
    )
    assert torch.allclose(
        logs["train/step/attention_bucket_routing/random_hard_collision_rate"],
        torch.tensor(0.5),
    )
    assert torch.allclose(
        logs["train/step/attention_bucket_routing/positive_relaxed_collision_rate"],
        torch.tensor(0.9),
    )
    assert torch.allclose(
        logs["train/step/attention_bucket_routing/positive_relaxed_hard_collision_gap"],
        torch.tensor(0.9),
    )


def test_uniformity_diagnostics_use_same_eligible_pair_count_for_relaxed_and_hard() -> None:
    same_bucket_prob = torch.tensor(
        [
            [
                [
                    [0.0, 0.1, 0.2],
                    [0.3, 0.0, 0.4],
                    [0.5, 0.6, 0.0],
                ]
            ]
        ]
    )
    positive_mask = torch.zeros(1, 1, 3, 3, dtype=torch.bool)
    logs = _record_uniformity_diagnostics(
        same_bucket_prob=same_bucket_prob,
        positive_mask=positive_mask,
        same_bucket_hard_ids=torch.tensor([[[0, 1, 0]]]),
    )

    relaxed_mean = logs["train/step/attention_bucket_routing/random_relaxed_collision_mean"]
    relaxed_ratio = logs["train/step/attention_bucket_routing/random_relaxed_collision_prior_ratio"]
    hard_rate = logs["train/step/attention_bucket_routing/random_hard_collision_rate"]
    hard_ratio = logs["train/step/attention_bucket_routing/random_hard_collision_prior_ratio"]

    assert torch.allclose(relaxed_ratio, relaxed_mean / 0.25)
    assert torch.allclose(hard_ratio, hard_rate / 0.25)


def test_uniformity_hard_background_collision_averages_per_item_head() -> None:
    same_bucket_prob = torch.zeros(2, 1, 4, 4)
    random_mean = torch.tensor([[1.0], [0.0]])
    eligible = torch.ones(2, 1, dtype=torch.bool)
    background_mask = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    background_mask[0, 0, 0, 1] = True
    background_mask[0, 0, 1, 0] = True
    background_mask[1, 0] = ~torch.eye(4, dtype=torch.bool)
    hard_ids = torch.tensor([[[0, 0, 1, 2]], [[0, 1, 2, 3]]])
    positive_mask = torch.zeros_like(background_mask)
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0
        record_routing_objective_diagnostics(
            bucket_prior=torch.tensor(0.25),
            alignment_loss=torch.tensor(0.0),
            uniformity_loss=torch.tensor(0.0),
            scaled_uniformity_loss=torch.tensor(0.0),
            routing_loss=torch.tensor(0.0),
            row_teacher=torch.zeros_like(same_bucket_prob),
            positive_mask=positive_mask,
            positive_weights=torch.zeros_like(same_bucket_prob),
            same_bucket_prob=same_bucket_prob,
            same_bucket_hard_ids=hard_ids,
            uniformity_background_mask=background_mask,
            random_collision_mean=random_mean,
            uniformity_eligible_mask=eligible,
            active_batch_size=2,
            num_batch_rows=2,
            eps=1e-6,
        )

        hard_rate = tensorboard_logger.tensorboard_logs[
            "train/step/attention_bucket_routing/random_hard_collision_rate"
        ]
        relaxed_mean = tensorboard_logger.tensorboard_logs[
            "train/step/attention_bucket_routing/random_relaxed_collision_mean"
        ]

        assert torch.allclose(hard_rate, torch.tensor(0.5))
        assert torch.allclose(relaxed_mean, torch.tensor(0.5))
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_uniformity_diagnostics_omit_hard_execution_metric_without_cached_buckets() -> None:
    same_bucket_prob = torch.full((1, 1, 3, 3), 0.3)
    positive_mask = torch.zeros(1, 1, 3, 3, dtype=torch.bool)
    logs = _record_uniformity_diagnostics(
        same_bucket_prob=same_bucket_prob,
        positive_mask=positive_mask,
        same_bucket_hard_ids=None,
    )

    assert "train/step/attention_bucket_routing/random_relaxed_collision_mean" in logs
    assert "train/step/attention_bucket_routing/random_hard_collision_rate" not in logs


def test_uniformity_hard_diagnostic_uses_supplied_execution_buckets_not_logits() -> None:
    query_logits = torch.tensor(
        [
            [
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
                [-5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
            ]
        ]
    )
    same_bucket_prob = torch.full((1, NUM_HEADS, 3, 3), 0.3)
    positive_mask = torch.zeros(1, NUM_HEADS, 3, 3, dtype=torch.bool)
    supplied_execution_ids = torch.tensor([[[0, 1, 2], [3, 4, 5]]])

    logs = _record_uniformity_diagnostics(
        same_bucket_prob=same_bucket_prob,
        positive_mask=positive_mask,
        same_bucket_hard_ids=supplied_execution_ids,
    )
    auxiliary_logit_ids = QuarkAttention.calculate_buckets_from_bits(
        binary_bits=query_logits.gt(0.0),
        num_attn_heads=NUM_HEADS,
        num_bits=NUM_BITS,
    )

    assert auxiliary_logit_ids[:, :, 0].eq(auxiliary_logit_ids[:, :, 1]).all()
    assert torch.equal(
        logs["train/step/attention_bucket_routing/random_hard_collision_rate"],
        torch.tensor(0.0),
    )


def test_random_background_pair_mask_excludes_self_and_cross_item_pairs() -> None:
    torch.manual_seed(5)
    valid_sample_mask = torch.ones(1, 4, dtype=torch.bool)
    batch_ids = torch.tensor([[0, 0, 1, 1]])
    token_ids = torch.tensor([[0, 1, 2, 3]])
    valid_pair_mask = batch_ids[:, :, None].eq(batch_ids[:, None, :]) & token_ids[:, :, None].ne(token_ids[:, None, :])

    random_pair_mask = QuarkAttention._random_background_pair_mask(
        valid_sample_mask=valid_sample_mask,
        valid_pair_mask=valid_pair_mask,
    )

    assert random_pair_mask.any()
    assert torch.equal(random_pair_mask, random_pair_mask & valid_pair_mask)


def test_sample_qk_pairs_allocates_proportional_rectangular_sample_slots() -> None:
    generator = torch.Generator().manual_seed(123)
    queries = torch.arange(2 * 6 * 4, dtype=torch.float32).view(2, 6, 4)
    keys = queries + 100.0
    routing_inputs = queries + 200.0
    attention_mask = torch.tensor(
        [
            [True, True, True, True, True, True],
            [True, True, True, False, False, False],
        ]
    )

    samples = QuarkAttention.sample_qk_pairs_from_batch(
        queries=queries,
        keys=keys,
        routing_inputs=routing_inputs,
        attention_mask=attention_mask,
        num_samples=6,
        min_samples_per_batch_item=2,
        generator=generator,
    )

    assert samples.sampled_queries.shape == (2, 4, 4)
    assert samples.sampled_keys.shape == (2, 4, 4)
    assert samples.sampled_routing_inputs.shape == (2, 4, 4)
    assert torch.equal(samples.sampled_valid_mask.sum(dim=1), torch.tensor([4, 2]))
    assert torch.equal(samples.sampled_batch_ids[:, 0], torch.tensor([0, 1]))
    assert torch.equal(
        samples.sampled_routing_inputs[samples.sampled_valid_mask],
        samples.sampled_queries[samples.sampled_valid_mask] + 200.0,
    )
    for row in range(samples.sampled_token_ids.shape[0]):
        valid_ids = samples.sampled_token_ids[row, samples.sampled_valid_mask[row]]
        assert valid_ids.unique().numel() == valid_ids.numel()


def test_sample_qk_pairs_returns_empty_rectangular_tensors_when_rows_ineligible() -> None:
    queries = torch.randn(2, 3, 4)
    keys = torch.randn(2, 3, 4)
    attention_mask = torch.tensor(
        [
            [True, False, False],
            [False, True, False],
        ]
    )

    samples = QuarkAttention.sample_qk_pairs_from_batch(
        queries=queries,
        keys=keys,
        attention_mask=attention_mask,
        num_samples=8,
        min_samples_per_batch_item=3,
    )

    assert samples.sampled_queries.shape == (0, 3, 4)
    assert samples.sampled_keys.shape == (0, 3, 4)
    assert samples.sampled_batch_ids.shape == (0, 3)
    assert not samples.sampled_valid_mask.any()


def test_auxiliary_sampling_reproducible_from_generator() -> None:
    queries = torch.randn(2, 8, 4)
    keys = torch.randn(2, 8, 4)
    attention_mask = torch.ones(2, 8, dtype=torch.bool)
    first_generator = torch.Generator().manual_seed(999)
    second_generator = torch.Generator().manual_seed(999)

    first = QuarkAttention.sample_qk_pairs_from_batch(
        queries=queries,
        keys=keys,
        attention_mask=attention_mask,
        num_samples=6,
        min_samples_per_batch_item=2,
        generator=first_generator,
    )
    second = QuarkAttention.sample_qk_pairs_from_batch(
        queries=queries,
        keys=keys,
        attention_mask=attention_mask,
        num_samples=6,
        min_samples_per_batch_item=2,
        generator=second_generator,
    )

    assert torch.equal(first.sampled_token_ids, second.sampled_token_ids)
    assert torch.equal(first.sampled_valid_mask, second.sampled_valid_mask)


@pytest.mark.parametrize("detach_samples", (True, False))
def test_project_qkv_auxiliary_sampling_stores_samples_with_configured_gradient_flow(
    detach_samples: bool,
) -> None:
    attention = _attention(config=_config(detach_samples=detach_samples))
    attention.train()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    hidden_states.requires_grad_(True)

    attention._project_qkv_and_maybe_sample(
        hidden_states=hidden_states,
        attention_mask=torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool),
        skip_auxiliary_sampling=False,
    )

    assert attention.sampled_queries is not None
    assert attention.sampled_keys is not None
    assert attention.sampled_routing_inputs is not None
    assert attention.sampled_queries.requires_grad is (not detach_samples)
    assert attention.sampled_keys.requires_grad is (not detach_samples)
    assert attention.sampled_routing_inputs.requires_grad is (not detach_samples)


def test_auxiliary_sampling_state_dict_preserves_call_counter() -> None:
    attention = _attention()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)

    attention._project_qkv_and_maybe_sample(
        hidden_states=hidden_states,
        attention_mask=torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool),
        skip_auxiliary_sampling=False,
    )

    restored = _attention()
    restored.load_state_dict(attention.state_dict(), strict=False)

    assert int(attention.aux_sampling_call_count.item()) == 1
    assert int(restored.aux_sampling_call_count.item()) == 1
    assert restored._aux_sampling_call_count_int == 1


def test_auxiliary_sampling_does_not_advance_global_rng() -> None:
    attention = _attention()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    torch.manual_seed(2024)
    expected_after = torch.get_rng_state()

    attention._project_qkv_and_maybe_sample(
        hidden_states=hidden_states,
        attention_mask=torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool),
        skip_auxiliary_sampling=False,
    )

    actual_after = torch.get_rng_state()
    assert torch.equal(actual_after, expected_after)


def _routing_loss_for_grouping_inputs(
    *,
    sampled_batch_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    rank_two: bool,
) -> torch.Tensor:
    num_rows: int
    num_samples: int
    if rank_two:
        num_rows = 1
        num_samples = sampled_batch_ids.shape[0]
        sampled_queries = torch.randn(num_samples, NUM_HEADS * HEAD_SIZE)
        sampled_keys = torch.randn(num_samples, NUM_HEADS * HEAD_SIZE)
        routing_logits = torch.randn(num_samples, NUM_HEADS * NUM_BITS)
        sampled_token_ids = torch.arange(num_samples)
    else:
        num_rows = sampled_batch_ids.shape[0]
        num_samples = sampled_batch_ids.shape[1]
        sampled_queries = torch.randn(num_rows, num_samples, NUM_HEADS * HEAD_SIZE)
        sampled_keys = torch.randn(num_rows, num_samples, NUM_HEADS * HEAD_SIZE)
        routing_logits = torch.randn(num_rows, num_samples, NUM_HEADS * NUM_BITS)
        sampled_token_ids = torch.arange(num_rows * num_samples).view(
            num_rows,
            num_samples,
        )

    return QuarkAttention.alignment_uniformity_routing_loss(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        query_binary_logits=routing_logits,
        key_binary_logits=routing_logits,
        num_attn_heads=NUM_HEADS,
        num_bits=NUM_BITS,
        attn_head_size=HEAD_SIZE,
        collision_temperature=0.25,
        uniformity_weight=1.0,
        eps=1e-6,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        num_batch_rows=num_rows,
    )


def _valid_routing_loss_kwargs() -> dict[str, Any]:
    num_rows = 2
    num_samples = 4
    return {
        "sampled_queries": torch.randn(num_rows, num_samples, NUM_HEADS * HEAD_SIZE),
        "sampled_keys": torch.randn(num_rows, num_samples, NUM_HEADS * HEAD_SIZE),
        "query_binary_logits": torch.randn(
            num_rows,
            num_samples,
            NUM_HEADS * NUM_BITS,
        ),
        "key_binary_logits": torch.randn(
            num_rows,
            num_samples,
            NUM_HEADS * NUM_BITS,
        ),
        "num_attn_heads": NUM_HEADS,
        "num_bits": NUM_BITS,
        "attn_head_size": HEAD_SIZE,
        "collision_temperature": 0.25,
        "uniformity_weight": 1.0,
        "eps": 1e-6,
        "sampled_batch_ids": torch.tensor([[0, 0, 0, 0], [2, 2, 2, 2]]),
        "sampled_token_ids": torch.arange(num_rows * num_samples).view(
            num_rows,
            num_samples,
        ),
        "sampled_valid_mask": torch.ones(num_rows, num_samples, dtype=torch.bool),
        "num_batch_rows": num_rows,
    }


def test_routing_loss_accepts_valid_multi_item_multi_head_shapes() -> None:
    loss = QuarkAttention.alignment_uniformity_routing_loss(**_valid_routing_loss_kwargs())

    assert torch.isfinite(loss)


def test_routing_loss_rejects_mismatched_query_key_sample_counts() -> None:
    kwargs = _valid_routing_loss_kwargs()
    kwargs["sampled_keys"] = torch.randn(2, 3, NUM_HEADS * HEAD_SIZE)

    with pytest.raises(ValueError, match="sampled_keys must have shape"):
        QuarkAttention.alignment_uniformity_routing_loss(**kwargs)


def test_routing_loss_rejects_wrong_query_key_feature_dimension() -> None:
    kwargs = _valid_routing_loss_kwargs()
    kwargs["sampled_queries"] = torch.randn(2, 4, NUM_HEADS * HEAD_SIZE + 1)
    kwargs["sampled_keys"] = torch.randn(2, 4, NUM_HEADS * HEAD_SIZE + 1)

    with pytest.raises(ValueError, match="sampled_queries must have shape"):
        QuarkAttention.alignment_uniformity_routing_loss(**kwargs)


def test_routing_loss_rejects_metadata_with_wrong_sample_shape() -> None:
    kwargs = _valid_routing_loss_kwargs()
    kwargs["sampled_batch_ids"] = torch.zeros(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="sampled batch IDs"):
        QuarkAttention.alignment_uniformity_routing_loss(**kwargs)


def test_routing_loss_rejects_wrong_routing_logit_feature_dimension() -> None:
    kwargs = _valid_routing_loss_kwargs()
    kwargs["query_binary_logits"] = torch.randn(2, 4, NUM_HEADS * NUM_BITS + 1)

    with pytest.raises(ValueError, match="query_binary_logits must have shape"):
        QuarkAttention.alignment_uniformity_routing_loss(**kwargs)


def test_routing_loss_rejects_mismatched_query_key_routing_logit_shapes() -> None:
    kwargs = _valid_routing_loss_kwargs()
    kwargs["key_binary_logits"] = torch.randn(2, 3, NUM_HEADS * NUM_BITS)

    with pytest.raises(ValueError, match="key_binary_logits must have shape"):
        QuarkAttention.alignment_uniformity_routing_loss(**kwargs)


def test_routing_loss_rejects_broadcastable_positive_and_collision_shapes() -> None:
    with pytest.raises(ValueError, match="positive_weights"):
        QuarkAttention._alignment_loss(
            positive_weights=torch.ones(1, 1, 4, 4),
            same_bucket_log_prob=torch.zeros(1, NUM_HEADS, 4, 4),
            eps=1e-6,
        )

    with pytest.raises(ValueError, match="same_bucket_prob"):
        QuarkAttention._uniformity_loss(
            same_bucket_prob=torch.ones(1, NUM_HEADS, 4, 4),
            random_pair_mask=torch.ones(1, 4, 4, dtype=torch.bool),
            positive_mask=torch.zeros(1, 1, 4, 4, dtype=torch.bool),
            num_bits=NUM_BITS,
            eps=1e-6,
        )


def test_routing_loss_accepts_rank_two_single_item_inputs() -> None:
    loss = _routing_loss_for_grouping_inputs(
        sampled_batch_ids=torch.tensor([3, 3, 3, 3]),
        sampled_valid_mask=torch.tensor([True, True, True, True]),
        rank_two=True,
    )

    assert torch.isfinite(loss)


def test_routing_loss_rejects_rank_two_mixed_item_inputs() -> None:
    with pytest.raises(ValueError, match="Mixed-item rows are not supported"):
        _routing_loss_for_grouping_inputs(
            sampled_batch_ids=torch.tensor([0, 0, 1, 1]),
            sampled_valid_mask=torch.tensor([True, True, True, True]),
            rank_two=True,
        )


def test_routing_loss_accepts_rank_three_single_item_rows() -> None:
    loss = _routing_loss_for_grouping_inputs(
        sampled_batch_ids=torch.tensor([[0, 0, 0, 0], [2, 2, 2, 2]]),
        sampled_valid_mask=torch.tensor([[True, True, True, True], [True, True, True, True]]),
        rank_two=False,
    )

    assert torch.isfinite(loss)


def test_routing_loss_rejects_rank_three_row_with_mixed_items() -> None:
    with pytest.raises(ValueError, match="Mixed-item rows are not supported"):
        _routing_loss_for_grouping_inputs(
            sampled_batch_ids=torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]]),
            sampled_valid_mask=torch.tensor([[True, True, True, True], [True, True, True, True]]),
            rank_two=False,
        )


def test_routing_loss_ignores_mixed_batch_ids_in_invalid_sample_slots() -> None:
    loss = _routing_loss_for_grouping_inputs(
        sampled_batch_ids=torch.tensor([[0, 0, 9, 10], [2, 2, 3, 4]]),
        sampled_valid_mask=torch.tensor([[True, True, False, False], [True, True, False, False]]),
        rank_two=False,
    )

    assert torch.isfinite(loss)


def test_routing_loss_produces_encoder_gradients() -> None:
    torch.manual_seed(11)
    encoder = nn.Linear(4, NUM_HEADS * NUM_BITS, bias=False)
    sampled_inputs = torch.randn(1, 4, 4)
    sampled_queries = torch.randn(1, 4, NUM_HEADS * HEAD_SIZE)
    sampled_keys = torch.randn(1, 4, NUM_HEADS * HEAD_SIZE)
    batch_ids = torch.zeros(1, 4, dtype=torch.long)
    token_ids = torch.arange(4).view(1, 4)
    valid_mask = torch.ones(1, 4, dtype=torch.bool)
    logits = encoder(sampled_inputs)

    loss = QuarkAttention.alignment_uniformity_routing_loss(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        query_binary_logits=logits,
        key_binary_logits=logits,
        num_attn_heads=NUM_HEADS,
        num_bits=NUM_BITS,
        attn_head_size=HEAD_SIZE,
        collision_temperature=0.25,
        uniformity_weight=1.0,
        eps=1e-6,
        sampled_batch_ids=batch_ids,
        sampled_token_ids=token_ids,
        sampled_valid_mask=valid_mask,
        num_batch_rows=1,
    )
    loss.backward()

    assert encoder.weight.grad is not None
    assert torch.isfinite(encoder.weight.grad).all()


def test_forward_head_mask_zeroes_selected_head_output() -> None:
    attention = _attention()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    head_mask = torch.tensor([1.0, 0.0])

    output = attention(
        hidden_states=hidden_states,
        head_mask=head_mask,
        skip_auxiliary_sampling=True,
    )

    assert torch.allclose(
        output.hidden_states[..., HEAD_SIZE:],
        torch.zeros_like(output.hidden_states[..., HEAD_SIZE:]),
    )
    assert output.hidden_states[..., :HEAD_SIZE].abs().sum() > 0


def test_forward_valid_outputs_are_invariant_to_extra_right_padding() -> None:
    attention = _attention(logits=_static_logits()[:1])
    hidden_states = torch.randn(1, 6, HIDDEN_SIZE)
    padded_hidden_states = torch.cat(
        [hidden_states, torch.randn(1, 2, HIDDEN_SIZE) * 1000.0],
        dim=1,
    )
    attention_mask = torch.tensor([[True, True, True, True, True, True, False, False]])

    base_output = attention(
        hidden_states=hidden_states,
        skip_auxiliary_sampling=True,
    )
    padded_output = attention(
        hidden_states=padded_hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )

    assert torch.allclose(
        padded_output.hidden_states[:, :6],
        base_output.hidden_states,
        atol=1e-5,
    )
    assert torch.equal(padded_output.hidden_states[:, 6:], torch.zeros(1, 2, HIDDEN_SIZE))


def test_sorted_chunk_summary_zero_gate_matches_sorted_chunk() -> None:
    torch.manual_seed(123)
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    sorted_attention = _attention(config=_config(backend="sorted_chunk"))
    summary_attention = _attention(config=_config(backend="sorted_chunk_plus_chunk_summary"))
    summary_attention.load_state_dict(sorted_attention.state_dict(), strict=False)
    summary_attention.chunk_summary_residual_gate_logit.data.fill_(-30.0)

    sorted_output = sorted_attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )
    summary_output = summary_attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )

    assert torch.allclose(summary_output.hidden_states, sorted_output.hidden_states)


def test_projected_bucket_summary_path_parameters_receive_gradients() -> None:
    torch.manual_seed(321)
    attention = _attention(config=_config(backend="sorted_chunk_plus_bucket_summary_projected"))
    attention.train()
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    hidden_states.requires_grad_(True)

    output = attention(
        hidden_states=hidden_states,
        attention_mask=torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool),
        skip_auxiliary_sampling=True,
    )
    loss = output.hidden_states.square().mean()
    loss.backward()

    assert attention.bucket_global_summary_projection is not None
    assert attention.bucket_global_summary_projection.weight.grad is not None
    assert attention.projected_bucket_summary_residual_gate_logit.grad is not None


@pytest.mark.parametrize(
    "backend",
    (
        "sorted_chunk",
        "sorted_chunk_plus_chunk_summary",
        "sorted_chunk_plus_bucket_summary_projected",
    ),
)
def test_quark_attention_forward_shape_and_finite_outputs(backend: str) -> None:
    torch.manual_seed(7)
    attention = _attention(config=_config(backend=cast(Any, backend)))
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    hidden_states.requires_grad_(True)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    attention_mask[1, -2:] = False

    output = attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert output.buckets.shape == (BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH)
    assert torch.isfinite(output.hidden_states).all()
    assert torch.equal(output.hidden_states[1, -2:], torch.zeros(2, HIDDEN_SIZE))


def test_custom_reformer_encoder_exposes_routing_loss_only() -> None:
    torch.manual_seed(17)
    encoder = CustomReformerEncoder(_config(detach_samples=False))
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    hidden_states.requires_grad_(True)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)

    output = encoder(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
    )

    assert set(output.quark_objective_losses) == {"loss_attention_bucket_routing"}
    assert torch.isfinite(output.quark_objective_losses["loss_attention_bucket_routing"])
    assert len(output) == 3
