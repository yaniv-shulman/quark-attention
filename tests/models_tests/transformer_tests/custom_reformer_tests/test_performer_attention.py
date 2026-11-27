from functools import partial

import pytest
import torch
import torch.nn.functional as F

from quark_attention.models.transformer.custom_reformer.performer_attention import (
    FastAttention,
    PerformerAttention,
    PerformerSelfAttentionOutput,
    _gaussian_orthogonal_random_matrix,
    _orthogonal_matrix_chunk,
    _softmax_kernel,
    linear_attention,
)

BATCH_SIZE = 2
SEQUENCE_LENGTH = 10
HIDDEN_SIZE = 16
NUM_HEADS = 2
HEAD_SIZE = 8
NUM_FEATURES = 12


def _representative_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(31)

    hidden_states = 0.05 * torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    positions = torch.linspace(-1.0, 1.0, SEQUENCE_LENGTH).view(1, SEQUENCE_LENGTH, 1)
    feature_scales = torch.linspace(0.25, 1.25, HIDDEN_SIZE).view(1, 1, HIDDEN_SIZE)
    batch_offsets = torch.arange(BATCH_SIZE, dtype=torch.float32).view(BATCH_SIZE, 1, 1)
    hidden_states = hidden_states + positions * feature_scales + batch_offsets / 10.0

    valid_lengths = (SEQUENCE_LENGTH, SEQUENCE_LENGTH - 3)
    attention_mask = torch.zeros(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    for batch_idx, valid_length in enumerate(valid_lengths):
        attention_mask[batch_idx, :valid_length] = True
        hidden_states[batch_idx, valid_length:] = 0.0

    return hidden_states, attention_mask


def _attention() -> PerformerAttention:
    attention = PerformerAttention(
        dim=HIDDEN_SIZE,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE,
        nb_features=NUM_FEATURES,
        dropout=0.0,
        qkv_bias=False,
    )
    attention.eval()
    return attention


def test_performer_output_defaults_do_not_materialize_buckets() -> None:
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)

    output = PerformerSelfAttentionOutput(hidden_states=hidden_states)

    assert output.hidden_states is hidden_states
    assert output.buckets is None


def test_orthogonal_matrix_chunk_returns_orthonormal_rows() -> None:
    torch.manual_seed(3)

    matrix = _orthogonal_matrix_chunk(cols=5)

    assert matrix.shape == (5, 5)
    assert torch.allclose(matrix @ matrix.t(), torch.eye(5), atol=1e-5)


def test_orthogonal_matrix_chunk_rejects_non_positive_columns() -> None:
    with pytest.raises(ValueError, match="cols must be positive"):
        _orthogonal_matrix_chunk(cols=0)


def test_gaussian_orthogonal_random_matrix_shape_and_fixed_scaling() -> None:
    torch.manual_seed(5)

    matrix = _gaussian_orthogonal_random_matrix(
        nb_rows=7,
        nb_columns=4,
        scaling=1,
    )

    assert matrix.shape == (7, 4)
    assert torch.allclose(
        matrix.norm(dim=1),
        torch.full((7,), 2.0),
        atol=1e-5,
    )


def test_gaussian_orthogonal_random_matrix_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="positive"):
        _gaussian_orthogonal_random_matrix(nb_rows=0, nb_columns=4)

    with pytest.raises(ValueError, match="Invalid scaling"):
        _gaussian_orthogonal_random_matrix(nb_rows=4, nb_columns=4, scaling=2)


def test_softmax_kernel_returns_positive_finite_features() -> None:
    torch.manual_seed(7)
    data = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    projection_matrix = _gaussian_orthogonal_random_matrix(
        nb_rows=NUM_FEATURES,
        nb_columns=HEAD_SIZE,
    )

    query_features = _softmax_kernel(
        data,
        projection_matrix=projection_matrix,
        is_query=True,
    )
    key_features = _softmax_kernel(
        data,
        projection_matrix=projection_matrix,
        is_query=False,
    )

    assert query_features.shape == (
        BATCH_SIZE,
        NUM_HEADS,
        SEQUENCE_LENGTH,
        NUM_FEATURES,
    )
    assert key_features.shape == (BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    assert query_features.dtype == torch.float32
    assert key_features.dtype == torch.float32
    assert torch.isfinite(query_features).all()
    assert torch.isfinite(key_features).all()
    assert (query_features > 0).all()
    assert (key_features > 0).all()


def test_softmax_kernel_returns_float32_features_for_bf16_inputs() -> None:
    torch.manual_seed(8)
    data = torch.randn(
        BATCH_SIZE,
        NUM_HEADS,
        SEQUENCE_LENGTH,
        HEAD_SIZE,
        dtype=torch.bfloat16,
    )
    projection_matrix = _gaussian_orthogonal_random_matrix(
        nb_rows=NUM_FEATURES,
        nb_columns=HEAD_SIZE,
    ).to(torch.bfloat16)

    features = _softmax_kernel(
        data,
        projection_matrix=projection_matrix,
        is_query=True,
    )

    assert features.dtype == torch.float32
    assert features.shape == (BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    assert torch.isfinite(features).all()
    assert (features > 0).all()


def test_softmax_kernel_bf16_autocast_matches_fp32_path() -> None:
    torch.manual_seed(9)
    data = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    projection_matrix = _gaussian_orthogonal_random_matrix(
        nb_rows=NUM_FEATURES,
        nb_columns=HEAD_SIZE,
    )

    expected = _softmax_kernel(
        data,
        projection_matrix=projection_matrix,
        is_query=True,
    )

    with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16):
        actual = _softmax_kernel(
            data,
            projection_matrix=projection_matrix,
            is_query=True,
        )

    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_linear_attention_matches_direct_formula() -> None:
    torch.manual_seed(11)
    q = torch.rand(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    k = torch.rand(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)

    actual = linear_attention(q, k, v, eps=1e-6)

    context = torch.einsum("...nm,...ne->...me", k, v)
    denominator = torch.einsum("...nm,...m->...n", q, k.sum(dim=-2))
    expected = torch.einsum("...me,...nm,...n->...ne", context, q, 1.0 / (denominator + 1e-6))

    assert torch.allclose(actual, expected)


def test_linear_attention_returns_finite_float32_output_for_bf16_inputs() -> None:
    torch.manual_seed(12)
    q = torch.rand(
        BATCH_SIZE,
        NUM_HEADS,
        SEQUENCE_LENGTH,
        NUM_FEATURES,
        dtype=torch.bfloat16,
    )
    k = torch.rand(
        BATCH_SIZE,
        NUM_HEADS,
        SEQUENCE_LENGTH,
        NUM_FEATURES,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        BATCH_SIZE,
        NUM_HEADS,
        SEQUENCE_LENGTH,
        HEAD_SIZE,
        dtype=torch.bfloat16,
    )

    output = linear_attention(q, k, v, eps=1e-6)

    assert output.dtype == torch.float32
    assert output.shape == (BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    assert torch.isfinite(output).all()


def test_linear_attention_bf16_autocast_matches_fp32_path() -> None:
    torch.manual_seed(13)
    q = torch.rand(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    k = torch.rand(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, NUM_FEATURES)
    v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)

    expected = linear_attention(q, k, v, eps=1e-6)

    with torch.autocast(device_type=q.device.type, dtype=torch.bfloat16):
        actual = linear_attention(q, k, v, eps=1e-6)

    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_fast_attention_initializes_projection_buffer() -> None:
    torch.manual_seed(13)
    fast_attention = FastAttention(
        dim_heads=HEAD_SIZE,
        nb_features=NUM_FEATURES,
        ortho_scaling=0,
    )
    assert fast_attention.projection_matrix_tensor.shape == (NUM_FEATURES, HEAD_SIZE)
    assert torch.equal(fast_attention.state_dict()["projection_matrix"], fast_attention.projection_matrix_tensor)


def test_fast_attention_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="dim_heads must be positive"):
        FastAttention(dim_heads=0)

    with pytest.raises(ValueError, match="nb_features must be positive"):
        FastAttention(dim_heads=HEAD_SIZE, nb_features=0)


def test_performer_attention_allows_input_dim_not_divisible_by_heads() -> None:
    input_dim = 15
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, input_dim)
    attention = PerformerAttention(
        dim=input_dim,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE,
        nb_features=NUM_FEATURES,
        dropout=0.0,
        qkv_bias=False,
    )
    attention.eval()

    with torch.no_grad():
        output = attention(hidden_states=hidden_states)

    assert output.hidden_states.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        NUM_HEADS * HEAD_SIZE,
    )
    assert torch.isfinite(output.hidden_states).all()


def test_performer_attention_can_return_rectangular_inner_head_size() -> None:
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    attention = PerformerAttention(
        dim=HIDDEN_SIZE,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE + 1,
        nb_features=NUM_FEATURES,
        dropout=0.0,
        qkv_bias=False,
    )
    attention.eval()

    with torch.no_grad():
        output = attention(hidden_states=hidden_states)

    assert output.hidden_states.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        NUM_HEADS * (HEAD_SIZE + 1),
    )


def test_performer_attention_fused_projection_matches_separate_projection_reference() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    torch.manual_seed(41)
    q_weight = torch.randn(NUM_HEADS * HEAD_SIZE, HIDDEN_SIZE)
    k_weight = torch.randn(NUM_HEADS * HEAD_SIZE, HIDDEN_SIZE)
    v_weight = torch.randn(NUM_HEADS * HEAD_SIZE, HIDDEN_SIZE)

    with torch.no_grad():
        attention.to_qkv.weight.copy_(torch.cat([q_weight, k_weight, v_weight], dim=0))

        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

        q = F.linear(hidden_states, q_weight)
        k = F.linear(hidden_states, k_weight)
        v = F.linear(hidden_states, v_weight)

        q = q.view(BATCH_SIZE, SEQUENCE_LENGTH, NUM_HEADS, HEAD_SIZE).transpose(1, 2)
        k = k.view(BATCH_SIZE, SEQUENCE_LENGTH, NUM_HEADS, HEAD_SIZE).transpose(1, 2)
        v = v.view(BATCH_SIZE, SEQUENCE_LENGTH, NUM_HEADS, HEAD_SIZE).transpose(1, 2)

        mask = attention_mask[:, None, :, None].type_as(q)
        q = q * mask
        k = k * mask
        v = v * mask

        create_kernel = partial(
            _softmax_kernel,
            projection_matrix=attention.fast_attention.projection_matrix_tensor,
        )
        q = create_kernel(q, is_query=True) * mask
        k = create_kernel(k, is_query=False) * mask

        expected = linear_attention(q, k, v, eps=1e-6)
        expected = (
            (expected * mask)
            .transpose(1, 2)
            .reshape(
                BATCH_SIZE,
                SEQUENCE_LENGTH,
                HIDDEN_SIZE,
            )
        )

    assert torch.allclose(output.hidden_states, expected, atol=1e-6)


def test_performer_attention_forward_without_mask_returns_expected_shape() -> None:
    hidden_states, _ = _representative_batch()
    attention = _attention()

    with torch.no_grad():
        output = attention(hidden_states=hidden_states)

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert output.buckets is None
    assert torch.isfinite(output.hidden_states).all()


def test_performer_attention_mask_zeroes_padded_query_outputs() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert torch.allclose(
        output.hidden_states[~attention_mask],
        torch.zeros_like(output.hidden_states[~attention_mask]),
    )
    assert output.hidden_states[attention_mask].abs().sum() > 0


def test_performer_attention_head_mask_zeroes_selected_head_output() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()
    head_mask = torch.tensor([1.0, 0.0]).view(1, NUM_HEADS, 1, 1, 1)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

    assert torch.allclose(
        output.hidden_states[..., HEAD_SIZE:],
        torch.zeros_like(output.hidden_states[..., HEAD_SIZE:]),
    )
    assert output.hidden_states[..., :HEAD_SIZE].abs().sum() > 0


def test_performer_attention_mask_excludes_padded_keys_and_values() -> None:
    hidden_states, attention_mask = _representative_batch()
    perturbed_hidden_states = hidden_states.clone()
    perturbed_hidden_states[~attention_mask] = 1000.0
    attention = _attention()

    with torch.no_grad():
        reference_output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        perturbed_output = attention(
            hidden_states=perturbed_hidden_states,
            attention_mask=attention_mask,
        )

    assert torch.allclose(
        perturbed_output.hidden_states[attention_mask],
        reference_output.hidden_states[attention_mask],
        atol=1e-5,
    )


def test_performer_attention_backward_produces_finite_gradients() -> None:
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.clone().requires_grad_(True)
    attention = _attention()
    attention.train()

    output = attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
    )
    loss = output.hidden_states[attention_mask].pow(2).mean()
    loss.backward()

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    assert hidden_states.grad[attention_mask].abs().sum() > 0
    assert attention.to_qkv.weight.grad is not None
    assert torch.isfinite(attention.to_qkv.weight.grad).all()
