import torch
import torch.nn.functional as F

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigCustomReformerEncoder,
)
from quark_attention.models.transformer.custom_reformer.efficient_attention import (
    EfficientAttention,
    EfficientAttentionOutput,
    softmax_efficient_attention,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
)

BATCH_SIZE = 2
SEQUENCE_LENGTH = 7
HIDDEN_SIZE = 12
NUM_HEADS = 3
HEAD_SIZE = 4


def _representative_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(307)

    hidden_states = 0.05 * torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    positions = torch.linspace(-1.0, 1.0, SEQUENCE_LENGTH).view(1, SEQUENCE_LENGTH, 1)
    feature_scales = torch.linspace(0.2, 1.1, HIDDEN_SIZE).view(1, 1, HIDDEN_SIZE)
    batch_offsets = torch.arange(BATCH_SIZE, dtype=torch.float32).view(BATCH_SIZE, 1, 1)
    hidden_states = hidden_states + positions * feature_scales + batch_offsets / 10.0

    valid_lengths = (SEQUENCE_LENGTH, SEQUENCE_LENGTH - 2)
    attention_mask = torch.zeros(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    for batch_idx, valid_length in enumerate(valid_lengths):
        attention_mask[batch_idx, :valid_length] = True
        hidden_states[batch_idx, valid_length:] = 0.0

    return hidden_states, attention_mask


def _attention() -> EfficientAttention:
    attention = EfficientAttention(
        dim=HIDDEN_SIZE,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE,
        dropout=0.0,
        qkv_bias=False,
    )
    attention.eval()
    return attention


def _reference_efficient_attention(
    hidden_states: torch.Tensor,
    attention: EfficientAttention,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, sequence_length = hidden_states.shape[:2]
    q_weight, k_weight, v_weight = attention.to_qkv.weight.chunk(3, dim=0)

    q = F.linear(hidden_states, q_weight)
    k = F.linear(hidden_states, k_weight)
    v = F.linear(hidden_states, v_weight)

    q = q.view(batch_size, sequence_length, NUM_HEADS, HEAD_SIZE).transpose(1, 2)
    k = k.view(batch_size, sequence_length, NUM_HEADS, HEAD_SIZE).transpose(1, 2)
    v = v.view(batch_size, sequence_length, NUM_HEADS, HEAD_SIZE).transpose(1, 2)

    expected = softmax_efficient_attention(
        q=q,
        k=k,
        v=v,
        attention_mask=attention_mask,
    )

    if attention_mask is not None:
        expected = expected * attention_mask[:, None, :, None].type_as(expected)

    return expected.transpose(1, 2).reshape(
        batch_size,
        sequence_length,
        NUM_HEADS * HEAD_SIZE,
    )


def test_efficient_attention_output_defaults_do_not_materialize_buckets() -> None:
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)

    output = EfficientAttentionOutput(hidden_states=hidden_states)

    assert output.hidden_states is hidden_states
    assert output.buckets is None


def test_softmax_efficient_attention_matches_direct_formula() -> None:
    torch.manual_seed(311)
    q = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    k = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    v = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    attention_mask[1, -2:] = False

    actual = softmax_efficient_attention(
        q=q,
        k=k,
        v=v,
        attention_mask=attention_mask,
    )

    q_norm = torch.softmax(q.float(), dim=-1)
    k_masked = k.float().masked_fill(
        ~attention_mask[:, None, :, None],
        torch.finfo(torch.float32).min,
    )
    k_norm = torch.softmax(k_masked, dim=-2)
    k_norm = k_norm * attention_mask[:, None, :, None].float()
    v_masked = v.float() * attention_mask[:, None, :, None].float()
    context = torch.einsum("...nd,...ne->...de", k_norm, v_masked)
    expected = torch.einsum("...nd,...de->...ne", q_norm, context)

    assert actual.dtype == torch.float32
    assert torch.allclose(actual, expected)


def test_efficient_attention_forward_returns_expected_shape() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        NUM_HEADS * HEAD_SIZE,
    )
    assert output.buckets is None
    assert torch.isfinite(output.hidden_states).all()


def test_efficient_attention_matches_reference_implementation() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    torch.manual_seed(313)
    with torch.no_grad():
        attention.to_qkv.weight.copy_(torch.randn_like(attention.to_qkv.weight) * 0.1)
        actual = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        ).hidden_states
        expected = _reference_efficient_attention(
            hidden_states=hidden_states,
            attention=attention,
            attention_mask=attention_mask,
        )

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_efficient_attention_mask_zeroes_padded_query_outputs() -> None:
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


def test_efficient_attention_mask_excludes_padded_keys_and_values() -> None:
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


def test_efficient_attention_head_mask_zeroes_selected_head_output() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()
    head_mask = torch.tensor([1.0, 0.0, 1.0]).view(1, NUM_HEADS, 1, 1, 1)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

    assert torch.allclose(
        output.hidden_states[..., HEAD_SIZE : 2 * HEAD_SIZE],
        torch.zeros_like(output.hidden_states[..., HEAD_SIZE : 2 * HEAD_SIZE]),
    )
    assert output.hidden_states[..., :HEAD_SIZE].abs().sum() > 0
    assert output.hidden_states[..., 2 * HEAD_SIZE :].abs().sum() > 0


def test_efficient_attention_backward_produces_finite_gradients() -> None:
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
    assert attention.to_qkv.weight.grad is not None
    assert torch.isfinite(attention.to_qkv.weight.grad).all()


def test_efficient_attention_bf16_autocast_smoke() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    with torch.autocast(device_type=hidden_states.device.type, dtype=torch.bfloat16):
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.dtype == torch.bfloat16
    assert output.hidden_states.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        NUM_HEADS * HEAD_SIZE,
    )
    assert torch.isfinite(output.hidden_states).all()


def test_custom_reformer_encoder_accepts_efficient_attention_type() -> None:
    torch.manual_seed(317)
    config = ConfigCustomReformerEncoder(
        attn_layers=["efficient_attention"],
        hidden_size=HIDDEN_SIZE,
        feed_forward_size=2 * HIDDEN_SIZE,
        hidden_dropout_prob=0.0,
        config_attention=ConfigAttention(
            attn_head_size=HEAD_SIZE,
            num_attn_heads=NUM_HEADS,
            attn_probs_dropout_prob=0.0,
        ),
    )
    encoder = CustomReformerEncoder(config)
    encoder.eval()
    hidden_states, attention_mask = _representative_batch()

    with torch.no_grad():
        output = encoder(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, 2 * HIDDEN_SIZE)
    assert torch.isfinite(output.hidden_states).all()
