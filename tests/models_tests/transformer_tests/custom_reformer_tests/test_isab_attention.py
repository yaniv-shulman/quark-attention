import torch
import torch.nn.functional as F

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigCustomReformerEncoder,
)
from quark_attention.models.transformer.custom_reformer.isab_attention import (
    ISABAttention,
    ISABSelfAttentionOutput,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
)

BATCH_SIZE = 2
SEQUENCE_LENGTH = 7
HIDDEN_SIZE = 12
NUM_HEADS = 3
HEAD_SIZE = 4
NUM_INDUCING_POINTS = 5


def _representative_batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(211)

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


def _attention() -> ISABAttention:
    attention = ISABAttention(
        dim=HIDDEN_SIZE,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE,
        num_inducing_points=NUM_INDUCING_POINTS,
        dropout=0.0,
        qkv_bias=False,
    )
    attention.eval()
    return attention


def _split_heads(x: torch.Tensor, *, batch_size: int, sequence_length: int) -> torch.Tensor:
    return x.view(batch_size, sequence_length, NUM_HEADS, HEAD_SIZE).transpose(1, 2)


def _merge_heads(x: torch.Tensor, *, batch_size: int, sequence_length: int) -> torch.Tensor:
    return x.transpose(1, 2).reshape(batch_size, sequence_length, NUM_HEADS * HEAD_SIZE)


def _projected_attention_reference(
    query_states: torch.Tensor,
    key_value_states: torch.Tensor,
    attention: ISABAttention,
    *,
    stage_name: str,
    key_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    stage = getattr(attention, stage_name)
    batch_size, query_length = query_states.shape[:2]
    key_length = key_value_states.shape[1]

    q = stage.to_q(query_states)
    k, v = stage.to_kv(key_value_states).chunk(2, dim=-1)

    q = _split_heads(q, batch_size=batch_size, sequence_length=query_length)
    k = _split_heads(k, batch_size=batch_size, sequence_length=key_length)
    v = _split_heads(v, batch_size=batch_size, sequence_length=key_length)

    attn_mask = None
    if key_mask is not None:
        key_scale = key_mask[:, None, :, None].type_as(k)
        k = k * key_scale
        v = v * key_scale
        attn_mask = torch.zeros(
            batch_size,
            1,
            1,
            key_length,
            device=q.device,
            dtype=q.dtype,
        )
        attn_mask = attn_mask.masked_fill(
            ~key_mask[:, None, None, :],
            torch.finfo(q.dtype).min,
        )

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return _merge_heads(out, batch_size=batch_size, sequence_length=query_length)


def _reference_isab_attention(
    hidden_states: torch.Tensor,
    attention: ISABAttention,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, sequence_length = hidden_states.shape[:2]
    inducing_queries = attention.inducing_points.unsqueeze(0).expand(batch_size, -1, -1)
    induced_states = _projected_attention_reference(
        query_states=inducing_queries,
        key_value_states=hidden_states,
        attention=attention,
        stage_name="inducing_attention",
        key_mask=attention_mask,
    )
    expected = _projected_attention_reference(
        query_states=hidden_states,
        key_value_states=induced_states,
        attention=attention,
        stage_name="node_attention",
    )

    if attention_mask is not None:
        expected = expected * attention_mask[:, :, None].type_as(expected)

    return expected.reshape(batch_size, sequence_length, NUM_HEADS * HEAD_SIZE)


def test_isab_output_defaults_do_not_materialize_buckets() -> None:
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)

    output = ISABSelfAttentionOutput(hidden_states=hidden_states)

    assert output.hidden_states is hidden_states
    assert output.buckets is None


def test_isab_attention_forward_returns_expected_shape() -> None:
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


def test_isab_attention_matches_reference_implementation() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = _attention()

    with torch.no_grad():
        actual = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        ).hidden_states
        expected = _reference_isab_attention(
            hidden_states=hidden_states,
            attention=attention,
            attention_mask=attention_mask,
        )

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_isab_attention_mask_zeroes_padded_query_outputs() -> None:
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


def test_isab_attention_mask_excludes_padded_keys_and_values() -> None:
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


def test_isab_attention_head_mask_zeroes_selected_head_output() -> None:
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


def test_isab_attention_backward_produces_finite_gradients() -> None:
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
    assert attention.inducing_points.grad is not None
    assert torch.isfinite(attention.inducing_points.grad).all()

    for parameter in attention.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_isab_attention_bf16_autocast_smoke() -> None:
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


def test_custom_reformer_encoder_accepts_isab_attention_type() -> None:
    torch.manual_seed(213)
    config = ConfigCustomReformerEncoder(
        attn_layers=["isab"],
        hidden_size=HIDDEN_SIZE,
        feed_forward_size=2 * HIDDEN_SIZE,
        hidden_dropout_prob=0.0,
        config_attention=ConfigAttention(
            attn_head_size=HEAD_SIZE,
            num_attn_heads=NUM_HEADS,
            isab_num_inducing_points=NUM_INDUCING_POINTS,
            attn_probs_dropout_prob=0.0,
        ),
    )
    encoder = CustomReformerEncoder(config)
    encoder.eval()
    self_attention = encoder.layers[0].attention.self_attention
    assert isinstance(self_attention, ISABAttention)
    assert self_attention.num_inducing_points == NUM_INDUCING_POINTS
    hidden_states, attention_mask = _representative_batch()

    with torch.no_grad():
        output = encoder(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, 2 * HIDDEN_SIZE)
    assert torch.isfinite(output.hidden_states).all()
