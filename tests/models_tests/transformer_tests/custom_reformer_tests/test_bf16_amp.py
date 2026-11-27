import pytest
import torch

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigLshAttention,
    ConfigQuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
    ReformerLayer,
)
from quark_attention.models.transformer.custom_reformer.performer_attention import (
    PerformerAttention,
)

BATCH_SIZE = 2
SEQUENCE_LENGTH = 8
HIDDEN_SIZE = 16
NUM_HEADS = 2
HEAD_SIZE = 8
CHUNK_LENGTH = 4
FEED_FORWARD_SIZE = 32
NUM_FEATURES = 12


# CUDA BF16 is the intended mixed-precision validation target. CPU BF16 autocast is only a smoke-test fallback for
# development environments without CUDA BF16.
def _bf16_amp_device() -> torch.device:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.device("cuda")

    device = torch.device("cpu")

    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            probe = torch.randn(2, 2, device=device) @ torch.randn(2, 2, device=device)
    except RuntimeError as exc:
        pytest.skip(f"BF16 autocast is not available on CPU: {exc}")

    if not torch.isfinite(probe).all():
        pytest.skip("BF16 autocast CPU probe produced non-finite values.")

    return device


def _is_autocast_enabled(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled())
        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())
        return False


@pytest.fixture
def bf16_device() -> torch.device:
    return _bf16_amp_device()


def _attention_config(attention_type: str) -> ConfigAttention:
    bucket_config: ConfigBucketAttention | None = None

    if attention_type == "lsh":
        bucket_config = ConfigBucketAttention(
            num_chunks_before=1,
            num_chunks_after=1,
            config_lsh_attention=ConfigLshAttention(
                num_buckets=4,
                num_hashes=2,
            ),
        )
    elif attention_type == "quark":
        bucket_config = ConfigBucketAttention(
            num_chunks_before=1,
            num_chunks_after=1,
            config_quark_attention=ConfigQuarkAttention(
                attention_bucket_routing_loss_weight=1.0,
                num_bits=2,
                num_samples=8,
                encoder_dropout_prob=0.0,
            ),
        )
    elif attention_type != "performer":
        raise ValueError(f"Unsupported attention type: {attention_type}")

    return ConfigAttention(
        attn_head_size=HEAD_SIZE,
        attn_chunk_length=CHUNK_LENGTH,
        attn_seed=19,
        attn_probs_dropout_prob=0.0,
        num_attn_heads=NUM_HEADS,
        attn_chunk_size_feed_forward=0,
        config_bucket_attention=bucket_config,
    )


def _encoder_config(attention_type: str) -> ConfigCustomReformerEncoder:
    return ConfigCustomReformerEncoder(
        attn_layers=[attention_type],
        feed_forward_size=FEED_FORWARD_SIZE,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=HIDDEN_SIZE,
        layer_norm_eps=1e-12,
        max_sequence_length=SEQUENCE_LENGTH,
        config_attention=_attention_config(attention_type),
        chunk_size_feed_forward=0,
    )


def _representative_batch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(213)
    hidden_states = 0.05 * torch.randn(
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        HIDDEN_SIZE,
        device=device,
    )
    positions = torch.linspace(-1.0, 1.0, SEQUENCE_LENGTH, device=device).view(
        1,
        SEQUENCE_LENGTH,
        1,
    )
    feature_scales = torch.linspace(0.25, 1.25, HIDDEN_SIZE, device=device).view(
        1,
        1,
        HIDDEN_SIZE,
    )
    hidden_states = hidden_states + positions * feature_scales

    attention_mask = torch.ones(
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        dtype=torch.bool,
        device=device,
    )
    attention_mask[1, -2:] = False
    hidden_states[~attention_mask] = 0.0
    return hidden_states, attention_mask


def _forward_encoder(
    encoder: CustomReformerEncoder,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
):
    return encoder(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        head_mask=[None] * len(encoder.layers),
    )


def _training_loss(output, attention_mask: torch.Tensor) -> torch.Tensor:
    loss: torch.Tensor = output.hidden_states[attention_mask].pow(2).mean()

    for value in output.quark_objective_losses.values():
        loss = loss + value

    return loss


def _assert_module_has_finite_nonzero_grad(module: torch.nn.Module) -> None:
    grads = [
        parameter.grad for parameter in module.parameters() if parameter.requires_grad and parameter.grad is not None
    ]

    assert grads
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert sum(float(grad.detach().abs().sum()) for grad in grads) > 0.0


def _assert_reversible_layer_grads_are_finite_and_nonzero(
    encoder: CustomReformerEncoder,
) -> None:
    for layer in encoder.layers:
        assert isinstance(layer, ReformerLayer)
        _assert_module_has_finite_nonzero_grad(layer.attention)
        _assert_module_has_finite_nonzero_grad(layer.feed_forward)


def _assert_quark_auxiliary_losses_are_finite(output) -> None:
    assert output.quark_objective_losses
    assert all(torch.isfinite(value) for value in output.quark_objective_losses.values())


@pytest.mark.parametrize("attention_type", ("lsh", "quark", "performer"))
def test_bf16_amp_encoder_inference_smoke(
    attention_type: str,
    bf16_device: torch.device,
) -> None:
    hidden_states, attention_mask = _representative_batch(bf16_device)
    encoder = CustomReformerEncoder(_encoder_config(attention_type)).to(bf16_device)
    encoder.eval()

    with (
        torch.no_grad(),
        torch.autocast(
            device_type=bf16_device.type,
            dtype=torch.bfloat16,
        ),
    ):
        output = _forward_encoder(
            encoder=encoder,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        2 * HIDDEN_SIZE,
    )
    assert torch.isfinite(output.hidden_states).all()


@pytest.mark.parametrize("attention_type", ("lsh", "quark", "performer"))
def test_bf16_amp_encoder_training_smoke(
    attention_type: str,
    bf16_device: torch.device,
) -> None:
    hidden_states, attention_mask = _representative_batch(bf16_device)
    encoder = CustomReformerEncoder(_encoder_config(attention_type)).to(bf16_device)
    encoder.train()
    inputs = hidden_states.clone().requires_grad_(True)

    with torch.autocast(device_type=bf16_device.type, dtype=torch.bfloat16):
        output = _forward_encoder(
            encoder=encoder,
            hidden_states=inputs,
            attention_mask=attention_mask,
        )
        assert torch.isfinite(output.hidden_states).all()
        loss = _training_loss(output, attention_mask)

    assert torch.isfinite(loss)

    if attention_type == "quark":
        _assert_quark_auxiliary_losses_are_finite(output)

    loss.backward()
    _assert_reversible_layer_grads_are_finite_and_nonzero(encoder)


@pytest.mark.parametrize("attention_type", ("lsh", "quark", "performer"))
def test_bf16_amp_encoder_two_training_steps_smoke(
    attention_type: str,
    bf16_device: torch.device,
) -> None:
    hidden_states, attention_mask = _representative_batch(bf16_device)
    encoder = CustomReformerEncoder(_encoder_config(attention_type)).to(bf16_device)
    encoder.train()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=1e-3)

    for step in range(2):
        optimizer.zero_grad()
        inputs = hidden_states.clone().requires_grad_(True)

        with torch.autocast(device_type=bf16_device.type, dtype=torch.bfloat16):
            output = _forward_encoder(
                encoder=encoder,
                hidden_states=inputs,
                attention_mask=attention_mask,
            )
            assert torch.isfinite(output.hidden_states).all()
            loss = _training_loss(output, attention_mask)

        assert torch.isfinite(loss)
        loss.backward()
        _assert_reversible_layer_grads_are_finite_and_nonzero(encoder)
        optimizer.step()


def test_bf16_amp_reversible_backward_replays_under_autocast(
    bf16_device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden_states, attention_mask = _representative_batch(bf16_device)
    encoder = CustomReformerEncoder(_encoder_config("performer")).to(bf16_device)
    encoder.train()
    inputs = hidden_states.clone().requires_grad_(True)

    with torch.autocast(device_type=bf16_device.type, dtype=torch.bfloat16):
        output = _forward_encoder(
            encoder=encoder,
            hidden_states=inputs,
            attention_mask=attention_mask,
        )
        loss = _training_loss(output, attention_mask)

    observed_autocast_states: list[bool] = []
    layer = encoder.layers[0]
    assert isinstance(layer, ReformerLayer)
    feed_forward = layer.feed_forward
    original_forward = feed_forward.forward

    def recording_forward(attention_output: torch.Tensor) -> torch.Tensor:
        observed_autocast_states.append(_is_autocast_enabled(bf16_device.type))
        return original_forward(attention_output)

    monkeypatch.setattr(feed_forward, "forward", recording_forward)

    loss.backward()

    assert observed_autocast_states
    assert all(observed_autocast_states)
    _assert_reversible_layer_grads_are_finite_and_nonzero(encoder)


def test_fp32_reversible_backward_replays_without_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cpu")
    hidden_states, attention_mask = _representative_batch(device)
    encoder = CustomReformerEncoder(_encoder_config("performer")).to(device)
    encoder.train()
    inputs = hidden_states.clone().requires_grad_(True)

    output = _forward_encoder(
        encoder=encoder,
        hidden_states=inputs,
        attention_mask=attention_mask,
    )
    loss = _training_loss(output, attention_mask)

    observed_autocast_states: list[bool] = []
    layer = encoder.layers[0]
    assert isinstance(layer, ReformerLayer)
    feed_forward = layer.feed_forward
    original_forward = feed_forward.forward

    def recording_forward(attention_output: torch.Tensor) -> torch.Tensor:
        observed_autocast_states.append(_is_autocast_enabled(device.type))
        return original_forward(attention_output)

    monkeypatch.setattr(feed_forward, "forward", recording_forward)

    loss.backward()

    assert observed_autocast_states
    assert not any(observed_autocast_states)
    _assert_reversible_layer_grads_are_finite_and_nonzero(encoder)


def test_bf16_amp_performer_attention_smoke(bf16_device: torch.device) -> None:
    hidden_states, attention_mask = _representative_batch(bf16_device)
    hidden_states = hidden_states.clone().requires_grad_(True)
    attention = PerformerAttention(
        dim=HIDDEN_SIZE,
        heads=NUM_HEADS,
        dim_head=HEAD_SIZE,
        nb_features=NUM_FEATURES,
        dropout=0.0,
        qkv_bias=False,
    ).to(bf16_device)
    attention.train()

    with torch.autocast(device_type=bf16_device.type, dtype=torch.bfloat16):
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        loss = output.hidden_states[attention_mask].pow(2).mean()

    assert torch.isfinite(loss)
    assert torch.isfinite(output.hidden_states).all()
    loss.backward()

    assert attention.to_qkv.weight.grad is not None
    assert torch.isfinite(attention.to_qkv.weight.grad).all()
    assert attention.to_qkv.weight.grad.abs().sum() > 0
