from typing import Optional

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
    QuarkAuxiliaryLayerSampleCache,
    QuarkAuxiliarySampleMetadata,
    ReformerEncoderOutput,
    _compute_quark_auxiliary_losses_from_recomputed_samples,
    _require_attention_config,
)
from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
)
from quark_attention.utils import tensorboard_logger

BATCH_SIZE = 2
SEQUENCE_LENGTH = 12
HIDDEN_SIZE = 16
NUM_HEADS = 2
HEAD_SIZE = 8
CHUNK_LENGTH = 4


def _attention_config(
    attention_type: str,
    *,
    quark_auxiliary_detach_samples: bool = True,
    share_routing_encoder: bool = True,
    attention_bucket_auto_uniformity: bool = False,
    attention_bucket_uniformity_weight: float = 1.0,
    attention_bucket_target_utilization: float = 0.5,
    attention_bucket_uniformity_controller_interval_steps: int = 100,
    attention_bucket_utilization_ema_decay: float = 0.95,
    attention_bucket_uniformity_controller_rate: float = 0.1,
    attention_bucket_uniformity_weight_min: float = 1e-4,
    attention_bucket_uniformity_weight_max: float = 100.0,
) -> ConfigAttention:
    bucket_config: Optional[ConfigBucketAttention] = None

    if attention_type == "lsh":
        bucket_config = ConfigBucketAttention(
            num_chunks_before=1,
            num_chunks_after=1,
            config_lsh_attention=ConfigLshAttention(num_buckets=8, num_hashes=2),
        )
    elif attention_type == "quark":
        bucket_config = ConfigBucketAttention(
            num_chunks_before=1,
            num_chunks_after=1,
            config_lsh_attention=ConfigLshAttention(num_buckets=8, num_hashes=2),
            config_quark_attention=ConfigQuarkAttention(
                attention_bucket_routing_loss_weight=1.0,
                num_bits=3,
                num_samples=8,
                min_samples_per_batch_item=2,
                encoder_dropout_prob=0.0,
                quark_auxiliary_detach_samples=quark_auxiliary_detach_samples,
                share_routing_encoder=share_routing_encoder,
                attention_bucket_uniformity_weight=(attention_bucket_uniformity_weight),
                attention_bucket_auto_uniformity=attention_bucket_auto_uniformity,
                attention_bucket_target_utilization=(attention_bucket_target_utilization),
                attention_bucket_uniformity_controller_interval_steps=(
                    attention_bucket_uniformity_controller_interval_steps
                ),
                attention_bucket_utilization_ema_decay=(attention_bucket_utilization_ema_decay),
                attention_bucket_uniformity_controller_rate=(attention_bucket_uniformity_controller_rate),
                attention_bucket_uniformity_weight_min=(attention_bucket_uniformity_weight_min),
                attention_bucket_uniformity_weight_max=(attention_bucket_uniformity_weight_max),
            ),
        )

    return ConfigAttention(
        attn_head_size=HEAD_SIZE,
        attn_chunk_length=CHUNK_LENGTH,
        attn_seed=17,
        attn_probs_dropout_prob=0.0,
        num_attn_heads=NUM_HEADS,
        attn_chunk_size_feed_forward=0,
        config_bucket_attention=bucket_config,
    )


def _encoder_config(
    attention_type: str,
    *,
    quark_auxiliary_detach_samples: bool = True,
    share_routing_encoder: bool = True,
    num_layers: int = 1,
    attention_bucket_auto_uniformity: bool = False,
    attention_bucket_uniformity_weight: float = 1.0,
    attention_bucket_target_utilization: float = 0.5,
    attention_bucket_uniformity_controller_interval_steps: int = 100,
    attention_bucket_utilization_ema_decay: float = 0.95,
    attention_bucket_uniformity_controller_rate: float = 0.1,
    attention_bucket_uniformity_weight_min: float = 1e-4,
    attention_bucket_uniformity_weight_max: float = 100.0,
) -> ConfigCustomReformerEncoder:
    return ConfigCustomReformerEncoder(
        attn_layers=[attention_type] * num_layers,
        feed_forward_size=32,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=HIDDEN_SIZE,
        layer_norm_eps=1e-12,
        max_sequence_length=SEQUENCE_LENGTH,
        config_attention=_attention_config(
            attention_type=attention_type,
            quark_auxiliary_detach_samples=quark_auxiliary_detach_samples,
            share_routing_encoder=share_routing_encoder,
            attention_bucket_auto_uniformity=attention_bucket_auto_uniformity,
            attention_bucket_uniformity_weight=attention_bucket_uniformity_weight,
            attention_bucket_target_utilization=attention_bucket_target_utilization,
            attention_bucket_uniformity_controller_interval_steps=(
                attention_bucket_uniformity_controller_interval_steps
            ),
            attention_bucket_utilization_ema_decay=(attention_bucket_utilization_ema_decay),
            attention_bucket_uniformity_controller_rate=(attention_bucket_uniformity_controller_rate),
            attention_bucket_uniformity_weight_min=(attention_bucket_uniformity_weight_min),
            attention_bucket_uniformity_weight_max=(attention_bucket_uniformity_weight_max),
        ),
    )


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(19)
    hidden_states = torch.randn(BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    attention_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)
    attention_mask[1, -3:] = False
    hidden_states[~attention_mask] = 0.0
    return hidden_states, attention_mask


def _quark_attention_module(encoder: CustomReformerEncoder, *, layer_id: int = 0) -> QuarkAttention:
    layer = encoder.layers[layer_id]
    self_attention = layer.attention.self_attention
    assert isinstance(self_attention, QuarkAttention)
    return self_attention


def _sample_cache(
    *,
    encoder: CustomReformerEncoder,
) -> QuarkAuxiliaryLayerSampleCache:
    quark_attention = _quark_attention_module(encoder)
    return QuarkAuxiliaryLayerSampleCache(
        layer_idx=0,
        quark_attention=quark_attention,
        sampled_queries=torch.randn(1, 4, HIDDEN_SIZE),
        sampled_keys=torch.randn(1, 4, HIDDEN_SIZE),
        sampled_routing_inputs=torch.randn(1, 4, HIDDEN_SIZE),
        sampled_batch_ids=torch.zeros(1, 4, dtype=torch.long),
        sampled_token_ids=torch.arange(4).view(1, 4),
        sampled_valid_mask=torch.ones(1, 4, dtype=torch.bool),
        sampled_num_batch_rows=1,
        sampled_full_bucket_ids=None,
        sampled_forward_bucket_ids=None,
        sampled_forward_valid_bucket_counts=None,
        sampled_token_id_sequence_length=None,
    )


def _store_sample_cache_on_quark_attention(
    *,
    encoder: CustomReformerEncoder,
    sample_cache: QuarkAuxiliaryLayerSampleCache,
) -> None:
    """
    Copy a synthetic sample cache onto the encoder's first QuARK layer.

    Args:
        encoder: Encoder that owns the target QuARK layer.
        sample_cache: Synthetic sample cache to expose through the layer fields.
    """
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = sample_cache.sampled_queries
    quark_attention.sampled_keys = sample_cache.sampled_keys
    quark_attention.sampled_routing_inputs = sample_cache.sampled_routing_inputs
    quark_attention.sampled_batch_ids = sample_cache.sampled_batch_ids
    quark_attention.sampled_token_ids = sample_cache.sampled_token_ids
    quark_attention.sampled_valid_mask = sample_cache.sampled_valid_mask
    quark_attention.sampled_num_batch_rows = sample_cache.sampled_num_batch_rows
    quark_attention.sampled_full_bucket_ids = sample_cache.sampled_full_bucket_ids
    quark_attention.sampled_forward_bucket_ids = sample_cache.sampled_forward_bucket_ids
    quark_attention.sampled_forward_valid_bucket_counts = sample_cache.sampled_forward_valid_bucket_counts
    quark_attention.sampled_token_id_sequence_length = sample_cache.sampled_token_id_sequence_length


def test_require_attention_config_fails_fast_when_missing() -> None:
    config = ConfigCustomReformerEncoder(
        attn_layers=["performer"],
        hidden_size=HIDDEN_SIZE,
        max_sequence_length=SEQUENCE_LENGTH,
        config_attention=None,
    )

    with pytest.raises(ValueError, match="config_attention"):
        _require_attention_config(config=config)


@pytest.mark.parametrize(
    "attention_type",
    (
        "lsh",
        "performer",
        "linear_transformer",
        "isab",
        "efficient_attention",
        "quark",
    ),
)
def test_custom_reformer_encoder_forward_backward_is_finite(
    attention_type: str,
) -> None:
    hidden_states, attention_mask = _batch()
    hidden_states.requires_grad_(True)
    encoder = CustomReformerEncoder(_encoder_config(attention_type=attention_type))
    encoder.train()

    output = encoder(hidden_states=hidden_states, attention_mask=attention_mask)
    loss = output.hidden_states.square().mean()

    for auxiliary_loss in output.quark_objective_losses.values():
        loss = loss + auxiliary_loss

    loss.backward()

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, 2 * HIDDEN_SIZE)
    assert torch.isfinite(output.hidden_states).all()
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def test_quark_encoder_output_exposes_only_routing_objective() -> None:
    hidden_states, attention_mask = _batch()
    hidden_states.requires_grad_(True)
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    encoder.train()

    output: ReformerEncoderOutput = encoder(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
    )

    assert set(output.quark_objective_losses) == {"loss_attention_bucket_routing"}
    assert torch.isfinite(output.quark_objective_losses["loss_attention_bucket_routing"])
    assert len(output) == 3


def test_quark_encoder_returns_zero_routing_loss_when_no_rows_are_eligible() -> None:
    hidden_states, attention_mask = _batch()
    hidden_states.requires_grad_(True)
    one_valid_token_per_row_mask = torch.zeros_like(attention_mask)
    one_valid_token_per_row_mask[:, 0] = True
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    encoder.train()

    with pytest.warns(RuntimeWarning, match="no eligible rows"):
        output = encoder(
            hidden_states=hidden_states,
            attention_mask=one_valid_token_per_row_mask,
        )

    routing_loss = output.quark_objective_losses["loss_attention_bucket_routing"]
    assert routing_loss.shape == ()
    assert torch.equal(routing_loss, torch.tensor(0.0, device=hidden_states.device))


def test_recomputed_quark_auxiliary_loss_is_finite_and_differentiable() -> None:
    torch.manual_seed(23)
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    assert encoder.quark_auxiliary_settings is not None
    assert encoder.quark_encoder is not None

    sampled_queries = torch.randn(1, 4, NUM_HEADS * HEAD_SIZE)
    sampled_keys = torch.randn(1, 4, NUM_HEADS * HEAD_SIZE)
    sampled_routing_inputs = torch.randn(1, 4, HIDDEN_SIZE, requires_grad=True)
    metadata = QuarkAuxiliarySampleMetadata(
        sampled_batch_ids=torch.zeros(1, 4, dtype=torch.long),
        sampled_token_ids=torch.arange(4).view(1, 4),
        sampled_valid_mask=torch.ones(1, 4, dtype=torch.bool),
        sampled_num_batch_rows=1,
    )

    loss = _compute_quark_auxiliary_losses_from_recomputed_samples(
        quark_encoder=encoder.quark_encoder,
        quark_auxiliary_settings=encoder.quark_auxiliary_settings,
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        sampled_routing_inputs=sampled_routing_inputs,
        metadata=metadata,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert sampled_routing_inputs.grad is not None
    assert torch.isfinite(sampled_routing_inputs.grad).all()


@pytest.mark.parametrize(
    ("field_name", "error_pattern"),
    (
        ("sampled_queries", "sampled_queries.*layer 0"),
        ("sampled_keys", "sampled_keys.*layer 0"),
        ("sampled_routing_inputs", "sampled_routing_inputs.*layer 0"),
    ),
)
def test_quark_auxiliary_sample_cache_missing_required_sample_tensor_fails(
    field_name: str,
    error_pattern: str,
) -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    cache = _sample_cache(encoder=encoder)._replace(**{field_name: None})

    with pytest.raises(RuntimeError, match=error_pattern):
        encoder._validate_quark_auxiliary_layer_samples(cache)


@pytest.mark.parametrize(
    ("field_name", "error_pattern"),
    (
        ("sampled_batch_ids", "sampled_batch_ids.*layer 0"),
        ("sampled_token_ids", "sampled_token_ids.*layer 0"),
        ("sampled_valid_mask", "sampled_valid_mask.*layer 0"),
        ("sampled_num_batch_rows", "sampled_num_batch_rows.*layer 0"),
    ),
)
def test_quark_auxiliary_sample_cache_missing_required_metadata_fails(
    field_name: str,
    error_pattern: str,
) -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    cache = _sample_cache(encoder=encoder)._replace(**{field_name: None})

    with pytest.raises(RuntimeError, match=error_pattern):
        encoder._validate_quark_auxiliary_layer_samples(cache)


def test_compute_quark_auxiliary_losses_fails_when_sampled_queries_missing() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = None
    quark_attention.sampled_keys = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_routing_inputs = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.zeros(1, 4, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.arange(4).view(1, 4)
    quark_attention.sampled_valid_mask = torch.ones(1, 4, dtype=torch.bool)
    quark_attention.sampled_num_batch_rows = 1

    with pytest.raises(RuntimeError, match="sampled_queries.*layer 0"):
        encoder._compute_quark_auxiliary_losses()


def test_compute_quark_auxiliary_losses_fails_when_sampled_keys_missing() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_keys = None
    quark_attention.sampled_routing_inputs = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.zeros(1, 4, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.arange(4).view(1, 4)
    quark_attention.sampled_valid_mask = torch.ones(1, 4, dtype=torch.bool)
    quark_attention.sampled_num_batch_rows = 1

    with pytest.raises(RuntimeError, match="sampled_keys.*layer 0"):
        encoder._compute_quark_auxiliary_losses()


def test_compute_quark_auxiliary_losses_fails_when_routing_inputs_missing() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_keys = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_routing_inputs = None
    quark_attention.sampled_batch_ids = torch.zeros(1, 4, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.arange(4).view(1, 4)
    quark_attention.sampled_valid_mask = torch.ones(1, 4, dtype=torch.bool)
    quark_attention.sampled_num_batch_rows = 1

    with pytest.raises(RuntimeError, match="sampled_routing_inputs.*layer 0"):
        encoder._compute_quark_auxiliary_losses()


def test_compute_quark_auxiliary_losses_fails_when_metadata_missing() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_keys = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_routing_inputs = torch.randn(1, 4, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = None
    quark_attention.sampled_token_ids = torch.arange(4).view(1, 4)
    quark_attention.sampled_valid_mask = torch.ones(1, 4, dtype=torch.bool)
    quark_attention.sampled_num_batch_rows = 1

    with pytest.raises(RuntimeError, match="sampled_batch_ids.*layer 0"):
        encoder._compute_quark_auxiliary_losses()


def test_compute_quark_auxiliary_losses_preserves_explicit_empty_zero_loss() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
        )
    )
    quark_attention = _quark_attention_module(encoder)
    quark_attention.sampled_queries = torch.empty(0, 4, HIDDEN_SIZE)
    quark_attention.sampled_keys = torch.empty(0, 4, HIDDEN_SIZE)
    quark_attention.sampled_routing_inputs = torch.empty(0, 4, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.empty(0, 4, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.empty(0, 4, dtype=torch.long)
    quark_attention.sampled_valid_mask = torch.empty(0, 4, dtype=torch.bool)
    quark_attention.sampled_num_batch_rows = 2

    with pytest.warns(RuntimeWarning, match="no eligible rows"):
        losses = encoder._compute_quark_auxiliary_losses()

    assert set(losses) == {"loss_attention_bucket_routing"}
    assert torch.equal(losses["loss_attention_bucket_routing"], torch.tensor(0.0))
    assert int(encoder.quark_uniformity_controller_step) == 1


def test_auto_uniformity_update_requires_sampled_forward_bucket_ids() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=1,
        )
    )
    cache = _sample_cache(encoder=encoder)._replace(
        sampled_forward_valid_bucket_counts=torch.full(
            (1, NUM_HEADS),
            4,
            dtype=torch.long,
        ),
    )
    _store_sample_cache_on_quark_attention(encoder=encoder, sample_cache=cache)

    with pytest.raises(RuntimeError, match="sampled_forward_bucket_ids.*layer 0"):
        encoder._compute_quark_auxiliary_losses()


def test_auto_uniformity_update_requires_sampled_valid_token_counts() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=1,
        )
    )
    cache = _sample_cache(encoder=encoder)._replace(
        sampled_forward_bucket_ids=torch.zeros(
            1,
            NUM_HEADS,
            4,
            dtype=torch.long,
        ),
    )
    _store_sample_cache_on_quark_attention(encoder=encoder, sample_cache=cache)

    with pytest.raises(
        RuntimeError,
        match="sampled_forward_valid_bucket_counts.*layer 0",
    ):
        encoder._compute_quark_auxiliary_losses()


@pytest.mark.parametrize(
    ("field_name", "field_value", "error_pattern"),
    (
        (
            "sampled_forward_bucket_ids",
            torch.zeros(1, 4, dtype=torch.long),
            "sampled_forward_bucket_ids.*shape",
        ),
        (
            "sampled_batch_ids",
            torch.zeros(1, 5, dtype=torch.long),
            "sampled_batch_ids.*shape",
        ),
        (
            "sampled_token_ids",
            torch.zeros(1, 5, dtype=torch.long),
            "sampled_token_ids.*shape",
        ),
        (
            "sampled_valid_mask",
            torch.ones(1, 5, dtype=torch.bool),
            "sampled_valid_mask.*shape",
        ),
        (
            "sampled_forward_valid_bucket_counts",
            torch.ones(1, 1, dtype=torch.long),
            "sampled_forward_valid_bucket_counts.*shape",
        ),
    ),
)
def test_auto_uniformity_update_rejects_malformed_controller_metadata(
    field_name: str,
    field_value: torch.Tensor,
    error_pattern: str,
) -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=1,
        )
    )
    cache = _sample_cache(encoder=encoder)._replace(
        sampled_forward_bucket_ids=torch.zeros(
            1,
            NUM_HEADS,
            4,
            dtype=torch.long,
        ),
        sampled_forward_valid_bucket_counts=torch.full(
            (1, NUM_HEADS),
            4,
            dtype=torch.long,
        ),
    )
    cache = cache._replace(**{field_name: field_value})
    _store_sample_cache_on_quark_attention(encoder=encoder, sample_cache=cache)

    with pytest.raises(ValueError, match=error_pattern):
        encoder._compute_quark_auxiliary_losses()


def test_no_quantizer_state_dict_entries_remain() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))

    assert not any("quantizer" in key for key in encoder.state_dict())


def test_encoder_collects_layer_hidden_states_when_requested() -> None:
    hidden_states, attention_mask = _batch()
    encoder = CustomReformerEncoder(_encoder_config(attention_type="linear_transformer", num_layers=2))
    encoder.eval()

    with torch.no_grad():
        output = encoder(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    assert len(output.all_hidden_states) == 3
    assert output.all_hidden_states[0].shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        HIDDEN_SIZE,
    )
    assert output.all_hidden_states[-1].shape == (
        BATCH_SIZE,
        SEQUENCE_LENGTH,
        HIDDEN_SIZE,
    )
    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, 2 * HIDDEN_SIZE)


def test_quark_training_requires_grad_enabled_hidden_states() -> None:
    hidden_states, attention_mask = _batch()
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    encoder.train()

    with pytest.raises(RuntimeError, match="requires_grad"):
        encoder(hidden_states=hidden_states, attention_mask=attention_mask)


@pytest.mark.parametrize(
    "attention_layers",
    (
        ["quark", "quark"],
        ["lsh", "quark"],
        ["quark", "performer"],
    ),
)
def test_encoder_supports_multiple_and_mixed_reversible_layers(
    attention_layers: list[str],
) -> None:
    hidden_states, attention_mask = _batch()
    hidden_states.requires_grad_(True)
    config = _encoder_config(attention_type="quark")
    config.attn_layers = attention_layers
    encoder = CustomReformerEncoder(config)
    encoder.train()

    output = encoder(hidden_states=hidden_states, attention_mask=attention_mask)
    loss = output.hidden_states.square().mean()
    for auxiliary_loss in output.quark_objective_losses.values():
        loss = loss + auxiliary_loss
    loss.backward()

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, 2 * HIDDEN_SIZE)
    assert torch.isfinite(output.hidden_states).all()
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def test_quark_auxiliary_detach_samples_controls_upstream_gradient_flow() -> None:
    detached_hidden_states, attention_mask = _batch()
    detached_hidden_states.requires_grad_(True)
    detached_encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            quark_auxiliary_detach_samples=True,
        )
    )
    detached_encoder.train()

    detached_output = detached_encoder(
        hidden_states=detached_hidden_states,
        attention_mask=attention_mask,
    )
    detached_output.quark_objective_losses["loss_attention_bucket_routing"].backward()

    attached_hidden_states, attention_mask = _batch()
    attached_hidden_states.requires_grad_(True)
    attached_encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            quark_auxiliary_detach_samples=False,
        )
    )
    attached_encoder.train()

    attached_output = attached_encoder(
        hidden_states=attached_hidden_states,
        attention_mask=attention_mask,
    )
    attached_output.quark_objective_losses["loss_attention_bucket_routing"].backward()

    assert detached_encoder.quark_encoder is not None
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in detached_encoder.quark_encoder.parameters()
    )
    assert detached_hidden_states.grad is None or torch.equal(
        detached_hidden_states.grad,
        torch.zeros_like(detached_hidden_states.grad),
    )
    assert attached_hidden_states.grad is not None
    assert attached_hidden_states.grad.abs().sum() > 0


def test_quark_shared_encoder_is_registered_once_in_state_dict() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark", num_layers=2))
    state_keys = list(encoder.state_dict())

    assert any(key.startswith("quark_encoder.") for key in state_keys)
    assert not any("attention.self_attention.quark_encoder" in key for key in state_keys)


def test_quark_layerwise_routing_has_seeded_independent_parameters() -> None:
    """Keep the shared checkpoint layout and backbone initialization unchanged."""
    shared_config = _encoder_config(attention_type="quark", num_layers=3)
    layerwise_config = _encoder_config(attention_type="quark", num_layers=3, share_routing_encoder=False)
    shared_config.attn_layers = layerwise_config.attn_layers = ["quark", "lsh", "quark"]
    torch.manual_seed(52)
    shared = CustomReformerEncoder(shared_config)
    shared_rng = torch.get_rng_state()
    torch.manual_seed(52)
    layerwise = CustomReformerEncoder(layerwise_config)
    assert torch.equal(torch.get_rng_state(), shared_rng)
    assert layerwise.quark_encoder is None
    assert list(layerwise.quark_layer_encoders.keys()) == ["0", "2"]

    first = layerwise.quark_layer_encoders["0"]
    last = layerwise.quark_layer_encoders["2"]
    assert _quark_attention_module(layerwise).quark_encoder is first
    assert _quark_attention_module(layerwise, layer_id=2).quark_encoder is last
    assert not set(first.parameters()).intersection(last.parameters())
    assert not torch.equal(next(first.parameters()), next(last.parameters()))

    layerwise_state = layerwise.state_dict()
    shared_state = shared.state_dict()
    for key, value in shared_state.items():
        layerwise_key = key.replace("quark_encoder.", "quark_layer_encoders.0.")
        torch.testing.assert_close(layerwise_state[layerwise_key], value, atol=0, rtol=0, equal_nan=True)

    torch.manual_seed(52)
    restored = CustomReformerEncoder(layerwise_config)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, layerwise_state[key], atol=0, rtol=0, equal_nan=True)
    torch.manual_seed(53)
    restored = CustomReformerEncoder(layerwise_config)
    assert not torch.equal(next(restored.quark_layer_encoders["2"].parameters()), next(last.parameters()))
    restored.load_state_dict(layerwise_state, strict=True)
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(value, layerwise_state[key], atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("detach_samples", [False, True])
def test_quark_layerwise_routing_preserves_auxiliary_gradient_semantics(
    detach_samples: bool,
) -> None:
    """Identical router weights yield the same loss and summed parameter gradients."""
    torch.manual_seed(52)
    shared = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            num_layers=2,
            quark_auxiliary_detach_samples=detach_samples,
        )
    )
    torch.manual_seed(52)
    layerwise = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            num_layers=2,
            quark_auxiliary_detach_samples=detach_samples,
            share_routing_encoder=False,
        )
    )
    assert shared.quark_encoder is not None
    for router in layerwise.quark_layer_encoders.values():
        router.load_state_dict(shared.quark_encoder.state_dict())

    hidden_states, attention_mask = _batch()
    shared_inputs = hidden_states.detach().clone().requires_grad_(True)
    layerwise_inputs = hidden_states.detach().clone().requires_grad_(True)
    torch.manual_seed(11)
    shared_output = shared(hidden_states=shared_inputs, attention_mask=attention_mask)
    torch.manual_seed(11)
    layerwise_output = layerwise(hidden_states=layerwise_inputs, attention_mask=attention_mask)
    torch.testing.assert_close(shared_output.hidden_states, layerwise_output.hidden_states)
    loss_key = "loss_attention_bucket_routing"
    shared_loss = shared_output.quark_objective_losses[loss_key]
    layerwise_loss = layerwise_output.quark_objective_losses[loss_key]
    torch.testing.assert_close(shared_loss, layerwise_loss)
    shared_loss.backward()
    layerwise_loss.backward()
    torch.testing.assert_close(shared_inputs.grad, layerwise_inputs.grad)

    routers = list(layerwise.quark_layer_encoders.values())
    for router in routers:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in router.parameters())
    for tied, local_0, local_1 in zip(
        shared.quark_encoder.parameters(),
        routers[0].parameters(),
        routers[1].parameters(),
        strict=True,
    ):
        assert local_0.grad is not None
        assert local_1.grad is not None
        torch.testing.assert_close(tied.grad, local_0.grad + local_1.grad)


def test_auto_uniformity_disabled_preserves_fixed_weight() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=False,
            attention_bucket_uniformity_weight=4.0,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.0),
        eligible_count=torch.tensor(1.0),
    )

    assert encoder.quark_auxiliary_settings is not None
    assert encoder.quark_auxiliary_settings.uniformity_weight == pytest.approx(4.0)
    assert float(encoder.quark_uniformity_current_weight) == pytest.approx(4.0)
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(4.0)
    assert int(encoder.quark_uniformity_controller_step) == 0
    assert encoder._quark_uniformity_controller_step_int == 0


def test_auto_uniformity_weight_increases_below_target_and_decreases_above() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_weight=1.0,
            attention_bucket_target_utilization=0.5,
            attention_bucket_uniformity_controller_interval_steps=1,
            attention_bucket_utilization_ema_decay=0.0,
            attention_bucket_uniformity_controller_rate=1.0,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.0),
        eligible_count=torch.tensor(1.0),
    )
    increased_weight: float = float(encoder.quark_uniformity_current_weight)
    increased_weight_mirror: float = encoder._quark_uniformity_current_weight_float

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(1.0),
        eligible_count=torch.tensor(1.0),
    )
    decreased_weight: float = float(encoder.quark_uniformity_current_weight)

    assert increased_weight > 1.0
    assert increased_weight_mirror == pytest.approx(increased_weight)
    assert decreased_weight < increased_weight
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(decreased_weight)
    assert encoder.quark_auxiliary_settings is not None
    assert encoder.quark_auxiliary_settings.uniformity_weight == pytest.approx(decreased_weight)


def test_auto_uniformity_ema_initializes_from_first_measurement() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_target_utilization=0.75,
            attention_bucket_uniformity_controller_interval_steps=1,
            attention_bucket_utilization_ema_decay=0.5,
            attention_bucket_uniformity_controller_rate=0.0,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.2),
        eligible_count=torch.tensor(1.0),
    )
    assert float(encoder.quark_uniformity_utilization_ema) == pytest.approx(0.2)
    assert encoder._quark_uniformity_utilization_ema_float == pytest.approx(0.2)
    assert encoder._quark_uniformity_utilization_ema_initialized

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.6),
        eligible_count=torch.tensor(1.0),
    )

    assert float(encoder.quark_uniformity_utilization_ema) == pytest.approx(0.4)
    assert encoder._quark_uniformity_utilization_ema_float == pytest.approx(0.4)


def test_auto_uniformity_update_interval_reuses_cached_weight_between_updates() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_weight=1.0,
            attention_bucket_target_utilization=1.0,
            attention_bucket_uniformity_controller_interval_steps=2,
            attention_bucket_utilization_ema_decay=0.0,
            attention_bucket_uniformity_controller_rate=1.0,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.0),
        eligible_count=torch.tensor(1.0),
    )
    first_weight: float = float(encoder.quark_uniformity_current_weight)

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(1.0),
        eligible_count=torch.tensor(1.0),
    )
    second_weight: float = float(encoder.quark_uniformity_current_weight)

    assert first_weight == pytest.approx(second_weight)
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(second_weight)
    assert int(encoder.quark_uniformity_controller_step) == 2
    assert encoder._quark_uniformity_controller_step_int == 2
    assert int(encoder.quark_uniformity_last_update_step) == 0
    assert encoder._quark_uniformity_last_update_step_int == 0


def test_auto_uniformity_hot_state_uses_python_mirrors() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_weight=1.0,
            attention_bucket_uniformity_controller_interval_steps=2,
        )
    )

    encoder.quark_uniformity_controller_step.fill_(0)
    encoder._quark_uniformity_controller_step_int = 1
    encoder.quark_uniformity_current_weight.fill_(99.0)
    encoder._quark_uniformity_current_weight_float = 1.25

    assert not encoder._should_update_quark_uniformity_controller()
    effective_settings = encoder._effective_quark_auxiliary_settings()
    assert effective_settings is not None
    assert effective_settings.uniformity_weight == pytest.approx(1.25)


def test_auto_uniformity_between_interval_update_does_not_sync_measurement_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=3,
        )
    )
    encoder.quark_uniformity_controller_step.fill_(1)
    encoder._quark_uniformity_controller_step_int = 1

    def fail_cpu(self: torch.Tensor) -> torch.Tensor:
        del self
        raise AssertionError("between-interval controller update should not sync")

    monkeypatch.setattr(torch.Tensor, "cpu", fail_cpu)

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.25),
        eligible_count=torch.tensor(1.0),
    )

    assert int(encoder.quark_uniformity_controller_step) == 2
    assert encoder._quark_uniformity_controller_step_int == 2


def test_auto_uniformity_compute_skips_measurement_between_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=3,
        )
    )
    quark_attention = _quark_attention_module(encoder)
    cache = _sample_cache(encoder=encoder)
    quark_attention.sampled_queries = cache.sampled_queries
    quark_attention.sampled_keys = cache.sampled_keys
    quark_attention.sampled_routing_inputs = cache.sampled_routing_inputs
    quark_attention.sampled_batch_ids = cache.sampled_batch_ids
    quark_attention.sampled_token_ids = cache.sampled_token_ids
    quark_attention.sampled_valid_mask = cache.sampled_valid_mask
    quark_attention.sampled_num_batch_rows = cache.sampled_num_batch_rows
    encoder.quark_uniformity_controller_step.fill_(1)
    encoder._quark_uniformity_controller_step_int = 1

    def fail_if_called(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        del args, kwargs
        raise AssertionError("controller utilization measurement should be skipped")

    monkeypatch.setattr(
        CustomReformerEncoder,
        "_sampled_hard_bucket_utilization_sum_and_count",
        staticmethod(fail_if_called),
    )

    losses = encoder._compute_quark_auxiliary_losses()

    assert set(losses) == {"loss_attention_bucket_routing"}
    assert int(encoder.quark_uniformity_controller_step) == 2
    assert encoder._quark_uniformity_controller_step_int == 2


def test_auto_uniformity_disabled_skips_controller_hard_bucket_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=False,
        )
    )
    quark_attention = _quark_attention_module(encoder)
    cache = _sample_cache(encoder=encoder)
    quark_attention.sampled_queries = cache.sampled_queries
    quark_attention.sampled_keys = cache.sampled_keys
    quark_attention.sampled_routing_inputs = cache.sampled_routing_inputs
    quark_attention.sampled_batch_ids = cache.sampled_batch_ids
    quark_attention.sampled_token_ids = cache.sampled_token_ids
    quark_attention.sampled_valid_mask = cache.sampled_valid_mask
    quark_attention.sampled_num_batch_rows = cache.sampled_num_batch_rows

    def fail_gather(*args: object, **kwargs: object) -> Optional[torch.Tensor]:
        del args, kwargs
        raise AssertionError("hard bucket gather should be skipped")

    def fail_utilization(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        del args, kwargs
        raise AssertionError("controller utilization measurement should be skipped")

    monkeypatch.setattr(
        CustomReformerEncoder,
        "_gather_sampled_forward_bucket_ids",
        staticmethod(fail_gather),
    )
    monkeypatch.setattr(
        CustomReformerEncoder,
        "_sampled_hard_bucket_utilization_sum_and_count",
        staticmethod(fail_utilization),
    )

    losses = encoder._compute_quark_auxiliary_losses()

    assert set(losses) == {"loss_attention_bucket_routing"}
    assert int(encoder.quark_uniformity_controller_step) == 0


def test_auto_uniformity_weight_clamps_to_min_and_max() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_weight=1.0,
            attention_bucket_target_utilization=1.0,
            attention_bucket_uniformity_controller_interval_steps=1,
            attention_bucket_utilization_ema_decay=0.0,
            attention_bucket_uniformity_controller_rate=100.0,
            attention_bucket_uniformity_weight_min=0.5,
            attention_bucket_uniformity_weight_max=2.0,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.0),
        eligible_count=torch.tensor(1.0),
    )
    assert float(encoder.quark_uniformity_current_weight) == pytest.approx(2.0)
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(2.0)

    encoder.quark_auxiliary_settings = encoder.quark_auxiliary_settings._replace(target_utilization=0.0)
    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(1.0),
        eligible_count=torch.tensor(1.0),
    )
    assert float(encoder.quark_uniformity_current_weight) == pytest.approx(0.5)
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(0.5)


def test_sampled_hard_bucket_utilization_excludes_padding_sentinel_self_and_cross_item() -> None:
    sampled_hard_bucket_ids = torch.tensor(
        [
            [
                [0, 1, 2, 3, 0],
                [0, 0, 0, 0, 0],
            ],
            [
                [0, 0, 1, -1, 2],
                [0, 1, 1, -1, 2],
            ],
        ],
        dtype=torch.long,
    )
    sampled_batch_ids = torch.tensor(
        [
            [0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0],
        ],
        dtype=torch.long,
    )
    sampled_token_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [4, 5, 5, 6, 0],
        ],
        dtype=torch.long,
    )
    sampled_valid_mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )
    full_bucket_ids = torch.tensor(
        [
            [
                [0, 1, 2, 3, -1],
                [0, 1, 2, 3, -1],
            ],
            [
                [0, 0, 1, -1, -1],
                [0, 1, 1, -1, -1],
            ],
        ],
        dtype=torch.long,
    )

    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        full_bucket_ids=full_bucket_ids,
        num_bits=2,
        eps=1e-6,
    )

    reference_sum: torch.Tensor
    reference_count: torch.Tensor
    reference_sum, reference_count = _pairwise_sampled_bucket_utilization_reference(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        sampled_forward_valid_bucket_counts=torch.tensor(
            [[4, 4], [3, 3]],
            dtype=torch.long,
        ),
        num_bits=2,
    )

    assert torch.allclose(utilization_sum, reference_sum)
    assert torch.allclose(eligible_count, reference_count)


def test_sampled_hard_bucket_utilization_count_path_matches_pairwise_reference() -> None:
    sampled_hard_bucket_ids = torch.tensor(
        [
            [
                [0, 0, 1, 2, 2, 3],
                [1, 1, 1, 2, 3, 3],
            ]
        ],
        dtype=torch.long,
    )
    sampled_batch_ids = torch.zeros(1, 6, dtype=torch.long)
    sampled_token_ids = torch.tensor([[0, 1, 2, 3, 4, 4]], dtype=torch.long)
    sampled_valid_mask = torch.tensor([[True, True, True, True, True, True]])
    sampled_forward_valid_bucket_counts = torch.tensor([[9, 9]], dtype=torch.long)

    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        full_bucket_ids=None,
        sampled_forward_valid_bucket_counts=sampled_forward_valid_bucket_counts,
        num_bits=3,
        eps=1e-6,
    )
    reference_sum, reference_count = _pairwise_sampled_bucket_utilization_reference(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        sampled_forward_valid_bucket_counts=sampled_forward_valid_bucket_counts,
        num_bits=3,
    )

    assert torch.allclose(utilization_sum, reference_sum)
    assert torch.allclose(eligible_count, reference_count)


def test_sampled_hard_bucket_utilization_large_num_bits_uses_sparse_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large_bucket_id = 2**29
    sampled_hard_bucket_ids = torch.tensor(
        [
            [
                [
                    0,
                    large_bucket_id,
                    large_bucket_id,
                    large_bucket_id + 1,
                    -1,
                    large_bucket_id,
                ]
            ]
        ],
        dtype=torch.long,
    )
    sampled_batch_ids = torch.zeros(1, 6, dtype=torch.long)
    sampled_token_ids = torch.tensor([[0, 1, 2, 3, 4, 2]], dtype=torch.long)
    sampled_valid_mask = torch.ones(1, 6, dtype=torch.bool)
    sampled_forward_valid_bucket_counts = torch.tensor([[8]], dtype=torch.long)
    reference_sum, reference_count = _pairwise_sampled_bucket_utilization_reference(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        sampled_forward_valid_bucket_counts=sampled_forward_valid_bucket_counts,
        num_bits=30,
    )
    original_zeros = torch.zeros

    def guarded_zeros(*size: object, **kwargs: object) -> torch.Tensor:
        dims: tuple[object, ...]

        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
            dims = tuple(size[0])
        else:
            dims = size

        numel = 1

        for dim in dims:
            if isinstance(dim, int):
                numel *= dim

        if numel > 1024:
            raise AssertionError("controller should not allocate full bucket space")

        return original_zeros(*size, **kwargs)

    monkeypatch.setattr(torch, "zeros", guarded_zeros)

    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        full_bucket_ids=None,
        sampled_forward_valid_bucket_counts=sampled_forward_valid_bucket_counts,
        num_bits=30,
        eps=1e-6,
    )

    assert torch.allclose(utilization_sum, reference_sum)
    assert torch.allclose(eligible_count, reference_count)
    assert float(eligible_count) == pytest.approx(1.0)


def test_sampled_hard_bucket_utilization_uses_precomputed_valid_counts_without_full_buckets() -> None:
    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=torch.tensor([[[0, 1, 2, 3]]], dtype=torch.long),
        sampled_batch_ids=torch.zeros(1, 4, dtype=torch.long),
        sampled_token_ids=torch.arange(4).view(1, 4),
        sampled_valid_mask=torch.ones(1, 4, dtype=torch.bool),
        full_bucket_ids=None,
        sampled_forward_valid_bucket_counts=torch.tensor([[4]], dtype=torch.long),
        num_bits=2,
        eps=1e-6,
    )

    assert float(eligible_count) == pytest.approx(1.0)
    assert float(utilization_sum) == pytest.approx(1.0)


def test_sampled_hard_bucket_utilization_uses_finite_population_simpson_formula() -> None:
    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=torch.tensor([[[0, 0, 1, 2]]], dtype=torch.long),
        sampled_batch_ids=torch.zeros(1, 4, dtype=torch.long),
        sampled_token_ids=torch.arange(4).view(1, 4),
        sampled_valid_mask=torch.ones(1, 4, dtype=torch.bool),
        full_bucket_ids=None,
        sampled_forward_valid_bucket_counts=torch.tensor([[5]], dtype=torch.long),
        num_bits=3,
        eps=1e-6,
    )

    assert float(eligible_count) == pytest.approx(1.0)
    assert float(utilization_sum) == pytest.approx(0.5)


def test_sampled_hard_bucket_utilization_allows_legitimate_ineligible_groups() -> None:
    utilization_sum, eligible_count = CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=torch.tensor(
            [[[0, -1, -1], [1, -1, -1]]],
            dtype=torch.long,
        ),
        sampled_batch_ids=torch.zeros(1, 3, dtype=torch.long),
        sampled_token_ids=torch.arange(3).view(1, 3),
        sampled_valid_mask=torch.tensor([[True, False, False]]),
        full_bucket_ids=None,
        sampled_forward_valid_bucket_counts=torch.tensor(
            [[1, 1]],
            dtype=torch.long,
        ),
        num_bits=2,
        eps=1e-6,
    )

    assert torch.equal(utilization_sum, torch.tensor(0.0))
    assert torch.equal(eligible_count, torch.tensor(0.0))


def test_sampled_hard_bucket_utilization_does_not_consume_rng() -> None:
    torch.manual_seed(123)
    rng_before = torch.random.get_rng_state()

    CustomReformerEncoder._sampled_hard_bucket_utilization_sum_and_count(
        sampled_hard_bucket_ids=torch.tensor([[[0, 1, 2]]], dtype=torch.long),
        sampled_batch_ids=torch.zeros(1, 3, dtype=torch.long),
        sampled_token_ids=torch.arange(3).view(1, 3),
        sampled_valid_mask=torch.ones(1, 3, dtype=torch.bool),
        full_bucket_ids=torch.tensor([[[0, 1, 2]]], dtype=torch.long),
        num_bits=2,
        eps=1e-6,
    )

    assert torch.equal(torch.random.get_rng_state(), rng_before)


@pytest.mark.parametrize(
    ("field_name", "field_value", "error_pattern"),
    (
        ("attention_bucket_target_utilization", -0.1, "target_utilization"),
        ("attention_bucket_target_utilization", 1.1, "target_utilization"),
        (
            "attention_bucket_uniformity_controller_interval_steps",
            0,
            "interval_steps",
        ),
        ("attention_bucket_utilization_ema_decay", 1.0, "ema_decay"),
        ("attention_bucket_uniformity_weight_min", 0.0, "weight_min"),
        ("attention_bucket_uniformity_weight_max", 0.0, "weight_max"),
        ("attention_bucket_uniformity_weight_max", 0.25, "weight_max"),
    ),
)
def test_auto_uniformity_config_validation_fails_fast(
    field_name: str,
    field_value: float | int,
    error_pattern: str,
) -> None:
    kwargs = {
        "attention_bucket_routing_loss_weight": 1.0,
        "num_bits": 3,
        "attention_bucket_auto_uniformity": True,
        "attention_bucket_uniformity_weight_min": 0.5,
        "attention_bucket_uniformity_weight_max": 2.0,
        field_name: field_value,
    }

    with pytest.raises(ValueError, match=error_pattern):
        ConfigQuarkAttention(**kwargs)


def _pairwise_sampled_bucket_utilization_reference(
    *,
    sampled_hard_bucket_ids: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    sampled_forward_valid_bucket_counts: torch.Tensor,
    num_bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute controller utilization with the direct pairwise reference formula.

    Args:
        sampled_hard_bucket_ids: Hard bucket IDs with shape `[rows, heads, samples]`.
        sampled_batch_ids: Sampled batch IDs with shape `[rows, samples]`.
        sampled_token_ids: Sampled token IDs with shape `[rows, samples]`.
        sampled_valid_mask: Valid sampled-slot mask with shape `[rows, samples]`.
        sampled_forward_valid_bucket_counts: True valid-token counts with shape `[rows, heads]`.
        num_bits: Number of routing bits per head.

    Returns:
        Pair `(utilization_sum, eligible_count)` from a slow direct reference.
    """
    num_buckets = 2**num_bits
    utilization_values: list[torch.Tensor] = []

    for row_idx in range(sampled_hard_bucket_ids.shape[0]):
        valid_batch_ids = torch.unique(sampled_batch_ids[row_idx, sampled_valid_mask[row_idx]])

        for head_idx in range(sampled_hard_bucket_ids.shape[1]):
            for batch_id in valid_batch_ids:
                valid_tokens = (
                    sampled_valid_mask[row_idx]
                    & sampled_batch_ids[row_idx].eq(batch_id)
                    & sampled_hard_bucket_ids[row_idx, head_idx].ge(0)
                    & sampled_hard_bucket_ids[row_idx, head_idx].lt(num_buckets)
                )
                token_bucket_pairs = torch.stack(
                    (
                        sampled_token_ids[row_idx, valid_tokens],
                        sampled_hard_bucket_ids[row_idx, head_idx, valid_tokens],
                    ),
                    dim=-1,
                )

                if token_bucket_pairs.numel() == 0:
                    continue

                token_bucket_pairs = torch.unique(token_bucket_pairs, dim=0)
                sampled_token_count = token_bucket_pairs.shape[0]

                if sampled_token_count < 2:
                    continue

                same_bucket_pairs = token_bucket_pairs[:, 1, None].eq(token_bucket_pairs[:, 1])
                distinct_token_pairs = token_bucket_pairs[:, 0, None].ne(token_bucket_pairs[:, 0])
                collision_count = (same_bucket_pairs & distinct_token_pairs).sum()
                eligible_pair_count = sampled_token_count * (sampled_token_count - 1)
                collision_rate = collision_count.float() / float(eligible_pair_count)
                true_valid_count = sampled_forward_valid_bucket_counts[
                    row_idx,
                    head_idx,
                ].float()
                max_effective_count = torch.minimum(
                    true_valid_count,
                    torch.tensor(float(num_buckets)),
                )

                if float(max_effective_count.item()) <= 1.0:
                    continue

                estimated_effective_count = true_valid_count / (
                    1.0 + (true_valid_count - 1.0).clamp_min(0.0) * collision_rate
                )
                estimated_effective_count = torch.minimum(
                    estimated_effective_count,
                    max_effective_count,
                )
                utilization_values.append(
                    ((estimated_effective_count - 1.0) / (max_effective_count - 1.0).clamp_min(1.0)).clamp(
                        min=0.0, max=1.0
                    )
                )

    if len(utilization_values) == 0:
        return torch.tensor(0.0), torch.tensor(0.0)

    return torch.stack(utilization_values).sum(), torch.tensor(float(len(utilization_values)))


def test_quark_forward_bucket_metadata_is_skipped_without_controller_or_diagnostics() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder=encoder)
    quark_attention.sampled_queries = torch.zeros(1, 2, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.zeros(1, 2, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.tensor([[0, 1]], dtype=torch.long)
    quark_attention.sampled_valid_mask = torch.ones(1, 2, dtype=torch.bool)
    tensorboard_logger.should_record_step_summaries = False

    bucket_ids = torch.tensor([[[0, 1, 2, 3], [3, 2, 1, 0]]], dtype=torch.long)

    quark_attention._store_auxiliary_sort_metadata(
        bucket_ids=bucket_ids,
        attention_mask=torch.ones(1, 4, dtype=torch.bool),
        original_sequence_length=4,
        skip_auxiliary_sampling=False,
        collect_controller_metadata=False,
    )

    assert quark_attention.sampled_full_bucket_ids is None
    assert quark_attention.sampled_forward_bucket_ids is None
    assert quark_attention.sampled_forward_valid_bucket_counts is None
    assert quark_attention.sampled_token_id_sequence_length == 4


def test_quark_forward_bucket_metadata_is_cached_for_controller_updates() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
        )
    )
    quark_attention = _quark_attention_module(encoder=encoder)
    quark_attention.sampled_queries = torch.zeros(1, 2, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.zeros(1, 2, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.tensor([[0, 1]], dtype=torch.long)
    quark_attention.sampled_valid_mask = torch.ones(1, 2, dtype=torch.bool)
    tensorboard_logger.should_record_step_summaries = False

    bucket_ids = torch.tensor([[[0, 1, 2, 3], [3, 2, 1, 0]]], dtype=torch.long)

    quark_attention._store_auxiliary_sort_metadata(
        bucket_ids=bucket_ids,
        attention_mask=torch.tensor([[True, True, True, False]]),
        original_sequence_length=4,
        skip_auxiliary_sampling=False,
        collect_controller_metadata=True,
    )

    assert quark_attention.sampled_full_bucket_ids is None
    assert torch.equal(
        quark_attention.sampled_forward_bucket_ids,
        torch.tensor([[[0, 1], [3, 2]]], dtype=torch.long),
    )
    assert torch.equal(
        quark_attention.sampled_forward_valid_bucket_counts,
        torch.tensor([[3, 3]], dtype=torch.long),
    )
    assert quark_attention.sampled_token_id_sequence_length == 4


def test_quark_forward_bucket_metadata_keeps_full_buckets_for_diagnostics() -> None:
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    quark_attention = _quark_attention_module(encoder=encoder)
    quark_attention.sampled_queries = torch.zeros(1, 2, HIDDEN_SIZE)
    quark_attention.sampled_batch_ids = torch.zeros(1, 2, dtype=torch.long)
    quark_attention.sampled_token_ids = torch.tensor([[0, 1]], dtype=torch.long)
    quark_attention.sampled_valid_mask = torch.ones(1, 2, dtype=torch.bool)
    tensorboard_logger.should_record_step_summaries = True

    bucket_ids = torch.tensor([[[0, 1, 2, 3], [3, 2, 1, 0]]], dtype=torch.long)

    try:
        quark_attention._store_auxiliary_sort_metadata(
            bucket_ids=bucket_ids,
            attention_mask=torch.ones(1, 4, dtype=torch.bool),
            original_sequence_length=4,
            skip_auxiliary_sampling=False,
            collect_controller_metadata=False,
        )
    finally:
        tensorboard_logger.should_record_step_summaries = False

    assert torch.equal(quark_attention.sampled_full_bucket_ids, bucket_ids)


def test_auto_uniformity_controller_state_has_no_autograd_connection() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=1,
        )
    )

    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.25, requires_grad=True),
        eligible_count=torch.tensor(1.0, requires_grad=True),
    )

    assert encoder.quark_uniformity_current_weight.grad_fn is None
    assert encoder.quark_uniformity_utilization_ema.grad_fn is None
    assert encoder.quark_uniformity_last_error.grad_fn is None


def test_auto_uniformity_controller_buffers_round_trip_state_dict() -> None:
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_weight=1.0,
            attention_bucket_target_utilization=1.0,
            attention_bucket_uniformity_controller_interval_steps=1,
            attention_bucket_utilization_ema_decay=0.0,
            attention_bucket_uniformity_controller_rate=1.0,
        )
    )
    encoder._maybe_update_quark_uniformity_controller(
        utilization_sum=torch.tensor(0.0),
        eligible_count=torch.tensor(1.0),
    )

    restored = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
        )
    )
    restored.load_state_dict(encoder.state_dict())

    assert torch.equal(
        restored.quark_uniformity_current_weight,
        encoder.quark_uniformity_current_weight,
    )
    assert torch.equal(
        restored.quark_uniformity_controller_step,
        encoder.quark_uniformity_controller_step,
    )
    assert torch.equal(
        restored.quark_uniformity_utilization_ema,
        encoder.quark_uniformity_utilization_ema,
    )
    assert restored._quark_uniformity_current_weight_float == pytest.approx(
        float(encoder.quark_uniformity_current_weight)
    )
    assert restored._quark_uniformity_current_log_weight_float == pytest.approx(
        float(encoder.quark_uniformity_current_log_weight)
    )
    assert restored._quark_uniformity_utilization_ema_float == pytest.approx(
        float(encoder.quark_uniformity_utilization_ema)
    )
    assert restored._quark_uniformity_utilization_ema_initialized
    assert restored._quark_uniformity_controller_step_int == int(encoder.quark_uniformity_controller_step)
    assert restored._quark_uniformity_last_update_step_int == int(encoder.quark_uniformity_last_update_step)
    assert restored.quark_auxiliary_settings is not None
    assert restored.quark_auxiliary_settings.uniformity_weight == pytest.approx(
        float(encoder.quark_uniformity_current_weight)
    )


def test_eval_no_grad_does_not_update_auto_uniformity_controller() -> None:
    hidden_states, attention_mask = _batch()
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            attention_bucket_auto_uniformity=True,
        )
    )
    encoder.eval()

    with torch.no_grad():
        encoder(hidden_states=hidden_states, attention_mask=attention_mask)

    assert int(encoder.quark_uniformity_controller_step) == 0
    assert encoder._quark_uniformity_controller_step_int == 0


def test_reversible_backward_does_not_advance_auto_uniformity_controller() -> None:
    hidden_states, attention_mask = _batch()
    hidden_states.requires_grad_(True)
    encoder = CustomReformerEncoder(
        _encoder_config(
            attention_type="quark",
            quark_auxiliary_detach_samples=False,
            attention_bucket_auto_uniformity=True,
            attention_bucket_uniformity_controller_interval_steps=1,
        )
    )
    encoder.train()

    output = encoder(hidden_states=hidden_states, attention_mask=attention_mask)
    step_after_forward: int = int(encoder.quark_uniformity_controller_step)
    mirror_step_after_forward: int = encoder._quark_uniformity_controller_step_int
    weight_after_forward: float = encoder._quark_uniformity_current_weight_float
    loss = output.hidden_states.square().mean()
    loss = loss + output.quark_objective_losses["loss_attention_bucket_routing"]
    loss.backward()

    assert step_after_forward == 1
    assert mirror_step_after_forward == 1
    assert int(encoder.quark_uniformity_controller_step) == step_after_forward
    assert encoder._quark_uniformity_controller_step_int == mirror_step_after_forward
    assert encoder._quark_uniformity_current_weight_float == pytest.approx(weight_after_forward)


def test_eval_no_grad_skips_quark_auxiliary_losses() -> None:
    hidden_states, attention_mask = _batch()
    encoder = CustomReformerEncoder(_encoder_config(attention_type="quark"))
    encoder.eval()

    with torch.no_grad():
        output = encoder(hidden_states=hidden_states, attention_mask=attention_mask)

    assert output.quark_objective_losses == {}


def test_gather_sampled_forward_bucket_ids_uses_cached_forward_buckets() -> None:
    full_bucket_ids = torch.tensor(
        [
            [
                [0, 1, 2, 3, 4],
                [10, 11, 12, 13, 14],
            ],
            [
                [20, 21, 22, 23, 24],
                [30, 31, 32, 33, 34],
            ],
        ]
    )
    sampled_batch_ids = torch.tensor([[0, 0, 0], [1, 1, 1]])
    sampled_token_ids = torch.tensor([[0, 2, 4], [5, 7, 9]])

    sampled_bucket_ids = CustomReformerEncoder._gather_sampled_forward_bucket_ids(
        full_bucket_ids=full_bucket_ids,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        token_id_sequence_length=5,
    )

    assert torch.equal(
        sampled_bucket_ids,
        torch.tensor(
            [
                [[0, 2, 4], [10, 12, 14]],
                [[20, 22, 24], [30, 32, 34]],
            ]
        ),
    )
