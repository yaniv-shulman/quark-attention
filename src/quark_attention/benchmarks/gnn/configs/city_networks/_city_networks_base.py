"""Common settings for the full-graph City-Networks GraphGPS comparison.

Use the released Paris optimizer and validation settings with the width and
training budget of the 128-wide QuARK pilot.
"""

from copy import deepcopy
from pathlib import Path

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder

experiment_base_name = "city_networks"
experiments_dir: Path | None = None
unique_postfix: str | None = None
num_experiments = 1
num_epochs = 10_000
seed = 0
hidden_size = 128
num_hidden_layers = 16
num_attention_heads = 1
graphgps_dropout = 0.2
use_batch_norm = True
learning_rate = 5e-4
weight_decay = 1e-5
grad_clip_norm: float | None = None
warmup_steps_fraction = 0.0
comparison_warmup_steps_fraction = 0.01
use_bf16_amp = False
disable_tqdm = False
log_to_tensorboard_global = True
tensorboard_log_steps = 0
validation_every_epochs = 100
diagnostic_every_steps = 100
timing_warmup_steps = 1
controller_interval_steps = 10
quark_uniformity_weight = 2.0
quark_routing_loss_weight = 0.00213333312


def make_encoder_config(
    products: ConfigCustomReformerEncoder, *, legacy_products: bool = False
) -> ConfigCustomReformerEncoder:
    """Reuse the Products attention settings for the full-city comparison.

    Args:
        products: The existing Products config for this attention mechanism.
        legacy_products: Use the two-layer Products-style architecture and original routing settings.

    Returns:
        Independent attention and router settings for the selected backbone.
    """
    encoder = deepcopy(products)
    attention = encoder.config_attention

    if legacy_products:
        encoder.attn_layers = encoder.attn_layers[:2]
    else:
        encoder.attn_layers = [encoder.attn_layers[0]] * num_hidden_layers
        encoder.hidden_size = hidden_size
        encoder.feed_forward_size = 2 * hidden_size
        encoder.hidden_act = "relu"
        encoder.hidden_dropout_prob = 0.0

        if attention is not None:
            attention.num_attn_heads = num_attention_heads
            attention.attn_head_size = hidden_size // num_attention_heads
            attention.attn_probs_dropout_prob = 0.0

    bucket = attention.config_bucket_attention if attention is not None else None
    router = bucket.config_quark_attention if bucket is not None else None

    if router is not None:
        router.attention_bucket_uniformity_controller_interval_steps = controller_interval_steps

        if not legacy_products:
            router.attention_bucket_auto_uniformity = False
            router.attention_bucket_uniformity_weight = quark_uniformity_weight
            router.attention_bucket_routing_loss_weight = quark_routing_loss_weight

    return encoder
