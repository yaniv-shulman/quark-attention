"""Common settings for the preliminary full-context City-Networks benchmark."""

from copy import deepcopy
from pathlib import Path

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder

experiment_base_name = "city_networks"
experiments_dir: Path | None = None
unique_postfix: str | None = None
num_experiments = 1
num_epochs = 5
seed = 52
num_hidden_layers = 2
use_batch_norm = False
learning_rate = 1e-3
weight_decay = 1e-5
grad_clip_norm = 5.0
warmup_steps_fraction = 0.01
use_bf16_amp = False
disable_tqdm = False
log_to_tensorboard_global = True
tensorboard_log_steps = 0
validation_every_epochs = 1
timing_warmup_steps = 1
controller_interval_steps = 10


def make_encoder_config(products: ConfigCustomReformerEncoder) -> ConfigCustomReformerEncoder:
    """Copy the Products settings into a two-layer full-city encoder.

    Args:
        products: The existing Products config for this attention mechanism.

    Returns:
        An independent encoder config. The runner sets the padded city length.
    """
    encoder = deepcopy(products)
    encoder.attn_layers = encoder.attn_layers[:num_hidden_layers]
    attention = encoder.config_attention
    bucket = attention.config_bucket_attention if attention is not None else None
    router = bucket.config_quark_attention if bucket is not None else None
    if router is not None:
        router.attention_bucket_uniformity_controller_interval_steps = controller_interval_steps
    return encoder
