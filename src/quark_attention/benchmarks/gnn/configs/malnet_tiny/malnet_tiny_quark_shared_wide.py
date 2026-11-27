"""Wide shared-router control at the full-width layerwise parameter budget."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import malnet_tiny_quark as base

config_file: Path = Path(__file__).absolute()
unique_postfix: str = f"{base.unique_postfix}_shared_wide"
# One 2,048-unit router matches eight 256-unit routers apart from output biases.
config_quark_attention = replace(base.config_quark_attention, encoder_hidden_multiplier=16.0)
config_bucket_attention = replace(base.config_bucket_attention, config_quark_attention=config_quark_attention)
config_attention = replace(base.config_attention, config_bucket_attention=config_bucket_attention)
reformer_config = replace(base.reformer_config, config_attention=config_attention)


def __getattr__(name: str) -> Any:
    """Return an unchanged setting from the shared-router baseline."""
    return getattr(base, name)
