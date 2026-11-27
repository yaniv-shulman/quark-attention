"""Layerwise MalNetTiny routing at the shared router's parameter budget."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import (
    malnet_tiny_quark_layerwise as base,
)

config_file: Path = Path(__file__).absolute()
unique_postfix: str = f"{base.unique_postfix}_param_matched"
# Eight 32-unit routers have 280 more parameters than one 256-unit router
# because each router has its own output bias.
config_quark_attention = replace(base.config_quark_attention, encoder_hidden_multiplier=0.25)
config_bucket_attention = replace(base.config_bucket_attention, config_quark_attention=config_quark_attention)
config_attention = replace(base.config_attention, config_bucket_attention=config_bucket_attention)
reformer_config = replace(base.reformer_config, config_attention=config_attention)


def __getattr__(name: str) -> Any:
    """Return an unchanged setting from the full-width layerwise control."""
    return getattr(base, name)
