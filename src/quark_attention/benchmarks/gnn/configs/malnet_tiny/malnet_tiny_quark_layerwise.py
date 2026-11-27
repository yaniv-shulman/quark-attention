"""MalNetTiny QuARK control with a separately learned routing encoder per layer."""

from dataclasses import replace
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import malnet_tiny_quark as base

config_file: Path = Path(__file__).absolute()
unique_postfix: str = f"{base.unique_postfix}_layerwise"
config_quark_attention = replace(base.config_quark_attention, share_routing_encoder=False)
config_bucket_attention = replace(base.config_bucket_attention, config_quark_attention=config_quark_attention)
config_attention = replace(base.config_attention, config_bucket_attention=config_bucket_attention)
reformer_config = replace(base.reformer_config, config_attention=config_attention)


def __getattr__(name: str) -> Any:
    """Return an unchanged setting from the shared-router control."""
    return getattr(base, name)
