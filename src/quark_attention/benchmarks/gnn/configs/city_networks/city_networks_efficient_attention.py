"""City-Networks efficient_attention configuration using the Products backbone settings."""

from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.benchmarks.gnn.configs.products import products_efficient_attention as products

config_file = Path(__file__).resolve()
method = "efficient_attention"
reformer_config = base.make_encoder_config(products.reformer_config)


def __getattr__(name: str) -> Any:
    return getattr(base, name)
