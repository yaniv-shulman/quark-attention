"""City-Networks linear_transformer configuration using the Products backbone settings."""

from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.benchmarks.gnn.configs.products import products_linear_transformer as products

config_file = Path(__file__).resolve()
method = "linear_transformer"
reformer_config = base.make_encoder_config(products.reformer_config)


def __getattr__(name: str) -> Any:
    return getattr(base, name)
