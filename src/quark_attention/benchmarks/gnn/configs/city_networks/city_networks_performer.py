"""City-Networks Performer with 266 random features per head, matching the published benchmarks."""

from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.city_networks import _city_networks_base as base
from quark_attention.benchmarks.gnn.configs.products import products_performer as products

config_file = Path(__file__).resolve()
method = "performer"
reformer_config = base.make_encoder_config(products.reformer_config)

if reformer_config.config_attention is None:
    raise ValueError("City-Networks Performer requires an attention configuration.")

reformer_config.config_attention.performer_num_random_features = 266


def __getattr__(name: str) -> Any:
    return getattr(base, name)
