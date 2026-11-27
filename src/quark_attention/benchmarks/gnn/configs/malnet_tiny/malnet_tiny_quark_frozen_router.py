"""Configure the detached-sample control with a randomly initialized, fixed router."""

import copy
from pathlib import Path
from typing import Any

from quark_attention.benchmarks.gnn.configs.malnet_tiny import (
    malnet_tiny_quark_detached_samples as base,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)

config_file: Path = Path(__file__).absolute()
unique_postfix: str = f"{base.unique_postfix}_frozen_router"
reformer_config: ConfigCustomReformerEncoder = copy.deepcopy(base.reformer_config)
freeze_quark_router: bool = True


def __getattr__(name: str) -> Any:
    """Return an unchanged setting from the detached-samples control."""
    return getattr(base, name)
