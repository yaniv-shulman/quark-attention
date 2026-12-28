"""Configuration for the GraphGPS backbone."""

from collections.abc import Sequence
from dataclasses import dataclass

from quark_attention.models.attention.config import ConfigAttention


@dataclass(kw_only=True)
class ConfigGraphGPS:
    """Configure the GraphGPS layers and their global attention.

    Args:
        attn_layers: Global attention operator names in layer order.
        hidden_size: Width of the node embeddings.
        feed_forward_size: Width of the hidden feed-forward projection.
        dropout: Dropout probability on the local, global, and feed-forward branches.
        config_attention: Global attention dimensions and operator settings.
        max_sequence_length: Maximum token count used to derive an LSH bucket count.
    """

    attn_layers: Sequence[str]
    hidden_size: int
    feed_forward_size: int
    dropout: float
    config_attention: ConfigAttention
    max_sequence_length: int = 4096

    def __post_init__(self) -> None:
        """Validate GraphGPS widths, context length, and dropout.

        Raises:
            ValueError: If a width, context length, or dropout probability is invalid.
        """
        if self.hidden_size <= 0 or self.feed_forward_size <= 0 or self.max_sequence_length <= 0:
            raise ValueError("GraphGPS widths and maximum sequence length must be positive.")

        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError("GraphGPS dropout must be between 0 and 1.")

    @property
    def num_hidden_layers(self) -> int:
        """Return the number of configured GraphGPS layers."""
        return len(self.attn_layers)
