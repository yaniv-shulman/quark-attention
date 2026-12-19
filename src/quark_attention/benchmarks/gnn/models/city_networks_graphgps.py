"""Full-graph GraphGPS node classifier for the City-Networks attention comparison.

This implementation follows the GraphGPS architecture used by Liang et al. in
City-Networks. Together with the City-Networks runner, it recreates the released
Paris experimental settings for the six QuARK benchmark attention operators.

Reference implementation: https://github.com/LeonResearch/City-Networks
"""

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder
from quark_attention.models.transformer.custom_reformer.model import (
    AttentionOutput,
    QuarkRouting,
    ReformerEncoderOutput,
    TransformerAttention,
)


class GraphGPSLayer(nn.Module):
    """Combine parallel graph convolution and global attention before the feed-forward update."""

    def __init__(
        self,
        *,
        config: ConfigCustomReformerEncoder,
        layer_id: int,
        dropout: float,
        chunk_length: int,
        quark_encoder: nn.Module | None,
    ) -> None:
        """Initialize the local, global, and feed-forward blocks of one GraphGPS layer.

        Args:
            config: Dimensions and operator settings for global attention.
            layer_id: Zero-based layer index.
            dropout: Dropout probability on the local, global, and feed-forward branches.
            chunk_length: Number of tokens per LSH attention chunk.
            quark_encoder: Router for this layer when it uses QuARK.
        """
        super().__init__()
        width = config.hidden_size
        self.convolution: GCNConv = GCNConv(width, width)
        projection = nn.Linear(width, width)
        if projection.bias is not None:
            nn.init.zeros_(projection.bias)
        # Method-specific initialization must leave the shared backbone's RNG stream unchanged.
        with torch.random.fork_rng(devices=[]):
            self.attention = TransformerAttention(
                config=config,
                layer_id=layer_id,
                quark_encoder=quark_encoder,
                normalize_input=False,
                output_projection=projection,
            )
        self.local_norm = nn.BatchNorm1d(width)
        self.global_norm = nn.BatchNorm1d(width)
        feed_forward_size = config.feed_forward_size
        self.feed_forward = nn.Sequential(
            nn.Linear(width, feed_forward_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feed_forward_size, width),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(dropout)
        self.chunk_length = chunk_length

    def _global_update(self, hidden: torch.Tensor, *, collect_controller_metadata: bool) -> torch.Tensor:
        """Apply global attention to one full-graph token sequence.

        Args:
            hidden: Node embeddings of shape [nodes, width] in release order.
            collect_controller_metadata: Whether to collect sampled hard bucket assignments for QuARK feedback.

        Returns:
            Projected attention updates of shape [nodes, width], with any LSH padding removed.
        """
        attention = self.attention
        nodes = hidden.shape[0]
        tokens = hidden.unsqueeze(0)
        mask: torch.Tensor | None = None
        if attention.attn_type == "lsh":
            padded_nodes = nodes + (-nodes % self.chunk_length)
            if padded_nodes != nodes:
                tokens = F.pad(tokens, (0, 0, 0, padded_nodes - nodes))
                mask = torch.arange(padded_nodes, device=hidden.device).unsqueeze(0) < nodes
        output: AttentionOutput = attention(
            tokens,
            attention_mask=mask,
            skip_auxiliary_sampling=not (self.training and torch.is_grad_enabled()),
            collect_quark_controller_metadata=collect_controller_metadata,
        )
        return output.hidden_states[0, :nodes]

    def forward(
        self, hidden: torch.Tensor, edges: torch.Tensor, *, collect_controller_metadata: bool = False
    ) -> torch.Tensor:
        """Update node embeddings in release order using all graph nodes and edges.

        Args:
            hidden: Node embeddings of shape [nodes, width].
            edges: Connectivity of shape [2, directed_edges].
            collect_controller_metadata: Collect QuARK samples for the current controller update.

        Returns:
            Updated embeddings of shape [nodes, width].
        """
        local = self.local_norm(hidden + self.dropout(self.convolution(hidden, edges)))
        global_ = self.global_norm(
            hidden + self.dropout(self._global_update(hidden, collect_controller_metadata=collect_controller_metadata))
        )
        combined = local + global_
        return self.output_norm(combined + self.feed_forward(combined))


class GraphGPSStack(QuarkRouting):
    """Run the GraphGPS layers and collect any QuARK routing losses."""

    def __init__(self, *, config: ConfigCustomReformerEncoder, dropout: float, chunk_length: int) -> None:
        """Build the configured GraphGPS layers and their shared routing state.

        Args:
            config: Dimensions and global attention settings for the stack.
            dropout: Dropout probability on each layer's residual branches.
            chunk_length: Number of tokens in a chunked attention block.
        """
        with torch.random.fork_rng(devices=[]):
            super().__init__(config=config)
        self.uses_quark = self._has_quark_layers(config)
        self.layers = nn.ModuleList(
            GraphGPSLayer(
                config=config,
                layer_id=layer_id,
                dropout=dropout,
                chunk_length=chunk_length,
                quark_encoder=self.routing_encoder_for_layer(layer_id),
            )
            for layer_id in range(config.num_hidden_layers)
        )

    def forward(self, hidden: torch.Tensor, edges: torch.Tensor) -> ReformerEncoderOutput:
        """Encode every node and compute the routing objective during training.

        Args:
            hidden: Projected node features of shape [nodes, width].
            edges: Directed connectivity of shape [2, directed_edges].

        Returns:
            Updated node embeddings and any QuARK auxiliary losses.
        """
        compute_auxiliary = self.training and torch.is_grad_enabled() and self.uses_quark
        collect = compute_auxiliary and self._should_update_quark_uniformity_controller()
        for layer in self.layers:
            hidden = layer(hidden, edges, collect_controller_metadata=collect)

        losses: dict[str, torch.Tensor] = {}
        if compute_auxiliary:
            losses = self.routing_objective_losses(
                attention_modules=(cast(GraphGPSLayer, layer).attention for layer in self.layers)
            )
        return ReformerEncoderOutput(hidden, [], losses)


class CityGraphGPS(nn.Module):
    """GraphGPS with GCN local branches and one global attention operator per layer."""

    def __init__(
        self,
        *,
        config: ConfigCustomReformerEncoder,
        method: str,
        in_channels: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        """Build a full-graph classifier with a common backbone across attention methods.

        Args:
            config: Layer dimensions and method-specific attention settings.
            method: Name of a supported global attention operator.
            in_channels: Number of input features per node.
            num_classes: Number of output logits per node.
            dropout: Dropout probability on the GraphGPS residual branches.

        Raises:
            ValueError: If layers or attention settings do not match the requested method.
        """
        super().__init__()
        attention = config.config_attention
        if attention is None or config.num_hidden_layers == 0:
            raise ValueError("GraphGPS requires attention settings and at least one layer.")
        if any(name != method for name in config.attn_layers):
            raise ValueError("GraphGPS requires the same global attention operator in every layer.")
        if attention.num_attn_heads * attention.attn_head_size != config.hidden_size:
            raise ValueError("The total GraphGPS attention head width must equal the hidden width.")
        self.config: ConfigCustomReformerEncoder = config
        self.attn_type: str = method
        self.input_projection = nn.Linear(in_channels, config.hidden_size)
        self.trunk = GraphGPSStack(
            config=config,
            dropout=dropout,
            chunk_length=attention.attn_chunk_length,
        )
        self.classifier = nn.Linear(config.hidden_size, num_classes)

    def forward(self, data: Data) -> tuple[torch.Tensor, ReformerEncoderOutput]:
        """Predict every node and collect the training-time QuARK routing objective.

        Args:
            data: Label-free graph with `x` of shape [nodes, in_channels] and
                `edge_index` of shape [2, directed_edges].

        Returns:
            A tuple of logits of shape [nodes, num_classes] in release order and
            encoder outputs containing the final embeddings and any training-time routing losses.
        """
        features: torch.Tensor = data.x
        edges: torch.Tensor = data.edge_index
        hidden: torch.Tensor = self.input_projection(features)
        output: ReformerEncoderOutput = self.trunk(hidden, edges)
        return self.classifier(output.hidden_states), output
