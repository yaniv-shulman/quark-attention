"""Full-graph GraphGPS node classifier for the City-Networks attention comparison."""

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from quark_attention.models.transformer.custom_reformer.config import ConfigCustomReformerEncoder
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
    ReformerAttention,
    ReformerEncoderOutput,
    ReformerLayer,
)


class GraphGPSLayer(nn.Module):
    """Combine parallel graph convolution and global attention before the feed-forward update."""

    def __init__(self, *, width: int, heads: int, dropout: float, chunk_length: int) -> None:
        """
        Args:
            width: Model dimension.
            heads: Number of global attention heads.
            dropout: Dropout on the local, global, and feed-forward branches.
            chunk_length: Chunk size used when padding LSH attention inputs.
        """
        super().__init__()
        self.convolution = GCNConv(width, width)
        self.attention: ReformerAttention
        # Retain the pilot's projection initialization and seeded draws during model construction.
        self._output_projection: nn.Linear | None = nn.MultiheadAttention(width, heads).out_proj
        self.local_norm = nn.BatchNorm1d(width)
        self.global_norm = nn.BatchNorm1d(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(dropout)
        self.chunk_length = chunk_length

    def set_attention(self, attention: ReformerAttention) -> None:
        """Install the comparison operator using the shared output projection.

        Args:
            attention: Configured replacement for this layer's global attention.

        Raises:
            ValueError: If the layer already has an attention operator.
        """
        if self._output_projection is None:
            raise ValueError("Global attention has already been installed.")
        attention.layer_norm = nn.Identity()
        attention.output.dense = self._output_projection
        self._output_projection = None
        self.attention = attention

    def _global_update(self, hidden: torch.Tensor, *, collect_controller_metadata: bool) -> torch.Tensor:
        """Run global attention on all nodes and return updates in node order."""
        attention = self.attention
        nodes = hidden.shape[0]
        tokens = hidden.unsqueeze(0)
        mask = None
        if attention.attn_type == "lsh":
            padded_nodes = nodes + (-nodes % self.chunk_length)
            if padded_nodes != nodes:
                tokens = F.pad(tokens, (0, 0, 0, padded_nodes - nodes))
                mask = torch.arange(padded_nodes, device=hidden.device).unsqueeze(0) < nodes
        output = attention(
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
        """
        Args:
            config: Common layer dimensions and method-specific attention settings.
            method: Name of a supported global attention operator.
            in_channels: Number of node features.
            num_classes: Number of output classes.
            dropout: Dropout on the GraphGPS residual branches.

        Raises:
            ValueError: If layers or attention settings do not match the requested method.
        """
        super().__init__()
        attention = config.config_attention
        if attention is None or config.num_hidden_layers == 0:
            raise ValueError("GraphGPS requires attention settings and at least one layer.")
        if any(name != method for name in config.attn_layers):
            raise ValueError("GraphGPS requires the same global attention operator in every layer.")
        self.config = config
        self.attn_type = method
        self.input_projection = nn.Linear(in_channels, config.hidden_size)
        layers = nn.ModuleList(
            GraphGPSLayer(
                width=config.hidden_size,
                heads=attention.num_attn_heads,
                dropout=dropout,
                chunk_length=attention.attn_chunk_length,
            )
            for _ in config.attn_layers
        )
        self.classifier = nn.Linear(config.hidden_size, num_classes)
        # Reproduce the pilot's attention initialization and preserve the RNG stream across methods.
        with torch.random.fork_rng(devices=[]):
            encoder = CustomReformerEncoder(config=config)
        for graph_layer, reformer_layer in zip(layers, encoder.layers, strict=True):
            cast(GraphGPSLayer, graph_layer).set_attention(cast(ReformerLayer, reformer_layer).attention)
        # The encoder owns the attention layers, routers, and controller state. GraphGPS supplies
        # the residual blocks and evaluates them with ordinary autograd instead of the reversible forward.
        encoder.layers = layers
        encoder.layer_norm = nn.Identity()
        self.trunk = encoder

    def forward(self, data: Data) -> tuple[torch.Tensor, ReformerEncoderOutput]:
        """Predict every node and collect the training-time QuARK routing objective.

        Args:
            data: Label-free graph with features [nodes, channels] and edges [2, directed_edges].

        Returns:
            Node logits in release order and the common encoder output with optional routing losses.
        """
        encoder = self.trunk
        compute_auxiliary = self.training and torch.is_grad_enabled() and self.attn_type == "quark"
        collect = compute_auxiliary and encoder._should_update_quark_uniformity_controller()
        hidden = self.input_projection(data.x)
        for layer in encoder.layers:
            hidden = layer(hidden, data.edge_index, collect_controller_metadata=collect)
        losses = encoder._compute_quark_auxiliary_losses() if compute_auxiliary else {}
        return self.classifier(hidden), ReformerEncoderOutput(hidden, [], losses)
