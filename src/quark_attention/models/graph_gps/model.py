"""GraphGPS layers with local graph convolution and global attention."""

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

from quark_attention.models.attention.config import ConfigEncoderAttention
from quark_attention.models.graph_gps.config import ConfigGraphGPS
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
        config: ConfigGraphGPS,
        attention_config: ConfigEncoderAttention,
        layer_id: int,
        quark_encoder: nn.Module | None,
        attention_seed: int,
    ) -> None:
        """Initialize the local, global, and feed-forward blocks of one GraphGPS layer.

        Args:
            config: Dimensions and dropout for the GraphGPS backbone.
            attention_config: Encoder settings for the shared global attention wrapper.
            layer_id: Zero-based layer index.
            quark_encoder: Router for this layer when it uses QuARK.
            attention_seed: CPU initialization seed for the global attention operator.
        """
        super().__init__()
        width = config.hidden_size
        self.convolution: GCNConv = GCNConv(width, width)
        projection = nn.Linear(width, width)

        if projection.bias is not None:
            nn.init.zeros_(projection.bias)

        # Seed the fork so attention draws differ from the subsequent shared feed-forward draws.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(attention_seed)

            self.attention = TransformerAttention(
                config=attention_config,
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
            nn.Dropout(config.dropout),
            nn.Linear(feed_forward_size, width),
            nn.Dropout(config.dropout),
        )

        self.output_norm = nn.BatchNorm1d(width)
        self.dropout = nn.Dropout(config.dropout)
        self.chunk_length = config.config_attention.attn_chunk_length

    def _global_update(self, hidden: torch.Tensor, *, collect_controller_metadata: bool) -> torch.Tensor:
        """Apply global attention to one full-graph token sequence.

        Args:
            hidden: Node embeddings of shape `[num_nodes, hidden_size]` in input node order.
            collect_controller_metadata: Whether to collect sampled hard bucket assignments for QuARK feedback.

        Returns:
            Projected attention updates of shape `[num_nodes, hidden_size]` in input node order,
            with any LSH padding removed.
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
        """Update node embeddings using all graph nodes and edges.

        Args:
            hidden: Node embeddings of shape `[num_nodes, hidden_size]`.
            edges: Integer edge indices of shape `[2, num_directed_edges]` into the rows of `hidden`.
            collect_controller_metadata: Collect QuARK samples for the current controller update.

        Returns:
            Updated embeddings of shape `[num_nodes, hidden_size]` in input node order.
        """
        local = self.local_norm(hidden + self.dropout(self.convolution(hidden, edges)))

        global_ = self.global_norm(
            hidden + self.dropout(self._global_update(hidden, collect_controller_metadata=collect_controller_metadata))
        )

        combined = local + global_
        return self.output_norm(combined + self.feed_forward(combined))


class GraphGPSStack(QuarkRouting):
    """Run the GraphGPS layers and collect any QuARK routing losses."""

    def __init__(self, *, config: ConfigGraphGPS) -> None:
        """Build the configured GraphGPS layers and their shared routing state.

        Args:
            config: Dimensions and global attention settings for the stack.

        Raises:
            ValueError: If the stack is empty or the attention heads do not span the hidden width.
        """
        attention = config.config_attention

        if config.num_hidden_layers == 0:
            raise ValueError("GraphGPS requires at least one layer.")

        if attention.num_attn_heads * attention.attn_head_size != config.hidden_size:
            raise ValueError("The total GraphGPS attention head width must equal the hidden width.")

        attention_config = ConfigEncoderAttention(
            attn_layers=config.attn_layers,
            hidden_size=config.hidden_size,
            config_attention=attention,
            max_sequence_length=config.max_sequence_length,
        )

        # Use a local generator to assign separate seeds without advancing the backbone RNG.
        generator = torch.Generator(device="cpu").manual_seed(torch.initial_seed())
        seeds: list[int] = torch.randint(2**32, (1 + config.num_hidden_layers,), generator=generator).tolist()
        routing_seed, *attention_seeds = seeds

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(routing_seed)
            super().__init__(config=attention_config)

        self.uses_quark = self._has_quark_layers(attention_config)

        self.layers = nn.ModuleList(
            GraphGPSLayer(
                config=config,
                attention_config=attention_config,
                layer_id=layer_id,
                quark_encoder=self.routing_encoder_for_layer(layer_id),
                attention_seed=attention_seed,
            )
            for layer_id, attention_seed in enumerate(attention_seeds)
        )

    def forward(self, hidden: torch.Tensor, edges: torch.Tensor) -> ReformerEncoderOutput:
        """Encode every node and compute the routing objective during training.

        Args:
            hidden: Projected node features of shape `[num_nodes, hidden_size]`.
            edges: Integer edge indices of shape `[2, num_directed_edges]` into the rows of `hidden`.

        Returns:
            Encoder output with `hidden_states` of shape `[num_nodes, hidden_size]` in input node
            order and scalar QuARK routing losses when computed.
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
