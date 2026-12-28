"""Full-graph GraphGPS node classifier for the City-Networks attention comparison.

This implementation follows the GraphGPS architecture used by Liang et al. in City-Networks, with the width and training
budget specified by the QuARK benchmark.

Reference implementation: https://github.com/LeonResearch/City-Networks
"""

import torch
from torch import nn
from torch_geometric.data import Data

from quark_attention.models.graph_gps.config import ConfigGraphGPS
from quark_attention.models.graph_gps.model import GraphGPSStack
from quark_attention.models.transformer.custom_reformer.model import ReformerEncoderOutput


class CityGraphGPS(nn.Module):
    """GraphGPS with GCN local branches and one global attention operator per layer."""

    def __init__(
        self,
        *,
        config: ConfigGraphGPS,
        method: str,
        in_channels: int,
        num_classes: int,
    ) -> None:
        """Build a full-graph classifier with a common backbone across attention methods.

        Args:
            config: Layer dimensions and method-specific attention settings.
            method: Name of a supported global attention operator.
            in_channels: Number of input features per node.
            num_classes: Number of output logits per node.

        Raises:
            ValueError: If layers or attention settings do not match the requested method.
        """
        super().__init__()
        if any(name != method for name in config.attn_layers):
            raise ValueError("GraphGPS requires the same global attention operator in every layer.")

        self.config: ConfigGraphGPS = config
        self.attn_type: str = method
        self.input_projection = nn.Linear(in_channels, config.hidden_size)

        self.trunk = GraphGPSStack(config=config)

        self.classifier = nn.Linear(config.hidden_size, num_classes)

    def forward(self, data: Data) -> tuple[torch.Tensor, ReformerEncoderOutput]:
        """Predict every node and collect the training-time QuARK routing objective.

        Args:
            data: One full graph with node features `x` of shape `[num_nodes, in_channels]` and
                integer edge indices `edge_index` of shape `[2, num_directed_edges]`. Only these
                two fields are read.

        Returns:
            A pair of logits of shape `[num_nodes, num_classes]` and encoder output with final
            embeddings of shape `[num_nodes, hidden_size]`, both in input node order. The encoder
            output includes any training-time QuARK routing losses.
        """
        features: torch.Tensor = data.x
        edges: torch.Tensor = data.edge_index
        hidden: torch.Tensor = self.input_projection(features)
        output: ReformerEncoderOutput = self.trunk(hidden, edges)
        return self.classifier(output.hidden_states), output
