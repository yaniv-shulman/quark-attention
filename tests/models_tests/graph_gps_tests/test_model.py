"""Check the standalone GraphGPS stack."""

import torch

from quark_attention.models.attention.config import ConfigAttention
from quark_attention.models.graph_gps.config import ConfigGraphGPS
from quark_attention.models.graph_gps.model import GraphGPSStack


def test_graphgps_stack_preserves_node_and_feature_axes() -> None:
    """Encode a graph directly from projected features and integer edge indices."""
    num_nodes = 13
    hidden_size = 8
    config = ConfigGraphGPS(
        attn_layers=["linear_transformer"] * 2,
        hidden_size=hidden_size,
        feed_forward_size=16,
        dropout=0.0,
        config_attention=ConfigAttention(attn_head_size=4, num_attn_heads=2, attn_chunk_length=4),
    )
    stack = GraphGPSStack(config=config).eval()
    nodes = torch.arange(num_nodes)
    edges = torch.stack((nodes, (nodes + 1) % num_nodes))
    hidden = torch.arange(num_nodes * hidden_size, dtype=torch.float32).reshape(num_nodes, hidden_size)

    with torch.no_grad():
        output = stack(hidden, edges)

    assert output.hidden_states.shape == (num_nodes, hidden_size)
    assert torch.isfinite(output.hidden_states).all()
    assert output.quark_objective_losses == {}
