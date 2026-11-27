from typing import List, Optional, Tuple

import torch
from torch import nn
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.nn import GCNConv  # type: ignore[import-untyped]
from torch_geometric.utils import to_dense_batch  # type: ignore[import-untyped]

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
    ReformerEncoderOutput,
)


class NodeReformer(nn.Module):
    """Node-level OGBN-Products classifier backed by the custom Reformer."""

    def __init__(
        self,
        *,
        config: ConfigCustomReformerEncoder,
        in_channels: int,
        num_classes: int,
    ) -> None:
        """
        Args:
            config: Custom Reformer encoder configuration.
            in_channels: Number of input node features.
            num_classes: Number of output node classes.

        Raises:
            ValueError: If dimensions or attention configuration are invalid.
        """
        super().__init__()
        self.config: ConfigCustomReformerEncoder = config
        self.chunk_size_feed_forward: Optional[int] = config.chunk_size_feed_forward

        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")

        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        if config.config_attention is None:
            raise ValueError("Products NodeReformer requires config_attention.")

        if len(config.attn_layers) == 0:
            raise ValueError("Products NodeReformer requires at least one attention layer.")

        gnn_emb_dim: int = config.hidden_size
        self.node_encoder: nn.Linear = nn.Linear(in_channels, gnn_emb_dim)

        self.conv: GCNConv = GCNConv(gnn_emb_dim, gnn_emb_dim)
        self.bn: nn.BatchNorm1d = nn.BatchNorm1d(gnn_emb_dim)

        attn_type: Optional[str] = config.attn_layers[0]

        if attn_type not in (
            "lsh",
            "quark",
            "performer",
            "linear_transformer",
            "isab",
            "efficient_attention",
        ):
            raise ValueError(
                "Attention type must be one of 'lsh', 'quark', 'performer', "
                "'linear_transformer', 'isab', or 'efficient_attention'."
            )

        for attn_layer in config.attn_layers:
            if attn_layer != attn_type:
                raise ValueError("All attention layers must use the same attention type.")

        self.attn_type: str = attn_type
        self.reformer_encoder: CustomReformerEncoder = CustomReformerEncoder(config=config)
        self.node_pred_linear: nn.Linear = nn.Linear(2 * gnn_emb_dim, num_classes)

    def forward(
        self,
        data: Data,
    ) -> Tuple[torch.Tensor, ReformerEncoderOutput]:
        """
        Run Products node classification over one sampled neighborhood batch.

        Args:
            data: PyG sampled node batch. The first `data.batch_size` nodes are
                the seed nodes whose labels are predicted.

        Returns:
            Tuple `(logits, encoder_outputs)` for the sampled seed nodes.
        """
        node_feats: torch.Tensor = self.node_encoder(data.x.to(dtype=torch.float))

        updated_node_feats: torch.Tensor = self.conv(node_feats, data.edge_index)
        updated_node_feats = self.bn(updated_node_feats)
        hidden_states: torch.Tensor = torch.nn.functional.gelu(updated_node_feats)

        inputs_embeds: torch.Tensor
        orig_attention_mask: torch.Tensor
        batch_index: Optional[torch.Tensor] = getattr(data, "batch", None)

        if batch_index is None:
            batch_index = torch.zeros(
                hidden_states.shape[0],
                device=hidden_states.device,
                dtype=torch.long,
            )

        inputs_embeds, orig_attention_mask = to_dense_batch(hidden_states, batch_index)

        if self.config.config_attention is None:
            raise ValueError("Products NodeReformer requires config_attention.")

        chunk_len: int = self.config.config_attention.attn_chunk_length
        orig_sequence_length: int = inputs_embeds.shape[1]
        padding_len: int = (chunk_len - orig_sequence_length % chunk_len) % chunk_len
        attention_mask: torch.Tensor = orig_attention_mask

        if padding_len > 0:
            pad_tokens: torch.Tensor = torch.zeros(
                inputs_embeds.size(0),
                padding_len,
                inputs_embeds.size(2),
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            )

            inputs_embeds = torch.cat([inputs_embeds, pad_tokens], dim=1)

            pad_mask: torch.Tensor = torch.zeros(
                orig_attention_mask.size(0),
                padding_len,
                device=orig_attention_mask.device,
                dtype=torch.bool,
            )

            attention_mask = torch.cat([orig_attention_mask, pad_mask], dim=1)

        head_mask: List[Optional[bool]] = [None] * len(self.config.attn_layers)

        encoder_outputs: ReformerEncoderOutput = self.reformer_encoder(
            hidden_states=inputs_embeds,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

        node_embeddings: torch.Tensor = encoder_outputs.hidden_states[:, :orig_sequence_length, :][orig_attention_mask]
        seed_node_embeddings: torch.Tensor = node_embeddings[: data.batch_size]

        return self.node_pred_linear(seed_node_embeddings), encoder_outputs
