from typing import List, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch

from quark_attention.models.transformer.custom_reformer.config import (
    ConfigCustomReformerEncoder,
)
from quark_attention.models.transformer.custom_reformer.model import (
    CustomReformerEncoder,
    ReformerEncoderOutput,
)


class GraphReformerMalNetTiny(nn.Module):
    """Graph-level MalNetTiny classifier backed by the shared custom Reformer."""

    def __init__(
        self,
        *,
        reformer_config: ConfigCustomReformerEncoder,
        node_feature_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.config = reformer_config

        if node_feature_dim <= 0:
            raise ValueError("node_feature_dim must be positive.")

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, reformer_config.hidden_size),
            nn.LayerNorm(reformer_config.hidden_size),
            nn.GELU(),
        )

        attn_type = reformer_config.attn_layers[0]

        if attn_type not in [
            "lsh",
            "quark",
            "performer",
            "linear_transformer",
            "isab",
            "efficient_attention",
        ]:
            raise ValueError(
                "Attention type must be one of 'lsh', 'quark', 'performer', "
                "'linear_transformer', 'isab', or 'efficient_attention'."
            )

        for attn_layer in reformer_config.attn_layers:
            if attn_layer != attn_type:
                raise ValueError("All attention layers must use the same attention type.")

        self.attn_type = attn_type
        self.reformer_encoder = CustomReformerEncoder(config=reformer_config)
        self.graph_pred_linear = nn.Linear(2 * reformer_config.hidden_size, num_classes)

    def forward(
        self,
        data: Batch,
    ) -> Tuple[torch.Tensor, ReformerEncoderOutput]:
        """
        Classify each graph in a padded batch.

        Args:
            data: Graph batch with node features and graph membership.

        Returns:
            Graph class logits and the encoder output with auxiliary losses.
        """
        node_features = self.node_encoder(data.x.to(dtype=torch.float))
        inputs_embeds, attention_mask = to_dense_batch(node_features, data.batch)

        if self.config.config_attention is None:
            raise ValueError("MalNetTiny GraphReformer requires config_attention.")

        chunk_len: int = self.config.config_attention.attn_chunk_length
        orig_sequence_length = inputs_embeds.shape[1]
        padding_len = (chunk_len - orig_sequence_length % chunk_len) % chunk_len

        if padding_len > 0:
            pad_tokens = torch.zeros(
                inputs_embeds.size(0),
                padding_len,
                inputs_embeds.size(2),
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
            )

            inputs_embeds = torch.cat([inputs_embeds, pad_tokens], dim=1)

            pad_mask = torch.zeros(
                attention_mask.size(0),
                padding_len,
                device=attention_mask.device,
                dtype=torch.bool,
            )

            attention_mask = torch.cat([attention_mask, pad_mask], dim=1)

        head_mask: List[None] = [None] * len(self.config.attn_layers)

        encoder_outputs = self.reformer_encoder(
            hidden_states=inputs_embeds,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

        node_embeddings = encoder_outputs.hidden_states
        unpadded_embeddings = node_embeddings[attention_mask]
        graph_embedding = global_mean_pool(unpadded_embeddings, data.batch)
        return self.graph_pred_linear(graph_embedding), encoder_outputs
