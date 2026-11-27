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


class GraphReformerOpenABCD(nn.Module):
    """Graph-level OpenABC-D regressor backed by the shared custom Reformer."""

    def __init__(
        self,
        *,
        reformer_config: ConfigCustomReformerEncoder,
        node_feature_dim: int,
        recipe_feature_dim: int,
        num_targets: int,
    ) -> None:
        super().__init__()
        self.config = reformer_config
        self.recipe_feature_dim = recipe_feature_dim

        if node_feature_dim <= 0:
            raise ValueError("node_feature_dim must be positive.")

        if recipe_feature_dim < 0:
            raise ValueError("recipe_feature_dim must be nonnegative.")

        if num_targets <= 0:
            raise ValueError("num_targets must be positive.")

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
        regression_input_dim = 2 * reformer_config.hidden_size + recipe_feature_dim

        self.graph_pred_linear = nn.Sequential(
            nn.LayerNorm(regression_input_dim),
            nn.Linear(regression_input_dim, reformer_config.hidden_size),
            nn.GELU(),
            nn.Linear(reformer_config.hidden_size, num_targets),
        )

    def forward(
        self,
        data: Batch,
    ) -> Tuple[torch.Tensor, ReformerEncoderOutput]:
        node_features = self.node_encoder(data.x.to(dtype=torch.float))
        inputs_embeds, attention_mask = to_dense_batch(node_features, data.batch)

        if self.config.config_attention is None:
            raise ValueError("OpenABC-D GraphReformer requires config_attention.")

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

        if self.recipe_feature_dim > 0:
            recipe_features = data.recipe_features.to(
                device=graph_embedding.device,
                dtype=graph_embedding.dtype,
            )

            graph_embedding = torch.cat([graph_embedding, recipe_features], dim=-1)

        return self.graph_pred_linear(graph_embedding), encoder_outputs
