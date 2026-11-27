from typing import Optional

import torch
from torch import nn


class ChunkFeedForward(nn.Module):
    """
    Optional chunked linear feed-forward layer.

    The module can apply layer normalization before a linear projection and dropout after it. When the configured chunk
    size is positive and smaller than the selected input dimension, the forward pass splits tensors with
    `torch.split`, so non-divisible tail chunks are supported.
    """

    def __init__(
        self,
        chunk_size_feed_forward: Optional[int],
        input_dim: int,
        output_dim: int,
        bias: bool,
        dropout: float,
        layer_norm_eps: Optional[float],
        chunk_dim: int,
    ) -> None:
        """
        This class implements a chunked feed forward layer to conserve memory where the calculation is done in a chunked
        fashion to save memory along the sequence length dimension. This is useful for long sequences where the feed
        forward layer is the bottleneck in terms of memory usage. Layer normalization can be optionally applied to the
        inputs and dropout can be optionally applied to the output of the linear layer.

        Args:
            chunk_size_feed_forward: The size of the chunks to split the sequence length dimension into. If None or 0,
                the feed forward layer will be applied to the entire sequence length dimension.
            input_dim: The size of the input features, this should be set to 2 * hidden_size due to the RevNet like
                layers.
            output_dim: The size of the output features.
            bias: The flag to include a bias term in the linear layer.
            dropout: The dropout probability to apply to the output of the linear layer.
            layer_norm_eps: The epsilon value for the layer normalization layer. If None no layer normalization is
                applied.
            chunk_dim: The dimension to chunk the feed forward layer along. This is typically the batch or sequence
                dimension.

        Raises:
            ValueError: If dimensions, dropout, or layer-normalization epsilon are invalid.
        """
        super().__init__()

        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("input_dim and output_dim must be positive.")

        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be between 0 and 1.")

        if layer_norm_eps is not None and layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive when provided.")

        self.chunk_size_feed_forward: Optional[int] = (
            chunk_size_feed_forward if chunk_size_feed_forward is None or chunk_size_feed_forward > 0 else None
        )

        self.layer_norm: Optional[nn.LayerNorm] = (
            None if layer_norm_eps is None else nn.LayerNorm(normalized_shape=input_dim, eps=layer_norm_eps)
        )

        self.linear: nn.Linear = nn.Linear(in_features=input_dim, out_features=output_dim, bias=bias)
        self.dropout: Optional[nn.Dropout] = None if dropout == 0 else nn.Dropout(dropout)
        self.chunk_dim: int = chunk_dim

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the chunked feed forward layer. Selects the correct forward pass based on the chunk size.

        Args:
            hidden_states: The input hidden states to the feed forward layer.

        Returns:
            The output of the feed forward layer.
        """
        if self.chunk_size_feed_forward is None or hidden_states.shape[self.chunk_dim] <= self.chunk_size_feed_forward:
            return self.forward_chunk(hidden_states)

        chunk_outputs: list[torch.Tensor] = [
            self.forward_chunk(chunk)
            for chunk in torch.split(
                hidden_states,
                self.chunk_size_feed_forward,
                dim=self.chunk_dim,
            )
        ]

        return torch.cat(chunk_outputs, dim=self.chunk_dim)

    def forward_chunk(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the feed forward layer.

        Args:
            hidden_states: The input hidden states to the feed forward layer.

        Returns:
            The output of the feed forward layer.
        """
        if self.layer_norm is not None:
            hidden_states = self.layer_norm(hidden_states)

        hidden_states = self.linear(hidden_states)

        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)

        return hidden_states
