# Adaptation of the Reformer model from Hugging Face to work with Graphs
#
# Original copyright notice from HuggingFace.

# coding=utf-8
# Copyright 2020 The Trax Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PyTorch REFORMER model.

Implementation notes:
    The reversible stream order intentionally differs from the original Hugging Face Reformer implementation. The
    original code splits the two streams as `(hidden_states, attn_output)` but returns them as
    `(attn_output, hidden_states)`. That is harmless when both streams start from the same tensor, but it breaks the
    more general case where the first stream can be initialized differently. This module keeps the first stream as
    `attn_output` and the second stream as `hidden_states` consistently through forward and backward replay.
"""

import math
import warnings
from collections.abc import Iterable
from contextlib import contextmanager
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
    cast,
)

import torch
from torch import nn
from torch.autograd.function import Function
from torch.nn import ModuleList
from transformers.activations import ACT2FN  # type: ignore[import-untyped]

from quark_attention.models.attention.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigQuarkAttention,
    EncoderAttentionConfig,
)
from quark_attention.models.torch_modules.layers import ChunkFeedForward
from quark_attention.models.transformer.custom_reformer.efficient_attention import (
    EfficientAttention,
)
from quark_attention.models.transformer.custom_reformer.isab_attention import (
    ISABAttention,
)
from quark_attention.models.transformer.custom_reformer.linear_transformer_attention import (
    LinearTransformerAttention,
)
from quark_attention.models.transformer.custom_reformer.lsh_attention import (
    LSHSelfAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_model_diagnostics import (
    record_quark_bucket_attention_diagnostics,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import zero_loss

from .config import ConfigCustomReformerEncoder
from .performer_attention import PerformerAttention
from .quark_attention import QuarkAttention


def _require_attention_config(config: EncoderAttentionConfig) -> ConfigAttention:
    """
    Return the required attention config or fail early with a clear error.

    Args:
        config: Encoder configuration.

    Returns:
        Non-null attention configuration.

    Raises:
        ValueError: If the encoder config does not define `config_attention`.
    """
    if config.config_attention is None:
        raise ValueError("CustomReformerEncoder requires config_attention.")

    return config.config_attention


class AttentionOutput(NamedTuple):
    """
    Output from a projected attention block.

    Attributes:
        hidden_states: Attention output projected back to model hidden size.
        buckets: Optional bucket IDs reported by bucketed attention layers.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor]


class ReversibleRngState(NamedTuple):
    """
    PyTorch RNG state captured for one reversible recomputation segment.

    Attributes:
        cpu_rng_state: CPU RNG state captured before the original forward segment.
        cuda_rng_states: Per-device CUDA RNG states captured before the original forward segment.
    """

    cpu_rng_state: torch.Tensor
    cuda_rng_states: Tuple[Tuple[int, torch.Tensor], ...]


class ReformerLayerRngStates(NamedTuple):
    """
    RNG states captured for one reversible layer forward graph.

    Attributes:
        attention: RNG state before the attention segment.
        feed_forward: RNG state before the feed-forward segment.
    """

    attention: Optional[ReversibleRngState]
    feed_forward: Optional[ReversibleRngState]


class QuarkAuxiliarySettings(NamedTuple):
    """
    Fully resolved QuARK auxiliary objective settings.

    Attributes:
        num_attn_heads: Number of attention heads represented in sampled query/key vectors.
        attn_head_size: Per-head query/key dimension.
        num_bits: Number of QuARK code bits per attention head.
        detach_samples: Whether the auxiliary objective detaches sampled Q/K and routing inputs before loss computation.
        collision_temperature: Temperature used for relaxed same-bucket probabilities.
        uniformity_weight: Relative weight for the random-pair uniformity penalty.
        auto_uniformity: Whether the uniformity coefficient is controlled automatically.
        target_utilization: Target hard-bucket utilization for the automatic controller.
        uniformity_controller_interval_steps: Real training-forward interval between controller updates.
        utilization_ema_decay: EMA decay for sampled utilization measurements.
        uniformity_controller_rate: Additive log-space controller rate.
        uniformity_weight_min: Minimum automatic uniformity coefficient.
        uniformity_weight_max: Maximum automatic uniformity coefficient.
        eps: Numerical epsilon used by the routing objective.
    """

    num_attn_heads: int
    attn_head_size: int
    num_bits: int
    detach_samples: bool
    collision_temperature: float
    uniformity_weight: float
    auto_uniformity: bool
    target_utilization: float
    uniformity_controller_interval_steps: int
    utilization_ema_decay: float
    uniformity_controller_rate: float
    uniformity_weight_min: float
    uniformity_weight_max: float
    eps: float


def _cuda_device_indices(*tensors: Optional[torch.Tensor]) -> Tuple[int, ...]:
    """
    Return sorted CUDA device indices used by the provided tensors.

    Args:
        *tensors: Optional tensors participating in a stochastic segment.

    Returns:
        Unique CUDA device indices.
    """
    device_indices: set[int] = set()
    tensor: Optional[torch.Tensor]

    for tensor in tensors:
        if tensor is None or tensor.device.type != "cuda":
            continue

        device_indices.add(tensor.device.index if tensor.device.index is not None else torch.cuda.current_device())

    return tuple(sorted(device_indices))


def _capture_rng_state(*tensors: Optional[torch.Tensor]) -> ReversibleRngState:
    """
    Capture CPU and relevant CUDA RNG state for a reversible segment.

    Args:
        *tensors: Tensors whose CUDA devices may consume random numbers.

    Returns:
        RNG state snapshot.
    """
    cuda_rng_states: Tuple[Tuple[int, torch.Tensor], ...] = ()

    if torch.cuda.is_available():
        cuda_rng_states = tuple(
            (device_idx, torch.cuda.get_rng_state(device_idx)) for device_idx in _cuda_device_indices(*tensors)
        )

    return ReversibleRngState(
        cpu_rng_state=torch.get_rng_state(),
        cuda_rng_states=cuda_rng_states,
    )


def _restore_rng_state(rng_state: ReversibleRngState) -> None:
    """
    Restore a previously captured RNG state.

    Args:
        rng_state: RNG state snapshot to restore.
    """
    torch.set_rng_state(rng_state.cpu_rng_state)
    device_idx: int
    cuda_rng_state: torch.Tensor

    for device_idx, cuda_rng_state in rng_state.cuda_rng_states:
        torch.cuda.set_rng_state(new_state=cuda_rng_state, device=device_idx)


@contextmanager
def _fork_rng_state(rng_state: ReversibleRngState) -> Iterator[None]:
    """
    Replay a stochastic segment with captured RNG without perturbing caller RNG state.

    Args:
        rng_state: RNG state captured before the original forward segment.
    """
    cuda_devices: List[int] = [device_idx for device_idx, _ in rng_state.cuda_rng_states]

    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        _restore_rng_state(rng_state=rng_state)
        yield


def _resolve_reversible_num_hashes(
    layers: ModuleList,
    num_hashes: Optional[int],
) -> int:
    """
    Resolve the LSH hash-round count used by reversible backward replay.

    Args:
        layers: Reformer layers in the reversible stack.
        num_hashes: Optional caller override.

    Returns:
        Effective number of LSH hash rounds.
    """
    if num_hashes is not None:
        return num_hashes

    layer_module: nn.Module

    for layer_module in layers:
        layer: ReformerLayer = cast(ReformerLayer, layer_module)

        self_attention = cast(
            LSHSelfAttention
            | QuarkAttention
            | PerformerAttention
            | LinearTransformerAttention
            | ISABAttention
            | EfficientAttention,
            layer.attention.self_attention,
        )

        if isinstance(self_attention, LSHSelfAttention):
            return self_attention.num_hashes

    return 1


class SelfAttentionOutput(Protocol):
    """
    Common structural contract for concrete self-attention output containers.
    """

    @property
    def hidden_states(self) -> torch.Tensor:
        """Return attention output states before the wrapper output projection."""
        ...

    @property
    def buckets(self) -> Optional[torch.Tensor]:
        """Return optional bucket IDs needed by reversible bucketed-attention replay."""
        ...


class ReformerOutput(NamedTuple):
    """
    Output from one reversible Reformer layer.

    Attributes:
        hidden_states: Second reversible stream after feed-forward update.
        attn_output: First reversible stream after attention update.
        buckets: Optional bucket IDs used by bucketed attention.
        rng_states: Optional RNG snapshots used to replay stochastic segments.
    """

    hidden_states: torch.Tensor
    attn_output: torch.Tensor
    buckets: Optional[torch.Tensor]
    rng_states: Optional[ReformerLayerRngStates]


class ReformerBackwardOutput(NamedTuple):
    """
    State carried while manually backpropagating through reversible layers.

    Attributes:
        attn_output: Reconstructed first reversible stream.
        hidden_states: Reconstructed second reversible stream.
        grad_attn_output: Gradient for the first reversible stream.
        grad_hidden_states: Gradient for the second reversible stream.
    """

    attn_output: torch.Tensor
    hidden_states: torch.Tensor
    grad_attn_output: torch.Tensor
    grad_hidden_states: torch.Tensor


class QuarkAuxiliarySampleMetadata(NamedTuple):
    """
    Metadata needed to recompute QuARK auxiliary samples during reversible backward.
    """

    sampled_batch_ids: torch.Tensor
    sampled_token_ids: torch.Tensor
    sampled_valid_mask: torch.Tensor
    sampled_num_batch_rows: int


class ReformerBackwardContext(NamedTuple):
    """
    Immutable snapshot of autograd context fields needed by reversible backward replay.

    Attributes:
        layers: Reformer layers to replay in reverse order.
        all_buckets: Per-layer compressed bucket caches captured during forward.
        all_rng_states: Per-layer RNG states captured during forward.
        all_quark_auxiliary_metadata: Optional QuARK auxiliary sample metadata per layer.
        all_quark_auxiliary_rng_states: RNG states captured while computing reversible QuARK auxiliary losses.
        head_mask: Per-layer attention-head masks.
        attention_mask: Optional valid-token mask.
        num_hashes: Resolved LSH hash-round count used by reversible replay.
        quark_auxiliary_settings: Optional QuARK auxiliary settings used for no-detach gradients.
        quark_auxiliary_loss_normalizer: Number of QuARK layers used to normalize auxiliary loss gradients.
        autocast_device_type: Device type used for autocast replay.
        autocast_enabled: Whether autocast was enabled during the original forward.
        autocast_dtype: Autocast dtype captured from the original forward context.
    """

    layers: ModuleList
    all_buckets: Tuple[Optional[torch.Tensor], ...]
    all_rng_states: Tuple[Optional[ReformerLayerRngStates], ...]
    all_quark_auxiliary_metadata: Tuple[Optional[QuarkAuxiliarySampleMetadata], ...]
    all_quark_auxiliary_rng_states: Tuple[Optional[ReversibleRngState], ...]
    head_mask: Sequence[Optional[torch.Tensor]]
    attention_mask: Optional[torch.Tensor]
    num_hashes: int
    quark_auxiliary_settings: Optional[QuarkAuxiliarySettings]
    quark_auxiliary_loss_normalizer: int
    autocast_device_type: str
    autocast_enabled: bool
    autocast_dtype: torch.dtype


class QuarkAuxiliaryLayerSampleCache(NamedTuple):
    """
    Raw auxiliary sample cache popped from one QuARK attention layer.

    Attributes:
        layer_idx: Encoder-layer index that produced the samples.
        quark_attention: QuARK attention module that owns backend metadata for the samples.
        sampled_queries: Optional sampled query vectors.
        sampled_keys: Optional sampled key vectors.
        sampled_routing_inputs: Optional sampled inputs for this layer's QuARK encoder.
        sampled_batch_ids: Optional sampled batch row IDs.
        sampled_token_ids: Optional sampled flattened token IDs.
        sampled_valid_mask: Optional valid-sample mask.
        sampled_num_batch_rows: Number of original batch rows considered by sampling.
        sampled_full_bucket_ids: Optional full hard bucket IDs for diagnostics.
        sampled_forward_bucket_ids: Optional executed hard bucket IDs for sampled tokens.
        sampled_forward_valid_bucket_counts: Optional true valid-token counts for sampled rows and heads.
        sampled_token_id_sequence_length: Optional original sequence length for flattened token IDs.
    """

    layer_idx: int
    quark_attention: QuarkAttention
    sampled_queries: Optional[torch.Tensor]
    sampled_keys: Optional[torch.Tensor]
    sampled_routing_inputs: Optional[torch.Tensor]
    sampled_batch_ids: Optional[torch.Tensor]
    sampled_token_ids: Optional[torch.Tensor]
    sampled_valid_mask: Optional[torch.Tensor]
    sampled_num_batch_rows: Optional[int]
    sampled_full_bucket_ids: Optional[torch.Tensor]
    sampled_forward_bucket_ids: Optional[torch.Tensor]
    sampled_forward_valid_bucket_counts: Optional[torch.Tensor]
    sampled_token_id_sequence_length: Optional[int]


class QuarkAuxiliaryLayerSamples(NamedTuple):
    """
    Validated non-empty auxiliary samples for one QuARK attention layer.
    """

    layer_idx: int
    quark_attention: QuarkAttention
    sampled_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sampled_routing_inputs: torch.Tensor
    sampled_batch_ids: torch.Tensor
    sampled_token_ids: torch.Tensor
    sampled_valid_mask: torch.Tensor
    sampled_num_batch_rows: int
    sampled_full_bucket_ids: Optional[torch.Tensor]
    sampled_forward_bucket_ids: Optional[torch.Tensor]
    sampled_forward_valid_bucket_counts: Optional[torch.Tensor]
    sampled_token_id_sequence_length: Optional[int]


class QuarkAuxiliaryLayerLossInputs(NamedTuple):
    """
    Auxiliary sample tensors prepared for loss computation.
    """

    sampled_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sampled_routing_inputs: torch.Tensor
    sampled_batch_ids: torch.Tensor
    sampled_token_ids: torch.Tensor
    sampled_valid_mask: torch.Tensor


class QuarkAuxiliaryLayerLosses(NamedTuple):
    """
    Raw loss tensors produced from one QuARK attention layer's samples.
    """

    routing_loss: torch.Tensor


class QuarkPreparedAuxiliaryLayer(NamedTuple):
    """
    Prepared QuARK layer samples and metadata used after controller resolution.

    Attributes:
        samples: Validated layer sample cache.
        loss_inputs: Sample tensors prepared according to detach semantics.
        auxiliary_rng_state_idx: Optional RNG-state placeholder index for reversible replay.
        sampled_hard_bucket_ids: Optional executed hard bucket IDs for sampled tokens.
    """

    samples: QuarkAuxiliaryLayerSamples
    loss_inputs: QuarkAuxiliaryLayerLossInputs
    auxiliary_rng_state_idx: Optional[int]
    sampled_hard_bucket_ids: Optional[torch.Tensor]


class QuarkAuxiliaryModules(NamedTuple):
    """
    QuARK routing modules and settings owned by one encoder stack.

    Attributes:
        settings: Resolved auxiliary-loss settings, or `None` when the encoder has no QuARK config.
        shared_encoder: Shared routing-code encoder, or `None` when unused.
        layer_encoders: Independent routing-code encoders, keyed by encoder layer index.
    """

    settings: Optional[QuarkAuxiliarySettings]
    shared_encoder: Optional[nn.Module]
    layer_encoders: nn.ModuleDict


class ReformerEncoderOutput(NamedTuple):
    """
    Output from the custom Reformer encoder.

    Attributes:
        hidden_states: Final normalized encoder states.
        all_hidden_states: Optional per-layer hidden states collected during forward.
        quark_objective_losses: Aggregated QuARK routing objective losses.
    """

    hidden_states: torch.Tensor
    all_hidden_states: List[torch.Tensor]
    quark_objective_losses: Dict[str, torch.Tensor]


class ReformerSelfOutput(nn.Module):
    """
    Projection layer applied after self-attention.

    This maps concatenated attention heads back to the encoder hidden size and
    applies hidden dropout.
    """

    def __init__(self, config: EncoderAttentionConfig, *, projection: nn.Linear | None = None) -> None:
        """
        Initialize the attention output projection.

        Args:
            config: Encoder configuration containing hidden and attention dimensions.
            projection: Optional output projection supplied by the surrounding model.
        """
        super().__init__()
        attention_config: ConfigAttention = _require_attention_config(config)

        all_head_size: int = attention_config.num_attn_heads * attention_config.attn_head_size

        self.dropout: float = config.hidden_dropout_prob

        self.dense: nn.Linear = (
            nn.Linear(all_head_size, config.hidden_size, bias=False) if projection is None else projection
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Project attention output back to model hidden size.

        Args:
            hidden_states: Multi-head attention output.

        Returns:
            Projected hidden states with dropout applied.
        """
        hidden_states = self.dense(hidden_states)

        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        return hidden_states


class TransformerAttention(nn.Module):
    """
    Shared wrapper for the benchmark attention operators and output projection.

    The wrapper optionally normalizes hidden states, dispatches to the configured attention
    implementation, and applies the output projection.
    """

    def __init__(
        self,
        config: EncoderAttentionConfig,
        layer_id: int,
        quark_encoder: Optional[nn.Module],
        *,
        normalize_input: bool = True,
        output_projection: nn.Linear | None = None,
    ) -> None:
        """
        Initialize the configured attention implementation.

        Args:
            config: Encoder configuration.
            layer_id: Index of this attention layer in `config.attn_layers`.
            quark_encoder: Routing encoder used by this QuARK attention layer.
            normalize_input: Apply input layer normalization before the attention operator.
            output_projection: Optional output projection initialized by the surrounding model.

        Raises:
            ValueError: If QuARK attention is configured without a routing encoder.
            NotImplementedError: If the configured attention type is unsupported.
        """
        super().__init__()
        self.layer_id: int = layer_id
        attention_config: ConfigAttention = _require_attention_config(config)
        self.attn_layers: Sequence[Optional[str]] = config.attn_layers
        configured_attn_type: Optional[str] = self.attn_layers[layer_id]

        if configured_attn_type is None:
            raise ValueError(f"Attention layer {layer_id} is not configured in `attn_layers`.")

        self.attn_type: str = configured_attn_type.lower()

        self.layer_norm: nn.Module = (
            nn.LayerNorm(normalized_shape=config.hidden_size, eps=config.layer_norm_eps)
            if normalize_input
            else nn.Identity()
        )

        self.self_attention: nn.Module

        if self.attn_type == "lsh":
            self.self_attention = LSHSelfAttention(config=config, layer_id=layer_id)
        elif self.attn_type == "quark":
            if quark_encoder is None:
                raise ValueError("QuARK attention requires a quark_encoder.")

            self.self_attention = QuarkAttention(
                config=config,
                quark_encoder=quark_encoder,
                layer_id=layer_id,
            )
        elif self.attn_type == "performer":
            self.self_attention = PerformerAttention(
                dim=config.hidden_size,
                heads=attention_config.num_attn_heads,
                dim_head=attention_config.attn_head_size,
                nb_features=attention_config.performer_num_random_features,
                dropout=attention_config.attn_probs_dropout_prob,
                qkv_bias=False,
            )
        elif self.attn_type == "linear_transformer":
            self.self_attention = LinearTransformerAttention(
                dim=config.hidden_size,
                heads=attention_config.num_attn_heads,
                dim_head=attention_config.attn_head_size,
                dropout=attention_config.attn_probs_dropout_prob,
                qkv_bias=False,
            )
        elif self.attn_type == "isab":
            self.self_attention = ISABAttention(
                dim=config.hidden_size,
                heads=attention_config.num_attn_heads,
                dim_head=attention_config.attn_head_size,
                num_inducing_points=attention_config.isab_num_inducing_points,
                dropout=attention_config.attn_probs_dropout_prob,
                qkv_bias=False,
            )
        elif self.attn_type == "efficient_attention":
            self.self_attention = EfficientAttention(
                dim=config.hidden_size,
                heads=attention_config.num_attn_heads,
                dim_head=attention_config.attn_head_size,
                dropout=attention_config.attn_probs_dropout_prob,
                qkv_bias=False,
            )
        else:
            raise NotImplementedError(
                "Only attn layer types 'lsh', 'quark', 'performer', "
                "'linear_transformer', 'isab', and 'efficient_attention' exist, "
                f"but got `config.attn_layers`: "
                f"{self.attn_layers}."
            )

        self.output: ReformerSelfOutput = ReformerSelfOutput(config=config, projection=output_projection)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        num_hashes: Optional[int] = None,
        buckets: Optional[torch.Tensor] = None,
        skip_auxiliary_sampling: bool = False,
        collect_quark_controller_metadata: bool = False,
    ) -> AttentionOutput:
        """
        Compute the normalized attention output for one layer.

        Args:
            hidden_states: Input hidden states for this layer.
            attention_mask: Optional valid-token mask.
            head_mask: Optional attention-head mask.
            num_hashes: Optional LSH hash-round override.
            buckets: Cached LSH buckets used during reversible backpropagation.
            skip_auxiliary_sampling: Whether QuARK attention should skip collecting auxiliary query-key samples.
            collect_quark_controller_metadata: Whether QuARK attention should collect sampled executed-bucket metadata
                for an automatic uniformity-controller update.

        Returns:
            Attention output containing projected hidden states plus diagnostics.
        """
        hidden_states = self.layer_norm(hidden_states)

        self_attention_outputs: SelfAttentionOutput

        if self.attn_type == "quark":
            self_attention_outputs = self.self_attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                head_mask=head_mask,
                buckets=buckets,
                skip_auxiliary_sampling=skip_auxiliary_sampling,
                collect_controller_metadata=collect_quark_controller_metadata,
            )
        elif self.attn_type == "lsh":
            self_attention_outputs = self.self_attention(
                hidden_states=hidden_states,
                head_mask=head_mask,
                attention_mask=attention_mask,
                num_hashes=num_hashes,
                buckets=buckets,
            )
        elif self.attn_type in (
            "performer",
            "linear_transformer",
            "isab",
            "efficient_attention",
        ):
            self_attention_outputs = self.self_attention(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                head_mask=head_mask,
            )

        else:
            raise NotImplementedError(
                "Only 'lsh', 'quark', 'performer', 'linear_transformer', "
                "'isab', and 'efficient_attention' attention types are supported."
            )

        # Extract hidden_states and other potential outputs safely
        attention_output: torch.Tensor = self_attention_outputs.hidden_states
        attention_buckets: Optional[torch.Tensor] = self_attention_outputs.buckets

        if self.attn_type == "quark":
            quark_attention = cast(QuarkAttention, self.self_attention)
            attention_buckets = quark_attention.reversible_bucket_ids
            quark_attention.reversible_bucket_ids = None

        # Final projection is applied consistently
        attention_output = self.output(attention_output)

        return AttentionOutput(
            hidden_states=attention_output,
            buckets=attention_buckets,
        )

    def bucket_cache_dtype(
        self,
        num_hashes: int,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.dtype:
        """
        Return the smallest safe reversible bucket-cache dtype from static attention settings.

        Args:
            num_hashes: Resolved number of LSH hash rounds for this forward.
            attention_mask: Optional valid-token mask. Its presence reserves a padding sentinel bucket.

        Returns:
            Integer dtype that can store this layer's cached bucket IDs.
        """
        max_bucket_id: int

        if self.attn_type == "lsh":
            lsh_attention: LSHSelfAttention = cast(LSHSelfAttention, self.self_attention)

            max_bucket_id = (
                lsh_attention.effective_bucket_count(has_attention_mask=attention_mask is not None) * num_hashes - 1
            )

            return _bucket_cache_dtype(max_value=max_bucket_id)

        if self.attn_type == "quark":
            quark_attention: QuarkAttention = cast(QuarkAttention, self.self_attention)
            max_bucket_id = 2**quark_attention.num_bits
            return _bucket_cache_dtype(max_value=max_bucket_id)

        return torch.int32


class ReformerAttention(TransformerAttention):
    """Attention wrapper used by the reversible Reformer layers."""


def _capture_quark_auxiliary_metadata(
    layer: "ReformerLayer",
) -> Optional[QuarkAuxiliarySampleMetadata]:
    """
    Capture only cheap sample metadata needed to replay QuARK auxiliary samples.

    Reversible forward normally discards projected Q/K tensors. For no-detach QuARK auxiliary gradients, backward
    recomputes those projections and uses this metadata to gather the exact sampled rows selected during the forward
    graph.

    Args:
        layer: Reformer layer that may contain a `QuarkAttention` module.

    Returns:
        Detached sample IDs and masks for QuARK layers that sampled auxiliary rows, or `None` for non-QuARK layers and
        incomplete sampling state.
    """
    self_attention: nn.Module = layer.attention.self_attention

    if not isinstance(self_attention, QuarkAttention):
        return None

    if (
        self_attention.sampled_batch_ids is None
        or self_attention.sampled_token_ids is None
        or self_attention.sampled_valid_mask is None
        or self_attention.sampled_num_batch_rows is None
    ):
        return None

    return QuarkAuxiliarySampleMetadata(
        sampled_batch_ids=self_attention.sampled_batch_ids.detach(),
        sampled_token_ids=self_attention.sampled_token_ids.detach(),
        sampled_valid_mask=self_attention.sampled_valid_mask.detach(),
        sampled_num_batch_rows=self_attention.sampled_num_batch_rows,
    )


def _gather_quark_auxiliary_samples_from_metadata(
    quark_attention: QuarkAttention,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    metadata: QuarkAuxiliarySampleMetadata,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Recompute Q/K/routing tensors and gather the same row-local samples selected in forward.

    Args:
        quark_attention: QuARK attention module that owns the QKV projection and routing mode.
        hidden_states: Layer-normalized hidden states used to recompute projected Q/K tensors.
        attention_mask: Optional valid-token mask passed through to projection sampling helpers.
        metadata: Forward-sampled flattened token IDs and batch rows.

    Returns:
        Sampled query vectors, key vectors, and routing inputs. Empty metadata returns correctly shaped empty tensors.
    """
    query_vectors: torch.Tensor
    key_vectors: torch.Tensor

    query_vectors, key_vectors, _ = quark_attention._project_qkv_and_maybe_sample(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        skip_auxiliary_sampling=True,
    )

    routing_inputs: torch.Tensor = query_vectors

    if metadata.sampled_batch_ids.numel() == 0:
        return (
            query_vectors.new_empty(metadata.sampled_batch_ids.shape + (query_vectors.shape[-1],)),
            key_vectors.new_empty(metadata.sampled_batch_ids.shape + (key_vectors.shape[-1],)),
            routing_inputs.new_empty(metadata.sampled_batch_ids.shape + (routing_inputs.shape[-1],)),
        )

    sequence_length: int = query_vectors.shape[1]
    sampled_seq_ids: torch.Tensor = metadata.sampled_token_ids - (metadata.sampled_batch_ids * sequence_length)
    sampled_queries: torch.Tensor = query_vectors[metadata.sampled_batch_ids, sampled_seq_ids]
    sampled_keys: torch.Tensor = key_vectors[metadata.sampled_batch_ids, sampled_seq_ids]
    sampled_routing_inputs: torch.Tensor = routing_inputs[metadata.sampled_batch_ids, sampled_seq_ids]

    return sampled_queries, sampled_keys, sampled_routing_inputs


def _compute_quark_auxiliary_losses_from_recomputed_samples(
    quark_encoder: nn.Module,
    quark_auxiliary_settings: "QuarkAuxiliarySettings",
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    sampled_routing_inputs: torch.Tensor,
    metadata: QuarkAuxiliarySampleMetadata,
) -> torch.Tensor:
    """
    Compute one layer's raw QuARK routing loss from recomputed differentiable samples.

    Args:
        quark_encoder: Routing-code encoder for the replayed layer.
        quark_auxiliary_settings: Resolved auxiliary objective settings.
        sampled_queries: Recomputed sampled query vectors.
        sampled_keys: Recomputed sampled key vectors.
        sampled_routing_inputs: Recomputed sampled encoder inputs.
        metadata: Forward-sampled token IDs, batch rows, and valid-sample mask.

    Returns:
        Raw routing loss for one layer. Empty sample tensors return a differentiable-compatible scalar zero loss.
    """
    if sampled_queries.numel() == 0:
        return zero_loss(
            device=sampled_routing_inputs.device,
            dtype=sampled_routing_inputs.dtype,
        )

    query_binary_logits: torch.Tensor = quark_encoder(sampled_routing_inputs)
    key_binary_logits: torch.Tensor = query_binary_logits

    return QuarkAttention.alignment_uniformity_routing_loss(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        query_binary_logits=query_binary_logits,
        key_binary_logits=key_binary_logits,
        num_attn_heads=quark_auxiliary_settings.num_attn_heads,
        num_bits=quark_auxiliary_settings.num_bits,
        attn_head_size=quark_auxiliary_settings.attn_head_size,
        collision_temperature=quark_auxiliary_settings.collision_temperature,
        uniformity_weight=quark_auxiliary_settings.uniformity_weight,
        eps=quark_auxiliary_settings.eps,
        sampled_batch_ids=metadata.sampled_batch_ids,
        sampled_token_ids=metadata.sampled_token_ids,
        sampled_valid_mask=metadata.sampled_valid_mask,
        num_batch_rows=metadata.sampled_num_batch_rows,
    )


class ReformerFeedForwardDense(nn.Module):
    """
    First projection in the Reformer feed-forward block.

    This maps from `hidden_size` to `feed_forward_size`, applies dropout, and then
    applies the configured activation function.
    """

    def __init__(self, config: ConfigCustomReformerEncoder) -> None:
        """
        Initialize the dense feed-forward projection.

        Args:
            config: Encoder configuration containing feed-forward dimensions.
        """
        super().__init__()
        self.dropout: float = config.hidden_dropout_prob

        if isinstance(config.hidden_act, str):
            self.act_fn: Any = ACT2FN[config.hidden_act]
        else:
            self.act_fn = config.hidden_act

        self.dense: nn.Linear = nn.Linear(in_features=config.hidden_size, out_features=config.feed_forward_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply dense projection, dropout, and activation.

        Args:
            hidden_states: Input hidden states.

        Returns:
            Activated feed-forward hidden states.
        """
        hidden_states = self.dense(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = self.act_fn(hidden_states)
        return hidden_states


class ReformerFeedForwardOutput(nn.Module):
    """
    Output projection in the Reformer feed-forward block.

    This maps from `feed_forward_size` back to `hidden_size` and applies hidden
    dropout.
    """

    def __init__(self, config: ConfigCustomReformerEncoder) -> None:
        """
        Initialize the feed-forward output projection.

        Args:
            config: Encoder configuration containing feed-forward dimensions.
        """
        super().__init__()
        self.dropout: float = config.hidden_dropout_prob
        self.dense: nn.Linear = nn.Linear(config.feed_forward_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Project feed-forward states back to hidden size.

        Args:
            hidden_states: Feed-forward hidden states.

        Returns:
            Projected hidden states with dropout applied.
        """
        hidden_states = self.dense(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        return hidden_states


class ChunkReformerFeedForward(nn.Module):
    """
    Layer-normalized feed-forward block for a reversible Reformer layer.

    When `config.chunk_size_feed_forward` is positive and smaller than the input sequence length, the block is applied
    to `torch.split` chunks to reduce peak memory. A value of `None` or `0` disables chunking.
    """

    def __init__(self, config: ConfigCustomReformerEncoder) -> None:
        """
        Initialize the chunk-aware feed-forward block.

        Args:
            config: Encoder configuration.
        """
        super().__init__()
        self.chunk_size_feed_forward: Optional[int] = (
            config.chunk_size_feed_forward
            if config.chunk_size_feed_forward is not None and config.chunk_size_feed_forward > 0
            else None
        )

        self.seq_len_dim: int = 1
        self.layer_norm: nn.LayerNorm = nn.LayerNorm(normalized_shape=config.hidden_size, eps=config.layer_norm_eps)
        self.dense: ReformerFeedForwardDense = ReformerFeedForwardDense(config=config)
        self.output: ReformerFeedForwardOutput = ReformerFeedForwardOutput(config=config)

    def forward(self, attention_output: torch.Tensor) -> torch.Tensor:
        """
        Apply the feed-forward block, optionally chunked along sequence length.

        Args:
            attention_output: Reversible attention stream after attention update.

        Returns:
            Feed-forward residual update.
        """
        if (
            self.chunk_size_feed_forward is None
            or attention_output.shape[self.seq_len_dim] <= self.chunk_size_feed_forward
        ):
            return self.forward_chunk(attention_output)

        chunk_outputs: list[torch.Tensor] = [
            self.forward_chunk(chunk)
            for chunk in torch.split(
                attention_output,
                self.chunk_size_feed_forward,
                dim=self.seq_len_dim,
            )
        ]

        return torch.cat(chunk_outputs, dim=self.seq_len_dim)

    def forward_chunk(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply one unchunked feed-forward pass.

        Args:
            hidden_states: Hidden states for one chunk or the full sequence.

        Returns:
            Feed-forward output for the provided states.
        """
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dense(hidden_states)
        return self.output(hidden_states)  # type: ignore[no-any-return]


class ReformerLayer(nn.Module):
    """
    One reversible Reformer encoder layer.

    The layer keeps two reversible streams. Attention updates the first stream, and the feed-forward block updates the
    second stream. RNG snapshots are captured by the reversible autograd function so stochastic activations can be
    replayed deterministically during the custom backward pass.
    """

    def __init__(
        self,
        config: ConfigCustomReformerEncoder,
        layer_id: int,
        quark_encoder: Optional[nn.Module],
    ) -> None:
        """
        Initialize one reversible encoder layer.

        Args:
            config: Encoder configuration.
            layer_id: Index of this layer in the encoder.
            quark_encoder: Routing encoder for this layer, if it uses QuARK attention.
        """
        super().__init__()
        self.attention: ReformerAttention = ReformerAttention(
            config=config,
            layer_id=layer_id,
            quark_encoder=quark_encoder,
        )

        self.feed_forward: ChunkReformerFeedForward = ChunkReformerFeedForward(config=config)

    def forward(
        self,
        prev_attn_output: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        num_hashes: Optional[int] = None,
        skip_auxiliary_sampling: bool = False,
        collect_quark_controller_metadata: bool = False,
    ) -> ReformerOutput:
        """
        Run one reversible layer forward pass.

        Args:
            prev_attn_output: First reversible stream from the previous layer.
            hidden_states: Second reversible stream from the previous layer.
            attention_mask: Optional valid-token mask.
            head_mask: Optional per-head attention mask for this layer.
            num_hashes: Optional LSH hash-round override.
            skip_auxiliary_sampling: Whether QuARK attention should skip auxiliary query-key sampling.
            collect_quark_controller_metadata: Whether QuARK attention should collect sampled executed-bucket metadata
                for an automatic uniformity-controller update.

        Returns:
            Updated reversible streams plus attention diagnostics.
        """
        attention_rng_state: Optional[ReversibleRngState] = None
        feed_forward_rng_state: Optional[ReversibleRngState] = None

        with torch.no_grad():
            if self.training:
                attention_rng_state = _capture_rng_state(hidden_states)

            attn_outputs: AttentionOutput = self.attention(
                hidden_states=hidden_states,
                head_mask=head_mask,
                attention_mask=attention_mask,
                num_hashes=num_hashes,
                skip_auxiliary_sampling=skip_auxiliary_sampling,
                collect_quark_controller_metadata=collect_quark_controller_metadata,
            )

            attn_output: torch.Tensor = attn_outputs.hidden_states

            # Implementation of RevNet
            # Y_1 = X_1 + f(X_2)
            attn_output = prev_attn_output + attn_output
            del prev_attn_output

            if self.training:
                feed_forward_rng_state = _capture_rng_state(attn_output)

            # Y_2 = X_2 + g(Y_1)
            hidden_states = hidden_states + self.feed_forward(attn_output)

        rng_states: Optional[ReformerLayerRngStates] = None

        if self.training:
            rng_states = ReformerLayerRngStates(
                attention=attention_rng_state,
                feed_forward=feed_forward_rng_state,
            )

        return ReformerOutput(
            attn_output=attn_output,
            hidden_states=hidden_states,
            buckets=attn_outputs.buckets,
            rng_states=rng_states,
        )

    def backward_pass(
        self,
        next_attn_output: torch.Tensor,
        hidden_states: torch.Tensor,
        grad_attn_output: torch.Tensor,
        grad_hidden_states: torch.Tensor,
        rng_states: Optional[ReformerLayerRngStates],
        num_hashes: int = 1,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        buckets: Optional[torch.Tensor] = None,
        quark_auxiliary_metadata: Optional[QuarkAuxiliarySampleMetadata] = None,
        quark_auxiliary_settings: Optional["QuarkAuxiliarySettings"] = None,
        quark_auxiliary_loss_normalizer: int = 1,
        quark_auxiliary_rng_state: Optional[ReversibleRngState] = None,
        grad_attention_bucket_routing_loss: Optional[torch.Tensor] = None,
    ) -> ReformerBackwardOutput:
        """
        Manually backpropagate through one reversible layer.

        Args:
            next_attn_output: First reversible stream produced by this layer.
            hidden_states: Second reversible stream produced by this layer.
            grad_attn_output: Incoming gradient for `next_attn_output`.
            grad_hidden_states: Incoming gradient for `hidden_states`.
            rng_states: RNG snapshots captured during this forward graph.
            num_hashes: LSH hash rounds used in the forward graph.
            attention_mask: Optional valid-token mask.
            head_mask: Optional per-head attention mask for this layer.
            buckets: Bucket IDs cached from the forward pass.
            quark_auxiliary_metadata: Optional sample metadata for reversible QuARK auxiliary-gradient recomputation.
            quark_auxiliary_settings: Resolved QuARK auxiliary loss settings.
            quark_auxiliary_loss_normalizer: Layer-count normalizer applied to aggregated auxiliary losses.
            quark_auxiliary_rng_state: RNG state captured before this layer's forward auxiliary loss computation.
            grad_attention_bucket_routing_loss: Incoming gradient for the aggregated routing-loss output.

        Returns:
            Reconstructed previous streams and their gradients.
        """
        assert self.training, (
            "If you want to train `ReformerModel` and its variations, make sure to use `model.train()` to put the"
            " model into training mode."
        )

        if rng_states is None or rng_states.feed_forward is None or rng_states.attention is None:
            raise RuntimeError("ReformerLayer.backward_pass requires forward RNG states.")

        requires_cached_buckets: bool = self.attention.attn_type == "quark"

        if self.attention.attn_type == "lsh":
            lsh_attention: LSHSelfAttention = cast(LSHSelfAttention, self.attention.self_attention)

            requires_cached_buckets = hidden_states.shape[1] > lsh_attention.chunk_length

        if requires_cached_buckets and buckets is None:
            raise RuntimeError(
                f"Reversible backward for {self.attention.attn_type} attention requires cached forward bucket IDs."
            )

        with torch.enable_grad():
            next_attn_output.requires_grad = True

            # g(Y_1)
            with _fork_rng_state(rng_state=rng_states.feed_forward):
                res_hidden_states: torch.Tensor = self.feed_forward(next_attn_output)

            res_hidden_states.backward(grad_hidden_states, retain_graph=False)

        with torch.no_grad():
            # X_2 = Y_2 - g(Y_1)
            hidden_states = hidden_states - res_hidden_states
            del res_hidden_states

            next_attn_output_grad: Optional[torch.Tensor] = next_attn_output.grad

            if next_attn_output_grad is None:
                raise RuntimeError("Expected gradient for next_attn_output.")

            grad_attn_output = grad_attn_output + next_attn_output_grad
            next_attn_output.grad = None

        with torch.enable_grad():
            hidden_states.requires_grad = True

            # f(X_2)
            # use cached buckets for backprob if buckets not None for LSHSelfAttention
            with _fork_rng_state(rng_state=rng_states.attention):
                output: torch.Tensor = self.attention(
                    hidden_states=hidden_states,
                    head_mask=head_mask,
                    attention_mask=attention_mask,
                    buckets=buckets,
                    num_hashes=num_hashes,
                    skip_auxiliary_sampling=True,
                ).hidden_states

            backward_tensors: List[torch.Tensor] = [output]
            backward_grads: List[torch.Tensor] = [grad_attn_output]

            if (
                quark_auxiliary_metadata is not None
                and quark_auxiliary_settings is not None
                and isinstance(self.attention.self_attention, QuarkAttention)
                and self.attention.self_attention.auxiliary_detach_samples is False
            ):
                quark_attention: QuarkAttention = self.attention.self_attention
                sampled_queries: torch.Tensor
                sampled_keys: torch.Tensor
                sampled_routing_inputs: torch.Tensor

                normalized_hidden_states: torch.Tensor = self.attention.layer_norm(hidden_states)

                sampled_queries, sampled_keys, sampled_routing_inputs = _gather_quark_auxiliary_samples_from_metadata(
                    quark_attention=quark_attention,
                    hidden_states=normalized_hidden_states,
                    attention_mask=attention_mask,
                    metadata=quark_auxiliary_metadata,
                )

                layer_routing_loss: torch.Tensor

                if quark_auxiliary_rng_state is None:
                    layer_routing_loss = _compute_quark_auxiliary_losses_from_recomputed_samples(
                        quark_encoder=quark_attention.quark_encoder,
                        quark_auxiliary_settings=quark_auxiliary_settings,
                        sampled_queries=sampled_queries,
                        sampled_keys=sampled_keys,
                        sampled_routing_inputs=sampled_routing_inputs,
                        metadata=quark_auxiliary_metadata,
                    )
                else:
                    with _fork_rng_state(rng_state=quark_auxiliary_rng_state):
                        layer_routing_loss = _compute_quark_auxiliary_losses_from_recomputed_samples(
                            quark_encoder=quark_attention.quark_encoder,
                            quark_auxiliary_settings=quark_auxiliary_settings,
                            sampled_queries=sampled_queries,
                            sampled_keys=sampled_keys,
                            sampled_routing_inputs=sampled_routing_inputs,
                            metadata=quark_auxiliary_metadata,
                        )

                loss_normalizer: float = float(max(1, quark_auxiliary_loss_normalizer))

                if grad_attention_bucket_routing_loss is not None and layer_routing_loss.requires_grad:
                    backward_tensors.append(layer_routing_loss)

                    backward_grads.append(
                        grad_attention_bucket_routing_loss.to(
                            device=layer_routing_loss.device,
                            dtype=layer_routing_loss.dtype,
                        )
                        / loss_normalizer
                    )

            torch.autograd.backward(
                tensors=backward_tensors,
                grad_tensors=backward_grads,
                retain_graph=False,
            )

        with torch.no_grad():
            # X_1 = Y_1 - f(X_2)
            attn_output = next_attn_output - output
            del output, next_attn_output

            hidden_states_grad: Optional[torch.Tensor] = hidden_states.grad

            if hidden_states_grad is None:
                raise RuntimeError("Expected gradient for hidden_states.")

            grad_hidden_states = grad_hidden_states + hidden_states_grad
            hidden_states.grad = None

            hidden_states = hidden_states.detach()

        return ReformerBackwardOutput(
            attn_output=attn_output,
            hidden_states=hidden_states,
            grad_attn_output=grad_attn_output,
            grad_hidden_states=grad_hidden_states,
        )


def _bucket_cache_dtype(max_value: int) -> torch.dtype:
    """
    Choose the smallest safe integer dtype for cached non-negative bucket IDs.

    Args:
        max_value: Maximum bucket ID derived from static attention configuration.

    Returns:
        Integer dtype that can represent `max_value`.
    """
    if max_value <= torch.iinfo(torch.uint8).max:
        return torch.uint8

    if max_value <= torch.iinfo(torch.int16).max:
        return torch.int16

    if max_value <= torch.iinfo(torch.int32).max:
        return torch.int32

    return torch.int64


def _compress_bucket_cache(
    buckets: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """
    Compress cached reversible bucket IDs for storage only.

    Args:
        buckets: Optional bucket ID tensor.
        dtype: Integer storage dtype chosen from static attention configuration.

    Returns:
        Bucket tensor converted to `dtype`, or `None`.
    """
    if buckets is None:
        return None

    return buckets.to(dtype=dtype)


def _decompress_bucket_cache(buckets: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """
    Decode cached reversible bucket IDs before attention replay.

    Args:
        buckets: Optional compressed bucket ID tensor.

    Returns:
        Bucket IDs as `torch.long`, or `None`.
    """
    if buckets is None:
        return None

    return buckets.long()


def _is_autocast_enabled(device_type: str) -> bool:
    """
    Return whether autocast is enabled for a device type.

    Args:
        device_type: Torch device type, such as `"cpu"` or `"cuda"`.

    Returns:
        Whether autocast is currently enabled for that device type.
    """
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled())

        if device_type == "cpu":
            return bool(torch.is_autocast_cpu_enabled())

        return False


def _get_autocast_dtype(device_type: str) -> torch.dtype:
    """
    Return the configured autocast dtype for a device type.

    Args:
        device_type: Torch device type, such as `"cpu"` or `"cuda"`.

    Returns:
        Autocast dtype for the requested device type.
    """
    try:
        return torch.get_autocast_dtype(device_type)
    except TypeError:
        if device_type == "cuda":
            return torch.get_autocast_gpu_dtype()

        if device_type == "cpu":
            return torch.get_autocast_cpu_dtype()

        return torch.bfloat16


def _initial_reformer_backward_output(
    saved_tensors: Tuple[torch.Tensor, torch.Tensor],
    grad_hidden_states: Optional[torch.Tensor],
) -> ReformerBackwardOutput:
    """
    Build the first reversible backward state from saved streams and output gradients.

    Args:
        saved_tensors: Detached `(attn_output, hidden_states)` streams saved by the reversible forward.
        grad_hidden_states: Optional gradient for the concatenated reversible output streams.

    Returns:
        Initial backward replay state. Missing output gradients are represented by zero tensors matching the saved
        streams.
    """
    attn_output: torch.Tensor
    hidden_states: torch.Tensor
    attn_output, hidden_states = saved_tensors

    grad_attn_output: torch.Tensor
    grad_second_stream: torch.Tensor

    if grad_hidden_states is None:
        grad_attn_output = torch.zeros_like(attn_output)
        grad_second_stream = torch.zeros_like(hidden_states)
    else:
        grad_attn_output, grad_second_stream = torch.chunk(
            grad_hidden_states,
            2,
            dim=-1,
        )

    return ReformerBackwardOutput(
        attn_output=attn_output,
        hidden_states=hidden_states,
        grad_attn_output=grad_attn_output,
        grad_hidden_states=grad_second_stream,
    )


def _load_reformer_backward_context(ctx: Any) -> ReformerBackwardContext:
    """
    Read and type the reversible backward replay fields stored on an autograd context.

    Args:
        ctx: PyTorch autograd context populated by `_ReversibleFunction.forward`.

    Returns:
        Typed context snapshot used by `_run_reversible_backward_layers`.
    """
    return ReformerBackwardContext(
        layers=ctx.layers,
        all_buckets=ctx.all_buckets,
        all_rng_states=ctx.all_rng_states,
        all_quark_auxiliary_metadata=ctx.all_quark_auxiliary_metadata,
        all_quark_auxiliary_rng_states=ctx.all_quark_auxiliary_rng_states,
        head_mask=ctx.head_mask,
        attention_mask=ctx.attention_mask,
        num_hashes=ctx.num_hashes,
        quark_auxiliary_settings=ctx.quark_auxiliary_settings,
        quark_auxiliary_loss_normalizer=ctx.quark_auxiliary_loss_normalizer,
        autocast_device_type=ctx.autocast_device_type,
        autocast_enabled=ctx.autocast_enabled,
        autocast_dtype=ctx.autocast_dtype,
    )


def _run_reversible_backward_layers(
    output: ReformerBackwardOutput,
    backward_context: ReformerBackwardContext,
    grad_attention_bucket_routing_loss: Optional[torch.Tensor],
) -> ReformerBackwardOutput:
    """
    Replay reversible layers in reverse order and propagate gradients through them.

    Args:
        output: Initial reconstructed stream state and output gradients.
        backward_context: Typed context fields captured during the reversible forward pass.
        grad_attention_bucket_routing_loss: Optional gradient for QuARK routing auxiliary loss.

    Returns:
        Reconstructed input streams and their gradients after all layers have been replayed.

    Raises:
        AssertionError: If any forward caches remain unused after replay.
    """
    all_buckets: Tuple[Optional[torch.Tensor], ...] = backward_context.all_buckets
    all_rng_states: Tuple[Optional[ReformerLayerRngStates], ...] = backward_context.all_rng_states

    all_quark_auxiliary_metadata: Tuple[Optional[QuarkAuxiliarySampleMetadata], ...] = (
        backward_context.all_quark_auxiliary_metadata
    )

    all_quark_auxiliary_rng_states: Tuple[Optional[ReversibleRngState], ...] = (
        backward_context.all_quark_auxiliary_rng_states
    )

    with torch.autocast(
        device_type=backward_context.autocast_device_type,
        dtype=backward_context.autocast_dtype,
        enabled=backward_context.autocast_enabled,
    ):
        idx: int
        layer_module: nn.Module

        for idx, layer_module in enumerate(backward_context.layers[::-1]):
            layer: ReformerLayer = cast(ReformerLayer, layer_module)

            cached_buckets: Optional[torch.Tensor] = all_buckets[-1]
            all_buckets = all_buckets[:-1]

            buckets: Optional[torch.Tensor] = _decompress_bucket_cache(buckets=cached_buckets)

            rng_states: Optional[ReformerLayerRngStates] = all_rng_states[-1]
            all_rng_states = all_rng_states[:-1]

            quark_auxiliary_metadata: Optional[QuarkAuxiliarySampleMetadata] = all_quark_auxiliary_metadata[-1]

            all_quark_auxiliary_metadata = all_quark_auxiliary_metadata[:-1]
            quark_auxiliary_rng_state: Optional[ReversibleRngState] = None

            if all_quark_auxiliary_rng_states:
                quark_auxiliary_rng_state = all_quark_auxiliary_rng_states[-1]
                all_quark_auxiliary_rng_states = all_quark_auxiliary_rng_states[:-1]

            output = layer.backward_pass(
                next_attn_output=output.attn_output,
                hidden_states=output.hidden_states,
                grad_attn_output=output.grad_attn_output,
                grad_hidden_states=output.grad_hidden_states,
                rng_states=rng_states,
                num_hashes=backward_context.num_hashes,
                head_mask=backward_context.head_mask[len(backward_context.layers) - idx - 1],
                attention_mask=backward_context.attention_mask,
                buckets=buckets,
                quark_auxiliary_metadata=quark_auxiliary_metadata,
                quark_auxiliary_settings=backward_context.quark_auxiliary_settings,
                quark_auxiliary_loss_normalizer=(backward_context.quark_auxiliary_loss_normalizer),
                quark_auxiliary_rng_state=quark_auxiliary_rng_state,
                grad_attention_bucket_routing_loss=grad_attention_bucket_routing_loss,
            )

    assert all_buckets == (), "buckets have to be empty after backpropagation"
    assert all_rng_states == (), "rng states have to be empty after backpropagation"
    assert all_quark_auxiliary_metadata == (), "QuARK auxiliary metadata have to be empty after backpropagation"
    assert all_quark_auxiliary_rng_states == (), "QuARK auxiliary RNG states have to be empty after backpropagation"

    return output


class _ReversibleFunction(Function):
    """
    Custom autograd function for reversible Reformer layers.

    The forward pass avoids storing layer activations. The backward pass reconstructs them layer by layer using saved
    RNG states, following the reversible residual structure used by Reformer-style models.

    Note:
        Backward replay calls `ReformerLayer.backward_pass`, which is defined only for training mode because it relies
        on RNG states captured around dropout-capable layer segments. Normal eval/no-grad inference is supported, but
        eval-mode gradient analysis such as saliency or gradient checking is intentionally unsupported unless a future
        non-reversible autograd forward path is added.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        layers: ModuleList,
        attention_mask: Optional[torch.Tensor],
        head_mask: Sequence[Optional[torch.Tensor]],
        num_hashes: Optional[int],
        all_hidden_states: List[torch.Tensor],
        output_hidden_states: bool,
        skip_auxiliary_sampling: bool,
        collect_quark_controller_metadata: bool,
        reversible_auxiliary_owner: Optional[Any],
        compute_reversible_quark_auxiliary_losses: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run all reversible layers without storing intermediate activations.

        Args:
            ctx: PyTorch autograd context.
            hidden_states: Concatenated reversible streams.
            layers: Reformer layers to execute.
            attention_mask: Optional valid-token mask.
            head_mask: Per-layer head masks.
            num_hashes: Optional LSH hash-round override.
            all_hidden_states: Mutable collector for hidden states.
            output_hidden_states: Whether to collect hidden states.
            skip_auxiliary_sampling: Whether QuARK attention should skip auxiliary query-key sampling.
            collect_quark_controller_metadata: Whether QuARK attention should collect sampled executed-bucket metadata
                for an automatic uniformity-controller update.
            reversible_auxiliary_owner: Encoder that owns shared QuARK auxiliary-loss helpers.
            compute_reversible_quark_auxiliary_losses: Whether to return auxiliary loss proxies from this function.

        Returns:
            Concatenated reversible streams plus optional raw QuARK auxiliary losses.
        """
        all_buckets: Tuple[Optional[torch.Tensor], ...] = ()
        all_rng_states: Tuple[Optional[ReformerLayerRngStates], ...] = ()
        all_quark_auxiliary_metadata: Tuple[Optional[QuarkAuxiliarySampleMetadata], ...] = ()
        all_quark_auxiliary_rng_states: Tuple[Optional[ReversibleRngState], ...] = ()

        autocast_device_type: str = hidden_states.device.type
        ctx.autocast_device_type = autocast_device_type
        ctx.autocast_enabled = _is_autocast_enabled(autocast_device_type)
        ctx.autocast_dtype = _get_autocast_dtype(autocast_device_type)

        resolved_num_hashes: int = _resolve_reversible_num_hashes(
            layers=layers,
            num_hashes=num_hashes,
        )

        # Split input tensor. The first half is the attention output and the second half is the hidden states. When
        # feeding only the hidden states concatenated with itself this splits into the same tensor.
        attn_output, hidden_states = torch.chunk(hidden_states, 2, dim=-1)

        for layer_module, layer_head_mask in zip(layers, head_mask):
            layer: ReformerLayer = cast(ReformerLayer, layer_module)

            if output_hidden_states is True:
                all_hidden_states.append(hidden_states)

            layer_outputs: ReformerOutput = layer(
                prev_attn_output=attn_output,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                head_mask=layer_head_mask,
                num_hashes=num_hashes,
                skip_auxiliary_sampling=skip_auxiliary_sampling,
                collect_quark_controller_metadata=collect_quark_controller_metadata,
            )

            attn_output = layer_outputs.attn_output
            hidden_states = layer_outputs.hidden_states

            if layer_outputs.buckets is None:
                all_buckets = all_buckets + (None,)
            else:
                bucket_cache_dtype: torch.dtype = layer.attention.bucket_cache_dtype(
                    num_hashes=resolved_num_hashes,
                    attention_mask=attention_mask,
                )

                all_buckets = all_buckets + (
                    _compress_bucket_cache(
                        buckets=layer_outputs.buckets,
                        dtype=bucket_cache_dtype,
                    ),
                )

            all_rng_states = all_rng_states + (layer_outputs.rng_states,)

            all_quark_auxiliary_metadata = all_quark_auxiliary_metadata + (_capture_quark_auxiliary_metadata(layer),)

        # Add last layer
        if output_hidden_states is True:
            all_hidden_states.append(hidden_states)

        zero: torch.Tensor = zero_loss(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

        routing_loss: torch.Tensor = zero

        if compute_reversible_quark_auxiliary_losses:
            if reversible_auxiliary_owner is None:
                raise RuntimeError("Reversible QuARK auxiliary losses require an owner encoder.")

            quark_objective_losses: Dict[str, torch.Tensor]
            auxiliary_rng_states: List[Optional[ReversibleRngState]] = []

            quark_objective_losses = reversible_auxiliary_owner._compute_quark_auxiliary_losses(
                auxiliary_rng_states=auxiliary_rng_states
            )

            all_quark_auxiliary_rng_states = tuple(auxiliary_rng_states)

            routing_loss = quark_objective_losses.get(
                "loss_attention_bucket_routing",
                zero,
            )

        # attach params to ctx for backward
        ctx.save_for_backward(attn_output.detach(), hidden_states.detach())
        ctx.layers = layers
        ctx.all_buckets = all_buckets
        ctx.all_rng_states = all_rng_states
        ctx.all_quark_auxiliary_metadata = all_quark_auxiliary_metadata
        ctx.all_quark_auxiliary_rng_states = all_quark_auxiliary_rng_states
        ctx.head_mask = head_mask
        ctx.attention_mask = attention_mask
        ctx.num_hashes = resolved_num_hashes

        ctx.quark_auxiliary_settings = (
            None if reversible_auxiliary_owner is None else reversible_auxiliary_owner.quark_auxiliary_settings
        )

        ctx.quark_auxiliary_loss_normalizer = (
            1 if reversible_auxiliary_owner is None else reversible_auxiliary_owner.quark_layers_loss_count_normalizer
        )

        # Concatenate 2 RevNet outputs
        return (
            torch.cat([attn_output, hidden_states], dim=-1),
            routing_loss,
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_hidden_states: Optional[torch.Tensor],
        grad_attention_bucket_routing_loss: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], ...]:
        """
        Reconstruct layer activations and propagate gradients backward.

        Args:
            ctx: PyTorch autograd context populated by `forward`.
            grad_hidden_states: Gradient for concatenated reversible streams.
            grad_attention_bucket_routing_loss: Gradient for the aggregated QuARK routing auxiliary loss.

        Returns:
            Gradients for `forward` arguments. Only the input hidden states receive gradients; all metadata arguments
            return `None`.
        """
        output: ReformerBackwardOutput = _initial_reformer_backward_output(
            saved_tensors=ctx.saved_tensors,
            grad_hidden_states=grad_hidden_states,
        )

        backward_context: ReformerBackwardContext = _load_reformer_backward_context(ctx)

        output = _run_reversible_backward_layers(
            output=output,
            backward_context=backward_context,
            grad_attention_bucket_routing_loss=grad_attention_bucket_routing_loss,
        )

        grad_hidden_states = torch.cat([output.grad_attn_output, output.grad_hidden_states], dim=-1)

        return (grad_hidden_states, *((None,) * (len(ctx.needs_input_grad) - 1)))


class QuarkRouting(nn.Module):
    """Own the QuARK routing encoders, auxiliary objective, and uniformity controller."""

    quark_uniformity_current_log_weight: torch.Tensor
    quark_uniformity_current_weight: torch.Tensor
    quark_uniformity_utilization_ema: torch.Tensor
    quark_uniformity_last_sampled_utilization: torch.Tensor
    quark_uniformity_last_error: torch.Tensor
    quark_uniformity_controller_step: torch.Tensor
    quark_uniformity_last_update_step: torch.Tensor

    @staticmethod
    def _has_quark_layers(config: EncoderAttentionConfig) -> bool:
        """
        Return whether an encoder config requests any QuARK attention layers.

        Args:
            config: Encoder configuration to inspect.

        Returns:
            `True` when at least one attention layer is configured as QuARK.
        """
        return any(layer_type is not None and layer_type.lower() == "quark" for layer_type in config.attn_layers)

    @classmethod
    def _require_quark_config_if_needed(
        cls,
        config: EncoderAttentionConfig,
        attention_config: ConfigAttention,
    ) -> Optional[ConfigQuarkAttention]:
        """
        Return the optional QuARK config and fail early when QuARK layers need one.

        Args:
            config: Encoder configuration defining the layer attention types.
            attention_config: Resolved attention configuration.

        Returns:
            The configured QuARK attention settings, or `None` for non-QuARK encoders.

        Raises:
            ValueError: If `attn_layers` contains QuARK but no QuARK attention config exists.
        """
        bucket_config: Optional[ConfigBucketAttention] = attention_config.config_bucket_attention

        if cls._has_quark_layers(config=config) and (
            bucket_config is None or bucket_config.config_quark_attention is None
        ):
            raise ValueError(
                "CustomReformerEncoder requires config_bucket_attention.config_quark_attention "
                "when attn_layers contains 'quark'."
            )

        if bucket_config is None:
            return None

        return bucket_config.config_quark_attention

    @staticmethod
    def _build_quark_auxiliary_settings(
        attention_config: ConfigAttention,
        quark_config: ConfigQuarkAttention,
    ) -> QuarkAuxiliarySettings:
        """
        Resolve immutable QuARK auxiliary-loss settings from model configuration.

        Args:
            attention_config: Shared attention dimensions.
            quark_config: QuARK-specific configuration.

        Returns:
            Settings passed to QuARK auxiliary loss helpers.
        """
        return QuarkAuxiliarySettings(
            num_attn_heads=attention_config.num_attn_heads,
            attn_head_size=attention_config.attn_head_size,
            num_bits=quark_config.num_bits,
            detach_samples=quark_config.quark_auxiliary_detach_samples,
            collision_temperature=quark_config.attention_bucket_collision_temperature,
            uniformity_weight=quark_config.attention_bucket_uniformity_weight,
            auto_uniformity=quark_config.attention_bucket_auto_uniformity,
            target_utilization=quark_config.attention_bucket_target_utilization,
            uniformity_controller_interval_steps=(quark_config.attention_bucket_uniformity_controller_interval_steps),
            utilization_ema_decay=quark_config.attention_bucket_utilization_ema_decay,
            uniformity_controller_rate=(quark_config.attention_bucket_uniformity_controller_rate),
            uniformity_weight_min=quark_config.attention_bucket_uniformity_weight_min,
            uniformity_weight_max=quark_config.attention_bucket_uniformity_weight_max,
            eps=quark_config.attention_bucket_loss_eps,
        )

    @classmethod
    def _build_quark_encoder(
        cls,
        config: EncoderAttentionConfig,
        attention_config: ConfigAttention,
        quark_config: ConfigQuarkAttention,
    ) -> nn.Module:
        """
        Build a QuARK routing-code encoder.

        Args:
            config: Encoder configuration containing hidden size and chunking settings.
            attention_config: Shared attention dimensions.
            quark_config: QuARK-specific encoder depth/dropout/bit settings.

        Returns:
            Sequential module that maps sampled routing inputs to per-head bit logits.
        """
        quant_output_dim: int = attention_config.num_attn_heads * quark_config.num_bits

        routing_input_dim: int = attention_config.num_attn_heads * attention_config.attn_head_size

        hidden_dim: int = max(
            1,
            int(round(config.hidden_size * quark_config.encoder_hidden_multiplier)),
        )

        chunk_size_feed_forward: Optional[int] = config.chunk_size_feed_forward

        quark_encoder_layers: List[nn.Module] = [
            ChunkFeedForward(
                chunk_size_feed_forward=chunk_size_feed_forward,
                input_dim=routing_input_dim,
                output_dim=hidden_dim,
                bias=False,
                dropout=0.0,
                layer_norm_eps=None,
                chunk_dim=1,
            ),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(quark_config.encoder_dropout_prob),
        ]

        for _ in range(quark_config.encoder_num_hidden_layers - 1):
            quark_encoder_layers.extend(
                [
                    ChunkFeedForward(
                        chunk_size_feed_forward=chunk_size_feed_forward,
                        input_dim=hidden_dim,
                        output_dim=hidden_dim,
                        bias=False,
                        dropout=0.0,
                        layer_norm_eps=None,
                        chunk_dim=1,
                    ),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(quark_config.encoder_dropout_prob),
                ]
            )

        quark_encoder_layers.append(
            ChunkFeedForward(
                chunk_size_feed_forward=chunk_size_feed_forward,
                input_dim=hidden_dim,
                output_dim=quant_output_dim,
                bias=True,
                dropout=0.0,
                layer_norm_eps=None,
                chunk_dim=1,
            ),
        )

        return nn.Sequential(*quark_encoder_layers)

    @classmethod
    def _build_quark_auxiliary_modules(
        cls,
        config: EncoderAttentionConfig,
        attention_config: ConfigAttention,
    ) -> QuarkAuxiliaryModules:
        """
        Build the shared or per-layer QuARK routing encoders.

        Args:
            config: Encoder configuration.
            attention_config: Resolved attention configuration.

        Returns:
            Shared QuARK settings and the configured routing encoders.
        """
        quark_config: Optional[ConfigQuarkAttention] = cls._require_quark_config_if_needed(
            config=config,
            attention_config=attention_config,
        )

        layer_encoders = nn.ModuleDict()

        if quark_config is None:
            return QuarkAuxiliaryModules(
                settings=None,
                shared_encoder=None,
                layer_encoders=layer_encoders,
            )

        initial_encoder: nn.Module = cls._build_quark_encoder(
            config=config,
            attention_config=attention_config,
            quark_config=quark_config,
        )

        if not quark_config.share_routing_encoder:
            quark_layer_ids = [
                str(layer_id)
                for layer_id, layer_type in enumerate(config.attn_layers)
                if layer_type is not None and layer_type.lower() == "quark"
            ]
            if len(quark_layer_ids) > 0:
                layer_encoders[quark_layer_ids[0]] = initial_encoder

                if len(quark_layer_ids) > 1:
                    # Draw extra routers from a seeded stream without changing backbone initialization.
                    cuda_devices = _cuda_device_indices(next(initial_encoder.parameters()))
                    with torch.random.fork_rng(devices=cuda_devices):
                        seed = int(torch.empty((), dtype=torch.int64, device="cpu").random_().item())
                        torch.default_generator.manual_seed(seed)

                        for device_idx in cuda_devices:
                            with torch.cuda.device(device_idx):
                                torch.cuda.manual_seed(seed)

                        for layer_key in quark_layer_ids[1:]:
                            layer_encoders[layer_key] = cls._build_quark_encoder(
                                config=config,
                                attention_config=attention_config,
                                quark_config=quark_config,
                            )

        return QuarkAuxiliaryModules(
            settings=cls._build_quark_auxiliary_settings(
                attention_config=attention_config,
                quark_config=quark_config,
            ),
            shared_encoder=initial_encoder if quark_config.share_routing_encoder else None,
            layer_encoders=layer_encoders,
        )

    def __init__(self, config: EncoderAttentionConfig) -> None:
        """Initialize shared or per-layer routers and their controller state.

        Args:
            config: Attention types and dimensions for the surrounding model.
        """
        super().__init__()
        self.config: EncoderAttentionConfig = config
        attention_config: ConfigAttention = _require_attention_config(config)

        quark_modules: QuarkAuxiliaryModules = self._build_quark_auxiliary_modules(
            config=config,
            attention_config=attention_config,
        )

        self.quark_auxiliary_settings = quark_modules.settings
        self.quark_encoder = quark_modules.shared_encoder
        self.quark_layer_encoders = quark_modules.layer_encoders

        self.quark_layers_loss_count_normalizer = max(
            1,
            sum(layer_type is not None and layer_type.lower() == "quark" for layer_type in config.attn_layers),
        )

        self._register_quark_uniformity_controller_buffers()

    def routing_encoder_for_layer(self, layer_id: int) -> nn.Module | None:
        """Get the router owned by this stack for the requested attention layer.

        Args:
            layer_id: Zero-based attention layer index.

        Returns:
            The per-layer router or the shared router. None means no router is configured.
        """
        layer_key = str(layer_id)

        if layer_key in self.quark_layer_encoders:
            return self.quark_layer_encoders[layer_key]

        return self.quark_encoder

    def _register_quark_uniformity_controller_buffers(self) -> None:
        """
        Register persistent automatic-uniformity-controller state buffers.
        """
        initial_weight: float = 1.0

        if self.quark_auxiliary_settings is not None:
            initial_weight = self.quark_auxiliary_settings.uniformity_weight

            if self.quark_auxiliary_settings.auto_uniformity:
                initial_weight = min(
                    max(
                        initial_weight,
                        self.quark_auxiliary_settings.uniformity_weight_min,
                    ),
                    self.quark_auxiliary_settings.uniformity_weight_max,
                )

        initial_weight_float: float = max(
            float(initial_weight),
            torch.finfo(torch.float32).tiny,
        )

        initial_weight_tensor: torch.Tensor = torch.tensor(
            initial_weight_float,
            dtype=torch.float32,
        )

        self.register_buffer(
            "quark_uniformity_utilization_ema",
            torch.tensor(float("nan"), dtype=torch.float32),
        )

        self.register_buffer(
            "quark_uniformity_current_log_weight",
            initial_weight_tensor.log(),
        )

        self.register_buffer(
            "quark_uniformity_current_weight",
            initial_weight_tensor,
        )

        self.register_buffer(
            "quark_uniformity_last_sampled_utilization",
            torch.tensor(float("nan"), dtype=torch.float32),
        )

        self.register_buffer(
            "quark_uniformity_last_error",
            torch.tensor(float("nan"), dtype=torch.float32),
        )

        self.register_buffer(
            "quark_uniformity_controller_step",
            torch.zeros((), dtype=torch.long),
        )

        self.register_buffer(
            "quark_uniformity_last_update_step",
            torch.full((), -1, dtype=torch.long),
        )

        self._quark_uniformity_current_weight_float: float = initial_weight_float
        self._quark_uniformity_current_log_weight_float: float = math.log(initial_weight_float)
        self._quark_uniformity_utilization_ema_float: float = float("nan")
        self._quark_uniformity_utilization_ema_initialized: bool = False
        self._quark_uniformity_last_sampled_utilization_float: float = float("nan")
        self._quark_uniformity_last_error_float: float = float("nan")
        self._quark_uniformity_controller_step_int: int = 0
        self._quark_uniformity_last_update_step_int: int = -1

        self.register_load_state_dict_post_hook(self._refresh_quark_uniformity_controller_python_state)

    def _refresh_quark_uniformity_controller_python_state(
        self,
        module: nn.Module,
        incompatible_keys: object,
    ) -> None:
        """
        Refresh Python-side controller mirrors after checkpoint loading.

        Args:
            module: Module passed by PyTorch's load-state hook.
            incompatible_keys: Load-state incompatibility metadata.
        """
        del module, incompatible_keys

        current_weight: torch.Tensor = self.quark_uniformity_current_weight.detach()
        current_log_weight: torch.Tensor = self.quark_uniformity_current_log_weight.detach()
        utilization_ema: torch.Tensor = self.quark_uniformity_utilization_ema.detach()

        self._quark_uniformity_current_weight_float = float(current_weight.cpu())
        self._quark_uniformity_current_log_weight_float = float(current_log_weight.cpu())
        self._quark_uniformity_utilization_ema_float = float(utilization_ema.cpu())
        self._quark_uniformity_utilization_ema_initialized = math.isfinite(self._quark_uniformity_utilization_ema_float)

        self._quark_uniformity_last_sampled_utilization_float = float(
            self.quark_uniformity_last_sampled_utilization.detach().cpu()
        )

        self._quark_uniformity_last_error_float = float(self.quark_uniformity_last_error.detach().cpu())
        self._quark_uniformity_controller_step_int = int(self.quark_uniformity_controller_step.detach().cpu())
        self._quark_uniformity_last_update_step_int = int(self.quark_uniformity_last_update_step.detach().cpu())
        self.quark_auxiliary_settings = self._effective_quark_auxiliary_settings()

    def _effective_quark_auxiliary_settings(self) -> Optional[QuarkAuxiliarySettings]:
        """
        Return QuARK auxiliary settings with the current controller coefficient.

        Returns:
            Resolved settings, or `None` when the encoder has no QuARK layers.
        """
        settings: Optional[QuarkAuxiliarySettings] = self.quark_auxiliary_settings

        if settings is None:
            return None

        if not settings.auto_uniformity:
            return settings

        return settings._replace(uniformity_weight=self._quark_uniformity_current_weight_float)

    @staticmethod
    def _gather_sampled_forward_bucket_ids(
        *,
        full_bucket_ids: Optional[torch.Tensor],
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        token_id_sequence_length: Optional[int],
    ) -> Optional[torch.Tensor]:
        """
        Gather executed hard bucket IDs for sampled auxiliary tokens.

        Args:
            full_bucket_ids: Optional full hard bucket IDs with shape `[batch, heads, sequence]`.
            sampled_batch_ids: Batch row IDs for sampled tokens.
            sampled_token_ids: Flattened original token IDs for sampled tokens.
            token_id_sequence_length: Original unpadded sequence length used to flatten token IDs.

        Returns:
            Sampled hard bucket IDs with shape `[rows, heads, samples]`, or `None` when
            the forward bucket cache is unavailable.
        """
        if full_bucket_ids is None or token_id_sequence_length is None:
            return None

        sampled_batch_ids = sampled_batch_ids.to(
            device=full_bucket_ids.device,
            dtype=torch.long,
        )

        sampled_token_ids = sampled_token_ids.to(
            device=full_bucket_ids.device,
            dtype=torch.long,
        )

        sampled_seq_ids: torch.Tensor = sampled_token_ids - (sampled_batch_ids * token_id_sequence_length)

        sampled_seq_ids = sampled_seq_ids.clamp(
            min=0,
            max=full_bucket_ids.shape[-1] - 1,
        )

        return full_bucket_ids.permute(0, 2, 1)[
            sampled_batch_ids,
            sampled_seq_ids,
        ].permute(0, 2, 1)

    @staticmethod
    def _validate_quark_uniformity_controller_metadata(
        *,
        layer_idx: int,
        sampled_hard_bucket_ids: Optional[torch.Tensor],
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        sampled_valid_mask: torch.Tensor,
        sampled_forward_valid_bucket_counts: Optional[torch.Tensor],
        num_attn_heads: int,
    ) -> torch.Tensor:
        """
        Validate metadata required by a scheduled automatic-uniformity update.

        Args:
            layer_idx: Encoder-layer index used in error messages.
            sampled_hard_bucket_ids: Executed hard bucket IDs with shape `[rows, heads, samples]`.
            sampled_batch_ids: Sampled batch row IDs with shape `[rows, samples]`.
            sampled_token_ids: Flattened sampled token IDs with shape `[rows, samples]`.
            sampled_valid_mask: Valid sampled-slot mask with shape `[rows, samples]`.
            sampled_forward_valid_bucket_counts: True valid-token counts with shape `[rows, heads]`.
            num_attn_heads: Expected number of attention heads.

        Returns:
            Non-optional sampled hard bucket IDs.

        Raises:
            RuntimeError: If required controller metadata is missing.
            ValueError: If controller metadata shapes are malformed.
        """
        if sampled_hard_bucket_ids is None:
            raise RuntimeError(
                "QuARK automatic uniformity controller update requires "
                f"sampled_forward_bucket_ids for layer {layer_idx}."
            )

        if sampled_forward_valid_bucket_counts is None:
            raise RuntimeError(
                "QuARK automatic uniformity controller update requires "
                f"sampled_forward_valid_bucket_counts for layer {layer_idx}."
            )

        if sampled_hard_bucket_ids.ndim != 3:
            raise ValueError(
                "sampled_forward_bucket_ids must have shape [rows, heads, samples] "
                f"for layer {layer_idx}, but got {tuple(sampled_hard_bucket_ids.shape)}."
            )

        row_count: int = sampled_hard_bucket_ids.shape[0]
        head_count: int = sampled_hard_bucket_ids.shape[1]
        sample_count: int = sampled_hard_bucket_ids.shape[2]

        if head_count != num_attn_heads:
            raise ValueError(
                "sampled_forward_bucket_ids head dimension must match "
                f"num_attn_heads={num_attn_heads} for layer {layer_idx}, "
                f"but got {head_count}."
            )

        expected_sample_shape: tuple[int, int] = (row_count, sample_count)

        metadata_tensors: tuple[tuple[str, torch.Tensor], ...] = (
            ("sampled_batch_ids", sampled_batch_ids),
            ("sampled_token_ids", sampled_token_ids),
            ("sampled_valid_mask", sampled_valid_mask),
        )

        field_name: str
        metadata_tensor: torch.Tensor

        for field_name, metadata_tensor in metadata_tensors:
            if metadata_tensor.ndim != 2 or tuple(metadata_tensor.shape) != expected_sample_shape:
                raise ValueError(
                    f"{field_name} must have shape {expected_sample_shape} "
                    f"for layer {layer_idx}, but got {tuple(metadata_tensor.shape)}."
                )

        expected_count_shape: tuple[int, int] = (row_count, head_count)

        if (
            sampled_forward_valid_bucket_counts.ndim != 2
            or tuple(sampled_forward_valid_bucket_counts.shape) != expected_count_shape
        ):
            raise ValueError(
                "sampled_forward_valid_bucket_counts must have shape "
                f"{expected_count_shape} for layer {layer_idx}, but got "
                f"{tuple(sampled_forward_valid_bucket_counts.shape)}."
            )

        return sampled_hard_bucket_ids

    @staticmethod
    @torch.no_grad()
    def _sampled_hard_bucket_utilization_sum_and_count(
        *,
        sampled_hard_bucket_ids: Optional[torch.Tensor],
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        sampled_valid_mask: torch.Tensor,
        full_bucket_ids: Optional[torch.Tensor],
        num_bits: int,
        eps: float,
        sampled_forward_valid_bucket_counts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate sampled hard-bucket utilization for controller updates.

        Args:
            sampled_hard_bucket_ids: Executed hard bucket IDs with shape `[rows, heads, samples]`.
            sampled_batch_ids: Sampled batch row IDs with shape `[rows, samples]`.
            sampled_token_ids: Flattened sampled token IDs with shape `[rows, samples]`.
            sampled_valid_mask: Valid sampled-slot mask with shape `[rows, samples]`.
            full_bucket_ids: Full executed bucket IDs with shape `[batch, heads, sequence]`.
            sampled_forward_valid_bucket_counts: Optional true valid-token counts with shape `[rows, heads]`.
            num_bits: Number of hard routing bits per head.
            eps: Numerical epsilon for collision-rate inversion.

        Returns:
            Pair `(utilization_sum, eligible_count)` over eligible item/head groups.
        """
        reference_device: torch.device = sampled_valid_mask.device
        zero_sum: torch.Tensor = torch.zeros((), device=reference_device)
        zero_count: torch.Tensor = torch.zeros((), device=reference_device)

        if sampled_hard_bucket_ids is None:
            raise ValueError("sampled_hard_bucket_ids is required for hard-bucket utilization.")

        if full_bucket_ids is None and sampled_forward_valid_bucket_counts is None:
            raise ValueError("hard-bucket utilization requires sampled_forward_valid_bucket_counts or full_bucket_ids.")

        num_buckets: int = 2**num_bits
        device: torch.device = sampled_hard_bucket_ids.device

        hard_bucket_ids: torch.Tensor = sampled_hard_bucket_ids.to(
            device=device,
            dtype=torch.long,
        )

        batch_ids: torch.Tensor = sampled_batch_ids.to(device=device, dtype=torch.long)
        token_ids: torch.Tensor = sampled_token_ids.to(device=device, dtype=torch.long)

        valid_mask: torch.Tensor = sampled_valid_mask.to(device=device, dtype=torch.bool)

        if hard_bucket_ids.ndim != 3:
            raise ValueError(
                "sampled_hard_bucket_ids must have shape [rows, heads, samples], "
                f"but got {tuple(hard_bucket_ids.shape)}."
            )

        row_count: int = hard_bucket_ids.shape[0]
        head_count: int = hard_bucket_ids.shape[1]
        sample_count: int = hard_bucket_ids.shape[2]
        expected_sample_shape: tuple[int, int] = (row_count, sample_count)

        for field_name, metadata_tensor in (
            ("sampled_batch_ids", batch_ids),
            ("sampled_token_ids", token_ids),
            ("sampled_valid_mask", valid_mask),
        ):
            if metadata_tensor.ndim != 2 or tuple(metadata_tensor.shape) != expected_sample_shape:
                raise ValueError(
                    f"{field_name} must have shape {expected_sample_shape}, but got {tuple(metadata_tensor.shape)}."
                )

        valid_sample_buckets: torch.Tensor = hard_bucket_ids.ge(0) & hard_bucket_ids.lt(num_buckets)

        row_ids: torch.Tensor = torch.arange(device=device, end=row_count).view(
            row_count,
            1,
            1,
        )

        head_ids: torch.Tensor = torch.arange(device=device, end=head_count).view(
            1,
            head_count,
            1,
        )

        entry_mask: torch.Tensor = valid_mask[:, None, :] & valid_sample_buckets

        entry_metadata: torch.Tensor = torch.stack(
            (
                row_ids.expand(row_count, head_count, sample_count),
                head_ids.expand(row_count, head_count, sample_count),
                batch_ids[:, None, :].expand(row_count, head_count, sample_count),
                token_ids[:, None, :].expand(row_count, head_count, sample_count),
                hard_bucket_ids,
            ),
            dim=-1,
        )[entry_mask]

        if entry_metadata.numel() == 0:
            return zero_sum.to(device=device), zero_count.to(device=device)

        if sampled_forward_valid_bucket_counts is not None:
            valid_counts_by_row_head: torch.Tensor = sampled_forward_valid_bucket_counts.to(
                device=device,
                dtype=torch.long,
            )

            if valid_counts_by_row_head.ndim != 2 or tuple(valid_counts_by_row_head.shape) != (row_count, head_count):
                raise ValueError(
                    "sampled_forward_valid_bucket_counts must have shape "
                    f"{(row_count, head_count)}, but got "
                    f"{tuple(valid_counts_by_row_head.shape)}."
                )
        elif full_bucket_ids is not None:
            full_bucket_ids = full_bucket_ids.to(device=device, dtype=torch.long)

            if full_bucket_ids.ndim != 3 or full_bucket_ids.shape[1] != head_count:
                raise ValueError(
                    "full_bucket_ids must have shape [batch, heads, sequence] "
                    f"with heads={head_count}, but got "
                    f"{tuple(full_bucket_ids.shape)}."
                )

            full_valid_mask: torch.Tensor = full_bucket_ids.ge(0) & full_bucket_ids.lt(num_buckets)

            valid_counts_by_batch_head = full_valid_mask.sum(dim=-1)

            max_int: int = torch.iinfo(batch_ids.dtype).max
            valid_row_batch_ids: torch.Tensor = batch_ids.masked_fill(
                ~valid_mask,
                max_int,
            ).amin(dim=1)

            valid_row_batch_ids = valid_row_batch_ids.clamp(
                min=0,
                max=full_bucket_ids.shape[0] - 1,
            )

            valid_counts_by_row_head = valid_counts_by_batch_head[valid_row_batch_ids]
        else:
            return zero_sum.to(device=device), zero_count.to(device=device)

        unique_token_entries: torch.Tensor = torch.unique(entry_metadata, dim=0)
        group_keys: torch.Tensor
        token_to_group: torch.Tensor
        sampled_token_counts: torch.Tensor

        group_keys, token_to_group, sampled_token_counts = torch.unique(
            unique_token_entries[:, :3],
            dim=0,
            return_inverse=True,
            return_counts=True,
        )

        bucket_ids_per_token: torch.Tensor = unique_token_entries[:, 4]

        observed_group_bucket_keys: torch.Tensor = torch.stack(
            (token_to_group, bucket_ids_per_token),
            dim=-1,
        )

        unique_group_bucket_keys: torch.Tensor
        observed_bucket_counts: torch.Tensor

        unique_group_bucket_keys, observed_bucket_counts = torch.unique(
            observed_group_bucket_keys,
            dim=0,
            return_counts=True,
        )

        collision_count: torch.Tensor = torch.zeros(
            group_keys.shape[0],
            device=device,
            dtype=torch.long,
        )

        collision_count.scatter_add_(
            dim=0,
            index=unique_group_bucket_keys[:, 0],
            src=observed_bucket_counts * (observed_bucket_counts - 1),
        )

        eligible_pair_count: torch.Tensor = sampled_token_counts * (sampled_token_counts - 1)

        group_rows: torch.Tensor = group_keys[:, 0].clamp(
            min=0,
            max=valid_counts_by_row_head.shape[0] - 1,
        )

        group_heads: torch.Tensor = group_keys[:, 1].clamp(
            min=0,
            max=valid_counts_by_row_head.shape[1] - 1,
        )

        full_valid_counts: torch.Tensor = valid_counts_by_row_head[
            group_rows,
            group_heads,
        ]

        max_effective_count: torch.Tensor = torch.minimum(
            full_valid_counts,
            torch.full_like(full_valid_counts, num_buckets),
        )

        eligible_groups: torch.Tensor = eligible_pair_count.gt(0) & max_effective_count.gt(1)

        collision_rate: torch.Tensor = collision_count.to(dtype=torch.float32) / (
            eligible_pair_count.to(dtype=torch.float32).clamp_min(1.0)
        )

        true_valid_count: torch.Tensor = full_valid_counts.to(dtype=torch.float32)

        saturated_effective_count: torch.Tensor = max_effective_count.to(dtype=torch.float32)

        estimated_effective_count: torch.Tensor = true_valid_count / (
            1.0 + (true_valid_count - 1.0).clamp_min(0.0) * collision_rate
        )

        estimated_effective_count = torch.minimum(
            estimated_effective_count,
            saturated_effective_count,
        )

        utilization: torch.Tensor = (
            (estimated_effective_count - 1.0) / (saturated_effective_count - 1.0).clamp_min(1.0)
        ).clamp(min=0.0, max=1.0)

        return (
            utilization[eligible_groups].sum(),
            eligible_groups.to(dtype=torch.float32).sum(),
        )

    def _should_update_quark_uniformity_controller(self) -> bool:
        """
        Returns:
            Whether the current real training forward should update the controller.
        """
        settings: Optional[QuarkAuxiliarySettings] = self.quark_auxiliary_settings

        if settings is None or not settings.auto_uniformity:
            return False

        return self._quark_uniformity_controller_step_int % settings.uniformity_controller_interval_steps == 0

    @torch.no_grad()
    def _maybe_update_quark_uniformity_controller(
        self,
        *,
        utilization_sum: torch.Tensor,
        eligible_count: torch.Tensor,
    ) -> None:
        """
        Advance and optionally update the automatic uniformity controller.

        Args:
            utilization_sum: Sum of sampled utilization values over eligible groups.
            eligible_count: Number of eligible item/head groups in `utilization_sum`.
        """
        settings: Optional[QuarkAuxiliarySettings] = self.quark_auxiliary_settings

        if settings is None or not settings.auto_uniformity:
            return

        step: int = self._quark_uniformity_controller_step_int
        should_update: bool = step % settings.uniformity_controller_interval_steps == 0

        if should_update:
            eligible_count_float: float = float(eligible_count.detach().cpu())

            if eligible_count_float > 0.0:
                utilization_float: float = float(
                    (
                        utilization_sum.detach().to(dtype=torch.float32)
                        / eligible_count.detach().to(dtype=torch.float32).clamp_min(1.0)
                    )
                    .clamp(min=0.0, max=1.0)
                    .cpu()
                )

                self._quark_uniformity_last_sampled_utilization_float = utilization_float

                self.quark_uniformity_last_sampled_utilization.fill_(utilization_float)

                if self._quark_uniformity_utilization_ema_initialized:
                    ema_float: float = (
                        settings.utilization_ema_decay * self._quark_uniformity_utilization_ema_float
                        + (1.0 - settings.utilization_ema_decay) * utilization_float
                    )
                else:
                    ema_float = utilization_float
                    self._quark_uniformity_utilization_ema_initialized = True

                self._quark_uniformity_utilization_ema_float = ema_float
                self.quark_uniformity_utilization_ema.fill_(ema_float)

                error_float: float = settings.target_utilization - ema_float
                self._quark_uniformity_last_error_float = error_float
                self.quark_uniformity_last_error.fill_(error_float)

                min_log_weight: float = math.log(settings.uniformity_weight_min)
                max_log_weight: float = math.log(settings.uniformity_weight_max)

                new_log_weight_float: float = min(
                    max(
                        self._quark_uniformity_current_log_weight_float
                        + settings.uniformity_controller_rate * error_float,
                        min_log_weight,
                    ),
                    max_log_weight,
                )

                new_weight_float: float = math.exp(new_log_weight_float)
                self._quark_uniformity_current_log_weight_float = new_log_weight_float
                self._quark_uniformity_current_weight_float = new_weight_float
                self.quark_uniformity_current_log_weight.fill_(new_log_weight_float)
                self.quark_uniformity_current_weight.fill_(new_weight_float)
                self._quark_uniformity_last_update_step_int = step
                self.quark_uniformity_last_update_step.fill_(step)

        self._quark_uniformity_controller_step_int += 1
        self.quark_uniformity_controller_step.add_(1)

        self.quark_auxiliary_settings = self._effective_quark_auxiliary_settings()

    def _record_quark_uniformity_controller_summaries(self) -> None:
        """
        Record cached automatic-controller state without recomputing measurements.
        """
        settings: Optional[QuarkAuxiliarySettings] = self.quark_auxiliary_settings

        if settings is None or not settings.auto_uniformity or not tensorboard_logger.should_record_step_summaries:
            return

        summaries: Tuple[Tuple[str, torch.Tensor], ...] = (
            (
                "train/step/attention_bucket_uniformity_controller/sampled_utilization",
                self.quark_uniformity_last_sampled_utilization,
            ),
            (
                "train/step/attention_bucket_uniformity_controller/utilization_ema",
                self.quark_uniformity_utilization_ema,
            ),
            (
                "train/step/attention_bucket_uniformity_controller/effective_uniformity_weight",
                self.quark_uniformity_current_weight,
            ),
            (
                "train/step/attention_bucket_uniformity_controller/controller_error",
                self.quark_uniformity_last_error,
            ),
        )

        key: str
        value: torch.Tensor

        for key, value in summaries:
            if bool(torch.isfinite(value).item()):
                tensorboard_logger.record_summary(key=key, value=value)

        tensorboard_logger.record_summary(
            key="train/step/attention_bucket_uniformity_controller/target_utilization",
            value=torch.tensor(
                settings.target_utilization,
                device=self.quark_uniformity_current_weight.device,
                dtype=torch.float32,
            ),
        )

    @torch.no_grad()
    def _record_quark_bucket_attention_diagnostics(
        self,
        sampled_queries: torch.Tensor,
        sampled_keys: torch.Tensor,
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        sampled_valid_mask: torch.Tensor,
        query_binary_logits: torch.Tensor,
        tensorboard_prefix: str,
        sampled_forward_bucket_ids: Optional[torch.Tensor] = None,
        full_bucket_ids: Optional[torch.Tensor] = None,
        token_id_sequence_length: Optional[int] = None,
        chunk_length: Optional[int] = None,
        num_chunks_before: Optional[int] = None,
        num_chunks_after: Optional[int] = None,
    ) -> None:
        """
        Record how well hard QuARK buckets preserve sampled dense-attention neighborhoods.

        These diagnostics are detached and do not affect the main model trunk or QuARK auxiliary objective.

        Args:
            sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
            sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
            sampled_batch_ids: Batch row IDs for sampled tokens.
            sampled_token_ids: Flattened original token IDs for sampled tokens.
            sampled_valid_mask: Valid sampled-token mask.
            query_binary_logits: QuARK encoder logits for sampled query routing inputs.
            tensorboard_prefix: TensorBoard path prefix under `train/step`.
            sampled_forward_bucket_ids: Optional hard bucket IDs gathered from the executed
                sparse forward path.
            full_bucket_ids: Optional hard bucket IDs for every token in the full layer input.
            token_id_sequence_length: Original sequence length used to decode flattened token IDs.
            chunk_length: Sparse attention chunk length for actual reachability diagnostics.
            num_chunks_before: Number of preceding chunks attended by sparse attention.
            num_chunks_after: Number of following chunks attended by sparse attention.
        """
        if not tensorboard_logger.should_record_step_summaries or self.quark_auxiliary_settings is None:
            return

        quark_auxiliary_settings: QuarkAuxiliarySettings = self.quark_auxiliary_settings
        active_batch_size: int = sampled_queries.shape[0]
        num_samples: int = sampled_queries.shape[1]

        if active_batch_size == 0 or num_samples == 0:
            return

        record_quark_bucket_attention_diagnostics(
            tensorboard_prefix=tensorboard_prefix,
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
            query_binary_logits=query_binary_logits.detach(),
            num_attn_heads=quark_auxiliary_settings.num_attn_heads,
            attn_head_size=quark_auxiliary_settings.attn_head_size,
            num_bits=quark_auxiliary_settings.num_bits,
            collision_temperature=quark_auxiliary_settings.collision_temperature,
            sampled_forward_bucket_ids=sampled_forward_bucket_ids,
            full_bucket_ids=full_bucket_ids,
            token_id_sequence_length=token_id_sequence_length,
            chunk_length=chunk_length,
            num_chunks_before=num_chunks_before,
            num_chunks_after=num_chunks_after,
        )

    @staticmethod
    def _append_quark_auxiliary_rng_placeholder(
        auxiliary_rng_states: Optional[List[Optional[ReversibleRngState]]],
    ) -> Optional[int]:
        """
        Append a reversible auxiliary RNG-state placeholder for one encoder layer.

        Args:
            auxiliary_rng_states: Optional mutable collector owned by reversible forward.

        Returns:
            Placeholder index to fill later, or `None` when no collector is active.
        """
        if auxiliary_rng_states is None:
            return None

        auxiliary_rng_state_idx: int = len(auxiliary_rng_states)
        auxiliary_rng_states.append(None)
        return auxiliary_rng_state_idx

    @staticmethod
    def _pop_quark_auxiliary_layer_sample_cache(
        layer_idx: int,
        quark_attention: QuarkAttention,
    ) -> QuarkAuxiliaryLayerSampleCache:
        """
        Pop and clear cached QuARK auxiliary samples from one attention layer.

        Args:
            layer_idx: Encoder-layer index used for diagnostics.
            quark_attention: Layer attention module that owns the sample cache.

        Returns:
            Raw sample cache, including optional values that may still require validation.
        """
        sample_cache: QuarkAuxiliaryLayerSampleCache = QuarkAuxiliaryLayerSampleCache(
            layer_idx=layer_idx,
            quark_attention=quark_attention,
            sampled_queries=quark_attention.sampled_queries,
            sampled_keys=quark_attention.sampled_keys,
            sampled_routing_inputs=quark_attention.sampled_routing_inputs,
            sampled_batch_ids=quark_attention.sampled_batch_ids,
            sampled_token_ids=quark_attention.sampled_token_ids,
            sampled_valid_mask=quark_attention.sampled_valid_mask,
            sampled_num_batch_rows=quark_attention.sampled_num_batch_rows,
            sampled_full_bucket_ids=quark_attention.sampled_full_bucket_ids,
            sampled_forward_bucket_ids=quark_attention.sampled_forward_bucket_ids,
            sampled_forward_valid_bucket_counts=(quark_attention.sampled_forward_valid_bucket_counts),
            sampled_token_id_sequence_length=(quark_attention.sampled_token_id_sequence_length),
        )

        quark_attention.sampled_queries = None
        quark_attention.sampled_keys = None
        quark_attention.sampled_routing_inputs = None
        quark_attention.sampled_batch_ids = None
        quark_attention.sampled_token_ids = None
        quark_attention.sampled_valid_mask = None
        quark_attention.sampled_num_batch_rows = None
        quark_attention.sampled_full_bucket_ids = None
        quark_attention.sampled_forward_bucket_ids = None
        quark_attention.sampled_forward_valid_bucket_counts = None
        quark_attention.sampled_token_id_sequence_length = None

        return sample_cache

    @staticmethod
    def _validate_quark_auxiliary_layer_samples(
        sample_cache: QuarkAuxiliaryLayerSampleCache,
    ) -> QuarkAuxiliaryLayerSamples:
        """
        Validate one non-empty QuARK auxiliary sample cache.

        Args:
            sample_cache: Raw sample cache popped from a QuARK attention layer.

        Returns:
            Non-empty samples with all metadata required for loss computation.

        Raises:
            RuntimeError: If mandatory sample metadata is missing.
        """
        sampled_queries: Optional[torch.Tensor] = sample_cache.sampled_queries

        if sampled_queries is None:
            raise RuntimeError(f"QuARK auxiliary losses require sampled_queries for layer {sample_cache.layer_idx}.")

        sampled_keys: Optional[torch.Tensor] = sample_cache.sampled_keys

        if sampled_keys is None:
            raise RuntimeError(f"QuARK auxiliary losses require sampled_keys for layer {sample_cache.layer_idx}.")

        sampled_routing_inputs: Optional[torch.Tensor] = sample_cache.sampled_routing_inputs

        if sampled_routing_inputs is None:
            raise RuntimeError(
                f"QuARK auxiliary losses require sampled_routing_inputs for layer {sample_cache.layer_idx}."
            )

        sampled_batch_ids: Optional[torch.Tensor] = sample_cache.sampled_batch_ids

        if sampled_batch_ids is None:
            raise RuntimeError(f"QuARK auxiliary losses require sampled_batch_ids for layer {sample_cache.layer_idx}.")

        sampled_token_ids: Optional[torch.Tensor] = sample_cache.sampled_token_ids

        if sampled_token_ids is None:
            raise RuntimeError(f"QuARK auxiliary losses require sampled_token_ids for layer {sample_cache.layer_idx}.")

        sampled_valid_mask: Optional[torch.Tensor] = sample_cache.sampled_valid_mask

        if sampled_valid_mask is None:
            raise RuntimeError(f"QuARK auxiliary losses require sampled_valid_mask for layer {sample_cache.layer_idx}.")

        sampled_num_batch_rows: Optional[int] = sample_cache.sampled_num_batch_rows

        if sampled_num_batch_rows is None:
            raise RuntimeError(
                f"QuARK auxiliary losses require sampled_num_batch_rows for layer {sample_cache.layer_idx}."
            )

        return QuarkAuxiliaryLayerSamples(
            layer_idx=sample_cache.layer_idx,
            quark_attention=sample_cache.quark_attention,
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_routing_inputs=sampled_routing_inputs,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
            sampled_num_batch_rows=sampled_num_batch_rows,
            sampled_full_bucket_ids=sample_cache.sampled_full_bucket_ids,
            sampled_forward_bucket_ids=sample_cache.sampled_forward_bucket_ids,
            sampled_forward_valid_bucket_counts=(sample_cache.sampled_forward_valid_bucket_counts),
            sampled_token_id_sequence_length=(sample_cache.sampled_token_id_sequence_length),
        )

    @staticmethod
    def _warn_if_quark_auxiliary_rows_dropped(
        samples: QuarkAuxiliaryLayerSamples,
    ) -> None:
        """
        Warn when auxiliary sampling dropped most original batch rows.

        Args:
            samples: Validated non-empty samples for one QuARK layer.
        """
        active_sampled_rows: int = samples.sampled_queries.shape[0]

        if samples.sampled_num_batch_rows <= 0:
            return

        dropped_row_fraction: float = 1.0 - (active_sampled_rows / samples.sampled_num_batch_rows)

        if dropped_row_fraction > 0.5:
            warnings.warn(
                "QuARK auxiliary sampling dropped "
                f"{dropped_row_fraction:.1%} of batch rows because they had too few valid tokens.",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def _prepare_quark_auxiliary_layer_loss_inputs(
        samples: QuarkAuxiliaryLayerSamples,
    ) -> QuarkAuxiliaryLayerLossInputs:
        """
        Apply detach semantics and detach sample metadata before auxiliary loss computation.

        Args:
            samples: Validated non-empty samples for one QuARK layer.

        Returns:
            Sample tensors ready for encoder, diagnostics, and routing loss.
        """
        sampled_queries: torch.Tensor
        sampled_keys: torch.Tensor
        sampled_routing_inputs: torch.Tensor

        if samples.quark_attention.auxiliary_detach_samples:
            sampled_queries = samples.sampled_queries.detach()
            sampled_keys = samples.sampled_keys.detach()
            sampled_routing_inputs = samples.sampled_routing_inputs.detach()
        else:
            sampled_queries = samples.sampled_queries
            sampled_keys = samples.sampled_keys
            sampled_routing_inputs = samples.sampled_routing_inputs

        return QuarkAuxiliaryLayerLossInputs(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_routing_inputs=sampled_routing_inputs,
            sampled_batch_ids=samples.sampled_batch_ids.detach(),
            sampled_token_ids=samples.sampled_token_ids.detach(),
            sampled_valid_mask=samples.sampled_valid_mask.detach(),
        )

    def _compute_quark_auxiliary_layer_losses(
        self,
        samples: QuarkAuxiliaryLayerSamples,
        loss_inputs: QuarkAuxiliaryLayerLossInputs,
        quark_auxiliary_settings: QuarkAuxiliarySettings,
        auxiliary_rng_state_idx: Optional[int],
        auxiliary_rng_states: Optional[List[Optional[ReversibleRngState]]],
        sampled_hard_bucket_ids: Optional[torch.Tensor],
    ) -> QuarkAuxiliaryLayerLosses:
        """
        Compute raw auxiliary losses for one sampled QuARK layer.

        Args:
            samples: Validated original sample metadata and backend diagnostics metadata.
            loss_inputs: Sample tensors prepared according to detach semantics.
            quark_auxiliary_settings: Resolved auxiliary objective settings.
            auxiliary_rng_state_idx: Optional RNG placeholder index to fill before encoder execution.
            auxiliary_rng_states: Optional mutable RNG-state collector.
            sampled_hard_bucket_ids: Optional executed hard bucket IDs for sampled tokens.

        Returns:
            Raw routing loss for one layer.
        """
        if auxiliary_rng_state_idx is not None:
            assert auxiliary_rng_states is not None

            auxiliary_rng_states[auxiliary_rng_state_idx] = _capture_rng_state(loss_inputs.sampled_routing_inputs)

        query_binary_logits: torch.Tensor = samples.quark_attention.quark_encoder(loss_inputs.sampled_routing_inputs)
        key_binary_logits: torch.Tensor = query_binary_logits

        self._record_quark_bucket_attention_diagnostics(
            sampled_queries=loss_inputs.sampled_queries,
            sampled_keys=loss_inputs.sampled_keys,
            sampled_batch_ids=loss_inputs.sampled_batch_ids,
            sampled_token_ids=loss_inputs.sampled_token_ids,
            sampled_valid_mask=loss_inputs.sampled_valid_mask,
            query_binary_logits=query_binary_logits,
            tensorboard_prefix=f"quark/layer_{samples.layer_idx}",
            sampled_forward_bucket_ids=sampled_hard_bucket_ids,
            full_bucket_ids=samples.sampled_full_bucket_ids,
            token_id_sequence_length=samples.sampled_token_id_sequence_length,
            chunk_length=samples.quark_attention.chunk_length,
            num_chunks_before=samples.quark_attention.num_chunks_before,
            num_chunks_after=samples.quark_attention.num_chunks_after,
        )

        routing_loss: torch.Tensor = QuarkAttention.alignment_uniformity_routing_loss(
            sampled_queries=loss_inputs.sampled_queries,
            sampled_keys=loss_inputs.sampled_keys,
            query_binary_logits=query_binary_logits,
            key_binary_logits=key_binary_logits,
            num_attn_heads=quark_auxiliary_settings.num_attn_heads,
            num_bits=quark_auxiliary_settings.num_bits,
            attn_head_size=quark_auxiliary_settings.attn_head_size,
            collision_temperature=quark_auxiliary_settings.collision_temperature,
            uniformity_weight=quark_auxiliary_settings.uniformity_weight,
            eps=quark_auxiliary_settings.eps,
            sampled_batch_ids=loss_inputs.sampled_batch_ids,
            sampled_token_ids=loss_inputs.sampled_token_ids,
            sampled_valid_mask=loss_inputs.sampled_valid_mask,
            num_batch_rows=samples.sampled_num_batch_rows,
            sampled_hard_bucket_ids=sampled_hard_bucket_ids,
        )

        return QuarkAuxiliaryLayerLosses(routing_loss=routing_loss)

    @staticmethod
    def _accumulate_quark_auxiliary_layer_losses(
        total_quark_objective_losses: Dict[str, torch.Tensor],
        layer_losses: QuarkAuxiliaryLayerLosses,
    ) -> None:
        """
        Add one layer's raw losses into aggregate loss dictionaries.

        Args:
            total_quark_objective_losses: Mutable aggregate QuARK objective-loss dictionary.
            layer_losses: Raw losses produced by one QuARK layer.
        """
        current_device: torch.device = layer_losses.routing_loss.device

        total_quark_objective_losses["loss_attention_bucket_routing"] = (
            total_quark_objective_losses.get(
                "loss_attention_bucket_routing",
                zero_loss(device=current_device),
            )
            + layer_losses.routing_loss
        )

    def _normalize_quark_auxiliary_loss_totals(
        self,
        total_quark_objective_losses: Dict[str, torch.Tensor],
    ) -> None:
        """
        Divide aggregated QuARK auxiliary losses by the configured layer normalizer.

        Args:
            total_quark_objective_losses: Mutable aggregate QuARK objective-loss dictionary.
        """
        key: str

        for key in total_quark_objective_losses:
            total_quark_objective_losses[key] /= self.quark_layers_loss_count_normalizer

    def _fill_empty_quark_auxiliary_losses_if_needed(
        self,
        total_quark_objective_losses: Dict[str, torch.Tensor],
        saw_empty_quark_samples: bool,
        empty_sample_device: Optional[torch.device],
    ) -> None:
        """
        Return zero auxiliary losses when all sampled QuARK layers had no eligible rows.

        Args:
            total_quark_objective_losses: Mutable aggregate QuARK objective-loss dictionary.
            saw_empty_quark_samples: Whether at least one QuARK layer had an explicitly empty sample tensor.
            empty_sample_device: Device to use for zero losses when known.
        """
        if not saw_empty_quark_samples or "loss_attention_bucket_routing" in total_quark_objective_losses:
            return

        zero_device: torch.device = (
            empty_sample_device if empty_sample_device is not None else next(self.parameters()).device
        )

        zero: torch.Tensor = zero_loss(device=zero_device)

        warnings.warn(
            "QuARK auxiliary sampling produced no eligible rows; returning zero auxiliary losses.",
            RuntimeWarning,
            stacklevel=2,
        )

        total_quark_objective_losses["loss_attention_bucket_routing"] = zero / self.quark_layers_loss_count_normalizer

    def routing_objective_losses(
        self,
        *,
        attention_modules: Iterable[TransformerAttention],
        auxiliary_rng_states: Optional[List[Optional[ReversibleRngState]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the finalized QuARK routing objective losses.

        QuARK attention samples aligned query/key pairs and the corresponding per-token routing inputs during the
        model's forward pass. This helper runs the sampled
        routing inputs through each layer's code encoder and trains relaxed same-bucket probabilities against dense
        attention targets from sampled query/key dot products. The
        routing input may be the sampled query projection or another configured one-address-per-token representation,
        such as `concat(Q, K)`.

        Sample tensors may be detached for the standard encoder-only auxiliary update, or used as value-only forward
        proxies for reversible auxiliary gradients. When `auxiliary_rng_states` is provided, this helper also collects
        the RNG state immediately before each sampled routing-input encoder pass, so custom backward can recompute
        stochastic encoder modules under the matching dropout state.

        Args:
            attention_modules: Attention modules in model layer order, including non-QuARK layers.
            auxiliary_rng_states: Optional mutable per-layer collector. When provided, this helper appends the RNG state
                captured immediately before each layer's auxiliary encoder loss computation so reversible
                backward can replay stochastic auxiliary encoder modules consistently.

        Returns:
            Aggregated QuARK objective losses.

        Raises:
            RuntimeError: If sampled QuARK pairs exist but the auxiliary settings are missing.
        """
        total_quark_objective_losses: Dict[str, torch.Tensor] = {}
        empty_sample_device: Optional[torch.device] = None
        saw_empty_quark_samples: bool = False
        prepared_layers: List[QuarkPreparedAuxiliaryLayer] = []
        utilization_sum: Optional[torch.Tensor] = None
        utilization_count: Optional[torch.Tensor] = None
        should_update_controller: bool = self._should_update_quark_uniformity_controller()

        for layer_idx, attention in enumerate(attention_modules):
            auxiliary_rng_state_idx: Optional[int] = self._append_quark_auxiliary_rng_placeholder(auxiliary_rng_states)

            if not isinstance(attention.self_attention, QuarkAttention):
                continue

            quark_attention: QuarkAttention = attention.self_attention

            sample_cache: QuarkAuxiliaryLayerSampleCache = self._pop_quark_auxiliary_layer_sample_cache(
                layer_idx=layer_idx,
                quark_attention=quark_attention,
            )

            quark_auxiliary_settings: Optional[QuarkAuxiliarySettings] = self.quark_auxiliary_settings

            if quark_auxiliary_settings is None:
                raise RuntimeError("QuARK auxiliary losses require resolved auxiliary settings.")

            samples: QuarkAuxiliaryLayerSamples = self._validate_quark_auxiliary_layer_samples(sample_cache)

            if samples.sampled_queries.numel() == 0:
                saw_empty_quark_samples = True
                empty_sample_device = samples.sampled_queries.device
                continue

            self._warn_if_quark_auxiliary_rows_dropped(samples)

            loss_inputs: QuarkAuxiliaryLayerLossInputs = self._prepare_quark_auxiliary_layer_loss_inputs(samples)

            needs_sampled_hard_bucket_ids: bool = tensorboard_logger.should_record_step_summaries or (
                should_update_controller and quark_auxiliary_settings.auto_uniformity
            )

            sampled_hard_bucket_ids: Optional[torch.Tensor] = (
                samples.sampled_forward_bucket_ids if samples.sampled_forward_bucket_ids is not None else None
            )

            if sampled_hard_bucket_ids is None and needs_sampled_hard_bucket_ids:
                sampled_hard_bucket_ids = self._gather_sampled_forward_bucket_ids(
                    full_bucket_ids=samples.sampled_full_bucket_ids,
                    sampled_batch_ids=loss_inputs.sampled_batch_ids,
                    sampled_token_ids=loss_inputs.sampled_token_ids,
                    token_id_sequence_length=(samples.sampled_token_id_sequence_length),
                )

            if should_update_controller and quark_auxiliary_settings.auto_uniformity:
                sampled_hard_bucket_ids = self._validate_quark_uniformity_controller_metadata(
                    layer_idx=layer_idx,
                    sampled_hard_bucket_ids=sampled_hard_bucket_ids,
                    sampled_batch_ids=loss_inputs.sampled_batch_ids,
                    sampled_token_ids=loss_inputs.sampled_token_ids,
                    sampled_valid_mask=loss_inputs.sampled_valid_mask,
                    sampled_forward_valid_bucket_counts=(samples.sampled_forward_valid_bucket_counts),
                    num_attn_heads=quark_auxiliary_settings.num_attn_heads,
                )

                layer_utilization_sum: torch.Tensor
                layer_utilization_count: torch.Tensor

                (
                    layer_utilization_sum,
                    layer_utilization_count,
                ) = self._sampled_hard_bucket_utilization_sum_and_count(
                    sampled_hard_bucket_ids=sampled_hard_bucket_ids,
                    sampled_batch_ids=loss_inputs.sampled_batch_ids,
                    sampled_token_ids=loss_inputs.sampled_token_ids,
                    sampled_valid_mask=loss_inputs.sampled_valid_mask,
                    full_bucket_ids=samples.sampled_full_bucket_ids,
                    num_bits=quark_auxiliary_settings.num_bits,
                    eps=quark_auxiliary_settings.eps,
                    sampled_forward_valid_bucket_counts=(samples.sampled_forward_valid_bucket_counts),
                )

                utilization_sum = (
                    layer_utilization_sum
                    if utilization_sum is None
                    else utilization_sum.to(layer_utilization_sum.device) + layer_utilization_sum
                )

                utilization_count = (
                    layer_utilization_count
                    if utilization_count is None
                    else utilization_count.to(layer_utilization_count.device) + layer_utilization_count
                )

            prepared_layers.append(
                QuarkPreparedAuxiliaryLayer(
                    samples=samples,
                    loss_inputs=loss_inputs,
                    auxiliary_rng_state_idx=auxiliary_rng_state_idx,
                    sampled_hard_bucket_ids=sampled_hard_bucket_ids,
                )
            )

        if self.quark_auxiliary_settings is not None:
            controller_device: torch.device = next(self.parameters()).device

            zero_utilization_sum: torch.Tensor = torch.zeros(
                (),
                device=controller_device,
            )

            zero_utilization_count: torch.Tensor = torch.zeros(
                (),
                device=controller_device,
            )

            self._maybe_update_quark_uniformity_controller(
                utilization_sum=(zero_utilization_sum if utilization_sum is None else utilization_sum),
                eligible_count=(zero_utilization_count if utilization_count is None else utilization_count),
            )

            self._record_quark_uniformity_controller_summaries()

        effective_quark_auxiliary_settings: Optional[QuarkAuxiliarySettings] = (
            self._effective_quark_auxiliary_settings()
        )

        if effective_quark_auxiliary_settings is None and prepared_layers:
            raise RuntimeError("QuARK auxiliary losses require resolved auxiliary settings.")

        prepared_layer: QuarkPreparedAuxiliaryLayer

        for prepared_layer in prepared_layers:
            layer_losses: QuarkAuxiliaryLayerLosses = self._compute_quark_auxiliary_layer_losses(
                samples=prepared_layer.samples,
                loss_inputs=prepared_layer.loss_inputs,
                quark_auxiliary_settings=cast(
                    QuarkAuxiliarySettings,
                    effective_quark_auxiliary_settings,
                ),
                auxiliary_rng_state_idx=(prepared_layer.auxiliary_rng_state_idx),
                auxiliary_rng_states=auxiliary_rng_states,
                sampled_hard_bucket_ids=(prepared_layer.sampled_hard_bucket_ids),
            )

            self._accumulate_quark_auxiliary_layer_losses(
                total_quark_objective_losses=total_quark_objective_losses,
                layer_losses=layer_losses,
            )

        self._normalize_quark_auxiliary_loss_totals(
            total_quark_objective_losses=total_quark_objective_losses,
        )

        self._fill_empty_quark_auxiliary_losses_if_needed(
            total_quark_objective_losses=total_quark_objective_losses,
            saw_empty_quark_samples=saw_empty_quark_samples,
            empty_sample_device=empty_sample_device,
        )

        return total_quark_objective_losses


class CustomReformerEncoder(QuarkRouting):
    """Encode inputs using reversible attention and feed-forward layers.

    The encoder shares the QuARK routers with other Transformer backbones.
    Its reversible backward supports training-mode gradients, and evaluation
    supports ordinary no-grad inference.
    """

    config_class: Type[ConfigCustomReformerEncoder] = ConfigCustomReformerEncoder

    def __init__(self, config: ConfigCustomReformerEncoder) -> None:
        """Initialize the reversible encoder and its final normalization.

        Args:
            config: Encoder configuration defining layer count, attention types, and model dimensions.
        """
        super().__init__(config=config)
        self.dropout: float = config.hidden_dropout_prob

        self.layers: nn.ModuleList = nn.ModuleList(
            ReformerLayer(
                config=config,
                layer_id=layer_id,
                quark_encoder=self.routing_encoder_for_layer(layer_id),
            )
            for layer_id in range(config.num_hidden_layers)
        )

        self.layer_norm: nn.LayerNorm = nn.LayerNorm(normalized_shape=2 * config.hidden_size, eps=config.layer_norm_eps)

    def _compute_quark_auxiliary_losses(
        self,
        auxiliary_rng_states: Optional[List[Optional[ReversibleRngState]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute the shared routing objective from this encoder's attention samples.

        Args:
            auxiliary_rng_states: Optional collector for stochastic states needed by reversible backward.

        Returns:
            Aggregated QuARK objective losses for the encoder.
        """
        return self.routing_objective_losses(
            attention_modules=(cast(ReformerLayer, layer).attention for layer in self.layers),
            auxiliary_rng_states=auxiliary_rng_states,
        )

    def _normalize_head_mask(
        self, head_mask: Optional[Sequence[Optional[torch.Tensor]] | torch.Tensor]
    ) -> List[Optional[torch.Tensor]]:
        """
        Convert an optional head-mask input into one entry per encoder layer.

        Args:
            head_mask: Optional sequence or tensor of per-layer head masks.

        Returns:
            A list with one optional mask per encoder layer. Tensor masks in the common `[layers, 1, heads, 1, 1]`
            format are normalized to `[1, heads, 1, 1, 1]` per layer so chunked attention masks the head dimension.

        Raises:
            ValueError: If a provided mask does not match the number of layers.
        """
        if head_mask is None:
            return [None] * len(self.layers)

        normalized_head_mask: List[Optional[torch.Tensor]]

        if isinstance(head_mask, torch.Tensor):
            normalized_head_mask = []
            layer_head_mask: torch.Tensor

            for layer_head_mask in head_mask:
                if layer_head_mask.ndim == 4:
                    layer_head_mask = layer_head_mask.unsqueeze(2)

                normalized_head_mask.append(layer_head_mask)
        else:
            normalized_head_mask = list(head_mask)

        if len(normalized_head_mask) != len(self.layers):
            raise ValueError(f"head_mask must contain {len(self.layers)} entries, but got {len(normalized_head_mask)}.")

        return normalized_head_mask

    def _clear_quark_auxiliary_samples(self) -> None:
        """
        Clear cached auxiliary query-key samples from all QuARK layers.
        """
        layer_module: nn.Module

        for layer_module in self.layers:
            layer: ReformerLayer = cast(ReformerLayer, layer_module)
            self_attention = layer.attention.self_attention

            if isinstance(self_attention, QuarkAttention):
                self_attention.sampled_queries = None
                self_attention.sampled_keys = None
                self_attention.sampled_routing_inputs = None
                self_attention.sampled_batch_ids = None
                self_attention.sampled_token_ids = None
                self_attention.sampled_valid_mask = None
                self_attention.sampled_num_batch_rows = None
                self_attention.sampled_full_bucket_ids = None
                self_attention.sampled_forward_bucket_ids = None
                self_attention.sampled_forward_valid_bucket_counts = None
                self_attention.sampled_token_id_sequence_length = None

    def _requires_differentiable_quark_auxiliary_samples(self) -> bool:
        """
        Returns:
            Whether any QuARK layer requests attached auxiliary samples.
        """
        layer_module: nn.Module

        for layer_module in self.layers:
            layer: ReformerLayer = cast(ReformerLayer, layer_module)
            self_attention: nn.Module = layer.attention.self_attention

            if isinstance(self_attention, QuarkAttention) and not self_attention.auxiliary_detach_samples:
                return True

        return False

    def _finalize_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply final encoder normalization and dropout.

        Args:
            hidden_states: Concatenated reversible stream output.

        Returns:
            Final encoder hidden states after layer normalization and dropout.
        """
        hidden_states = self.layer_norm(hidden_states)

        return nn.functional.dropout(
            hidden_states,
            p=self.dropout,
            training=self.training,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[Sequence[Optional[torch.Tensor]] | torch.Tensor] = None,
        num_hashes: Optional[int] = None,
        output_hidden_states: bool = False,
    ) -> ReformerEncoderOutput:
        """
        Run the encoder forward pass.

        The encoder uses reversible custom autograd for both training and evaluation. This supports ordinary
        training-mode backpropagation and ordinary eval/no-grad inference. It does not support eval-mode gradient use
        cases such as saliency or gradient checking; those would need a separate non-reversible autograd path.

        Args:
            hidden_states: Input states with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional valid-token mask.
            head_mask: Optional per-layer head masks. If omitted, no head masks are applied.
            num_hashes: Optional LSH hash-round override.
            output_hidden_states: Whether to collect per-layer hidden states.

        Returns:
            Encoder output containing final states and QuARK auxiliary losses.
        """
        # hidden_states and attention lists to be filled if wished
        all_hidden_states: List[torch.Tensor] = []

        normalized_head_mask: List[Optional[torch.Tensor]] = self._normalize_head_mask(head_mask)

        hidden_states = torch.cat([hidden_states, hidden_states], dim=-1)
        compute_quark_auxiliary_losses: bool = self.training and torch.is_grad_enabled()

        use_reversible_quark_auxiliary_losses: bool = (
            compute_quark_auxiliary_losses and self._requires_differentiable_quark_auxiliary_samples()
        )

        if not compute_quark_auxiliary_losses:
            self._clear_quark_auxiliary_samples()

        if (
            self.training
            and torch.is_grad_enabled()
            and not hidden_states.requires_grad
            and any(parameter.requires_grad for parameter in self.layers.parameters())
        ):
            raise RuntimeError(
                "Reversible layers require `hidden_states` to require gradients during training. "
                "Otherwise attention and feed-forward parameters can silently receive no gradients. "
                "Pass hidden states from an upstream trainable module or call `hidden_states.requires_grad_(True)`."
            )

        skip_auxiliary_sampling: bool = not compute_quark_auxiliary_losses

        collect_quark_controller_metadata: bool = (
            compute_quark_auxiliary_losses and self._should_update_quark_uniformity_controller()
        )

        # CALL REVERSIBLE FUNCTION
        reversible_routing_loss: torch.Tensor

        hidden_states, reversible_routing_loss = _ReversibleFunction.apply(
            hidden_states,
            self.layers,
            attention_mask,
            normalized_head_mask,
            num_hashes,
            all_hidden_states,
            output_hidden_states,
            skip_auxiliary_sampling,
            collect_quark_controller_metadata,
            self if use_reversible_quark_auxiliary_losses else None,
            use_reversible_quark_auxiliary_losses,
        )

        total_quark_objective_losses: Dict[str, torch.Tensor]

        if compute_quark_auxiliary_losses:
            if use_reversible_quark_auxiliary_losses:
                total_quark_objective_losses = {"loss_attention_bucket_routing": reversible_routing_loss}
            else:
                total_quark_objective_losses = self._compute_quark_auxiliary_losses()
        else:
            total_quark_objective_losses = {}

        hidden_states = self._finalize_hidden_states(hidden_states)

        return ReformerEncoderOutput(
            hidden_states=hidden_states,
            all_hidden_states=all_hidden_states,
            quark_objective_losses=total_quark_objective_losses,
        )
