import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import List, Literal, Optional

import torch

MAX_QUARK_NUM_BITS: int = 30


def _validate_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def _validate_nonnegative_int(name: str, value: int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be nonnegative.")


def _validate_dropout(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")


def _validate_nonnegative_float(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite nonnegative value.")


def _validate_positive_float(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive value.")


@dataclasses.dataclass
class ConfigLshAttention:
    """
    Locality-sensitive hashing attention configuration.

    Args:
        num_buckets: Number of LSH buckets. A list factorizes the bucket space into multiple factors, matching the
            Reformer implementation. When `None`, `LSHSelfAttention` chooses a power-of-two bucket count from
            the current sequence length and mutates this field.
        num_hashes: Number of independent hashing rounds. Larger values can improve recall at the cost of more memory
            and compute.
    """

    num_buckets: Optional[int | List[int]] = None
    num_hashes: int = 1

    def __post_init__(self) -> None:
        """Validate LSH attention settings."""
        _validate_positive_int("num_hashes", self.num_hashes)

        if self.num_buckets is None:
            return

        bucket_counts: List[int] = [self.num_buckets] if isinstance(self.num_buckets, int) else self.num_buckets

        if len(bucket_counts) == 0:
            raise ValueError("num_buckets must not be empty when provided.")

        for bucket_count in bucket_counts:
            _validate_positive_int("num_buckets", bucket_count)

            if bucket_count % 2 != 0:
                raise ValueError("Explicit LSH num_buckets values must be even.")


@dataclasses.dataclass(kw_only=True)
class ConfigQuarkAttention:
    """
    Learned QuARK bucket attention configuration.

    Args:
        num_bits: Number of binary code bits per attention head. Each head has `2**num_bits` possible buckets.
            Values above `MAX_QUARK_NUM_BITS` are rejected to keep sentinel bucket arithmetic within a conservative
            practical range.
        num_samples: Soft global aligned query/key sample budget per QuARK layer. The sampler allocates this budget
            across eligible batch items roughly in proportion to each item's valid-token count.
        min_samples_per_batch_item: Optional soft lower bound on aligned query/key pairs sampled from each eligible
            batch item for the auxiliary routing loss. Batch items with fewer valid tokens are padded with
            invalid sample slots; batch items with fewer than two valid tokens are dropped from the auxiliary objective.
        encoder_dropout_prob: Dropout probability used inside the QuARK code encoder.
        quark_attention_backend: Attention backend used after learned bucket assignment. `"sorted_chunk"` preserves the
            default QuARK path that sorts by bucket and attends over local chunk neighborhoods.
            `"sorted_chunk_plus_chunk_summary"` preserves the normal sorted-chunk path and adds a sigmoid-gated
            chunk-summary residual. `"sorted_chunk_plus_bucket_summary_projected"` preserves the sorted-chunk path
            and adds a single gated projection of the concatenated bucket and global-bucket summary contexts.
        quark_auxiliary_detach_samples: Whether sampled auxiliary routing inputs and query/key projections are detached
            before the QuARK auxiliary losses are computed. `True` preserves the existing encoder-only auxiliary update;
            `False` lets auxiliary losses backpropagate into sampled projections and upstream representations through
            the reversible auxiliary-gradient path.
        encoder_hidden_multiplier: Multiplier applied to `hidden_size` for each QuARK code encoder hidden layer.
        encoder_num_hidden_layers: Number of hidden MLP blocks in each QuARK code encoder.
        attention_bucket_routing_loss_weight: Weight applied to the QuARK alignment-uniformity routing loss.
        attention_bucket_uniformity_weight: Relative coefficient for the random-pair uniformity term inside the routing
            objective.
        attention_bucket_auto_uniformity: Whether to replace the fixed uniformity coefficient with an EMA feedback
            controller. When enabled, `attention_bucket_uniformity_weight` initializes the dynamic coefficient.
        attention_bucket_target_utilization: Target normalized inverse-Simpson hard-bucket utilization for the automatic
            controller. The controller estimates a sampled hard same-bucket collision rate, converts it to an effective
            bucket count, and normalizes it by `min(2**num_bits, valid_token_count)`. This is not the fraction of
            nominal buckets that are occupied.
        attention_bucket_uniformity_controller_interval_steps: Number of training forward passes between updates.
        attention_bucket_utilization_ema_decay: EMA decay applied to sampled utilization measurements.
        attention_bucket_uniformity_controller_rate: Additive log-space controller rate.
        attention_bucket_uniformity_weight_min: Minimum effective automatic uniformity coefficient.
        attention_bucket_uniformity_weight_max: Maximum effective automatic uniformity coefficient.
        attention_bucket_collision_temperature: Positive temperature used for relaxed-code same-bucket probabilities.
        attention_bucket_loss_eps: Numerical epsilon used by the routing objective.
        quark_chunk_summary_residual_gate_init: Initial effective sigmoid gate for the chunk-summary residual.
        share_routing_encoder: Share one routing encoder across QuARK layers. If false, each QuARK layer has an
            independently initialized routing encoder.
    """

    attention_bucket_routing_loss_weight: float
    num_bits: int
    num_samples: int = 1024
    min_samples_per_batch_item: Optional[int] = 32
    encoder_dropout_prob: float = 0.0

    quark_attention_backend: Literal[
        "sorted_chunk",
        "sorted_chunk_plus_chunk_summary",
        "sorted_chunk_plus_bucket_summary_projected",
    ] = "sorted_chunk_plus_chunk_summary"

    quark_auxiliary_detach_samples: bool = False
    encoder_hidden_multiplier: float = 2.0
    encoder_num_hidden_layers: int = 1
    attention_bucket_uniformity_weight: float = 1.0
    attention_bucket_auto_uniformity: bool = False
    attention_bucket_target_utilization: float = 0.5
    attention_bucket_uniformity_controller_interval_steps: int = 100
    attention_bucket_utilization_ema_decay: float = 0.95
    attention_bucket_uniformity_controller_rate: float = 0.1
    attention_bucket_uniformity_weight_min: float = 0.01
    attention_bucket_uniformity_weight_max: float = 10.0
    attention_bucket_collision_temperature: float = 0.25
    attention_bucket_loss_eps: float = 1e-6
    quark_chunk_summary_residual_gate_init: float = 0.1
    share_routing_encoder: bool = True

    def __post_init__(self) -> None:
        """Validate QuARK attention settings."""
        if not isinstance(self.share_routing_encoder, bool):
            raise ValueError("share_routing_encoder must be a bool.")

        _validate_positive_int("num_bits", self.num_bits)

        if self.num_bits > MAX_QUARK_NUM_BITS:
            raise ValueError(f"num_bits={self.num_bits} exceeds maximum supported value {MAX_QUARK_NUM_BITS}.")

        _validate_positive_int("num_samples", self.num_samples)

        if self.min_samples_per_batch_item is not None:
            _validate_positive_int(
                "min_samples_per_batch_item",
                self.min_samples_per_batch_item,
            )

        _validate_dropout("encoder_dropout_prob", self.encoder_dropout_prob)

        if self.quark_attention_backend not in (
            "sorted_chunk",
            "sorted_chunk_plus_chunk_summary",
            "sorted_chunk_plus_bucket_summary_projected",
        ):
            raise ValueError(
                "quark_attention_backend must be one of 'sorted_chunk', "
                "'sorted_chunk_plus_chunk_summary', or "
                "'sorted_chunk_plus_bucket_summary_projected'."
            )

        if not 0.0 < self.quark_chunk_summary_residual_gate_init < 1.0:
            raise ValueError("quark_chunk_summary_residual_gate_init must be strictly between 0 and 1.")

        _validate_positive_float("encoder_hidden_multiplier", self.encoder_hidden_multiplier)

        _validate_positive_int("encoder_num_hidden_layers", self.encoder_num_hidden_layers)

        _validate_nonnegative_float(
            "attention_bucket_routing_loss_weight",
            self.attention_bucket_routing_loss_weight,
        )

        _validate_nonnegative_float(
            "attention_bucket_uniformity_weight",
            self.attention_bucket_uniformity_weight,
        )

        if not (
            math.isfinite(self.attention_bucket_target_utilization)
            and 0.0 <= self.attention_bucket_target_utilization <= 1.0
        ):
            raise ValueError("attention_bucket_target_utilization must be finite and in [0, 1].")

        _validate_positive_int(
            "attention_bucket_uniformity_controller_interval_steps",
            self.attention_bucket_uniformity_controller_interval_steps,
        )

        if not (
            math.isfinite(self.attention_bucket_utilization_ema_decay)
            and 0.0 <= self.attention_bucket_utilization_ema_decay < 1.0
        ):
            raise ValueError("attention_bucket_utilization_ema_decay must be finite and in [0, 1).")

        _validate_nonnegative_float(
            "attention_bucket_uniformity_controller_rate",
            self.attention_bucket_uniformity_controller_rate,
        )

        _validate_positive_float(
            "attention_bucket_uniformity_weight_min",
            self.attention_bucket_uniformity_weight_min,
        )

        _validate_positive_float(
            "attention_bucket_uniformity_weight_max",
            self.attention_bucket_uniformity_weight_max,
        )

        if self.attention_bucket_uniformity_weight_max < self.attention_bucket_uniformity_weight_min:
            raise ValueError(
                "attention_bucket_uniformity_weight_max must be greater than or equal to "
                "attention_bucket_uniformity_weight_min."
            )

        _validate_positive_float(
            "attention_bucket_collision_temperature",
            self.attention_bucket_collision_temperature,
        )

        if not (math.isfinite(self.attention_bucket_loss_eps) and 0.0 < self.attention_bucket_loss_eps < 0.5):
            raise ValueError("attention_bucket_loss_eps must be finite and satisfy 0.0 < eps < 0.5.")


@dataclasses.dataclass
class ConfigBucketAttention:
    """
    Shared configuration for bucketed attention variants.

    Args:
        num_chunks_before: Number of previous chunks attended by each chunk.
        num_chunks_after: Number of following chunks attended by each chunk.
        config_lsh_attention: LSH-specific bucket configuration. Required for `"lsh"` attention layers.
        config_quark_attention: QuARK-specific bucket configuration. Required for `"quark"` attention layers.
    """

    num_chunks_before: int = 1
    num_chunks_after: int = 1
    config_lsh_attention: Optional[ConfigLshAttention] = None
    config_quark_attention: Optional[ConfigQuarkAttention] = None

    def __post_init__(self) -> None:
        """Validate bucket-neighborhood settings."""
        _validate_nonnegative_int("num_chunks_before", self.num_chunks_before)
        _validate_nonnegative_int("num_chunks_after", self.num_chunks_after)


@dataclasses.dataclass
class ConfigAttention:
    """
    Attention block configuration shared by all custom Reformer attention types.

    Args:
        attn_head_size: Hidden size per attention head.
        attn_chunk_length: Chunk length used by LSH and QuARK local attention.
        attn_seed: Optional seed for deterministic LSH rotations. Leave as `None` for normal training/evaluation
            randomness.
        attn_probs_dropout_prob: Dropout probability applied to attention probabilities.
        num_attn_heads: Number of attention heads.
        isab_num_inducing_points: Number of learned inducing points used by ISAB attention layers.
        attn_chunk_size_feed_forward: Optional chunk size for the Q/K/V projection `ChunkFeedForward` modules inside
            QuARK attention. `0` disables chunking.
        config_bucket_attention: Optional bucketed-attention configuration only for LSH or QuARK layers.
        performer_num_random_features: Number of positive random features per Performer head. Use `None`
            to derive the count from the head size.
    """

    attn_head_size: int = 64
    attn_chunk_length: int = 64
    attn_seed: Optional[int] = None
    attn_probs_dropout_prob: float = 0.1
    num_attn_heads: int = 8
    isab_num_inducing_points: int = 32

    attn_chunk_size_feed_forward: int = 0  # 0 to disable chunking in feed forward layers

    config_bucket_attention: Optional[ConfigBucketAttention] = None
    performer_num_random_features: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate shared attention settings."""
        _validate_positive_int("attn_head_size", self.attn_head_size)
        _validate_positive_int("attn_chunk_length", self.attn_chunk_length)
        _validate_positive_int("num_attn_heads", self.num_attn_heads)
        _validate_positive_int("isab_num_inducing_points", self.isab_num_inducing_points)
        if self.performer_num_random_features is not None:
            _validate_positive_int("performer_num_random_features", self.performer_num_random_features)

        _validate_nonnegative_int("attn_chunk_size_feed_forward", self.attn_chunk_size_feed_forward)

        _validate_dropout("attn_probs_dropout_prob", self.attn_probs_dropout_prob)


@dataclasses.dataclass
class ConfigCustomReformerEncoder:
    """
    Top-level configuration for `CustomReformerEncoder`.

    Args:
        attn_layers: Attention layer type per encoder layer. Supported values are `"lsh"`, `"quark"`, `"performer"`,
            `"linear_transformer"`, `"isab"`, and `"efficient_attention"`.
        chunk_size_feed_forward: Optional sequence chunk length for the residual feed-forward block. Set to `None` or
            `0` to apply the feed-forward block in one call. Positive values trade speed for lower peak activation
            memory by applying the feed-forward block to multiple chunks along the sequence dimension. Defaults to
            `None`.
        feed_forward_size: Hidden size of the residual feed-forward block.
        hidden_act: Activation used in the residual feed-forward block. String values are looked up in Hugging
            Face `ACT2FN`.
        hidden_dropout_prob: Dropout probability for feed-forward and output projections.
        hidden_size: Encoder hidden size.
        layer_norm_eps: Epsilon used by layer normalization.
        max_sequence_length: Maximum sequence length used by LSH when deriving a default bucket count.
        config_attention: Attention configuration. Required when constructing a full `CustomReformerEncoder`.
        is_decoder: Whether LSH attention applies a causal mask in addition to the supplied attention mask.
    """

    attn_layers: Sequence[Optional[str]] = (
        None,
        None,
        None,
        None,
    )  # Overridden by the specific config

    chunk_size_feed_forward: Optional[int] = None
    feed_forward_size: int = 256  # typically 4 x hidden_size
    hidden_act: str | Callable[[torch.Tensor], torch.Tensor] = "relu"
    hidden_dropout_prob: float = 0.05
    hidden_size: int = 64
    layer_norm_eps: float = 1e-12
    max_sequence_length: int = 4096
    config_attention: Optional[ConfigAttention] = None
    is_decoder: bool = False

    def __post_init__(self) -> None:
        """Validate encoder-level dimensions and dropout settings."""
        if self.chunk_size_feed_forward is not None:
            _validate_nonnegative_int("chunk_size_feed_forward", self.chunk_size_feed_forward)

        _validate_positive_int("feed_forward_size", self.feed_forward_size)
        _validate_positive_int("hidden_size", self.hidden_size)
        _validate_positive_int("max_sequence_length", self.max_sequence_length)
        _validate_dropout("hidden_dropout_prob", self.hidden_dropout_prob)

        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive.")

    @property
    def num_hidden_layers(self) -> int:
        """
        Number of encoder layers implied by `attn_layers`.
        """
        return len(self.attn_layers)
