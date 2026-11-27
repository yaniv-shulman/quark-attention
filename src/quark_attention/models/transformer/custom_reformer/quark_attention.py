import math
from typing import Dict, List, Literal, NamedTuple, Optional, Set, Tuple, cast

import torch
import torch.nn.functional as F
from torch import nn

from quark_attention.models.torch_modules.layers import ChunkFeedForward
from quark_attention.models.transformer.custom_reformer.common_attention import (
    EfficientChunkedAttentionMixin,
    ReverseSortVectors,
    get_sorted_bucket_idx_and_undo_sorted_bucket_idx,
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigQuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_diagnostics import (
    record_chunk_summary_residual_gate,
    record_projected_bucket_summary_residual_gate,
    record_routing_objective_diagnostics,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import (
    safe_divide,
    zero_loss,
)


class QuarkAttentionOutput(NamedTuple):
    """
    Output from the QuARK attention module.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: Per-head bucket IDs with shape `[batch_size, num_attn_heads, sequence_length]`.
    """

    hidden_states: torch.Tensor
    buckets: torch.Tensor


class QuarkAuxiliarySamples(NamedTuple):
    """
    Sampled aligned query/key vectors used by the QuARK auxiliary objective.

    Attributes:
        sampled_queries: Sampled query vectors with shape `[batch_size, samples_per_batch, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[batch_size, samples_per_batch, hidden_size]`.
        sampled_routing_inputs: Sampled routing inputs with shape `[batch_size, samples_per_batch, routing_input_size]`.
        sampled_batch_ids: Batch row for each sampled query/key pair with shape `[batch_size, samples_per_batch]`.
        sampled_token_ids: Original flattened token ID for each sampled query/key pair with shape
            `[batch_size, samples_per_batch]`.
        sampled_valid_mask: Valid sampled-token mask with shape `[batch_size, samples_per_batch]`.
    """

    sampled_queries: torch.Tensor
    sampled_keys: torch.Tensor
    sampled_routing_inputs: torch.Tensor
    sampled_batch_ids: torch.Tensor
    sampled_token_ids: torch.Tensor
    sampled_valid_mask: torch.Tensor


class QuarkAuxiliarySampleCounts(NamedTuple):
    """
    Per-row auxiliary sampling allocation for one forward pass.

    Attributes:
        eligible_rows: Boolean mask selecting batch rows with at least two valid tokens.
        samples_per_item: Number of valid token samples to keep for each eligible row.
        samples_per_batch: Rectangular sample width used for all eligible rows after padding invalid slots.
    """

    eligible_rows: torch.Tensor
    samples_per_item: torch.Tensor
    samples_per_batch: int


class QuarkGroupedRoutingInputs(NamedTuple):
    """
    Rank-normalized sampled tensors used by the routing objective.

    Attributes:
        queries: Sampled query vectors with shape `[active_rows, samples_per_batch, hidden_size]`.
        keys: Sampled key vectors with shape `[active_rows, samples_per_batch, hidden_size]`.
        batch_ids: Batch row IDs with shape `[active_rows, samples_per_batch]`.
        token_ids: Original flattened token IDs with shape `[active_rows, samples_per_batch]`.
        valid_mask: Valid sampled-token mask with shape `[active_rows, samples_per_batch]`.
    """

    queries: torch.Tensor
    keys: torch.Tensor
    batch_ids: torch.Tensor
    token_ids: torch.Tensor
    valid_mask: torch.Tensor


class QuarkPaddedInputs(NamedTuple):
    """
    Q/K/V projections and attention mask after internal chunk padding.

    Attributes:
        query_vectors: Query projections with shape `[batch_size, padded_sequence_length, hidden_size]`.
        key_vectors: Key projections with shape `[batch_size, padded_sequence_length, hidden_size]`.
        value_vectors: Value projections with shape `[batch_size, padded_sequence_length, hidden_size]`.
        attention_mask: Optional valid-token mask with shape `[batch_size, padded_sequence_length]`.
        pad_length: Number of internal padding tokens appended to each sequence.
    """

    query_vectors: torch.Tensor
    key_vectors: torch.Tensor
    value_vectors: torch.Tensor
    attention_mask: Optional[torch.Tensor]
    pad_length: int


class QuarkHeadInputs(NamedTuple):
    """
    Head-split Q/K/V projections used by attention backends.

    Attributes:
        query_vectors: Query tensor with shape `[batch_size, num_heads, sequence_length, query_head_size]`.
        key_vectors: Key tensor with shape `[batch_size, num_heads, sequence_length, query_head_size]`.
        value_vectors: Value tensor with shape `[batch_size, num_heads, sequence_length, value_head_size]`.
    """

    query_vectors: torch.Tensor
    key_vectors: torch.Tensor
    value_vectors: torch.Tensor


class QuarkSortedChunks(NamedTuple):
    """
    Sorted and chunked tensors used by the sparse sorted-chunk backend.

    Attributes:
        query_chunks: Sorted query chunks shaped `[batch_size, num_heads, num_chunks, chunk_length, query_head_size]`.
        key_chunks: Sorted key chunks with shape `[batch_size, num_heads, num_chunks, chunk_length, query_head_size]`.
        value_chunks: Sorted value chunks shaped `[batch_size, num_heads, num_chunks, chunk_length, value_head_size]`.
        adjacent_key_chunks: Adjacent-expanded key chunks with shape
            `[batch_size, num_heads, num_chunks, local_key_length, query_head_size]`.
        adjacent_value_chunks: Adjacent-expanded value chunks with shape
            `[batch_size, num_heads, num_chunks, local_key_length, value_head_size]`.
        query_bucket_idx_chunked: Sorted sequence indices chunked with shape
            `[batch_size, num_heads, num_chunks, chunk_length]`.
        key_value_bucket_idx_chunked: Adjacent-expanded sorted sequence indices with shape
            `[batch_size, num_heads, num_chunks, local_key_length]`.
    """

    query_chunks: torch.Tensor
    key_chunks: torch.Tensor
    value_chunks: torch.Tensor
    adjacent_key_chunks: torch.Tensor
    adjacent_value_chunks: torch.Tensor
    query_bucket_idx_chunked: torch.Tensor
    key_value_bucket_idx_chunked: torch.Tensor


class QuarkAttention(nn.Module, EfficientChunkedAttentionMixin):
    """
    Chunked bucket attention using learned binary QuARK bucket assignments.

    Query, key, and value tensors are all content projections from the same `hidden_states`. Actual attention routing
    derives a per-token binary code from the configured routing input: the assigned QuARK encoder maps query
    vectors to logits, hard batch-independent bits are computed with `binary_logits > 0`, and those bits are
    converted to integer bucket IDs. Tokens are then sorted, chunked, and attended locally within each
    bucket-neighborhood window.

    The auxiliary routing objective uses sampled query/key projections and sigmoid-relaxed raw encoder logits to align
    mutually important dense-attention edges while a random-pair uniformity term discourages bucket collapse.

    The routing encoder is registered on `CustomReformerEncoder`, which handles device moves, train/eval mode,
    state dict entries, and optimizer exposure. Standalone `QuarkAttention` callers manage the supplied
    `quark_encoder` lifecycle themselves.
    """

    @staticmethod
    def _shape_tuple(tensor: torch.Tensor) -> Tuple[int, ...]:
        """
        Return a tensor shape as a plain tuple for validation messages.

        Args:
            tensor: Tensor whose shape should be reported.

        Returns:
            The tensor shape as a tuple of integers.
        """
        return tuple(tensor.shape)

    @staticmethod
    def _raise_shape_error(
        *,
        name: str,
        expected: Tuple[int, ...],
        actual: Tuple[int, ...],
    ) -> None:
        """
        Raise a consistent shape-validation error.

        Args:
            name: Name of the malformed tensor.
            expected: Expected tensor shape.
            actual: Actual tensor shape.

        Raises:
            ValueError: Always, with the expected and actual tensor shapes.
        """
        raise ValueError(f"{name} must have shape {expected}; got shape {actual}.")

    def __init__(
        self,
        config: ConfigCustomReformerEncoder,
        quark_encoder: nn.Module,
        layer_id: int = 0,
    ) -> None:
        """
        Initialize the QuARK attention module.

        Args:
            config: Encoder configuration containing model and attention dimensions.
            quark_encoder: Encoder that maps this layer's query vectors to binary-code logits.
            layer_id: Encoder-layer index, used to derive an isolated auxiliary-sampling seed.

        Raises:
            ValueError: If the QuARK attention configuration is missing.
        """
        super().__init__()
        self.layer_id: int = layer_id
        attention_config: Optional[ConfigAttention] = config.config_attention

        if attention_config is None:
            raise ValueError("QuarkAttention requires `config_attention`.")

        bucket_config: Optional[ConfigBucketAttention] = attention_config.config_bucket_attention

        if bucket_config is None or bucket_config.config_quark_attention is None:
            raise ValueError("QuarkAttention requires `config_quark_attention`.")

        quark_config: ConfigQuarkAttention = bucket_config.config_quark_attention

        self.config: ConfigCustomReformerEncoder = config
        self.attn_type: str = "quark"

        self.chunk_length: int = attention_config.attn_chunk_length
        self.num_chunks_before: int = bucket_config.num_chunks_before
        self.num_chunks_after: int = bucket_config.num_chunks_after

        self.num_attn_heads: int = attention_config.num_attn_heads

        self.num_bits: int = quark_config.num_bits

        self.register_buffer(
            "bucket_bit_weights",
            2 ** torch.arange(self.num_bits, dtype=torch.long),
            persistent=False,
        )

        self.num_samples: int = quark_config.num_samples

        self.min_samples_per_batch_item: Optional[int] = quark_config.min_samples_per_batch_item

        self.quark_attention_backend: Literal[
            "sorted_chunk",
            "sorted_chunk_plus_chunk_summary",
            "sorted_chunk_plus_bucket_summary_projected",
        ] = quark_config.quark_attention_backend

        self.auxiliary_detach_samples: bool = quark_config.quark_auxiliary_detach_samples

        base_seed: int = attention_config.attn_seed if attention_config.attn_seed is not None else torch.initial_seed()

        aux_sampling_seed: int = self._mix_aux_sampling_seed(
            base_seed=base_seed,
            layer_id=layer_id,
            call_count=0,
        )

        self.register_buffer(
            "aux_sampling_seed",
            torch.tensor(aux_sampling_seed, dtype=torch.long),
        )

        self.register_buffer(
            "aux_sampling_call_count",
            torch.tensor(0, dtype=torch.long),
        )

        self._aux_sampling_seed_int: int = aux_sampling_seed
        self._aux_sampling_call_count_int: int = 0
        self.register_load_state_dict_post_hook(self._refresh_aux_sampling_python_state)

        if self.quark_attention_backend not in (
            "sorted_chunk",
            "sorted_chunk_plus_chunk_summary",
            "sorted_chunk_plus_bucket_summary_projected",
        ):
            raise ValueError(
                "`ConfigQuarkAttention.quark_attention_backend` must be one of "
                "'sorted_chunk', "
                "'sorted_chunk_plus_chunk_summary', or "
                "'sorted_chunk_plus_bucket_summary_projected'."
            )

        self.query_key_in_dim: int = config.hidden_size
        self.query_key_attn_head_size: int = attention_config.attn_head_size

        self.query_key_all_head_size: int = self.num_attn_heads * self.query_key_attn_head_size

        # Head size for the attention mechanism
        self.value_attn_head_size: int = attention_config.attn_head_size
        self.value_all_head_size: int = self.num_attn_heads * self.value_attn_head_size

        # Fused query/key/value projection.
        self.qkv_transform: ChunkFeedForward = ChunkFeedForward(
            chunk_size_feed_forward=attention_config.attn_chunk_size_feed_forward,
            input_dim=self.query_key_in_dim,
            output_dim=(self.query_key_all_head_size + self.query_key_all_head_size + self.value_all_head_size),
            bias=False,
            dropout=0.0,
            layer_norm_eps=None,
            chunk_dim=1,
        )

        # Plain dict by design: these are non-owning references to modules registered once on CustomReformerEncoder,
        # avoiding duplicate state-dict and optimizer paths through every QuarkAttention layer.
        self._shared_quark_modules: Dict[str, nn.Module] = {
            "quark_encoder": quark_encoder,
        }

        self.dropout: nn.Dropout = nn.Dropout(attention_config.attn_probs_dropout_prob)

        gate_init: torch.Tensor = torch.tensor(
            quark_config.quark_chunk_summary_residual_gate_init,
            dtype=torch.float32,
        )

        gate_logit: torch.Tensor = torch.logit(gate_init)

        if self.quark_attention_backend == "sorted_chunk_plus_chunk_summary":
            self.chunk_summary_residual_gate_logit: nn.Parameter = nn.Parameter(gate_logit)
        else:
            self.register_buffer(
                "chunk_summary_residual_gate_logit",
                gate_logit,
                persistent=False,
            )

        projected_bucket_summary_gate_logit: torch.Tensor = gate_logit.clone()
        self.bucket_global_summary_projection: Optional[nn.Linear] = None

        if self.quark_attention_backend == "sorted_chunk_plus_bucket_summary_projected":
            self.bucket_global_summary_projection = nn.Linear(
                2 * self.value_attn_head_size,
                self.value_attn_head_size,
                bias=False,
            )

            nn.init.normal_(
                self.bucket_global_summary_projection.weight,
                mean=0.0,
                std=1e-4,
            )

            self.projected_bucket_summary_residual_gate_logit: nn.Parameter = nn.Parameter(
                projected_bucket_summary_gate_logit
            )
        else:
            self.register_buffer(
                "projected_bucket_summary_residual_gate_logit",
                projected_bucket_summary_gate_logit,
                persistent=False,
            )

        self.sampled_queries: Optional[torch.Tensor] = None
        self.sampled_keys: Optional[torch.Tensor] = None
        self.sampled_routing_inputs: Optional[torch.Tensor] = None
        self.sampled_batch_ids: Optional[torch.Tensor] = None
        self.sampled_token_ids: Optional[torch.Tensor] = None
        self.sampled_valid_mask: Optional[torch.Tensor] = None
        self.sampled_num_batch_rows: Optional[int] = None
        self.sampled_full_bucket_ids: Optional[torch.Tensor] = None
        self.sampled_forward_bucket_ids: Optional[torch.Tensor] = None
        self.sampled_forward_valid_bucket_counts: Optional[torch.Tensor] = None
        self.sampled_token_id_sequence_length: Optional[int] = None
        self.reversible_bucket_ids: Optional[torch.Tensor] = None

    @staticmethod
    def _mix_aux_sampling_seed(base_seed: int, layer_id: int, call_count: int) -> int:
        """
        Mix base seed, layer index, and sampling call counter into a generator seed.

        Args:
            base_seed: Explicit attention seed or model initialization seed.
            layer_id: Encoder-layer index.
            call_count: Auxiliary sampling call counter.

        Returns:
            Non-negative seed suitable for `torch.Generator.manual_seed`.
        """
        max_seed: int = torch.iinfo(torch.long).max

        return int((int(base_seed) + 1_000_003 * (int(layer_id) + 1) + 9_176_783 * int(call_count)) % max_seed)

    @staticmethod
    def _mix_aux_sampling_call_seed(seed: int, call_count: int) -> int:
        """
        Mix persistent auxiliary sampling seed and call counter into a per-call seed.

        Args:
            seed: Persistent layer-specific auxiliary sampling seed.
            call_count: Auxiliary sampling call counter.

        Returns:
            Non-negative seed suitable for `torch.Generator.manual_seed`.
        """
        max_seed: int = torch.iinfo(torch.long).max
        return int((int(seed) + 9_176_783 * int(call_count)) % max_seed)

    @property
    def aux_sampling_seed_tensor(self) -> torch.Tensor:
        """
        Persistent layer-specific auxiliary sampling seed.

        Returns:
            Scalar seed tensor stored in the module state dict.
        """
        return cast(torch.Tensor, self.aux_sampling_seed)

    @property
    def aux_sampling_call_count_tensor(self) -> torch.Tensor:
        """
        Persistent call counter for auxiliary query/key sampling.

        Returns:
            Scalar call-count tensor stored in the module state dict.
        """
        return cast(torch.Tensor, self.aux_sampling_call_count)

    def _refresh_aux_sampling_python_state(self, module: nn.Module, incompatible_keys: object) -> None:
        """
        Refresh Python-side auxiliary sampling state after loading checkpointed buffers.

        PyTorch load-state post-hooks pass the loaded module and incompatible-key metadata. QuARK only needs the hook
        timing, so those arguments are accepted to match the hook API and then intentionally ignored.

        Args:
            module: Module passed by PyTorch's load-state hook.
            incompatible_keys: Load-state incompatibility metadata.
        """
        del module, incompatible_keys
        self._aux_sampling_seed_int = int(self.aux_sampling_seed_tensor.detach().cpu())

        self._aux_sampling_call_count_int = int(self.aux_sampling_call_count_tensor.detach().cpu())

    def _get_aux_sampling_generator(self, device: torch.device) -> torch.Generator:
        """
        Return the isolated generator used for QuARK auxiliary query/key sampling.

        Args:
            device: Device on which sampling indices are generated.

        Returns:
            Per-call generator seeded from checkpointed auxiliary sampling state.
        """
        seed: int = self._mix_aux_sampling_call_seed(
            seed=self._aux_sampling_seed_int,
            call_count=self._aux_sampling_call_count_int,
        )

        generator: torch.Generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator

    def _advance_aux_sampling_state(self) -> None:
        """
        Advance the checkpointed auxiliary sampling call counter.
        """
        self._aux_sampling_call_count_int += 1
        self.aux_sampling_call_count_tensor.fill_(self._aux_sampling_call_count_int)

    @property
    def bucket_bit_weights_tensor(self) -> torch.Tensor:
        """
        Powers-of-two weights used to convert binary codes into integer bucket IDs.

        Returns:
            Bucket bit weights on the module's current device.
        """
        return cast(torch.Tensor, self.bucket_bit_weights)

    @property
    def quark_encoder(self) -> nn.Module:
        """
        Non-owning reference to this layer's QuARK routing encoder.

        Returns:
            Referenced QuARK encoder module. Its lifecycle is managed by `CustomReformerEncoder`.
        """
        return self._shared_quark_modules["quark_encoder"]

    @staticmethod
    def _capture_training_states(
        modules: Tuple[nn.Module, ...],
    ) -> List[Tuple[nn.Module, bool]]:
        """
        Capture training flags for modules and all descendants.

        Args:
            modules: Root modules whose training states should be restored later.

        Returns:
            Unique modules paired with their current `training` flag.
        """
        states: List[Tuple[nn.Module, bool]] = []
        seen_module_ids: Set[int] = set()
        root_module: nn.Module

        for root_module in modules:
            module: nn.Module

            for module in root_module.modules():
                module_id: int = id(module)

                if module_id in seen_module_ids:
                    continue

                seen_module_ids.add(module_id)
                states.append((module, module.training))

        return states

    @staticmethod
    def _restore_training_states(states: List[Tuple[nn.Module, bool]]) -> None:
        """
        Restore module training flags captured by `_capture_training_states`.

        Args:
            states: Module/training-flag pairs to restore.
        """
        module: nn.Module
        training: bool

        for module, training in states:
            module.train(training)

    @staticmethod
    def _attention_probs(
        sampled_queries: torch.Tensor,
        sampled_keys: torch.Tensor,
        num_attn_heads: int,
        attn_head_size: int,
        valid_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute detached dense attention probabilities for sampled query/key pairs.

        Args:
            sampled_queries: Sampled query vectors with shape `[num_samples, num_attn_heads * attn_head_size]`.
            sampled_keys: Sampled key vectors with shape `[num_samples, num_attn_heads * attn_head_size]`.
            num_attn_heads: Number of attention heads represented in the sampled vectors.
            attn_head_size: Per-head query/key dimension.
            valid_pair_mask: Same-batch mask with shape `[num_queries, num_keys]`.

        Returns:
            Dense attention probabilities with shape `[num_attn_heads, num_samples, num_samples]` for flat input or
            `[batch_size, num_attn_heads, num_samples, num_samples]` for grouped input.
        """
        num_queries: int
        num_keys: int
        query_vectors: torch.Tensor
        key_vectors: torch.Tensor
        attention_logits: torch.Tensor

        if sampled_queries.ndim == 2:
            num_queries = sampled_queries.shape[0]
            num_keys = sampled_keys.shape[0]

            query_vectors = sampled_queries.float().view(
                num_queries,
                num_attn_heads,
                attn_head_size,
            )

            key_vectors = sampled_keys.float().view(
                num_keys,
                num_attn_heads,
                attn_head_size,
            )

            attention_logits = torch.einsum(
                "qhd,khd->hqk",
                query_vectors,
                key_vectors,
            ) / math.sqrt(float(attn_head_size))

            attention_logits = attention_logits.detach()

            if valid_pair_mask.shape != (num_queries, num_keys):
                raise ValueError("valid_pair_mask must have shape `[num_queries, num_keys]`.")

            valid_pair_mask = valid_pair_mask.to(
                device=attention_logits.device,
                dtype=torch.bool,
            )

            valid_pair_mask_heads: torch.Tensor = valid_pair_mask.unsqueeze(0)

            has_valid_key: torch.Tensor = valid_pair_mask.any(dim=-1).view(
                1,
                num_queries,
                1,
            )
        elif sampled_queries.ndim == 3:
            batch_size: int = sampled_queries.shape[0]
            num_queries = sampled_queries.shape[1]
            num_keys = sampled_keys.shape[1]

            query_vectors = sampled_queries.float().view(
                batch_size,
                num_queries,
                num_attn_heads,
                attn_head_size,
            )

            key_vectors = sampled_keys.float().view(
                batch_size,
                num_keys,
                num_attn_heads,
                attn_head_size,
            )

            attention_logits = torch.einsum(
                "bqhd,bkhd->bhqk",
                query_vectors,
                key_vectors,
            ) / math.sqrt(float(attn_head_size))

            attention_logits = attention_logits.detach()

            if valid_pair_mask.shape != (batch_size, num_queries, num_keys):
                raise ValueError("valid_pair_mask must have shape `[batch_size, num_queries, num_keys]`.")

            valid_pair_mask = valid_pair_mask.to(
                device=attention_logits.device,
                dtype=torch.bool,
            )

            valid_pair_mask_heads = valid_pair_mask.unsqueeze(1)

            has_valid_key = valid_pair_mask.any(dim=-1).view(
                batch_size,
                1,
                num_queries,
                1,
            )
        else:
            raise ValueError("sampled query/key tensors must be rank 2 or rank 3.")

        masked_logits: torch.Tensor = attention_logits.masked_fill(
            ~valid_pair_mask_heads,
            torch.finfo(attention_logits.dtype).min,
        )

        masked_logits = torch.where(
            has_valid_key,
            masked_logits,
            torch.zeros_like(masked_logits),
        )

        attention_probs: torch.Tensor = torch.softmax(masked_logits, dim=-1)

        attention_probs = attention_probs * valid_pair_mask_heads.to(dtype=attention_probs.dtype)

        return torch.where(
            has_valid_key,
            attention_probs,
            torch.zeros_like(attention_probs),
        )

    @staticmethod
    def _masked_softmax_zero(
        logits: torch.Tensor,
        mask: torch.Tensor,
        dim: int,
    ) -> torch.Tensor:
        """
        Apply a masked softmax and return zeros for fully masked rows.

        Args:
            logits: Score tensor.
            mask: Boolean mask broadcastable to `logits`.
            dim: Softmax dimension.

        Returns:
            Masked probabilities with invalid entries and fully masked rows set to zero.
        """
        mask = mask.to(device=logits.device, dtype=torch.bool)
        has_valid: torch.Tensor = mask.any(dim=dim, keepdim=True)

        masked_logits: torch.Tensor = logits.masked_fill(
            ~mask,
            torch.finfo(logits.dtype).min,
        )

        masked_logits = torch.where(
            has_valid,
            masked_logits,
            torch.zeros_like(masked_logits),
        )

        probs: torch.Tensor = torch.softmax(masked_logits, dim=dim)
        probs = probs * mask.to(dtype=probs.dtype)
        return torch.where(has_valid, probs, torch.zeros_like(probs))

    @staticmethod
    def _mutual_attention_teacher(
        sampled_queries: torch.Tensor,
        sampled_keys: torch.Tensor,
        num_attn_heads: int,
        attn_head_size: int,
        valid_pair_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build detached row- and column-conditional teachers from raw QK scores.

        Args:
            sampled_queries: Sampled query vectors with shape `[rows, samples, heads * head_dim]`.
            sampled_keys: Sampled key vectors with shape `[rows, samples, heads * head_dim]`.
            num_attn_heads: Number of represented attention heads.
            attn_head_size: Per-head Q/K size.
            valid_pair_mask: Same-item, valid, non-self mask with shape `[rows, samples, samples]`.

        Returns:
            Tuple `(row_teacher, column_teacher)` with shape `[rows, heads, samples, samples]`.
        """
        if sampled_queries.ndim != 3 or sampled_keys.ndim != 3:
            raise ValueError("sampled query/key tensors must be rank 3.")

        batch_rows: int = sampled_queries.shape[0]
        num_queries: int = sampled_queries.shape[1]
        expected_feature_dim: int = num_attn_heads * attn_head_size

        expected_query_shape: Tuple[int, int, int] = (
            batch_rows,
            num_queries,
            expected_feature_dim,
        )
        if QuarkAttention._shape_tuple(sampled_queries) != expected_query_shape:
            QuarkAttention._raise_shape_error(
                name="sampled_queries",
                expected=expected_query_shape,
                actual=QuarkAttention._shape_tuple(sampled_queries),
            )

        expected_key_shape: Tuple[int, int, int] = (
            batch_rows,
            num_queries,
            expected_feature_dim,
        )
        if QuarkAttention._shape_tuple(sampled_keys) != expected_key_shape:
            QuarkAttention._raise_shape_error(
                name="sampled_keys",
                expected=expected_key_shape,
                actual=QuarkAttention._shape_tuple(sampled_keys),
            )

        num_keys = sampled_keys.shape[1]

        query_vectors: torch.Tensor = sampled_queries.float().view(
            batch_rows,
            num_queries,
            num_attn_heads,
            attn_head_size,
        )

        key_vectors: torch.Tensor = sampled_keys.float().view(
            batch_rows,
            num_keys,
            num_attn_heads,
            attn_head_size,
        )

        raw_scores: torch.Tensor = (
            torch.einsum("bqhd,bkhd->bhqk", query_vectors, key_vectors) / math.sqrt(float(attn_head_size))
        ).detach()

        expected_pair_mask_shape: Tuple[int, int, int] = (
            batch_rows,
            num_queries,
            num_queries,
        )

        if QuarkAttention._shape_tuple(valid_pair_mask) != expected_pair_mask_shape:
            QuarkAttention._raise_shape_error(
                name="valid_pair_mask",
                expected=expected_pair_mask_shape,
                actual=QuarkAttention._shape_tuple(valid_pair_mask),
            )

        valid_pair_mask_heads: torch.Tensor = valid_pair_mask[:, None, :, :].to(
            device=raw_scores.device,
            dtype=torch.bool,
        )

        row_teacher: torch.Tensor = QuarkAttention._masked_softmax_zero(
            logits=raw_scores,
            mask=valid_pair_mask_heads,
            dim=-1,
        )

        column_teacher: torch.Tensor = QuarkAttention._masked_softmax_zero(
            logits=raw_scores,
            mask=valid_pair_mask_heads,
            dim=-2,
        )

        return row_teacher.detach(), column_teacher.detach()

    @staticmethod
    def _positive_edge_weights_from_mutual_teacher(
        row_teacher: torch.Tensor,
        column_teacher: torch.Tensor,
        valid_pair_mask: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select mutual above-background positives and normalize harmonic affinities.

        Args:
            row_teacher: Row-conditional probabilities with shape `[rows, heads, samples, samples]`.
            column_teacher: Column-conditional probabilities with the same shape as `row_teacher`.
            valid_pair_mask: Valid-pair mask with shape `[rows, samples, samples]`.
            eps: Numerical epsilon.

        Returns:
            Tuple `(positive_mask, harmonic_affinity, positive_weights)`.
        """
        if row_teacher.shape != column_teacher.shape:
            raise ValueError("row_teacher and column_teacher must have matching shapes.")

        if row_teacher.ndim != 4:
            raise ValueError("row_teacher and column_teacher must be rank 4.")

        rows: int = row_teacher.shape[0]
        heads: int = row_teacher.shape[1]
        samples: int = row_teacher.shape[2]

        expected_teacher_shape: Tuple[int, int, int, int] = (
            rows,
            heads,
            samples,
            samples,
        )

        if QuarkAttention._shape_tuple(row_teacher) != expected_teacher_shape:
            QuarkAttention._raise_shape_error(
                name="row_teacher",
                expected=expected_teacher_shape,
                actual=QuarkAttention._shape_tuple(row_teacher),
            )

        expected_pair_mask_shape: Tuple[int, int, int] = (rows, samples, samples)

        if QuarkAttention._shape_tuple(valid_pair_mask) != expected_pair_mask_shape:
            QuarkAttention._raise_shape_error(
                name="valid_pair_mask",
                expected=expected_pair_mask_shape,
                actual=QuarkAttention._shape_tuple(valid_pair_mask),
            )

        valid_pair_mask_heads: torch.Tensor = valid_pair_mask[:, None, :, :].to(
            device=row_teacher.device,
            dtype=torch.bool,
        )

        row_counts: torch.Tensor = valid_pair_mask.sum(dim=-1).to(
            device=row_teacher.device,
            dtype=row_teacher.dtype,
        )

        column_counts: torch.Tensor = valid_pair_mask.sum(dim=-2).to(
            device=row_teacher.device,
            dtype=row_teacher.dtype,
        )

        row_background: torch.Tensor = torch.where(
            row_counts > 0,
            1.0 / row_counts.clamp_min(1.0),
            torch.full_like(row_counts, float("inf")),
        ).view(row_teacher.shape[0], 1, row_teacher.shape[-2], 1)

        column_background: torch.Tensor = torch.where(
            column_counts > 0,
            1.0 / column_counts.clamp_min(1.0),
            torch.full_like(column_counts, float("inf")),
        ).view(row_teacher.shape[0], 1, 1, row_teacher.shape[-1])

        positive_mask: torch.Tensor = (
            valid_pair_mask_heads & row_teacher.gt(row_background) & column_teacher.gt(column_background)
        )

        harmonic_affinity: torch.Tensor = torch.where(
            positive_mask,
            (2.0 * row_teacher * column_teacher) / (row_teacher + column_teacher + eps),
            torch.zeros_like(row_teacher),
        ).detach()

        max_harmonic: torch.Tensor = harmonic_affinity.amax(
            dim=(-1, -2),
            keepdim=True,
        )

        positive_weights: torch.Tensor = torch.where(
            positive_mask & max_harmonic.gt(0.0),
            harmonic_affinity / max_harmonic.clamp_min(eps),
            torch.zeros_like(harmonic_affinity),
        ).clamp(min=0.0, max=1.0)

        return positive_mask.detach(), harmonic_affinity, positive_weights.detach()

    @staticmethod
    def _same_bucket_log_prob_from_logits(
        query_binary_logits: torch.Tensor,
        key_binary_logits: torch.Tensor,
        num_attn_heads: int,
        num_bits: int,
        temperature: float,
        eps: float,
    ) -> torch.Tensor:
        """
        Estimate relaxed same-bucket log probabilities from raw routing logits.

        Args:
            query_binary_logits: Query routing logits with shape `[rows, samples, heads * bits]`.
            key_binary_logits: Key-position routing logits with shape `[rows, samples, heads * bits]`.
            num_attn_heads: Number of attention heads.
            num_bits: Number of bits per head.
            temperature: Positive bit relaxation temperature.
            eps: Numerical epsilon for per-bit agreement probabilities.

        Returns:
            Log collision probabilities with shape `[rows, heads, samples, samples]`.
        """
        if query_binary_logits.ndim != 3 or key_binary_logits.ndim != 3:
            raise ValueError("routing logit tensors must be rank 3.")

        if query_binary_logits.shape != key_binary_logits.shape:
            raise ValueError(
                "query and key routing logits must have matching shapes; "
                f"got {QuarkAttention._shape_tuple(query_binary_logits)} and "
                f"{QuarkAttention._shape_tuple(key_binary_logits)}."
            )

        expected_code_dim: int = num_attn_heads * num_bits

        if query_binary_logits.shape[-1] != expected_code_dim:
            QuarkAttention._raise_shape_error(
                name="query_binary_logits",
                expected=(
                    query_binary_logits.shape[0],
                    query_binary_logits.shape[1],
                    expected_code_dim,
                ),
                actual=QuarkAttention._shape_tuple(query_binary_logits),
            )

        code_temperature: float = max(float(temperature), eps)
        batch_rows: int = query_binary_logits.shape[0]
        num_queries: int = query_binary_logits.shape[1]
        num_keys: int = key_binary_logits.shape[1]

        query_code_probs: torch.Tensor = torch.sigmoid(query_binary_logits.float() / code_temperature).view(
            batch_rows, num_queries, num_attn_heads, num_bits
        )

        key_code_probs: torch.Tensor = torch.sigmoid(key_binary_logits.float() / code_temperature).view(
            batch_rows, num_keys, num_attn_heads, num_bits
        )

        bit_agreement: torch.Tensor = (
            query_code_probs[:, :, None, :, :] * key_code_probs[:, None, :, :, :]
            + (1.0 - query_code_probs[:, :, None, :, :]) * (1.0 - key_code_probs[:, None, :, :, :])
        ).clamp(min=eps, max=1.0)

        return bit_agreement.log().sum(dim=-1).permute(0, 3, 1, 2)

    @staticmethod
    def _alignment_loss(
        positive_weights: torch.Tensor,
        same_bucket_log_prob: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """
        Compute weighted positive-edge same-bucket attraction.

        Args:
            positive_weights: Detached positive-edge weights.
            same_bucket_log_prob: Relaxed log collision probabilities.
            eps: Numerical epsilon.

        Returns:
            Scalar alignment loss averaged over groups with positive edges.
        """
        if positive_weights.shape != same_bucket_log_prob.shape:
            raise ValueError(
                "positive_weights and same_bucket_log_prob must have matching "
                f"shapes; got {QuarkAttention._shape_tuple(positive_weights)} and "
                f"{QuarkAttention._shape_tuple(same_bucket_log_prob)}."
            )

        if positive_weights.ndim != 4:
            raise ValueError("positive_weights and same_bucket_log_prob must be rank 4.")

        weight_sum: torch.Tensor = positive_weights.sum(dim=(-1, -2))
        active_groups: torch.Tensor = weight_sum.gt(0.0)

        loss_per_group: torch.Tensor = -safe_divide(
            numerator=(positive_weights * same_bucket_log_prob).sum(dim=(-1, -2)),
            denominator=weight_sum,
            eps=eps,
        )

        active_float: torch.Tensor = active_groups.to(dtype=loss_per_group.dtype)

        return safe_divide(
            numerator=(loss_per_group * active_float).sum(),
            denominator=active_float.sum(),
            eps=eps,
        )

    @staticmethod
    def _random_background_pair_mask(
        valid_sample_mask: torch.Tensor,
        valid_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sample approximately one random non-self partner per valid sampled token.

        Args:
            valid_sample_mask: Valid sampled-token mask with shape `[rows, samples]`.
            valid_pair_mask: Valid non-self pair mask with shape `[rows, samples, samples]`.

        Returns:
            Boolean random-pair mask with shape `[rows, samples, samples]`.
        """
        random_pair_mask: torch.Tensor = torch.zeros_like(valid_pair_mask)
        row_idx: int

        for row_idx in range(valid_sample_mask.shape[0]):
            valid_positions: torch.Tensor = valid_sample_mask[row_idx].nonzero(as_tuple=False).flatten()
            valid_count: int = int(valid_positions.numel())

            if valid_count < 2:
                continue

            source_ranks: torch.Tensor = torch.arange(
                valid_count,
                device=valid_sample_mask.device,
                dtype=torch.long,
            )

            partner_ranks: torch.Tensor = torch.randint(
                low=0,
                high=valid_count - 1,
                size=(valid_count,),
                device=valid_sample_mask.device,
            )

            partner_ranks = partner_ranks + partner_ranks.ge(source_ranks).to(dtype=torch.long)
            source_positions: torch.Tensor = valid_positions[source_ranks]
            partner_positions: torch.Tensor = valid_positions[partner_ranks]
            random_pair_mask[row_idx, source_positions, partner_positions] = True

        return random_pair_mask & valid_pair_mask

    @staticmethod
    def _uniformity_loss(
        same_bucket_prob: torch.Tensor,
        random_pair_mask: torch.Tensor,
        positive_mask: torch.Tensor,
        num_bits: int,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Penalize random-pair relaxed collision rates above the bucket prior.

        Args:
            same_bucket_prob: Relaxed collision probabilities with shape `[rows, heads, samples, samples]`.
            random_pair_mask: Random background pair mask with shape `[rows, samples, samples]`.
            positive_mask: Positive-edge mask with the same shape as `same_bucket_prob`.
            num_bits: Number of bits per head.
            eps: Numerical epsilon.

        Returns:
            Tuple `(loss, random_collision_mean, eligible_mask, background_mask)`.
        """
        if same_bucket_prob.shape != positive_mask.shape:
            raise ValueError(
                "same_bucket_prob and positive_mask must have matching shapes; "
                f"got {QuarkAttention._shape_tuple(same_bucket_prob)} and "
                f"{QuarkAttention._shape_tuple(positive_mask)}."
            )

        if same_bucket_prob.ndim != 4:
            raise ValueError("same_bucket_prob and positive_mask must be rank 4.")

        rows: int = same_bucket_prob.shape[0]
        samples: int = same_bucket_prob.shape[2]

        expected_collision_shape: Tuple[int, int, int, int] = (
            rows,
            same_bucket_prob.shape[1],
            samples,
            samples,
        )

        if QuarkAttention._shape_tuple(same_bucket_prob) != expected_collision_shape:
            QuarkAttention._raise_shape_error(
                name="same_bucket_prob",
                expected=expected_collision_shape,
                actual=QuarkAttention._shape_tuple(same_bucket_prob),
            )

        expected_random_mask_shape: Tuple[int, int, int] = (rows, samples, samples)

        if QuarkAttention._shape_tuple(random_pair_mask) != expected_random_mask_shape:
            QuarkAttention._raise_shape_error(
                name="random_pair_mask",
                expected=expected_random_mask_shape,
                actual=QuarkAttention._shape_tuple(random_pair_mask),
            )

        undirected_positive_mask: torch.Tensor = positive_mask | positive_mask.transpose(
            -1,
            -2,
        )

        background_mask: torch.Tensor = (
            random_pair_mask[:, None, :, :].to(
                device=same_bucket_prob.device,
                dtype=torch.bool,
            )
            & ~undirected_positive_mask
        )

        background_count: torch.Tensor = background_mask.sum(dim=(-1, -2)).to(dtype=same_bucket_prob.dtype)
        eligible_groups: torch.Tensor = background_count.gt(0.0)

        random_collision_mean: torch.Tensor = safe_divide(
            numerator=(same_bucket_prob * background_mask.to(dtype=same_bucket_prob.dtype)).sum(dim=(-1, -2)),
            denominator=background_count,
            eps=eps,
        )

        prior: torch.Tensor = torch.tensor(
            1.0 / float(2**num_bits),
            device=same_bucket_prob.device,
            dtype=same_bucket_prob.dtype,
        )

        collision_prior_ratio: torch.Tensor = random_collision_mean / prior

        log_ratio: torch.Tensor = torch.log(
            collision_prior_ratio.clamp_min(torch.finfo(collision_prior_ratio.dtype).tiny)
        )

        loss_per_group: torch.Tensor = torch.where(
            log_ratio > 0.0,
            log_ratio,
            torch.zeros_like(log_ratio),
        )

        eligible_float: torch.Tensor = eligible_groups.to(dtype=same_bucket_prob.dtype)

        uniformity_loss: torch.Tensor = safe_divide(
            numerator=(loss_per_group * eligible_float).sum(),
            denominator=eligible_float.sum(),
            eps=eps,
        )

        return (
            uniformity_loss,
            random_collision_mean.detach(),
            eligible_groups.detach(),
            background_mask.detach(),
        )

    @staticmethod
    def _group_routing_inputs(
        sampled_queries: torch.Tensor,
        sampled_keys: torch.Tensor,
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        sampled_valid_mask: Optional[torch.Tensor],
        device: torch.device,
    ) -> QuarkGroupedRoutingInputs:
        """
        Normalize auxiliary sampled tensors to rank-3 row-grouped form.

        Args:
            sampled_queries: Sampled query vectors with rank 2 or 3.
            sampled_keys: Sampled key vectors with rank 2 or 3.
            sampled_batch_ids: Sampled batch IDs with rank 1 or 2.
            sampled_token_ids: Sampled flattened token IDs with rank 1 or 2.
            sampled_valid_mask: Optional sampled-token validity mask with rank 1 or 2.
            device: Device used for boolean masks.

        Returns:
            Grouped sampled tensors with an explicit active-row dimension.
        """
        grouped_queries: torch.Tensor = sampled_queries.unsqueeze(0) if sampled_queries.ndim == 2 else sampled_queries

        grouped_keys: torch.Tensor = sampled_keys.unsqueeze(0) if sampled_keys.ndim == 2 else sampled_keys

        grouped_batch_ids: torch.Tensor = (
            sampled_batch_ids.unsqueeze(0) if sampled_batch_ids.ndim == 1 else sampled_batch_ids
        ).to(device=device, dtype=torch.long)

        grouped_token_ids: torch.Tensor = (
            sampled_token_ids.unsqueeze(0) if sampled_token_ids.ndim == 1 else sampled_token_ids
        ).to(device=device, dtype=torch.long)

        grouped_valid_mask: torch.Tensor = (
            torch.ones_like(grouped_token_ids, dtype=torch.bool)
            if sampled_valid_mask is None
            else (sampled_valid_mask.unsqueeze(0) if sampled_valid_mask.ndim == 1 else sampled_valid_mask).to(
                device=device, dtype=torch.bool
            )
        )

        if grouped_queries.ndim != 3 or grouped_keys.ndim != 3:
            raise ValueError("sampled query/key tensors must be rank 2 or rank 3.")

        if grouped_batch_ids.ndim != 2 or grouped_token_ids.ndim != 2:
            raise ValueError("sampled batch/token ID tensors must be rank 1 or rank 2.")

        if grouped_batch_ids.shape != grouped_valid_mask.shape:
            raise ValueError("sampled batch IDs must match the sampled valid-mask shape.")

        if grouped_token_ids.shape != grouped_valid_mask.shape:
            raise ValueError("sampled token IDs must match the sampled valid-mask shape.")

        active_rows: torch.Tensor = grouped_valid_mask.any(dim=1)
        max_int: int = torch.iinfo(grouped_batch_ids.dtype).max
        min_int: int = torch.iinfo(grouped_batch_ids.dtype).min

        min_valid_batch_id: torch.Tensor = grouped_batch_ids.masked_fill(
            ~grouped_valid_mask,
            max_int,
        ).amin(dim=1)

        max_valid_batch_id: torch.Tensor = grouped_batch_ids.masked_fill(
            ~grouped_valid_mask,
            min_int,
        ).amax(dim=1)

        mixed_item_rows: torch.Tensor = active_rows & min_valid_batch_id.ne(max_valid_batch_id)

        if bool(mixed_item_rows.any().item()):
            raise ValueError(
                "Each QuARK auxiliary routing-loss row must contain valid samples "
                "from exactly one batch item. Mixed-item rows are not supported."
            )

        return QuarkGroupedRoutingInputs(
            queries=grouped_queries,
            keys=grouped_keys,
            batch_ids=grouped_batch_ids,
            token_ids=grouped_token_ids,
            valid_mask=grouped_valid_mask,
        )

    @staticmethod
    def _routing_valid_pair_mask(
        grouped_inputs: QuarkGroupedRoutingInputs,
    ) -> torch.Tensor:
        """
        Build the same-row, non-self valid-pair mask for the routing objective.

        Args:
            grouped_inputs: Rank-normalized sampled tensors.

        Returns:
            Boolean pair mask with shape `[active_rows, samples_per_batch, samples_per_batch]`.
        """
        valid_sample_pairs: torch.Tensor = grouped_inputs.valid_mask[:, :, None] & grouped_inputs.valid_mask[:, None, :]
        same_batch_pairs: torch.Tensor = grouped_inputs.batch_ids[:, :, None].eq(grouped_inputs.batch_ids[:, None, :])
        not_self_pairs: torch.Tensor = grouped_inputs.token_ids[:, :, None].ne(grouped_inputs.token_ids[:, None, :])
        return valid_sample_pairs & same_batch_pairs & not_self_pairs

    @staticmethod
    def alignment_uniformity_routing_loss(
        sampled_queries: torch.Tensor,
        sampled_keys: torch.Tensor,
        query_binary_logits: torch.Tensor,
        key_binary_logits: torch.Tensor,
        num_attn_heads: int,
        num_bits: int,
        attn_head_size: int,
        collision_temperature: float,
        uniformity_weight: float,
        eps: float,
        sampled_batch_ids: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        sampled_valid_mask: Optional[torch.Tensor] = None,
        num_batch_rows: Optional[int] = None,
        sampled_hard_bucket_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute the QuARK alignment-uniformity routing objective.

        Args:
            sampled_queries: Sampled query vectors with rank 2 or 3 and last dimension
                `num_attn_heads * attn_head_size`.
            sampled_keys: Sampled key vectors with the same layout as `sampled_queries`.
            query_binary_logits: Query routing logits with rank 3 and last dimension
                `num_attn_heads * num_bits`.
            key_binary_logits: Key-position routing logits with the same layout as `query_binary_logits`.
                For QuARK routing these come from the query projection of each key-position token, not from key vectors.
            num_attn_heads: Number of attention heads.
            num_bits: Number of binary code bits per attention head.
            attn_head_size: Per-head query/key dimension.
            collision_temperature: Positive temperature used for relaxed bit collision probabilities.
            uniformity_weight: Relative coefficient applied to the background collision uniformity penalty.
            eps: Numerical stability epsilon.
            sampled_batch_ids: Batch row IDs with shape `[batch_size, num_samples]`.
            sampled_token_ids: Original flattened token IDs with shape `[batch_size, num_samples]`; exact self-token
                pairs are excluded from dense teachers and random background pairs.
            sampled_valid_mask: Optional valid sampled-token mask with shape `[batch_size, num_samples]`.
            num_batch_rows: Optional original dense batch-row count used for active/dropped-row diagnostics.
            sampled_hard_bucket_ids: Optional hard bucket IDs from the executed sparse forward path with shape
                `[batch_size, num_attn_heads, num_samples]`. When present, hard uniformity diagnostics use these IDs
                rather than auxiliary training-mode routing logits.

        Returns:
            Scalar routing loss.
        """
        device: torch.device = sampled_queries.device
        zero: torch.Tensor = zero_loss(device=device)

        bucket_prior: torch.Tensor = torch.tensor(
            1.0 / float(2**num_bits),
            device=device,
            dtype=torch.float32,
        )

        grouped_inputs: QuarkGroupedRoutingInputs = QuarkAttention._group_routing_inputs(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
            device=device,
        )

        active_batch_size: int = grouped_inputs.queries.shape[0]
        samples_per_batch: int = grouped_inputs.queries.shape[1]

        if active_batch_size == 0 or samples_per_batch == 0:
            return zero

        expected_feature_dim: int = num_attn_heads * attn_head_size
        expected_sample_shape: Tuple[int, int, int] = (
            active_batch_size,
            samples_per_batch,
            expected_feature_dim,
        )

        if QuarkAttention._shape_tuple(grouped_inputs.queries) != expected_sample_shape:
            QuarkAttention._raise_shape_error(
                name="sampled_queries",
                expected=expected_sample_shape,
                actual=QuarkAttention._shape_tuple(grouped_inputs.queries),
            )

        if QuarkAttention._shape_tuple(grouped_inputs.keys) != expected_sample_shape:
            QuarkAttention._raise_shape_error(
                name="sampled_keys",
                expected=expected_sample_shape,
                actual=QuarkAttention._shape_tuple(grouped_inputs.keys),
            )

        expected_metadata_shape: Tuple[int, int] = (
            active_batch_size,
            samples_per_batch,
        )

        if QuarkAttention._shape_tuple(grouped_inputs.batch_ids) != (expected_metadata_shape):
            QuarkAttention._raise_shape_error(
                name="sampled_batch_ids",
                expected=expected_metadata_shape,
                actual=QuarkAttention._shape_tuple(grouped_inputs.batch_ids),
            )

        if QuarkAttention._shape_tuple(grouped_inputs.token_ids) != (expected_metadata_shape):
            QuarkAttention._raise_shape_error(
                name="sampled_token_ids",
                expected=expected_metadata_shape,
                actual=QuarkAttention._shape_tuple(grouped_inputs.token_ids),
            )

        if QuarkAttention._shape_tuple(grouped_inputs.valid_mask) != (expected_metadata_shape):
            QuarkAttention._raise_shape_error(
                name="sampled_valid_mask",
                expected=expected_metadata_shape,
                actual=QuarkAttention._shape_tuple(grouped_inputs.valid_mask),
            )

        grouped_query_binary_logits: torch.Tensor = (
            query_binary_logits.unsqueeze(0) if query_binary_logits.ndim == 2 else query_binary_logits
        )

        grouped_key_binary_logits: torch.Tensor = (
            key_binary_logits.unsqueeze(0) if key_binary_logits.ndim == 2 else key_binary_logits
        )

        if grouped_query_binary_logits.ndim != 3 or grouped_key_binary_logits.ndim != 3:
            raise ValueError("routing logit tensors must be rank 2 or rank 3.")

        expected_logit_shape: Tuple[int, int, int] = (
            active_batch_size,
            samples_per_batch,
            num_attn_heads * num_bits,
        )

        if QuarkAttention._shape_tuple(grouped_query_binary_logits) != expected_logit_shape:
            QuarkAttention._raise_shape_error(
                name="query_binary_logits",
                expected=expected_logit_shape,
                actual=QuarkAttention._shape_tuple(grouped_query_binary_logits),
            )

        if QuarkAttention._shape_tuple(grouped_key_binary_logits) != expected_logit_shape:
            QuarkAttention._raise_shape_error(
                name="key_binary_logits",
                expected=expected_logit_shape,
                actual=QuarkAttention._shape_tuple(grouped_key_binary_logits),
            )

        grouped_hard_bucket_ids: Optional[torch.Tensor] = None

        if sampled_hard_bucket_ids is not None:
            grouped_hard_bucket_ids = sampled_hard_bucket_ids.to(
                device=device,
                dtype=torch.long,
            )

            expected_hard_bucket_shape: Tuple[int, int, int] = (
                active_batch_size,
                num_attn_heads,
                samples_per_batch,
            )

            if QuarkAttention._shape_tuple(grouped_hard_bucket_ids) != expected_hard_bucket_shape:
                QuarkAttention._raise_shape_error(
                    name="sampled_hard_bucket_ids",
                    expected=expected_hard_bucket_shape,
                    actual=QuarkAttention._shape_tuple(grouped_hard_bucket_ids),
                )

        valid_pair_mask: torch.Tensor = QuarkAttention._routing_valid_pair_mask(
            grouped_inputs=grouped_inputs,
        )

        expected_pair_mask_shape: Tuple[int, int, int] = (
            active_batch_size,
            samples_per_batch,
            samples_per_batch,
        )

        if QuarkAttention._shape_tuple(valid_pair_mask) != expected_pair_mask_shape:
            QuarkAttention._raise_shape_error(
                name="valid_pair_mask",
                expected=expected_pair_mask_shape,
                actual=QuarkAttention._shape_tuple(valid_pair_mask),
            )

        row_teacher: torch.Tensor
        column_teacher: torch.Tensor

        row_teacher, column_teacher = QuarkAttention._mutual_attention_teacher(
            sampled_queries=grouped_inputs.queries,
            sampled_keys=grouped_inputs.keys,
            num_attn_heads=num_attn_heads,
            attn_head_size=attn_head_size,
            valid_pair_mask=valid_pair_mask,
        )

        positive_mask: torch.Tensor
        positive_weights: torch.Tensor

        positive_mask, _, positive_weights = QuarkAttention._positive_edge_weights_from_mutual_teacher(
            row_teacher=row_teacher,
            column_teacher=column_teacher,
            valid_pair_mask=valid_pair_mask,
            eps=eps,
        )

        expected_objective_shape: Tuple[int, int, int, int] = (
            active_batch_size,
            num_attn_heads,
            samples_per_batch,
            samples_per_batch,
        )

        for tensor_name, tensor_value in (
            ("row_teacher", row_teacher),
            ("column_teacher", column_teacher),
            ("positive_mask", positive_mask),
            ("positive_weights", positive_weights),
        ):
            if QuarkAttention._shape_tuple(tensor_value) != expected_objective_shape:
                QuarkAttention._raise_shape_error(
                    name=tensor_name,
                    expected=expected_objective_shape,
                    actual=QuarkAttention._shape_tuple(tensor_value),
                )

        same_bucket_log_prob: torch.Tensor = QuarkAttention._same_bucket_log_prob_from_logits(
            query_binary_logits=grouped_query_binary_logits,
            key_binary_logits=grouped_key_binary_logits,
            num_attn_heads=num_attn_heads,
            num_bits=num_bits,
            temperature=collision_temperature,
            eps=eps,
        )

        if QuarkAttention._shape_tuple(same_bucket_log_prob) != expected_objective_shape:
            QuarkAttention._raise_shape_error(
                name="same_bucket_log_prob",
                expected=expected_objective_shape,
                actual=QuarkAttention._shape_tuple(same_bucket_log_prob),
            )

        same_bucket_prob: torch.Tensor = same_bucket_log_prob.exp().clamp(
            min=0.0,
            max=1.0,
        )

        alignment_loss: torch.Tensor = QuarkAttention._alignment_loss(
            positive_weights=positive_weights,
            same_bucket_log_prob=same_bucket_log_prob,
            eps=eps,
        )

        random_pair_mask: torch.Tensor = QuarkAttention._random_background_pair_mask(
            valid_sample_mask=grouped_inputs.valid_mask,
            valid_pair_mask=valid_pair_mask,
        )

        uniformity_loss: torch.Tensor
        random_collision_mean: torch.Tensor
        uniformity_eligible_mask: torch.Tensor
        uniformity_background_mask: torch.Tensor

        (
            uniformity_loss,
            random_collision_mean,
            uniformity_eligible_mask,
            uniformity_background_mask,
        ) = QuarkAttention._uniformity_loss(
            same_bucket_prob=same_bucket_prob,
            random_pair_mask=random_pair_mask,
            positive_mask=positive_mask,
            num_bits=num_bits,
            eps=eps,
        )

        routing_loss: torch.Tensor = alignment_loss + uniformity_weight * uniformity_loss

        if tensorboard_logger.should_record_step_summaries:
            record_routing_objective_diagnostics(
                bucket_prior=bucket_prior,
                alignment_loss=alignment_loss,
                uniformity_loss=uniformity_loss,
                scaled_uniformity_loss=uniformity_weight * uniformity_loss,
                routing_loss=routing_loss,
                row_teacher=row_teacher,
                positive_mask=positive_mask,
                positive_weights=positive_weights,
                same_bucket_prob=same_bucket_prob,
                same_bucket_hard_ids=grouped_hard_bucket_ids,
                uniformity_background_mask=uniformity_background_mask,
                random_collision_mean=random_collision_mean,
                uniformity_eligible_mask=uniformity_eligible_mask,
                active_batch_size=active_batch_size,
                num_batch_rows=num_batch_rows,
                eps=eps,
            )

        return routing_loss

    @staticmethod
    def calculate_buckets_from_bits(
        binary_bits: torch.Tensor,
        num_attn_heads: int,
        num_bits: int,
        bucket_bit_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Convert per-head boolean binary bits into integer bucket IDs.

        Args:
            binary_bits: Boolean tensor with shape `[batch_size, sequence_length, num_attn_heads * num_bits]`.
            num_attn_heads: Number of attention heads encoded in the last dimension.
            num_bits: Number of bits used for each attention head.
            bucket_bit_weights: Optional precomputed powers-of-two weights.

        Returns:
            Bucket IDs with shape `[batch_size, num_attn_heads, sequence_length]`.
        """
        binary_codes_01: torch.Tensor = binary_bits.int()

        # Reshape the codes to separate heads and bits. Shape goes from [batch, seq, 64] to
        # [batch, seq, num_heads, num_bits]
        reshaped_codes: torch.Tensor = binary_codes_01.view(
            binary_codes_01.shape[0],
            binary_codes_01.shape[1],
            num_attn_heads,
            num_bits,
        )

        powers_of_2: torch.Tensor = (
            2 ** torch.arange(num_bits, device=binary_codes_01.device)
            if bucket_bit_weights is None
            else bucket_bit_weights.to(device=binary_codes_01.device)
        )

        # Multiply and sum over the 'bits' dimension. Broadcasting multiplies [..., 8, 8] with [8].
        # The sum over the last dimension results in a shape of [batch, seq, num_heads].
        bucket_ids: torch.Tensor = (reshaped_codes * powers_of_2).sum(dim=-1)

        # Permute to get the shape expected by the attention mechanism: [batch, num_heads, seq_len]
        bucket_ids = bucket_ids.permute(0, 2, 1)
        return bucket_ids

    @staticmethod
    def _empty_auxiliary_samples(
        queries: torch.Tensor,
        keys: torch.Tensor,
        routing_source: torch.Tensor,
        samples_per_batch: int,
    ) -> QuarkAuxiliarySamples:
        """
        Create an empty auxiliary-sample result with stable rectangular shapes.

        Args:
            queries: Query tensor used to source device, dtype, and query/key feature size.
            keys: Key tensor used to source key dtype and device.
            routing_source: Routing-input tensor used to source routing dtype, device, and feature size.
            samples_per_batch: Rectangular sample width to preserve in the empty result.

        Returns:
            Empty `QuarkAuxiliarySamples` with zero active rows.
        """
        empty_query_key_shape: Tuple[int, int, int] = (
            0,
            samples_per_batch,
            queries.shape[-1],
        )

        empty_routing_shape: Tuple[int, int, int] = (
            0,
            samples_per_batch,
            routing_source.shape[-1],
        )

        empty_metadata_shape: Tuple[int, int] = (0, samples_per_batch)

        return QuarkAuxiliarySamples(
            sampled_queries=torch.empty(
                empty_query_key_shape,
                device=queries.device,
                dtype=queries.dtype,
            ),
            sampled_keys=torch.empty(
                empty_query_key_shape,
                device=keys.device,
                dtype=keys.dtype,
            ),
            sampled_routing_inputs=torch.empty(
                empty_routing_shape,
                device=routing_source.device,
                dtype=routing_source.dtype,
            ),
            sampled_batch_ids=torch.empty(
                empty_metadata_shape,
                device=queries.device,
                dtype=torch.long,
            ),
            sampled_token_ids=torch.empty(
                empty_metadata_shape,
                device=queries.device,
                dtype=torch.long,
            ),
            sampled_valid_mask=torch.empty(
                empty_metadata_shape,
                device=queries.device,
                dtype=torch.bool,
            ),
        )

    @staticmethod
    def _min_auxiliary_samples_per_item(
        num_samples: int,
        batch_size: int,
        min_samples_per_batch_item: Optional[int],
    ) -> int:
        """
        Resolve the per-row soft lower bound for auxiliary samples.

        Args:
            num_samples: Soft global sample target.
            batch_size: Number of batch rows before filtering ineligible rows.
            min_samples_per_batch_item: Optional configured per-row soft lower bound.

        Returns:
            Positive per-row soft lower bound.

        Raises:
            ValueError: If `num_samples` or the resolved per-row lower bound is not positive.
        """
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        min_samples_per_item: int = (
            min_samples_per_batch_item
            if min_samples_per_batch_item is not None
            else max(2, math.ceil(num_samples / max(batch_size, 1)))
        )

        if min_samples_per_item <= 0:
            raise ValueError("min_samples_per_batch_item must be positive.")

        return min_samples_per_item

    @staticmethod
    def _auxiliary_valid_mask(
        queries: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Resolve the token-validity mask used for auxiliary sampling.

        Args:
            queries: Query tensor with shape `[batch_size, sequence_length, features]`.
            attention_mask: Optional valid-token mask with shape `[batch_size, sequence_length]`.

        Returns:
            Boolean valid-token mask on the query tensor device.
        """
        if attention_mask is None:
            return torch.ones(
                queries.shape[0],
                queries.shape[1],
                device=queries.device,
                dtype=torch.bool,
            )

        return attention_mask.to(device=queries.device, dtype=torch.bool)

    @staticmethod
    def _auxiliary_sample_counts(
        valid_counts: torch.Tensor,
        num_samples: int,
        min_samples_per_item: int,
    ) -> QuarkAuxiliarySampleCounts:
        """
        Allocate auxiliary samples across eligible batch rows.

        Rows with fewer than two valid tokens are ineligible because they cannot form non-self query/key pairs. Eligible
        rows receive a target proportional to their valid-token count, with a per-row soft lower bound and a cap at the
        row's valid-token count. The maximum per-row target becomes the rectangular sample width for the batch.

        Args:
            valid_counts: Valid-token counts with shape `[batch_size]`.
            num_samples: Soft global sample target.
            min_samples_per_item: Per-row soft lower bound.

        Returns:
            Eligible-row mask, per-eligible-row sample counts, and rectangular sample width.
        """
        eligible_rows: torch.Tensor = valid_counts.ge(2)

        if not bool(eligible_rows.any().item()):
            return QuarkAuxiliarySampleCounts(
                eligible_rows=eligible_rows,
                samples_per_item=torch.empty(
                    0,
                    device=valid_counts.device,
                    dtype=torch.long,
                ),
                samples_per_batch=min_samples_per_item,
            )

        eligible_valid_counts: torch.Tensor = valid_counts[eligible_rows]

        proportional_targets: torch.Tensor = torch.ceil(
            eligible_valid_counts.to(dtype=torch.float32)
            * float(num_samples)
            / eligible_valid_counts.sum().clamp_min(1).to(dtype=torch.float32)
        ).to(dtype=torch.long)

        samples_per_item: torch.Tensor = torch.minimum(
            eligible_valid_counts,
            torch.maximum(
                proportional_targets,
                torch.full_like(eligible_valid_counts, min_samples_per_item),
            ),
        )

        return QuarkAuxiliarySampleCounts(
            eligible_rows=eligible_rows,
            samples_per_item=samples_per_item,
            samples_per_batch=int(samples_per_item.max().item()),
        )

    @staticmethod
    def _sample_auxiliary_sequence_indices(
        eligible_valid_mask: torch.Tensor,
        samples_per_batch: int,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """
        Sample unique valid sequence positions for each eligible row.

        Args:
            eligible_valid_mask: Valid-token mask for eligible rows with shape `[active_rows, sequence_length]`.
            samples_per_batch: Rectangular number of positions to select per row.
            generator: Optional random-number generator used for reproducible sampling.

        Returns:
            Selected sequence indices with shape `[active_rows, samples_per_batch]`.
        """
        random_scores: torch.Tensor = torch.rand(
            eligible_valid_mask.shape,
            device=eligible_valid_mask.device,
            generator=generator,
        )

        random_scores = random_scores.masked_fill(
            ~eligible_valid_mask,
            torch.finfo(random_scores.dtype).min,
        )

        selected_seq_indices: torch.Tensor

        _, selected_seq_indices = torch.topk(
            random_scores,
            k=samples_per_batch,
            dim=1,
            largest=True,
            sorted=True,
        )

        return selected_seq_indices

    @staticmethod
    def _gather_auxiliary_samples(
        queries: torch.Tensor,
        keys: torch.Tensor,
        routing_source: torch.Tensor,
        valid_mask: torch.Tensor,
        sample_counts: QuarkAuxiliarySampleCounts,
        selected_seq_indices: torch.Tensor,
    ) -> QuarkAuxiliarySamples:
        """
        Gather aligned query, key, routing, and metadata tensors for sampled positions.

        Args:
            queries: Query tensor with shape `[batch_size, sequence_length, query_features]`.
            keys: Key tensor with shape `[batch_size, sequence_length, query_features]`.
            routing_source: Routing-input tensor with shape `[batch_size, sequence_length, routing_features]`.
            valid_mask: Valid-token mask with shape `[batch_size, sequence_length]`.
            sample_counts: Per-row allocation returned by `_auxiliary_sample_counts`.
            selected_seq_indices: Sampled sequence indices for eligible rows.

        Returns:
            Aligned auxiliary sample tensors and valid-slot metadata.
        """
        batch_size: int
        sequence_length: int
        features: int
        batch_size, sequence_length, features = queries.shape
        routing_features: int = routing_source.shape[-1]
        samples_per_batch: int = sample_counts.samples_per_batch

        eligible_queries: torch.Tensor = queries[sample_counts.eligible_rows]
        eligible_keys: torch.Tensor = keys[sample_counts.eligible_rows]

        eligible_routing_inputs: torch.Tensor = routing_source[sample_counts.eligible_rows]

        eligible_valid_mask: torch.Tensor = valid_mask[sample_counts.eligible_rows]

        eligible_batch_ids: torch.Tensor = torch.arange(
            batch_size,
            device=queries.device,
            dtype=torch.long,
        )[sample_counts.eligible_rows]

        gather_indices: torch.Tensor = selected_seq_indices.unsqueeze(-1).expand(
            eligible_queries.shape[0],
            samples_per_batch,
            features,
        )

        routing_gather_indices: torch.Tensor = selected_seq_indices.unsqueeze(-1).expand(
            eligible_routing_inputs.shape[0],
            samples_per_batch,
            routing_features,
        )

        sampled_queries: torch.Tensor = eligible_queries.gather(
            dim=1,
            index=gather_indices,
        )

        sampled_keys: torch.Tensor = eligible_keys.gather(
            dim=1,
            index=gather_indices,
        )

        sampled_routing_inputs: torch.Tensor = eligible_routing_inputs.gather(
            dim=1,
            index=routing_gather_indices,
        )

        sampled_batch_ids: torch.Tensor = eligible_batch_ids[:, None].expand(
            eligible_queries.shape[0],
            samples_per_batch,
        )

        sampled_token_ids: torch.Tensor = sampled_batch_ids * sequence_length + selected_seq_indices

        sampled_valid_mask: torch.Tensor = eligible_valid_mask.gather(
            dim=1,
            index=selected_seq_indices,
        )

        sample_slot_ids: torch.Tensor = torch.arange(
            samples_per_batch,
            device=queries.device,
            dtype=torch.long,
        )

        sampled_valid_mask = sampled_valid_mask & sample_slot_ids.unsqueeze(0).lt(
            sample_counts.samples_per_item[:, None]
        )

        return QuarkAuxiliarySamples(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_routing_inputs=sampled_routing_inputs,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
        )

    @staticmethod
    def sample_qk_pairs_from_batch(
        queries: torch.Tensor,
        keys: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        num_samples: int = 100,
        min_samples_per_batch_item: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        routing_inputs: Optional[torch.Tensor] = None,
    ) -> QuarkAuxiliarySamples:
        """
        Sample aligned query/key pairs independently from each eligible batch row.

        `num_samples` is a soft global target for the total auxiliary sample budget. `min_samples_per_batch_item` is an
        optional soft per-batch-item floor. Each eligible batch item receives a sample target proportional to its valid
        token count, with the floor applied and the result capped by that item's valid tokens. Batch items with fewer
        samples than the largest target in the current batch are padded with invalid sample slots, while batch items
        with fewer than two valid tokens are excluded because they cannot form non-self auxiliary pairs. This keeps the
        downstream dense target shape rectangular without materializing cross-item query/key pairs.

        Args:
            queries: Batch of queries.
            keys: Batch of keys.
            attention_mask: Batch of attention masks.
            num_samples: Soft global aligned query/key sample budget per QuARK layer.
            min_samples_per_batch_item: Optional soft lower bound on unique valid tokens sampled from each eligible
                batch item.
            generator: Optional random-number generator used for sampling indices.
            routing_inputs: Optional per-token routing inputs to sample using the same aligned row-local indices.

        Returns:
            Sampled aligned queries, keys, batch IDs, token IDs, and valid-sample mask.
        """
        batch_size: int
        sequence_length: int
        batch_size, sequence_length, _ = queries.shape

        routing_source: torch.Tensor = queries if routing_inputs is None else routing_inputs

        if routing_source.shape[:2] != queries.shape[:2]:
            raise ValueError("routing_inputs must match the query batch and sequence axes.")

        min_samples_per_item: int = QuarkAttention._min_auxiliary_samples_per_item(
            num_samples=num_samples,
            batch_size=batch_size,
            min_samples_per_batch_item=min_samples_per_batch_item,
        )

        if batch_size == 0 or sequence_length == 0:
            return QuarkAttention._empty_auxiliary_samples(
                queries=queries,
                keys=keys,
                routing_source=routing_source,
                samples_per_batch=min_samples_per_item,
            )

        valid_mask: torch.Tensor = QuarkAttention._auxiliary_valid_mask(
            queries=queries,
            attention_mask=attention_mask,
        )

        valid_counts: torch.Tensor = valid_mask.sum(dim=1)

        sample_counts: QuarkAuxiliarySampleCounts = QuarkAttention._auxiliary_sample_counts(
            valid_counts=valid_counts,
            num_samples=num_samples,
            min_samples_per_item=min_samples_per_item,
        )

        if sample_counts.samples_per_item.numel() == 0:
            return QuarkAttention._empty_auxiliary_samples(
                queries=queries,
                keys=keys,
                routing_source=routing_source,
                samples_per_batch=sample_counts.samples_per_batch,
            )

        selected_seq_indices: torch.Tensor = QuarkAttention._sample_auxiliary_sequence_indices(
            eligible_valid_mask=valid_mask[sample_counts.eligible_rows],
            samples_per_batch=sample_counts.samples_per_batch,
            generator=generator,
        )

        return QuarkAttention._gather_auxiliary_samples(
            queries=queries,
            keys=keys,
            routing_source=routing_source,
            valid_mask=valid_mask,
            sample_counts=sample_counts,
            selected_seq_indices=selected_seq_indices,
        )

    @staticmethod
    def _get_bucket_idx_and_undo_idx(
        bucket_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return stable bucket-sorted indices and inverse indices.
        """
        return get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
            buckets=bucket_ids,
            stable_sort=True,
        )

    def _project_qkv_and_maybe_sample(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        skip_auxiliary_sampling: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Project hidden states to query, key, and value tensors and optionally collect auxiliary samples.

        Args:
            hidden_states: Input hidden states with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional valid-position mask used to avoid sampling padded tokens.
            skip_auxiliary_sampling: Whether to leave existing sampled pairs untouched.

        Returns:
            Tuple of query, key, and value vectors with shape `[batch_size, sequence_length, hidden_size]`.
        """
        qkv_vectors: torch.Tensor = self.qkv_transform(hidden_states)

        query_vectors: torch.Tensor
        key_vectors: torch.Tensor
        value_vectors: torch.Tensor

        query_vectors, key_vectors, value_vectors = qkv_vectors.split(
            (
                self.query_key_all_head_size,
                self.query_key_all_head_size,
                self.value_all_head_size,
            ),
            dim=-1,
        )

        if skip_auxiliary_sampling:
            return query_vectors, key_vectors, value_vectors

        auxiliary_samples: QuarkAuxiliarySamples = self.sample_qk_pairs_from_batch(
            queries=query_vectors,
            keys=key_vectors,
            attention_mask=attention_mask,
            num_samples=self.num_samples,
            min_samples_per_batch_item=self.min_samples_per_batch_item,
            generator=self._get_aux_sampling_generator(device=query_vectors.device),
            routing_inputs=query_vectors,
        )

        self._advance_aux_sampling_state()

        if self.auxiliary_detach_samples:
            sampled_queries = auxiliary_samples.sampled_queries.detach()
            sampled_keys = auxiliary_samples.sampled_keys.detach()
            sampled_routing_inputs = auxiliary_samples.sampled_routing_inputs.detach()
        else:
            sampled_queries = auxiliary_samples.sampled_queries
            sampled_keys = auxiliary_samples.sampled_keys
            sampled_routing_inputs = auxiliary_samples.sampled_routing_inputs

        self.sampled_queries = sampled_queries
        self.sampled_keys = sampled_keys
        self.sampled_routing_inputs = sampled_routing_inputs
        self.sampled_batch_ids = auxiliary_samples.sampled_batch_ids.detach()
        self.sampled_token_ids = auxiliary_samples.sampled_token_ids.detach()
        self.sampled_valid_mask = auxiliary_samples.sampled_valid_mask.detach()
        self.sampled_num_batch_rows = query_vectors.shape[0]
        self.sampled_full_bucket_ids = None
        self.sampled_forward_bucket_ids = None
        self.sampled_forward_valid_bucket_counts = None
        self.sampled_token_id_sequence_length = None

        return query_vectors, key_vectors, value_vectors

    def _pad_qkv_and_attention_mask(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> QuarkPaddedInputs:
        """
        Pad projected Q/K/V tensors to a whole number of sorted chunks.

        The sparse chunk path requires the sequence length to be divisible by `chunk_length`. Padding is internal to
        QuARK attention: padded tokens are marked invalid in the returned mask and are trimmed from the final output.
        When no caller mask is supplied and padding is needed, a valid mask is created for the original tokens so padded
        positions can be excluded downstream.

        Args:
            query_vectors: Query projections with shape `[batch_size, sequence_length, hidden_size]`.
            key_vectors: Key projections with shape `[batch_size, sequence_length, hidden_size]`.
            value_vectors: Value projections with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional valid-token mask with shape `[batch_size, sequence_length]`.

        Returns:
            Padded projections, padded attention mask, and the number of appended padding tokens.
        """
        sequence_length: int = query_vectors.shape[1]

        pad_length: int = (self.chunk_length - (sequence_length % self.chunk_length)) % self.chunk_length

        if pad_length == 0:
            return QuarkPaddedInputs(
                query_vectors=query_vectors,
                key_vectors=key_vectors,
                value_vectors=value_vectors,
                attention_mask=attention_mask,
                pad_length=0,
            )

        batch_size: int = query_vectors.shape[0]

        padded_query_vectors: torch.Tensor = torch.cat(
            [
                query_vectors,
                query_vectors.new_zeros(
                    batch_size,
                    pad_length,
                    query_vectors.shape[-1],
                ),
            ],
            dim=1,
        )

        padded_key_vectors: torch.Tensor = torch.cat(
            [
                key_vectors,
                key_vectors.new_zeros(
                    batch_size,
                    pad_length,
                    key_vectors.shape[-1],
                ),
            ],
            dim=1,
        )

        padded_value_vectors: torch.Tensor = torch.cat(
            [
                value_vectors,
                value_vectors.new_zeros(
                    batch_size,
                    pad_length,
                    value_vectors.shape[-1],
                ),
            ],
            dim=1,
        )

        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size,
                sequence_length,
                device=query_vectors.device,
                dtype=torch.bool,
            )

        padded_attention_mask: torch.Tensor = torch.cat(
            [
                attention_mask.to(torch.bool),
                torch.zeros(
                    attention_mask.shape[0],
                    pad_length,
                    device=attention_mask.device,
                    dtype=torch.bool,
                ),
            ],
            dim=1,
        )

        return QuarkPaddedInputs(
            query_vectors=padded_query_vectors,
            key_vectors=padded_key_vectors,
            value_vectors=padded_value_vectors,
            attention_mask=padded_attention_mask,
            pad_length=pad_length,
        )

    def _split_qkv_heads(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
    ) -> QuarkHeadInputs:
        """
        Split projected Q/K/V tensors into attention heads.

        Args:
            query_vectors: Query projections with shape `[batch_size, sequence_length, hidden_size]`.
            key_vectors: Key projections with shape `[batch_size, sequence_length, hidden_size]`.
            value_vectors: Value projections with shape `[batch_size, sequence_length, hidden_size]`.

        Returns:
            Head-split query, key, and value tensors.
        """
        return QuarkHeadInputs(
            query_vectors=split_hidden_size_dim(
                x=query_vectors,
                num_attn_heads=self.num_attn_heads,
                attn_head_size=self.query_key_attn_head_size,
            ),
            key_vectors=split_hidden_size_dim(
                x=key_vectors,
                num_attn_heads=self.num_attn_heads,
                attn_head_size=self.query_key_attn_head_size,
            ),
            value_vectors=split_hidden_size_dim(
                x=value_vectors,
                num_attn_heads=self.num_attn_heads,
                attn_head_size=self.value_attn_head_size,
            ),
        )

    def _store_auxiliary_sort_metadata(
        self,
        *,
        bucket_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        original_sequence_length: int,
        skip_auxiliary_sampling: bool,
        collect_controller_metadata: bool,
    ) -> None:
        """
        Store bucket metadata consumed by auxiliary controller/diagnostics.

        Args:
            bucket_ids: Primary hard bucket IDs with shape `[batch_size, heads, padded_sequence_length]`.
            attention_mask: Optional padded valid-token mask with shape `[batch_size, padded_sequence_length]`.
            original_sequence_length: Sequence length before internal padding.
            skip_auxiliary_sampling: Whether this forward intentionally skipped auxiliary sample collection.
            collect_controller_metadata: Whether to gather sampled executed buckets and true valid-token counts for an
                automatic uniformity-controller update.
        """
        if skip_auxiliary_sampling or self.sampled_queries is None:
            return

        if collect_controller_metadata and (
            self.sampled_batch_ids is not None
            and self.sampled_token_ids is not None
            and self.sampled_valid_mask is not None
        ):
            sampled_batch_ids: torch.Tensor = self.sampled_batch_ids.to(
                device=bucket_ids.device,
                dtype=torch.long,
            )

            sampled_token_ids: torch.Tensor = self.sampled_token_ids.to(
                device=bucket_ids.device,
                dtype=torch.long,
            )

            sampled_seq_ids: torch.Tensor = sampled_token_ids - (sampled_batch_ids * original_sequence_length)

            sampled_seq_ids = sampled_seq_ids.clamp(
                min=0,
                max=bucket_ids.shape[-1] - 1,
            )

            self.sampled_forward_bucket_ids = (
                bucket_ids.permute(0, 2, 1)[
                    sampled_batch_ids,
                    sampled_seq_ids,
                ]
                .permute(0, 2, 1)
                .detach()
            )

            sampled_valid_mask: torch.Tensor = self.sampled_valid_mask.to(
                device=bucket_ids.device,
                dtype=torch.bool,
            )

            max_int: int = torch.iinfo(sampled_batch_ids.dtype).max

            valid_row_batch_ids: torch.Tensor = sampled_batch_ids.masked_fill(
                ~sampled_valid_mask,
                max_int,
            ).amin(dim=1)

            valid_row_batch_ids = valid_row_batch_ids.clamp(
                min=0,
                max=bucket_ids.shape[0] - 1,
            )

            if attention_mask is None:
                valid_token_counts = torch.full(
                    (bucket_ids.shape[0],),
                    original_sequence_length,
                    device=bucket_ids.device,
                    dtype=torch.long,
                )
            else:
                valid_token_counts = attention_mask.to(
                    device=bucket_ids.device,
                    dtype=torch.bool,
                ).sum(dim=-1)

            self.sampled_forward_valid_bucket_counts = (
                valid_token_counts[valid_row_batch_ids, None].expand(-1, self.num_attn_heads).detach()
            )

        if tensorboard_logger.should_record_step_summaries:
            self.sampled_full_bucket_ids = bucket_ids.detach()

        self.sampled_token_id_sequence_length = original_sequence_length

    def _apply_head_mask(
        self,
        out_vectors: torch.Tensor,
        head_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Apply an optional multiplicative head mask to attention output.

        Args:
            out_vectors: Attention output with an explicit head dimension.
            head_mask: Optional head mask in an encoder-compatible shape.

        Returns:
            Head-masked output, or the original tensor when no mask is supplied.
        """
        if head_mask is None:
            return out_vectors

        reshaped_head_mask: Optional[torch.Tensor] = reshape_head_mask_for_attention(
            head_mask=head_mask,
            target=out_vectors,
        )

        assert reshaped_head_mask is not None
        return out_vectors * reshaped_head_mask

    def _finish_attention_output(
        self,
        out_vectors: torch.Tensor,
        bucket_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        original_sequence_length: int,
    ) -> QuarkAttentionOutput:
        """
        Merge heads, mask padding, trim internal padding, and package output.

        Args:
            out_vectors: Head-split output with shape `[batch_size, heads, sequence_length, value_head_size]`.
            bucket_ids: Hard bucket IDs with shape `[batch_size, heads, sequence_length]`.
            attention_mask: Optional valid-token mask including internal padding.
            original_sequence_length: Sequence length before internal padding.

        Returns:
            Final QuARK attention output with internal padding removed.
        """
        merged_out_vectors: torch.Tensor = merge_hidden_size_dims(
            out_vectors, self.num_attn_heads, self.value_attn_head_size
        )

        if attention_mask is not None:
            merged_out_vectors = merged_out_vectors * attention_mask.unsqueeze(-1).type_as(merged_out_vectors)

        output_bucket_ids: torch.Tensor = bucket_ids[:, :, :original_sequence_length]

        return QuarkAttentionOutput(
            hidden_states=merged_out_vectors[:, :original_sequence_length],
            buckets=output_bucket_ids,
        )

    def _resolve_bucket_ids(
        self,
        routing_inputs: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        buckets: Optional[torch.Tensor],
        original_sequence_length: int,
        pad_length: int,
    ) -> torch.Tensor:
        """
        Resolve QuARK bucket IDs from cached buckets or from raw encoder logits.

        Args:
            routing_inputs: Routing inputs, including any internal sequence padding.
            attention_mask: Optional valid-position mask, including any internal sequence padding.
            buckets: Optional cached bucket IDs from the original reversible forward pass.
            original_sequence_length: Sequence length before internal padding.
            pad_length: Number of internally padded positions.

        Returns:
            Bucket IDs with shape `[batch_size, num_attn_heads, padded_sequence_length]`.

        Raises:
            ValueError: If cached buckets do not match the original or padded sequence length.
        """
        padded_sequence_length: int = routing_inputs.shape[1]

        if buckets is not None:
            bucket_ids: torch.Tensor = buckets.to(
                device=routing_inputs.device,
                dtype=torch.long,
            )

            if bucket_ids.shape[-1] == original_sequence_length and pad_length > 0:
                bucket_ids = torch.cat(
                    [
                        bucket_ids,
                        bucket_ids.new_full(
                            (
                                bucket_ids.shape[0],
                                bucket_ids.shape[1],
                                pad_length,
                            ),
                            2**self.num_bits,
                        ),
                    ],
                    dim=-1,
                )
            elif bucket_ids.shape[-1] != padded_sequence_length:
                raise ValueError("Cached QuARK buckets must match the original or internally padded sequence length.")
        else:
            routing_training_states: List[Tuple[nn.Module, bool]] = self._capture_training_states((self.quark_encoder,))

            self.quark_encoder.eval()

            try:
                with torch.no_grad():
                    with torch.autocast(device_type=routing_inputs.device.type, enabled=False):
                        routing_inputs_detached: torch.Tensor = routing_inputs.detach().float()

                        binary_logits: torch.Tensor = self.quark_encoder(routing_inputs_detached)

                        del routing_inputs_detached

                        routing_bits: torch.Tensor = binary_logits.gt(0.0)

                        bucket_ids = self.calculate_buckets_from_bits(
                            binary_bits=routing_bits,
                            num_attn_heads=self.num_attn_heads,
                            num_bits=self.num_bits,
                            bucket_bit_weights=self.bucket_bit_weights_tensor,
                        )

                        del binary_logits, routing_bits

                    if attention_mask is not None:
                        valid_bucket_mask: torch.Tensor = attention_mask.to(torch.bool)[:, None, :].expand(
                            bucket_ids.shape
                        )

                        sentinel_bucket_id: torch.Tensor = bucket_ids.new_full(
                            (),
                            2**self.num_bits,
                        )

                        bucket_ids = torch.where(
                            valid_bucket_mask,
                            bucket_ids,
                            sentinel_bucket_id,
                        )
            finally:
                self._restore_training_states(states=routing_training_states)

        self.reversible_bucket_ids = bucket_ids
        return bucket_ids

    def _chunk_summary_attention_context(
        self,
        query_chunks: torch.Tensor,
        key_chunks: torch.Tensor,
        value_chunks: torch.Tensor,
        query_bucket_idx_chunked: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Compute one cross-chunk SDPA context vector per sorted chunk.

        Padded tokens do not contribute to summaries. The context remains in sorted chunk order for broadcasting
        over tokens in the same chunk before reverse-sorting back to sequence order.

        Args:
            query_chunks: Sorted query vectors shaped `[batch_size, num_heads, num_chunks, chunk_length, query_dim]`.
            key_chunks: Sorted key vectors with shape `[batch_size, num_heads, num_chunks, chunk_length, query_dim]`.
            value_chunks: Sorted value vectors shaped `[batch_size, num_heads, num_chunks, chunk_length, value_dim]`.
            query_bucket_idx_chunked: Chunked sorted sequence indices shaped
                `[batch_size, num_heads, num_chunks, chunk_length]`.
            attention_mask: Optional valid-token mask with shape `[batch_size, sequence_length]`.
            dropout_p: Dropout probability passed through to summary SDPA.

        Returns:
            Summary context vectors with shape `[batch_size, num_heads, num_chunks, value_dim]`.

        Raises:
            ValueError: If `query_chunks` does not have the expected rank.
        """
        if query_chunks.ndim != 5:
            raise ValueError("query_chunks must have shape `[batch, heads, chunks, chunk, dim]`.")

        batch_size: int
        num_heads: int
        num_chunks: int
        query_dim: int
        batch_size, num_heads, num_chunks, _, query_dim = query_chunks.shape

        if attention_mask is None:
            valid_token_mask: torch.Tensor = torch.ones(
                query_chunks.shape[:-1],
                device=query_chunks.device,
                dtype=torch.bool,
            )
        else:
            computed_valid_token_mask: Optional[torch.Tensor] = self._compute_attn_mask(
                key_value_bucket_idx=query_bucket_idx_chunked,
                attention_mask=attention_mask,
            )

            assert computed_valid_token_mask is not None
            valid_token_mask = computed_valid_token_mask.squeeze(-2)

        valid_token_weights: torch.Tensor = valid_token_mask.unsqueeze(-1).to(dtype=query_chunks.dtype)
        valid_counts: torch.Tensor = valid_token_weights.sum(dim=-2).clamp_min(1.0)
        summary_queries: torch.Tensor = (query_chunks * valid_token_weights).sum(dim=-2) / valid_counts
        summary_keys: torch.Tensor = (key_chunks * valid_token_weights).sum(dim=-2) / valid_counts
        summary_values: torch.Tensor = (value_chunks * valid_token_weights).sum(dim=-2) / valid_counts
        valid_chunks: torch.Tensor = valid_token_mask.any(dim=-1)

        sdpa_query_vectors: torch.Tensor = summary_queries.reshape(
            batch_size * num_heads,
            1,
            num_chunks,
            query_dim,
        )

        sdpa_key_vectors: torch.Tensor = summary_keys.reshape(
            batch_size * num_heads,
            1,
            num_chunks,
            query_dim,
        )

        sdpa_value_vectors: torch.Tensor = summary_values.reshape(
            batch_size * num_heads,
            1,
            num_chunks,
            self.value_attn_head_size,
        )

        chunk_mask: torch.Tensor = valid_chunks[:, :, None, :].expand(
            batch_size,
            num_heads,
            num_chunks,
            num_chunks,
        )

        has_valid_chunk: torch.Tensor = valid_chunks.any(dim=-1, keepdim=True)[:, :, None, :]

        fallback_eye: torch.Tensor = torch.eye(
            num_chunks,
            device=query_chunks.device,
            dtype=torch.bool,
        ).view(1, 1, num_chunks, num_chunks)

        chunk_mask = torch.where(has_valid_chunk, chunk_mask, fallback_eye)

        sdpa_mask: torch.Tensor = chunk_mask.reshape(batch_size * num_heads, 1, num_chunks, num_chunks)

        summary_context: torch.Tensor = F.scaled_dot_product_attention(
            sdpa_query_vectors,
            sdpa_key_vectors,
            sdpa_value_vectors,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
        )

        summary_context = summary_context.reshape(
            batch_size,
            num_heads,
            num_chunks,
            self.value_attn_head_size,
        )

        summary_context = summary_context * valid_chunks.unsqueeze(-1).to(dtype=summary_context.dtype)

        return summary_context

    def _build_sorted_chunks(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
        sorted_bucket_idx: torch.Tensor,
    ) -> QuarkSortedChunks:
        """
        Gather head-split vectors by sort order and split them into local chunks.

        Args:
            query_vectors: Head-split query vectors with shape `[batch_size, heads, sequence_length, query_head_size]`.
            key_vectors: Head-split key vectors with shape `[batch_size, heads, sequence_length, query_head_size]`.
            value_vectors: Head-split value vectors with shape `[batch_size, heads, sequence_length, value_head_size]`.
            sorted_bucket_idx: Stable sort indices with shape `[batch_size, heads, sequence_length]`.

        Returns:
            Sorted chunk tensors and their adjacent-expanded key/value neighborhoods.
        """
        sorted_query_vectors: torch.Tensor = self._gather_by_expansion(
            vectors=query_vectors,
            idxs=sorted_bucket_idx,
            attn_head_size=self.query_key_attn_head_size,
        )

        sorted_key_vectors: torch.Tensor = self._gather_by_expansion(
            vectors=key_vectors,
            idxs=sorted_bucket_idx,
            attn_head_size=self.query_key_attn_head_size,
        )

        sorted_value_vectors: torch.Tensor = self._gather_by_expansion(
            vectors=value_vectors,
            idxs=sorted_bucket_idx,
            attn_head_size=self.value_attn_head_size,
        )

        query_chunks: torch.Tensor = self._split_seq_length_dim_to(
            vectors=sorted_query_vectors,
            dim_factor_1=-1,
            dim_factor_2=self.chunk_length,
            num_attn_heads=self.num_attn_heads,
            attn_head_size=self.query_key_attn_head_size,
        )

        key_chunks: torch.Tensor = self._split_seq_length_dim_to(
            vectors=sorted_key_vectors,
            dim_factor_1=-1,
            dim_factor_2=self.chunk_length,
            num_attn_heads=self.num_attn_heads,
            attn_head_size=self.query_key_attn_head_size,
        )

        value_chunks: torch.Tensor = self._split_seq_length_dim_to(
            vectors=sorted_value_vectors,
            dim_factor_1=-1,
            dim_factor_2=self.chunk_length,
            num_attn_heads=self.num_attn_heads,
            attn_head_size=self.value_attn_head_size,
        )

        adjacent_key_chunks: torch.Tensor = self._look_adjacent(
            vectors=key_chunks,
            num_chunks_before=self.num_chunks_before,
            num_chunks_after=self.num_chunks_after,
        )

        adjacent_value_chunks: torch.Tensor = self._look_adjacent(
            vectors=value_chunks,
            num_chunks_before=self.num_chunks_before,
            num_chunks_after=self.num_chunks_after,
        )

        query_bucket_idx_chunked: torch.Tensor = self._split_seq_length_dim_to(
            vectors=sorted_bucket_idx,
            dim_factor_1=-1,
            dim_factor_2=self.chunk_length,
            num_attn_heads=self.num_attn_heads,
        )

        key_value_bucket_idx_chunked: torch.Tensor = self._look_adjacent(
            vectors=query_bucket_idx_chunked,
            num_chunks_before=self.num_chunks_before,
            num_chunks_after=self.num_chunks_after,
        )

        return QuarkSortedChunks(
            query_chunks=query_chunks,
            key_chunks=key_chunks,
            value_chunks=value_chunks,
            adjacent_key_chunks=adjacent_key_chunks,
            adjacent_value_chunks=adjacent_value_chunks,
            query_bucket_idx_chunked=query_bucket_idx_chunked,
            key_value_bucket_idx_chunked=key_value_bucket_idx_chunked,
        )

    def _run_sorted_chunk_sdpa(
        self,
        query_chunks: torch.Tensor,
        key_chunks: torch.Tensor,
        value_chunks: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Run SDPA over already-sorted local chunk neighborhoods.

        Args:
            query_chunks: Query chunks with shape `[batch_size, heads, chunks, chunk_length, query_head_size]`.
            key_chunks: Adjacent-expanded key chunks shaped
                `[batch_size, heads, chunks, local_key_length, query_head_size]`.
            value_chunks: Adjacent-expanded value chunks shaped
                `[batch_size, heads, chunks, local_key_length, value_head_size]`.
            attention_mask: Optional local key-validity mask with shape
                `[batch_size, heads, chunks, 1, local_key_length]`.
            dropout_p: SDPA dropout probability.

        Returns:
            Local attention output with shape `[batch_size, heads, chunks, chunk_length, value_head_size]`.
        """
        batch_size: int
        num_heads: int
        num_chunks: int
        query_length: int
        attn_dim: int
        batch_size, num_heads, num_chunks, query_length, attn_dim = query_chunks.shape
        key_length: int = key_chunks.shape[-2]

        sdpa_batch_size: int = batch_size * num_heads * num_chunks
        sdpa_query_vectors: torch.Tensor = query_chunks.reshape(sdpa_batch_size, 1, query_length, attn_dim)
        sdpa_key_vectors: torch.Tensor = key_chunks.reshape(sdpa_batch_size, 1, key_length, attn_dim)

        sdpa_value_vectors: torch.Tensor = value_chunks.reshape(
            sdpa_batch_size, 1, key_length, self.value_attn_head_size
        )

        sdpa_mask: Optional[torch.Tensor] = (
            None if attention_mask is None else attention_mask.reshape(sdpa_batch_size, 1, 1, key_length)
        )

        out_vectors: torch.Tensor = F.scaled_dot_product_attention(
            sdpa_query_vectors,
            sdpa_key_vectors,
            sdpa_value_vectors,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
        )

        return out_vectors.reshape(
            batch_size,
            num_heads,
            num_chunks,
            query_length,
            self.value_attn_head_size,
        )

    def _add_chunk_summary_context(
        self,
        out_vectors: torch.Tensor,
        sorted_chunks: QuarkSortedChunks,
        attention_mask: Optional[torch.Tensor],
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Add the optional chunk-summary residual to sorted chunk output.

        Args:
            out_vectors: Local attention output with shape `[batch_size, heads, chunks, chunk_length, value_head_size]`.
            sorted_chunks: Sorted chunk tensors used to compute per-chunk summaries.
            attention_mask: Optional valid-token mask including internal padding.
            dropout_p: SDPA dropout probability for summary attention.

        Returns:
            Output with the chunk-summary residual added when the backend enables it.
        """
        if self.quark_attention_backend != "sorted_chunk_plus_chunk_summary":
            return out_vectors

        chunk_summary_context: torch.Tensor = self._chunk_summary_attention_context(
            query_chunks=sorted_chunks.query_chunks,
            key_chunks=sorted_chunks.key_chunks,
            value_chunks=sorted_chunks.value_chunks,
            query_bucket_idx_chunked=sorted_chunks.query_bucket_idx_chunked,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
        ).to(dtype=out_vectors.dtype)

        chunk_summary_gate: torch.Tensor = torch.sigmoid(self.chunk_summary_residual_gate_logit).to(
            device=out_vectors.device, dtype=out_vectors.dtype
        )

        out_vectors = out_vectors + chunk_summary_gate * chunk_summary_context.unsqueeze(-2)

        record_chunk_summary_residual_gate(
            layer_id=self.layer_id,
            chunk_summary_gate=chunk_summary_gate,
        )

        return out_vectors

    def _sorted_chunk_token_bucket_ids(
        self,
        bucket_ids: torch.Tensor,
        sorted_chunks: QuarkSortedChunks,
    ) -> torch.Tensor:
        """
        Gather hard bucket IDs into sorted chunk order.

        Args:
            bucket_ids: Hard bucket IDs with shape `[batch_size, heads, sequence_length]`.
            sorted_chunks: Sorted chunk tensors containing original token indices.

        Returns:
            Sorted hard bucket IDs with shape `[batch_size, heads, chunks, chunk_length]`.
        """
        flat_sorted_idx: torch.Tensor = sorted_chunks.query_bucket_idx_chunked.flatten(start_dim=2)

        sorted_bucket_ids: torch.Tensor = bucket_ids.gather(
            dim=2,
            index=flat_sorted_idx,
        )

        return sorted_bucket_ids.view_as(sorted_chunks.query_bucket_idx_chunked)

    def _bucket_summary_token_context(
        self,
        sorted_chunks: QuarkSortedChunks,
        sorted_token_bucket_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout_p: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute per-token bucket and global-bucket summary contexts in sorted chunk order.

        Args:
            sorted_chunks: Sorted chunk tensors from the normal sorted-chunk backend.
            sorted_token_bucket_ids: Hard bucket IDs aligned with `sorted_chunks.query_chunks`.
            attention_mask: Optional valid-token mask including internal padding.
            dropout_p: SDPA dropout probability for summary attention.

        Returns:
            Tuple of bucket-local and global-bucket summary contexts, each with shape
            `[batch_size, heads, chunks, chunk_length, value_head_size]`.
        """
        num_buckets: int = 2**self.num_bits

        if attention_mask is None:
            valid_token_mask: torch.Tensor = torch.ones(
                sorted_token_bucket_ids.shape,
                device=sorted_token_bucket_ids.device,
                dtype=torch.bool,
            )
        else:
            computed_valid_token_mask: Optional[torch.Tensor] = self._compute_attn_mask(
                key_value_bucket_idx=sorted_chunks.query_bucket_idx_chunked,
                attention_mask=attention_mask,
            )

            assert computed_valid_token_mask is not None
            valid_token_mask = computed_valid_token_mask.squeeze(-2)

        valid_token_mask = valid_token_mask & sorted_token_bucket_ids.lt(num_buckets)
        valid_token_weights: torch.Tensor = valid_token_mask.unsqueeze(-1).to(dtype=sorted_chunks.query_chunks.dtype)
        valid_counts: torch.Tensor = valid_token_weights.sum(dim=-2).clamp_min(1.0)
        summary_queries: torch.Tensor = (sorted_chunks.query_chunks * valid_token_weights).sum(dim=-2) / valid_counts
        summary_keys: torch.Tensor = (sorted_chunks.key_chunks * valid_token_weights).sum(dim=-2) / valid_counts
        summary_values: torch.Tensor = (sorted_chunks.value_chunks * valid_token_weights).sum(dim=-2) / valid_counts

        active_buckets: torch.Tensor
        start_chunks: torch.Tensor
        member_chunk_counts: torch.Tensor

        active_buckets, start_chunks, member_chunk_counts = self._bucket_chunk_ranges_from_sorted_tokens(
            sorted_token_bucket_ids=sorted_token_bucket_ids,
            valid_token_mask=valid_token_mask,
            num_buckets=num_buckets,
            chunk_length=sorted_chunks.query_chunks.shape[-2],
        )

        bucket_summaries: torch.Tensor = self._bucket_summary_by_chunk_context(
            summary_queries=summary_queries,
            summary_keys=summary_keys,
            summary_values=summary_values,
            active_buckets=active_buckets,
            start_chunks=start_chunks,
            member_chunk_counts=member_chunk_counts,
            dropout_p=dropout_p,
        )

        global_bucket_summaries: torch.Tensor = self._global_bucket_summary_context(
            bucket_summaries=bucket_summaries,
            active_buckets=active_buckets,
            dropout_p=dropout_p,
        )

        bucket_token_context: torch.Tensor = self._gather_bucket_context_for_tokens(
            bucket_context=bucket_summaries,
            sorted_token_bucket_ids=sorted_token_bucket_ids,
            valid_token_mask=valid_token_mask,
        )

        global_bucket_token_context: torch.Tensor = self._gather_bucket_context_for_tokens(
            bucket_context=global_bucket_summaries,
            sorted_token_bucket_ids=sorted_token_bucket_ids,
            valid_token_mask=valid_token_mask,
        )

        return bucket_token_context, global_bucket_token_context

    @staticmethod
    def _bucket_chunk_ranges_from_sorted_tokens(
        sorted_token_bucket_ids: torch.Tensor,
        valid_token_mask: torch.Tensor,
        num_buckets: int,
        chunk_length: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Infer contiguous sorted-chunk ranges touched by each primary bucket.

        This helper relies on the sorted-chunk backend invariant that valid tokens are sorted by primary bucket before
        chunking. Under that invariant, each bucket's valid tokens form one contiguous run in flattened sorted-token
        order, so the touched chunks are the inclusive range from the run's first chunk to its last chunk. Padding and
        sentinel bucket IDs must be masked out by `valid_token_mask`.

        Args:
            sorted_token_bucket_ids: Sorted and chunked hard bucket IDs shaped `[batch, heads, chunks, chunk_length]`.
            valid_token_mask: Valid non-sentinel token mask with shape `[batch, heads, chunks, chunk_length]`.
            num_buckets: Number of primary QuARK buckets.
            chunk_length: Number of tokens in each sorted chunk.

        Returns:
            Tuple `(active_buckets, start_chunks, member_chunk_counts)`, each with shape `[batch, heads, num_buckets]`.
            `start_chunks` is meaningful only where `active_buckets` is true; `member_chunk_counts` is zero for inactive
            buckets.
        """
        if chunk_length <= 0:
            raise ValueError("chunk_length must be positive.")

        flat_bucket_ids: torch.Tensor = sorted_token_bucket_ids.flatten(start_dim=2)
        flat_valid: torch.Tensor = valid_token_mask.flatten(start_dim=2).to(dtype=torch.long)

        safe_bucket_ids: torch.Tensor = flat_bucket_ids.clamp(
            min=0,
            max=max(0, num_buckets - 1),
        )

        bucket_token_counts: torch.Tensor = torch.zeros(
            *flat_bucket_ids.shape[:2],
            num_buckets,
            device=flat_bucket_ids.device,
            dtype=torch.long,
        )

        bucket_token_counts.scatter_add_(
            dim=2,
            index=safe_bucket_ids,
            src=flat_valid,
        )

        active_buckets: torch.Tensor = bucket_token_counts.gt(0)
        bucket_ends_exclusive: torch.Tensor = bucket_token_counts.cumsum(dim=-1)
        bucket_starts: torch.Tensor = bucket_ends_exclusive - bucket_token_counts
        bucket_ends: torch.Tensor = bucket_ends_exclusive - 1
        start_chunks: torch.Tensor = bucket_starts // chunk_length
        end_chunks: torch.Tensor = bucket_ends.clamp_min(0) // chunk_length

        member_chunk_counts: torch.Tensor = torch.where(
            active_buckets,
            end_chunks - start_chunks + 1,
            torch.zeros_like(bucket_token_counts),
        )

        return active_buckets, start_chunks, member_chunk_counts

    def _bucket_summary_by_chunk_context(
        self,
        summary_queries: torch.Tensor,
        summary_keys: torch.Tensor,
        summary_values: torch.Tensor,
        active_buckets: torch.Tensor,
        start_chunks: torch.Tensor,
        member_chunk_counts: torch.Tensor,
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Let packed bucket-local chunk-summary ranges attend within each bucket. Buckets touching one chunk skip SDPA
        because their bucket-local summary is the selected chunk value. Buckets touching multiple chunks are grouped
        into power-of-two padded-length bins so one unusually large bucket does not force all
        active buckets to use the same padded attention size.

        Args:
            summary_queries: Per-chunk query summaries with shape `[batch, heads, chunks, query_dim]`.
            summary_keys: Per-chunk key summaries with shape `[batch, heads, chunks, query_dim]`.
            summary_values: Per-chunk value summaries with shape `[batch, heads, chunks, value_dim]`.
            active_buckets: Active bucket mask with shape `[batch, heads, buckets]`.
            start_chunks: First sorted chunk touched by each bucket with shape `[batch, heads, buckets]`.
            member_chunk_counts: Contiguous chunks touched per bucket, shaped `[batch, heads, buckets]`.
            dropout_p: SDPA dropout probability.

        Returns:
            One bucket-conditioned summary per active bucket with shape `[batch, heads, buckets, value_dim]`.
        """
        batch_size: int
        num_heads: int
        num_chunks: int
        query_dim: int
        batch_size, num_heads, num_chunks, query_dim = summary_queries.shape
        num_buckets: int = active_buckets.shape[-1]

        active_bucket_rows: torch.Tensor = active_buckets & member_chunk_counts.gt(0)
        active_count: int = int(active_bucket_rows.sum().item())

        if active_count == 0:
            return summary_values.new_zeros(
                batch_size,
                num_heads,
                num_buckets,
                self.value_attn_head_size,
            )

        active_member_counts: torch.Tensor = member_chunk_counts[active_bucket_rows]
        active_group_indices: torch.Tensor = active_bucket_rows.nonzero(as_tuple=False)
        active_start_chunks: torch.Tensor = start_chunks[active_bucket_rows]

        bucket_summaries: torch.Tensor = summary_values.new_zeros(
            batch_size,
            num_heads,
            num_buckets,
            self.value_attn_head_size,
        )

        singleton_groups: torch.Tensor = active_member_counts.eq(1)

        if bool(singleton_groups.any().item()):
            singleton_indices: torch.Tensor = active_group_indices[singleton_groups]

            singleton_chunk_ids: torch.Tensor = active_start_chunks[singleton_groups].clamp(min=0, max=num_chunks - 1)

            singleton_values: torch.Tensor = summary_values[
                singleton_indices[:, 0],
                singleton_indices[:, 1],
                singleton_chunk_ids,
            ]

            if dropout_p > 0.0:
                keep_mask: torch.Tensor = torch.rand(
                    singleton_values.shape[:-1] + (1,),
                    device=singleton_values.device,
                ).ge(dropout_p)

                singleton_values = singleton_values * keep_mask.to(dtype=singleton_values.dtype) / (1.0 - dropout_p)

            bucket_summaries[
                singleton_indices[:, 0],
                singleton_indices[:, 1],
                singleton_indices[:, 2],
            ] = singleton_values

        multi_groups: torch.Tensor = active_member_counts.gt(1)

        if bool(multi_groups.any().item()):
            max_multi_chunks: int = int(active_member_counts[multi_groups].max().item())
            previous_bin_size: int = 1
            bin_size: int = 2

            while previous_bin_size < max_multi_chunks:
                bin_groups: torch.Tensor = (
                    multi_groups & active_member_counts.gt(previous_bin_size) & active_member_counts.le(bin_size)
                )

                if bool(bin_groups.any().item()):
                    bin_indices: torch.Tensor = active_group_indices[bin_groups]
                    bin_member_counts: torch.Tensor = active_member_counts[bin_groups]
                    bin_start_chunks: torch.Tensor = active_start_chunks[bin_groups]

                    packed_slot_ids: torch.Tensor = torch.arange(
                        bin_size,
                        device=summary_queries.device,
                    )

                    valid_packed_slots: torch.Tensor = packed_slot_ids.unsqueeze(0).lt(bin_member_counts.unsqueeze(1))

                    member_chunk_ids: torch.Tensor = bin_start_chunks.unsqueeze(1) + packed_slot_ids.unsqueeze(0)

                    safe_member_chunk_ids: torch.Tensor = member_chunk_ids.clamp(
                        min=0,
                        max=num_chunks - 1,
                    )

                    source_batch_ids: torch.Tensor = bin_indices[:, 0].unsqueeze(1)
                    source_head_ids: torch.Tensor = bin_indices[:, 1].unsqueeze(1)

                    packed_queries: torch.Tensor = summary_queries[
                        source_batch_ids,
                        source_head_ids,
                        safe_member_chunk_ids,
                    ]

                    packed_keys: torch.Tensor = summary_keys[
                        source_batch_ids,
                        source_head_ids,
                        safe_member_chunk_ids,
                    ]

                    packed_values: torch.Tensor = summary_values[
                        source_batch_ids,
                        source_head_ids,
                        safe_member_chunk_ids,
                    ]

                    packed_mask: torch.Tensor = valid_packed_slots[:, None, None, :]

                    packed_context: torch.Tensor = F.scaled_dot_product_attention(
                        packed_queries.unsqueeze(1),
                        packed_keys.unsqueeze(1),
                        packed_values.unsqueeze(1),
                        attn_mask=packed_mask,
                        dropout_p=dropout_p,
                    ).squeeze(1)

                    packed_weights: torch.Tensor = valid_packed_slots.unsqueeze(-1).to(dtype=packed_context.dtype)

                    pooled_context: torch.Tensor = (packed_context * packed_weights).sum(
                        dim=-2
                    ) / bin_member_counts.clamp_min(1).unsqueeze(-1).to(dtype=packed_context.dtype)

                    bucket_summaries[
                        bin_indices[:, 0],
                        bin_indices[:, 1],
                        bin_indices[:, 2],
                    ] = pooled_context

                previous_bin_size = bin_size
                bin_size *= 2

        return bucket_summaries

    def _global_bucket_summary_context(
        self,
        bucket_summaries: torch.Tensor,
        active_buckets: torch.Tensor,
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Let active bucket summaries attend globally across buckets.

        Args:
            bucket_summaries: Bucket summaries with shape `[batch, heads, buckets, value_dim]`.
            active_buckets: Active bucket mask with shape `[batch, heads, buckets]`.
            dropout_p: SDPA dropout probability.

        Returns:
            Globalized bucket summaries with shape `[batch, heads, buckets, value_dim]`.
        """
        batch_size: int
        num_heads: int
        num_buckets: int
        value_dim: int
        batch_size, num_heads, num_buckets, value_dim = bucket_summaries.shape

        sdpa_batch_size: int = batch_size * num_heads

        active_mask: torch.Tensor = active_buckets[:, :, None, :].expand(
            batch_size,
            num_heads,
            num_buckets,
            num_buckets,
        )

        has_active_bucket: torch.Tensor = active_buckets.any(dim=-1, keepdim=True)[:, :, None, :]

        fallback_eye: torch.Tensor = torch.eye(
            num_buckets,
            device=bucket_summaries.device,
            dtype=torch.bool,
        ).view(1, 1, num_buckets, num_buckets)

        active_mask = torch.where(has_active_bucket, active_mask, fallback_eye)

        context: torch.Tensor = F.scaled_dot_product_attention(
            bucket_summaries.reshape(sdpa_batch_size, 1, num_buckets, value_dim),
            bucket_summaries.reshape(sdpa_batch_size, 1, num_buckets, value_dim),
            bucket_summaries.reshape(sdpa_batch_size, 1, num_buckets, value_dim),
            attn_mask=active_mask.reshape(
                sdpa_batch_size,
                1,
                num_buckets,
                num_buckets,
            ),
            dropout_p=dropout_p,
        )

        context = context.reshape(batch_size, num_heads, num_buckets, value_dim)
        return context * active_buckets.unsqueeze(-1).to(dtype=context.dtype)

    def _gather_bucket_context_for_tokens(
        self,
        bucket_context: torch.Tensor,
        sorted_token_bucket_ids: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Gather per-bucket context back to each sorted token by its hard bucket ID.

        Args:
            bucket_context: Per-bucket context with shape `[batch, heads, buckets, value_dim]`.
            sorted_token_bucket_ids: Sorted hard bucket IDs with shape `[batch, heads, chunks, chunk_length]`.
            valid_token_mask: Valid non-sentinel token mask with shape `[batch, heads, chunks, chunk_length]`.

        Returns:
            Per-token context with shape `[batch, heads, chunks, chunk_length, value_dim]`.
        """
        num_buckets: int = bucket_context.shape[-2]

        safe_bucket_ids: torch.Tensor = sorted_token_bucket_ids.clamp(
            min=0,
            max=max(0, num_buckets - 1),
        )

        gather_index: torch.Tensor = safe_bucket_ids.unsqueeze(-1).expand(
            *safe_bucket_ids.shape,
            self.value_attn_head_size,
        )

        expanded_bucket_context: torch.Tensor = bucket_context[:, :, None, :, :].expand(
            bucket_context.shape[0],
            bucket_context.shape[1],
            safe_bucket_ids.shape[2],
            num_buckets,
            self.value_attn_head_size,
        )

        token_context: torch.Tensor = expanded_bucket_context.gather(
            dim=3,
            index=gather_index,
        )

        return token_context * valid_token_mask.unsqueeze(-1).to(dtype=token_context.dtype)

    def _add_bucket_summary_context(
        self,
        out_vectors: torch.Tensor,
        sorted_chunks: QuarkSortedChunks,
        bucket_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        dropout_p: float,
    ) -> torch.Tensor:
        """
        Add bucket-summary and global-bucket-summary residuals to sorted chunk output.

        Args:
            out_vectors: Local attention output with shape `[batch_size, heads, chunks, chunk_length, value_head_size]`.
            sorted_chunks: Sorted chunk tensors used by the normal sorted-chunk backend.
            bucket_ids: Hard bucket IDs with shape `[batch_size, heads, sequence_length]`.
            attention_mask: Optional valid-token mask including internal padding.
            dropout_p: SDPA dropout probability for summary attention.

        Returns:
            Output with bucket and global-bucket residuals added when the backend enables them.
        """
        if self.quark_attention_backend != "sorted_chunk_plus_bucket_summary_projected":
            return out_vectors

        sorted_token_bucket_ids: torch.Tensor = self._sorted_chunk_token_bucket_ids(
            bucket_ids=bucket_ids,
            sorted_chunks=sorted_chunks,
        )

        bucket_context: torch.Tensor
        global_bucket_context: torch.Tensor

        bucket_context, global_bucket_context = self._bucket_summary_token_context(
            sorted_chunks=sorted_chunks,
            sorted_token_bucket_ids=sorted_token_bucket_ids,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
        )

        bucket_context = bucket_context.to(dtype=out_vectors.dtype)
        global_bucket_context = global_bucket_context.to(dtype=out_vectors.dtype)

        assert self.bucket_global_summary_projection is not None

        summary_context: torch.Tensor = torch.cat(
            [bucket_context, global_bucket_context],
            dim=-1,
        )

        summary_delta: torch.Tensor = self.bucket_global_summary_projection(summary_context).to(dtype=out_vectors.dtype)

        summary_gate: torch.Tensor = torch.sigmoid(self.projected_bucket_summary_residual_gate_logit).to(
            device=out_vectors.device, dtype=out_vectors.dtype
        )

        record_projected_bucket_summary_residual_gate(
            layer_id=self.layer_id,
            projected_bucket_summary_gate=summary_gate,
        )

        return out_vectors + summary_gate * summary_delta

    def _run_sorted_chunk_forward(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
        bucket_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        head_mask: Optional[torch.Tensor],
        dropout_p: float,
        original_sequence_length: int,
    ) -> QuarkAttentionOutput:
        """
        Execute the sorted-chunk QuARK attention backend.

        Args:
            query_vectors: Head-split query vectors with shape `[batch_size, heads, sequence_length, query_head_size]`.
            key_vectors: Head-split key vectors with shape `[batch_size, heads, sequence_length, query_head_size]`.
            value_vectors: Head-split value vectors with shape `[batch_size, heads, sequence_length, value_head_size]`.
            bucket_ids: Primary hard bucket IDs with shape `[batch_size, heads, sequence_length]`.
            attention_mask: Optional valid-token mask including internal padding.
            head_mask: Optional multiplicative head mask.
            dropout_p: SDPA dropout probability.
            original_sequence_length: Sequence length before internal padding.

        Returns:
            Final QuARK attention output with internal padding removed.
        """
        sorted_bucket_idx: torch.Tensor
        undo_sorted_bucket_idx: torch.Tensor

        sorted_bucket_idx, undo_sorted_bucket_idx = self._get_bucket_idx_and_undo_idx(bucket_ids)

        sorted_chunks: QuarkSortedChunks = self._build_sorted_chunks(
            query_vectors=query_vectors,
            key_vectors=key_vectors,
            value_vectors=value_vectors,
            sorted_bucket_idx=sorted_bucket_idx,
        )

        mask: Optional[torch.Tensor] = self._compute_attn_mask(
            key_value_bucket_idx=sorted_chunks.key_value_bucket_idx_chunked,
            attention_mask=attention_mask,
        )

        out_vectors: torch.Tensor = self._run_sorted_chunk_sdpa(
            query_chunks=sorted_chunks.query_chunks,
            key_chunks=sorted_chunks.adjacent_key_chunks,
            value_chunks=sorted_chunks.adjacent_value_chunks,
            attention_mask=mask,
            dropout_p=dropout_p,
        )

        out_vectors = self._add_chunk_summary_context(
            out_vectors=out_vectors,
            sorted_chunks=sorted_chunks,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
        )

        out_vectors = self._add_bucket_summary_context(
            out_vectors=out_vectors,
            sorted_chunks=sorted_chunks,
            bucket_ids=bucket_ids,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
        )

        out_vectors = self._apply_head_mask(out_vectors=out_vectors, head_mask=head_mask)

        out_vectors = out_vectors.flatten(start_dim=2, end_dim=3)

        unsorted_out_vectors: torch.Tensor = ReverseSortVectors.apply(
            out_vectors,
            sorted_bucket_idx,
            undo_sorted_bucket_idx,
        )

        return self._finish_attention_output(
            out_vectors=unsorted_out_vectors,
            bucket_ids=bucket_ids,
            attention_mask=attention_mask,
            original_sequence_length=original_sequence_length,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        buckets: Optional[torch.Tensor] = None,
        skip_auxiliary_sampling: bool = False,
        collect_controller_metadata: bool = False,
    ) -> QuarkAttentionOutput:
        """
        Run QuARK attention over content-derived Q/K/V projections.

        Bucket routing is derived from the configured routing input. Keys and values participate in local attention
        after the routing-derived buckets determine each token's sorted chunk neighborhood.

        Args:
            hidden_states: Input hidden states with shape '[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean mask with shape `[batch_size, sequence_length]`, where `True` marks valid
                positions.
            head_mask: Optional multiplicative mask for attention heads.
            buckets: Optional cached bucket IDs from the original forward pass.
            skip_auxiliary_sampling: Whether to skip collecting auxiliary query-key samples.
            collect_controller_metadata: Whether to gather sampled executed-bucket metadata for an automatic
                uniformity-controller update.

        Returns:
            QuARK attention output containing hidden states and bucket IDs.
        """
        original_sequence_length: int = hidden_states.shape[1]
        query_vectors: torch.Tensor
        key_vectors: torch.Tensor
        value_vectors: torch.Tensor

        query_vectors, key_vectors, value_vectors = self._project_qkv_and_maybe_sample(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            skip_auxiliary_sampling=skip_auxiliary_sampling,
        )

        padded_inputs: QuarkPaddedInputs = self._pad_qkv_and_attention_mask(
            query_vectors=query_vectors,
            key_vectors=key_vectors,
            value_vectors=value_vectors,
            attention_mask=attention_mask,
        )

        routing_inputs: torch.Tensor = padded_inputs.query_vectors

        bucket_ids: torch.Tensor = self._resolve_bucket_ids(
            routing_inputs=routing_inputs,
            attention_mask=padded_inputs.attention_mask,
            buckets=buckets,
            original_sequence_length=original_sequence_length,
            pad_length=padded_inputs.pad_length,
        )

        self._store_auxiliary_sort_metadata(
            bucket_ids=bucket_ids,
            attention_mask=padded_inputs.attention_mask,
            original_sequence_length=original_sequence_length,
            skip_auxiliary_sampling=skip_auxiliary_sampling,
            collect_controller_metadata=collect_controller_metadata,
        )

        head_inputs: QuarkHeadInputs = self._split_qkv_heads(
            query_vectors=padded_inputs.query_vectors,
            key_vectors=padded_inputs.key_vectors,
            value_vectors=padded_inputs.value_vectors,
        )

        dropout_p: float = self.dropout.p if self.training else 0.0

        return self._run_sorted_chunk_forward(
            query_vectors=head_inputs.query_vectors,
            key_vectors=head_inputs.key_vectors,
            value_vectors=head_inputs.value_vectors,
            bucket_ids=bucket_ids,
            attention_mask=padded_inputs.attention_mask,
            head_mask=head_mask,
            dropout_p=dropout_p,
            original_sequence_length=original_sequence_length,
        )

    def _compute_attn_mask(
        self,
        key_value_bucket_idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        Computes the attention mask for the sorted and chunked inputs.

        Args:
            key_value_bucket_idx: Sorted and adjacent-expanded key/value indices.
            attention_mask: Optional valid-position mask with shape `[batch_size, sequence_length]`.

        Returns:
            Boolean key-position mask with shape `[batch_size, num_heads, num_chunks, 1, key_length]`, or `None` when
            no input attention mask is provided. The singleton query dimension is broadcast by SDPA.
        """
        if attention_mask is None:
            return None

        # Reshape attention_mask from [batch, seq_len] to be broadcastable for gathering.
        # The shape becomes [batch, 1, 1, seq_len]
        mask_for_gathering: torch.Tensor = attention_mask.unsqueeze(1).unsqueeze(1)

        # Expand to match the shape of key_value_bucket_idx, except for the last dimension.
        # The new shape is [batch, num_heads, num_chunks, seq_len]
        mask_for_gathering = mask_for_gathering.expand(
            key_value_bucket_idx.shape[0],
            key_value_bucket_idx.shape[1],
            key_value_bucket_idx.shape[2],
            -1,
        )

        # Gather the mask values using the sorted indices.
        # This correctly selects the mask for each token in each chunk.
        gathered_mask: torch.Tensor = torch.gather(mask_for_gathering, -1, key_value_bucket_idx)

        return gathered_mask.unsqueeze(-2).to(torch.bool)
