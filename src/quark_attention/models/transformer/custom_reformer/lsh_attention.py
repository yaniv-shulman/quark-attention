# Adaptation of the Reformer LSH self-attention module from Hugging Face.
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

# Reference:
#   Nikita Kitaev, Lukasz Kaiser, Anselm Levskaya. "Reformer: The Efficient Transformer." ICLR 2020.
#   arXiv: 2001.04451 -- https://arxiv.org/abs/2001.04451
#
# This module implements LSH-style Reformer self-attention as an independent implementation of the attention mechanism,
# not a vendored copy of the reference implementation.

"""
Project-specific algorithmic changes from the original Hugging Face Reformer LSH attention include:
- fused shared-query-key/value projection;
- SDPA execution for single-hash chunked LSH;
- reversible-backward bucket reuse support;
- fail-fast chunk-length divisibility validation, with padding handled by benchmark/model wrappers;
- gather over modulo-reduced indices without materializing repeated source tensors across hash rounds;
- multi-hash chunk adjacency keeps hash rounds separated so neighborhoods never cross hash-round boundaries;
- chunk adjacency uses modular rolling so radii larger than the number of chunks wrap correctly;
- signed bucket selection without materializing concatenated positive/negative random projections;
- layer-specific, checkpoint-restorable hash rotation streams for cross-layer independence and reproducible resume;
- zeroed hidden outputs for padded query positions;
- materialized attention probabilities are not exposed by this benchmark implementation.
"""

from typing import NamedTuple, Optional, Tuple, TypeAlias, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from quark_attention.models.transformer.custom_reformer.common_attention import (
    EfficientChunkedAttentionMixin,
    ReverseSort,
    merge_hidden_size_dims,
    reshape_head_mask_for_attention,
    split_hidden_size_dim,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigLshAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
    QuarkAuxiliarySamples,
)
from quark_attention.models.transformer.custom_reformer.quark_model_diagnostics import (
    record_lsh_bucket_attention_diagnostics,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.logs import logger_qa

NumBuckets: TypeAlias = int | list[int]

_LSH_DIAGNOSTIC_NUM_SAMPLES: int = 1024
_LSH_DIAGNOSTIC_MIN_SAMPLES_PER_BATCH_ITEM: int = 32


class LSHSelfAttentionOutput(NamedTuple):
    """
    Output from LSH self-attention.

    Attributes:
        hidden_states: Attention output with shape `[batch_size, sequence_length, hidden_size]`.
        buckets: LSH bucket IDs, when available.
    """

    hidden_states: torch.Tensor
    buckets: Optional[torch.Tensor]


class LSHSelfAttention(nn.Module, EfficientChunkedAttentionMixin):
    """
    Reformer-style locality-sensitive hashing self-attention.

    Query and key projections are shared as in the Reformer paper. For sequences longer than the configured chunk
    length, tokens are hashed into buckets and sorted by bucket ID. Attention runs within local chunk neighborhoods,
    after which the outputs return to sequence order. Short sequences use dense self-attention with shared-QK masking.
    """

    def __init__(
        self,
        config: ConfigCustomReformerEncoder,
        layer_id: int = 0,
    ) -> None:
        """
        Initialize LSH self-attention from the encoder configuration.

        Args:
            config: Encoder configuration containing model dimensions, chunking, and LSH bucket settings.
            layer_id: Encoder-layer index, used to derive an independent hash-rotation stream.

        Raises:
            ValueError: If the LSH bucket configuration is missing.
        """
        super().__init__()
        attention_config: Optional[ConfigAttention] = config.config_attention

        if attention_config is None:
            raise ValueError("LSHSelfAttention requires `config_attention`.")

        bucket_config: Optional[ConfigBucketAttention] = attention_config.config_bucket_attention

        if bucket_config is None or bucket_config.config_lsh_attention is None:
            raise ValueError("LSHSelfAttention requires `config_lsh_attention`.")

        self.lsh_config: ConfigLshAttention = bucket_config.config_lsh_attention
        self.config: ConfigCustomReformerEncoder = config
        self.layer_id: int = layer_id
        self.chunk_length: int = attention_config.attn_chunk_length
        self.num_hashes: int = self.lsh_config.num_hashes
        self.num_buckets: Optional[NumBuckets] = self.lsh_config.num_buckets
        self.num_chunks_before: int = bucket_config.num_chunks_before
        self.num_chunks_after: int = bucket_config.num_chunks_after
        self.hash_seed: Optional[int] = attention_config.attn_seed
        self.is_decoder: bool = config.is_decoder
        self.max_position_embeddings: int = config.max_sequence_length

        self.dropout: float = attention_config.attn_probs_dropout_prob

        base_hash_seed: int = self.hash_seed if self.hash_seed is not None else torch.initial_seed()

        layer_hash_seed: int = self._mix_hash_seed(
            base_seed=base_hash_seed,
            layer_id=layer_id,
            call_count=0,
        )

        # The layer-specific seed keeps same-config LSH layers decorrelated. The call counter is persistent so
        # unseeded advancing rotation streams resume deterministically after checkpoint load.
        self.register_buffer(
            "hash_layer_seed",
            torch.tensor(layer_hash_seed, dtype=torch.long),
        )

        self.register_buffer("hash_call_count", torch.tensor(0, dtype=torch.long))
        self._hash_layer_seed_int: int = layer_hash_seed
        self._hash_call_count_int: int = 0
        self.register_load_state_dict_post_hook(self._refresh_hash_python_state)

        self.num_attention_heads: int = attention_config.num_attn_heads
        self.attention_head_size: int = attention_config.attn_head_size
        self.all_head_size: int = self.num_attention_heads * self.attention_head_size
        self.hidden_size: int = config.hidden_size

        # Fused query-key/value projection.
        self.query_key_value: nn.Linear = nn.Linear(self.hidden_size, 2 * self.all_head_size, bias=False)

        # save mask value here. Need fp32 and fp16 mask values
        self.register_buffer("self_mask_value_float16", torch.tensor(-1e3), persistent=False)
        self.register_buffer("self_mask_value_float32", torch.tensor(-1e5), persistent=False)
        self.register_buffer("mask_value_float16", torch.tensor(-1e4), persistent=False)
        self.register_buffer("mask_value_float32", torch.tensor(-1e9), persistent=False)

    @staticmethod
    def _mix_hash_call_seed(layer_seed: int, call_count: int) -> int:
        """
        Mix a persistent layer seed and hash-call counter into a `torch.Generator` seed.

        Args:
            layer_seed: Persistent layer-specific seed.
            call_count: Hash-call counter used for advancing unseeded streams.

        Returns:
            Non-negative seed suitable for `torch.Generator.manual_seed`.
        """
        max_seed: int = torch.iinfo(torch.long).max
        return int((int(layer_seed) + 9_176_783 * int(call_count)) % max_seed)

    @staticmethod
    def _mix_hash_seed(base_seed: int, layer_id: int, call_count: int) -> int:
        """
        Mix a base seed, layer index, and call counter into a `torch.Generator` seed.

        Args:
            base_seed: Explicit attention seed or model initialization seed.
            layer_id: Encoder-layer index.
            call_count: Hash-call counter used for advancing unseeded streams.

        Returns:
            Non-negative seed suitable for `torch.Generator.manual_seed`.
        """
        max_seed: int = torch.iinfo(torch.long).max

        return int((int(base_seed) + 1_000_003 * (int(layer_id) + 1) + 9_176_783 * int(call_count)) % max_seed)

    @property
    def hash_layer_seed_tensor(self) -> torch.Tensor:
        """
        Persistent layer-specific seed used for LSH random rotations.

        Returns:
            Scalar seed tensor stored in the module state dict.
        """
        return cast(torch.Tensor, self.hash_layer_seed)

    @property
    def hash_call_count_tensor(self) -> torch.Tensor:
        """
        Persistent call counter for unseeded LSH random rotations.

        Returns:
            Scalar counter tensor stored in the module state dict.
        """
        return cast(torch.Tensor, self.hash_call_count)

    def _refresh_hash_python_state(self, module: nn.Module, incompatible_keys: object) -> None:
        """
        Refresh Python-side RNG counters after loading checkpointed buffers.

        Args:
            module: Module passed by PyTorch's load-state hook.
            incompatible_keys: Load-state incompatibility metadata.
        """
        del module, incompatible_keys
        self._hash_layer_seed_int = int(self.hash_layer_seed_tensor.detach().cpu())
        self._hash_call_count_int = int(self.hash_call_count_tensor.detach().cpu())

    def _get_hash_generator(self, device: torch.device) -> torch.Generator:
        """
        Return the isolated generator used for LSH random rotations.

        Args:
            device: Device on which rotations will be sampled.

        Returns:
            A generator seeded from this layer's persistent seed and, for unseeded LSH, persistent hash-call counter.
        """
        call_count: int = 0 if self.hash_seed is not None else self._hash_call_count_int

        seed: int = self._mix_hash_call_seed(
            layer_seed=self._hash_layer_seed_int,
            call_count=call_count,
        )

        generator: torch.Generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator

    def _advance_hash_generator_state(self) -> None:
        """
        Advance the checkpointed hash-call counter for unseeded LSH rotation streams.

        Evaluation uses the current counter value without mutating it so validation/test forwards cannot change future
        training bucket assignments.
        """
        if self.training and self.hash_seed is None:
            self._hash_call_count_int += 1
            self.hash_call_count_tensor.fill_(self._hash_call_count_int)

    def effective_bucket_count(self, has_attention_mask: bool) -> int:
        """
        Return the number of possible bucket values per hash round.

        Args:
            has_attention_mask: Whether hashing reserves an extra padding bucket.

        Returns:
            Number of per-round bucket values including any reserved padding bucket.

        Raises:
            ValueError: If `num_buckets` has not been configured or inferred.
        """
        if self.num_buckets is None:
            raise ValueError("`num_buckets` must be set before bucket cache sizing.")

        if isinstance(self.num_buckets, int):
            num_buckets: int = self.num_buckets
        else:
            num_buckets = 1

            for bucket_factor in self.num_buckets:
                num_buckets = num_buckets * bucket_factor

        if has_attention_mask:
            num_buckets = num_buckets + 1

        return num_buckets

    @torch.no_grad()
    def _record_lsh_bucket_attention_diagnostics(
        self,
        query_key_vectors: torch.Tensor,
        buckets: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        sequence_length: int,
        num_hashes: int,
    ) -> None:
        """
        Record sampled dense-attention retention metrics for single-hash LSH buckets.

        The diagnostics use the same sampled-pair budget as the final QuARK MalNet setting and are emitted only when
        the training loop explicitly enables step TensorBoard summaries. Multi-hash LSH is skipped because each hash
        round produces a separate sparse neighborhood and would need a different aggregation convention.

        Args:
            query_key_vectors: Shared query/key vectors with shape `[batch, heads, sequence, head_size]`.
            buckets: Flattened LSH bucket IDs with shape `[batch, heads, num_hashes * sequence]`.
            attention_mask: Optional valid-token mask with shape `[batch, sequence]`.
            sequence_length: Current padded sequence length.
            num_hashes: Number of LSH hash rounds used for this forward pass.
        """
        if (
            not tensorboard_logger.should_record_step_summaries
            or num_hashes != 1
            or sequence_length <= self.chunk_length
        ):
            return

        batch_size: int = query_key_vectors.shape[0]

        full_bucket_ids: torch.Tensor = buckets.view(
            batch_size,
            self.num_attention_heads,
            num_hashes,
            sequence_length,
        )[:, :, 0, :]

        key_vectors: torch.Tensor = self._len_norm(query_key_vectors)

        sampled_queries_source: torch.Tensor = query_key_vectors.transpose(
            1,
            2,
        ).reshape(batch_size, sequence_length, self.all_head_size)

        sampled_keys_source: torch.Tensor = key_vectors.transpose(1, 2).reshape(
            batch_size,
            sequence_length,
            self.all_head_size,
        )

        diagnostic_seed: int = self._mix_hash_call_seed(
            layer_seed=self._hash_layer_seed_int,
            call_count=int(tensorboard_logger.tensorboard_logs.get("global_step", 0)),
        )

        generator: torch.Generator = torch.Generator(device=query_key_vectors.device)
        generator.manual_seed(diagnostic_seed)

        samples: QuarkAuxiliarySamples = QuarkAttention.sample_qk_pairs_from_batch(
            queries=sampled_queries_source,
            keys=sampled_keys_source,
            attention_mask=attention_mask,
            num_samples=_LSH_DIAGNOSTIC_NUM_SAMPLES,
            min_samples_per_batch_item=_LSH_DIAGNOSTIC_MIN_SAMPLES_PER_BATCH_ITEM,
            generator=generator,
        )

        if samples.sampled_queries.shape[0] == 0 or samples.sampled_queries.shape[1] == 0:
            return

        sampled_seq_ids: torch.Tensor = (samples.sampled_token_ids - samples.sampled_batch_ids * sequence_length).clamp(
            min=0, max=sequence_length - 1
        )

        sampled_bucket_ids: torch.Tensor = full_bucket_ids.permute(0, 2, 1)[
            samples.sampled_batch_ids,
            sampled_seq_ids,
        ].permute(0, 2, 1)

        record_lsh_bucket_attention_diagnostics(
            tensorboard_prefix=f"lsh/layer_{self.layer_id}",
            sampled_queries=samples.sampled_queries.detach(),
            sampled_keys=samples.sampled_keys.detach(),
            sampled_batch_ids=samples.sampled_batch_ids.detach(),
            sampled_token_ids=samples.sampled_token_ids.detach(),
            sampled_valid_mask=samples.sampled_valid_mask.detach(),
            sampled_bucket_ids=sampled_bucket_ids.detach(),
            num_attn_heads=self.num_attention_heads,
            attn_head_size=self.attention_head_size,
            num_bucket_values=self.effective_bucket_count(has_attention_mask=False),
            full_bucket_ids=full_bucket_ids.detach(),
            token_id_sequence_length=sequence_length,
            chunk_length=self.chunk_length,
            num_chunks_before=self.num_chunks_before,
            num_chunks_after=self.num_chunks_after,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        num_hashes: Optional[int] = None,
        buckets: Optional[torch.Tensor] = None,
    ) -> LSHSelfAttentionOutput:
        """
        Apply LSH self-attention.

        Args:
            hidden_states: Input tensor with shape `[batch_size, sequence_length, hidden_size]`.
            attention_mask: Optional boolean or 0/1 tensor with shape `[batch_size, sequence_length]` where truthy
                entries are valid tokens.
            head_mask: Optional multiplicative mask broadcastable to attention probabilities.
            num_hashes: Optional override for the configured number of hash rounds.
            buckets: Optional cached bucket IDs from a previous forward pass.

        Returns:
            Attention output and optional bucket IDs.
        """
        sequence_length: int = hidden_states.shape[1]
        batch_size: int = hidden_states.shape[0]

        # num hashes can optionally be overwritten by user
        num_hashes = num_hashes if num_hashes is not None else self.num_hashes

        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive.")

        # project hidden_states to shared query-key and value vectors
        query_key_value_vectors: torch.Tensor = self.query_key_value(hidden_states)

        query_key_vectors: torch.Tensor
        value_vectors: torch.Tensor

        query_key_vectors, value_vectors = query_key_value_vectors.split(
            self.all_head_size,
            dim=-1,
        )

        query_key_vectors = split_hidden_size_dim(
            x=query_key_vectors,
            num_attn_heads=self.num_attention_heads,
            attn_head_size=self.attention_head_size,
        )

        value_vectors = split_hidden_size_dim(
            x=value_vectors,
            num_attn_heads=self.num_attention_heads,
            attn_head_size=self.attention_head_size,
        )

        # free memory
        del hidden_states

        assert query_key_vectors.shape[-1] == self.attention_head_size, (
            f"last dim of query_key_vectors is {query_key_vectors.shape[-1]} but should be {self.attention_head_size}."
        )

        assert value_vectors.shape[-1] == self.attention_head_size, (
            f"last dim of value_vectors is {value_vectors.shape[-1]} but should be {self.attention_head_size}."
        )

        do_standard_self_attention: bool = sequence_length <= self.chunk_length

        # LSH attention only makes sense if chunked attention should be performed
        if not do_standard_self_attention:
            if sequence_length % self.chunk_length != 0:
                raise ValueError(
                    "Chunked LSH attention requires sequence_length to be divisible by chunk_length. "
                    f"Got sequence_length={sequence_length}, chunk_length={self.chunk_length}. "
                    "Pad hidden_states and attention_mask before calling the encoder."
                )

            # set `num_buckets` on the fly, recommended way to do it
            if self.num_buckets is None:
                self._set_num_buckets(sequence_length)

            # use cached buckets for backprop only
            if buckets is None:
                # hash query key vectors into buckets
                buckets = self._hash_vectors(query_key_vectors, num_hashes, attention_mask)
            else:
                # make sure buckets has correct shape for LSH attention
                buckets = buckets.view(batch_size, self.num_attention_heads, num_hashes * sequence_length)

            assert int(buckets.shape[-1]) == num_hashes * sequence_length, (
                f"last dim of buckets is {buckets.shape[-1]}, but should be {num_hashes * sequence_length}"
            )

            self._record_lsh_bucket_attention_diagnostics(
                query_key_vectors=query_key_vectors,
                buckets=buckets,
                attention_mask=attention_mask,
                sequence_length=sequence_length,
                num_hashes=num_hashes,
            )

            sorted_bucket_idx: torch.Tensor
            undo_sorted_bucket_idx: torch.Tensor

            sorted_bucket_idx, undo_sorted_bucket_idx = self._get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
                buckets, stable_sort=True
            )

            # make sure bucket idx is not longer then sequence length
            sorted_bucket_idx_per_hash: torch.Tensor = sorted_bucket_idx % sequence_length

            # cluster query key value vectors according to hashed buckets
            # `sorted_bucket_idx_per_hash` is already modulo the original sequence length. Gather can therefore use
            # repeated indices directly without materializing a num_hashes-fold repeated source tensor.
            query_key_vectors = self._gather_by_expansion(
                query_key_vectors,
                sorted_bucket_idx_per_hash,
                self.attention_head_size,
            )

            value_vectors = self._gather_by_expansion(
                value_vectors,
                sorted_bucket_idx_per_hash,
                self.attention_head_size,
            )

            query_key_vectors = self._split_seq_length_dim_to(
                query_key_vectors,
                -1,
                self.chunk_length,
                self.num_attention_heads,
                self.attention_head_size,
            )

            value_vectors = self._split_seq_length_dim_to(
                value_vectors,
                -1,
                self.chunk_length,
                self.num_attention_heads,
                self.attention_head_size,
            )

        else:
            # get sequence length indices
            sorted_bucket_idx_per_hash = torch.arange(sequence_length, device=query_key_vectors.device).repeat(
                batch_size, self.num_attention_heads, 1
            )

        # scale key vectors
        sqrt_num: float = float(np.sqrt(self.attention_head_size))
        key_vectors: torch.Tensor = self._len_and_dim_norm(query_key_vectors, sqrt_num)
        attention_output_dtype: torch.dtype = value_vectors.dtype

        # Compute attention output. The manual path computes probabilities internally for the value matmul, but
        # materialized attention probabilities are not exposed by this benchmark model.
        out_vectors: torch.Tensor
        logits: torch.Tensor

        use_sdpa_single_hash: bool = not do_standard_self_attention and num_hashes == 1

        if use_sdpa_single_hash:
            out_vectors = self._attend_sdpa_single_hash(
                query_vectors=query_key_vectors,
                key_vectors=key_vectors,
                value_vectors=value_vectors,
                sorted_bucket_idx_per_hash=sorted_bucket_idx_per_hash,
                attention_mask=attention_mask,
                head_mask=head_mask,
            )

            logits = torch.empty(0, device=out_vectors.device, dtype=out_vectors.dtype)
        else:
            out_vectors, logits = self._attend(
                query_vectors=query_key_vectors,
                key_vectors=key_vectors,
                value_vectors=value_vectors,
                sorted_bucket_idx_per_hash=sorted_bucket_idx_per_hash,
                attention_mask=attention_mask,
                head_mask=head_mask,
                do_standard_self_attention=do_standard_self_attention,
                num_hashes=num_hashes,
            )

        # free memory
        del key_vectors, value_vectors

        # re-order out_vectors and logits
        if not do_standard_self_attention:
            # sort clusters back to correct ordering
            if use_sdpa_single_hash:
                out_vectors = self._reverse_sort_vectors_by_gather(
                    vectors=out_vectors,
                    undo_sorted_bucket_idx=undo_sorted_bucket_idx,
                )
            else:
                out_vectors, logits = ReverseSort.apply(out_vectors, logits, sorted_bucket_idx, undo_sorted_bucket_idx)

        if not do_standard_self_attention:
            # sum up all hash rounds
            if num_hashes > 1:
                out_vectors = self._split_seq_length_dim_to(
                    out_vectors,
                    num_hashes,
                    sequence_length,
                    self.num_attention_heads,
                    self.attention_head_size,
                )

                logits = self._split_seq_length_dim_to(
                    logits,
                    num_hashes,
                    sequence_length,
                    self.num_attention_heads,
                    self.attention_head_size,
                ).unsqueeze(-1)

                probs_vectors: torch.Tensor = torch.exp(logits - torch.logsumexp(logits, dim=2, keepdim=True))
                out_vectors = torch.sum(out_vectors * probs_vectors, dim=2)
                out_vectors = out_vectors.to(attention_output_dtype)
                # free memory
                del probs_vectors

            # free memory
            del logits

        assert out_vectors.shape == (
            batch_size,
            self.num_attention_heads,
            sequence_length,
            self.attention_head_size,
        ), (
            "out_vectors have be of shape `[batch_size, config.num_attention_heads, sequence_length,"
            " config.attention_head_size]`."
        )

        out_vectors = merge_hidden_size_dims(
            x=out_vectors,
            num_attn_heads=self.num_attention_heads,
            attn_head_size=self.attention_head_size,
        )

        if attention_mask is not None:
            out_vectors = out_vectors * attention_mask.unsqueeze(-1).type_as(out_vectors)

        if buckets is not None:
            buckets = buckets.view(batch_size, self.num_attention_heads, num_hashes, -1)

        return LSHSelfAttentionOutput(hidden_states=out_vectors, buckets=buckets)

    @staticmethod
    def _signed_bucket_argmax(rotated_vectors: torch.Tensor) -> torch.Tensor:
        """
        Select LSH buckets from signed random projections without concatenating the negated half.

        This is equivalent to `torch.cat([rotated_vectors, -rotated_vectors], dim=-1).argmax(dim=-1)`: positive
        winning projections map to the first half of bucket IDs and negative winning projections map to the second
        half. Ties preserve the old concatenation ordering by preferring the first positive max-magnitude projection
        before the first negative max-magnitude projection.

        Args:
            rotated_vectors: Projection scores with shape `[..., bucket_factor // 2]`.

        Returns:
            Bucket IDs with shape `rotated_vectors.shape[:-1]`.
        """
        max_abs_values: torch.Tensor = rotated_vectors.abs().amax(dim=-1)
        positive_idx: torch.Tensor = rotated_vectors.argmax(dim=-1)

        positive_values: torch.Tensor = torch.gather(
            rotated_vectors,
            dim=-1,
            index=positive_idx.unsqueeze(-1),
        ).squeeze(-1)

        negative_idx: torch.Tensor = (-rotated_vectors).argmax(dim=-1)

        return torch.where(
            positive_values == max_abs_values,
            positive_idx,
            negative_idx + rotated_vectors.shape[-1],
        )

    def _hash_vectors(
        self,
        vectors: torch.Tensor,
        num_hashes: int,
        attention_mask: Optional[torch.Tensor],
        increase_num_buckets: bool = False,
    ) -> torch.Tensor:
        """
        Hash projected query-key vectors into LSH buckets.

        Args:
            vectors: Query-key vectors shaped `[batch_size, num_attention_heads, sequence_length, attention_head_size]`.
            num_hashes: Number of independent hash rounds.
            attention_mask: Optional mask with shape `[batch_size, sequence_length]`; masked tokens are assigned to an
                extra bucket.
            increase_num_buckets: Whether to reserve an extra bucket even when no padding mask is present.

        Returns:
            Offset bucket IDs with shape `[batch_size, num_attention_heads, num_hashes * sequence_length]`.

        Raises:
            ValueError: If `num_buckets` has not been configured or inferred.
        """
        batch_size: int = vectors.shape[0]

        if self.num_buckets is None:
            raise ValueError("`num_buckets` must be set before hashing vectors.")

        # See https://arxiv.org/pdf/1509.02897.pdf
        # We sample a different random rotation for each round of hashing to
        # decrease the probability of hash misses.
        rotation_size: int
        num_buckets: int
        bucket_factor: int

        if isinstance(self.num_buckets, int):
            assert self.num_buckets % 2 == 0, (
                f"There should be an even number of buckets, but `self.num_buckets`: {self.num_buckets}"
            )
            rotation_size = self.num_buckets
            num_buckets = self.num_buckets
        else:
            # Factorize the hash if self.num_buckets is a list or tuple
            rotation_size, num_buckets = 0, 1

            for bucket_factor in self.num_buckets:
                assert bucket_factor % 2 == 0, (
                    f"The number of buckets should be even, but `num_bucket`: {bucket_factor}"
                )
                rotation_size = rotation_size + bucket_factor
                num_buckets = num_buckets * bucket_factor

        # remove gradient
        vectors = vectors.detach()

        rotations_shape: Tuple[int, int, int, int] = (
            self.num_attention_heads,
            vectors.shape[-1],
            num_hashes,
            rotation_size // 2,
        )

        # create a random self.attention_head_size x num_hashes x num_buckets/2
        hash_generator: torch.Generator = self._get_hash_generator(device=vectors.device)

        with torch.autocast(device_type=vectors.device.type, enabled=False):
            vectors = vectors.float()

            random_rotations: torch.Tensor = torch.randn(
                rotations_shape,
                device=vectors.device,
                dtype=torch.float32,
                generator=hash_generator,
            )

            # Output dim: Batch_Size x Num_Attn_Heads x Num_Hashes x Seq_Len x Num_Buckets/2
            rotated_vectors: torch.Tensor = torch.einsum("bmtd,mdhr->bmhtr", vectors, random_rotations)

        self._advance_hash_generator_state()

        buckets: torch.Tensor

        if isinstance(self.num_buckets, int) or len(self.num_buckets) == 1:
            buckets = self._signed_bucket_argmax(rotated_vectors=rotated_vectors)
        else:
            # Get the buckets for them and combine.
            buckets = torch.zeros(
                rotated_vectors.shape[:-1],
                dtype=torch.long,
                device=rotated_vectors.device,
            )

            cur_sum: int = 0
            cur_product: int = 1

            for bucket_factor in self.num_buckets:
                rotated_vectors_factor: torch.Tensor = rotated_vectors[..., cur_sum : cur_sum + (bucket_factor // 2)]
                cur_sum = cur_sum + bucket_factor // 2
                buckets = buckets + cur_product * self._signed_bucket_argmax(rotated_vectors=rotated_vectors_factor)
                cur_product = cur_product * bucket_factor

        if attention_mask is not None:
            # Reserve an extra padding bucket whenever a mask is supplied. This avoids a device-to-host sync to detect
            # whether the current mask actually contains padding.
            num_buckets = num_buckets + 1
            # assign padding tokens extra bucket
            buckets_mask: torch.Tensor = attention_mask.to(torch.bool)[:, None, None, :].expand(buckets.shape)

            buckets = torch.where(
                buckets_mask,
                buckets,
                torch.tensor(num_buckets - 1, dtype=torch.long, device=buckets.device),
            )
        elif increase_num_buckets:
            num_buckets = num_buckets + 1

        # buckets is now (Batch_size x Num_Attn_Heads x Num_Hashes x Seq_Len).
        # Next we add offsets so that bucket numbers from different hashing rounds don't overlap.
        offsets: torch.Tensor = torch.arange(num_hashes, device=vectors.device)
        offsets = (offsets * num_buckets).view((1, 1, -1, 1))

        # expand to batch size and num attention heads
        offsets = offsets.expand((batch_size, self.num_attention_heads) + offsets.shape[-2:])

        offset_buckets: torch.Tensor = (buckets + offsets).flatten(start_dim=2, end_dim=3)

        return offset_buckets

    def _set_num_buckets(self, sequence_length: int) -> None:
        """
        Infer and store the recommended bucket count for a sequence length.

        Args:
            sequence_length: Sequence length that will be processed by chunked LSH attention.
        """
        # `num_buckets` should be set to 2 * sequence_length // chunk_length as recommended in paper
        num_buckets_pow_2: int = (2 * (sequence_length // self.chunk_length)).bit_length() - 1

        # make sure buckets are power of 2
        inferred_num_buckets: int = 2**num_buckets_pow_2

        # factorize `num_buckets` if `num_buckets` becomes too large
        num_buckets_limit: int = 2 * max(
            int((self.max_position_embeddings // self.chunk_length) ** (0.5)),
            self.chunk_length,
        )

        num_buckets: NumBuckets

        if inferred_num_buckets > num_buckets_limit:
            num_buckets = [
                2 ** (num_buckets_pow_2 // 2),
                2 ** (num_buckets_pow_2 - num_buckets_pow_2 // 2),
            ]
        else:
            num_buckets = inferred_num_buckets

        logger_qa.warning(f"config.num_buckets is not set. Setting config.num_buckets to {num_buckets}...")

        # set num buckets in config to be properly saved
        self.lsh_config.num_buckets = num_buckets
        self.num_buckets = num_buckets

    @staticmethod
    def _reverse_sort_vectors_by_gather(
        vectors: torch.Tensor,
        undo_sorted_bucket_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Restore sorted vectors to original sequence order without materialized logits.

        Args:
            vectors: Sorted vectors with shape `[batch_size, num_heads, sequence_length, head_size]`.
            undo_sorted_bucket_idx: Reverse-sort indices with shape `[batch_size, num_heads, sequence_length]`.

        Returns:
            Vectors gathered back to original sequence order.
        """
        return torch.gather(
            vectors,
            2,
            undo_sorted_bucket_idx.unsqueeze(-1).expand(vectors.shape),
        )

    def _attend_sdpa_single_hash(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
        sorted_bucket_idx_per_hash: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        head_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute single-hash chunked LSH attention with PyTorch SDPA.

        Args:
            query_vectors: Sorted and chunked query vectors with shape
                `[batch_size, num_heads, num_chunks, chunk_length, attention_head_size]`.
            key_vectors: Sorted and chunked scaled key vectors with the same shape as `query_vectors`.
            value_vectors: Sorted and chunked value vectors with the same leading dimensions as `query_vectors`.
            sorted_bucket_idx_per_hash: Sorted sequence indices with shape `[batch_size, num_heads, sequence_length]`.
            attention_mask: Optional mask with shape `[batch_size, sequence_length]`.
            head_mask: Optional multiplicative mask broadcastable to chunked attention output.

        Returns:
            Attention output with shape `[batch_size, num_heads, sequence_length, attention_head_size]`.
        """
        key_vectors = self._look_adjacent(key_vectors, self.num_chunks_before, self.num_chunks_after)

        value_vectors = self._look_adjacent(value_vectors, self.num_chunks_before, self.num_chunks_after)

        query_bucket_idx: torch.Tensor = self._split_seq_length_dim_to(
            sorted_bucket_idx_per_hash,
            -1,
            self.chunk_length,
            self.num_attention_heads,
        )

        key_value_bucket_idx: torch.Tensor = self._look_adjacent(
            query_bucket_idx, self.num_chunks_before, self.num_chunks_after
        )

        batch_size: int
        num_heads: int
        num_chunks: int
        query_length: int
        attn_dim: int
        batch_size, num_heads, num_chunks, query_length, attn_dim = query_vectors.shape
        key_length: int = key_vectors.shape[-2]

        mask_shape: torch.Size = torch.Size(query_vectors.shape[:-1] + (key_vectors.shape[-2],))

        boolean_mask: Optional[torch.Tensor] = self._compute_attn_mask(
            query_indices=query_bucket_idx,
            key_indices=key_value_bucket_idx,
            attention_mask=attention_mask,
            query_key_dot_shape=mask_shape,
            do_standard_self_attention=False,
        )

        mask_value: torch.Tensor
        self_mask_value: torch.Tensor

        if query_vectors.dtype == torch.float16:
            mask_value = cast(torch.Tensor, self.mask_value_float16).half()
            self_mask_value = cast(torch.Tensor, self.self_mask_value_float16).half()
        else:
            mask_value = cast(torch.Tensor, self.mask_value_float32)
            self_mask_value = cast(torch.Tensor, self.self_mask_value_float32)

        additive_mask: torch.Tensor = torch.zeros(
            mask_shape,
            device=query_vectors.device,
            dtype=query_vectors.dtype,
        )

        if boolean_mask is not None:
            additive_mask = torch.where(
                boolean_mask,
                additive_mask,
                mask_value.to(device=query_vectors.device, dtype=query_vectors.dtype),
            )

        self_mask: torch.Tensor = torch.ne(
            query_bucket_idx.unsqueeze(-1),
            key_value_bucket_idx.unsqueeze(-2),
        ).to(query_vectors.device)

        additive_mask = torch.where(
            self_mask,
            additive_mask,
            self_mask_value.to(device=query_vectors.device, dtype=query_vectors.dtype),
        )

        sdpa_batch_size: int = batch_size * num_heads * num_chunks
        sdpa_query_vectors: torch.Tensor = query_vectors.reshape(sdpa_batch_size, 1, query_length, attn_dim)
        sdpa_key_vectors: torch.Tensor = key_vectors.reshape(sdpa_batch_size, 1, key_length, attn_dim)

        sdpa_value_vectors: torch.Tensor = value_vectors.reshape(
            sdpa_batch_size, 1, key_length, self.attention_head_size
        )

        sdpa_mask: torch.Tensor = additive_mask.reshape(sdpa_batch_size, 1, query_length, key_length)

        dropout_p: float = self.dropout if self.training else 0.0

        out_vectors: torch.Tensor = F.scaled_dot_product_attention(
            sdpa_query_vectors,
            sdpa_key_vectors,
            sdpa_value_vectors,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            scale=1.0,
        )

        out_vectors = out_vectors.reshape(
            batch_size,
            num_heads,
            num_chunks,
            query_length,
            self.attention_head_size,
        )

        if head_mask is not None:
            reshaped_head_mask: Optional[torch.Tensor] = reshape_head_mask_for_attention(
                head_mask=head_mask,
                target=out_vectors,
            )

            assert reshaped_head_mask is not None
            out_vectors = out_vectors * reshaped_head_mask

        return out_vectors.flatten(start_dim=2, end_dim=3)

    def _attend(
        self,
        query_vectors: torch.Tensor,
        key_vectors: torch.Tensor,
        value_vectors: torch.Tensor,
        sorted_bucket_idx_per_hash: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        head_mask: Optional[torch.Tensor],
        do_standard_self_attention: bool,
        num_hashes: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute local or dense shared-QK attention.

        Args:
            query_vectors: Query vectors. For chunked attention this has shape
                `[batch_size, num_heads, num_hashes * num_chunks, chunk_length, attention_head_size]`; for dense
                attention it has shape `[batch_size, num_heads, sequence_length, attention_head_size]`.
            key_vectors: Key vectors with the same shape as `query_vectors`.
            value_vectors: Value vectors with the same leading dimensions as `query_vectors`.
            sorted_bucket_idx_per_hash: Sequence indices in the same order as `query_vectors`.
            attention_mask: Optional mask with shape `[batch_size, sequence_length]`.
            head_mask: Optional multiplicative mask broadcastable to attention probabilities.
            do_standard_self_attention: Whether tensors are in the dense short-sequence layout.
            num_hashes: Number of hash rounds represented in chunked tensors.

        Returns:
            A tuple of output vectors and per-token logits.
        """
        orig_dtype: torch.dtype = value_vectors.dtype

        # look at previous and following chunks if chunked attention
        if not do_standard_self_attention:
            if num_hashes > 1:
                batch_size: int
                num_heads: int
                total_chunks: int
                chunk_length: int
                attention_head_size: int

                (
                    batch_size,
                    num_heads,
                    total_chunks,
                    chunk_length,
                    attention_head_size,
                ) = query_vectors.shape

                num_chunks: int = total_chunks // num_hashes

                query_vectors = query_vectors.reshape(
                    batch_size,
                    num_heads,
                    num_hashes,
                    num_chunks,
                    chunk_length,
                    attention_head_size,
                )

                key_vectors = key_vectors.reshape_as(query_vectors)
                value_vectors = value_vectors.reshape_as(query_vectors)

                sorted_bucket_idx_per_hash = sorted_bucket_idx_per_hash.reshape(
                    batch_size,
                    num_heads,
                    num_hashes,
                    num_chunks,
                    chunk_length,
                )

                flattened_key_vectors: torch.Tensor = key_vectors.reshape(
                    batch_size,
                    num_heads * num_hashes,
                    num_chunks,
                    chunk_length,
                    attention_head_size,
                )

                flattened_value_vectors: torch.Tensor = value_vectors.reshape_as(flattened_key_vectors)

                key_vectors = self._look_adjacent(
                    vectors=flattened_key_vectors,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                ).reshape(
                    batch_size,
                    num_heads,
                    num_hashes,
                    num_chunks,
                    -1,
                    attention_head_size,
                )

                value_vectors = self._look_adjacent(
                    vectors=flattened_value_vectors,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                ).reshape(
                    batch_size,
                    num_heads,
                    num_hashes,
                    num_chunks,
                    -1,
                    attention_head_size,
                )
            else:
                key_vectors = self._look_adjacent(
                    vectors=key_vectors,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                )

                value_vectors = self._look_adjacent(
                    vectors=value_vectors,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                )

        query_vectors = query_vectors.float()
        key_vectors = key_vectors.float()
        value_vectors = value_vectors.float()

        # The dot products end in [chunk_length, neighborhood_key_count].
        query_key_dots: torch.Tensor = torch.matmul(query_vectors, key_vectors.transpose(-1, -2))

        # free memory
        del query_vectors, key_vectors

        # if chunked attention split bucket idxs to query and key
        query_bucket_idx: torch.Tensor

        if not do_standard_self_attention:
            if num_hashes > 1:
                query_bucket_idx = sorted_bucket_idx_per_hash

                flattened_query_bucket_idx: torch.Tensor = query_bucket_idx.reshape(
                    query_bucket_idx.shape[0],
                    query_bucket_idx.shape[1] * query_bucket_idx.shape[2],
                    query_bucket_idx.shape[3],
                    query_bucket_idx.shape[4],
                )

                key_value_bucket_idx = self._look_adjacent(
                    vectors=flattened_query_bucket_idx,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                ).reshape(
                    query_bucket_idx.shape[0],
                    query_bucket_idx.shape[1],
                    query_bucket_idx.shape[2],
                    query_bucket_idx.shape[3],
                    -1,
                )
            else:
                query_bucket_idx = self._split_seq_length_dim_to(
                    vectors=sorted_bucket_idx_per_hash,
                    dim_factor_1=-1,
                    dim_factor_2=self.chunk_length,
                    num_attn_heads=self.num_attention_heads,
                )

                key_value_bucket_idx = self._look_adjacent(
                    vectors=query_bucket_idx,
                    num_chunks_before=self.num_chunks_before,
                    num_chunks_after=self.num_chunks_after,
                )
        else:
            query_bucket_idx = key_value_bucket_idx = sorted_bucket_idx_per_hash

        # get correct mask values depending on precision
        self_mask_value: torch.Tensor
        mask_value: torch.Tensor

        if query_key_dots.dtype == torch.float16:
            self_mask_value = cast(torch.Tensor, self.self_mask_value_float16).half()
            mask_value = cast(torch.Tensor, self.mask_value_float16).half()
        else:
            self_mask_value = cast(torch.Tensor, self.self_mask_value_float32)
            mask_value = cast(torch.Tensor, self.mask_value_float32)

        self_mask_value = self_mask_value.to(device=query_key_dots.device, dtype=query_key_dots.dtype)

        mask_value = mask_value.to(device=query_key_dots.device, dtype=query_key_dots.dtype)

        mask: Optional[torch.Tensor] = self._compute_attn_mask(
            query_bucket_idx,
            key_value_bucket_idx,
            attention_mask,
            query_key_dots.shape,
            do_standard_self_attention,
        )

        if mask is not None:
            query_key_dots = torch.where(mask, query_key_dots, mask_value)

        # free memory
        del mask

        # Self mask is ALWAYS applied.
        # From the reformer paper (https://arxiv.org/pdf/2001.04451.pdf):
        # " While attention to the future is not allowed, typical implementations of the
        # Transformer do allow a position to attend to itself.
        # Such behavior is undesirable in a shared-QK formulation because the dot-product
        # of a query vector with itself will almost always be greater than the dot product of a
        # query vector with a vector at another position. We therefore modify the masking
        # to forbid a token from attending to itself, except in situations
        # where a token has no other valid attention targets (e.g. the first token in a sequence) "

        self_mask: torch.Tensor = torch.ne(query_bucket_idx.unsqueeze(-1), key_value_bucket_idx.unsqueeze(-2)).to(
            query_bucket_idx.device
        )

        # apply self_mask
        query_key_dots = torch.where(self_mask, query_key_dots, self_mask_value)

        # free memory
        del self_mask

        logits: torch.Tensor = torch.logsumexp(query_key_dots, dim=-1, keepdim=True)
        # Dots end in [chunk_length, neighborhood_key_count], where the key count is
        # chunk_length * (1 + num_chunks_before + num_chunks_after).
        # for single-hash tensors, and `[batch_size, num_attn_heads, num_hashes, num_chunks, chunk_length, ...]`
        # while multi-hash adjacency is kept separated.
        attention_weights: torch.Tensor = torch.exp(query_key_dots - logits)

        # free memory
        del query_key_dots

        # dropout
        attention_weights = nn.functional.dropout(attention_weights, p=self.dropout, training=self.training)

        # Mask heads if we want to
        if head_mask is not None:
            reshaped_head_mask: Optional[torch.Tensor] = reshape_head_mask_for_attention(
                head_mask=head_mask,
                target=attention_weights,
            )

            assert reshaped_head_mask is not None
            attention_weights = attention_weights * reshaped_head_mask

        # attend values
        out_vectors: torch.Tensor = torch.matmul(attention_weights, value_vectors)

        # free memory
        del value_vectors

        # merge chunk length
        if out_vectors.ndim > 4:
            logits = logits.flatten(start_dim=2, end_dim=-2).squeeze(-1)
            out_vectors = out_vectors.flatten(start_dim=2, end_dim=-2)

        out_vectors = out_vectors.to(orig_dtype)

        return out_vectors, logits

    def _compute_attn_mask(
        self,
        query_indices: torch.Tensor,
        key_indices: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        query_key_dot_shape: torch.Size | tuple[int, ...],
        do_standard_self_attention: bool,
    ) -> Optional[torch.Tensor]:
        """
        Build padding and optional causal masks in the active attention layout.

        Args:
            query_indices: Query sequence indices in dense or chunked layout.
            key_indices: Key sequence indices in dense or chunked layout.
            attention_mask: Optional mask with shape `[batch_size, sequence_length]`.
            query_key_dot_shape: Shape of the attention score tensor to which the mask must broadcast.
            do_standard_self_attention: Whether indices use the dense short-sequence layout.

        Returns:
            Boolean mask with shape `query_key_dot_shape`, or `None` when no mask is needed.
        """
        # attention mask for LSH
        if attention_mask is not None:
            base_attention_mask: torch.Tensor = attention_mask.to(torch.bool)

            if not do_standard_self_attention:
                # Expand the valid-token mask to the active chunk layout. Multi-hash LSH keeps an explicit
                # hash-round dimension here, so the number of singleton dimensions is derived from `query_indices`.
                attention_mask = base_attention_mask.view(
                    base_attention_mask.shape[0],
                    *([1] * (query_indices.ndim - 2)),
                    base_attention_mask.shape[1],
                )

                attention_mask = attention_mask.expand(query_indices.shape[:-1] + (-1,))
                # extract attention mask from LSH sorted key_indices
                attention_mask = torch.gather(attention_mask, -1, key_indices)
            else:
                attention_mask = base_attention_mask[:, None, :]

            attention_mask = attention_mask.unsqueeze(-2).expand(query_key_dot_shape)

        # Causal mask
        if self.is_decoder is True:
            causal_mask: torch.Tensor = torch.ge(query_indices.unsqueeze(-1), key_indices.unsqueeze(-2)).to(
                query_indices.device
            )

            # add attention mask if not None
            if attention_mask is not None:
                attention_mask = causal_mask * attention_mask
            else:
                attention_mask = causal_mask

        return attention_mask

    def _len_and_dim_norm(self, vectors: torch.Tensor, sqrt_num: float) -> torch.Tensor:
        """
        Normalize vector length and attention-head dimension scale.

        Args:
            vectors: Query-key vectors to normalize along the final dimension.
            sqrt_num: Square root of the attention head size.

        Returns:
            Length-normalized vectors scaled by `sqrt_num`.
        """
        vectors = self._len_norm(vectors)
        vectors = vectors / sqrt_num
        return vectors

    def _len_norm(self, x: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
        """
        Normalize vectors by their root mean square along the final dimension.

        Args:
            x: Input tensor.
            epsilon: Numerical stability constant added to the variance.

        Returns:
            Tensor with normalized final-dimension length.
        """
        variance: torch.Tensor = torch.mean(x**2, -1, keepdim=True)
        norm_x: torch.Tensor = x * torch.rsqrt(variance + epsilon)
        return norm_x
