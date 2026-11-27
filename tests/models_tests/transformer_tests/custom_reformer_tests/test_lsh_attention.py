import math
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from quark_attention.models.transformer.custom_reformer import (
    lsh_attention as lsh_attention_module,
)
from quark_attention.models.transformer.custom_reformer.common_attention import (
    merge_hidden_size_dims,
    split_hidden_size_dim,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigLshAttention,
)
from quark_attention.models.transformer.custom_reformer.lsh_attention import (
    LSHSelfAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
)
from quark_attention.utils import tensorboard_logger

BATCH_SIZE = 2
SEQUENCE_LENGTH = 12
HIDDEN_SIZE = 16
NUM_HEADS = 2
HEAD_SIZE = 8
CHUNK_LENGTH = 4
NUM_BUCKETS = 8
NUM_HASHES = 2


def _bf16_amp_device() -> torch.device:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.device("cuda")

    device = torch.device("cpu")
    try:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            probe = torch.randn(2, 2, device=device) @ torch.randn(2, 2, device=device)
    except RuntimeError as exc:
        pytest.skip(f"BF16 autocast is not available on CPU: {exc}")

    if not torch.isfinite(probe).all():
        pytest.skip("BF16 autocast CPU probe produced non-finite values.")

    return device


def _config(
    *,
    chunk_length: int = CHUNK_LENGTH,
    num_buckets: int | list[int] | None = NUM_BUCKETS,
    num_hashes: int = NUM_HASHES,
    num_chunks_before: int = 1,
    num_chunks_after: int = 1,
    max_sequence_length: int = 64,
    is_decoder: bool = False,
    attn_seed: int | None = 13,
) -> ConfigCustomReformerEncoder:
    return ConfigCustomReformerEncoder(
        attn_layers=["lsh"],
        hidden_size=HIDDEN_SIZE,
        max_sequence_length=max_sequence_length,
        is_decoder=is_decoder,
        config_attention=ConfigAttention(
            attn_head_size=HEAD_SIZE,
            attn_chunk_length=chunk_length,
            attn_seed=attn_seed,
            attn_probs_dropout_prob=0.0,
            num_attn_heads=NUM_HEADS,
            attn_chunk_size_feed_forward=0,
            config_bucket_attention=ConfigBucketAttention(
                num_chunks_before=num_chunks_before,
                num_chunks_after=num_chunks_after,
                config_lsh_attention=ConfigLshAttention(
                    num_buckets=num_buckets,
                    num_hashes=num_hashes,
                ),
            ),
        ),
    )


def _representative_batch(
    sequence_length: int = SEQUENCE_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(19)

    hidden_states = 0.05 * torch.randn(BATCH_SIZE, sequence_length, HIDDEN_SIZE)
    positions = torch.linspace(-1.0, 1.0, sequence_length).view(1, sequence_length, 1)
    feature_scales = torch.linspace(0.2, 1.4, HIDDEN_SIZE).view(1, 1, HIDDEN_SIZE)
    batch_offsets = torch.arange(BATCH_SIZE, dtype=torch.float32).view(BATCH_SIZE, 1, 1)
    hidden_states = hidden_states + positions * feature_scales + batch_offsets / 10.0

    valid_lengths = (sequence_length, max(1, sequence_length - 5))
    attention_mask = torch.zeros(BATCH_SIZE, sequence_length, dtype=torch.bool)
    for batch_idx, valid_length in enumerate(valid_lengths):
        attention_mask[batch_idx, :valid_length] = True
        hidden_states[batch_idx, valid_length:] = 0.0

    return hidden_states, attention_mask


def _project_lsh_query_key_vectors(
    attention: LSHSelfAttention,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    projected_vectors: torch.Tensor = attention.query_key_value(hidden_states)
    query_key_vectors: torch.Tensor = projected_vectors[..., : attention.all_head_size]
    return split_hidden_size_dim(
        query_key_vectors,
        NUM_HEADS,
        HEAD_SIZE,
    )


def _old_repeat_gather_by_expansion(
    vectors: torch.Tensor,
    idxs: torch.Tensor,
    attn_head_size: int,
    repeat_factor: int,
) -> torch.Tensor:
    expanded_idxs: torch.Tensor = idxs.unsqueeze(-1).expand(
        -1,
        -1,
        -1,
        attn_head_size,
    )
    repeated_vectors: torch.Tensor = vectors.repeat(1, 1, repeat_factor, 1)
    return torch.gather(repeated_vectors, 2, expanded_idxs)


def _old_repeat_lsh_forward_output(
    attention: LSHSelfAttention,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    num_hashes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sequence_length: int = hidden_states.shape[1]
    batch_size: int = hidden_states.shape[0]
    query_key_value_vectors: torch.Tensor = attention.query_key_value(hidden_states)
    query_key_vectors: torch.Tensor
    value_vectors: torch.Tensor
    query_key_vectors, value_vectors = query_key_value_vectors.split(
        attention.all_head_size,
        dim=-1,
    )

    query_key_vectors = split_hidden_size_dim(
        query_key_vectors,
        attention.num_attention_heads,
        attention.attention_head_size,
    )
    value_vectors = split_hidden_size_dim(
        value_vectors,
        attention.num_attention_heads,
        attention.attention_head_size,
    )

    buckets: torch.Tensor = attention._hash_vectors(
        query_key_vectors,
        num_hashes,
        attention_mask,
    )
    sorted_bucket_idx: torch.Tensor
    undo_sorted_bucket_idx: torch.Tensor
    sorted_bucket_idx, undo_sorted_bucket_idx = attention._get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets,
        stable_sort=True,
    )
    sorted_bucket_idx_per_hash: torch.Tensor = sorted_bucket_idx % sequence_length

    # Old implementation repeated QK/V by num_hashes before gathering. This is behaviorally equivalent because
    # `sorted_bucket_idx_per_hash` is already reduced modulo the original sequence length, but it allocates a
    # num_hashes-fold source tensor that the optimized implementation avoids.
    query_key_vectors = _old_repeat_gather_by_expansion(
        query_key_vectors,
        sorted_bucket_idx_per_hash,
        attention.attention_head_size,
        repeat_factor=num_hashes,
    )
    value_vectors = _old_repeat_gather_by_expansion(
        value_vectors,
        sorted_bucket_idx_per_hash,
        attention.attention_head_size,
        repeat_factor=num_hashes,
    )

    query_key_vectors = attention._split_seq_length_dim_to(
        query_key_vectors,
        -1,
        attention.chunk_length,
        attention.num_attention_heads,
        attention.attention_head_size,
    )
    value_vectors = attention._split_seq_length_dim_to(
        value_vectors,
        -1,
        attention.chunk_length,
        attention.num_attention_heads,
        attention.attention_head_size,
    )

    key_vectors: torch.Tensor = attention._len_and_dim_norm(
        query_key_vectors,
        math.sqrt(float(attention.attention_head_size)),
    )
    out_vectors: torch.Tensor
    logits: torch.Tensor
    out_vectors, logits = attention._attend(
        query_vectors=query_key_vectors,
        key_vectors=key_vectors,
        value_vectors=value_vectors,
        sorted_bucket_idx_per_hash=sorted_bucket_idx_per_hash,
        attention_mask=attention_mask,
        head_mask=None,
        do_standard_self_attention=False,
        num_hashes=num_hashes,
    )

    out_vectors = torch.gather(
        out_vectors,
        2,
        undo_sorted_bucket_idx.unsqueeze(-1).expand(out_vectors.shape),
    )
    logits = torch.gather(logits, 2, undo_sorted_bucket_idx)

    if num_hashes > 1:
        out_vectors = attention._split_seq_length_dim_to(
            out_vectors,
            num_hashes,
            sequence_length,
            attention.num_attention_heads,
            attention.attention_head_size,
        )
        logits = attention._split_seq_length_dim_to(
            logits,
            num_hashes,
            sequence_length,
            attention.num_attention_heads,
            attention.attention_head_size,
        ).unsqueeze(-1)
        probs_vectors: torch.Tensor = torch.exp(logits - torch.logsumexp(logits, dim=2, keepdim=True))
        out_vectors = torch.sum(out_vectors * probs_vectors, dim=2)

    out_vectors = merge_hidden_size_dims(
        out_vectors,
        attention.num_attention_heads,
        attention.attention_head_size,
    )
    return out_vectors, buckets.view(
        batch_size,
        attention.num_attention_heads,
        num_hashes,
        -1,
    )


def _old_concat_signed_bucket_argmax(rotated_vectors: torch.Tensor) -> torch.Tensor:
    return torch.cat([rotated_vectors, -rotated_vectors], dim=-1).argmax(dim=-1)


def _old_concat_hash_vectors(
    attention: LSHSelfAttention,
    vectors: torch.Tensor,
    random_rotations: torch.Tensor,
    num_hashes: int,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    batch_size: int = vectors.shape[0]
    rotated_vectors: torch.Tensor = torch.einsum(
        "bmtd,mdhr->bmhtr",
        vectors.detach(),
        random_rotations,
    )

    buckets: torch.Tensor
    num_buckets: int
    num_bucket_config = attention.num_buckets

    assert num_bucket_config is not None

    if isinstance(num_bucket_config, int) or len(num_bucket_config) == 1:
        num_buckets = num_bucket_config if isinstance(num_bucket_config, int) else num_bucket_config[0]
        buckets = _old_concat_signed_bucket_argmax(rotated_vectors)
    else:
        num_buckets = 1
        buckets = torch.zeros(
            rotated_vectors.shape[:-1],
            dtype=torch.long,
            device=rotated_vectors.device,
        )
        cur_sum = 0
        cur_product = 1

        for bucket_factor in num_bucket_config:
            rotated_vectors_factor = rotated_vectors[..., cur_sum : cur_sum + (bucket_factor // 2)]
            cur_sum += bucket_factor // 2
            buckets = buckets + cur_product * _old_concat_signed_bucket_argmax(rotated_vectors_factor)
            cur_product *= bucket_factor
            num_buckets *= bucket_factor

    if attention_mask is not None and (attention_mask.sum().item() < batch_size * attention_mask.shape[-1]):
        num_buckets += 1
        buckets_mask = attention_mask.to(torch.bool)[:, None, None, :].expand(buckets.shape)
        buckets = torch.where(
            buckets_mask,
            buckets,
            torch.tensor(num_buckets - 1, dtype=torch.long, device=buckets.device),
        )

    offsets: torch.Tensor = torch.arange(num_hashes, device=vectors.device)
    offsets = (offsets * num_buckets).view((1, 1, -1, 1))
    offsets = offsets.expand((batch_size, attention.num_attention_heads) + offsets.shape[-2:])
    return (buckets + offsets).flatten(start_dim=2, end_dim=3)


def test_lsh_attention_requires_lsh_bucket_config() -> None:
    config = ConfigCustomReformerEncoder(
        attn_layers=["lsh"],
        hidden_size=HIDDEN_SIZE,
        config_attention=ConfigAttention(
            attn_head_size=HEAD_SIZE,
            num_attn_heads=NUM_HEADS,
            config_bucket_attention=ConfigBucketAttention(),
        ),
    )

    with pytest.raises(ValueError, match="config_lsh_attention"):
        LSHSelfAttention(config)


@pytest.mark.parametrize("num_hashes", (0, -1))
def test_forward_rejects_invalid_num_hashes_override(num_hashes: int) -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())

    with pytest.raises(ValueError, match="num_hashes"):
        attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            num_hashes=num_hashes,
        )


def test_standard_attention_path_returns_hidden_states_without_probabilities() -> None:
    sequence_length = 8
    hidden_states, attention_mask = _representative_batch(sequence_length)
    attention = LSHSelfAttention(_config(chunk_length=sequence_length))
    attention.eval()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (BATCH_SIZE, sequence_length, HIDDEN_SIZE)
    assert output.buckets is None
    assert torch.isfinite(output.hidden_states).all()


def test_standard_attention_path_allows_non_divisible_sequence_length() -> None:
    sequence_length = 6
    hidden_states, attention_mask = _representative_batch(sequence_length)
    attention = LSHSelfAttention(_config(chunk_length=8))
    attention.eval()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (BATCH_SIZE, sequence_length, HIDDEN_SIZE)
    assert output.buckets is None
    assert torch.isfinite(output.hidden_states).all()


def test_standard_attention_path_accepts_encoder_style_head_mask() -> None:
    sequence_length = 8
    hidden_states, attention_mask = _representative_batch(sequence_length)
    attention = LSHSelfAttention(_config(chunk_length=sequence_length))
    attention.eval()
    head_mask = torch.tensor([0.0, 1.0]).view(1, NUM_HEADS, 1, 1, 1)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

    assert torch.allclose(
        output.hidden_states[..., :HEAD_SIZE],
        torch.zeros_like(output.hidden_states[..., :HEAD_SIZE]),
    )
    assert output.hidden_states[..., HEAD_SIZE:].abs().sum() > 0


def test_chunked_lsh_path_returns_padded_hash_buckets() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())
    attention.eval()

    with torch.no_grad():
        output = attention(hidden_states=hidden_states, attention_mask=attention_mask)

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert output.buckets is not None
    assert output.buckets.shape == (BATCH_SIZE, NUM_HEADS, NUM_HASHES, SEQUENCE_LENGTH)
    assert torch.isfinite(output.hidden_states).all()

    expected_padding_buckets = torch.tensor([NUM_BUCKETS, 2 * NUM_BUCKETS + 1]).view(1, NUM_HASHES, 1)
    assert torch.equal(
        output.buckets[1, :, :, SEQUENCE_LENGTH - 5 :],
        expected_padding_buckets.expand(NUM_HEADS, -1, 5),
    )


def test_single_hash_chunked_lsh_records_bucket_attention_diagnostics() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=1), layer_id=3)

    original_logs = dict(tensorboard_logger.tensorboard_logs)
    original_should_record = tensorboard_logger.should_record_step_summaries

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 11
        tensorboard_logger.should_record_step_summaries = True

        output = attention(hidden_states=hidden_states, attention_mask=attention_mask)

        assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
        assert (
            "train/step/bucket_attention/layer_3/same_bucket_attention_mass_lift" in tensorboard_logger.tensorboard_logs
        )
        assert "train/step/bucket_attention/layer_3/actual_attention_mass_lift" in tensorboard_logger.tensorboard_logs
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)
        tensorboard_logger.should_record_step_summaries = original_should_record


def test_lsh_diagnostic_teacher_uses_single_attention_score_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = LSHSelfAttention(
        _config(
            chunk_length=2,
            num_buckets=4,
            num_hashes=1,
        )
    )
    torch.manual_seed(123)
    batch_size = 1
    sequence_length = 6
    query_key_vectors = torch.randn(
        batch_size,
        NUM_HEADS,
        sequence_length,
        HEAD_SIZE,
    )
    buckets = torch.arange(sequence_length).remainder(4).view(1, 1, sequence_length)
    buckets = buckets.expand(batch_size, NUM_HEADS, sequence_length).contiguous()
    attention_mask = torch.ones(batch_size, sequence_length, dtype=torch.bool)
    captured: dict[str, Any] = {}

    def _capture_lsh_diagnostics(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(
        lsh_attention_module,
        "record_lsh_bucket_attention_diagnostics",
        _capture_lsh_diagnostics,
    )

    original_should_record = tensorboard_logger.should_record_step_summaries
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.should_record_step_summaries = True
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 7

        attention._record_lsh_bucket_attention_diagnostics(
            query_key_vectors=query_key_vectors,
            buckets=buckets,
            attention_mask=attention_mask,
            sequence_length=sequence_length,
            num_hashes=1,
        )
    finally:
        tensorboard_logger.should_record_step_summaries = original_should_record
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)

    sampled_batch_ids = captured["sampled_batch_ids"]
    sampled_token_ids = captured["sampled_token_ids"]
    sampled_seq_ids = sampled_token_ids - sampled_batch_ids * sequence_length

    length_normalized_keys = (
        attention._len_norm(query_key_vectors)
        .transpose(
            1,
            2,
        )
        .reshape(batch_size, sequence_length, attention.all_head_size)
    )
    expected_sampled_keys = length_normalized_keys[
        sampled_batch_ids,
        sampled_seq_ids,
    ]
    old_double_scaled_keys = (
        attention._len_and_dim_norm(
            query_key_vectors,
            sqrt_num=math.sqrt(float(HEAD_SIZE)),
        )
        .transpose(1, 2)
        .reshape(batch_size, sequence_length, attention.all_head_size)[
            sampled_batch_ids,
            sampled_seq_ids,
        ]
    )

    assert torch.allclose(captured["sampled_keys"], expected_sampled_keys)
    assert not torch.allclose(captured["sampled_keys"], old_double_scaled_keys)

    valid_pair_mask = (
        captured["sampled_valid_mask"][:, :, None].bool()
        & captured["sampled_valid_mask"][:, None, :].bool()
        & sampled_batch_ids[:, :, None].eq(sampled_batch_ids[:, None, :])
        & sampled_token_ids[:, :, None].ne(sampled_token_ids[:, None, :])
    )
    row_teacher, _ = QuarkAttention._mutual_attention_teacher(
        sampled_queries=captured["sampled_queries"],
        sampled_keys=captured["sampled_keys"],
        num_attn_heads=NUM_HEADS,
        attn_head_size=HEAD_SIZE,
        valid_pair_mask=valid_pair_mask,
    )
    sampled_queries_by_head = (
        captured["sampled_queries"]
        .float()
        .view(
            batch_size,
            -1,
            NUM_HEADS,
            HEAD_SIZE,
        )
    )
    expected_keys_by_head = expected_sampled_keys.float().view(
        batch_size,
        -1,
        NUM_HEADS,
        HEAD_SIZE,
    )
    reference_scores = torch.einsum(
        "bqhd,bkhd->bhqk",
        sampled_queries_by_head,
        expected_keys_by_head,
    ) / math.sqrt(float(HEAD_SIZE))
    reference_teacher = QuarkAttention._masked_softmax_zero(
        logits=reference_scores,
        mask=valid_pair_mask[:, None, :, :],
        dim=-1,
    )
    old_keys_by_head = old_double_scaled_keys.float().view(
        batch_size,
        -1,
        NUM_HEADS,
        HEAD_SIZE,
    )
    old_scores = torch.einsum(
        "bqhd,bkhd->bhqk",
        sampled_queries_by_head,
        old_keys_by_head,
    ) / math.sqrt(float(HEAD_SIZE))
    old_teacher = QuarkAttention._masked_softmax_zero(
        logits=old_scores,
        mask=valid_pair_mask[:, None, :, :],
        dim=-1,
    )

    assert torch.allclose(row_teacher, reference_teacher)
    assert not torch.allclose(row_teacher, old_teacher)


def test_chunked_lsh_zeroes_padded_query_outputs() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())
    attention.eval()

    with torch.no_grad():
        output = attention(hidden_states=hidden_states, attention_mask=attention_mask)

    assert torch.allclose(
        output.hidden_states[~attention_mask],
        torch.zeros_like(output.hidden_states[~attention_mask]),
    )
    assert torch.isfinite(output.hidden_states[attention_mask]).all()
    assert output.hidden_states[attention_mask].abs().sum() > 0


def test_single_hash_chunked_lsh_uses_sdpa_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=1))
    attention.eval()
    sdpa_calls = 0

    original_sdpa = attention._attend_sdpa_single_hash

    def record_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal sdpa_calls
        sdpa_calls += 1
        return cast(Any, original_sdpa)(*args, **kwargs)

    def fail_manual(*args: object, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("single-hash chunked LSH should use SDPA attention")

    monkeypatch.setattr(attention, "_attend_sdpa_single_hash", record_sdpa)
    monkeypatch.setattr(attention, "_attend", fail_manual)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert sdpa_calls == 1
    assert torch.isfinite(output.hidden_states).all()


def test_single_hash_chunked_lsh_sdpa_applies_head_mask() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=1))
    attention.eval()
    head_mask = torch.tensor([0.0, 1.0]).view(1, NUM_HEADS, 1, 1, 1)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
        )

    assert torch.allclose(
        output.hidden_states[..., :HEAD_SIZE],
        torch.zeros_like(output.hidden_states[..., :HEAD_SIZE]),
    )
    assert output.hidden_states[..., HEAD_SIZE:].abs().sum() > 0


def test_single_hash_chunked_lsh_sdpa_backward_produces_projection_gradients() -> None:
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.clone().requires_grad_(True)
    attention = LSHSelfAttention(_config(num_hashes=1))
    attention.train()

    output = attention(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
    )
    loss = output.hidden_states[attention_mask].pow(2).mean()
    loss.backward()

    assert attention.query_key_value.weight.grad is not None
    assert torch.isfinite(attention.query_key_value.weight.grad).all()
    assert attention.query_key_value.weight.grad.abs().sum() > 0


def test_chunked_lsh_returns_expected_hidden_state_shape() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=2))
    attention.eval()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert output.hidden_states.shape == (BATCH_SIZE, SEQUENCE_LENGTH, HIDDEN_SIZE)
    assert torch.isfinite(output.hidden_states).all()


def test_multi_hash_lsh_preserves_fallback_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=2))
    attention.eval()

    def fail_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("num_hashes > 1 should use fallback attention")

    monkeypatch.setattr(attention, "_attend_sdpa_single_hash", fail_sdpa)

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert torch.isfinite(output.hidden_states).all()


def test_multi_hash_lsh_adjacent_chunks_do_not_cross_hash_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = LSHSelfAttention(
        _config(
            chunk_length=1,
            num_hashes=2,
            num_chunks_before=0,
            num_chunks_after=1,
        )
    )
    query_vectors = torch.zeros(1, 1, 4, 1, HEAD_SIZE)
    key_vectors = torch.zeros_like(query_vectors)
    value_vectors = torch.zeros_like(query_vectors)
    sorted_bucket_idx_per_hash = torch.tensor([[[0, 1, 100, 101]]])
    captured_key_indices: list[torch.Tensor] = []
    original_compute_attn_mask = attention._compute_attn_mask

    def capture_compute_attn_mask(
        query_indices: torch.Tensor,
        key_indices: torch.Tensor,
        attention_mask: torch.Tensor | None,
        query_key_dot_shape: torch.Size | tuple[int, ...],
        do_standard_self_attention: bool,
    ) -> torch.Tensor | None:
        captured_key_indices.append(key_indices.detach().clone())
        return original_compute_attn_mask(
            query_indices=query_indices,
            key_indices=key_indices,
            attention_mask=attention_mask,
            query_key_dot_shape=query_key_dot_shape,
            do_standard_self_attention=do_standard_self_attention,
        )

    monkeypatch.setattr(attention, "_compute_attn_mask", capture_compute_attn_mask)

    attention._attend(
        query_vectors=query_vectors,
        key_vectors=key_vectors,
        value_vectors=value_vectors,
        sorted_bucket_idx_per_hash=sorted_bucket_idx_per_hash,
        attention_mask=None,
        head_mask=None,
        do_standard_self_attention=False,
        num_hashes=2,
    )

    assert len(captured_key_indices) == 1
    key_indices = captured_key_indices[0]
    assert key_indices.shape == (1, 1, 2, 2, 2)
    assert torch.equal(key_indices[0, 0, 0, 1], torch.tensor([1, 0]))
    assert torch.equal(key_indices[0, 0, 1, 0], torch.tensor([100, 101]))


def test_multi_hash_lsh_forward_backward_shape_smoke() -> None:
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.clone().requires_grad_(True)
    attention = LSHSelfAttention(_config(num_hashes=3))
    attention.train()

    output = attention(hidden_states=hidden_states, attention_mask=attention_mask)
    loss = output.hidden_states[attention_mask].pow(2).mean()
    loss.backward()

    assert output.hidden_states.shape == hidden_states.shape
    assert output.buckets is not None
    assert output.buckets.shape == (BATCH_SIZE, NUM_HEADS, 3, SEQUENCE_LENGTH)
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def test_bf16_amp_multi_hash_manual_lsh_forward_backward_is_finite() -> None:
    device = _bf16_amp_device()
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.to(device).requires_grad_(True)
    attention_mask = attention_mask.to(device)
    attention = LSHSelfAttention(_config(num_hashes=2)).to(device)
    attention.train()

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        loss = output.hidden_states[attention_mask].pow(2).mean()

    assert torch.isfinite(output.hidden_states).all()
    assert torch.isfinite(loss)

    loss.backward()

    assert attention.query_key_value.weight.grad is not None
    assert torch.isfinite(attention.query_key_value.weight.grad).all()
    assert attention.query_key_value.weight.grad.abs().sum() > 0


def test_bf16_amp_multi_hash_manual_lsh_zeroes_padded_query_outputs() -> None:
    device = _bf16_amp_device()
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.to(device)
    attention_mask = attention_mask.to(device)
    attention = LSHSelfAttention(_config(num_hashes=2)).to(device)
    attention.eval()

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

    assert torch.isfinite(output.hidden_states).all()
    assert torch.allclose(
        output.hidden_states[~attention_mask],
        torch.zeros_like(output.hidden_states[~attention_mask]),
    )
    assert output.hidden_states[attention_mask].abs().sum() > 0


def test_chunked_lsh_rejects_non_divisible_sequence_length() -> None:
    hidden_states, attention_mask = _representative_batch(sequence_length=10)
    attention = LSHSelfAttention(_config(chunk_length=4))
    attention.eval()

    with pytest.raises(ValueError, match="sequence_length=10.*chunk_length=4.*Pad"):
        attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )


def test_cached_lsh_buckets_reproduce_chunked_attention_output() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())
    attention.eval()

    with torch.no_grad():
        first_output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        cached_output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            buckets=first_output.buckets,
        )

    assert first_output.buckets is not None
    assert cached_output.buckets is not None
    assert torch.equal(cached_output.buckets, first_output.buckets)
    assert torch.allclose(cached_output.hidden_states, first_output.hidden_states)


def test_chunked_lsh_output_matches_old_repeat_gather_reference() -> None:
    hidden_states, attention_mask = _representative_batch()
    optimized_attention = LSHSelfAttention(_config())
    reference_attention = LSHSelfAttention(_config())
    reference_attention.load_state_dict(optimized_attention.state_dict())
    optimized_attention.eval()
    reference_attention.eval()

    with torch.no_grad():
        optimized_output = optimized_attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )
        expected_hidden_states, expected_buckets = _old_repeat_lsh_forward_output(
            attention=reference_attention,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            num_hashes=NUM_HASHES,
        )
        expected_hidden_states = expected_hidden_states * attention_mask.unsqueeze(-1).type_as(expected_hidden_states)

    assert optimized_output.buckets is not None
    assert torch.equal(optimized_output.buckets, expected_buckets)
    assert torch.allclose(
        optimized_output.hidden_states,
        expected_hidden_states,
        atol=1e-6,
    )


def test_forward_with_hash_override_changes_returned_bucket_rounds() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_hashes=1))
    attention.eval()

    with torch.no_grad():
        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            num_hashes=3,
        )

    assert output.buckets is not None
    assert output.buckets.shape == (BATCH_SIZE, NUM_HEADS, 3, SEQUENCE_LENGTH)


def test_hash_vectors_is_deterministic_and_detached() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())
    vectors = _project_lsh_query_key_vectors(attention, hidden_states).requires_grad_(True)

    buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    repeated_buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert buckets.shape == (BATCH_SIZE, NUM_HEADS, NUM_HASHES * SEQUENCE_LENGTH)
    assert not buckets.requires_grad
    assert torch.equal(repeated_buckets, buckets)


def test_unseeded_hash_generator_advances_between_calls() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    attention.train()
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    bucket_samples = [
        attention._hash_vectors(
            vectors=vectors,
            num_hashes=NUM_HASHES,
            attention_mask=attention_mask,
        )
        for _ in range(5)
    ]

    first_sample = bucket_samples[0]
    assert any(not torch.equal(first_sample, sample) for sample in bucket_samples[1:])


def test_train_hash_call_increments_training_hash_counter() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    attention.train()
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    assert int(attention.hash_call_count_tensor.item()) == 0

    attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert int(attention.hash_call_count_tensor.item()) == 1


def test_hash_vectors_does_not_read_tensor_items_in_hot_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    attention.train()
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    def fail_item(self: torch.Tensor) -> int:
        del self
        raise AssertionError("LSH hash generation must not read tensor scalars")

    monkeypatch.setattr(torch.Tensor, "item", fail_item)

    buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert buckets.shape == (BATCH_SIZE, NUM_HEADS, NUM_HASHES * SEQUENCE_LENGTH)


def test_eval_hash_call_does_not_increment_training_hash_counter() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    attention.eval()
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    first_buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    second_buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert int(attention.hash_call_count_tensor.item()) == 0
    assert torch.equal(first_buckets, second_buckets)


def test_eval_forward_between_train_forwards_does_not_change_training_hash_stream() -> None:
    hidden_states, attention_mask = _representative_batch()
    first_attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    second_attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    second_attention.load_state_dict(first_attention.state_dict())

    first_attention.train()
    with torch.no_grad():
        first_attention(hidden_states=hidden_states, attention_mask=attention_mask)
    first_attention.eval()
    with torch.no_grad():
        first_attention(hidden_states=hidden_states, attention_mask=attention_mask)
    first_attention.train()
    with torch.no_grad():
        bucket_after_eval = first_attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        ).buckets

    second_attention.train()
    with torch.no_grad():
        second_attention(hidden_states=hidden_states, attention_mask=attention_mask)
        bucket_without_eval = second_attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        ).buckets

    assert bucket_after_eval is not None
    assert bucket_without_eval is not None
    assert torch.equal(bucket_after_eval, bucket_without_eval)
    assert int(first_attention.hash_call_count_tensor.item()) == 2
    assert int(second_attention.hash_call_count_tensor.item()) == 2


def test_hash_vectors_use_layer_specific_streams_with_same_global_seed() -> None:
    _, attention_mask = _representative_batch()
    vectors = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)

    torch.manual_seed(123)
    first_attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32), layer_id=0)
    torch.manual_seed(123)
    second_attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32), layer_id=1)

    first_buckets = first_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    second_buckets = second_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert not torch.equal(
        first_attention.hash_layer_seed_tensor,
        second_attention.hash_layer_seed_tensor,
    )
    assert not torch.equal(first_buckets, second_buckets)


def test_explicit_hash_seed_is_reproducible_but_layer_decorrelated() -> None:
    _, attention_mask = _representative_batch()
    vectors = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    first_attention = LSHSelfAttention(_config(attn_seed=37, num_buckets=32), layer_id=0)
    second_attention = LSHSelfAttention(_config(attn_seed=37, num_buckets=32), layer_id=1)

    first_buckets = first_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    repeated_first_buckets = first_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    second_buckets = second_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert torch.equal(first_buckets, repeated_first_buckets)
    assert not torch.equal(first_buckets, second_buckets)


def test_unseeded_hash_stream_resumes_from_state_dict() -> None:
    _, attention_mask = _representative_batch()
    vectors = torch.randn(BATCH_SIZE, NUM_HEADS, SEQUENCE_LENGTH, HEAD_SIZE)
    config = _config(attn_seed=None, num_buckets=32)
    attention = LSHSelfAttention(config, layer_id=0)
    attention.train()

    attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    state_dict = {name: tensor.detach().clone() for name, tensor in attention.state_dict().items()}
    expected_next_buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    restored_attention = LSHSelfAttention(config, layer_id=0)
    restored_attention.load_state_dict(state_dict)
    restored_attention.train()
    actual_next_buckets = restored_attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert torch.equal(actual_next_buckets, expected_next_buckets)


def test_hash_vectors_does_not_perturb_global_rng_stream() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=None, num_buckets=32))
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    torch.manual_seed(1234)
    expected_random = torch.rand(5)

    torch.manual_seed(1234)
    attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    actual_random = torch.rand(5)

    assert torch.equal(actual_random, expected_random)


def test_hash_vectors_bf16_autocast_matches_fp32_bucket_ids() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(attn_seed=37, num_buckets=32))
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    expected = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    with torch.autocast(device_type=vectors.device.type, dtype=torch.bfloat16):
        actual = attention._hash_vectors(
            vectors=vectors,
            num_hashes=NUM_HASHES,
            attention_mask=attention_mask,
        )

    assert torch.equal(actual, expected)


def test_hash_vectors_with_all_true_mask_reserves_extra_bucket_without_padding() -> None:
    hidden_states, _ = _representative_batch()
    attention = LSHSelfAttention(_config())
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)
    all_true_mask = torch.ones(BATCH_SIZE, SEQUENCE_LENGTH, dtype=torch.bool)

    buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=all_true_mask,
    )

    assert buckets.shape == (BATCH_SIZE, NUM_HEADS, NUM_HASHES * SEQUENCE_LENGTH)
    assert buckets.min() >= 0
    assert buckets.max() <= (NUM_BUCKETS + 1) * NUM_HASHES - 2


def test_hash_vectors_assigns_masked_tokens_to_padding_bucket() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config())
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    ).view(BATCH_SIZE, NUM_HEADS, NUM_HASHES, SEQUENCE_LENGTH)

    expected_padding_buckets = torch.tensor([NUM_BUCKETS, 2 * NUM_BUCKETS + 1]).view(1, NUM_HASHES, 1)

    assert torch.equal(
        buckets[1, :, :, SEQUENCE_LENGTH - 5 :],
        expected_padding_buckets.expand(NUM_HEADS, -1, 5),
    )


def test_signed_bucket_argmax_matches_old_concat_semantics_with_ties() -> None:
    rotated_vectors = torch.tensor(
        [
            [1.0, -1.0],
            [-1.0, 1.0],
            [-2.0, -1.0],
            [0.0, 0.0],
        ]
    )

    actual = LSHSelfAttention._signed_bucket_argmax(rotated_vectors)
    expected = _old_concat_signed_bucket_argmax(rotated_vectors)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_buckets", [NUM_BUCKETS, [4, 4]])
def test_hash_vectors_matches_old_concat_bucket_selection_for_fixed_rotations(
    monkeypatch: pytest.MonkeyPatch,
    num_buckets: int | list[int],
) -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_buckets=num_buckets))
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)
    rotation_size = num_buckets if isinstance(num_buckets, int) else sum(bucket_factor for bucket_factor in num_buckets)
    torch.manual_seed(31)
    random_rotations = torch.randn(
        NUM_HEADS,
        HEAD_SIZE,
        NUM_HASHES,
        rotation_size // 2,
    )

    def fake_randn(*args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        return random_rotations.to(device=vectors.device, dtype=vectors.dtype)

    monkeypatch.setattr(torch, "randn", fake_randn)

    actual = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )
    expected = _old_concat_hash_vectors(
        attention=attention,
        vectors=vectors,
        random_rotations=random_rotations,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert torch.equal(actual, expected)


def test_hash_vectors_supports_factorized_bucket_counts() -> None:
    hidden_states, attention_mask = _representative_batch()
    attention = LSHSelfAttention(_config(num_buckets=[4, 4]))
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    buckets = attention._hash_vectors(
        vectors=vectors,
        num_hashes=NUM_HASHES,
        attention_mask=attention_mask,
    )

    assert buckets.shape == (BATCH_SIZE, NUM_HEADS, NUM_HASHES * SEQUENCE_LENGTH)
    assert buckets.min() >= 0
    assert buckets.max() <= 33


def test_hash_vectors_requires_bucket_count_before_hashing() -> None:
    hidden_states, _ = _representative_batch()
    attention = LSHSelfAttention(_config(num_buckets=None))
    vectors = _project_lsh_query_key_vectors(attention, hidden_states)

    with pytest.raises(ValueError, match="num_buckets"):
        attention._hash_vectors(
            vectors=vectors,
            num_hashes=NUM_HASHES,
            attention_mask=None,
        )


def test_set_num_buckets_infers_integer_and_factorized_counts() -> None:
    integer_attention = LSHSelfAttention(_config(num_buckets=None, chunk_length=4, max_sequence_length=64))
    integer_attention._set_num_buckets(sequence_length=16)

    assert integer_attention.num_buckets == 8
    assert integer_attention.lsh_config.num_buckets == 8

    factorized_attention = LSHSelfAttention(_config(num_buckets=None, chunk_length=4, max_sequence_length=1024))
    factorized_attention._set_num_buckets(sequence_length=512)

    assert factorized_attention.num_buckets == [16, 16]
    assert factorized_attention.lsh_config.num_buckets == [16, 16]


def test_compute_attention_mask_handles_standard_padding_and_causal_mask() -> None:
    query_indices = torch.arange(4).view(1, 1, 4)
    key_indices = query_indices
    attention_mask = torch.tensor([[True, True, False, True]])
    query_key_dot_shape = (1, 1, 4, 4)

    encoder_attention = LSHSelfAttention(_config(chunk_length=4))
    encoder_mask = encoder_attention._compute_attn_mask(
        query_indices=query_indices,
        key_indices=key_indices,
        attention_mask=attention_mask,
        query_key_dot_shape=query_key_dot_shape,
        do_standard_self_attention=True,
    )

    assert encoder_mask is not None
    assert encoder_mask.shape == query_key_dot_shape
    assert torch.equal(
        encoder_mask,
        attention_mask[:, None, None, :].expand(query_key_dot_shape),
    )

    decoder_attention = LSHSelfAttention(_config(chunk_length=4, is_decoder=True))
    decoder_mask = decoder_attention._compute_attn_mask(
        query_indices=query_indices,
        key_indices=key_indices,
        attention_mask=attention_mask,
        query_key_dot_shape=query_key_dot_shape,
        do_standard_self_attention=True,
    )

    expected_decoder_mask = torch.tril(torch.ones(4, 4, dtype=torch.bool)).view(1, 1, 4, 4)
    expected_decoder_mask = expected_decoder_mask & attention_mask[:, None, None, :].expand(query_key_dot_shape)
    assert decoder_mask is not None
    assert torch.equal(decoder_mask, expected_decoder_mask)


def test_compute_attention_mask_gathers_chunked_padding_mask() -> None:
    attention = LSHSelfAttention(_config(num_chunks_before=0, num_chunks_after=0))
    query_indices = torch.tensor([[[[0, 2], [1, 3]]]])
    key_indices = torch.tensor([[[[2, 0], [3, 1]]]])
    attention_mask = torch.tensor([[True, False, True, False]])
    query_key_dot_shape = (1, 1, 2, 2, 2)

    mask = attention._compute_attn_mask(
        query_indices=query_indices,
        key_indices=key_indices,
        attention_mask=attention_mask,
        query_key_dot_shape=query_key_dot_shape,
        do_standard_self_attention=False,
    )

    expected_key_mask = torch.tensor([[[[True, True], [False, False]]]])
    assert mask is not None
    assert torch.equal(mask, expected_key_mask.unsqueeze(-2).expand(query_key_dot_shape))


def test_len_and_dim_norm_matches_expected_root_mean_square_scaling() -> None:
    attention = LSHSelfAttention(_config())
    vectors = torch.tensor([[[[3.0, 4.0], [0.0, 2.0]]]])

    normalized = attention._len_and_dim_norm(vectors, sqrt_num=2.0)
    expected_len_norm = vectors * torch.rsqrt(torch.mean(vectors**2, dim=-1, keepdim=True) + 1e-6)

    assert torch.allclose(normalized, expected_len_norm / 2.0)


def test_lsh_attention_fused_projection_matches_separate_projection_reference() -> None:
    sequence_length = 8
    hidden_states, attention_mask = _representative_batch(sequence_length)
    attention = LSHSelfAttention(_config(chunk_length=sequence_length))
    attention.eval()

    torch.manual_seed(43)
    query_key_weight = torch.randn(NUM_HEADS * HEAD_SIZE, HIDDEN_SIZE)
    value_weight = torch.randn(NUM_HEADS * HEAD_SIZE, HIDDEN_SIZE)

    with torch.no_grad():
        attention.query_key_value.weight.copy_(torch.cat([query_key_weight, value_weight], dim=0))

        output = attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
        )

        query_key_vectors = F.linear(hidden_states, query_key_weight)
        value_vectors = F.linear(hidden_states, value_weight)

        query_key_vectors = split_hidden_size_dim(
            query_key_vectors,
            NUM_HEADS,
            HEAD_SIZE,
        )
        value_vectors = split_hidden_size_dim(
            value_vectors,
            NUM_HEADS,
            HEAD_SIZE,
        )
        sorted_bucket_idx = torch.arange(
            sequence_length,
            device=hidden_states.device,
        ).repeat(BATCH_SIZE, NUM_HEADS, 1)
        key_vectors = attention._len_and_dim_norm(
            query_key_vectors,
            math.sqrt(float(HEAD_SIZE)),
        )
        expected_vectors, _ = attention._attend(
            query_vectors=query_key_vectors,
            key_vectors=key_vectors,
            value_vectors=value_vectors,
            sorted_bucket_idx_per_hash=sorted_bucket_idx,
            attention_mask=attention_mask,
            head_mask=None,
            do_standard_self_attention=True,
        )
        expected = merge_hidden_size_dims(
            expected_vectors,
            NUM_HEADS,
            HEAD_SIZE,
        )
        expected = expected * attention_mask.unsqueeze(-1).type_as(expected)

    assert torch.allclose(output.hidden_states, expected, atol=1e-6)


def test_chunked_lsh_backward_produces_finite_gradients() -> None:
    hidden_states, attention_mask = _representative_batch()
    hidden_states = hidden_states.clone().requires_grad_(True)
    attention = LSHSelfAttention(_config())
    attention.train()

    output = attention(hidden_states=hidden_states, attention_mask=attention_mask)
    loss = output.hidden_states[attention_mask].pow(2).mean()
    loss.backward()

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    assert hidden_states.grad[attention_mask].abs().sum() > 0
    assert attention.query_key_value.weight.grad is not None
    assert torch.isfinite(attention.query_key_value.weight.grad).all()
