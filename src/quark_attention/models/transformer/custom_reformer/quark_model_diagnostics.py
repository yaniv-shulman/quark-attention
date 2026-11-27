"""
QuARK model-level diagnostic helpers.

The functions in this module compute detached metrics for TensorBoard summaries. They do not participate in model
outputs, gradients, routing, or auxiliary objectives.
"""

import math
from typing import Dict, Optional, Tuple

import torch

from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_diagnostics import (
    _positive_component_summaries,
    _teacher_concentration_summaries,
    actual_sparse_reachability_mask,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import safe_divide


def _topk_bottomk_attention_masks(
    *,
    attention_probs: torch.Tensor,
    top_k: int,
    bottom_k: int,
    valid_pair_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Select top-k and bottom-k valid attention pairs for diagnostics.

    Args:
        attention_probs: Dense attention probabilities with shape
            `[rows, heads, samples, samples]`.
        top_k: Maximum number of strongest valid keys to select per query.
        bottom_k: Maximum number of weakest valid keys to select per query.
        valid_pair_mask: Valid pair mask with shape `[rows, samples, samples]`.

    Returns:
        Tuple `(top_mask, bottom_mask)` with float masks matching
        `attention_probs`.
    """
    num_keys: int = attention_probs.shape[-1]
    valid_pair_mask_heads: torch.Tensor = valid_pair_mask.unsqueeze(1)

    def _mask_for_k(*, largest: bool, k: int) -> torch.Tensor:
        if k <= 0:
            return torch.zeros_like(attention_probs)

        safe_k: int = min(k, num_keys)
        fill_value: float = -float("inf") if largest else float("inf")
        masked_scores: torch.Tensor = attention_probs.masked_fill(
            ~valid_pair_mask_heads,
            fill_value,
        )
        selected_values, selected_indices = torch.topk(
            masked_scores,
            k=safe_k,
            dim=-1,
            largest=largest,
        )
        selected_mask: torch.Tensor = torch.isfinite(selected_values)
        return torch.zeros_like(attention_probs).scatter(
            dim=-1,
            index=selected_indices,
            src=selected_mask.to(dtype=attention_probs.dtype),
        )

    return _mask_for_k(largest=True, k=top_k), _mask_for_k(
        largest=False,
        k=bottom_k,
    )


def _bucket_occupancy_summaries(
    *,
    full_bucket_ids: torch.Tensor,
    num_bucket_values: int,
) -> Dict[str, torch.Tensor]:
    """
    Compute full-sequence bucket occupancy summaries without token-by-bucket one-hot allocation.

    Args:
        full_bucket_ids: Hard bucket IDs with shape `[batch, heads, sequence]`. IDs outside `[0, num_bucket_values)` are
            treated as padding or sentinel values.
        num_bucket_values: Number of valid non-padding bucket IDs.

    Returns:
        Detached scalar summaries describing bucket usage across batch and head rows.
    """
    full_bucket_ids_for_occupancy: torch.Tensor = full_bucket_ids.to(dtype=torch.long)

    valid_full_bucket_mask: torch.Tensor = full_bucket_ids_for_occupancy.ge(0) & full_bucket_ids_for_occupancy.lt(
        num_bucket_values
    )

    bucket_counts: torch.Tensor = torch.zeros(
        *full_bucket_ids_for_occupancy.shape[:-1],
        num_bucket_values,
        device=full_bucket_ids_for_occupancy.device,
        dtype=torch.float32,
    )

    bucket_counts.scatter_add_(
        dim=-1,
        index=full_bucket_ids_for_occupancy.clamp(
            min=0,
            max=num_bucket_values - 1,
        ),
        src=valid_full_bucket_mask.to(dtype=bucket_counts.dtype),
    )

    valid_token_counts: torch.Tensor = valid_full_bucket_mask.sum(
        dim=-1,
        keepdim=True,
    ).to(dtype=bucket_counts.dtype)

    bucket_fractions: torch.Tensor = bucket_counts / valid_token_counts.clamp_min(1.0)

    bucket_entropy: torch.Tensor = -(bucket_fractions.clamp_min(1e-6).log() * bucket_fractions).sum(dim=-1)

    normalized_bucket_entropy: torch.Tensor = bucket_entropy / math.log(num_bucket_values)

    entropy_effective_bucket_count: torch.Tensor = bucket_entropy.exp()

    entropy_effective_bucket_fraction: torch.Tensor = entropy_effective_bucket_count / float(num_bucket_values)

    simpson_denominator: torch.Tensor = bucket_fractions.square().sum(dim=-1)
    simpson_effective_bucket_count: torch.Tensor = safe_divide(
        numerator=torch.ones_like(simpson_denominator),
        denominator=simpson_denominator,
        eps=1e-6,
    )
    simpson_effective_bucket_fraction: torch.Tensor = simpson_effective_bucket_count / float(num_bucket_values)
    max_bucket_occupancy_fraction: torch.Tensor = bucket_fractions.max(dim=-1).values
    valid_groups: torch.Tensor = valid_token_counts.squeeze(-1).gt(0)

    if not bool(valid_groups.any().item()):
        zero: torch.Tensor = bucket_counts.new_tensor(0.0)
        return {
            "active_bucket_fraction": zero,
            "entropy_effective_bucket_count": zero,
            "entropy_effective_bucket_fraction": zero,
            "effective_bucket_count": zero,
            "effective_bucket_fraction": zero,
            "simpson_effective_bucket_count": zero,
            "simpson_effective_bucket_fraction": zero,
            "max_bucket_occupancy_fraction": zero,
            "normalized_bucket_entropy": zero,
        }

    return {
        "active_bucket_fraction": bucket_counts.gt(0).to(dtype=torch.float32)[valid_groups].mean(),
        "entropy_effective_bucket_count": entropy_effective_bucket_count[valid_groups].mean(),
        "entropy_effective_bucket_fraction": entropy_effective_bucket_fraction[valid_groups].mean(),
        "effective_bucket_count": entropy_effective_bucket_count[valid_groups].mean(),
        "effective_bucket_fraction": entropy_effective_bucket_fraction[valid_groups].mean(),
        "simpson_effective_bucket_count": simpson_effective_bucket_count[valid_groups].mean(),
        "simpson_effective_bucket_fraction": simpson_effective_bucket_fraction[valid_groups].mean(),
        "max_bucket_occupancy_fraction": max_bucket_occupancy_fraction[valid_groups].mean(),
        "normalized_bucket_entropy": normalized_bucket_entropy[valid_groups].mean(),
    }


def _valid_sample_pair_mask(
    *,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Build the same-item, non-self sampled-pair mask used by diagnostics.

    Args:
        sampled_batch_ids: Batch row IDs with shape `[rows, samples]`.
        sampled_token_ids: Flattened original token IDs with shape `[rows, samples]`.
        sampled_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.

    Returns:
        Boolean valid pair mask with shape `[rows, samples, samples]`.
    """
    valid_sample_pairs: torch.Tensor = sampled_valid_mask[:, :, None].bool() & sampled_valid_mask[:, None, :].bool()

    same_batch_pairs: torch.Tensor = sampled_batch_ids[:, :, None].eq(sampled_batch_ids[:, None, :])

    not_self_pairs: torch.Tensor = sampled_token_ids[:, :, None].ne(sampled_token_ids[:, None, :])

    return valid_sample_pairs & same_batch_pairs & not_self_pairs


def _mean_over_item_head_groups(
    *,
    values: torch.Tensor,
    eligible_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Average per-item/head values over eligible groups only.

    Args:
        values: Per-item/head values with shape `[rows, heads]`.
        eligible_mask: Boolean item/head eligibility mask matching `values`.
        eps: Numerical stability epsilon.

    Returns:
        Scalar mean over eligible item/head groups.
    """
    eligible_weights: torch.Tensor = eligible_mask.to(
        device=values.device,
        dtype=values.dtype,
    )
    return safe_divide(
        numerator=(values * eligible_weights).sum(),
        denominator=eligible_weights.sum(),
        eps=eps,
    )


def _per_item_head_pair_mean(
    *,
    value: torch.Tensor,
    weights: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Compute a pair metric per item/head, then average eligible groups.

    Args:
        value: Pair values with shape `[rows, heads, samples, samples]`.
        weights: Pair weights broadcast-compatible with `value`.
        eps: Numerical stability epsilon.

    Returns:
        Scalar mean of per-item/head weighted pair means.
    """
    broadcast_weights: torch.Tensor = torch.broadcast_to(
        weights.to(device=value.device, dtype=value.dtype),
        value.shape,
    )
    numerator: torch.Tensor = (value * broadcast_weights).sum(dim=(-1, -2))
    denominator: torch.Tensor = broadcast_weights.sum(dim=(-1, -2))
    per_group_mean: torch.Tensor = safe_divide(
        numerator=numerator,
        denominator=denominator,
        eps=eps,
    )
    return _mean_over_item_head_groups(
        values=per_group_mean,
        eligible_mask=denominator.gt(0),
        eps=eps,
    )


def _per_item_head_query_mean(
    *,
    value: torch.Tensor,
    valid_query_mask: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Compute a query metric per item/head, then average eligible groups.

    Args:
        value: Query values with shape `[rows, heads, samples]`.
        valid_query_mask: Valid query mask with shape `[rows, samples]` or
            `[rows, heads, samples]`.
        eps: Numerical stability epsilon.

    Returns:
        Scalar mean of per-item/head query means.
    """
    if valid_query_mask.ndim == 2:
        query_weights: torch.Tensor = valid_query_mask[:, None, :]
    else:
        query_weights = valid_query_mask

    query_weights = torch.broadcast_to(
        query_weights.to(device=value.device, dtype=value.dtype),
        value.shape,
    )
    numerator: torch.Tensor = (value * query_weights).sum(dim=-1)
    denominator: torch.Tensor = query_weights.sum(dim=-1)
    per_group_mean: torch.Tensor = safe_divide(
        numerator=numerator,
        denominator=denominator,
        eps=eps,
    )
    return _mean_over_item_head_groups(
        values=per_group_mean,
        eligible_mask=denominator.gt(0),
        eps=eps,
    )


def _valid_key_count_summaries(
    *,
    valid_pair_mask: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Summarize valid sampled key counts per query.

    Args:
        valid_pair_mask: Valid pair mask with shape `[rows, samples, samples]`.
        sampled_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.

    Returns:
        Detached scalar summaries for sampled valid-key counts and pair density.
    """
    valid_key_counts: torch.Tensor = valid_pair_mask.sum(dim=-1).float()

    active_valid_key_counts: torch.Tensor = valid_key_counts[sampled_valid_mask.bool()]

    if active_valid_key_counts.numel() == 0:
        zero: torch.Tensor = valid_key_counts.new_tensor(0.0)
        return {
            "valid_key_count_mean": zero,
            "valid_key_count_min": zero,
            "valid_key_count_max": zero,
            "valid_pair_fraction": zero,
        }

    return {
        "valid_key_count_mean": active_valid_key_counts.mean(),
        "valid_key_count_min": active_valid_key_counts.min(),
        "valid_key_count_max": active_valid_key_counts.max(),
        "valid_pair_fraction": valid_pair_mask.float().mean(),
    }


def _raw_routing_logit_summaries(
    *,
    query_binary_logits: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    num_attn_heads: int,
    num_bits: int,
    temperature: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """
    Compute detached diagnostics for raw QuARK routing logits.

    Args:
        query_binary_logits: Raw encoder logits with shape `[rows, samples, heads * bits]`.
        sampled_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.
        num_attn_heads: Number of attention heads.
        num_bits: Number of bits per head.
        temperature: Relaxation temperature used to form soft bit probabilities.

    Returns:
        Detached scalar and histogram summaries for routing-logit behavior.
    """
    logits: torch.Tensor = (
        query_binary_logits.detach()
        .float()
        .view(
            query_binary_logits.shape[0],
            query_binary_logits.shape[1],
            num_attn_heads,
            num_bits,
        )
    )
    valid_mask: torch.Tensor = sampled_valid_mask.to(
        device=logits.device,
        dtype=torch.bool,
    )
    valid_logit_mask: torch.Tensor = valid_mask[:, :, None, None].expand_as(logits)

    valid_logits: torch.Tensor = logits[valid_logit_mask]

    if valid_logits.numel() == 0:
        zero: torch.Tensor = logits.new_tensor(0.0)
        return {
            "mean_abs_routing_logit": zero,
            "soft_bit_confidence_mean": zero,
            "soft_bits_near_threshold_fraction": zero,
            "hard_one_fraction_per_head_bit": torch.zeros(
                num_attn_heads,
                num_bits,
                device=logits.device,
                dtype=torch.float32,
            ),
            "hard_bit_imbalance_mean": zero,
            "near_constant_hard_bit_fraction": zero,
            "hard_one_fraction_min": zero,
            "hard_one_fraction_max": zero,
        }

    safe_temperature: float = max(float(temperature), 1e-6)
    soft_bit_probs: torch.Tensor = torch.sigmoid(logits / safe_temperature)
    valid_soft_probs: torch.Tensor = soft_bit_probs[valid_logit_mask]
    hard_bits: torch.Tensor = logits.gt(0.0).to(dtype=torch.float32)
    valid_mask_float: torch.Tensor = valid_mask.to(dtype=torch.float32)

    hard_one_counts: torch.Tensor = (hard_bits * valid_mask_float[:, :, None, None]).sum(dim=(0, 1))
    valid_token_count: torch.Tensor = valid_mask_float.sum().clamp_min(1.0)
    local_valid_token_counts: torch.Tensor = valid_mask_float.sum(dim=1)
    local_hard_one_fractions: torch.Tensor = safe_divide(
        numerator=(hard_bits * valid_mask_float[:, :, None, None]).sum(dim=1),
        denominator=local_valid_token_counts[:, None, None],
        eps=1e-6,
    )
    valid_rows: torch.Tensor = local_valid_token_counts.gt(0)
    valid_local_hard_one_fractions: torch.Tensor = local_hard_one_fractions[valid_rows]
    hard_bit_imbalance: torch.Tensor = 2.0 * (valid_local_hard_one_fractions - 0.5).abs()
    near_constant_hard_bits: torch.Tensor = valid_local_hard_one_fractions.lt(0.05) | valid_local_hard_one_fractions.gt(
        0.95
    )

    return {
        "mean_abs_routing_logit": valid_logits.abs().mean(),
        "soft_bit_confidence_mean": (2.0 * valid_soft_probs - 1.0).abs().mean(),
        "soft_bits_near_threshold_fraction": (valid_soft_probs.ge(0.4) & valid_soft_probs.le(0.6))
        .to(dtype=torch.float32)
        .mean(),
        "hard_one_fraction_per_head_bit": hard_one_counts / valid_token_count,
        "hard_bit_imbalance_mean": hard_bit_imbalance.mean(),
        "near_constant_hard_bit_fraction": near_constant_hard_bits.to(dtype=torch.float32).mean(),
        "hard_one_fraction_min": valid_local_hard_one_fractions.min(),
        "hard_one_fraction_max": valid_local_hard_one_fractions.max(),
    }


def _teacher_positive_summaries(
    *,
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    grouped_valid_mask: torch.Tensor,
    sampled_bucket_ids: Optional[torch.Tensor],
    num_attn_heads: int,
    attn_head_size: int,
    eps: float,
) -> Dict[str, torch.Tensor]:
    """
    Compute routing-agnostic teacher and positive-edge diagnostics.

    Args:
        sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
        valid_pair_mask: Same-item non-self pair mask with shape `[rows, samples, samples]`.
        grouped_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.
        sampled_bucket_ids: Optional executed hard sampled bucket IDs with shape
            `[rows, heads, samples]`.
        num_attn_heads: Number of attention heads.
        attn_head_size: Per-head query/key dimension.
        eps: Numerical stability epsilon.

    Returns:
        Detached scalar summaries using the same teacher construction as QuARK.
    """
    row_teacher: torch.Tensor
    column_teacher: torch.Tensor
    row_teacher, column_teacher = QuarkAttention._mutual_attention_teacher(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        num_attn_heads=num_attn_heads,
        attn_head_size=attn_head_size,
        valid_pair_mask=valid_pair_mask,
    )
    positive_mask: torch.Tensor
    harmonic_affinity: torch.Tensor
    positive_weights: torch.Tensor
    positive_mask, harmonic_affinity, positive_weights = QuarkAttention._positive_edge_weights_from_mutual_teacher(
        row_teacher=row_teacher,
        column_teacher=column_teacher,
        valid_pair_mask=valid_pair_mask,
        eps=eps,
    )
    del positive_weights

    valid_pair_mask_heads: torch.Tensor = valid_pair_mask[:, None, :, :].to(
        device=row_teacher.device,
        dtype=torch.bool,
    )
    valid_sample_mask_heads: torch.Tensor = grouped_valid_mask[:, None, :].expand(
        row_teacher.shape[0],
        row_teacher.shape[1],
        row_teacher.shape[-1],
    )
    positive_float: torch.Tensor = positive_mask.to(dtype=row_teacher.dtype)
    valid_key_counts: torch.Tensor = valid_pair_mask.sum(dim=-1).to(
        device=row_teacher.device,
        dtype=row_teacher.dtype,
    )
    valid_query_counts: torch.Tensor = valid_pair_mask.sum(dim=-2).to(
        device=row_teacher.device,
        dtype=row_teacher.dtype,
    )
    row_background: torch.Tensor = torch.where(
        valid_key_counts > 0,
        1.0 / valid_key_counts.clamp_min(1.0),
        torch.zeros_like(valid_key_counts),
    )[:, None, :, None]
    column_background: torch.Tensor = torch.where(
        valid_query_counts > 0,
        1.0 / valid_query_counts.clamp_min(1.0),
        torch.zeros_like(valid_query_counts),
    )[:, None, None, :]
    above_row_background: torch.Tensor = row_teacher.gt(row_background) & valid_pair_mask_heads
    above_column_background: torch.Tensor = column_teacher.gt(column_background) & valid_pair_mask_heads
    row_entropy: torch.Tensor = -(row_teacher * row_teacher.clamp_min(eps).log()).sum(dim=-1)
    row_entropy_normalizer: torch.Tensor = valid_key_counts.clamp_min(1.0).log()[:, None, :]
    normalized_row_entropy: torch.Tensor = safe_divide(
        numerator=row_entropy,
        denominator=row_entropy_normalizer.clamp_min(eps),
        eps=eps,
    )
    column_entropy: torch.Tensor = -(column_teacher * column_teacher.clamp_min(eps).log()).sum(dim=-2)
    column_entropy_normalizer: torch.Tensor = valid_query_counts.clamp_min(1.0).log()[:, None, :]
    normalized_column_entropy: torch.Tensor = safe_divide(
        numerator=column_entropy,
        denominator=column_entropy_normalizer.clamp_min(eps),
        eps=eps,
    )

    valid_query_mask: torch.Tensor = valid_pair_mask.any(dim=-1) & grouped_valid_mask.bool()
    valid_key_mask: torch.Tensor = valid_pair_mask.any(dim=-2) & grouped_valid_mask.bool()

    summaries: Dict[str, torch.Tensor] = {
        "normalized_row_entropy_mean": normalized_row_entropy[valid_sample_mask_heads].mean(),
        "normalized_column_entropy_mean": normalized_column_entropy[valid_sample_mask_heads].mean(),
        "above_row_background_fraction": _per_item_head_pair_mean(
            value=above_row_background.to(dtype=row_teacher.dtype),
            weights=valid_pair_mask_heads,
            eps=eps,
        ),
        "above_column_background_fraction": _per_item_head_pair_mean(
            value=above_column_background.to(dtype=row_teacher.dtype),
            weights=valid_pair_mask_heads,
            eps=eps,
        ),
        "positive_edge_fraction": _per_item_head_pair_mean(
            value=positive_float,
            weights=valid_pair_mask_heads,
            eps=eps,
        ),
        "positive_edges_per_valid_query_mean": _per_item_head_query_mean(
            value=positive_float.sum(dim=-1),
            valid_query_mask=valid_query_mask,
            eps=eps,
        ),
        "positive_edges_per_valid_key_mean": _per_item_head_query_mean(
            value=positive_float.sum(dim=-2),
            valid_query_mask=valid_key_mask,
            eps=eps,
        ),
        "positive_harmonic_affinity_mean": _per_item_head_pair_mean(
            value=harmonic_affinity,
            weights=positive_float,
            eps=eps,
        ),
    }
    if sampled_bucket_ids is not None:
        same_bucket: torch.Tensor = sampled_bucket_ids[:, :, :, None].eq(sampled_bucket_ids[:, :, None, :])
        same_bucket_float: torch.Tensor = same_bucket.to(dtype=row_teacher.dtype)
        summaries["positive_hard_same_bucket_rate"] = _per_item_head_pair_mean(
            value=same_bucket_float,
            weights=positive_float,
            eps=eps,
        )
    summaries.update(
        _positive_component_summaries(
            positive_mask=positive_mask,
            grouped_valid_mask=grouped_valid_mask,
            eps=eps,
        )
    )
    summaries.update(
        _teacher_concentration_summaries(
            row_teacher=row_teacher,
            positive_mask=positive_mask,
            grouped_valid_mask=grouped_valid_mask,
            eps=eps,
        )
    )
    return summaries


def quark_bucket_attention_diagnostic_summaries(
    *,
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    query_binary_logits: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
    num_bits: int,
    collision_temperature: float = 0.25,
    sampled_forward_bucket_ids: Optional[torch.Tensor] = None,
    full_bucket_ids: Optional[torch.Tensor] = None,
    token_id_sequence_length: Optional[int] = None,
    chunk_length: Optional[int] = None,
    num_chunks_before: Optional[int] = None,
    num_chunks_after: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute bucket-attention diagnostic summaries for sampled QuARK rows.

    Args:
        sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
        sampled_batch_ids: Batch row IDs for sampled tokens.
        sampled_token_ids: Flattened original token IDs for sampled tokens.
        sampled_valid_mask: Valid sampled-token mask.
        query_binary_logits: Raw QuARK encoder logits for sampled query routing inputs.
        num_attn_heads: Number of attention heads represented in the sampled vectors.
        attn_head_size: Per-head query/key dimension.
        num_bits: Number of QuARK routing bits per head.
        collision_temperature: Temperature used for relaxed soft-bit diagnostics.
        sampled_forward_bucket_ids: Optional hard bucket IDs gathered from the executed
            sparse forward path, with shape `[rows, heads, samples]`.
        full_bucket_ids: Optional hard bucket IDs for every token in the full layer input.
        token_id_sequence_length: Original sequence length used to decode flattened token IDs.
        chunk_length: Sparse attention chunk length for actual reachability diagnostics.
        num_chunks_before: Number of preceding chunks attended by sparse attention.
        num_chunks_after: Number of following chunks attended by sparse attention.

    Returns:
        Mapping from `bucket_attention/` summary suffix to detached tensor value.
    """
    summaries: Dict[str, torch.Tensor] = _raw_routing_logit_summaries(
        query_binary_logits=query_binary_logits,
        sampled_valid_mask=sampled_valid_mask,
        num_attn_heads=num_attn_heads,
        num_bits=num_bits,
        temperature=collision_temperature,
    )

    if sampled_forward_bucket_ids is not None:
        summaries.update(
            bucket_attention_diagnostic_summaries(
                sampled_queries=sampled_queries,
                sampled_keys=sampled_keys,
                sampled_batch_ids=sampled_batch_ids,
                sampled_token_ids=sampled_token_ids,
                sampled_valid_mask=sampled_valid_mask,
                sampled_bucket_ids=sampled_forward_bucket_ids,
                num_attn_heads=num_attn_heads,
                attn_head_size=attn_head_size,
                num_bucket_values=2**num_bits,
                full_bucket_ids=full_bucket_ids,
                token_id_sequence_length=token_id_sequence_length,
                chunk_length=chunk_length,
                num_chunks_before=num_chunks_before,
                num_chunks_after=num_chunks_after,
            )
        )
        return summaries

    valid_pair_mask: torch.Tensor = _valid_sample_pair_mask(
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
    )
    summaries.update(
        _valid_key_count_summaries(
            valid_pair_mask=valid_pair_mask,
            sampled_valid_mask=sampled_valid_mask,
        )
    )
    summaries.update(
        _teacher_positive_summaries(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            valid_pair_mask=valid_pair_mask,
            grouped_valid_mask=sampled_valid_mask.bool(),
            sampled_bucket_ids=None,
            num_attn_heads=num_attn_heads,
            attn_head_size=attn_head_size,
            eps=1e-6,
        )
    )
    if full_bucket_ids is not None:
        summaries.update(
            _bucket_occupancy_summaries(
                full_bucket_ids=full_bucket_ids.to(device=sampled_queries.device),
                num_bucket_values=2**num_bits,
            )
        )

    return summaries


def bucket_attention_diagnostic_summaries(
    *,
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    sampled_bucket_ids: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
    num_bucket_values: int,
    full_bucket_ids: Optional[torch.Tensor] = None,
    token_id_sequence_length: Optional[int] = None,
    chunk_length: Optional[int] = None,
    num_chunks_before: Optional[int] = None,
    num_chunks_after: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute bucket-attention diagnostic summaries from explicit sampled bucket IDs.

    Args:
        sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
        sampled_batch_ids: Batch row IDs for sampled tokens.
        sampled_token_ids: Flattened original token IDs for sampled tokens.
        sampled_valid_mask: Valid sampled-token mask.
        sampled_bucket_ids: Hard sampled bucket IDs with shape `[rows, heads, samples]`.
        num_attn_heads: Number of attention heads represented in the sampled vectors.
        attn_head_size: Per-head query/key dimension.
        num_bucket_values: Number of valid non-padding bucket IDs used for occupancy summaries.
        full_bucket_ids: Optional hard bucket IDs for every token in the full layer input.
        token_id_sequence_length: Original sequence length used to decode flattened token IDs.
        chunk_length: Sparse attention chunk length for actual reachability diagnostics.
        num_chunks_before: Number of preceding chunks attended by sparse attention.
        num_chunks_after: Number of following chunks attended by sparse attention.

    Returns:
        Mapping from `bucket_attention/` summary suffix to detached tensor value.
    """
    num_samples: int = sampled_queries.shape[1]

    same_bucket: torch.Tensor = sampled_bucket_ids[:, :, :, None].eq(sampled_bucket_ids[:, :, None, :])

    valid_pair_mask: torch.Tensor = _valid_sample_pair_mask(
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
    )

    attention_probs: torch.Tensor = QuarkAttention._attention_probs(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        num_attn_heads=num_attn_heads,
        attn_head_size=attn_head_size,
        valid_pair_mask=valid_pair_mask,
    )

    same_bucket_float: torch.Tensor = same_bucket.float()

    valid_pair_mask_heads: torch.Tensor = valid_pair_mask.unsqueeze(1).to(
        dtype=same_bucket_float.dtype,
    )

    valid_query_mask: torch.Tensor = valid_pair_mask.any(dim=-1) & sampled_valid_mask.bool()

    same_bucket_attention_mass: torch.Tensor = _per_item_head_query_mean(
        value=(attention_probs * same_bucket_float).sum(dim=-1),
        valid_query_mask=valid_query_mask,
        eps=1e-6,
    )

    same_bucket_pair_fraction: torch.Tensor = _per_item_head_pair_mean(
        value=same_bucket_float,
        weights=valid_pair_mask_heads,
        eps=1e-6,
    )

    same_bucket_attention_mass_lift: torch.Tensor = safe_divide(
        numerator=same_bucket_attention_mass,
        denominator=same_bucket_pair_fraction,
        eps=1e-6,
    )

    top1_weights: torch.Tensor
    topk_weights: torch.Tensor

    top1_weights, _ = _topk_bottomk_attention_masks(
        attention_probs=attention_probs,
        top_k=1,
        bottom_k=1,
        valid_pair_mask=valid_pair_mask,
    )

    topk_weights, _ = _topk_bottomk_attention_masks(
        attention_probs=attention_probs,
        top_k=min(4, num_samples),
        bottom_k=1,
        valid_pair_mask=valid_pair_mask,
    )

    top1_same_bucket: torch.Tensor = _per_item_head_pair_mean(
        value=same_bucket_float,
        weights=top1_weights,
        eps=1e-6,
    )

    topk_same_bucket_fraction: torch.Tensor = _per_item_head_pair_mean(
        value=same_bucket_float,
        weights=topk_weights,
        eps=1e-6,
    )

    topk_same_bucket_attention_mass_numerator: torch.Tensor = (attention_probs * topk_weights * same_bucket_float).sum(
        dim=(-1, -2)
    )

    topk_same_bucket_attention_mass_denominator: torch.Tensor = (attention_probs * topk_weights).sum(dim=(-1, -2))

    topk_same_bucket_attention_mass: torch.Tensor = _mean_over_item_head_groups(
        values=safe_divide(
            numerator=topk_same_bucket_attention_mass_numerator,
            denominator=topk_same_bucket_attention_mass_denominator,
            eps=1e-6,
        ),
        eligible_mask=topk_same_bucket_attention_mass_denominator.gt(0),
        eps=1e-6,
    )

    top1_same_bucket_lift: torch.Tensor = safe_divide(
        numerator=top1_same_bucket,
        denominator=same_bucket_pair_fraction,
        eps=1e-6,
    )

    topk_same_bucket_lift: torch.Tensor = safe_divide(
        numerator=topk_same_bucket_fraction,
        denominator=same_bucket_pair_fraction,
        eps=1e-6,
    )

    topk_same_bucket_attention_mass_lift: torch.Tensor = safe_divide(
        numerator=topk_same_bucket_attention_mass,
        denominator=same_bucket_pair_fraction,
        eps=1e-6,
    )

    valid_bucket_histogram_mask: torch.Tensor = (
        torch.broadcast_to(
            sampled_valid_mask[:, None, :].bool(),
            sampled_bucket_ids.shape,
        )
        & sampled_bucket_ids.ge(0)
        & sampled_bucket_ids.lt(num_bucket_values)
    )
    valid_sampled_bucket_ids: torch.Tensor = sampled_bucket_ids[valid_bucket_histogram_mask].float()

    summaries: Dict[str, torch.Tensor] = {
        "same_bucket_pair_fraction_baseline": same_bucket_pair_fraction,
        "hard_same_bucket_pair_fraction_baseline": same_bucket_pair_fraction,
        "hard_same_bucket_random_pair_collision_rate": same_bucket_pair_fraction,
        "same_bucket_attention_mass_lift": same_bucket_attention_mass_lift,
        "top1_same_bucket_lift": top1_same_bucket_lift,
        "top4_same_bucket_lift": topk_same_bucket_lift,
        "top4_same_bucket_attention_mass_lift": (topk_same_bucket_attention_mass_lift),
        "bucket_ids": valid_sampled_bucket_ids,
    }
    summaries.update(
        _valid_key_count_summaries(
            valid_pair_mask=valid_pair_mask,
            sampled_valid_mask=sampled_valid_mask,
        )
    )
    summaries.update(
        _teacher_positive_summaries(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            valid_pair_mask=valid_pair_mask,
            grouped_valid_mask=sampled_valid_mask.bool(),
            sampled_bucket_ids=sampled_bucket_ids,
            num_attn_heads=num_attn_heads,
            attn_head_size=attn_head_size,
            eps=1e-6,
        )
    )

    if full_bucket_ids is not None:
        summaries.update(
            _bucket_occupancy_summaries(
                full_bucket_ids=full_bucket_ids.to(device=attention_probs.device),
                num_bucket_values=num_bucket_values,
            )
        )

    if (
        full_bucket_ids is not None
        and token_id_sequence_length is not None
        and chunk_length is not None
        and num_chunks_before is not None
        and num_chunks_after is not None
    ):
        actual_selected: torch.Tensor = actual_sparse_reachability_mask(
            bucket_ids=full_bucket_ids,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
            valid_pair_mask=valid_pair_mask,
            chunk_length=chunk_length,
            num_chunks_before=num_chunks_before,
            num_chunks_after=num_chunks_after,
            token_id_sequence_length=token_id_sequence_length,
        ).to(dtype=attention_probs.dtype)

        actual_selected_attention_mass: torch.Tensor = _per_item_head_query_mean(
            value=(attention_probs * actual_selected).sum(dim=-1),
            valid_query_mask=valid_query_mask,
            eps=1e-6,
        )

        actual_selected_pair_fraction: torch.Tensor = _per_item_head_pair_mean(
            value=actual_selected,
            weights=valid_pair_mask_heads,
            eps=1e-6,
        )

        actual_attention_mass_lift: torch.Tensor = safe_divide(
            numerator=actual_selected_attention_mass,
            denominator=actual_selected_pair_fraction,
            eps=1e-6,
        )

        top1_actual_selected_fraction: torch.Tensor = _per_item_head_pair_mean(
            value=actual_selected,
            weights=top1_weights,
            eps=1e-6,
        )

        topk_actual_selected_fraction: torch.Tensor = _per_item_head_pair_mean(
            value=actual_selected,
            weights=topk_weights,
            eps=1e-6,
        )

        top1_actual_selected_lift: torch.Tensor = safe_divide(
            numerator=top1_actual_selected_fraction,
            denominator=actual_selected_pair_fraction,
            eps=1e-6,
        )

        topk_actual_selected_lift: torch.Tensor = safe_divide(
            numerator=topk_actual_selected_fraction,
            denominator=actual_selected_pair_fraction,
            eps=1e-6,
        )

        summaries.update(
            {
                "actual_selected_pair_fraction_baseline": (actual_selected_pair_fraction),
                "actual_attention_mass_lift": actual_attention_mass_lift,
                "top1_actual_selected_lift": top1_actual_selected_lift,
                "top4_actual_selected_lift": topk_actual_selected_lift,
            }
        )

    return summaries


def _shared_bucket_attention_tensorboard_prefix(tensorboard_prefix: str) -> str:
    """
    Return a backend-agnostic TensorBoard prefix for comparable bucket diagnostics.

    Args:
        tensorboard_prefix: Backend-specific prefix such as `quark/layer_0` or
            `lsh/layer_0`.

    Returns:
        Shared prefix that keeps layer separation but omits the backend name.
    """
    for prefix_part in tensorboard_prefix.split("/"):
        if prefix_part.startswith("layer_"):
            return f"bucket_attention/{prefix_part}"

    return "bucket_attention"


def _record_bucket_attention_summaries(
    *,
    tensorboard_prefix: str,
    summaries: Dict[str, torch.Tensor],
) -> None:
    """
    Record backend-agnostic bucket diagnostics.

    Args:
        tensorboard_prefix: Backend-specific TensorBoard path prefix under
            `train/step`; only its `layer_*` component is retained.
        summaries: Mapping from summary suffix to tensor value.
    """
    shared_tensorboard_prefix: str = _shared_bucket_attention_tensorboard_prefix(
        tensorboard_prefix=tensorboard_prefix,
    )

    for summary_suffix, value in summaries.items():
        shared_key: str = f"train/step/{shared_tensorboard_prefix}/{summary_suffix}"

        tensorboard_logger.record_summary(
            key=shared_key,
            value=value,
        )


def record_quark_bucket_attention_diagnostics(
    *,
    tensorboard_prefix: str,
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    query_binary_logits: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
    num_bits: int,
    collision_temperature: float = 0.25,
    sampled_forward_bucket_ids: Optional[torch.Tensor] = None,
    full_bucket_ids: Optional[torch.Tensor] = None,
    token_id_sequence_length: Optional[int] = None,
    chunk_length: Optional[int] = None,
    num_chunks_before: Optional[int] = None,
    num_chunks_after: Optional[int] = None,
) -> None:
    """
    Compute and record QuARK bucket-attention diagnostics to TensorBoard summaries.

    Args:
        tensorboard_prefix: TensorBoard path prefix under `train/step`.
        sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
        sampled_batch_ids: Batch row IDs for sampled tokens.
        sampled_token_ids: Flattened original token IDs for sampled tokens.
        sampled_valid_mask: Valid sampled-token mask.
        query_binary_logits: Raw QuARK encoder logits for sampled query routing inputs.
        num_attn_heads: Number of attention heads represented in the sampled vectors.
        attn_head_size: Per-head query/key dimension.
        num_bits: Number of QuARK routing bits per head.
        collision_temperature: Temperature used for relaxed soft-bit diagnostics.
        sampled_forward_bucket_ids: Optional hard bucket IDs gathered from the executed
            sparse forward path, with shape `[rows, heads, samples]`.
        full_bucket_ids: Optional hard bucket IDs for every token in the full layer input.
        token_id_sequence_length: Original sequence length used to decode flattened token IDs.
        chunk_length: Sparse attention chunk length for actual reachability diagnostics.
        num_chunks_before: Number of preceding chunks attended by sparse attention.
        num_chunks_after: Number of following chunks attended by sparse attention.
    """
    summaries: Dict[str, torch.Tensor] = quark_bucket_attention_diagnostic_summaries(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        query_binary_logits=query_binary_logits,
        num_attn_heads=num_attn_heads,
        attn_head_size=attn_head_size,
        num_bits=num_bits,
        collision_temperature=collision_temperature,
        sampled_forward_bucket_ids=sampled_forward_bucket_ids,
        full_bucket_ids=full_bucket_ids,
        token_id_sequence_length=token_id_sequence_length,
        chunk_length=chunk_length,
        num_chunks_before=num_chunks_before,
        num_chunks_after=num_chunks_after,
    )

    _record_bucket_attention_summaries(
        tensorboard_prefix=tensorboard_prefix,
        summaries=summaries,
    )


def record_lsh_bucket_attention_diagnostics(
    *,
    tensorboard_prefix: str,
    sampled_queries: torch.Tensor,
    sampled_keys: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    sampled_bucket_ids: torch.Tensor,
    num_attn_heads: int,
    attn_head_size: int,
    num_bucket_values: int,
    full_bucket_ids: Optional[torch.Tensor] = None,
    token_id_sequence_length: Optional[int] = None,
    chunk_length: Optional[int] = None,
    num_chunks_before: Optional[int] = None,
    num_chunks_after: Optional[int] = None,
) -> None:
    """
    Compute and record LSH bucket-attention diagnostics to TensorBoard summaries.

    Args:
        tensorboard_prefix: TensorBoard path prefix under `train/step`.
        sampled_queries: Sampled query vectors with shape `[rows, samples, hidden_size]`.
        sampled_keys: Sampled key vectors with shape `[rows, samples, hidden_size]`.
        sampled_batch_ids: Batch row IDs for sampled tokens.
        sampled_token_ids: Flattened original token IDs for sampled tokens.
        sampled_valid_mask: Valid sampled-token mask.
        sampled_bucket_ids: Hard sampled LSH bucket IDs with shape `[rows, heads, samples]`.
        num_attn_heads: Number of attention heads represented in the sampled vectors.
        attn_head_size: Per-head query/key dimension.
        num_bucket_values: Number of valid non-padding LSH bucket IDs.
        full_bucket_ids: Optional hard bucket IDs for every token in the full layer input.
        token_id_sequence_length: Original sequence length used to decode flattened token IDs.
        chunk_length: Sparse attention chunk length for actual reachability diagnostics.
        num_chunks_before: Number of preceding chunks attended by sparse attention.
        num_chunks_after: Number of following chunks attended by sparse attention.
    """
    summaries: Dict[str, torch.Tensor] = bucket_attention_diagnostic_summaries(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        sampled_bucket_ids=sampled_bucket_ids,
        num_attn_heads=num_attn_heads,
        attn_head_size=attn_head_size,
        num_bucket_values=num_bucket_values,
        full_bucket_ids=full_bucket_ids,
        token_id_sequence_length=token_id_sequence_length,
        chunk_length=chunk_length,
        num_chunks_before=num_chunks_before,
        num_chunks_after=num_chunks_after,
    )

    _record_bucket_attention_summaries(
        tensorboard_prefix=tensorboard_prefix,
        summaries=summaries,
    )
