import math
from typing import Dict, Optional

import torch

from quark_attention.models.transformer.custom_reformer.common_attention import (
    get_sorted_bucket_idx_and_undo_sorted_bucket_idx,
)
from quark_attention.utils import tensorboard_logger
from quark_attention.utils.gnn_common import safe_divide


def actual_sparse_reachability_mask(
    bucket_ids: torch.Tensor,
    sampled_batch_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    sampled_valid_mask: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    chunk_length: int,
    num_chunks_before: int,
    num_chunks_after: int,
    token_id_sequence_length: int,
) -> torch.Tensor:
    """
    Return sampled pair reachability through the sorted local attention window.

    Summary tokens do not count as direct token-to-token attention.

    Args:
        bucket_ids: Full per-head bucket IDs with shape `[batch_size, num_heads, padded_sequence_length]`.
        sampled_batch_ids: Batch row for each sampled token with shape `[active_rows, num_samples]`.
        sampled_token_ids: Flattened original token IDs with shape `[active_rows, num_samples]`.
        sampled_valid_mask: Valid sampled-token mask with shape `[active_rows, num_samples]`.
        valid_pair_mask: Same-row non-self pair mask with shape `[active_rows, num_samples, num_samples]`.
        chunk_length: Sorted chunk length used by the forward attention path.
        num_chunks_before: Number of previous chunks visible to each query chunk.
        num_chunks_after: Number of next chunks visible to each query chunk.
        token_id_sequence_length: Original unpadded sequence length used when `sampled_token_ids` were created.

    Returns:
        Boolean reachability mask with shape `[active_rows, num_heads, num_samples, num_samples]`.
    """
    if bucket_ids.ndim != 3:
        raise ValueError("bucket_ids must have shape `[batch, heads, sequence]`.")

    if chunk_length <= 0:
        raise ValueError("chunk_length must be positive.")

    sequence_length: int = bucket_ids.shape[-1]

    if sequence_length % chunk_length != 0:
        raise ValueError("bucket_ids sequence length must be divisible by chunk_length.")

    if token_id_sequence_length <= 0:
        raise ValueError("token_id_sequence_length must be positive.")

    sampled_batch_ids = sampled_batch_ids.to(device=bucket_ids.device, dtype=torch.long)
    sampled_token_ids = sampled_token_ids.to(device=bucket_ids.device, dtype=torch.long)

    sampled_valid_mask = sampled_valid_mask.to(
        device=bucket_ids.device,
        dtype=torch.bool,
    )

    valid_pair_mask = valid_pair_mask.to(device=bucket_ids.device, dtype=torch.bool)
    sampled_seq_ids: torch.Tensor = sampled_token_ids - (sampled_batch_ids * token_id_sequence_length)
    sampled_seq_ids = sampled_seq_ids.clamp(min=0, max=sequence_length - 1)

    sorted_bucket_idx, _ = get_sorted_bucket_idx_and_undo_sorted_bucket_idx(
        buckets=bucket_ids,
        stable_sort=True,
    )

    sorted_positions: torch.Tensor = torch.empty_like(sorted_bucket_idx)

    position_values: torch.Tensor = (
        torch.arange(sequence_length, device=bucket_ids.device, dtype=torch.long)
        .view(1, 1, sequence_length)
        .expand_as(sorted_bucket_idx)
    )

    sorted_positions.scatter_(-1, sorted_bucket_idx, position_values)

    sampled_sorted_positions: torch.Tensor = sorted_positions.permute(0, 2, 1)[
        sampled_batch_ids,
        sampled_seq_ids,
    ].permute(0, 2, 1)

    sampled_chunk_ids: torch.Tensor = sampled_sorted_positions.div(
        chunk_length,
        rounding_mode="floor",
    )

    num_chunks: int = sequence_length // chunk_length
    query_chunks: torch.Tensor = sampled_chunk_ids[:, :, :, None]
    key_chunks: torch.Tensor = sampled_chunk_ids[:, :, None, :]

    chunk_reachable: torch.Tensor = torch.zeros(
        query_chunks.shape[:-1] + (key_chunks.shape[-1],),
        device=bucket_ids.device,
        dtype=torch.bool,
    )

    offset: int

    for offset in range(-num_chunks_before, num_chunks_after + 1):
        chunk_reachable = chunk_reachable | key_chunks.eq((query_chunks + offset) % num_chunks)

    chunk_valid_sample_pairs: torch.Tensor = sampled_valid_mask[:, None, :, None] & sampled_valid_mask[:, None, None, :]

    return chunk_reachable & chunk_valid_sample_pairs & valid_pair_mask.unsqueeze(1)


def record_chunk_summary_residual_gate(layer_id: int, chunk_summary_gate: torch.Tensor) -> None:
    """
    Record the residual gate used by QuARK chunk-summary attention.

    Args:
        layer_id: Encoder-layer index used in the TensorBoard summary path.
        chunk_summary_gate: Scalar gate applied to the chunk-summary residual.
    """
    if not tensorboard_logger.should_record_step_summaries:
        return

    tensorboard_logger.record_summary(
        key=(f"train/step/quark/layer_{layer_id}/chunk_summary_residual_gate"),
        value=chunk_summary_gate.detach(),
    )


def record_projected_bucket_summary_residual_gate(
    layer_id: int,
    projected_bucket_summary_gate: torch.Tensor,
) -> None:
    """
    Record the residual gate used by projected QuARK bucket-summary attention.

    Args:
        layer_id: Encoder-layer index used in the TensorBoard summary path.
        projected_bucket_summary_gate: Scalar gate applied to the projected bucket-summary residual.
    """
    if not tensorboard_logger.should_record_step_summaries:
        return

    tensorboard_logger.record_summary(
        key=(f"train/step/quark/layer_{layer_id}/projected_bucket_summary_residual_gate"),
        value=projected_bucket_summary_gate.detach(),
    )


def _positive_component_summaries(
    *,
    positive_mask: torch.Tensor,
    grouped_valid_mask: torch.Tensor,
    eps: float,
) -> Dict[str, torch.Tensor]:
    """
    Summarize connected components in the undirected positive-edge graph.

    Args:
        positive_mask: Directed positive-edge mask with shape `[rows, heads, samples, samples]`.
        grouped_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.
        eps: Numerical stability epsilon.

    Returns:
        Detached scalar summaries averaged over item/head groups with at least one valid token.
    """
    device: torch.device = positive_mask.device

    positive_undirected: torch.Tensor = (
        positive_mask.detach().to(dtype=torch.bool) | positive_mask.detach().to(dtype=torch.bool).transpose(-1, -2)
    ).cpu()

    valid_mask: torch.Tensor = grouped_valid_mask.detach().to(dtype=torch.bool).cpu()

    largest_fractions: list[float] = []
    component_counts: list[float] = []
    component_count_fractions: list[float] = []
    effective_component_counts: list[float] = []

    num_rows: int = int(positive_undirected.shape[0])
    num_heads: int = int(positive_undirected.shape[1])

    for row_idx in range(num_rows):
        valid_indices: list[int] = [
            int(index.item()) for index in torch.nonzero(valid_mask[row_idx], as_tuple=False).flatten()
        ]

        valid_token_count: int = len(valid_indices)

        if valid_token_count == 0:
            continue

        for head_idx in range(num_heads):
            parent: list[int] = list(range(valid_token_count))

            def _find(node: int) -> int:
                while parent[node] != node:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            def _union(left: int, right: int) -> None:
                left_root: int = _find(left)
                right_root: int = _find(right)

                if left_root != right_root:
                    parent[right_root] = left_root

            for left_position, left_sample_idx in enumerate(valid_indices):
                for right_position in range(left_position + 1, valid_token_count):
                    right_sample_idx: int = valid_indices[right_position]

                    if bool(
                        positive_undirected[
                            row_idx,
                            head_idx,
                            left_sample_idx,
                            right_sample_idx,
                        ].item()
                    ):
                        _union(left_position, right_position)

            component_sizes_by_root: dict[int, int] = {}

            for position in range(valid_token_count):
                root: int = _find(position)
                component_sizes_by_root[root] = component_sizes_by_root.get(root, 0) + 1

            component_sizes: torch.Tensor = torch.tensor(
                list(component_sizes_by_root.values()),
                dtype=torch.float32,
            )

            largest_component_size: torch.Tensor = component_sizes.max()
            component_count: int = len(component_sizes_by_root)
            component_fractions: torch.Tensor = component_sizes / float(valid_token_count)

            largest_fractions.append(float(largest_component_size / valid_token_count))
            component_counts.append(float(component_count))
            component_count_fractions.append(float(component_count / valid_token_count))
            effective_component_counts.append(float(1.0 / component_fractions.square().sum().clamp_min(eps)))

    if len(largest_fractions) == 0:
        zero: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
        return {
            "largest_positive_component_fraction": zero,
            "positive_component_count": zero,
            "positive_component_count_fraction": zero,
            "positive_effective_component_count": zero,
        }

    return {
        "largest_positive_component_fraction": torch.tensor(
            largest_fractions,
            device=device,
            dtype=torch.float32,
        ).mean(),
        "positive_component_count": torch.tensor(
            component_counts,
            device=device,
            dtype=torch.float32,
        ).mean(),
        "positive_component_count_fraction": torch.tensor(
            component_count_fractions,
            device=device,
            dtype=torch.float32,
        ).mean(),
        "positive_effective_component_count": torch.tensor(
            effective_component_counts,
            device=device,
            dtype=torch.float32,
        ).mean(),
    }


def _teacher_concentration_summaries(
    *,
    row_teacher: torch.Tensor,
    positive_mask: torch.Tensor,
    grouped_valid_mask: torch.Tensor,
    eps: float,
) -> Dict[str, torch.Tensor]:
    """
    Summarize teacher attention and positive-edge concentration over keys.

    Args:
        row_teacher: Detached row-normalized teacher with shape `[rows, heads, samples, samples]`.
        positive_mask: Directed positive-edge mask with shape `[rows, heads, samples, samples]`.
        grouped_valid_mask: Valid sampled-token mask with shape `[rows, samples]`.
        eps: Numerical stability epsilon.

    Returns:
        Detached scalar summaries averaged over valid item/head groups.
    """
    device: torch.device = row_teacher.device
    teacher: torch.Tensor = row_teacher.detach().float().cpu()
    positives: torch.Tensor = positive_mask.detach().to(dtype=torch.bool).cpu()
    valid_mask: torch.Tensor = grouped_valid_mask.detach().to(dtype=torch.bool).cpu()

    summary_values: dict[str, list[float]] = {
        "positive_incoming_degree_mean": [],
        "positive_incoming_degree_p50": [],
        "positive_incoming_degree_p90": [],
        "positive_incoming_degree_p95": [],
        "positive_incoming_degree_p99": [],
        "positive_incoming_degree_max": [],
        "positive_edges_top1pct_key_fraction": [],
        "positive_edges_top5pct_key_fraction": [],
        "positive_edges_top10pct_key_fraction": [],
        "received_attention_mass_p50": [],
        "received_attention_mass_p90": [],
        "received_attention_mass_p95": [],
        "received_attention_mass_p99": [],
        "received_attention_mass_max": [],
        "received_attention_top1pct_key_fraction": [],
        "received_attention_top5pct_key_fraction": [],
        "received_attention_top10pct_key_fraction": [],
        "received_attention_effective_key_count": [],
        "received_attention_effective_key_fraction": [],
        "max_received_attention_share": [],
    }

    def _add_distribution_stats(
        *,
        prefix: str,
        values: torch.Tensor,
    ) -> None:
        summary_values[f"{prefix}_p50"].append(float(torch.quantile(values, 0.50)))
        summary_values[f"{prefix}_p90"].append(float(torch.quantile(values, 0.90)))
        summary_values[f"{prefix}_p95"].append(float(torch.quantile(values, 0.95)))
        summary_values[f"{prefix}_p99"].append(float(torch.quantile(values, 0.99)))
        summary_values[f"{prefix}_max"].append(float(values.max()))

    def _top_fraction(values: torch.Tensor, fraction: float) -> float:
        if values.numel() == 0:
            return 0.0

        total: torch.Tensor = values.sum()

        if float(total.item()) <= 0.0:
            return 0.0

        top_count: int = max(1, math.ceil(float(values.numel()) * fraction))
        return float(torch.topk(values, k=top_count).values.sum() / total)

    num_rows: int = int(teacher.shape[0])
    num_heads: int = int(teacher.shape[1])

    for row_idx in range(num_rows):
        valid_indices: torch.Tensor = torch.nonzero(
            valid_mask[row_idx],
            as_tuple=False,
        ).flatten()

        valid_token_count: int = int(valid_indices.numel())

        if valid_token_count == 0:
            continue

        for head_idx in range(num_heads):
            positive_subgraph: torch.Tensor = positives[row_idx, head_idx][valid_indices][:, valid_indices]
            incoming_degree: torch.Tensor = positive_subgraph.to(dtype=torch.float32).sum(dim=0)
            summary_values["positive_incoming_degree_mean"].append(float(incoming_degree.mean()))

            _add_distribution_stats(
                prefix="positive_incoming_degree",
                values=incoming_degree,
            )

            for label, fraction in (("1", 0.01), ("5", 0.05), ("10", 0.10)):
                summary_values[f"positive_edges_top{label}pct_key_fraction"].append(
                    _top_fraction(incoming_degree, fraction)
                )

            teacher_submatrix: torch.Tensor = teacher[row_idx, head_idx][valid_indices][:, valid_indices]
            received_attention: torch.Tensor = teacher_submatrix.sum(dim=0)

            _add_distribution_stats(
                prefix="received_attention_mass",
                values=received_attention,
            )

            for label, fraction in (("1", 0.01), ("5", 0.05), ("10", 0.10)):
                summary_values[f"received_attention_top{label}pct_key_fraction"].append(
                    _top_fraction(received_attention, fraction)
                )

            total_received_attention: torch.Tensor = received_attention.sum()

            if float(total_received_attention.item()) <= 0.0:
                summary_values["received_attention_effective_key_count"].append(0.0)
                summary_values["received_attention_effective_key_fraction"].append(0.0)
                summary_values["max_received_attention_share"].append(0.0)
                continue

            received_share: torch.Tensor = received_attention / total_received_attention
            effective_key_count: torch.Tensor = 1.0 / received_share.square().sum().clamp_min(eps)
            summary_values["received_attention_effective_key_count"].append(float(effective_key_count))

            summary_values["received_attention_effective_key_fraction"].append(
                float(effective_key_count / float(valid_token_count))
            )

            summary_values["max_received_attention_share"].append(float(received_share.max()))

    if len(summary_values["positive_incoming_degree_mean"]) == 0:
        zero: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
        return {key: zero for key in summary_values}

    return {
        key: torch.tensor(values, device=device, dtype=torch.float32).mean() for key, values in summary_values.items()
    }


def record_routing_objective_diagnostics(
    bucket_prior: torch.Tensor,
    alignment_loss: torch.Tensor,
    uniformity_loss: torch.Tensor,
    scaled_uniformity_loss: torch.Tensor,
    routing_loss: torch.Tensor,
    row_teacher: torch.Tensor,
    positive_mask: torch.Tensor,
    positive_weights: torch.Tensor,
    same_bucket_prob: torch.Tensor,
    same_bucket_hard_ids: Optional[torch.Tensor],
    uniformity_background_mask: torch.Tensor,
    random_collision_mean: torch.Tensor,
    uniformity_eligible_mask: torch.Tensor,
    active_batch_size: int,
    num_batch_rows: Optional[int],
    eps: float,
) -> None:
    """
    Record TensorBoard summaries for the sampled QuARK routing objective.

    Args:
        bucket_prior: Random same-bucket prior for the current number of code bits.
        alignment_loss: Positive-edge alignment loss.
        uniformity_loss: One-sided random background uniformity loss.
        scaled_uniformity_loss: Weighted uniformity-loss contribution.
        routing_loss: Total alignment-uniformity routing loss.
        row_teacher: Detached row-conditional teacher probabilities that supply the device and dtype.
        positive_mask: Mutual above-background positive-edge mask.
        positive_weights: Detached normalized positive-edge weights.
        same_bucket_prob: Relaxed same-bucket probabilities for sampled pairs.
        same_bucket_hard_ids: Optional hard bucket IDs from the executed sparse forward path with shape
            `[rows, heads, samples]`. Hard background-collision diagnostics are omitted when unavailable.
        uniformity_background_mask: Final random background mask used by uniformity loss with shape
            `[rows, heads, samples, samples]`.
        random_collision_mean: Per-item/head random relaxed collision mean.
        uniformity_eligible_mask: Item/head mask for groups with sampled background pairs.
        active_batch_size: Number of rows that contributed samples.
        num_batch_rows: Optional original dense batch row count before sampling drops.
        eps: Numerical stability epsilon.
    """
    original_batch_count: torch.Tensor = torch.tensor(
        float(active_batch_size if num_batch_rows is None else num_batch_rows),
        device=row_teacher.device,
        dtype=torch.float32,
    )

    active_batch_count: torch.Tensor = torch.tensor(
        float(active_batch_size),
        device=row_teacher.device,
        dtype=torch.float32,
    )

    active_batch_fraction: torch.Tensor = safe_divide(
        numerator=active_batch_count,
        denominator=original_batch_count,
        eps=eps,
    )
    positive_float: torch.Tensor = positive_mask.to(dtype=row_teacher.dtype)
    positive_count: torch.Tensor = positive_float.sum()

    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/bucket_prior",
        value=bucket_prior,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/alignment_loss",
        value=alignment_loss.detach(),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/uniformity_loss",
        value=uniformity_loss.detach(),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/scaled_uniformity_loss",
        value=scaled_uniformity_loss.detach(),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/loss_attention_bucket_routing",
        value=routing_loss.detach(),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/active_batch_fraction",
        value=active_batch_fraction,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/dropped_batch_fraction",
        value=1.0 - active_batch_fraction,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/positive_weight_mean",
        value=safe_divide(
            numerator=positive_weights.sum(),
            denominator=positive_count,
            eps=eps,
        ),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/positive_weighted_relaxed_collision",
        value=safe_divide(
            numerator=(positive_weights * same_bucket_prob.detach()).sum(),
            denominator=positive_weights.sum(),
            eps=eps,
        ),
    )
    positive_relaxed_collision: torch.Tensor = safe_divide(
        numerator=(positive_float * same_bucket_prob.detach()).sum(),
        denominator=positive_count,
        eps=eps,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/positive_relaxed_collision_rate",
        value=positive_relaxed_collision,
    )
    hard_same_bucket: Optional[torch.Tensor] = None

    if same_bucket_hard_ids is not None:
        hard_same_bucket = same_bucket_hard_ids[:, :, :, None].eq(same_bucket_hard_ids[:, :, None, :])
        positive_hard_same_bucket_rate: torch.Tensor = safe_divide(
            numerator=(hard_same_bucket.to(dtype=row_teacher.dtype) * positive_float).sum(),
            denominator=positive_count,
            eps=eps,
        )
        positive_relaxed_minus_hard_collision: torch.Tensor = (
            positive_relaxed_collision - positive_hard_same_bucket_rate
        )
        tensorboard_logger.record_summary(
            key="train/step/attention_bucket_routing/positive_relaxed_hard_collision_gap",
            value=positive_relaxed_minus_hard_collision.abs(),
        )
        tensorboard_logger.record_summary(
            key="train/step/attention_bucket_routing/positive_relaxed_minus_hard_collision",
            value=positive_relaxed_minus_hard_collision,
        )

    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/random_relaxed_collision_mean",
        value=safe_divide(
            numerator=(random_collision_mean * uniformity_eligible_mask.to(dtype=random_collision_mean.dtype)).sum(),
            denominator=uniformity_eligible_mask.to(dtype=random_collision_mean.dtype).sum(),
            eps=eps,
        ),
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/random_relaxed_collision_prior_ratio",
        value=safe_divide(
            numerator=(random_collision_mean * uniformity_eligible_mask.to(dtype=random_collision_mean.dtype)).sum(),
            denominator=(
                uniformity_eligible_mask.to(dtype=random_collision_mean.dtype).sum()
                * bucket_prior.to(dtype=random_collision_mean.dtype)
            ),
            eps=eps,
        ),
    )
    if hard_same_bucket is None:
        return

    uniformity_background_mask = uniformity_background_mask.to(
        device=hard_same_bucket.device,
        dtype=torch.bool,
    )
    random_hard_collision: torch.Tensor = hard_same_bucket & uniformity_background_mask
    background_pair_count: torch.Tensor = uniformity_background_mask.to(
        dtype=row_teacher.dtype,
    ).sum(dim=(-1, -2))
    random_hard_collision_mean: torch.Tensor = safe_divide(
        numerator=random_hard_collision.to(dtype=row_teacher.dtype).sum(dim=(-1, -2)),
        denominator=background_pair_count,
        eps=eps,
    )
    uniformity_eligible_weights: torch.Tensor = uniformity_eligible_mask.to(
        device=random_hard_collision_mean.device,
        dtype=random_hard_collision_mean.dtype,
    )
    random_hard_collision_rate: torch.Tensor = safe_divide(
        numerator=(random_hard_collision_mean * uniformity_eligible_weights).sum(),
        denominator=uniformity_eligible_weights.sum(),
        eps=eps,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/random_hard_collision_rate",
        value=random_hard_collision_rate,
    )
    tensorboard_logger.record_summary(
        key="train/step/attention_bucket_routing/random_hard_collision_prior_ratio",
        value=safe_divide(
            numerator=random_hard_collision_rate,
            denominator=bucket_prior.to(dtype=random_hard_collision_rate.dtype),
            eps=eps,
        ),
    )
