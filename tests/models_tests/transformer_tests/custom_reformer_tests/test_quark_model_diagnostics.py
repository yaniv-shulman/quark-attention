import torch

from quark_attention.models.transformer.custom_reformer.quark_attention import (
    QuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.quark_diagnostics import (
    _positive_component_summaries,
    _teacher_concentration_summaries,
)
from quark_attention.models.transformer.custom_reformer.quark_model_diagnostics import (
    _bucket_occupancy_summaries,
    _raw_routing_logit_summaries,
    _valid_sample_pair_mask,
    bucket_attention_diagnostic_summaries,
    quark_bucket_attention_diagnostic_summaries,
    record_lsh_bucket_attention_diagnostics,
    record_quark_bucket_attention_diagnostics,
)
from quark_attention.utils import tensorboard_logger


def _diagnostic_inputs() -> dict[str, torch.Tensor]:
    sampled_queries = torch.tensor(
        [
            [
                [1.0, 0.0, 0.5, 0.0],
                [0.9, 0.1, 0.4, 0.1],
                [0.0, 1.0, 0.0, 0.5],
                [0.1, 0.8, 0.1, 0.4],
            ]
        ]
    )
    sampled_keys = sampled_queries.clone()
    query_binary_logits = torch.tensor(
        [
            [
                [2.0, 2.0, 2.0, 2.0],
                [2.0, 2.0, 2.0, 2.0],
                [-2.0, -2.0, -2.0, -2.0],
                [-2.0, -2.0, -2.0, -2.0],
            ]
        ]
    )

    return {
        "sampled_queries": sampled_queries,
        "sampled_keys": sampled_keys,
        "sampled_batch_ids": torch.tensor([[0, 0, 0, 0]]),
        "sampled_token_ids": torch.tensor([[0, 1, 2, 3]]),
        "sampled_valid_mask": torch.tensor([[True, True, True, True]]),
        "query_binary_logits": query_binary_logits,
        "sampled_forward_bucket_ids": torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
        "full_bucket_ids": torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
    }


def test_bucket_occupancy_summaries_match_explicit_one_hot_reference() -> None:
    full_bucket_ids = torch.tensor(
        [
            [
                [0, 1, 1, 4, -1, 2],
                [3, 3, 1, 0, 4, 4],
            ]
        ]
    )
    num_bucket_values = 4

    summaries = _bucket_occupancy_summaries(
        full_bucket_ids=full_bucket_ids,
        num_bucket_values=num_bucket_values,
    )

    valid_mask = full_bucket_ids.ge(0) & full_bucket_ids.lt(num_bucket_values)
    one_hot = torch.nn.functional.one_hot(
        full_bucket_ids.clamp(min=0, max=num_bucket_values - 1),
        num_classes=num_bucket_values,
    ).to(dtype=torch.float32)
    bucket_counts = one_hot * valid_mask.unsqueeze(-1).to(dtype=torch.float32)
    bucket_counts = bucket_counts.sum(dim=-2)
    valid_token_counts = valid_mask.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
    bucket_fractions = bucket_counts / valid_token_counts.clamp_min(1.0)
    bucket_entropy = -(bucket_fractions.clamp_min(1e-6).log() * bucket_fractions).sum(dim=-1)

    expected = {
        "active_bucket_fraction": bucket_counts.gt(0).to(dtype=torch.float32).mean(),
        "entropy_effective_bucket_count": bucket_entropy.exp().mean(),
        "entropy_effective_bucket_fraction": (bucket_entropy.exp() / num_bucket_values).mean(),
        "effective_bucket_count": bucket_entropy.exp().mean(),
        "effective_bucket_fraction": (bucket_entropy.exp() / num_bucket_values).mean(),
        "simpson_effective_bucket_count": (1.0 / bucket_fractions.square().sum(dim=-1)).mean(),
        "simpson_effective_bucket_fraction": ((1.0 / bucket_fractions.square().sum(dim=-1)) / num_bucket_values).mean(),
        "max_bucket_occupancy_fraction": bucket_fractions.max(dim=-1).values.mean(),
        "normalized_bucket_entropy": (bucket_entropy / torch.log(torch.tensor(float(num_bucket_values)))).mean(),
    }

    for key, expected_value in expected.items():
        assert torch.allclose(summaries[key], expected_value)


def test_bucket_occupancy_summaries_distinguish_balanced_and_collapsed() -> None:
    balanced = _bucket_occupancy_summaries(
        full_bucket_ids=torch.tensor([[[0, 1, 2, 3]]]),
        num_bucket_values=4,
    )
    collapsed = _bucket_occupancy_summaries(
        full_bucket_ids=torch.tensor([[[1, 1, 1, 1]]]),
        num_bucket_values=4,
    )

    assert torch.allclose(
        balanced["simpson_effective_bucket_count"],
        torch.tensor(4.0),
    )
    assert torch.allclose(
        balanced["max_bucket_occupancy_fraction"],
        torch.tensor(0.25),
    )
    assert torch.allclose(
        collapsed["simpson_effective_bucket_count"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        collapsed["max_bucket_occupancy_fraction"],
        torch.tensor(1.0),
    )


def test_bucket_occupancy_summaries_exclude_padded_sentinel_tokens() -> None:
    summaries = _bucket_occupancy_summaries(
        full_bucket_ids=torch.tensor([[[0, 1, 4, -1]]]),
        num_bucket_values=4,
    )

    assert torch.allclose(
        summaries["simpson_effective_bucket_count"],
        torch.tensor(2.0),
    )
    assert torch.allclose(
        summaries["max_bucket_occupancy_fraction"],
        torch.tensor(0.5),
    )


def test_simpson_effective_bucket_count_matches_explicit_reference() -> None:
    summaries = _bucket_occupancy_summaries(
        full_bucket_ids=torch.tensor([[[0, 0, 1, 2]]]),
        num_bucket_values=4,
    )
    bucket_fractions = torch.tensor([0.5, 0.25, 0.25, 0.0])
    expected = 1.0 / bucket_fractions.square().sum()

    assert torch.allclose(summaries["simpson_effective_bucket_count"], expected)


def test_raw_routing_logit_summaries_for_zero_logits() -> None:
    summaries = _raw_routing_logit_summaries(
        query_binary_logits=torch.zeros(1, 3, 4),
        sampled_valid_mask=torch.tensor([[True, True, True]]),
        num_attn_heads=2,
        num_bits=2,
        temperature=0.25,
    )

    assert torch.equal(summaries["mean_abs_routing_logit"], torch.tensor(0.0))
    assert torch.equal(summaries["soft_bit_confidence_mean"], torch.tensor(0.0))
    assert torch.equal(
        summaries["soft_bits_near_threshold_fraction"],
        torch.tensor(1.0),
    )
    assert torch.equal(
        summaries["hard_one_fraction_per_head_bit"],
        torch.zeros(2, 2),
    )
    assert torch.equal(summaries["hard_bit_imbalance_mean"], torch.tensor(1.0))
    assert torch.equal(summaries["near_constant_hard_bit_fraction"], torch.tensor(1.0))


def test_raw_routing_logit_summaries_for_confident_positive_and_negative_logits() -> None:
    summaries = _raw_routing_logit_summaries(
        query_binary_logits=torch.tensor([[[8.0, -8.0, 8.0, -8.0], [8.0, -8.0, 8.0, -8.0]]]),
        sampled_valid_mask=torch.tensor([[True, True]]),
        num_attn_heads=2,
        num_bits=2,
        temperature=0.25,
    )

    assert summaries["soft_bit_confidence_mean"] > 0.99
    assert torch.equal(
        summaries["soft_bits_near_threshold_fraction"],
        torch.tensor(0.0),
    )
    assert torch.equal(
        summaries["hard_one_fraction_per_head_bit"],
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
    )
    assert torch.equal(summaries["hard_bit_imbalance_mean"], torch.tensor(1.0))
    assert torch.equal(summaries["near_constant_hard_bit_fraction"], torch.tensor(1.0))
    assert torch.equal(summaries["hard_one_fraction_min"], torch.tensor(0.0))
    assert torch.equal(summaries["hard_one_fraction_max"], torch.tensor(1.0))


def test_raw_routing_logit_summaries_for_balanced_hard_bits() -> None:
    summaries = _raw_routing_logit_summaries(
        query_binary_logits=torch.tensor([[[2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [-2.0, 2.0]]]),
        sampled_valid_mask=torch.tensor([[True, True, True, True]]),
        num_attn_heads=1,
        num_bits=2,
        temperature=0.25,
    )

    assert torch.allclose(
        summaries["hard_one_fraction_per_head_bit"],
        torch.tensor([[0.5, 0.5]]),
    )
    assert torch.equal(summaries["hard_bit_imbalance_mean"], torch.tensor(0.0))
    assert torch.equal(summaries["near_constant_hard_bit_fraction"], torch.tensor(0.0))


def test_raw_routing_logit_summaries_exclude_padded_tokens_from_bit_statistics() -> None:
    summaries = _raw_routing_logit_summaries(
        query_binary_logits=torch.tensor([[[2.0, -2.0], [-2.0, 2.0], [9.0, 9.0], [9.0, 9.0]]]),
        sampled_valid_mask=torch.tensor([[True, True, False, False]]),
        num_attn_heads=1,
        num_bits=2,
        temperature=0.25,
    )

    assert torch.allclose(
        summaries["hard_one_fraction_per_head_bit"],
        torch.tensor([[0.5, 0.5]]),
    )
    assert torch.equal(summaries["hard_bit_imbalance_mean"], torch.tensor(0.0))
    assert torch.equal(summaries["hard_one_fraction_min"], torch.tensor(0.5))
    assert torch.equal(summaries["hard_one_fraction_max"], torch.tensor(0.5))


def test_positive_component_summaries_treat_chain_as_one_component() -> None:
    positive_mask = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    positive_mask[0, 0, 0, 1] = True
    positive_mask[0, 0, 1, 2] = True
    positive_mask[0, 0, 2, 3] = True

    summaries = _positive_component_summaries(
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, 4, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["largest_positive_component_fraction"],
        torch.tensor(1.0),
    )
    assert torch.allclose(summaries["positive_component_count"], torch.tensor(1.0))
    assert torch.allclose(
        summaries["positive_component_count_fraction"],
        torch.tensor(0.25),
    )


def test_positive_component_summaries_count_disconnected_groups() -> None:
    positive_mask = torch.zeros(1, 1, 5, 5, dtype=torch.bool)
    positive_mask[0, 0, 0, 1] = True
    positive_mask[0, 0, 2, 3] = True

    summaries = _positive_component_summaries(
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, 5, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["largest_positive_component_fraction"],
        torch.tensor(0.4),
    )
    assert torch.allclose(summaries["positive_component_count"], torch.tensor(3.0))
    assert torch.allclose(
        summaries["positive_component_count_fraction"],
        torch.tensor(0.6),
    )


def test_positive_components_exclude_noncontiguous_padding() -> None:
    """Exclude padded bridges and count isolated valid nodes as components."""
    mask = torch.zeros(1, 1, 6, 6, dtype=torch.bool)
    mask[0, 0, 2, 0] = True
    mask[0, 0, 2, 3] = True
    mask[0, 0, 3, 4] = True
    mask[0, 0, 5, 5] = True
    summaries = _positive_component_summaries(
        positive_mask=mask,
        grouped_valid_mask=torch.tensor([[True, False, True, False, True, True]]),
        eps=1e-12,
    )
    torch.testing.assert_close(summaries["largest_positive_component_fraction"], torch.tensor(0.5))
    torch.testing.assert_close(summaries["positive_component_count"], torch.tensor(3.0))
    torch.testing.assert_close(summaries["positive_component_count_fraction"], torch.tensor(0.75))
    torch.testing.assert_close(summaries["positive_effective_component_count"], torch.tensor(8.0 / 3.0))


def test_positive_component_summaries_average_item_head_groups_independently() -> None:
    positive_mask = torch.zeros(2, 2, 4, 4, dtype=torch.bool)
    grouped_valid_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    positive_mask[0, 0, 0, 1] = True
    positive_mask[0, 0, 1, 2] = True
    positive_mask[0, 0, 2, 3] = True
    positive_mask[0, 1, 0, 1] = True
    positive_mask[1, 0, 0, 1] = True
    positive_mask[1, 1, 0, 1] = True

    summaries = _positive_component_summaries(
        positive_mask=positive_mask,
        grouped_valid_mask=grouped_valid_mask,
        eps=1e-6,
    )

    expected_largest_fraction = torch.tensor((1.0 + 0.5 + 1.0 + 1.0) / 4.0)
    expected_component_count = torch.tensor((1.0 + 3.0 + 1.0 + 1.0) / 4.0)

    assert torch.allclose(
        summaries["largest_positive_component_fraction"],
        expected_largest_fraction,
    )
    assert torch.allclose(
        summaries["positive_component_count"],
        expected_component_count,
    )


def test_teacher_concentration_summaries_for_uniform_attention() -> None:
    num_tokens = 10
    row_teacher = torch.full((1, 1, num_tokens, num_tokens), 1.0 / num_tokens)
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, num_tokens, dtype=torch.bool),
        eps=1e-6,
    )

    assert summaries["received_attention_effective_key_fraction"] > 0.99
    assert torch.allclose(
        summaries["max_received_attention_share"],
        torch.tensor(0.1),
    )
    assert torch.allclose(
        summaries["received_attention_top1pct_key_fraction"],
        torch.tensor(0.1),
    )


def test_teacher_concentration_summaries_for_one_dominant_key() -> None:
    num_tokens = 100
    row_teacher = torch.zeros(1, 1, num_tokens, num_tokens)
    row_teacher[:, :, :, 0] = 1.0
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, num_tokens, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["received_attention_effective_key_count"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        summaries["received_attention_effective_key_fraction"],
        torch.tensor(0.01),
    )
    assert torch.allclose(
        summaries["max_received_attention_share"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        summaries["received_attention_top1pct_key_fraction"],
        torch.tensor(1.0),
    )


def test_teacher_concentration_summaries_for_several_dominant_keys() -> None:
    num_tokens = 10
    row_teacher = torch.zeros(1, 1, num_tokens, num_tokens)
    row_teacher[:, :, :, 0] = 0.5
    row_teacher[:, :, :, 1] = 0.5
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, num_tokens, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["received_attention_effective_key_count"],
        torch.tensor(2.0),
    )
    assert torch.allclose(
        summaries["received_attention_effective_key_fraction"],
        torch.tensor(0.2),
    )
    assert torch.allclose(
        summaries["max_received_attention_share"],
        torch.tensor(0.5),
    )


def test_teacher_concentration_summaries_for_positive_hub_and_even_edges() -> None:
    num_tokens = 10
    row_teacher = torch.full((2, 1, num_tokens, num_tokens), 1.0 / num_tokens)
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)
    positive_mask[0, 0, 1:, 0] = True
    for token_idx in range(num_tokens):
        positive_mask[1, 0, token_idx, (token_idx + 1) % num_tokens] = True

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(2, num_tokens, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["positive_edges_top1pct_key_fraction"],
        torch.tensor((1.0 + 0.1) / 2.0),
    )
    assert torch.allclose(
        summaries["positive_incoming_degree_max"],
        torch.tensor((9.0 + 1.0) / 2.0),
    )


def test_teacher_concentration_summaries_ignore_padded_samples() -> None:
    row_teacher = torch.zeros(1, 1, 5, 5)
    row_teacher[:, :, :4, :4] = 0.25
    row_teacher[:, :, :, 4] = 100.0
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)
    positive_mask[:, :, :, 4] = True

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.tensor([[True, True, True, True, False]]),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["received_attention_effective_key_count"],
        torch.tensor(4.0),
    )
    assert torch.allclose(
        summaries["positive_incoming_degree_max"],
        torch.tensor(0.0),
    )


def test_teacher_concentration_summaries_average_item_head_groups_independently() -> None:
    num_tokens = 10
    row_teacher = torch.zeros(1, 2, num_tokens, num_tokens)
    row_teacher[:, 0] = 1.0 / num_tokens
    row_teacher[:, 1, :, 0] = 1.0
    positive_mask = torch.zeros_like(row_teacher, dtype=torch.bool)

    summaries = _teacher_concentration_summaries(
        row_teacher=row_teacher,
        positive_mask=positive_mask,
        grouped_valid_mask=torch.ones(1, num_tokens, dtype=torch.bool),
        eps=1e-6,
    )

    assert torch.allclose(
        summaries["received_attention_effective_key_fraction"],
        torch.tensor((1.0 + 0.1) / 2.0),
    )
    assert torch.allclose(
        summaries["max_received_attention_share"],
        torch.tensor((0.1 + 1.0) / 2.0),
    )


def test_bucket_occupancy_summaries_are_finite_for_large_bucket_count() -> None:
    full_bucket_ids = torch.arange(2048).remainder(4096).view(1, 1, 2048)

    summaries = _bucket_occupancy_summaries(
        full_bucket_ids=full_bucket_ids,
        num_bucket_values=4096,
    )

    for key, value in summaries.items():
        assert torch.isfinite(value).all(), key


def test_quark_bucket_attention_diagnostic_summaries_include_expected_keys() -> None:
    inputs = _diagnostic_inputs()

    summaries = quark_bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        query_binary_logits=inputs["query_binary_logits"],
        num_attn_heads=2,
        attn_head_size=2,
        num_bits=2,
        sampled_forward_bucket_ids=inputs["sampled_forward_bucket_ids"],
        full_bucket_ids=inputs["full_bucket_ids"],
        token_id_sequence_length=4,
        chunk_length=2,
        num_chunks_before=0,
        num_chunks_after=0,
    )

    expected_keys = {
        "same_bucket_pair_fraction_baseline",
        "hard_same_bucket_pair_fraction_baseline",
        "hard_same_bucket_random_pair_collision_rate",
        "same_bucket_attention_mass_lift",
        "top1_same_bucket_lift",
        "top4_same_bucket_lift",
        "top4_same_bucket_attention_mass_lift",
        "normalized_row_entropy_mean",
        "normalized_column_entropy_mean",
        "above_row_background_fraction",
        "above_column_background_fraction",
        "positive_edge_fraction",
        "positive_edges_per_valid_query_mean",
        "positive_edges_per_valid_key_mean",
        "positive_harmonic_affinity_mean",
        "positive_hard_same_bucket_rate",
        "positive_incoming_degree_mean",
        "positive_incoming_degree_p50",
        "positive_incoming_degree_p90",
        "positive_incoming_degree_p95",
        "positive_incoming_degree_p99",
        "positive_incoming_degree_max",
        "positive_edges_top1pct_key_fraction",
        "positive_edges_top5pct_key_fraction",
        "positive_edges_top10pct_key_fraction",
        "received_attention_top1pct_key_fraction",
        "received_attention_top5pct_key_fraction",
        "received_attention_top10pct_key_fraction",
        "received_attention_effective_key_count",
        "received_attention_effective_key_fraction",
        "max_received_attention_share",
        "positive_component_count",
        "positive_component_count_fraction",
        "largest_positive_component_fraction",
        "valid_key_count_mean",
        "valid_key_count_min",
        "valid_key_count_max",
        "valid_pair_fraction",
        "bucket_ids",
        "active_bucket_fraction",
        "effective_bucket_count",
        "effective_bucket_fraction",
        "entropy_effective_bucket_count",
        "entropy_effective_bucket_fraction",
        "simpson_effective_bucket_count",
        "simpson_effective_bucket_fraction",
        "max_bucket_occupancy_fraction",
        "normalized_bucket_entropy",
        "mean_abs_routing_logit",
        "soft_bit_confidence_mean",
        "soft_bits_near_threshold_fraction",
        "hard_one_fraction_per_head_bit",
        "hard_bit_imbalance_mean",
        "near_constant_hard_bit_fraction",
        "hard_one_fraction_min",
        "hard_one_fraction_max",
        "actual_selected_pair_fraction_baseline",
        "actual_attention_mass_lift",
        "top1_actual_selected_lift",
        "top4_actual_selected_lift",
    }

    assert expected_keys <= set(summaries)

    for key, value in summaries.items():
        assert isinstance(value, torch.Tensor), key
        assert torch.isfinite(value).all(), key

    assert torch.equal(
        summaries["bucket_ids"],
        inputs["sampled_forward_bucket_ids"].flatten().float(),
    )


def test_quark_hard_routing_diagnostics_follow_executed_bucket_ids() -> None:
    inputs = _diagnostic_inputs()
    executed_bucket_ids = torch.tensor([[[0, 1, 2, 3], [0, 0, 0, 0]]])
    auxiliary_logits = torch.full_like(inputs["query_binary_logits"], 8.0)

    quark_summaries = quark_bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        query_binary_logits=auxiliary_logits,
        num_attn_heads=2,
        attn_head_size=2,
        num_bits=2,
        sampled_forward_bucket_ids=executed_bucket_ids,
    )
    explicit_summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        sampled_bucket_ids=executed_bucket_ids,
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=4,
    )

    for key in (
        "same_bucket_pair_fraction_baseline",
        "hard_same_bucket_random_pair_collision_rate",
        "same_bucket_attention_mass_lift",
        "top1_same_bucket_lift",
        "top4_same_bucket_lift",
        "positive_hard_same_bucket_rate",
    ):
        assert torch.allclose(quark_summaries[key], explicit_summaries[key]), key

    assert torch.equal(quark_summaries["bucket_ids"], executed_bucket_ids.flatten().float())
    assert not torch.allclose(
        quark_summaries["same_bucket_pair_fraction_baseline"],
        torch.tensor(1.0),
    )


def test_quark_diagnostics_omit_hard_routing_summaries_without_forward_bucket_ids() -> None:
    inputs = _diagnostic_inputs()

    summaries = quark_bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        query_binary_logits=inputs["query_binary_logits"],
        num_attn_heads=2,
        attn_head_size=2,
        num_bits=2,
    )

    assert "mean_abs_routing_logit" in summaries
    assert "positive_edge_fraction" in summaries
    assert "bucket_ids" not in summaries
    assert "same_bucket_pair_fraction_baseline" not in summaries
    assert "positive_hard_same_bucket_rate" not in summaries


def test_identical_hard_assignments_match_quark_and_lsh_occupancy_summaries() -> None:
    inputs = _diagnostic_inputs()
    explicit_summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        sampled_bucket_ids=torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=4,
        full_bucket_ids=inputs["full_bucket_ids"],
    )
    quark_summaries = quark_bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        query_binary_logits=inputs["query_binary_logits"],
        num_attn_heads=2,
        attn_head_size=2,
        num_bits=2,
        sampled_forward_bucket_ids=inputs["sampled_forward_bucket_ids"],
        full_bucket_ids=inputs["full_bucket_ids"],
    )

    for key in (
        "same_bucket_pair_fraction_baseline",
        "hard_same_bucket_random_pair_collision_rate",
        "entropy_effective_bucket_count",
        "simpson_effective_bucket_count",
        "max_bucket_occupancy_fraction",
        "normalized_bucket_entropy",
    ):
        assert torch.allclose(explicit_summaries[key], quark_summaries[key]), key


def test_teacher_statistics_ignore_hard_bucket_assignment() -> None:
    inputs = _diagnostic_inputs()
    first_summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        sampled_bucket_ids=torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=4,
    )
    second_summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        sampled_bucket_ids=torch.tensor([[[0, 1, 2, 3], [3, 2, 1, 0]]]),
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=4,
    )

    for key in (
        "positive_edge_fraction",
        "positive_edges_per_valid_query_mean",
        "positive_edges_per_valid_key_mean",
        "positive_harmonic_affinity_mean",
        "positive_incoming_degree_p90",
        "positive_edges_top10pct_key_fraction",
        "received_attention_top10pct_key_fraction",
        "received_attention_effective_key_fraction",
        "max_received_attention_share",
        "positive_component_count",
        "positive_component_count_fraction",
        "largest_positive_component_fraction",
    ):
        assert torch.allclose(first_summaries[key], second_summaries[key]), key


def test_teacher_statistics_are_normalized_per_item_head_before_averaging() -> None:
    sampled_queries = torch.tensor(
        [
            [
                [-1.1258, -1.1524],
                [-0.2506, -0.4339],
                [0.8487, 0.6920],
                [-0.3160, -2.1152],
            ],
            [
                [0.3223, -1.2633],
                [0.3500, 0.3081],
                [0.1198, 1.2377],
                [1.1168, -0.2473],
            ],
        ]
    )
    sampled_keys = torch.tensor(
        [
            [
                [-1.3527, -1.6959],
                [0.5667, 0.7935],
                [0.5988, -1.5551],
                [-0.3414, 1.8530],
            ],
            [
                [0.7502, -0.5855],
                [-0.1734, 0.1835],
                [1.3894, 1.5863],
                [0.9463, -0.8437],
            ],
        ]
    )
    sampled_batch_ids = torch.tensor([[0, 0, 0, 0], [1, 1, 9, 9]])
    sampled_token_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 99, 100]])
    sampled_valid_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
        sampled_bucket_ids=torch.zeros(2, 1, 4, dtype=torch.long),
        num_attn_heads=1,
        attn_head_size=2,
        num_bucket_values=4,
    )
    valid_pair_mask = _valid_sample_pair_mask(
        sampled_batch_ids=sampled_batch_ids,
        sampled_token_ids=sampled_token_ids,
        sampled_valid_mask=sampled_valid_mask,
    )
    row_teacher, column_teacher = QuarkAttention._mutual_attention_teacher(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        num_attn_heads=1,
        attn_head_size=2,
        valid_pair_mask=valid_pair_mask,
    )
    positive_mask, _, _ = QuarkAttention._positive_edge_weights_from_mutual_teacher(
        row_teacher=row_teacher,
        column_teacher=column_teacher,
        valid_pair_mask=valid_pair_mask,
        eps=1e-6,
    )
    valid_key_counts = valid_pair_mask.sum(dim=-1).to(dtype=torch.float32)
    valid_query_counts = valid_pair_mask.sum(dim=-2).to(dtype=torch.float32)
    row_background = torch.where(
        valid_key_counts > 0,
        1.0 / valid_key_counts.clamp_min(1.0),
        torch.zeros_like(valid_key_counts),
    )[:, None, :, None]
    column_background = torch.where(
        valid_query_counts > 0,
        1.0 / valid_query_counts.clamp_min(1.0),
        torch.zeros_like(valid_query_counts),
    )[:, None, None, :]
    above_row_background = row_teacher.gt(row_background) & valid_pair_mask[:, None]
    above_column_background = column_teacher.gt(column_background) & valid_pair_mask[:, None]
    valid_pair_weights = valid_pair_mask[:, None].to(dtype=torch.float32)
    valid_pair_count_by_group = valid_pair_weights.sum(dim=(-1, -2))
    expected_above_row_fraction = (
        (above_row_background.to(dtype=torch.float32) * valid_pair_weights).sum(dim=(-1, -2))
        / valid_pair_count_by_group.clamp_min(1.0)
    ).mean()
    expected_above_column_fraction = (
        (above_column_background.to(dtype=torch.float32) * valid_pair_weights).sum(dim=(-1, -2))
        / valid_pair_count_by_group.clamp_min(1.0)
    ).mean()
    expected_positive_fraction = (
        (positive_mask.to(dtype=torch.float32) * valid_pair_weights).sum(dim=(-1, -2))
        / valid_pair_count_by_group.clamp_min(1.0)
    ).mean()
    pooled_positive_fraction = (
        positive_mask.to(dtype=torch.float32) * valid_pair_weights
    ).sum() / valid_pair_weights.sum()
    valid_query_mask = valid_pair_mask.any(dim=-1) & sampled_valid_mask
    valid_query_weights = valid_query_mask[:, None].to(dtype=torch.float32)
    expected_positive_edges_per_query = (
        (positive_mask.to(dtype=torch.float32).sum(dim=-1) * valid_query_weights).sum(dim=-1)
        / valid_query_weights.sum(dim=-1).clamp_min(1.0)
    ).mean()
    valid_key_mask = valid_pair_mask.any(dim=-2) & sampled_valid_mask
    valid_key_weights = valid_key_mask[:, None].to(dtype=torch.float32)
    expected_positive_edges_per_key = (
        (positive_mask.to(dtype=torch.float32).sum(dim=-2) * valid_key_weights).sum(dim=-1)
        / valid_key_weights.sum(dim=-1).clamp_min(1.0)
    ).mean()

    assert torch.allclose(
        summaries["above_row_background_fraction"],
        expected_above_row_fraction,
        atol=1e-6,
    )
    assert torch.allclose(
        summaries["above_column_background_fraction"],
        expected_above_column_fraction,
        atol=1e-6,
    )

    assert torch.allclose(
        summaries["positive_edge_fraction"],
        expected_positive_fraction,
        atol=1e-6,
    )
    assert not torch.allclose(
        summaries["positive_edge_fraction"],
        pooled_positive_fraction,
        atol=1e-6,
    )
    assert torch.allclose(
        summaries["positive_edges_per_valid_query_mean"],
        expected_positive_edges_per_query,
        atol=1e-6,
    )
    assert torch.allclose(
        summaries["positive_edges_per_valid_key_mean"],
        expected_positive_edges_per_key,
        atol=1e-6,
    )
    assert summaries["above_row_background_fraction"] <= 1.0
    assert summaries["above_column_background_fraction"] <= 1.0
    assert summaries["received_attention_effective_key_fraction"] <= 1.0
    assert torch.isfinite(summaries["positive_component_count_fraction"])


def test_attention_mass_summaries_ignore_invalid_query_slots() -> None:
    sampled_queries = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [99.0, 0.0], [0.0, 99.0]]])
    sampled_keys = sampled_queries.clone()
    sampled_valid_mask = torch.tensor([[True, True, False, False]])

    summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=sampled_queries,
        sampled_keys=sampled_keys,
        sampled_batch_ids=torch.tensor([[0, 0, 0, 0]]),
        sampled_token_ids=torch.tensor([[0, 1, 2, 3]]),
        sampled_valid_mask=sampled_valid_mask,
        sampled_bucket_ids=torch.zeros(1, 1, 4, dtype=torch.long),
        num_attn_heads=1,
        attn_head_size=2,
        num_bucket_values=4,
        full_bucket_ids=torch.zeros(1, 1, 4, dtype=torch.long),
        token_id_sequence_length=4,
        chunk_length=2,
        num_chunks_before=0,
        num_chunks_after=0,
    )

    assert torch.allclose(
        summaries["same_bucket_pair_fraction_baseline"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        summaries["same_bucket_attention_mass_lift"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        summaries["actual_selected_pair_fraction_baseline"],
        torch.tensor(1.0),
    )
    assert torch.allclose(
        summaries["actual_attention_mass_lift"],
        torch.tensor(1.0),
    )


def test_bucket_ids_histogram_excludes_invalid_sample_slots() -> None:
    summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=torch.zeros(2, 4, 4),
        sampled_keys=torch.zeros(2, 4, 4),
        sampled_batch_ids=torch.tensor(
            [
                [0, 0, 0, 0],
                [1, 1, 1, 1],
            ],
        ),
        sampled_token_ids=torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ],
        ),
        sampled_valid_mask=torch.tensor(
            [
                [True, True, False, False],
                [True, False, True, False],
            ],
        ),
        sampled_bucket_ids=torch.tensor(
            [
                [
                    [1, 2, 7, 7],
                    [3, 4, 7, 7],
                ],
                [
                    [5, 7, 6, 7],
                    [0, 7, -1, 7],
                ],
            ],
        ),
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=8,
    )

    assert torch.equal(
        summaries["bucket_ids"],
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0]),
    )


def test_top4_same_bucket_attention_mass_lift_uses_topk_mass_ratio() -> None:
    sampled_queries = torch.zeros(2, 6, 2)
    sampled_keys = sampled_queries.clone()
    sampled_batch_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
    )
    sampled_token_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5],
        ],
    )
    sampled_valid_mask = torch.ones(2, 6, dtype=torch.bool)
    sampled_bucket_ids = torch.tensor(
        [
            [[0, 0, 1, 1, 2, 2]],
            [[0, 0, 0, 1, 1, 1]],
        ],
        dtype=torch.long,
    )
    attention_probs = torch.zeros(2, 1, 6, 6)

    def _fill_attention_row(
        *,
        row_idx: int,
        query_idx: int,
        same_probs: list[float],
        other_probs: list[float],
    ) -> None:
        query_bucket = int(sampled_bucket_ids[row_idx, 0, query_idx])
        same_key_indices = [
            key_idx
            for key_idx in range(6)
            if key_idx != query_idx and int(sampled_bucket_ids[row_idx, 0, key_idx]) == query_bucket
        ]
        other_key_indices = [
            key_idx
            for key_idx in range(6)
            if key_idx != query_idx and int(sampled_bucket_ids[row_idx, 0, key_idx]) != query_bucket
        ]

        for key_idx, prob in zip(same_key_indices, same_probs):
            attention_probs[row_idx, 0, query_idx, key_idx] = prob

        for key_idx, prob in zip(other_key_indices, other_probs):
            attention_probs[row_idx, 0, query_idx, key_idx] = prob

    for query_idx in range(6):
        _fill_attention_row(
            row_idx=0,
            query_idx=query_idx,
            same_probs=[0.30],
            other_probs=[0.25, 0.20, 0.15, 0.10],
        )
        _fill_attention_row(
            row_idx=1,
            query_idx=query_idx,
            same_probs=[0.10, 0.05],
            other_probs=[0.40, 0.30, 0.15],
        )

    original_attention_probs = QuarkAttention._attention_probs

    def _fake_attention_probs(**_: object) -> torch.Tensor:
        return attention_probs

    try:
        QuarkAttention._attention_probs = staticmethod(_fake_attention_probs)

        summaries = bucket_attention_diagnostic_summaries(
            sampled_queries=sampled_queries,
            sampled_keys=sampled_keys,
            sampled_batch_ids=sampled_batch_ids,
            sampled_token_ids=sampled_token_ids,
            sampled_valid_mask=sampled_valid_mask,
            sampled_bucket_ids=sampled_bucket_ids,
            num_attn_heads=1,
            attn_head_size=2,
            num_bucket_values=4,
        )
    finally:
        QuarkAttention._attention_probs = original_attention_probs

    expected_group_0_retained_mass = torch.tensor(0.30 / 0.90)
    expected_group_1_retained_mass = torch.tensor(0.10 / 0.95)
    expected_mean_retained_mass = (expected_group_0_retained_mass + expected_group_1_retained_mass) / 2.0
    expected_same_bucket_baseline = torch.tensor((0.20 + 0.40) / 2.0)
    old_unnormalized_retained_mass = torch.tensor((0.30 + 0.10) / 2.0)

    assert torch.allclose(
        summaries["same_bucket_pair_fraction_baseline"],
        expected_same_bucket_baseline,
        atol=1e-6,
    )
    assert torch.allclose(
        summaries["top4_same_bucket_attention_mass_lift"],
        expected_mean_retained_mass / expected_same_bucket_baseline,
        atol=1e-6,
    )
    assert not torch.allclose(
        summaries["top4_same_bucket_attention_mass_lift"],
        old_unnormalized_retained_mass / expected_same_bucket_baseline,
        atol=1e-6,
    )


def test_bucket_attention_diagnostic_summaries_accept_explicit_bucket_ids() -> None:
    inputs = _diagnostic_inputs()

    summaries = bucket_attention_diagnostic_summaries(
        sampled_queries=inputs["sampled_queries"],
        sampled_keys=inputs["sampled_keys"],
        sampled_batch_ids=inputs["sampled_batch_ids"],
        sampled_token_ids=inputs["sampled_token_ids"],
        sampled_valid_mask=inputs["sampled_valid_mask"],
        sampled_bucket_ids=torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
        num_attn_heads=2,
        attn_head_size=2,
        num_bucket_values=4,
        full_bucket_ids=inputs["full_bucket_ids"],
        token_id_sequence_length=4,
        chunk_length=2,
        num_chunks_before=0,
        num_chunks_after=0,
    )

    assert torch.isfinite(summaries["same_bucket_attention_mass_lift"])
    assert torch.isfinite(summaries["actual_attention_mass_lift"])
    assert torch.isfinite(summaries["positive_edge_fraction"])
    assert torch.isfinite(summaries["positive_hard_same_bucket_rate"])
    assert torch.equal(
        summaries["bucket_ids"],
        torch.tensor([3.0, 3.0, 0.0, 0.0, 3.0, 3.0, 0.0, 0.0]),
    )


def test_record_quark_bucket_attention_diagnostics_writes_tensorboard_summaries() -> None:
    inputs = _diagnostic_inputs()
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0

        record_quark_bucket_attention_diagnostics(
            tensorboard_prefix="quark/layer_0",
            sampled_queries=inputs["sampled_queries"],
            sampled_keys=inputs["sampled_keys"],
            sampled_batch_ids=inputs["sampled_batch_ids"],
            sampled_token_ids=inputs["sampled_token_ids"],
            sampled_valid_mask=inputs["sampled_valid_mask"],
            query_binary_logits=inputs["query_binary_logits"],
            num_attn_heads=2,
            attn_head_size=2,
            num_bits=2,
            sampled_forward_bucket_ids=inputs["sampled_forward_bucket_ids"],
        )

        assert (
            "train/step/bucket_attention/layer_0/same_bucket_attention_mass_lift" in tensorboard_logger.tensorboard_logs
        )
        assert "train/step/bucket_attention/layer_0/bucket_ids" in tensorboard_logger.tensorboard_logs
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_record_lsh_bucket_attention_diagnostics_writes_tensorboard_summaries() -> None:
    inputs = _diagnostic_inputs()
    original_logs = dict(tensorboard_logger.tensorboard_logs)

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0

        record_lsh_bucket_attention_diagnostics(
            tensorboard_prefix="lsh/layer_0",
            sampled_queries=inputs["sampled_queries"],
            sampled_keys=inputs["sampled_keys"],
            sampled_batch_ids=inputs["sampled_batch_ids"],
            sampled_token_ids=inputs["sampled_token_ids"],
            sampled_valid_mask=inputs["sampled_valid_mask"],
            sampled_bucket_ids=torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
            num_attn_heads=2,
            attn_head_size=2,
            num_bucket_values=4,
            full_bucket_ids=inputs["full_bucket_ids"],
            token_id_sequence_length=4,
            chunk_length=2,
            num_chunks_before=0,
            num_chunks_after=0,
        )

        assert (
            "train/step/bucket_attention/layer_0/same_bucket_attention_mass_lift" in tensorboard_logger.tensorboard_logs
        )
        assert "train/step/bucket_attention/layer_0/actual_attention_mass_lift" in tensorboard_logger.tensorboard_logs
        assert "train/step/bucket_attention/layer_0/positive_edge_fraction" in tensorboard_logger.tensorboard_logs
        assert (
            "train/step/bucket_attention/layer_0/received_attention_effective_key_fraction"
            in tensorboard_logger.tensorboard_logs
        )
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)


def test_lsh_diagnostics_do_not_advance_torch_rng_state() -> None:
    inputs = _diagnostic_inputs()
    original_logs = dict(tensorboard_logger.tensorboard_logs)
    torch.manual_seed(1234)
    rng_state = torch.random.get_rng_state()

    try:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs["global_step"] = 0
        record_lsh_bucket_attention_diagnostics(
            tensorboard_prefix="lsh/layer_0",
            sampled_queries=inputs["sampled_queries"],
            sampled_keys=inputs["sampled_keys"],
            sampled_batch_ids=inputs["sampled_batch_ids"],
            sampled_token_ids=inputs["sampled_token_ids"],
            sampled_valid_mask=inputs["sampled_valid_mask"],
            sampled_bucket_ids=torch.tensor([[[3, 3, 0, 0], [3, 3, 0, 0]]]),
            num_attn_heads=2,
            attn_head_size=2,
            num_bucket_values=4,
            full_bucket_ids=inputs["full_bucket_ids"],
            token_id_sequence_length=4,
            chunk_length=2,
            num_chunks_before=0,
            num_chunks_after=0,
        )

        assert torch.equal(torch.random.get_rng_state(), rng_state)
    finally:
        tensorboard_logger.tensorboard_logs.clear()
        tensorboard_logger.tensorboard_logs.update(original_logs)
