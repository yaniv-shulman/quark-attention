"""Check lightweight context summaries against actual unpadded batch sizes."""

from unittest.mock import Mock

import pytest
import torch
from torch_geometric.data import Batch, Data

from quark_attention.benchmarks.gnn.common import train
from quark_attention.benchmarks.gnn.common.train import ContextLengthStats


def test_packed_graphs_are_individual_contexts_not_batch_totals() -> None:
    """Exclude packed-batch totals and any padding from graph context sizes."""
    stats = ContextLengthStats()
    stats.update(batch=Batch.from_data_list([Data(num_nodes=3), Data(num_nodes=5)]))
    stats.update(batch=Batch.from_data_list([Data(num_nodes=2)]))

    assert stats.count == 3
    assert stats.total_nodes == 10
    assert stats.max_nodes == 5


def test_products_counts_all_sampled_nodes_not_only_prediction_seeds() -> None:
    """Each sampled Products neighborhood is one complete attention context."""
    stats = ContextLengthStats()
    stats.update(batch=Data(num_nodes=7, batch_size=2))
    stats.update(batch=Data(num_nodes=11, batch_size=1))

    assert stats.count == 2
    assert stats.total_nodes == 18
    assert stats.max_nodes == 11


def test_empty_contexts_do_not_create_observations() -> None:
    """Empty graphs contribute neither observations nor a fabricated maximum."""
    stats = ContextLengthStats()
    stats.update(batch=Batch.from_data_list([Data(num_nodes=0), Data(num_nodes=0)]))

    assert stats == ContextLengthStats()


def test_only_pass_summary_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Emit one ordinary log line, independent of TensorBoard settings."""
    info = Mock()
    monkeypatch.setattr(train.logger_qa, "info", info)
    stats = ContextLengthStats()
    stats.log(phase="Training", global_step=0)
    stats.update(batch=Data(num_nodes=7))
    stats.update(batch=Data(num_nodes=11))
    info.assert_not_called()

    stats.log(phase="Training", global_step=42)

    info.assert_called_once_with(
        "%s attention contexts at step %d: count=%d, mean_nodes=%.2f, max_nodes=%d",
        "Training",
        42,
        2,
        9.0,
        11,
    )


def test_counting_preserves_rng_and_avoids_device_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only existing CPU metadata is read; no sampling or tensor copies occur."""
    batch = Batch.from_data_list([Data(num_nodes=3), Data(num_nodes=5)])
    state = torch.random.get_rng_state()

    def unexpected_device_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected tensor scalar read or device copy")

    monkeypatch.setattr(torch.Tensor, "item", unexpected_device_read)
    monkeypatch.setattr(torch.Tensor, "cpu", unexpected_device_read)
    stats = ContextLengthStats()
    stats.update(batch=batch)

    assert torch.equal(state, torch.random.get_rng_state())
    assert stats.max_nodes == 5


def test_non_cpu_graph_boundaries_fail_before_any_transfer() -> None:
    """Reject accelerator metadata instead of synchronizing to obtain counts."""
    batch = Data(ptr=torch.empty(2, dtype=torch.long, device="meta"), num_nodes=3)

    with pytest.raises(ValueError, match="before device transfer"):
        ContextLengthStats().update(batch=batch)


def test_invalid_context_count_fails_clearly() -> None:
    """Malformed node counts must not silently become context statistics."""
    with pytest.raises(ValueError, match="non-negative integers"):
        ContextLengthStats().update(batch=Data(num_nodes=-1))
