"""Verify the standalone Products context profiler matches loader semantics."""

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.sampler import NeighborSampler, NodeSamplerInput

from experiments import profile_products_contexts as profiler


def test_evaluation_groups_and_partial_batch_are_preserved() -> None:
    """Select existing evaluation groups rather than regrouping their seeds."""
    nodes = torch.arange(10)
    state = torch.random.get_rng_state()
    batches = profiler.seed_batches(nodes, batch_size=4, max_batches=10, shuffle=False, seed=52)
    assert torch.equal(state, torch.random.get_rng_state())
    assert sorted(index for index, _ in batches) == [0, 1, 2]
    for index, group in batches:
        assert torch.equal(group, nodes[4 * index : 4 * (index + 1)])
    assert sorted(group.numel() for _, group in batches) == [2, 4, 4]


def test_training_groups_are_reproducibly_shuffled() -> None:
    """Use local RNG state and distinct shuffled training seeds."""
    nodes = torch.arange(40)
    first = profiler.seed_batches(nodes, batch_size=4, max_batches=10, shuffle=True, seed=52)
    second = profiler.seed_batches(nodes, batch_size=4, max_batches=10, shuffle=True, seed=52)
    assert all(torch.equal(a[1], b[1]) for a, b in zip(first, second))
    assert torch.equal(torch.cat([group for _, group in first]).sort().values, nodes)
    assert any(not torch.equal(group, nodes[index * 4 : (index + 1) * 4]) for index, group in first)


def test_quantile_statistics_and_observed_maximum() -> None:
    """Match explicit reference statistics without claiming a population maximum."""
    result = profiler.summarize([10, 20, 30, 40])
    assert result == {
        "count": 4,
        "mean": 25,
        "median": 25,
        "p90": 37,
        "min": 10,
        "observed_max": 40,
    }
    with pytest.raises(ValueError):
        profiler.summarize([])


def test_direct_sampler_matches_neighbor_loader_and_restores_rng() -> None:
    """Count exactly the loader's deduplicated context without features or padding."""
    edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6], [1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 0]])
    graph = Data(edge_index=edges, num_nodes=8)
    nodes = torch.tensor([0, 2])
    loader = NeighborLoader(
        graph,
        input_nodes=nodes,
        num_neighbors=[2, 2],
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    iterator = iter(loader)
    sampler = NeighborSampler(graph, num_neighbors=[2, 2])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(52)
        batch = next(iterator)
        torch.random.default_generator.manual_seed(52)
        output = sampler.sample_from_nodes(NodeSamplerInput(input_id=None, node=nodes))
    assert torch.equal(batch.n_id, output.node)
    assert output.node.unique().numel() == batch.num_nodes
    assert batch.num_nodes < 64
    state = torch.random.get_rng_state()
    result = profiler.profile(
        sampler,
        {name: nodes for name in ("train", "valid", "test")},
        config={"batch_size": 2, "inference_batch_size": 2},
        seeds=[52],
        batches_per_split=1,
    )
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(split["summary"]["count"] == 1 for split in result.values())


def test_missing_or_malformed_config_fails(tmp_path: Path) -> None:
    """Require archived sampling fields instead of inventing missing defaults."""
    path = tmp_path / "config.json"
    path.write_text('{"dataset_name": "ogbn-products"}')
    with pytest.raises(ValueError, match="batch_size"):
        profiler.sampling_config(path)
    with pytest.raises(FileNotFoundError, match="Existing processed"):
        profiler.load_graph({"dataset_root_dir": str(tmp_path)})
