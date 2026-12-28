"""Validate released City-Networks tensor contracts without downloading data."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from pytest_mock import MockerFixture
from torch_geometric.data import Data

from quark_attention.benchmarks.gnn import city_networks_data as city_data


def _data_from_fixture() -> Data:
    """Convert the synthetic release-shaped tensors into an independent PyG record."""
    graph = city_data.synthetic_city_graph()
    train, val, test = graph.masks
    return Data(
        x=graph.features.clone(),
        edge_index=graph.edges.clone(),
        y=graph.labels.clone(),
        train_mask=train.clone(),
        val_mask=val.clone(),
        test_mask=test.clone(),
    )


def test_graph_fingerprints_cover_inputs_separately_from_split() -> None:
    """Detect changes to features, edge order, or labels with a fixed split."""
    graph = city_data.synthetic_city_graph()
    assert city_data.synthetic_city_graph().graph_sha256 == graph.graph_sha256
    for field, change in (
        ("features", replace(graph, features=graph.features + 1)),
        ("edges", replace(graph, edges=graph.edges.flip(1))),
        ("labels", replace(graph, labels=(graph.labels + 1) % city_data.CLASSES)),
    ):
        assert change.split_sha256 == graph.split_sha256
        assert {key for key, digest in change.graph_sha256.items() if digest != graph.graph_sha256[key]} == {field}


@pytest.mark.parametrize("city", tuple(city_data.CITY_SIZES))
def test_loads_released_masks(
    city: str, tmp_path: Path, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use PyG's augmented features and supplied masks for every supported city."""
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path))
    data = _data_from_fixture()
    mocker.patch.dict(city_data.CITY_SIZES, {city: (data.num_nodes, data.num_edges)})
    loader = mocker.patch.object(city_data, "CityNetwork", return_value=[data])

    graph = city_data.load_city_network(city=city)
    loader.assert_called_once_with(
        root=str(tmp_path / "datasets/raw/city-networks/1.0/augmented"), name=city, augmented=True
    )
    assert graph.split_source == "released"
    assert graph.split_seed is None
    assert torch.equal(graph.masks[0], data.train_mask)
    assert graph.split_counts == {"train": 6, "val": 6, "test": 55}


def test_invalid_city_does_not_construct_dataset(mocker: MockerFixture) -> None:
    """Reject unrecognized city names at the loading boundary."""
    loader = mocker.patch.object(city_data, "CityNetwork")
    with pytest.raises(ValueError, match="Unsupported"):
        city_data.load_city_network(city="rome")
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    (
        ("x", torch.zeros(67, 36), "feature"),
        ("x", torch.full((67, 37), float("nan")), "finite"),
        ("edge_index", torch.tensor([[0], [67]]), "endpoint"),
        ("edge_index", torch.zeros(2, 1), "edge indices"),
        ("y", torch.full((67,), 10), "class IDs"),
        ("y", torch.zeros(67, 1, dtype=torch.long), "node labels"),
        ("train_mask", None, "boolean"),
        ("val_mask", torch.ones(67, dtype=torch.bool), "mutually exclusive"),
    ),
)
def test_invalid_graph_fields(field: str, replacement: torch.Tensor | None, error: str) -> None:
    """Reject malformed release tensors before any model consumes them."""
    data = _data_from_fixture()
    setattr(data, field, replacement)
    with pytest.raises(ValueError, match=error):
        city_data.validate_city_graph(data)


def test_release_checks_bidirectional_edges() -> None:
    """Detect a graph where released reverse road edges are absent."""
    data = _data_from_fixture()
    data.edge_index = data.edge_index[:, :67]
    with pytest.raises(ValueError, match="both directions"):
        city_data.validate_city_graph(data, release_size=(67, 67))


def test_synthetic_split_is_deterministic_and_independent_of_training_rng() -> None:
    """Generate exhaustive disjoint masks with a dedicated seed."""
    first = city_data.synthetic_city_graph(split_seed=17)
    torch.rand(10)
    second = city_data.synthetic_city_graph(split_seed=17)
    different = city_data.synthetic_city_graph(split_seed=18)
    assert first.split_sha256 == second.split_sha256
    assert first.split_sha256 != different.split_sha256
    assert first.split_counts == {"train": 6, "val": 6, "test": 55}
    assert torch.equal(torch.stack(first.masks).sum(0), torch.ones(67, dtype=torch.long))
    assert torch.equal(first.features, different.features)
