"""Load released City-Networks graphs and validate their fixed transductive splits."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import CityNetwork
from torch_geometric.transforms import AddRandomWalkPE
from torch_geometric.utils import is_undirected

from quark_attention.context.context import dataset_local_root_dir

CITY_SIZES = {
    "paris": (114_127, 365_022),
    "shanghai": (183_917, 524_184),
    "la": (240_587, 683_046),
    "london": (568_795, 1_513_004),
}
FEATURES = 37
CLASSES = 10
DATASET_VERSION = "1.0"
RANDOM_WALK_STEPS = 16
SMOKE_SPLIT_SEED = 2026


@dataclass(frozen=True)
class CityGraph:
    """Validated CPU tensors in release node order."""

    features: torch.Tensor
    edges: torch.Tensor
    labels: torch.Tensor
    masks: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    split_source: str
    split_seed: int | None = None
    split_names: ClassVar[tuple[str, str, str]] = ("train", "val", "test")

    @property
    def split_sha256(self) -> str:
        """Return SHA-256 of train, validation and test masks in node order."""
        return sha256(torch.stack(self.masks).numpy().tobytes()).hexdigest()

    @property
    def split_counts(self) -> dict[str, int]:
        """Return the number of supervised nodes in each mask."""
        return dict(zip(self.split_names, (int(mask.sum()) for mask in self.masks), strict=True))


def city_networks_root() -> Path:
    """Return the augmented-feature cache under the configured data directory."""
    return dataset_local_root_dir(dataset_name="city-networks", dataset_version=DATASET_VERSION, derived=False) / (
        "augmented"
    )


def validate_city_graph(data: Data, *, release_size: tuple[int, int] | None = None) -> None:
    """Check full feature, label, adjacency and split tensors before training.

    Args:
        data: One CPU PyG graph with the released field names.
        release_size: Expected (nodes, directed edges) for a real city.

    Raises:
        ValueError: If dimensions, indices, numeric values or split masks are invalid.
    """
    x, edges, labels = data.x, data.edge_index, data.y
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != FEATURES or x.dtype != torch.float32:
        raise ValueError("Expected float32 node features with shape [nodes, 37].")
    if x.shape[0] == 0 or not torch.isfinite(x).all().item():
        raise ValueError("City-Networks features must be nonempty and finite.")
    nodes = x.shape[0]
    if (
        not isinstance(edges, torch.Tensor)
        or edges.ndim != 2
        or edges.shape[0] != 2
        or edges.shape[1] == 0
        or edges.dtype != torch.long
    ):
        raise ValueError("Expected nonempty int64 edge indices with shape [2, directed_edges].")
    if edges.min().item() < 0 or edges.max().item() >= nodes:
        raise ValueError("City-Networks edge endpoint outside the node range.")
    if release_size is not None and release_size != (nodes, edges.shape[1]):
        raise ValueError(f"Unexpected City-Networks dimensions {(nodes, edges.shape[1])}; expected {release_size}.")
    if not isinstance(labels, torch.Tensor) or labels.shape != (nodes,) or labels.dtype != torch.long:
        raise ValueError("Expected int64 node labels with shape [nodes].")
    if labels.min().item() < 0 or labels.max().item() >= CLASSES:
        raise ValueError("Expected class IDs from 0 to 9.")

    masks = (getattr(data, "train_mask", None), getattr(data, "val_mask", None), getattr(data, "test_mask", None))
    checked_masks: list[torch.Tensor] = []
    for mask in masks:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != (nodes,):
            raise ValueError("Expected released boolean train, val and test masks with shape [nodes].")
        if not mask.any().item():
            raise ValueError("Every City-Networks split must be nonempty.")
        checked_masks.append(mask)
    if not (torch.stack(checked_masks).sum(0) == 1).all().item():
        raise ValueError("City-Networks splits must be mutually exclusive and exhaustive.")
    if release_size is not None:
        tenth = nodes // 10
        if [int(mask.sum()) for mask in checked_masks] != [tenth, tenth, nodes - 2 * tenth]:
            raise ValueError("Released City-Networks masks must follow the 10/10/80 protocol.")
        if not is_undirected(edges, num_nodes=nodes):
            raise ValueError("Released City-Networks road edges must include both directions.")


def load_city_network(*, city: str, root: Path | None = None) -> CityGraph:
    """Load the official augmented graph and its published masks.

    Args:
        city: PyG city identifier, using 'la' for Los Angeles.
        root: Optional cache root, primarily for tests and offline mirrors.

    Returns:
        Validated graph in the original release order.

    Raises:
        ValueError: If the city or released graph fields are invalid.
    """
    if city not in CITY_SIZES:
        raise ValueError(f"Unsupported City-Networks city {city!r}. Choose from {', '.join(CITY_SIZES)}.")
    dataset_root = root if root is not None else city_networks_root()
    data = CityNetwork(root=str(dataset_root), name=city, augmented=True)[0]
    validate_city_graph(data, release_size=CITY_SIZES[city])
    return CityGraph(data.x, data.edge_index, data.y, (data.train_mask, data.val_mask, data.test_mask), "released")


def random_walk_cache_dir() -> Path:
    """Return the cache directory for unweighted City-Networks return probabilities."""
    return dataset_local_root_dir(dataset_name="city-networks", dataset_version=DATASET_VERSION, derived=True) / (
        "random-walk-pe"
    )


def append_random_walk_encoding(graph: CityGraph, *, cache_dir: Path | None = None) -> CityGraph:
    """Append the exact return probability at each of 16 walk lengths.

    Args:
        graph: Full CPU graph with the original [nodes, 37] input features.
        cache_dir: Optional cache for encodings keyed by graph adjacency and node count.

    Returns:
        Graph with [nodes, 53] features in the original node order and the same splits.

    Raises:
        ValueError: If the feature or encoding tensors are invalid.
    """
    nodes, features = graph.features.shape
    if features != FEATURES:
        raise ValueError("Random-walk encoding requires the original 37 City-Networks features.")
    cache_path: Path | None = None
    if cache_dir is not None:
        edge_key = sha256(graph.edges.contiguous().numpy().tobytes()).hexdigest()
        cache_path = cache_dir / f"v1-{nodes}-walk{RANDOM_WALK_STEPS}-{edge_key}.pt"

    cached = cache_path is not None and cache_path.is_file()
    if cache_path is not None and cached:
        encoding = torch.load(cache_path, map_location="cpu", weights_only=True)
    else:
        walk = AddRandomWalkPE(walk_length=RANDOM_WALK_STEPS, attr_name="random_walk_pe")
        encoding = walk(Data(edge_index=graph.edges, num_nodes=nodes)).random_walk_pe
    if (
        not isinstance(encoding, torch.Tensor)
        or encoding.shape != (nodes, RANDOM_WALK_STEPS)
        or encoding.dtype != torch.float32
        or not torch.isfinite(encoding).all().item()
    ):
        raise ValueError("Expected finite float32 City-Networks random-walk return probabilities.")
    if cache_path is not None and not cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_path.parent) as temporary_dir:
            staged_path = Path(temporary_dir) / cache_path.name
            torch.save(encoding, staged_path)
            staged_path.replace(cache_path)
    return replace(graph, features=torch.cat((graph.features, encoding), dim=1))


def synthetic_city_graph(*, nodes: int = 67, split_seed: int = SMOKE_SPLIT_SEED) -> CityGraph:
    """Build a small two-way ring for tests without downloading a city.

    Args:
        nodes: Number of nodes, with at least ten for nonempty 10/10/80 splits.
        split_seed: Local CPU permutation seed, independent of training RNG.

    Returns:
        A deterministic synthetic graph and three disjoint masks.

    Raises:
        ValueError: If there are fewer than ten nodes.
    """
    if nodes < CLASSES:
        raise ValueError("The synthetic City-Networks graph requires at least ten nodes.")
    indices = torch.arange(nodes)
    neighbor = (indices + 1) % nodes
    generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(nodes, generator=generator)
    size = nodes // 10
    shuffled_parts = (permutation[:size], permutation[size : 2 * size], permutation[2 * size :])
    train, val, test = (torch.zeros(nodes, dtype=torch.bool).scatter_(0, part, True) for part in shuffled_parts)
    data = Data(
        x=torch.randn(nodes, FEATURES, generator=torch.Generator().manual_seed(0)),
        edge_index=torch.stack((torch.cat((indices, neighbor)), torch.cat((neighbor, indices)))),
        y=indices % CLASSES,
        train_mask=train,
        val_mask=val,
        test_mask=test,
    )
    validate_city_graph(data)
    return CityGraph(data.x, data.edge_index, data.y, (train, val, test), "synthetic", split_seed)
