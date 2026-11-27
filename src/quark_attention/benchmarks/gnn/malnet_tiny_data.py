import dataclasses
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    cast,
)

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.datasets import MalNetTiny  # type: ignore[import-untyped]
from torch_geometric.transforms import AddRandomWalkPE  # type: ignore[import-untyped]
from torch_geometric.utils import degree  # type: ignore[import-untyped]

from quark_attention.utils.gnn_common import (
    require_config_bool,
    require_config_int,
    require_config_str,
    require_optional_config_int,
)
from quark_attention.utils.logs import logger_qa

MalNetPEType = Literal["none", "random_walk"]
_feature_cache_version: str = "malnet_features_v3"


class GraphDataset(Protocol):
    """Minimal graph dataset protocol used by local data helpers."""

    def __len__(self) -> int:
        """Return the number of graphs in the dataset."""
        ...

    def __getitem__(self, index: int) -> Data:
        """
        Return one graph by integer index.

        Args:
            index: Dataset index.

        Returns:
            Graph data object.
        """
        ...


@dataclasses.dataclass(frozen=True)
class MalNetTinyDatasetInfo:
    """Shape metadata needed to build a MalNetTiny graph classifier."""

    num_classes: int
    num_node_features: int
    split_sizes: Dict[str, int]
    split_node_stats: Dict[str, Dict[str, float]]
    split_edge_stats: Dict[str, Dict[str, float]]


@dataclasses.dataclass(frozen=True)
class MalNetTinyFeatureConfig:
    """Feature preprocessing knobs for MalNetTiny."""

    posenc_type: MalNetPEType = "random_walk"
    random_walk_pe_steps: int = 16
    append_posenc_to_x: bool = True

    @classmethod
    def from_experiment_config(cls, experiment_config: Any) -> "MalNetTinyFeatureConfig":
        """
        Build feature preprocessing settings from an explicit experiment config.

        Args:
            experiment_config: Imported experiment config module or object with
                the MalNetTiny feature fields declared explicitly.

        Returns:
            Validated MalNetTiny feature preprocessing settings.

        Raises:
            ValueError: If a required field is missing, has the wrong type, or
                names an unsupported positional encoding.
        """
        raw_posenc_type: str = require_config_str(experiment_config=experiment_config, name="posenc_type")

        if raw_posenc_type not in ("none", "random_walk"):
            raise ValueError("posenc_type must be one of 'none' or 'random_walk'.")

        posenc_type = cast(MalNetPEType, raw_posenc_type)

        return cls(
            posenc_type=posenc_type,
            random_walk_pe_steps=require_config_int(
                experiment_config,
                "random_walk_pe_steps",
            ),
            append_posenc_to_x=require_config_bool(
                experiment_config,
                "append_posenc_to_x",
            ),
        )


class CachedMalNetTinyDataset(Dataset[Data]):
    """
    Thin dataset wrapper that attaches cached node features to MalNetTiny graphs.
    """

    def __init__(
        self,
        base_dataset: Sequence[Data],
        node_features: Sequence[torch.Tensor],
        *,
        name: str,
        num_classes: int,
    ) -> None:
        """
        Initialize a feature-cache view over a base MalNetTiny split.

        Args:
            base_dataset: Raw MalNetTiny graph split.
            node_features: Cached feature tensor for each graph in
                `base_dataset`.
            name: Human-readable split name used in summaries.
            num_classes: Number of classification labels.

        Raises:
            ValueError: If the graph and feature sequences have different
                lengths.
        """
        if len(base_dataset) != len(node_features):
            raise ValueError("base_dataset and node_features must have equal length.")

        self.base_dataset: Sequence[Data] = base_dataset
        self.node_features: List[torch.Tensor] = list(node_features)
        self.name: str = name
        self.num_classes: int = num_classes

        self.num_node_features: int = int(self.node_features[0].shape[-1]) if len(self.node_features) > 0 else 0

    def __len__(self) -> int:
        """
        Returns:
             The number of graphs in the wrapped split.
        """
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> Data:
        """
        Return a cloned graph with cached node features attached.

        Args:
            index: Graph index in the wrapped split.

        Returns:
            Cloned graph data with `x` replaced by cached features.
        """
        data: Data = self.base_dataset[int(index)].clone()
        data.x = self.node_features[int(index)].clone()
        return data


class IndexDataset(Dataset[Data]):
    """Index view over another graph dataset."""

    def __init__(self, dataset: Dataset[Data], indices: Sequence[int]) -> None:
        """
        Create an indexed dataset view without copying graph objects.

        Args:
            dataset: Dataset to index into.
            indices: Source indices exposed by this view.
        """
        self.dataset: Dataset[Data] = dataset
        self.indices: List[int] = list(indices)
        self.name: str = getattr(dataset, "name", dataset.__class__.__name__)
        self.num_classes: Optional[int] = getattr(dataset, "num_classes", None)

        self.num_node_features: Optional[int] = getattr(
            dataset,
            "num_node_features",
            None,
        )

    def __len__(self) -> int:
        """
        Returns:
             The number of selected graph indices.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> Data:
        """
        Return a graph from the indexed source dataset.

        Args:
            index: Position inside this index view.

        Returns:
            Graph data from the source dataset at the corresponding index.
        """
        return self.dataset[self.indices[int(index)]]


def _compact_malnet_tiny_graph(data: Data) -> Data:
    """
    Relabel the released MalNetTiny nodes to contiguous, zero-based indices.

    All declared nodes in the released edge lists occur as endpoints. PyG's
    largest-ID-plus-one count includes gaps, which are not graph nodes.

    Args:
        data: Graph from the PyG MalNetTiny dataset, before feature generation.

    Returns:
        Graph with the same directed edges and label but without unused IDs.
    """
    if data.edge_index.numel() == 0:
        return data

    node_ids: torch.Tensor = torch.unique(data.edge_index, sorted=True)
    if node_ids.numel() == data.num_nodes:
        return data

    return data.subgraph(node_ids)


def engineered_node_features(data: Data) -> torch.Tensor:
    """
    Build robust directed-degree node features and append existing node attributes.

    Args:
        data: Input MalNetTiny graph.

    Returns:
        Node feature tensor with original node attributes, when present,
        followed by directed-degree statistics.

    Raises:
        ValueError: If the graph does not define `num_nodes`.
    """

    if data.num_nodes is None:
        raise ValueError("MalNetTiny graphs must define num_nodes.")

    num_nodes: int = int(data.num_nodes)
    device: torch.device = data.edge_index.device

    in_degree: torch.Tensor
    out_degree: torch.Tensor

    if data.edge_index.numel() == 0:
        in_degree = torch.zeros(num_nodes, device=device, dtype=torch.float)
        out_degree = torch.zeros(num_nodes, device=device, dtype=torch.float)
    else:
        out_degree = degree(
            index=data.edge_index[0],
            num_nodes=num_nodes,
            dtype=torch.float,
        )

        in_degree = degree(
            index=data.edge_index[1],
            num_nodes=num_nodes,
            dtype=torch.float,
        )

    total_degree: torch.Tensor = in_degree + out_degree
    denom: torch.Tensor = torch.clamp(total_degree.max(), min=1.0)
    bias: torch.Tensor = torch.ones(num_nodes, device=device, dtype=torch.float)

    engineered: torch.Tensor = torch.stack(
        [
            bias,
            in_degree,
            out_degree,
            total_degree,
            torch.log1p(in_degree),
            torch.log1p(out_degree),
            torch.log1p(total_degree),
            in_degree / denom,
            out_degree / denom,
            total_degree / denom,
        ],
        dim=-1,
    )

    if getattr(data, "x", None) is None:
        return engineered

    x: torch.Tensor = data.x

    if x.dim() == 1:
        x = x.unsqueeze(-1)

    return torch.cat([x.to(dtype=torch.float), engineered], dim=-1)


def add_configured_positional_encoding(
    data: Data,
    feature_config: MalNetTinyFeatureConfig,
) -> torch.Tensor:
    """
    Return positional encodings for `data` according to `feature_config`.

    Args:
        data: Input MalNetTiny graph.
        feature_config: Feature preprocessing settings.

    Returns:
        Positional encoding tensor with shape `[num_nodes, pe_dim]`, or an empty second dimension when positional
        encodings are disabled.

    Raises:
        ValueError: If `feature_config.posenc_type` is unsupported.
    """

    num_nodes: int = int(data.num_nodes or 0)

    if feature_config.posenc_type == "none" or not feature_config.append_posenc_to_x:
        return torch.empty(num_nodes, 0, dtype=torch.float, device=data.edge_index.device)

    if feature_config.posenc_type == "random_walk":
        transform: AddRandomWalkPE = AddRandomWalkPE(
            walk_length=feature_config.random_walk_pe_steps,
            attr_name="random_walk_pe",
        )

        encoded: Data = transform(data.clone())
        return encoded.random_walk_pe.to(dtype=torch.float)

    raise ValueError(f"Unsupported posenc_type: {feature_config.posenc_type}")


def build_node_features(
    data: Data,
    feature_config: MalNetTinyFeatureConfig,
) -> torch.Tensor:
    """
    Build final MalNetTiny node features for a graph.

    Args:
        data: Input MalNetTiny graph.
        feature_config: Feature preprocessing settings.

    Returns:
        CPU node feature tensor used by cached datasets.
    """

    base_features: torch.Tensor = engineered_node_features(data=data)

    pe: torch.Tensor = add_configured_positional_encoding(data=data, feature_config=feature_config)

    if pe.numel() == 0:
        return base_features.cpu()

    return torch.cat([base_features, pe.to(base_features.device)], dim=-1).cpu()


def _feature_cache_path(
    *,
    dataset_root_dir: Path,
    split: str,
    feature_config: MalNetTinyFeatureConfig,
) -> Path:
    """
    Return the feature-cache path for a split/configuration pair.

    Args:
        dataset_root_dir: Root directory containing the MalNetTiny dataset.
        split: PyG MalNetTiny split name.
        feature_config: Feature preprocessing settings encoded into the cache
            filename.

    Returns:
        Path to the feature-cache tensor list.
    """
    cache_name: str = (
        f"{_feature_cache_version}_{split}_features"
        f"_pe-{feature_config.posenc_type}"
        f"_rw{feature_config.random_walk_pe_steps}"
        f"_append{int(feature_config.append_posenc_to_x)}.pt"
    )

    return dataset_root_dir / "malnet_tiny_feature_cache" / cache_name


def _valid_feature_cache(features: object, *, dataset: Sequence[Data]) -> bool:
    """
    Check whether a loaded feature cache matches the expected split shape.

    Args:
        features: Unknown object loaded from disk.
        dataset: Graphs in the corresponding compacted split.

    Returns:
        `True` when `features` contains one rank-2 tensor per graph, with a
        matching node count and a consistent feature dimension.
    """
    if not isinstance(features, list):
        return False

    if len(features) != len(dataset):
        return False

    if not features:
        return True

    first: object = features[0]

    if not isinstance(first, torch.Tensor) or first.dim() != 2:
        return False

    feature_dim: int = int(first.shape[-1])

    return all(
        isinstance(feature, torch.Tensor)
        and feature.dim() == 2
        and feature.shape[0] == graph.num_nodes
        and int(feature.shape[-1]) == feature_dim
        for feature, graph in zip(features, dataset, strict=True)
    )


def _load_or_build_feature_cache(
    *,
    dataset: Sequence[Data],
    dataset_root_dir: Path,
    split: str,
    feature_config: MalNetTinyFeatureConfig,
) -> List[torch.Tensor]:
    """
    Load cached MalNetTiny node features or build and save them.

    Args:
        dataset: Compacted MalNetTiny split.
        dataset_root_dir: Root directory containing the dataset and cache.
        split: PyG MalNetTiny split name.
        feature_config: Feature preprocessing settings.

    Returns:
        List of CPU feature tensors aligned with `dataset`.
    """
    cache_path: Path = _feature_cache_path(
        dataset_root_dir=dataset_root_dir,
        split=split,
        feature_config=feature_config,
    )

    if cache_path.exists():
        loaded_features: object = torch.load(cache_path, map_location="cpu", weights_only=False)

        if _valid_feature_cache(
            features=loaded_features,
            dataset=dataset,
        ):
            logger_qa.info("Loaded MalNetTiny feature cache: %s", cache_path)
            return cast(List[torch.Tensor], loaded_features)

        logger_qa.warning("Ignoring invalid MalNetTiny feature cache: %s", cache_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    logger_qa.info(
        "Building MalNetTiny feature cache for %s split with posenc_type=%s.",
        split,
        feature_config.posenc_type,
    )

    features: List[torch.Tensor] = [build_node_features(dataset[i], feature_config) for i in range(len(dataset))]

    tmp_path: Path = cache_path.with_suffix(".tmp")
    torch.save(features, tmp_path)
    tmp_path.replace(cache_path)
    logger_qa.info("Saved MalNetTiny feature cache: %s", cache_path)
    return features


def _filter_indices(
    dataset: GraphDataset,
    *,
    max_graphs: Optional[int],
    min_nodes_per_graph: Optional[int],
    max_nodes_per_graph: Optional[int],
) -> List[int]:
    """
    Select graph indices that satisfy explicit size/count filters.

    Args:
        dataset: Dataset whose graph sizes should be inspected.
        max_graphs: Optional cap on selected graph count.
        min_nodes_per_graph: Optional minimum node count.
        max_nodes_per_graph: Optional maximum node count.

    Returns:
        Source indices retained by the filters, preserving input order.
    """
    indices: List[int] = []
    index: int

    for index in range(len(dataset)):
        num_nodes: int = int(dataset[index].num_nodes or 0)

        if min_nodes_per_graph is not None and num_nodes < min_nodes_per_graph:
            continue

        if max_nodes_per_graph is not None and num_nodes > max_nodes_per_graph:
            continue

        indices.append(index)

        if max_graphs is not None and len(indices) >= max_graphs:
            break

    return indices


def _summary_stats(values: Sequence[int]) -> Dict[str, float]:
    """
    Compute simple summary statistics for integer graph properties.

    Args:
        values: Integer values to summarize.

    Returns:
        Dictionary containing `mean` and `max`, with zeros for empty inputs.
    """
    tensor: torch.Tensor = torch.tensor(list(values), dtype=torch.float)

    if tensor.numel() == 0:
        return {"mean": 0.0, "max": 0.0}

    return {
        "mean": float(tensor.mean().item()),
        "max": float(tensor.max().item()),
    }


def _iter_graphs(dataset: GraphDataset) -> Iterator[Data]:
    """
    Yield graphs from a PyTorch dataset by index.

    Args:
        dataset: Graph dataset to iterate.

    Yields:
        Graph data objects in dataset order.
    """
    index: int

    for index in range(len(dataset)):
        yield dataset[index]


def summarize_graph_dataset(
    dataset: GraphDataset,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Return node and edge summary statistics for a graph dataset.

    Args:
        dataset: Graph dataset to summarize.

    Returns:
        Tuple `(node_stats, edge_stats)`, where each dictionary contains `mean` and `max`.
    """

    node_counts: List[int] = []
    edge_counts: List[int] = []

    for data in _iter_graphs(dataset=dataset):
        node_counts.append(int(data.num_nodes or 0))
        edge_counts.append(int(data.edge_index.shape[1]))

    return _summary_stats(node_counts), _summary_stats(edge_counts)


def load_malnet_tiny_datasets(
    experiment_config: Any,
) -> Tuple[Dict[str, Dataset[Data]], MalNetTinyDatasetInfo]:
    """
    Load official MalNetTiny splits, compact node IDs, and attach cached features.

    Args:
        experiment_config: Imported experiment config module or object with
            dataset root, feature preprocessing, and graph filtering fields.

    Returns:
        Tuple of split datasets and metadata needed to construct the benchmark
        model.
    """

    dataset_root_dir: Path = Path(experiment_config.dataset_root_dir)

    feature_config: MalNetTinyFeatureConfig = MalNetTinyFeatureConfig.from_experiment_config(
        experiment_config=experiment_config
    )

    max_graphs: Optional[int] = require_optional_config_int(experiment_config=experiment_config, name="max_graphs")

    min_nodes_per_graph: Optional[int] = require_optional_config_int(
        experiment_config=experiment_config,
        name="min_nodes_per_graph",
    )

    max_nodes_per_graph: Optional[int] = require_optional_config_int(
        experiment_config=experiment_config,
        name="max_nodes_per_graph",
    )

    split_names: Dict[str, str] = {"train": "train", "valid": "val", "test": "test"}
    datasets: Dict[str, Dataset[Data]] = {}
    split_sizes: Dict[str, int] = {}
    split_node_stats: Dict[str, Dict[str, float]] = {}
    split_edge_stats: Dict[str, Dict[str, float]] = {}

    for output_split, malnet_split in split_names.items():
        raw_dataset: Any = MalNetTiny(
            root=dataset_root_dir.as_posix(),
            split=malnet_split,
        )

        compact_graphs: List[Data] = [_compact_malnet_tiny_graph(raw_dataset[i]) for i in range(len(raw_dataset))]

        features: List[torch.Tensor] = _load_or_build_feature_cache(
            dataset=compact_graphs,
            dataset_root_dir=dataset_root_dir,
            split=malnet_split,
            feature_config=feature_config,
        )

        dataset: CachedMalNetTinyDataset = CachedMalNetTinyDataset(
            base_dataset=compact_graphs,
            node_features=features,
            name=f"MalNetTiny-{malnet_split}",
            num_classes=int(raw_dataset.num_classes),
        )

        selected_indices: List[int] = _filter_indices(
            dataset=dataset,
            max_graphs=max_graphs,
            min_nodes_per_graph=min_nodes_per_graph,
            max_nodes_per_graph=max_nodes_per_graph,
        )

        if len(selected_indices) != len(dataset):
            logger_qa.info(
                "Filtered %s split from %d to %d graphs.",
                output_split,
                len(dataset),
                len(selected_indices),
            )

        filtered_dataset: IndexDataset = IndexDataset(dataset=dataset, indices=selected_indices)

        node_stats: Dict[str, float]
        edge_stats: Dict[str, float]
        node_stats, edge_stats = summarize_graph_dataset(dataset=filtered_dataset)
        split_node_stats[output_split] = node_stats
        split_edge_stats[output_split] = edge_stats
        split_sizes[output_split] = len(filtered_dataset)
        datasets[output_split] = filtered_dataset

    first_dataset: Dataset[Data] = datasets["train"]

    info: MalNetTinyDatasetInfo = MalNetTinyDatasetInfo(
        num_classes=int(getattr(first_dataset, "num_classes", 5) or 5),
        num_node_features=int(getattr(first_dataset, "num_node_features", 0) or 0),
        split_sizes=split_sizes,
        split_node_stats=split_node_stats,
        split_edge_stats=split_edge_stats,
    )

    return datasets, info
