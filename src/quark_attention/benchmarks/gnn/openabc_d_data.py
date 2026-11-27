import dataclasses
import hashlib
import io
import pickle
import re
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.transforms import AddRandomWalkPE  # type: ignore[import-untyped]
from torch_geometric.utils import degree  # type: ignore[import-untyped]

from quark_attention.models.torch_modules.pe import RobustAddLaplacianEigenvectorPE
from quark_attention.utils.gnn_common import (
    require_config_int,
    require_config_str,
    require_config_str_sequence,
    require_optional_config_int,
)
from quark_attention.utils.logs import logger_qa

OpenABCDPEType = Literal["none", "topological", "random_walk", "laplacian"]


_cache_version: str = "ml_ready_v4"
_openabc_d_extracted_dir_name: str = "OPENABC2_DATASET"
_openabc_d_node_type_num_classes: int = 3
_graph_size_cache_name: str = f"openabc_d_graph_sizes_{_cache_version}.pt"

_openabc_d_unused_graph_metadata_keys: FrozenSet[str] = frozenset({"node_id", "desName", "design_name_index"})


@dataclasses.dataclass(frozen=True)
class OpenABCDFeatureConfig:
    """Feature preprocessing knobs for the OpenABC-D ML-ready subset."""

    posenc_type: OpenABCDPEType = "topological"
    random_walk_pe_steps: int = 16
    laplacian_pe_dim: int = 16
    laplacian_pe_max_nodes: int = 5_000

    @classmethod
    def from_experiment_config(cls, experiment_config: Any) -> "OpenABCDFeatureConfig":
        """
        Build feature preprocessing settings from an explicit experiment config.

        Args:
            experiment_config: Imported experiment config module or object with
                OpenABC-D feature fields declared explicitly.

        Returns:
            Validated OpenABC-D feature preprocessing settings.

        Raises:
            ValueError: If a required field is missing, has the wrong type, or
                names an unsupported positional encoding.
        """
        raw_posenc_type: str = require_config_str(
            experiment_config=experiment_config,
            name="posenc_type",
        )

        if raw_posenc_type not in (
            "none",
            "topological",
            "random_walk",
            "laplacian",
        ):
            raise ValueError("posenc_type must be one of 'none', 'topological', 'random_walk', or 'laplacian'.")

        posenc_type = cast(OpenABCDPEType, raw_posenc_type)

        return cls(
            posenc_type=posenc_type,
            random_walk_pe_steps=require_config_int(
                experiment_config=experiment_config,
                name="random_walk_pe_steps",
            ),
            laplacian_pe_dim=require_config_int(
                experiment_config=experiment_config,
                name="laplacian_pe_dim",
            ),
            laplacian_pe_max_nodes=require_config_int(
                experiment_config=experiment_config,
                name="laplacian_pe_max_nodes",
            ),
        )


@dataclasses.dataclass(frozen=True)
class OpenABCDGraphRecord:
    """One ML-ready OpenABC-D QoR example."""

    graph_path: Path
    graph_key: str
    design_name: str
    recipe_id: str
    step_id: str
    target: torch.Tensor
    graph_num_nodes: Optional[int] = None
    graph_num_edges: Optional[int] = None
    graph_raw_node_feature_dim: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class OpenABCDTargetNormalizer:
    """Train-split target normalization state."""

    mean: torch.Tensor
    std: torch.Tensor
    target_names: Tuple[str, ...]

    def normalize(self, target: torch.Tensor) -> torch.Tensor:
        """
        Normalize raw target values.

        Args:
            target: Raw target tensor with trailing dimension matching
                `target_names`.

        Returns:
            Target tensor standardized by the train-split mean and standard deviation.
        """
        return (target.to(dtype=torch.float) - self.mean) / self.std


@dataclasses.dataclass(frozen=True)
class OpenABCDDatasetInfo:
    """Shape/statistics metadata needed to build and evaluate OpenABC-D models."""

    num_node_features: int
    recipe_feature_dim: int
    target_names: Tuple[str, ...]
    target_mean: torch.Tensor
    target_std: torch.Tensor
    split_sizes: Dict[str, int]
    split_node_stats: Dict[str, Dict[str, float]]
    split_edge_stats: Dict[str, Dict[str, float]]
    graph_count_before_filtering: int
    graph_count_after_filtering: int


class OpenABCDDataset(Dataset[Data]):
    """Lazy OpenABC-D dataset that attaches normalized targets and recipe vectors."""

    def __init__(
        self,
        *,
        records: Sequence[OpenABCDGraphRecord],
        dataset_root_dir: Path,
        feature_config: OpenABCDFeatureConfig,
        target_normalizer: OpenABCDTargetNormalizer,
        raw_node_feature_dim: int,
    ) -> None:
        """
        Initialize a lazy OpenABC-D graph dataset.

        Args:
            records: Graph records exposed by this split.
            dataset_root_dir: Resolved OpenABC-D root directory.
            feature_config: Node feature preprocessing settings.
            target_normalizer: Train-split normalization state.
            raw_node_feature_dim: Maximum raw node feature width to preserve across processed graph caches.
        """
        self.records: List[OpenABCDGraphRecord] = list(records)
        self.dataset_root_dir: Path = dataset_root_dir
        self.feature_config: OpenABCDFeatureConfig = feature_config
        self.target_normalizer: OpenABCDTargetNormalizer = target_normalizer
        self.raw_node_feature_dim: int = raw_node_feature_dim
        self.name: str = "OpenABC-D-ML-ready"
        self.num_node_features: int = self._infer_num_node_features()
        self.recipe_feature_dim: int = self._infer_recipe_feature_dim()

    def __len__(self) -> int:
        """
        Returns:
             The number of records in this split.
        """
        return len(self.records)

    @property
    def graph_num_nodes(self) -> List[int]:
        """
        Returns:
             Cached node counts for dynamic batching.
        """
        return [int(record.graph_num_nodes or 0) for record in self.records]

    def __getitem__(self, index: int) -> Data:
        """
        Load one processed graph with normalized targets and recipe features.

        Args:
            index: Split-local graph index.

        Returns:
            Processed graph data with `x`, `y`, `raw_y`, and `recipe_features`.
        """
        record: OpenABCDGraphRecord = self.records[int(index)]

        data: Data = _load_or_build_processed_graph(
            record=record,
            dataset_root_dir=self.dataset_root_dir,
            feature_config=self.feature_config,
            raw_node_feature_dim=self.raw_node_feature_dim,
        )

        data = data.clone()
        data.y = self.target_normalizer.normalize(record.target).view(1, -1)
        data.raw_y = record.target.view(1, -1)

        data.recipe_features = _recipe_features_from_data(
            data=data,
            graph_path=record.graph_path,
        ).view(1, -1)

        return data

    def processed_cache_completion(self) -> Tuple[int, int]:
        """
        Count processed graph cache files already present for this split.

        Returns:
            Tuple `(existing_count, total_count)` for this dataset split and
            feature preprocessing configuration.
        """
        existing_count: int = 0

        for record in self.records:
            cache_path: Path = _processed_cache_path(
                record=record,
                dataset_root_dir=self.dataset_root_dir,
                feature_config=self.feature_config,
                raw_node_feature_dim=self.raw_node_feature_dim,
            )

            if cache_path.exists():
                existing_count += 1

        return existing_count, len(self.records)

    def _infer_num_node_features(self) -> int:
        """
        Infer processed node feature width from the first record.

        Returns:
            Processed node feature dimension, or zero for an empty split.
        """
        if len(self.records) == 0:
            return 0

        data: Data = _load_or_build_processed_graph(
            record=self.records[0],
            dataset_root_dir=self.dataset_root_dir,
            feature_config=self.feature_config,
            raw_node_feature_dim=self.raw_node_feature_dim,
        )

        if data.x is None:
            return 0

        return int(data.x.shape[-1])

    def _infer_recipe_feature_dim(self) -> int:
        """
        Infer synthesis recipe vector width from the first record.

        Returns:
            Recipe feature dimension, or zero for an empty split.
        """
        if len(self.records) == 0:
            return 0

        data: Data = _load_or_build_processed_graph(
            record=self.records[0],
            dataset_root_dir=self.dataset_root_dir,
            feature_config=self.feature_config,
            raw_node_feature_dim=self.raw_node_feature_dim,
        )

        return int(
            _recipe_features_from_data(
                data=data,
                graph_path=self.records[0].graph_path,
            ).numel()
        )


def parse_openabc_graph_id(path_or_name: Union[Path, str]) -> Tuple[str, str, str]:
    """
    Parse OpenABC's common `designIP_synthesisID_stepID` identifier.
    """

    name: str = Path(str(path_or_name)).name
    suffix: str

    for suffix in (".pt.zip", ".pth.zip", ".pt", ".pth", ".zip"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    stem: str = name
    stem = re.sub(r"_step(\d+)$", r"_\1", stem)
    stem = re.sub(r"_syn(\d+)_", r"_\1_", stem)
    parts: List[str] = stem.split("_")

    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return "_".join(parts[:-2]), parts[-2], parts[-1]

    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1]), "unknown", parts[-1]

    return stem, "unknown", "unknown"


def _normalise_column_name(name: str) -> str:
    """
    Normalize metadata column names for alias matching.

    Args:
        name: Raw metadata column name.

    Returns:
        Lowercase snake-like column identifier containing only alphanumerics and underscores.
    """
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _target_column_aliases(target_name: str) -> Tuple[str, ...]:
    """
    Return accepted metadata aliases for a configured target.

    Args:
        target_name: Target name requested by the experiment config.

    Returns:
        Tuple of normalized metadata column aliases.
    """
    normalized: str = _normalise_column_name(name=target_name)

    if normalized == "node_count":
        return (
            "node_count",
            "nodes",
            "num_nodes",
            "aig_nodes",
            "final_node_count",
            "final_nodes",
            "final_aig_nodes",
        )

    if normalized == "delay":
        return (
            "delay",
            "area_delay_delay",
            "mapped_delay",
            "final_delay",
            "longest_path",
            "depth",
            "level",
        )

    return (normalized,)


def _extract_id_columns(
    row: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Extract design, recipe, and step identifiers from a metadata row.

    Args:
        row: Metadata row keyed by original column names.

    Returns:
        Tuple `(design, recipe, step)`, with missing fields represented by
        `None`.
    """
    normalized_to_key: Dict[str, str] = {_normalise_column_name(name=key): key for key in row}

    def pick(aliases: Iterable[str]) -> Optional[str]:
        """
        Pick the first non-null value for a set of normalized aliases.

        Args:
            aliases: Normalized column aliases to try in order.

        Returns:
            Stringified column value, or `None` if no alias is present.
        """
        for alias in aliases:
            column: Optional[str] = normalized_to_key.get(alias)

            if column is not None and pd.notna(row[column]):
                return str(row[column])

        return None

    design: Optional[str] = pick(aliases=("design", "design_name", "ip", "benchmark", "circuit"))
    recipe: Optional[str] = pick(aliases=("recipe", "recipe_id", "synthesis_id", "synth_id", "syn_id"))
    step: Optional[str] = pick(aliases=("step", "step_id", "iteration"))
    name: Optional[str] = pick(aliases=("name", "id", "file", "filename", "path", "graph_path", "pt_path"))

    if name is not None and (design is None or recipe is None or step is None):
        parsed_design: str
        parsed_recipe: str
        parsed_step: str

        parsed_design, parsed_recipe, parsed_step = parse_openabc_graph_id(path_or_name=name)

        if design is None:
            design = parsed_design

        if recipe is None:
            recipe = parsed_recipe

        if step is None:
            step = parsed_step

    return design, recipe, step


def _row_keys(row: Dict[str, Any]) -> Set[str]:
    """
    Generate lookup keys for a metadata row.

    Args:
        row: Metadata row keyed by original column names.

    Returns:
        Candidate graph/design/recipe keys that may identify this row.
    """
    design: Optional[str]
    recipe: Optional[str]
    step: Optional[str]
    design, recipe, step = _extract_id_columns(row=row)
    keys: Set[str] = set()

    if design is not None:
        keys.add(str(design))

    if design is not None and recipe is not None:
        keys.add(f"{design}_{recipe}")

    if design is not None and recipe is not None and step is not None:
        keys.add(f"{design}_{recipe}_{step}")

    for key, value in row.items():
        normalized: str = _normalise_column_name(name=key)

        if normalized in {
            "name",
            "id",
            "file",
            "filename",
            "path",
            "graph_path",
            "pt_path",
        }:
            path: Path = Path(str(value))
            keys.add(path.stem)
            design, recipe, step = parse_openabc_graph_id(path_or_name=path)
            keys.add(f"{design}_{recipe}")
            keys.add(f"{design}_{recipe}_{step}")

    return keys


def _row_target_value(row: Dict[str, Any], target_name: str) -> Optional[float]:
    """
    Extract one target value from a metadata row.

    Args:
        row: Metadata row keyed by original column names.
        target_name: Configured target name.

    Returns:
        Floating-point target value, or `None` if no alias is present.
    """
    normalized_to_key: Dict[str, str] = {_normalise_column_name(name=key): key for key in row}

    alias: str

    for alias in _target_column_aliases(target_name=target_name):
        column: Optional[str] = normalized_to_key.get(alias)

        if column is not None and pd.notna(row.get(column)):
            return float(row[column])

    return None


def _is_openabc_statistics_array(value: Any) -> bool:
    """
    Check for the public OpenABC-D statistics pickle list layout.

    Args:
        value: Candidate per-design statistics object.

    Returns:
        `True` when the object looks like `[node_count, edge_count, level, area, delay]` with aligned non-empty lists.
    """
    if not isinstance(value, list) or len(value) < 5:
        return False

    if not all(isinstance(item, list) for item in value[:5]):
        return False

    lengths: List[int] = [len(item) for item in value[:5]]
    return bool(lengths[0]) and len(set(lengths)) == 1


def _openabc_statistics_rows_from_arrays(obj: Any) -> List[Dict[str, Any]]:
    """
    Convert the public ML-ready `synthesisStatistics.pickle` shape to rows.

    Args:
        obj: Candidate object loaded from `synthesisStatistics.pickle`. The supported public subset shape is a
            dictionary mapping each design name to `[node_count, edge_count, level/depth, area, delay]`, where
            each inner list is indexed by synthesis recipe ID.

    Returns:
        Flat metadata rows keyed by design and recipe identifiers. Returns an
        empty list when `obj` does not match the expected dictionary layout.
    """

    if not isinstance(obj, dict):
        return []

    rows: List[Dict[str, Any]] = []

    for design_name, values in obj.items():
        if not _is_openabc_statistics_array(value=values):
            continue

        node_counts, edge_counts, levels, areas, delays = values[:5]

        for recipe_index in range(len(node_counts)):
            rows.append(
                {
                    "name": f"{design_name}_{recipe_index}",
                    "design": str(design_name),
                    "recipe_id": str(recipe_index),
                    "node_count": node_counts[recipe_index],
                    "num_nodes": node_counts[recipe_index],
                    "edge_count": edge_counts[recipe_index],
                    "num_edges": edge_counts[recipe_index],
                    "level": levels[recipe_index],
                    "depth": levels[recipe_index],
                    "area": areas[recipe_index],
                    "delay": delays[recipe_index],
                }
            )

    return rows


def _load_pickle(path: Path) -> Any:
    """
    Load a Python pickle file.

    Args:
        path: Pickle path.

    Returns:
        Deserialized pickle object.
    """
    with path.open("rb") as handle:
        return pickle.load(handle)


def _metadata_rows_by_key(dataset_root_dir: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load OpenABC-D synthesis statistics indexed by candidate graph keys.

    Args:
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Dictionary mapping graph/design/recipe lookup keys to metadata rows.

    Raises:
        FileNotFoundError: If `synthesisStatistics.pickle` is absent.
        ValueError: If the statistics pickle has an unsupported shape.
    """
    rows_by_key: Dict[str, Dict[str, Any]] = {}
    stats_pickle: Path = dataset_root_dir / "synthesisStatistics.pickle"

    if not stats_pickle.exists():
        raise FileNotFoundError(f"OpenABC-D ML-ready benchmark requires {stats_pickle}.")

    stats_object: Any = _load_pickle(path=stats_pickle)

    statistics_rows: List[Dict[str, Any]] = _openabc_statistics_rows_from_arrays(obj=stats_object)

    if len(statistics_rows) == 0:
        raise ValueError(
            "OpenABC-D ML-ready synthesisStatistics.pickle must have shape "
            "design -> [node_count, edge_count, level, area, delay]."
        )

    row: Dict[str, Any]

    for row in statistics_rows:
        key: str

        for key in _row_keys(row=row):
            rows_by_key[key] = row

    return rows_by_key


def _resolve_dataset_root_dir(dataset_root_dir: Path) -> Path:
    """
    Resolve either the archive parent directory or extracted dataset root.

    Args:
        dataset_root_dir: Configured OpenABC-D root path.

    Returns:
        Path to the extracted `OPENABC2_DATASET` directory.

    Raises:
        FileNotFoundError: If the extracted directory cannot be found.
    """
    if dataset_root_dir.name == _openabc_d_extracted_dir_name:
        return dataset_root_dir

    extracted_root: Path = dataset_root_dir / _openabc_d_extracted_dir_name

    if extracted_root.exists():
        return extracted_root

    raise FileNotFoundError(
        "OpenABC-D ML-ready benchmark expects an extracted "
        f"{_openabc_d_extracted_dir_name} directory under {dataset_root_dir}."
    )


def _candidate_graph_paths(dataset_root_dir: Path) -> List[Path]:
    """
    Return candidate nested graph archives from the processed directory.

    Args:
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Sorted `.pt.zip` graph archive paths.

    Raises:
        FileNotFoundError: If the processed directory or graph archives are
            missing.
    """
    processed_dir: Path = dataset_root_dir / "processed"

    if not processed_dir.exists():
        raise FileNotFoundError(f"OpenABC-D ML-ready benchmark expects graph archives under {processed_dir}.")

    candidates: List[Path] = sorted(processed_dir.glob("*.pt.zip"))

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"OpenABC-D ML-ready benchmark expects nested PyTorch graph archives matching {processed_dir}/*.pt.zip."
        )

    return candidates


def _legacy_data_to_current_data(data: Data) -> Data:
    """
    Convert older PyG `Data` serialization layout to current `Data`.

    Args:
        data: Graph data loaded from disk.

    Returns:
        Current PyG `Data` object with unused OpenABC metadata removed.
    """
    if "_store" in data.__dict__:
        return _drop_unused_graph_metadata(data=data)

    kwargs: Dict[str, Any] = {}
    key: str
    value: Any

    for key, value in data.__dict__.items():
        if key.startswith("_") or key in {"node_id", "desName"}:
            continue

        kwargs[key] = value

    current: Data = Data(**kwargs)

    if getattr(data, "__num_nodes__", None) is not None:
        current.num_nodes = int(getattr(data, "__num_nodes__"))

    return current


def _drop_unused_graph_metadata(data: Data) -> Data:
    """
    Remove metadata fields that should not become model inputs.

    Args:
        data: Graph data object to mutate.

    Returns:
        The same graph object with unused metadata removed.
    """
    key: str

    for key in _openabc_d_unused_graph_metadata_keys:
        if key in data:
            del data[key]

        data.__dict__.pop(key, None)

    return data


def _load_from_nested_pt_zip(path: Path) -> Any:
    """
    Load the single `.pt`/`.pth` payload inside an OpenABC-D graph zip.

    Args:
        path: Nested graph archive path.

    Returns:
        Object deserialized by `torch.load`.

    Raises:
        ValueError: If the zip does not contain exactly one PyTorch payload.
    """
    with zipfile.ZipFile(path) as archive:
        pt_names: List[str] = [
            name for name in archive.namelist() if name.endswith((".pt", ".pth")) and not name.endswith("/")
        ]

        if len(pt_names) != 1:
            raise ValueError(
                f"Expected exactly one .pt/.pth file inside OpenABC-D graph zip {path}, found {len(pt_names)}."
            )

        return torch.load(
            io.BytesIO(archive.read(pt_names[0])),
            map_location="cpu",
            weights_only=False,
        )


def _load_raw_graph(path: Path) -> Data:
    """
    Load one raw OpenABC-D graph archive.

    Args:
        path: Nested `.pt.zip` graph archive path.

    Returns:
        PyG graph data in the current layout.

    Raises:
        ValueError: If the file extension or payload shape is unsupported.
    """
    if not path.name.endswith(".pt.zip"):
        raise ValueError(f"OpenABC-D ML-ready graph files must be nested .pt.zip archives: {path}.")

    loaded: Any = _load_from_nested_pt_zip(path=path)

    if isinstance(loaded, Data):
        return _legacy_data_to_current_data(data=loaded)

    if isinstance(loaded, dict):
        if isinstance(loaded.get("data"), Data):
            return _legacy_data_to_current_data(data=loaded["data"])

        if "edge_index" in loaded:
            return _drop_unused_graph_metadata(data=Data(**loaded))

    raise ValueError(f"Unsupported OpenABC-D PyTorch graph file: {path}")


def _recipe_features_from_data(data: Data, *, graph_path: Path) -> torch.Tensor:
    """
    Extract the synthesis recipe vector from a graph object.

    Args:
        data: Loaded OpenABC-D graph.
        graph_path: Source graph path used in error messages.

    Returns:
        Flattened CPU float recipe feature vector.

    Raises:
        ValueError: If the graph does not contain a recognized recipe vector.
    """
    for attr_name in (
        "synVec",
        "synth_vec",
        "synthesis_vector",
        "recipe_features",
    ):
        value = getattr(data, attr_name, None)

        if isinstance(value, torch.Tensor) and value.numel() > 0:
            return value.detach().cpu().to(dtype=torch.float).view(-1)

    raise ValueError(f"OpenABC-D ML-ready graph is missing required synthesis recipe vector `synVec`: {graph_path}.")


def _graph_size_from_data(data: Data) -> Tuple[int, int]:
    """
    Return node and edge counts for a graph.

    Args:
        data: Graph data object.

    Returns:
        Tuple `(num_nodes, num_edges)`.
    """
    data = _ensure_edge_index_and_num_nodes(data=data)
    return int(data.num_nodes or 0), int(data.edge_index.shape[1])


def _ensure_edge_index_and_num_nodes(data: Data) -> Data:
    """
    Ensure a graph has `edge_index`, integer edges, and `num_nodes`.

    Args:
        data: Graph data object to mutate.

    Returns:
        The same graph with required structural attributes populated.

    Raises:
        ValueError: If the number of nodes cannot be inferred.
    """
    if getattr(data, "edge_index", None) is None:
        data.edge_index = torch.empty(2, 0, dtype=torch.long)

    data.edge_index = data.edge_index.to(dtype=torch.long)

    if data.num_nodes is None:
        if data.x is not None:
            data.num_nodes = int(data.x.shape[0])
        elif data.edge_index.numel() > 0:
            data.num_nodes = int(data.edge_index.max().item()) + 1
        else:
            raise ValueError("OpenABC-D graph must define num_nodes, x, or edges.")

    return data


def _metadata_candidate_rows(
    metadata_rows: Dict[str, Dict[str, Any]],
    *,
    graph_key: str,
    design_name: str,
    recipe_id: str,
    step_id: str,
) -> List[Dict[str, Any]]:
    """
    Return metadata rows that may match a graph.

    Args:
        metadata_rows: Metadata rows indexed by candidate keys.
        graph_key: Parsed full graph key.
        design_name: Parsed design identifier.
        recipe_id: Parsed recipe identifier.
        step_id: Parsed step identifier.

    Returns:
        Candidate metadata rows with duplicates removed while preserving priority order.
    """
    rows: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()

    for key in (
        graph_key,
        f"{design_name}_{recipe_id}_{step_id}",
        f"{design_name}_{recipe_id}",
        design_name,
    ):
        row: Optional[Dict[str, Any]] = metadata_rows.get(key)

        if row is None or id(row) in seen_ids:
            continue

        rows.append(row)
        seen_ids.add(id(row))

    return rows


def discover_openabc_d_records(
    *,
    dataset_root_dir: Path,
    target_names: Sequence[str],
) -> List[OpenABCDGraphRecord]:
    """
    Discover records from the OpenABC-D ML-ready subset.

    The archive layout includes graphs in `OPENABC2_DATASET/processed/*.pt.zip` with a graph-level `synVec`,
    and synthesis statistics in `OPENABC2_DATASET/synthesisStatistics.pickle`.

    Args:
        dataset_root_dir: Configured OpenABC-D root directory or its extracted `OPENABC2_DATASET` child directory.
        target_names: Target names to read from synthesis statistics.

    Returns:
        Discovered graph records and their target tensors.

    Raises:
        FileNotFoundError: If the dataset root, processed graph archives, or usable records are missing.
        ValueError: If synthesis statistics are malformed or a graph is missing one of the requested target values.
    """

    resolved_dataset_root_dir: Path = _resolve_dataset_root_dir(dataset_root_dir=dataset_root_dir)

    metadata_rows: Dict[str, Dict[str, Any]] = _metadata_rows_by_key(dataset_root_dir=resolved_dataset_root_dir)

    records: List[OpenABCDGraphRecord] = []

    graph_paths: List[Path] = _candidate_graph_paths(dataset_root_dir=resolved_dataset_root_dir)

    graph_path: Path

    for graph_path in graph_paths:
        parsed_graph_id: Tuple[str, str, str] = parse_openabc_graph_id(path_or_name=graph_path)

        graph_key: str = "_".join(parsed_graph_id)
        design_name: str
        recipe_id: str
        step_id: str

        design_name, recipe_id, step_id = parse_openabc_graph_id(path_or_name=graph_key)

        metadata_candidate_rows: List[Dict[str, Any]] = _metadata_candidate_rows(
            metadata_rows=metadata_rows,
            graph_key=graph_key,
            design_name=design_name,
            recipe_id=recipe_id,
            step_id=step_id,
        )

        targets: List[float] = []
        target_name: str

        for target_name in target_names:
            value: Optional[float] = None
            metadata_row: Dict[str, Any]

            for metadata_row in metadata_candidate_rows:
                value = _row_target_value(row=metadata_row, target_name=target_name)

                if value is not None:
                    break

            if value is None:
                raise ValueError(
                    "OpenABC-D ML-ready synthesisStatistics.pickle is missing "
                    f"target {target_name!r} for graph {graph_path.name}."
                )

            targets.append(value)

        target: torch.Tensor = torch.tensor(targets, dtype=torch.float)

        records.append(
            OpenABCDGraphRecord(
                graph_path=graph_path,
                graph_key=graph_key,
                design_name=design_name,
                recipe_id=recipe_id,
                step_id=step_id,
                target=target,
            )
        )

    if len(records) == 0:
        raise FileNotFoundError(f"No usable OpenABC-D ML-ready records found under {resolved_dataset_root_dir}.")

    return records


def _raw_node_feature_dim_from_data(data: Data) -> int:
    """
    Infer raw node feature width from a graph.

    Args:
        data: Graph data object.

    Returns:
        Raw node feature dimension, or zero when no node features are present.
    """
    x: Any = getattr(data, "x", None)

    if x is None:
        return 0

    if x.dim() == 1:
        return 1

    return int(x.shape[-1])


def _record_with_graph_size(record: OpenABCDGraphRecord) -> OpenABCDGraphRecord:
    """
    Return a record with graph size metadata populated.

    Args:
        record: Graph record that may already contain cached size metadata.

    Returns:
        Record with node count, edge count, and raw feature width.
    """
    if (
        record.graph_num_nodes is not None
        and record.graph_num_edges is not None
        and record.graph_raw_node_feature_dim is not None
    ):
        return record

    data: Data = _load_raw_graph(path=record.graph_path)

    graph_num_nodes: int
    graph_num_edges: int
    graph_num_nodes, graph_num_edges = _graph_size_from_data(data=data)

    return dataclasses.replace(
        record,
        graph_num_nodes=graph_num_nodes,
        graph_num_edges=graph_num_edges,
        graph_raw_node_feature_dim=_raw_node_feature_dim_from_data(data=data),
    )


def _graph_metadata_from_path(path: Path) -> Tuple[int, int, int]:
    """
    Load graph size metadata for multiprocessing workers.

    Args:
        path: Raw graph archive path.

    Returns:
        Tuple `(num_nodes, num_edges, raw_node_feature_dim)`.
    """
    data: Data = _load_raw_graph(path=path)
    graph_num_nodes: int
    graph_num_edges: int
    graph_num_nodes, graph_num_edges = _graph_size_from_data(data=data)
    return graph_num_nodes, graph_num_edges, _raw_node_feature_dim_from_data(data=data)


def _records_with_graph_size(
    records: Sequence[OpenABCDGraphRecord],
    *,
    num_workers: int,
) -> List[OpenABCDGraphRecord]:
    """
    Populate graph size metadata for records that are missing it.

    Args:
        records: Graph records to complete.
        num_workers: Number of worker processes used to read graph metadata.

    Returns:
        Records with size metadata populated.
    """
    missing: List[Tuple[int, OpenABCDGraphRecord]] = [
        (index, record)
        for index, record in enumerate(records)
        if (
            record.graph_num_nodes is None
            or record.graph_num_edges is None
            or record.graph_raw_node_feature_dim is None
        )
    ]

    if len(missing) == 0:
        return list(records)

    sized_records: List[OpenABCDGraphRecord] = list(records)

    if num_workers <= 1 or len(missing) <= 1:
        index: int
        record: OpenABCDGraphRecord

        for index, record in missing:
            sized_records[index] = _record_with_graph_size(record=record)

        return sized_records

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        graph_metadata = executor.map(
            _graph_metadata_from_path,
            (record.graph_path for _, record in missing),
        )

        for (index, record), metadata in zip(missing, graph_metadata):
            graph_num_nodes: int
            graph_num_edges: int
            graph_raw_node_feature_dim: int

            graph_num_nodes, graph_num_edges, graph_raw_node_feature_dim = metadata

            sized_records[index] = dataclasses.replace(
                record,
                graph_num_nodes=graph_num_nodes,
                graph_num_edges=graph_num_edges,
                graph_raw_node_feature_dim=graph_raw_node_feature_dim,
            )

    return sized_records


def _graph_size_cache_path(dataset_root_dir: Path) -> Path:
    """
    Return the OpenABC-D graph-size cache path.

    Args:
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Graph-size cache path.
    """
    return dataset_root_dir / "openabc_d_processed_cache" / _graph_size_cache_name


def _graph_size_cache_key(record: OpenABCDGraphRecord, dataset_root_dir: Path) -> str:
    """
    Build a stable graph-size cache key for a record.

    Args:
        record: Graph record.
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Relative path when possible, otherwise absolute graph path.
    """
    try:
        return record.graph_path.relative_to(dataset_root_dir).as_posix()
    except ValueError:
        return record.graph_path.as_posix()


def _load_graph_size_cache(dataset_root_dir: Path) -> Dict[str, Tuple[int, int, int]]:
    """
    Load graph-size metadata cache.

    Args:
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Mapping from graph-size cache key to `(num_nodes, num_edges,
        raw_node_feature_dim)`.
    """
    cache_path: Path = _graph_size_cache_path(dataset_root_dir=dataset_root_dir)

    if not cache_path.exists():
        return {}

    try:
        cached: object = torch.load(cache_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        logger_qa.warning("Ignoring unreadable OpenABC-D graph-size cache: %s", exc)
        return {}

    if not isinstance(cached, dict):
        logger_qa.warning("Ignoring malformed OpenABC-D graph-size cache: %s", cache_path)

        return {}

    graph_sizes: Dict[str, Tuple[int, int, int]] = {}

    for key, value in cached.items():
        if not isinstance(key, str):
            continue

        if not isinstance(value, (tuple, list)) or len(value) not in (2, 3):
            continue

        if value[0] is None or value[1] is None:
            continue

        raw_node_feature_dim: int = 0 if len(value) == 2 else int(value[2] or 0)
        graph_sizes[key] = (int(value[0]), int(value[1]), raw_node_feature_dim)

    return graph_sizes


def _apply_graph_size_cache(
    records: Sequence[OpenABCDGraphRecord],
    *,
    dataset_root_dir: Path,
) -> List[OpenABCDGraphRecord]:
    """
    Attach cached graph sizes to records when available.

    Args:
        records: Graph records discovered from disk.
        dataset_root_dir: Resolved OpenABC-D root directory.

    Returns:
        Records with cached graph size fields filled when present.
    """
    graph_sizes: Dict[str, Tuple[int, int, int]] = _load_graph_size_cache(dataset_root_dir=dataset_root_dir)

    if len(graph_sizes) == 0:
        return list(records)

    cached_count: int = 0
    sized_records: List[OpenABCDGraphRecord] = []

    for record in records:
        key: str = _graph_size_cache_key(record=record, dataset_root_dir=dataset_root_dir)
        cached_size: Optional[Tuple[int, int, int]] = graph_sizes.get(key)

        if cached_size is None:
            sized_records.append(record)
            continue

        graph_num_nodes: int
        graph_num_edges: int
        graph_raw_node_feature_dim: int
        graph_num_nodes, graph_num_edges, graph_raw_node_feature_dim = cached_size

        sized_records.append(
            dataclasses.replace(
                record,
                graph_num_nodes=graph_num_nodes,
                graph_num_edges=graph_num_edges,
                graph_raw_node_feature_dim=graph_raw_node_feature_dim,
            )
        )

        cached_count += 1

    logger_qa.info(
        "OpenABC-D graph-size cache hit %d/%d records.",
        cached_count,
        len(records),
    )

    return sized_records


def _write_graph_size_cache(
    records: Sequence[OpenABCDGraphRecord],
    *,
    dataset_root_dir: Path,
) -> None:
    """
    Persist graph size metadata for records that have complete metadata.

    Args:
        records: Graph records to write to the size cache.
        dataset_root_dir: Resolved OpenABC-D root directory.
    """
    sized_records: List[OpenABCDGraphRecord] = [
        record
        for record in records
        if (
            record.graph_num_nodes is not None
            and record.graph_num_edges is not None
            and record.graph_raw_node_feature_dim is not None
        )
    ]

    if len(sized_records) == 0:
        return

    cache_path: Path = _graph_size_cache_path(dataset_root_dir=dataset_root_dir)
    graph_sizes: Dict[str, Tuple[int, int, int]] = _load_graph_size_cache(dataset_root_dir=dataset_root_dir)

    for record in sized_records:
        graph_sizes[_graph_size_cache_key(record=record, dataset_root_dir=dataset_root_dir)] = (
            int(record.graph_num_nodes or 0),
            int(record.graph_num_edges or 0),
            int(record.graph_raw_node_feature_dim or 0),
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = cache_path.with_suffix(".tmp")
    torch.save(graph_sizes, tmp_path)
    tmp_path.replace(cache_path)


def topological_levels(
    edge_index: torch.Tensor,
    *,
    num_nodes: int,
    reverse: bool = False,
) -> torch.Tensor:
    """
    Longest-path DAG levels with deterministic fallback for cyclic leftovers.

    Args:
        edge_index: Directed edge index tensor with shape `[2, num_edges]`.
        num_nodes: Number of graph nodes.
        reverse: When `True`, compute levels on the reversed graph.

    Returns:
        Float tensor of per-node topological levels.
    """

    if reverse:
        edge_index = edge_index.flip(0)

    adjacency: List[List[int]] = [[] for _ in range(num_nodes)]
    indegree: List[int] = [0 for _ in range(num_nodes)]

    for src, dst in edge_index.t().cpu().tolist():
        if 0 <= src < num_nodes and 0 <= dst < num_nodes:
            adjacency[src].append(dst)
            indegree[dst] += 1

    queue: List[int] = [node for node, value in enumerate(indegree) if value == 0]
    levels: List[int] = [0 for _ in range(num_nodes)]
    cursor: int = 0

    while cursor < len(queue):
        node = queue[cursor]
        cursor += 1

        for dst in adjacency[node]:
            levels[dst] = max(levels[dst], levels[node] + 1)
            indegree[dst] -= 1

            if indegree[dst] == 0:
                queue.append(dst)

    return torch.tensor(levels, dtype=torch.float)


def _incoming_inverted_edge_count(data: Data, in_degree: torch.Tensor) -> torch.Tensor:
    """
    Count incoming inverted edges for each node when edge metadata is present.

    Args:
        data: Graph data object.
        in_degree: Per-node in-degree tensor used for shape/dtype fallback.

    Returns:
        Per-node incoming inverted-edge counts, or zeros when metadata is absent
        or malformed.
    """
    num_nodes: int = int(data.num_nodes or 0)

    if data.edge_index.numel() == 0:
        return torch.zeros(num_nodes, dtype=torch.float)

    edge_inversion: Optional[torch.Tensor] = None

    if hasattr(data, "edge_inverted"):
        edge_inversion = getattr(data, "edge_inverted")
    elif hasattr(data, "edge_type"):
        edge_type: Any = getattr(data, "edge_type")
        edge_inversion = edge_type if isinstance(edge_type, torch.Tensor) else None
    elif getattr(data, "edge_attr", None) is not None:
        edge_attr: torch.Tensor = data.edge_attr
        edge_inversion = edge_attr[:, 0] if edge_attr.dim() > 1 else edge_attr

    if edge_inversion is None:
        return torch.zeros_like(in_degree)

    edge_inversion = edge_inversion.to(dtype=torch.float).view(-1).cpu()

    if edge_inversion.numel() != data.edge_index.shape[1]:
        return torch.zeros_like(in_degree)

    counts: torch.Tensor = torch.zeros(num_nodes, dtype=torch.float)
    counts.index_add_(0, data.edge_index[1].cpu(), edge_inversion)
    return counts


def _node_type_features(data: Data, num_nodes: int) -> torch.Tensor:
    """
    Build optional node-type features from known OpenABC-D node type fields.

    Args:
        data: Graph data object.
        num_nodes: Number of graph nodes.

    Returns:
        One-hot or scalar node-type feature tensor, or an empty feature block
        when no usable node type metadata exists.
    """
    for attr_name in ("node_type", "gate_type", "type"):
        if not hasattr(data, attr_name):
            continue

        node_type: Any = getattr(data, attr_name)

        if not isinstance(node_type, torch.Tensor):
            continue

        node_type = node_type.detach().cpu().view(-1)

        if node_type.numel() != num_nodes:
            continue

        if node_type.dtype.is_floating_point:
            return node_type.to(dtype=torch.float).view(num_nodes, 1)

        min_type: int = int(node_type.min().item()) if node_type.numel() > 0 else 0
        max_type: int = int(node_type.max().item()) if node_type.numel() > 0 else -1

        if 0 <= min_type and max_type < _openabc_d_node_type_num_classes:
            return torch.nn.functional.one_hot(
                node_type.to(dtype=torch.long),
                num_classes=_openabc_d_node_type_num_classes,
            ).to(dtype=torch.float)

        return node_type.to(dtype=torch.float).view(num_nodes, 1)

    return torch.empty(num_nodes, 0, dtype=torch.float)


def _raw_node_features(
    data: Data,
    *,
    num_nodes: int,
    raw_node_feature_dim: Optional[int],
) -> torch.Tensor:
    """
    Return raw node features padded/truncated to a consistent width.

    Args:
        data: Graph data object.
        num_nodes: Number of graph nodes.
        raw_node_feature_dim: Desired raw feature width, or `None` to preserve
            the graph-local width.

    Returns:
        CPU float raw node feature block.
    """
    if raw_node_feature_dim is None:
        if getattr(data, "x", None) is None:
            return torch.empty(num_nodes, 0, dtype=torch.float)

        x: torch.Tensor = data.x.detach().cpu()

        if x.dim() == 1:
            x = x.unsqueeze(-1)

        return x.to(dtype=torch.float)

    if raw_node_feature_dim <= 0:
        return torch.empty(num_nodes, 0, dtype=torch.float)

    if getattr(data, "x", None) is None:
        return torch.zeros(num_nodes, raw_node_feature_dim, dtype=torch.float)

    x = data.x.detach().cpu()

    if x.dim() == 1:
        x = x.unsqueeze(-1)

    x = x.to(dtype=torch.float)

    if x.shape[-1] > raw_node_feature_dim:
        return x[:, :raw_node_feature_dim]

    if x.shape[-1] < raw_node_feature_dim:
        padding: torch.Tensor = torch.zeros(
            num_nodes,
            raw_node_feature_dim - x.shape[-1],
            dtype=torch.float,
        )
        x = torch.cat([x, padding], dim=-1)

    return x


def engineered_openabc_d_node_features(
    data: Data,
    *,
    raw_node_feature_dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Build deterministic structural OpenABC-D node features.

    Args:
        data: Graph data object.
        raw_node_feature_dim: Optional global raw feature width used to align
            raw node feature blocks across graphs.

    Returns:
        CPU float node feature matrix containing raw features, node type
        features, and structural features.
    """
    data = _ensure_edge_index_and_num_nodes(data=data)
    num_nodes: int = int(data.num_nodes or 0)
    edge_index: torch.Tensor = data.edge_index.cpu()

    if edge_index.numel() == 0:
        in_degree: torch.Tensor = torch.zeros(num_nodes, dtype=torch.float)
        out_degree: torch.Tensor = torch.zeros(num_nodes, dtype=torch.float)
    else:
        out_degree = degree(index=edge_index[0], num_nodes=num_nodes, dtype=torch.float)
        in_degree = degree(index=edge_index[1], num_nodes=num_nodes, dtype=torch.float)

    total_degree: torch.Tensor = in_degree + out_degree
    degree_denom: torch.Tensor = torch.clamp(total_degree.max(), min=1.0)

    forward_level: torch.Tensor = topological_levels(edge_index=edge_index, num_nodes=num_nodes, reverse=False)

    reverse_level: torch.Tensor = topological_levels(edge_index=edge_index, num_nodes=num_nodes, reverse=True)

    forward_denom: torch.Tensor = torch.clamp(forward_level.max(), min=1.0)
    reverse_denom: torch.Tensor = torch.clamp(reverse_level.max(), min=1.0)
    primary_input: torch.Tensor = (in_degree == 0).to(dtype=torch.float)
    primary_output: torch.Tensor = (out_degree == 0).to(dtype=torch.float)

    incoming_inverted: torch.Tensor = _incoming_inverted_edge_count(data=data, in_degree=in_degree)

    bias: torch.Tensor = torch.ones(num_nodes, dtype=torch.float)

    engineered: torch.Tensor = torch.stack(
        [
            bias,
            incoming_inverted,
            in_degree,
            out_degree,
            total_degree,
            torch.log1p(in_degree),
            torch.log1p(out_degree),
            torch.log1p(total_degree),
            in_degree / degree_denom,
            out_degree / degree_denom,
            total_degree / degree_denom,
            forward_level,
            reverse_level,
            forward_level / forward_denom,
            reverse_level / reverse_denom,
            primary_input,
            primary_output,
        ],
        dim=-1,
    )

    features: List[torch.Tensor] = [
        _raw_node_features(
            data=data,
            num_nodes=num_nodes,
            raw_node_feature_dim=raw_node_feature_dim,
        ),
        _node_type_features(data=data, num_nodes=num_nodes),
        engineered,
    ]

    return torch.cat(features, dim=-1)


def _configured_positional_encoding(
    data: Data,
    feature_config: OpenABCDFeatureConfig,
) -> torch.Tensor:
    """
    Build configured positional encodings for an OpenABC-D graph.

    Args:
        data: Graph data object.
        feature_config: Feature preprocessing settings.

    Returns:
        Positional encoding block, or an empty feature block when disabled.

    Raises:
        ValueError: If Laplacian PE is requested for an oversized graph or the
            encoding mode is unsupported.
    """
    num_nodes: int = int(data.num_nodes or 0)

    if feature_config.posenc_type in ("none", "topological"):
        return torch.empty(num_nodes, 0, dtype=torch.float)

    if feature_config.posenc_type == "random_walk":
        random_walk_transform: AddRandomWalkPE = AddRandomWalkPE(
            walk_length=feature_config.random_walk_pe_steps,
            attr_name="random_walk_pe",
        )

        encoded: Data = random_walk_transform(data.clone())
        return encoded.random_walk_pe.detach().cpu().to(dtype=torch.float)

    if feature_config.posenc_type == "laplacian":
        if num_nodes > feature_config.laplacian_pe_max_nodes:
            raise ValueError(
                "Laplacian PE is disabled for large OpenABC-D graphs: "
                f"num_nodes={num_nodes} exceeds {feature_config.laplacian_pe_max_nodes}."
            )

        laplacian_transform: RobustAddLaplacianEigenvectorPE = RobustAddLaplacianEigenvectorPE(
            k=feature_config.laplacian_pe_dim,
            attr_name="laplacian_pe",
        )

        encoded = laplacian_transform(data.clone())
        return encoded.laplacian_pe.detach().cpu().to(dtype=torch.float)

    raise ValueError(f"Unsupported posenc_type: {feature_config.posenc_type}")


def build_openabc_d_node_features(
    data: Data,
    feature_config: OpenABCDFeatureConfig,
    *,
    raw_node_feature_dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Build final OpenABC-D node features for a graph.

    Args:
        data: Graph data object.
        feature_config: Feature preprocessing settings.
        raw_node_feature_dim: Optional global raw feature width.

    Returns:
        CPU float node feature matrix.
    """
    base_features: torch.Tensor = engineered_openabc_d_node_features(
        data=data,
        raw_node_feature_dim=raw_node_feature_dim,
    )

    pe: torch.Tensor = _configured_positional_encoding(data=data, feature_config=feature_config)

    if pe.numel() == 0:
        return base_features

    return torch.cat([base_features, pe], dim=-1)


def _processed_cache_path(
    *,
    record: OpenABCDGraphRecord,
    dataset_root_dir: Path,
    feature_config: OpenABCDFeatureConfig,
    raw_node_feature_dim: int,
) -> Path:
    """
    Return the processed graph cache path for a record/config pair.

    Args:
        record: Graph record.
        dataset_root_dir: Resolved OpenABC-D root directory.
        feature_config: Feature preprocessing settings.
        raw_node_feature_dim: Global raw feature width.

    Returns:
        Processed graph cache path.
    """
    try:
        relative_path: Path = record.graph_path.relative_to(dataset_root_dir)
    except ValueError:
        relative_path = record.graph_path

    digest_input: str = (
        f"{_cache_version}|{relative_path.as_posix()}|"
        f"{feature_config.posenc_type}|{feature_config.random_walk_pe_steps}|"
        f"{feature_config.laplacian_pe_dim}|raw{raw_node_feature_dim}"
    )

    digest: str = hashlib.sha1(digest_input.encode("utf-8")).hexdigest()[:16]
    return dataset_root_dir / "openabc_d_processed_cache" / f"{digest}.pt"


def _load_or_build_processed_graph(
    *,
    record: OpenABCDGraphRecord,
    dataset_root_dir: Path,
    feature_config: OpenABCDFeatureConfig,
    raw_node_feature_dim: int,
) -> Data:
    """
    Load a processed graph from cache or build and save it.

    Args:
        record: Graph record to process.
        dataset_root_dir: Resolved OpenABC-D root directory.
        feature_config: Feature preprocessing settings.
        raw_node_feature_dim: Global raw feature width.

    Returns:
        Processed PyG graph data.
    """
    cache_path: Path = _processed_cache_path(
        record=record,
        dataset_root_dir=dataset_root_dir,
        feature_config=feature_config,
        raw_node_feature_dim=raw_node_feature_dim,
    )

    if cache_path.exists():
        return cast(Data, torch.load(cache_path, map_location="cpu", weights_only=False))

    data: Data = _ensure_edge_index_and_num_nodes(data=_load_raw_graph(path=record.graph_path).clone())

    data.x = build_openabc_d_node_features(
        data=data,
        feature_config=feature_config,
        raw_node_feature_dim=raw_node_feature_dim,
    )

    if getattr(data, "edge_attr", None) is not None:
        data.edge_attr = data.edge_attr.detach().cpu().to(dtype=torch.float)

    data.edge_index = data.edge_index.detach().cpu().to(dtype=torch.long)
    data.num_nodes = int(data.num_nodes or data.x.shape[0])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path = cache_path.with_suffix(".tmp")
    torch.save(data, tmp_path)
    tmp_path.replace(cache_path)
    return data


def _filter_records(
    records: Sequence[OpenABCDGraphRecord],
    *,
    min_nodes_per_graph: Optional[int],
    max_nodes_per_graph: Optional[int],
    max_graphs: Optional[int],
    max_graphs_per_design: Optional[int],
    graph_metadata_num_workers: int,
    graph_metadata_batch_size: int,
) -> List[OpenABCDGraphRecord]:
    """
    Apply count and graph-size filters to discovered records.

    Args:
        records: Discovered OpenABC-D graph records.
        min_nodes_per_graph: Optional minimum node count.
        max_nodes_per_graph: Optional maximum node count.
        max_graphs: Optional total graph cap.
        max_graphs_per_design: Optional per-design graph cap.
        graph_metadata_num_workers: Number of metadata worker processes.
        graph_metadata_batch_size: Number of records sized per metadata batch.

    Returns:
        Filtered graph records preserving input order.
    """
    selected: List[OpenABCDGraphRecord] = []
    per_design_counts: Dict[str, int] = defaultdict(int)
    pending: List[OpenABCDGraphRecord] = []

    def consume_pending() -> bool:
        """
        Size and consume pending records.

        Returns:
            `True` when the total graph cap has been reached.
        """
        nonlocal pending

        if len(pending) == 0:
            return False

        pending_chunk: List[OpenABCDGraphRecord] = pending
        pending = []
        sized_records: List[OpenABCDGraphRecord] = _records_with_graph_size(
            records=pending_chunk,
            num_workers=graph_metadata_num_workers,
        )

        for record in sized_records:
            if max_graphs_per_design is not None and per_design_counts[record.design_name] >= max_graphs_per_design:
                continue

            num_nodes: int = int(record.graph_num_nodes or 0)

            if min_nodes_per_graph is not None and num_nodes < min_nodes_per_graph:
                continue

            if max_nodes_per_graph is not None and num_nodes > max_nodes_per_graph:
                continue

            selected.append(record)
            per_design_counts[record.design_name] += 1

            if max_graphs is not None and len(selected) >= max_graphs:
                return True

        return False

    graph_metadata_batch_size = max(1, int(graph_metadata_batch_size))

    for record in records:
        if max_graphs is not None and len(selected) >= max_graphs:
            break

        if max_graphs_per_design is not None and per_design_counts[record.design_name] >= max_graphs_per_design:
            continue

        pending.append(record)

        if len(pending) >= graph_metadata_batch_size and consume_pending():
            break

    consume_pending()
    return selected


def split_openabc_d_records(
    records: Sequence[OpenABCDGraphRecord],
    *,
    split_seed: int,
) -> Dict[str, List[int]]:
    """
    Split records by holding out entire circuit designs.

    Args:
        records: OpenABC-D records to split.
        split_seed: CPU RNG seed for permuting the sorted design names.

    Returns:
        Sorted record indices for each split. All recipes of a design belong to the same split.

    Raises:
        ValueError: If fewer than three circuit designs are available.
    """
    records_by_design: Dict[str, List[int]] = defaultdict(list)
    for index, record in enumerate(records):
        records_by_design[record.design_name].append(index)

    designs = sorted(records_by_design)
    num_designs = len(designs)
    if num_designs < 3:
        raise ValueError("OpenABC-D design holdout requires at least three unique designs.")

    generator = torch.Generator(device="cpu").manual_seed(split_seed)
    permutation: List[int] = torch.randperm(num_designs, generator=generator).tolist()
    num_train = min(max(1, round(num_designs * 0.8)), num_designs - 2)
    num_valid = min(max(1, round(num_designs * 0.1)), num_designs - num_train - 1)

    design_splits = {
        "train": permutation[:num_train],
        "valid": permutation[num_train : num_train + num_valid],
        "test": permutation[num_train + num_valid :],
    }
    return {
        split: sorted(index for position in positions for index in records_by_design[designs[position]])
        for split, positions in design_splits.items()
    }


def _summary_stats(values: Sequence[int]) -> Dict[str, float]:
    """
    Compute simple summary statistics for integer graph properties.

    Args:
        values: Integer values to summarize.

    Returns:
        Dictionary containing `mean` and `max`, with zeros for empty inputs.
    """
    if len(values) == 0:
        return {"mean": 0.0, "max": 0.0}

    tensor: torch.Tensor = torch.tensor(values, dtype=torch.float)
    return {"mean": float(tensor.mean().item()), "max": float(tensor.max().item())}


def summarize_openabc_d_records(
    records: Sequence[OpenABCDGraphRecord],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Summarize node and edge counts for OpenABC-D records.

    Args:
        records: Records to summarize.

    Returns:
        Tuple `(node_stats, edge_stats)`.
    """
    node_counts: List[int] = []
    edge_counts: List[int] = []

    for record in records:
        record = _record_with_graph_size(record=record)
        node_counts.append(int(record.graph_num_nodes or 0))
        edge_counts.append(int(record.graph_num_edges or 0))

    return _summary_stats(values=node_counts), _summary_stats(values=edge_counts)


def _infer_raw_node_feature_dim(records: Sequence[OpenABCDGraphRecord]) -> int:
    """
    Infer the maximum raw node feature width across records.

    Args:
        records: Records to inspect.

    Returns:
        Maximum raw node feature dimension.
    """
    raw_node_feature_dim: int = 0

    for record in records:
        if record.graph_raw_node_feature_dim is not None:
            raw_node_feature_dim = max(
                raw_node_feature_dim,
                int(record.graph_raw_node_feature_dim),
            )
            continue

        raw_node_feature_dim = max(
            raw_node_feature_dim,
            _raw_node_feature_dim_from_data(data=_load_raw_graph(path=record.graph_path)),
        )

    return raw_node_feature_dim


def _target_normalizer_from_records(
    records: Sequence[OpenABCDGraphRecord],
    target_names: Sequence[str],
) -> OpenABCDTargetNormalizer:
    """
    Fit a target normalizer from training records.

    Args:
        records: Training records.
        target_names: Target names corresponding to record target tensors.

    Returns:
        Target normalization state.
    """
    targets: torch.Tensor = torch.stack([record.target for record in records], dim=0)

    return OpenABCDTargetNormalizer(
        mean=targets.mean(dim=0),
        std=torch.clamp(targets.std(dim=0, unbiased=False), min=1e-6),
        target_names=tuple(target_names),
    )


def load_openabc_d_datasets(
    experiment_config: Any,
) -> Tuple[Dict[str, OpenABCDDataset], OpenABCDDatasetInfo]:
    """
    Load OpenABC-D graph regression splits and metadata.

    Args:
        experiment_config: Imported experiment config module or object with dataset, feature, split, and graph
            filtering settings.

    Returns:
        Tuple of split datasets and metadata needed to construct/evaluate the benchmark model.
    """
    dataset_root_dir: Path = _resolve_dataset_root_dir(dataset_root_dir=Path(experiment_config.dataset_root_dir))

    target_names: Tuple[str, ...] = require_config_str_sequence(
        experiment_config=experiment_config,
        name="target_names",
    )

    feature_config: OpenABCDFeatureConfig = OpenABCDFeatureConfig.from_experiment_config(experiment_config)

    split_mode = require_config_str(experiment_config=experiment_config, name="split_mode")
    if split_mode != "design_holdout":
        raise ValueError("OpenABC-D split_mode must be 'design_holdout'.")

    records: List[OpenABCDGraphRecord] = discover_openabc_d_records(
        dataset_root_dir=dataset_root_dir,
        target_names=target_names,
    )

    records = _apply_graph_size_cache(records=records, dataset_root_dir=dataset_root_dir)

    graph_count_before_filtering: int = len(records)

    records = _filter_records(
        records=records,
        min_nodes_per_graph=require_optional_config_int(
            experiment_config=experiment_config,
            name="min_nodes_per_graph",
        ),
        max_nodes_per_graph=require_optional_config_int(
            experiment_config=experiment_config,
            name="max_nodes_per_graph",
        ),
        max_graphs=require_optional_config_int(
            experiment_config=experiment_config,
            name="max_graphs",
        ),
        max_graphs_per_design=require_optional_config_int(
            experiment_config=experiment_config,
            name="max_graphs_per_design",
        ),
        graph_metadata_num_workers=require_config_int(
            experiment_config=experiment_config,
            name="graph_metadata_num_workers",
        ),
        graph_metadata_batch_size=require_config_int(
            experiment_config=experiment_config,
            name="graph_metadata_batch_size",
        ),
    )

    _write_graph_size_cache(records=records, dataset_root_dir=dataset_root_dir)
    graph_count_after_filtering: int = len(records)

    if graph_count_after_filtering == 0:
        raise ValueError("OpenABC-D filters removed all graphs.")

    if graph_count_after_filtering != graph_count_before_filtering:
        logger_qa.info(
            "OpenABC-D filtering: before=%d, after=%d.",
            graph_count_before_filtering,
            graph_count_after_filtering,
        )

    split_indices = split_openabc_d_records(
        records=records,
        split_seed=require_config_int(experiment_config=experiment_config, name="split_seed"),
    )

    train_records: List[OpenABCDGraphRecord] = [records[index] for index in split_indices["train"]]

    normalizer: OpenABCDTargetNormalizer = _target_normalizer_from_records(
        records=train_records,
        target_names=target_names,
    )

    raw_node_feature_dim: int = _infer_raw_node_feature_dim(records=records)
    datasets: Dict[str, OpenABCDDataset] = {}
    split_node_stats: Dict[str, Dict[str, float]] = {}
    split_edge_stats: Dict[str, Dict[str, float]] = {}
    split_sizes: Dict[str, int] = {}

    for split_name, indices in split_indices.items():
        split_records: List[OpenABCDGraphRecord] = [records[index] for index in indices]

        datasets[split_name] = OpenABCDDataset(
            records=split_records,
            dataset_root_dir=dataset_root_dir,
            feature_config=feature_config,
            target_normalizer=normalizer,
            raw_node_feature_dim=raw_node_feature_dim,
        )

        node_stats: Dict[str, float]
        edge_stats: Dict[str, float]
        node_stats, edge_stats = summarize_openabc_d_records(records=split_records)
        split_node_stats[split_name] = node_stats
        split_edge_stats[split_name] = edge_stats
        split_sizes[split_name] = len(datasets[split_name])

    first_dataset: OpenABCDDataset = datasets["train"]

    info: OpenABCDDatasetInfo = OpenABCDDatasetInfo(
        num_node_features=first_dataset.num_node_features,
        recipe_feature_dim=first_dataset.recipe_feature_dim,
        target_names=tuple(target_names),
        target_mean=normalizer.mean,
        target_std=normalizer.std,
        split_sizes=split_sizes,
        split_node_stats=split_node_stats,
        split_edge_stats=split_edge_stats,
        graph_count_before_filtering=graph_count_before_filtering,
        graph_count_after_filtering=graph_count_after_filtering,
    )

    return datasets, info


def denormalize_openabc_d_targets(
    values: torch.Tensor,
    dataset_info: OpenABCDDatasetInfo,
) -> torch.Tensor:
    """
    Denormalize OpenABC-D targets using dataset metadata.

    Args:
        values: Normalized target tensor.
        dataset_info: Dataset metadata containing target normalization state.

    Returns:
        Target tensor in raw dataset units.
    """
    return values * dataset_info.target_std + dataset_info.target_mean


def r2_score_per_target(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    Compute per-target coefficient of determination.

    Args:
        y_true: Ground-truth target tensor.
        y_pred: Predicted target tensor.

    Returns:
        Per-target R2 tensor.
    """
    residual: torch.Tensor = torch.sum((y_true - y_pred) ** 2, dim=0)

    centered: torch.Tensor = torch.sum(
        (y_true - y_true.mean(dim=0, keepdim=True)) ** 2,
        dim=0,
    )

    return 1.0 - residual / torch.clamp(centered, min=1e-12)


def metric_dict_for_predictions(
    *,
    y_true_normalized: torch.Tensor,
    y_pred_normalized: torch.Tensor,
    dataset_info: OpenABCDDatasetInfo,
    prefix: str,
) -> Dict[str, float]:
    """
    Build denormalized OpenABC-D regression metrics.

    Args:
        y_true_normalized: Normalized ground-truth targets.
        y_pred_normalized: Normalized predictions.
        dataset_info: Dataset metadata containing target names and normalization state.
        prefix: Metric name prefix.

    Returns:
        Dictionary of aggregate normalized MAE and per-target MAE/RMSE/R2.
    """
    y_true: torch.Tensor = denormalize_openabc_d_targets(
        values=y_true_normalized,
        dataset_info=dataset_info,
    )

    y_pred: torch.Tensor = denormalize_openabc_d_targets(
        values=y_pred_normalized,
        dataset_info=dataset_info,
    )

    errors: torch.Tensor = y_pred - y_true
    mae: torch.Tensor = errors.abs().mean(dim=0)
    rmse: torch.Tensor = torch.sqrt((errors**2).mean(dim=0))
    r2: torch.Tensor = r2_score_per_target(y_true=y_true, y_pred=y_pred)

    normalized_mae: torch.Tensor = (y_pred_normalized - y_true_normalized).abs().mean(dim=0)

    metrics: Dict[str, float] = {f"{prefix}_mean_normalized_mae": float(normalized_mae.mean().item())}

    for target_index, target_name in enumerate(dataset_info.target_names):
        metrics[f"{prefix}_{target_name}_mae"] = float(mae[target_index].item())
        metrics[f"{prefix}_{target_name}_rmse"] = float(rmse[target_index].item())
        metrics[f"{prefix}_{target_name}_r2"] = float(r2[target_index].item())

    return metrics
