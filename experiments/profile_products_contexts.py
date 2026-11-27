"""Estimate Products attention lengths using the archived protocol's CPU sampler.

No model, CUDA execution, training, or TensorBoard logging is involved. Evaluation
seed batches retain their original grouping; random batch locations are profiled
throughout each split. The observed maximum is not a full-population maximum.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
import torch
import torch_geometric
from ogb.nodeproppred import PygNodePropPredDataset  # type: ignore[import-untyped]
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import EdgeStorage, GlobalStorage, NodeStorage
from torch_geometric.sampler import NeighborSampler, NodeSamplerInput

from quark_attention.context.context import dataset_local_root_dir, get_out_dir


def sampling_config(path: Path) -> Dict[str, Any]:
    """Read required sampling settings without importing a model configuration.

    Args:
        path: An archived effective_config.json from a Products run.

    Returns:
        The archived configuration, validated for this profiler.

    Raises:
        ValueError: If required fields are missing or malformed.
    """
    config = json.loads(path.read_text())

    if config.get("dataset_name") != "ogbn-products":
        raise ValueError("Expected dataset_name='ogbn-products'.")

    for name in ("batch_size", "inference_batch_size"):
        if type(config.get(name)) is not int or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    neighbors = config.get("num_neighbors")

    if (
        not isinstance(neighbors, list)
        or len(neighbors) == 0
        or any(type(value) is not int or value <= 0 for value in neighbors)
    ):
        raise ValueError("num_neighbors must be a nonempty list of positive integers.")

    if not isinstance(config.get("dataset_root_dir"), str):
        raise ValueError("dataset_root_dir must be an existing dataset path.")

    return config


def load_graph(config: Mapping[str, Any]) -> Tuple[Data, Dict[str, torch.Tensor]]:
    """Load only existing cached data and retain topology and official seed splits.

    Args:
        config: Validated archived sampling configuration.

    Returns:
        Feature-free graph and official train/valid/test node indices.

    Raises:
        FileNotFoundError: If the processed dataset is unavailable; no download runs.
    """
    root = Path(config["dataset_root_dir"])
    processed = root / "ogbn_products/processed/geometric_data_processed.pt"

    if not processed.is_file():
        raise FileNotFoundError(f"Existing processed Products cache required: {processed}")

    with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr, NodeStorage, EdgeStorage, GlobalStorage]):
        dataset = PygNodePropPredDataset(name="ogbn-products", root=str(root))

    data = dataset[0]
    graph = Data(edge_index=data.edge_index, num_nodes=data.num_nodes)
    splits = {name: nodes.reshape(-1) for name, nodes in dataset.get_idx_split().items()}
    return graph, splits


def seed_batches(
    nodes: torch.Tensor,
    *,
    batch_size: int,
    max_batches: int,
    shuffle: bool,
    seed: int,
) -> List[Tuple[int, torch.Tensor]]:
    """Select batch groups without changing the evaluation loader's grouping.

    Args:
        nodes: Official split indices in their loader order.
        batch_size: Archived seed batch size.
        max_batches: Maximum number of distinct batch groups to profile.
        shuffle: Whether to permute seed nodes, as the training loader does.
        seed: Local seed for batch selection; global RNG state is not touched.

    Returns:
        Selected (batch-group index, seed-node tensor) pairs, including partial
        final groups when selected.

    Raises:
        ValueError: If indices or sampling budgets are invalid.
    """
    if nodes.ndim != 1 or nodes.dtype != torch.long or nodes.numel() == 0:
        raise ValueError("Split nodes must be a nonempty rank-one int64 tensor.")

    if batch_size <= 0 or max_batches <= 0:
        raise ValueError("batch_size and max_batches must be positive.")

    generator = torch.Generator().manual_seed(seed)

    if shuffle:
        nodes = nodes[torch.randperm(nodes.numel(), generator=generator)]

    num_batches = (nodes.numel() + batch_size - 1) // batch_size
    indices = torch.randperm(num_batches, generator=generator)[:max_batches].tolist()
    return [(index, nodes[index * batch_size : (index + 1) * batch_size]) for index in indices]


def summarize(lengths: Sequence[int]) -> Dict[str, Union[int, float]]:
    """Summarize unpadded node counts using linearly interpolated quantiles.

    Args:
        lengths: Observed numbers of distinct nodes in sampled subgraphs.

    Returns:
        Count, mean, median, p90, minimum, and observed maximum in nodes.

    Raises:
        ValueError: If no positive integer observations are provided.
    """
    if len(lengths) == 0 or any(type(value) is not int or value <= 0 for value in lengths):
        raise ValueError("Expected nonempty positive integer context lengths.")

    values = np.asarray(lengths, dtype=np.int64)

    return {
        "count": len(lengths),
        "mean": float(np.mean(values)),
        "median": float(np.quantile(values, 0.5, method="linear")),
        "p90": float(np.quantile(values, 0.9, method="linear")),
        "min": int(np.min(values)),
        "observed_max": int(np.max(values)),
    }


def profile(
    sampler: NeighborSampler,
    splits: Mapping[str, torch.Tensor],
    *,
    config: Mapping[str, Any],
    seeds: Sequence[int],
    batches_per_split: int,
) -> Dict[str, Any]:
    """Profile sampler outputs directly, avoiding feature/edge filtering and padding.

    Args:
        sampler: The same NeighborSampler used internally by NeighborLoader.
        splits: Official split indices.
        config: Archived seed batch sizes and fanouts.
        seeds: Independent profiling seeds, not an exact replay of training RNG.
        batches_per_split: Maximum batches per split and profiling seed.

    Returns:
        Per-split pooled statistics, per-seed statistics, and raw observations.
        CPU RNG state is restored when each seed's measurements finish.
    """
    measurements: Dict[str, Any] = {}

    for split_index, name in enumerate(("train", "valid", "test")):
        batch_size = config["batch_size" if name == "train" else "inference_batch_size"]
        observations = []
        by_seed = {}

        for seed in seeds:
            sampling_seed = seed + 100_000 * split_index

            batches = seed_batches(
                splits[name],
                batch_size=batch_size,
                max_batches=batches_per_split,
                shuffle=name == "train",
                seed=sampling_seed,
            )

            counts = []

            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sampling_seed)

                for index, (group_index, nodes) in enumerate(batches):
                    output = sampler.sample_from_nodes(NodeSamplerInput(input_id=None, node=nodes))
                    count = int(output.node.numel())
                    counts.append(count)
                    observations.append(
                        {
                            "seed": seed,
                            "batch_group": group_index,
                            "seed_nodes": int(nodes.numel()),
                            "context_nodes": count,
                        }
                    )

                    if (index + 1) % 64 == 0 or index + 1 == len(batches):
                        print(
                            f"{name} seed {seed}: {index + 1}/{len(batches)} contexts",
                            flush=True,
                        )

            by_seed[str(seed)] = summarize(counts)

        measurements[name] = {
            "summary": summarize([row["context_nodes"] for row in observations]),
            "by_seed": by_seed,
            "observations": observations,
        }

    return measurements


def main() -> None:
    """Measure cached Products neighborhoods on CPU and write an auditable JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective-config", type=Path, required=True)
    parser.add_argument("--batches-per-split", type=int, default=256)
    parser.add_argument("--seeds", nargs="+", type=int, default=[52, 53, 54])
    parser.add_argument("--threads", type=int, default=4)

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=dataset_local_root_dir(dataset_name="ogbn-products", dataset_version="1.0", derived=False),
        help="Products cache root containing ogbn_products/processed.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=get_out_dir() / "analysis/products_context_lengths.json",
    )

    args = parser.parse_args()

    if args.threads <= 0 or args.batches_per_split <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("threads/batches must be positive and seeds must be unique.")

    config = sampling_config(path=args.effective_config)
    config["dataset_root_dir"] = str(args.dataset_root)
    torch.set_num_threads(args.threads)
    print("Loading existing Products topology and official splits on CPU...", flush=True)
    graph, splits = load_graph(config=config)
    print("Building the benchmark's neighbor sampler once...", flush=True)

    sampler = NeighborSampler(
        data=graph,
        num_neighbors=config["num_neighbors"],
        replace=False,
        disjoint=False,
        subgraph_type="directional",
    )

    measurements = profile(
        sampler=sampler,
        splits=splits,
        config=config,
        seeds=args.seeds,
        batches_per_split=args.batches_per_split,
    )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "effective_config": str(args.effective_config.resolve()),
        "effective_config_sha256": hashlib.sha256(args.effective_config.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_root_dir": config["dataset_root_dir"],
        "graph_nodes": graph.num_nodes,
        "graph_edges": graph.edge_index.shape[1],
        "batch_size": config["batch_size"],
        "inference_batch_size": config["inference_batch_size"],
        "num_neighbors": config["num_neighbors"],
        "seeds": args.seeds,
        "batches_per_split_per_seed": args.batches_per_split,
        "torch_version": str(torch.__version__),
        "pyg_version": torch_geometric.__version__,
        "definition": "Distinct sampled nodes per attention context, before chunk padding.",
        "qualification": (
            "Separate CPU sampler profile, not archived-run measurements; observed maxima are sample maxima."
        ),
        "measurements": measurements,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: value["summary"] for name, value in measurements.items()}, indent=2))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
