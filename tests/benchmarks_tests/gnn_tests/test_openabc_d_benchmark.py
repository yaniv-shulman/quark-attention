import importlib
import io
import pickle
import sys
import zipfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import ClassVar, List, Optional, Tuple

import pytest
import torch
from pytest_mock import MockerFixture
from torch_geometric.data import Batch, Data  # type: ignore[import-untyped]

from quark_attention.benchmarks.gnn.common.run_graph_prop import DynamicBatchSampler
from quark_attention.benchmarks.gnn.common.train import (
    resolve_min_steps_between_validations,
)
from quark_attention.benchmarks.gnn.models.openabc_d_custom_reformer import (
    GraphReformerOpenABCD,
)
from quark_attention.benchmarks.gnn.openabc_d_data import (
    OpenABCDFeatureConfig,
    _apply_graph_size_cache,
    _graph_size_cache_path,
    _legacy_data_to_current_data,
    _records_with_graph_size,
    _write_graph_size_cache,
    build_openabc_d_node_features,
    discover_openabc_d_records,
    load_openabc_d_datasets,
    metric_dict_for_predictions,
    parse_openabc_graph_id,
    split_openabc_d_records,
    topological_levels,
)
from quark_attention.benchmarks.gnn.run_scripts import run_openabc_d_ml_ready_exp as openabc_runner
from quark_attention.benchmarks.gnn.run_scripts.run_openabc_d_ml_ready_exp import (
    _effective_openabc_d_config,
    _materialize_openabc_d_processed_caches,
    get_experiment_config,
    run_single_openabc_d_experiment,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigQuarkAttention,
)


class _OpenABCDLoaderConfigDefaults:
    """Explicit OpenABC-D loader settings shared by local test configs."""

    target_names: ClassVar[Tuple[str, ...]] = ("node_count", "delay")
    posenc_type: ClassVar[str] = "topological"
    random_walk_pe_steps: ClassVar[int] = 16
    laplacian_pe_dim: ClassVar[int] = 16
    laplacian_pe_max_nodes: ClassVar[int] = 5_000
    split_mode: ClassVar[str] = "design_holdout"
    split_seed: ClassVar[int] = 52
    min_nodes_per_graph: ClassVar[Optional[int]] = None
    max_nodes_per_graph: ClassVar[Optional[int]] = None
    max_graphs: ClassVar[Optional[int]] = None
    max_graphs_per_design: ClassVar[Optional[int]] = None
    graph_metadata_num_workers: ClassVar[int] = 0
    graph_metadata_batch_size: ClassVar[int] = 256


class _CountingDataset:
    """Tiny dataset that records which indices were materialized."""

    def __init__(self, length: int, *, cached_items: Optional[int] = None) -> None:
        """
        Args:
            length: Number of synthetic items exposed by the dataset.
            cached_items: Optional number of items reported as already cached.
        """
        self.length = length
        self.cached_items = cached_items
        self.seen_indices: List[int] = []

    def __len__(self) -> int:
        """
        Returns:
             Number of synthetic items.
        """
        return self.length

    def __getitem__(self, index: int) -> int:
        """
        Args:
            index: Synthetic item index.

        Returns:
            The requested index.
        """
        self.seen_indices.append(index)
        return index

    def processed_cache_completion(self) -> Tuple[int, int]:
        """
        Returns:
            Tuple `(existing_count, total_count)` for this synthetic dataset.
        """
        if self.cached_items is None:
            return 0, self.length

        return self.cached_items, self.length


def _tiny_openabc_graph(num_nodes: int, *, with_x: bool = False) -> Data:
    edge_index = torch.tensor(
        [
            [0, 0, 1, 2, 2],
            [1, 2, 3, 3, 4],
        ],
        dtype=torch.long,
    )
    edge_index = edge_index[:, edge_index[0] < num_nodes]
    edge_index = edge_index[:, edge_index[1] < num_nodes]
    data = Data(
        edge_index=edge_index,
        edge_attr=torch.ones(edge_index.shape[1], 1),
        node_type=torch.arange(num_nodes, dtype=torch.long) % 3,
        num_nodes=num_nodes,
    )

    if with_x:
        data.x = torch.arange(num_nodes, dtype=torch.float).view(-1, 1)

    return data


def test_resolve_min_steps_between_validations_defaults_to_fraction() -> None:
    class Config:
        min_steps_between_validations = None
        min_steps_between_validations_fraction = 0.25

    assert (
        resolve_min_steps_between_validations(
            experiment_config=Config(),
            validate_every_steps=2_000,
        )
        == 500
    )


def test_resolve_min_steps_between_validations_uses_explicit_value() -> None:
    class Config:
        min_steps_between_validations = 123
        min_steps_between_validations_fraction = 0.25

    assert (
        resolve_min_steps_between_validations(
            experiment_config=Config(),
            validate_every_steps=2_000,
        )
        == 123
    )


def test_resolve_min_steps_between_validations_rejects_negative_values() -> None:
    class Config:
        min_steps_between_validations = None
        min_steps_between_validations_fraction = -0.1

    with pytest.raises(ValueError, match="fraction"):
        resolve_min_steps_between_validations(
            experiment_config=Config(),
            validate_every_steps=2_000,
        )


def test_openabc_processed_cache_materialization_touches_every_split_item_when_incomplete() -> None:
    datasets = {
        "train": _CountingDataset(length=2),
        "valid": _CountingDataset(length=1),
        "test": _CountingDataset(length=3),
    }

    _materialize_openabc_d_processed_caches(
        datasets=datasets,
        disable_tqdm=True,
    )

    assert datasets["train"].seen_indices == [0, 1]
    assert datasets["valid"].seen_indices == [0]
    assert datasets["test"].seen_indices == [0, 1, 2]


def test_openabc_processed_cache_materialization_skips_complete_cache() -> None:
    datasets = {
        "train": _CountingDataset(length=2, cached_items=2),
        "valid": _CountingDataset(length=1, cached_items=1),
        "test": _CountingDataset(length=3, cached_items=3),
    }

    _materialize_openabc_d_processed_caches(
        datasets=datasets,
        disable_tqdm=True,
    )

    assert datasets["train"].seen_indices == []
    assert datasets["valid"].seen_indices == []
    assert datasets["test"].seen_indices == []


def _write_real_layout_openabc_dataset(
    root: Path,
    *,
    include_syn_vec: bool = True,
    include_statistics: bool = True,
) -> None:
    processed = root / "OPENABC2_DATASET" / "processed"
    processed.mkdir(parents=True)
    stats = {
        "design_a": [
            [50, 60, 70],
            [40, 50, 60],
            [2, 3, 4],
            [10.0, 11.0, 12.0],
            [1.5, 1.75, 2.0],
        ],
        "design_b": [
            [80, 90, 100],
            [70, 80, 90],
            [4, 5, 6],
            [20.0, 21.0, 22.0],
            [2.5, 2.75, 3.0],
        ],
        "design_c": [
            [110, 120, 130],
            [100, 110, 120],
            [7, 8, 9],
            [30.0, 31.0, 32.0],
            [3.5, 3.75, 4.0],
        ],
    }

    for design_name in stats:
        for recipe_id in range(3):
            name = f"{design_name}_syn{recipe_id}_step0.pt"
            buffer = io.BytesIO()
            graph = _tiny_openabc_graph(5 + recipe_id)

            if include_syn_vec:
                graph.synVec = torch.tensor(
                    [float(recipe_id), float(recipe_id + 1), 1.0],
                    dtype=torch.float,
                )

            torch.save(graph, buffer)

            with zipfile.ZipFile(
                processed / f"{name}.zip",
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
            ) as archive:
                archive.writestr(name, buffer.getvalue())

    if include_statistics:
        with (root / "OPENABC2_DATASET" / "synthesisStatistics.pickle").open("wb") as handle:
            pickle.dump(stats, handle)


def _tiny_quark_config(
    *,
    detach_samples: bool = True,
) -> ConfigCustomReformerEncoder:
    quark_config = ConfigQuarkAttention(
        attention_bucket_routing_loss_weight=0.25,
        num_bits=2,
        num_samples=8,
        min_samples_per_batch_item=2,
        encoder_dropout_prob=0.0,
        quark_auxiliary_detach_samples=detach_samples,
    )
    attention_config = ConfigAttention(
        attn_head_size=8,
        attn_chunk_length=4,
        attn_probs_dropout_prob=0.0,
        num_attn_heads=2,
        config_bucket_attention=ConfigBucketAttention(
            num_chunks_before=0,
            num_chunks_after=0,
            config_quark_attention=quark_config,
        ),
    )
    return ConfigCustomReformerEncoder(
        attn_layers=["quark"],
        chunk_size_feed_forward=0,
        feed_forward_size=32,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=16,
        layer_norm_eps=1e-12,
        max_sequence_length=16,
        config_attention=attention_config,
    )


@pytest.mark.parametrize(("validate_every_steps", "best_kind"), [(None, "epoch"), (1, "step")])
def test_openabc_runner_persists_final_best_checkpoint(
    tmp_path: Path,
    mocker: MockerFixture,
    validate_every_steps: int | None,
    best_kind: str,
) -> None:
    """Keep the selected weights and validation metadata through final persistence."""
    dataset_root = tmp_path / "dataset"
    _write_real_layout_openabc_dataset(dataset_root)
    config = get_experiment_config(
        [
            "--num-epochs",
            "1",
            "--disable-early-stopping",
            "--num-workers",
            "0",
            "--graph-metadata-num-workers",
            "0",
            "--max-nodes-per-batch",
            "128",
            "--disable-tensorboard",
            "--disable-tqdm",
        ]
    )
    config.dataset_root_dir = dataset_root
    config.reformer_config = _tiny_quark_config()
    config.validate_every_steps = validate_every_steps
    checkpoint_path = tmp_path / "best.pt"
    saves = mocker.spy(openabc_runner, "save_best_model_checkpoint")
    setup = mocker.Mock()
    setup.attach_mock(mocker.spy(openabc_runner, "load_openabc_d_datasets"), "load")
    setup.attach_mock(mocker.spy(openabc_runner, "_materialize_openabc_d_processed_caches"), "cache")
    setup.attach_mock(mocker.spy(openabc_runner, "_make_loaders"), "loaders")
    setup.attach_mock(mocker.Mock(return_value=0.0), "wall_clock")
    mocker.patch.object(openabc_runner, "time", SimpleNamespace(time=setup.wall_clock, perf_counter=perf_counter))
    evaluations = mocker.spy(openabc_runner, "eval_epoch")

    result = run_single_openabc_d_experiment(
        experiment_dir=tmp_path,
        experiment_config=config,
        device=torch.device("cpu"),
        best_model_checkpoint_path=checkpoint_path,
    )

    assert [call[0] for call in setup.mock_calls] == ["load", "cache", "loaders", "wall_clock", "wall_clock"]
    assert result["optimizer_steps"] == 1
    assert result["validation_passes"] == 1
    assert saves.call_count == 2
    saved = torch.load(checkpoint_path, weights_only=True)
    assert saved["metadata"]["best_epoch"] == 1
    assert saved["metadata"]["global_step"] == 1
    assert saved["metadata"]["best_validation_kind"] == best_kind
    assert saved["metadata"]["best_val_metric"] == result["val_mean_normalized_mae"]
    weights_at_validation = saves.call_args_list[0].kwargs["model_state_dict"]
    assert saved["model_state_dict"].keys() == weights_at_validation.keys()
    for name, weight in saved["model_state_dict"].items():
        torch.testing.assert_close(weight, weights_at_validation[name], rtol=0, atol=0, equal_nan=True)

    valid_call, test_call = evaluations.call_args_list
    assert valid_call.kwargs["prefix"] == "valid"
    assert test_call.kwargs["prefix"] == "test"
    assert test_call.kwargs["model"] is not valid_call.kwargs["model"]
    for name, weight in test_call.kwargs["model"].named_parameters():
        torch.testing.assert_close(weight, weights_at_validation[name], rtol=0, atol=0)


def test_parse_openabc_graph_id() -> None:
    assert parse_openabc_graph_id("aes_core_17_0.pt") == ("aes_core", "17", "0")


def test_openabc_d_ml_ready_loader_parses_graphs_labels_and_records(
    tmp_path,
) -> None:
    _write_real_layout_openabc_dataset(tmp_path)
    records = discover_openabc_d_records(
        dataset_root_dir=tmp_path,
        target_names=("node_count", "delay"),
    )

    assert len(records) == 9
    assert records[0].target.shape == (2,)
    assert not hasattr(records[0], "recipe_features")


def test_openabc_d_real_ml_ready_layout_parses_nested_graph_zips_and_statistics(
    tmp_path,
) -> None:
    _write_real_layout_openabc_dataset(tmp_path)
    records = discover_openabc_d_records(
        dataset_root_dir=tmp_path,
        target_names=("node_count", "delay"),
    )

    assert len(records) == 9
    assert records[0].graph_path.name.endswith(".pt.zip")
    assert records[0].design_name.startswith("design_")
    assert records[0].recipe_id in {"0", "1", "2"}
    assert torch.equal(records[0].target, torch.tensor([50.0, 1.5]))


def test_openabc_d_dataset_uses_graph_synvec_recipe_features(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    datasets, info = load_openabc_d_datasets(Config)
    sample = datasets["train"][0]
    recipe_id = int(datasets["train"].records[0].recipe_id)

    assert info.recipe_feature_dim == 3
    assert datasets["train"].records[0].graph_num_nodes is not None
    assert datasets["train"].records[0].graph_num_edges is not None
    assert sample.recipe_features.shape == (1, 3)
    assert torch.equal(
        sample.recipe_features.view(-1),
        torch.tensor([float(recipe_id), float(recipe_id + 1), 1.0]),
    )


def test_openabc_d_legacy_conversion_drops_optional_design_metadata() -> None:
    legacy = _tiny_openabc_graph(5, with_x=True)
    legacy.__dict__["desName"] = ["design_a"]
    legacy.__dict__["node_id"] = torch.arange(5)

    current = _legacy_data_to_current_data(legacy)

    assert not hasattr(current, "design_name_index")
    assert not hasattr(current, "desName")
    assert not hasattr(current, "node_id")
    assert current.x is not None
    assert current.edge_index.shape[0] == 2


def test_openabc_d_loader_fails_without_ml_ready_statistics(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path, include_statistics=False)

    with pytest.raises(FileNotFoundError, match="synthesisStatistics"):
        discover_openabc_d_records(
            dataset_root_dir=tmp_path,
            target_names=("node_count", "delay"),
        )


def test_openabc_d_dataset_fails_without_graph_synvec(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path, include_syn_vec=False)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    with pytest.raises(ValueError, match="synVec"):
        load_openabc_d_datasets(Config)


def test_design_holdout_split_has_no_design_overlap(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)
    records = discover_openabc_d_records(
        dataset_root_dir=tmp_path,
        target_names=("node_count", "delay"),
    )
    splits = split_openabc_d_records(records=records, split_seed=52)
    split_designs = {split: {records[index].design_name for index in indices} for split, indices in splits.items()}

    assert split_designs["train"].isdisjoint(split_designs["valid"])
    assert split_designs["train"].isdisjoint(split_designs["test"])
    assert split_designs["valid"].isdisjoint(split_designs["test"])


def test_target_normalization_and_denormalization_are_correct(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_mode = "design_holdout"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    datasets, info = load_openabc_d_datasets(Config)
    sample = datasets["train"][0]
    denormalized = sample.y.view(-1) * info.target_std + info.target_mean

    assert torch.allclose(denormalized, sample.raw_y.view(-1), atol=1e-5)


def test_engineered_features_work_with_and_without_original_x() -> None:
    without_x = build_openabc_d_node_features(
        _tiny_openabc_graph(5, with_x=False),
        OpenABCDFeatureConfig(posenc_type="topological"),
    )
    with_x = build_openabc_d_node_features(
        _tiny_openabc_graph(5, with_x=True),
        OpenABCDFeatureConfig(posenc_type="topological"),
    )

    assert without_x.shape[0] == 5
    assert with_x.shape[0] == 5
    assert with_x.shape[1] == without_x.shape[1] + 1
    assert torch.isfinite(without_x).all()
    assert torch.isfinite(with_x).all()


def test_node_type_features_have_fixed_openabc_width() -> None:
    graph_with_two_types = _tiny_openabc_graph(4)
    graph_with_two_types.node_type = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    graph_with_three_types = _tiny_openabc_graph(4)
    graph_with_three_types.node_type = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    two_type_features = build_openabc_d_node_features(
        graph_with_two_types,
        OpenABCDFeatureConfig(posenc_type="topological"),
    )
    three_type_features = build_openabc_d_node_features(
        graph_with_three_types,
        OpenABCDFeatureConfig(posenc_type="topological"),
    )

    assert two_type_features.shape == three_type_features.shape


def test_topological_features_are_deterministic() -> None:
    graph = _tiny_openabc_graph(5)
    first = topological_levels(graph.edge_index, num_nodes=5)
    second = topological_levels(graph.edge_index, num_nodes=5)

    assert torch.equal(first, second)
    assert first.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0]


def test_size_filters_are_explicit(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = 6
        max_graphs = None
        max_graphs_per_design = None

    _, info = load_openabc_d_datasets(Config)

    assert info.graph_count_before_filtering == 9
    assert info.graph_count_after_filtering == 6


def test_size_filters_use_input_graph_nodes_not_target_node_count(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = 7
        max_graphs = None
        max_graphs_per_design = None

    _, info = load_openabc_d_datasets(Config)

    assert info.graph_count_before_filtering == 9
    assert info.graph_count_after_filtering == 9
    assert info.split_node_stats["train"]["max"] <= 7.0


def test_size_filters_do_not_depend_on_target_order(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("delay",)
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = 6
        max_graphs = None
        max_graphs_per_design = None

    _, info = load_openabc_d_datasets(Config)

    assert info.graph_count_before_filtering == 9
    assert info.graph_count_after_filtering == 6


def test_dynamic_batching_works_on_variable_size_openabc_graphs(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    datasets, _ = load_openabc_d_datasets(Config)
    sampler = DynamicBatchSampler(
        datasets["train"],
        max_num=16,
        shuffle=False,
        sort_by_num_nodes=True,
        sort_descending=True,
    )
    batches = list(sampler)

    assert batches
    assert all(sum(datasets["train"][idx].num_nodes for idx in batch) <= 16 for batch in batches)


def test_dynamic_batch_sampler_uses_precomputed_node_counts_without_loading_items() -> None:
    class CountingDataset:
        def __init__(self) -> None:
            self.getitem_calls = 0

        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> Data:
            self.getitem_calls += 1
            return Data(num_nodes=[10, 50, 20, 5][index])

    dataset = CountingDataset()
    sampler = DynamicBatchSampler(
        dataset,
        max_num=64,
        shuffle=True,
        sort_by_num_nodes=True,
        sort_descending=True,
        num_nodes=[10, 50, 20, 5],
    )

    assert dataset.getitem_calls == 0
    assert list(sampler) == [[1], [2, 0, 3]]
    assert dataset.getitem_calls == 0


def test_dynamic_batch_sampler_respects_padded_node_cap() -> None:
    graphs = [Data(num_nodes=12), Data(num_nodes=4), Data(num_nodes=4)]
    sampler = DynamicBatchSampler(
        graphs,
        max_num=20,
        max_padded_num=16,
        shuffle=False,
        sort_by_num_nodes=False,
    )

    assert list(sampler) == [[0], [1, 2]]
    assert len(sampler) == 2


def test_dynamic_batch_sampler_length_accounts_for_padded_node_cap() -> None:
    graphs = [
        Data(num_nodes=120),
        Data(num_nodes=90),
        Data(num_nodes=50),
        Data(num_nodes=50),
    ]
    sampler = DynamicBatchSampler(
        graphs,
        max_num=200,
        max_padded_num=120,
        shuffle=True,
        sort_by_num_nodes=True,
        sort_descending=True,
        sort_num_nodes_jitter_std=50.0,
    )

    assert len(sampler) == 3


def test_openabc_graph_size_cache_round_trip(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)
    dataset_root = tmp_path / "OPENABC2_DATASET"
    records = discover_openabc_d_records(
        dataset_root_dir=dataset_root,
        target_names=("node_count", "delay"),
    )
    sized_records = _records_with_graph_size(records[:3], num_workers=0)

    _write_graph_size_cache(sized_records, dataset_root_dir=dataset_root)

    assert _graph_size_cache_path(dataset_root).exists()

    fresh_records = discover_openabc_d_records(
        dataset_root_dir=dataset_root,
        target_names=("node_count", "delay"),
    )
    cached_records = _apply_graph_size_cache(
        fresh_records[:3],
        dataset_root_dir=dataset_root,
    )

    assert [record.graph_num_nodes for record in cached_records] == [record.graph_num_nodes for record in sized_records]
    assert [record.graph_num_edges for record in cached_records] == [record.graph_num_edges for record in sized_records]
    assert [record.graph_raw_node_feature_dim for record in cached_records] == [
        record.graph_raw_node_feature_dim for record in sized_records
    ]


def test_openabc_d_model_forward_and_backward(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    datasets, info = load_openabc_d_datasets(Config)
    batch = Batch.from_data_list([datasets["train"][0], datasets["train"][1]])
    model = GraphReformerOpenABCD(
        reformer_config=_tiny_quark_config(detach_samples=True),
        node_feature_dim=info.num_node_features,
        recipe_feature_dim=info.recipe_feature_dim,
        num_targets=len(info.target_names),
    )
    pred, encoder_outputs = model(batch)
    loss = torch.nn.functional.mse_loss(pred, batch.y)
    loss = loss + 0.25 * encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]
    loss.backward()

    assert pred.shape == (2, 2)
    assert torch.isfinite(pred).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_metric_dict_reports_denormalized_values(tmp_path) -> None:
    _write_real_layout_openabc_dataset(tmp_path)

    class Config(_OpenABCDLoaderConfigDefaults):
        dataset_root_dir = tmp_path
        target_names = ("node_count", "delay")
        posenc_type = "topological"
        split_seed = 52
        min_nodes_per_graph = None
        max_nodes_per_graph = None
        max_graphs = None
        max_graphs_per_design = None

    _, info = load_openabc_d_datasets(Config)
    y_true = torch.zeros(3, 2)
    y_pred = torch.ones(3, 2)
    metrics = metric_dict_for_predictions(
        y_true_normalized=y_true,
        y_pred_normalized=y_pred,
        dataset_info=info,
        prefix="valid",
    )

    assert metrics["valid_mean_normalized_mae"] == 1.0
    assert "valid_node_count_mae" in metrics
    assert "valid_delay_rmse" in metrics


@pytest.mark.parametrize(
    ("config_name", "attention_type"),
    [
        ("openabc_d_quark", "quark"),
        ("openabc_d_lsh", "lsh"),
        ("openabc_d_performer", "performer"),
        ("openabc_d_linear_transformer", "linear_transformer"),
        ("openabc_d_efficient_attention", "efficient_attention"),
        ("openabc_d_isab", "isab"),
    ],
)
def test_openabc_d_attention_config_imports(
    monkeypatch,
    tmp_path,
    config_name: str,
    attention_type: str,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "datasets"))
    module_path = f"quark_attention.benchmarks.gnn.configs.openabc_d.{config_name}"
    package_prefix = "quark_attention.benchmarks.gnn.configs.openabc_d"

    for loaded_module in list(sys.modules):
        if loaded_module.startswith(package_prefix):
            sys.modules.pop(loaded_module, None)

    cfg = importlib.import_module(module_path)

    assert cfg.posenc_type == "topological"
    assert cfg.split_mode == "design_holdout"
    assert "design_holdout" in cfg.experiment_base_name
    assert cfg.max_nodes_per_graph == 140_000
    assert cfg.max_nodes_per_batch == 140_000
    assert cfg.dataloader_pin_memory is True
    assert cfg.dataloader_persistent_workers is True
    assert cfg.dataloader_prefetch_factor == 2
    assert cfg.disable_tqdm is False
    assert cfg.experiments_dir is None
    assert cfg.dataset_root_dir == (tmp_path / "datasets" / "raw" / "openabc-d-ml-ready" / "1.0")
    assert cfg.reformer_config.config_attention is not None
    assert set(cfg.reformer_config.attn_layers) == {attention_type}

    bucket_config = cfg.reformer_config.config_attention.config_bucket_attention

    if attention_type in {"quark", "lsh"}:
        assert bucket_config is not None
        assert bucket_config.num_chunks_before == 1
        assert bucket_config.num_chunks_after == 1
    else:
        assert bucket_config is None

    if attention_type == "quark":
        assert bucket_config is not None
        quark_config = bucket_config.config_quark_attention
        assert quark_config.quark_auxiliary_detach_samples is False
        assert quark_config.quark_attention_backend == "sorted_chunk_plus_chunk_summary"
    elif attention_type == "lsh":
        assert cfg.reformer_config.max_sequence_length == 140_000
        assert bucket_config is not None
        assert bucket_config.config_lsh_attention is not None
        assert bucket_config.config_lsh_attention.num_buckets == [32, 32]


def test_openabc_d_cli_uses_single_batch_node_budget(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_openabc_d_ml_ready_exp",
            "--config",
            "openabc_d.openabc_d_quark",
            "--max-nodes-per-batch",
            "140000",
        ],
    )
    package_prefix = "quark_attention.benchmarks.gnn.configs.openabc_d"

    for loaded_module in list(sys.modules):
        if loaded_module.startswith(package_prefix):
            sys.modules.pop(loaded_module, None)

    cfg = get_experiment_config()

    assert cfg.max_nodes_per_batch == 140_000


def test_openabc_d_effective_config_materializes_inherited_base_values(
    monkeypatch,
    tmp_path,
) -> None:
    """
    Verify persisted OpenABC-D config includes inherited base values.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary dataset root.
    """
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "datasets"))
    module_path = "quark_attention.benchmarks.gnn.configs.openabc_d.openabc_d_quark"
    package_prefix = "quark_attention.benchmarks.gnn.configs.openabc_d"

    for loaded_module in list(sys.modules):
        if loaded_module.startswith(package_prefix):
            sys.modules.pop(loaded_module, None)

    cfg = importlib.import_module(module_path)
    cfg.patience = 6
    cfg.patience_delta = 1e-4
    cfg.patience_min_epochs = None
    cfg.patience_min_epoch_fraction = 0.4

    effective_config = _effective_openabc_d_config(
        experiment_config=cfg,
        run_id=2,
        seed=53,
    )

    assert effective_config["learning_rate"] == cfg.learning_rate
    assert effective_config["loss_function_type"] == cfg.loss_function_type
    assert effective_config["max_nodes_per_batch"] == cfg.max_nodes_per_batch
    assert effective_config["dataloader_pin_memory"] == cfg.dataloader_pin_memory
    assert effective_config["dataloader_persistent_workers"] == cfg.dataloader_persistent_workers
    assert effective_config["dataloader_prefetch_factor"] == cfg.dataloader_prefetch_factor
    assert effective_config["disable_tqdm"] == cfg.disable_tqdm
    assert effective_config["run_id"] == 2
    assert effective_config["run_seed"] == 53
    assert effective_config["reformer_config"] is cfg.reformer_config
    assert effective_config["config_quark_attention"] is cfg.config_quark_attention
