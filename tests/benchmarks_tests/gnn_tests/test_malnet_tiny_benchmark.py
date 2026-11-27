import importlib
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pytest_mock import MockerFixture
from torch_geometric.data import Batch, Data  # type: ignore[import-untyped]

from quark_attention.benchmarks.gnn.common.run_graph_prop import DynamicBatchSampler
from quark_attention.benchmarks.gnn.malnet_tiny_data import (
    MalNetTinyDatasetInfo,
    MalNetTinyFeatureConfig,
    _feature_cache_path,
    _valid_feature_cache,
    build_node_features,
    engineered_node_features,
    load_malnet_tiny_datasets,
)
from quark_attention.benchmarks.gnn.models.malnet_tiny_custom_reformer import (
    GraphReformerMalNetTiny,
)
from quark_attention.benchmarks.gnn.run_scripts import run_malnet_tiny_exp as malnet_runner
from quark_attention.benchmarks.gnn.run_scripts.run_malnet_tiny_exp import (
    get_experiment_config,
    graph_reformer_malnet_tiny_model_factory,
    run_single_malnet_tiny_experiment,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigLshAttention,
    ConfigQuarkAttention,
)


def _tiny_malnet_graph(num_nodes: int, label: int = 0, with_x: bool = False) -> Data:
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 3],
            [1, 0, 2, 3, 1],
        ],
        dtype=torch.long,
    )
    edge_index = edge_index[:, edge_index[0] < num_nodes]
    edge_index = edge_index[:, edge_index[1] < num_nodes]
    data = Data(
        edge_index=edge_index,
        y=torch.tensor([label], dtype=torch.long),
        num_nodes=num_nodes,
    )

    if with_x:
        data.x = torch.arange(num_nodes, dtype=torch.float).view(-1, 1)

    return data


def _tiny_quark_config(
    *,
    detach_samples: bool = True,
    min_samples_per_batch_item: int = 2,
) -> ConfigCustomReformerEncoder:
    quark_config = ConfigQuarkAttention(
        attention_bucket_routing_loss_weight=0.25,
        num_bits=2,
        num_samples=8,
        min_samples_per_batch_item=min_samples_per_batch_item,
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


def test_malnet_runner_excludes_setup_and_checkpoint_io_from_epoch_timings(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    """Exercise packing, training, and best-model reload with an instrumented clock."""
    datasets = {
        split: [_tiny_malnet_graph(5, label=0, with_x=True), _tiny_malnet_graph(7, label=1, with_x=True)]
        for split in ("train", "valid", "test")
    }
    info = MalNetTinyDatasetInfo(
        num_classes=2,
        num_node_features=1,
        split_sizes={split: 2 for split in datasets},
        split_node_stats={split: {"mean": 6.0, "max": 7.0} for split in datasets},
        split_edge_stats={split: {"mean": 5.0, "max": 5.0} for split in datasets},
    )
    config = get_experiment_config(["--num-epochs", "1", "--disable-tensorboard", "--disable-tqdm"])
    config.reformer_config = _tiny_quark_config()
    config.max_nodes_per_batch = 16
    now = 0.0

    def load_dataset(*, experiment_config: object) -> tuple[dict[str, list[Data]], MalNetTinyDatasetInfo]:
        """Simulate cache-loading overhead and provide tiny real graph batches."""
        nonlocal now
        assert experiment_config is config
        now += 101.0
        return datasets, info

    original_train = malnet_runner.train_epoch
    original_save = malnet_runner.save_best_model_checkpoint

    def train_with_clock(**kwargs: Any) -> float:
        """Add elapsed time to the real training epoch."""
        nonlocal now
        now += 7.0
        return original_train(**kwargs)

    def evaluate_with_clock(**_kwargs: Any) -> dict[str, float]:
        """Return fixed metrics so validation deterministically selects a checkpoint."""
        nonlocal now
        now += 11.0
        return {"acc": 0.75}

    def save_with_clock(**kwargs: Any) -> None:
        """Account for persistence separately from train and validation times."""
        nonlocal now
        now += 17.0
        original_save(**kwargs)

    mocker.patch.object(malnet_runner, "time", SimpleNamespace(time=lambda: now, perf_counter=lambda: now))
    mocker.patch.object(malnet_runner, "load_malnet_tiny_datasets", side_effect=load_dataset)
    training = mocker.patch.object(malnet_runner, "train_epoch", side_effect=train_with_clock)
    evaluation = mocker.patch.object(malnet_runner, "eval_epoch", side_effect=evaluate_with_clock)
    save = mocker.patch.object(malnet_runner, "save_best_model_checkpoint", side_effect=save_with_clock)
    checkpoint_path = tmp_path / "best.pt"
    with torch.random.fork_rng(devices=[]):
        result = run_single_malnet_tiny_experiment(
            experiment_dir=tmp_path,
            experiment_config=config,
            device=torch.device("cpu"),
            best_model_checkpoint_path=checkpoint_path,
        )

    assert result["wall_time_seconds"] == 35.0
    assert result["train_epoch_time_avg_seconds"] == 7.0
    assert result["validation_epoch_time_avg_seconds"] == 11.0
    assert result["epochs_trained"] == 1
    assert result["val_acc"] == result["test_acc"] == 0.75
    train_loader = training.call_args.kwargs["train_loader"]
    assert train_loader.batch_sampler.pad_to_multiple == 4
    assert train_loader.batch_sampler.generator is not None
    valid_call, test_call = evaluation.call_args_list
    assert valid_call.kwargs["loader"].dataset is datasets["valid"]
    assert test_call.kwargs["loader"].dataset is datasets["test"]
    assert test_call.kwargs["model"] is not valid_call.kwargs["model"]
    assert test_call.kwargs["loader"].batch_sampler.generator is None

    assert save.call_count == 2
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["metadata"]["best_epoch"] == 1
    assert checkpoint["metadata"]["global_step"] == 1
    for name, weight in test_call.kwargs["model"].named_parameters():
        torch.testing.assert_close(weight, checkpoint["model_state_dict"][name], rtol=0, atol=0)


def _tiny_attention_config(attention_type: str) -> ConfigCustomReformerEncoder:
    if attention_type == "quark":
        return _tiny_quark_config(detach_samples=True)

    config_bucket_attention = None
    if attention_type == "lsh":
        config_bucket_attention = ConfigBucketAttention(
            num_chunks_before=0,
            num_chunks_after=0,
            config_lsh_attention=ConfigLshAttention(num_buckets=4, num_hashes=1),
        )

    attention_config = ConfigAttention(
        attn_head_size=8,
        attn_chunk_length=4,
        attn_probs_dropout_prob=0.0,
        num_attn_heads=2,
        config_bucket_attention=config_bucket_attention,
    )
    return ConfigCustomReformerEncoder(
        attn_layers=[attention_type],
        chunk_size_feed_forward=0,
        feed_forward_size=32,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=16,
        layer_norm_eps=1e-12,
        max_sequence_length=16,
        config_attention=attention_config,
    )


def test_malnet_tiny_dataset_import_smoke_is_explicitly_enabled(tmp_path) -> None:
    if os.environ.get("QUARK_TEST_MALNET_TINY_DATA") != "1":
        pytest.skip("Set QUARK_TEST_MALNET_TINY_DATA=1 to run dataset download smoke.")

    from torch_geometric.datasets import MalNetTiny  # type: ignore[import-untyped]

    dataset = MalNetTiny(root=str(tmp_path / "malnet"), split="train")
    assert len(dataset) > 0
    assert dataset[0].num_nodes is not None


def test_engineered_features_work_without_existing_x() -> None:
    data = _tiny_malnet_graph(num_nodes=4, with_x=False)
    features = engineered_node_features(data)

    assert features.shape == (4, 10)
    assert features.dtype == torch.float
    assert torch.isfinite(features).all()
    assert torch.all(features[:, 0] == 1.0)


def test_engineered_features_append_existing_x() -> None:
    data = _tiny_malnet_graph(num_nodes=4, with_x=True)
    features = engineered_node_features(data)

    assert features.shape == (4, 11)
    assert torch.equal(features[:, :1], data.x)
    assert torch.isfinite(features).all()


def test_positional_encoding_can_be_disabled() -> None:
    data = _tiny_malnet_graph(num_nodes=4, with_x=False)
    features = build_node_features(
        data,
        MalNetTinyFeatureConfig(posenc_type="none"),
    )

    assert features.shape == (4, 10)
    assert torch.isfinite(features).all()


def test_malnet_feature_cache_path_includes_version(tmp_path) -> None:
    cache_path = _feature_cache_path(
        dataset_root_dir=tmp_path,
        split="train",
        feature_config=MalNetTinyFeatureConfig(posenc_type="none"),
    )

    assert cache_path.name.startswith("malnet_features_v3_train_features")


def test_malnet_feature_cache_validation_rejects_stale_shapes() -> None:
    dataset = [Data(num_nodes=2), Data(num_nodes=4)]
    valid_features = [torch.zeros(2, 3), torch.ones(4, 3)]
    mismatched_rows = [torch.zeros(2, 3), torch.ones(9, 3)]
    mismatched_width = [torch.zeros(2, 3), torch.ones(4, 4)]
    wrong_type = [torch.zeros(2, 3), "not a tensor"]

    assert _valid_feature_cache(valid_features, dataset=dataset)
    assert not _valid_feature_cache(valid_features[:1], dataset=dataset)
    assert not _valid_feature_cache(mismatched_rows, dataset=dataset)
    assert not _valid_feature_cache(mismatched_width, dataset=dataset)
    assert not _valid_feature_cache(wrong_type, dataset=dataset)
    assert not _valid_feature_cache({"features": valid_features}, dataset=dataset)


def test_malnet_loader_compacts_ids_before_features_and_filtering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw_graph = Data(
        edge_index=torch.tensor([[2, 9, 5, 2, 5], [9, 2, 5, 9, 2]]),
        y=torch.tensor([1]),
        num_nodes=10,
    )

    class RawSplit(list[Data]):
        num_classes = 5

    def load_raw_split(*, root: str, split: str) -> RawSplit:
        assert root == str(tmp_path)
        assert split in ("train", "val", "test")
        return RawSplit([raw_graph])

    monkeypatch.setattr(
        "quark_attention.benchmarks.gnn.malnet_tiny_data.MalNetTiny",
        load_raw_split,
    )
    config = SimpleNamespace(
        dataset_root_dir=tmp_path,
        max_graphs=None,
        min_nodes_per_graph=None,
        max_nodes_per_graph=3,
        posenc_type="random_walk",
        random_walk_pe_steps=4,
        append_posenc_to_x=True,
    )

    datasets, info = load_malnet_tiny_datasets(experiment_config=config)

    assert info.split_sizes == {"train": 1, "valid": 1, "test": 1}
    assert info.split_node_stats["train"] == {"mean": 3.0, "max": 3.0}
    graph = datasets["train"][0]
    assert graph.num_nodes == 3
    assert graph.x.shape == (3, 14)
    assert torch.equal(graph.y, raw_graph.y)
    expected_edges = torch.tensor([[0, 2, 1, 0, 1], [2, 0, 1, 2, 0]])
    assert torch.equal(graph.edge_index, expected_edges)
    assert raw_graph.num_nodes == 10


@pytest.mark.parametrize(
    ("config_name", "attention_type"),
    [
        (
            "malnet_tiny_quark",
            "quark",
        ),
        (
            "malnet_tiny_quark_detached_samples",
            "quark",
        ),
        (
            "malnet_tiny_quark_sorted_chunk",
            "quark",
        ),
        (
            "malnet_tiny_quark_bucket_summary_projected",
            "quark",
        ),
        ("malnet_tiny_lsh", "lsh"),
        ("malnet_tiny_performer", "performer"),
        ("malnet_tiny_linear_transformer", "linear_transformer"),
        ("malnet_tiny_isab", "isab"),
        ("malnet_tiny_efficient_attention", "efficient_attention"),
    ],
)
def test_malnet_tiny_attention_config_imports(
    monkeypatch,
    tmp_path,
    config_name: str,
    attention_type: str,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    module_path = f"quark_attention.benchmarks.gnn.configs.malnet_tiny.{config_name}"
    sys.modules.pop(module_path, None)
    cfg = importlib.import_module(module_path)

    assert cfg.posenc_type == "random_walk"
    assert cfg.reformer_config.config_attention is not None
    assert set(cfg.reformer_config.attn_layers) == {attention_type}
    model = GraphReformerMalNetTiny(
        reformer_config=cfg.reformer_config,
        node_feature_dim=8,
        num_classes=3,
    )
    assert model.attn_type == attention_type

    bucket_config = cfg.reformer_config.config_attention.config_bucket_attention

    if attention_type in {"quark", "lsh"}:
        assert bucket_config is not None
        assert bucket_config.num_chunks_before == 1
        assert bucket_config.num_chunks_after == 1

    if attention_type in {
        "performer",
        "linear_transformer",
        "isab",
        "efficient_attention",
    }:
        assert bucket_config is None

    if attention_type == "lsh":
        assert cfg.max_sequence_length == 15_000
        assert cfg.reformer_config.max_sequence_length == cfg.max_sequence_length
        assert bucket_config is not None
        assert bucket_config.config_lsh_attention is not None
        assert bucket_config.config_lsh_attention.num_buckets == 128

    if attention_type == "quark":
        assert bucket_config is not None
        quark_config = bucket_config.config_quark_attention
        assert quark_config is not None
        expected_detach_by_config = {
            "malnet_tiny_quark": False,
            "malnet_tiny_quark_detached_samples": True,
            "malnet_tiny_quark_sorted_chunk": False,
            "malnet_tiny_quark_bucket_summary_projected": False,
        }
        assert quark_config.quark_auxiliary_detach_samples is expected_detach_by_config[config_name]
        assert quark_config.num_bits == 5
        assert quark_config.encoder_dropout_prob == 0.1
        assert quark_config.attention_bucket_routing_loss_weight == 0.10
        assert quark_config.attention_bucket_auto_uniformity is True
        assert quark_config.attention_bucket_uniformity_weight == 0.4
        assert quark_config.attention_bucket_target_utilization == 0.05
        assert quark_config.attention_bucket_uniformity_controller_interval_steps == 50
        assert quark_config.attention_bucket_uniformity_weight_max == 10.0
        expected_backend_by_config = {
            "malnet_tiny_quark": "sorted_chunk_plus_chunk_summary",
            "malnet_tiny_quark_detached_samples": ("sorted_chunk_plus_chunk_summary"),
            "malnet_tiny_quark_sorted_chunk": "sorted_chunk",
            "malnet_tiny_quark_bucket_summary_projected": ("sorted_chunk_plus_bucket_summary_projected"),
        }
        assert quark_config.quark_attention_backend == expected_backend_by_config[config_name]
        primary = importlib.import_module("quark_attention.benchmarks.gnn.configs.malnet_tiny.malnet_tiny_quark")
        assert quark_config == replace(
            primary.config_quark_attention,
            quark_auxiliary_detach_samples=quark_config.quark_auxiliary_detach_samples,
            quark_attention_backend=quark_config.quark_attention_backend,
        )


@pytest.mark.parametrize("target", [0.02, 0.05, 0.10, 0.25])
def test_malnet_tiny_cli_changes_only_quark_target(target: float) -> None:
    """Apply a sweep setting without mutating other invocations or its named aliases."""
    initial = get_experiment_config([])
    original = initial.config_quark_attention
    expected = replace(original, attention_bucket_target_utilization=target)

    selected = get_experiment_config(["--quark-target-utilization", str(target)])
    router = selected.reformer_config.config_attention.config_bucket_attention.config_quark_attention
    assert router is selected.config_quark_attention
    assert router is not original
    assert router == expected
    assert get_experiment_config([]).config_quark_attention.attention_bucket_target_utilization == 0.05


@pytest.mark.parametrize(
    "config, target, message",
    [
        ("malnet_tiny_quark", "nan", "must be in [0, 1]"),
        ("malnet_tiny_quark", "1.01", "must be in [0, 1]"),
        ("malnet_tiny_lsh", "0.05", "requires an enabled QuARK controller"),
    ],
)
def test_malnet_tiny_cli_rejects_invalid_quark_target_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    config: str,
    target: str,
    message: str,
) -> None:
    """Reject invalid targets and incompatible attention configurations."""
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "malnet",
            "--config",
            f"malnet_tiny.{config}",
            "--quark-target-utilization",
            target,
        ],
    )

    with pytest.raises(SystemExit) as error:
        get_experiment_config()

    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "attention_type",
    (
        "lsh",
        "quark",
        "performer",
        "linear_transformer",
        "isab",
        "efficient_attention",
    ),
)
def test_malnet_tiny_model_forward_and_backward_for_attention_types(
    attention_type: str,
) -> None:
    graphs = [
        _tiny_malnet_graph(num_nodes=6, label=0),
        _tiny_malnet_graph(num_nodes=5, label=1),
    ]
    feature_config = MalNetTinyFeatureConfig(posenc_type="none")

    for graph in graphs:
        graph.x = build_node_features(graph, feature_config)

    batch = Batch.from_data_list(graphs)
    model = GraphReformerMalNetTiny(
        reformer_config=_tiny_attention_config(attention_type),
        node_feature_dim=batch.x.shape[-1],
        num_classes=3,
    )
    logits, encoder_outputs = model(batch)
    loss = torch.nn.functional.cross_entropy(logits, batch.y.view(-1))

    if "loss_attention_bucket_routing" in encoder_outputs.quark_objective_losses:
        loss = loss + 0.25 * encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]

    loss.backward()

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_tiny_overfit_smoke_runs_two_steps() -> None:
    feature_config = MalNetTinyFeatureConfig(posenc_type="none")
    graphs = [_tiny_malnet_graph(num_nodes=4 + i % 3, label=i % 2) for i in range(8)]

    for graph in graphs:
        graph.x = build_node_features(graph, feature_config)

    batch = Batch.from_data_list(graphs)
    model = GraphReformerMalNetTiny(
        reformer_config=_tiny_quark_config(detach_samples=True),
        node_feature_dim=batch.x.shape[-1],
        num_classes=2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for _ in range(2):
        optimizer.zero_grad()
        logits, encoder_outputs = model(batch)
        loss = torch.nn.functional.cross_entropy(logits, batch.y.view(-1))
        loss = loss + 0.25 * encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]
        loss.backward()
        optimizer.step()

    assert torch.isfinite(loss)


def test_malnet_tiny_frozen_router_config_matches_detached_control(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify that the frozen control uses the detached learned model settings."""
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path))
    package = "quark_attention.benchmarks.gnn.configs.malnet_tiny"
    frozen = importlib.import_module(f"{package}.malnet_tiny_quark_frozen_router")
    learned = importlib.import_module(f"{package}.malnet_tiny_quark_detached_samples")
    assert frozen.freeze_quark_router is True
    assert frozen.reformer_config == learned.reformer_config
    assert frozen.reformer_config is not learned.reformer_config


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("share_routing_encoder", [False, True])
def test_malnet_tiny_router_freezing_controls_encoder_updates(frozen: bool, share_routing_encoder: bool) -> None:
    """Train a batch and check that freezing changes only router trainability."""
    torch.manual_seed(52)
    graphs = [_tiny_malnet_graph(num_nodes=6, label=i) for i in range(2)]
    for graph in graphs:
        graph.x = torch.randn(6, 8)
    batch = Batch.from_data_list(graphs)
    reformer_config = _tiny_quark_config(detach_samples=True)
    assert reformer_config.config_attention is not None
    bucket_config = reformer_config.config_attention.config_bucket_attention
    assert bucket_config is not None and bucket_config.config_quark_attention is not None
    bucket_config.config_quark_attention.share_routing_encoder = share_routing_encoder
    config = SimpleNamespace(
        reformer_config=reformer_config,
        freeze_quark_router=frozen,
    )
    dataset_info = MalNetTinyDatasetInfo(
        num_classes=2,
        num_node_features=8,
        split_sizes={},
        split_node_stats={},
        split_edge_stats={},
    )
    model = graph_reformer_malnet_tiny_model_factory(
        experiment_config=config, dataset_info=dataset_info, device=torch.device("cpu")
    )
    router = (
        model.reformer_encoder.quark_encoder
        if share_routing_encoder
        else model.reformer_encoder.quark_layer_encoders["0"]
    )
    assert router is not None
    assert all(param.requires_grad is not frozen for param in router.parameters())
    router_before = [param.detach().clone() for param in router.parameters()]
    classifier_before = model.graph_pred_linear.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    logits, encoder_outputs = model(batch)
    task_loss = torch.nn.functional.cross_entropy(logits, batch.y)
    routing_loss = encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]
    assert routing_loss.requires_grad is not frozen
    (task_loss + 0.25 * routing_loss).backward()
    optimizer.step()

    router_changed = any(not torch.equal(before, after) for before, after in zip(router_before, router.parameters()))
    assert router_changed is not frozen
    assert not torch.equal(classifier_before, model.graph_pred_linear.weight)


@pytest.mark.parametrize(
    ("variant", "share_routing_encoder", "hidden_multiplier", "parameter_delta"),
    [
        ("malnet_tiny_quark_layerwise", False, 2.0, 993_048),
        ("malnet_tiny_quark_layerwise_param_matched", False, 0.25, 280),
        ("malnet_tiny_quark_shared_wide", True, 16.0, 992_768),
    ],
)
def test_malnet_tiny_router_ablation_configs_match_protocol_and_parameter_budgets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    variant: str,
    share_routing_encoder: bool,
    hidden_multiplier: float,
    parameter_delta: int,
) -> None:
    """Use the same MalNetTiny protocol as the shared-router benchmark."""
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path))
    package = "quark_attention.benchmarks.gnn.configs.malnet_tiny"
    shared = importlib.import_module(f"{package}.malnet_tiny_quark")
    ablation = importlib.import_module(f"{package}.{variant}")
    assert shared.config_quark_attention.share_routing_encoder is True
    assert ablation.config_quark_attention == replace(
        shared.config_quark_attention,
        share_routing_encoder=share_routing_encoder,
        encoder_hidden_multiplier=hidden_multiplier,
    )
    assert ablation.reformer_config.config_attention is ablation.config_attention
    assert ablation.config_attention.config_bucket_attention is ablation.config_bucket_attention
    assert ablation.config_bucket_attention.config_quark_attention is ablation.config_quark_attention
    assert (
        replace(
            ablation.config_bucket_attention,
            config_quark_attention=shared.config_quark_attention,
        )
        == shared.config_bucket_attention
    )
    assert (
        replace(
            ablation.config_attention,
            config_bucket_attention=shared.config_bucket_attention,
        )
        == shared.config_attention
    )
    assert replace(ablation.reformer_config, config_attention=shared.config_attention) == shared.reformer_config
    shared_model = GraphReformerMalNetTiny(reformer_config=shared.reformer_config, node_feature_dim=8, num_classes=5)
    ablation_model = GraphReformerMalNetTiny(
        reformer_config=ablation.reformer_config, node_feature_dim=8, num_classes=5
    )
    assert (ablation_model.reformer_encoder.quark_encoder is not None) is share_routing_encoder
    assert len(ablation_model.reformer_encoder.quark_layer_encoders) == (0 if share_routing_encoder else 8)
    assert (
        sum(p.numel() for p in ablation_model.parameters()) - sum(p.numel() for p in shared_model.parameters())
        == parameter_delta
    )


def test_reversible_no_detach_handles_empty_auxiliary_samples() -> None:
    graph = _tiny_malnet_graph(num_nodes=5, label=0)
    graph.x = build_node_features(graph, MalNetTinyFeatureConfig(posenc_type="none"))
    batch = Batch.from_data_list([graph])
    model = GraphReformerMalNetTiny(
        reformer_config=_tiny_quark_config(
            detach_samples=False,
            min_samples_per_batch_item=32,
        ),
        node_feature_dim=batch.x.shape[-1],
        num_classes=2,
    )
    logits, encoder_outputs = model(batch)
    loss = torch.nn.functional.cross_entropy(logits, batch.y.view(-1))
    loss = loss + 0.25 * encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]
    loss.backward()

    assert torch.isfinite(loss)
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def _padding_waste(num_nodes: list[int], batches: list[list[int]]) -> int:
    total_waste = 0

    for batch in batches:
        max_nodes = max(num_nodes[index] for index in batch)
        total_waste += len(batch) * max_nodes - sum(num_nodes[index] for index in batch)

    return total_waste


def test_dynamic_batch_sampler_descending_sort_hits_large_graph_first() -> None:
    graphs = [
        Data(num_nodes=10),
        Data(num_nodes=50),
        Data(num_nodes=20),
        Data(num_nodes=5),
    ]
    sampler = DynamicBatchSampler(
        graphs,
        max_num=64,
        shuffle=True,
        sort_by_num_nodes=True,
        sort_descending=True,
    )
    batches = list(iter(sampler))

    assert batches[0] == [1]
    assert batches[1] == [2, 0, 3]


def test_dynamic_batch_sampler_size_sort_reduces_padding_waste() -> None:
    graphs = [
        Data(num_nodes=90),
        Data(num_nodes=10),
        Data(num_nodes=80),
        Data(num_nodes=20),
        Data(num_nodes=70),
        Data(num_nodes=30),
    ]
    unsorted_sampler = DynamicBatchSampler(
        graphs,
        max_num=100,
        shuffle=False,
        sort_by_num_nodes=False,
    )
    sorted_sampler = DynamicBatchSampler(
        graphs,
        max_num=100,
        shuffle=False,
        sort_by_num_nodes=True,
        sort_descending=True,
    )
    num_nodes = [int(graph.num_nodes or 0) for graph in graphs]
    unsorted_batches = list(iter(unsorted_sampler))
    sorted_batches = list(iter(sorted_sampler))

    assert _padding_waste(num_nodes, sorted_batches) < _padding_waste(
        num_nodes,
        unsorted_batches,
    )


def test_dynamic_batch_sampler_default_init_does_not_advance_rng() -> None:
    graphs = [Data(num_nodes=10), Data(num_nodes=20), Data(num_nodes=30)]

    torch.manual_seed(123)
    expected = torch.rand(4)

    torch.manual_seed(123)
    _ = DynamicBatchSampler(
        graphs,
        max_num=64,
        shuffle=True,
        sort_by_num_nodes=False,
    )
    actual = torch.rand(4)

    assert torch.equal(actual, expected)


def test_dynamic_batch_sampler_jittered_sort_is_seed_reproducible() -> None:
    graphs = [Data(num_nodes=100) for _ in range(8)]

    torch.manual_seed(123)
    first = list(
        DynamicBatchSampler(
            graphs,
            max_num=200,
            shuffle=False,
            sort_by_num_nodes=True,
            sort_descending=True,
            sort_num_nodes_jitter_std=10.0,
        )
    )

    torch.manual_seed(123)
    second = list(
        DynamicBatchSampler(
            graphs,
            max_num=200,
            shuffle=False,
            sort_by_num_nodes=True,
            sort_descending=True,
            sort_num_nodes_jitter_std=10.0,
        )
    )

    assert first == second
    assert first != [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_dynamic_batch_sampler_caps_chunk_padded_tokens() -> None:
    graphs = [
        Data(num_nodes=65),
        Data(num_nodes=65),
        Data(num_nodes=64),
        Data(num_nodes=64),
    ]
    sampler = DynamicBatchSampler(
        graphs,
        max_num=192,
        max_padded_num=192,
        pad_to_multiple=64,
        shuffle=False,
    )

    assert list(sampler) == [[0], [1], [2, 3]]
    assert len(sampler) == 3


def test_dynamic_batch_sampler_plans_jittered_epochs_without_advancing_rng() -> None:
    generator = torch.Generator().manual_seed(52)
    sampler = DynamicBatchSampler(
        [Data(num_nodes=n) for n in range(20, 90)],
        max_num=240,
        max_padded_num=240,
        pad_to_multiple=16,
        sort_by_num_nodes=True,
        shuffle_batches=True,
        sort_num_nodes_jitter_std=12.0,
        generator=generator,
    )
    sampler_state = generator.get_state()
    global_state = torch.random.get_rng_state()

    planned = sampler.count_planned_batches(num_epochs=4)

    assert torch.equal(generator.get_state(), sampler_state)
    epochs = [list(sampler) for _ in range(4)]
    assert planned == sum(len(batches) for batches in epochs)
    assert planned != 4 * len(sampler)
    assert {frozenset(batch) for batch in epochs[0]} != {frozenset(batch) for batch in epochs[1]}
    assert torch.equal(torch.random.get_rng_state(), global_state)


def test_dynamic_batch_sampler_rejects_negative_jitter() -> None:
    with pytest.raises(ValueError, match="sort_num_nodes_jitter_std"):
        DynamicBatchSampler(
            [Data(num_nodes=10)],
            max_num=64,
            sort_by_num_nodes=True,
            sort_num_nodes_jitter_std=-1.0,
        )
