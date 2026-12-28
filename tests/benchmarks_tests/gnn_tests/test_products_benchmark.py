import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest
import torch
from ogb.nodeproppred import Evaluator  # type: ignore[import-untyped]
from pytest_mock import MockerFixture
from torch.optim.lr_scheduler import LambdaLR
from torch_geometric.data import Data  # type: ignore[import-untyped]
from torch_geometric.loader import NeighborLoader  # type: ignore[import-untyped]

from quark_attention.benchmarks.gnn.common import run_node_prop, train
from quark_attention.benchmarks.gnn.common.run_node_prop import (
    _neighbor_loader_kwargs,
    eval_epoch,
    run_single_experiment,
    train_epoch,
)
from quark_attention.benchmarks.gnn.models.products_custom_reformer import NodeReformer
from quark_attention.benchmarks.gnn.run_scripts.run_products_exp import (
    _effective_products_config,
    get_experiment_config,
    node_reformer_model_factory,
)
from quark_attention.models.transformer.custom_reformer.config import (
    ConfigAttention,
    ConfigBucketAttention,
    ConfigCustomReformerEncoder,
    ConfigLshAttention,
    ConfigQuarkAttention,
)
from quark_attention.models.transformer.custom_reformer.model import (
    ReformerEncoderOutput,
)
from quark_attention.utils.tensorboard_logger import tensorboard_logs


def _tiny_products_batch(*, include_batch_vector: bool = False) -> Data:
    x = torch.randn(6, 4)
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 3, 4, 5],
            [1, 0, 2, 3, 4, 5, 3],
        ],
        dtype=torch.long,
    )
    data = Data(x=x, edge_index=edge_index, y=torch.tensor([0, 1]))
    data.batch_size = 2

    if include_batch_vector:
        data.batch = torch.zeros(x.shape[0], dtype=torch.long)

    return data


def _tiny_products_graph() -> Data:
    """
    Build a tiny node-classification graph for `NeighborLoader` tests.

    Returns:
        A small graph whose labels are defined for every node.
    """
    x = torch.randn(8, 4)
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 4, 5, 6, 7],
            [1, 0, 2, 1, 3, 2, 5, 4, 7, 6],
        ],
        dtype=torch.long,
    )
    y = torch.tensor([[0], [1], [2], [0], [1], [2], [0], [1]], dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y)


def _tiny_quark_config(
    *,
    attention_bucket_routing_loss_weight: float = 0.25,
) -> ConfigCustomReformerEncoder:
    quark_config = ConfigQuarkAttention(
        attention_bucket_routing_loss_weight=attention_bucket_routing_loss_weight,
        num_bits=2,
        num_samples=8,
        min_samples_per_batch_item=2,
        encoder_dropout_prob=0.0,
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


def _tiny_attention_config(attention_type: str) -> ConfigCustomReformerEncoder:
    if attention_type == "quark":
        return _tiny_quark_config()

    config_bucket_attention: Optional[ConfigBucketAttention] = None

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
        isab_num_inducing_points=4,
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


class _ControlledQuarkAuxLossModel(torch.nn.Module):
    """Tiny QuARK-like model with controlled auxiliary losses."""

    def __init__(
        self,
        *,
        attention_bucket_routing_loss_weight: float,
        routing_loss_factor: float,
        include_routing_loss: bool = True,
    ) -> None:
        """
        Args:
            attention_bucket_routing_loss_weight: Configured routing loss weight.
            routing_loss_factor: Raw routing loss multiplier.
            include_routing_loss: Whether to emit the expected routing loss key.
        """
        super().__init__()
        self.config: ConfigCustomReformerEncoder = _tiny_quark_config(
            attention_bucket_routing_loss_weight=(attention_bucket_routing_loss_weight),
        )
        self.attn_type: str = "quark"
        self.routing_loss_factor: float = routing_loss_factor
        self.include_routing_loss: bool = include_routing_loss
        self.logit: torch.nn.Parameter = torch.nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        data: Data,
    ) -> tuple[torch.Tensor, ReformerEncoderOutput]:
        """
        Return uniform logits and controlled auxiliary losses.

        Args:
            data: Mini-batch with `batch_size` seed nodes.

        Returns:
            Tuple `(logits, encoder_outputs)`.
        """
        batch_size: int = int(data.batch_size)
        logits: torch.Tensor = self.logit.expand(batch_size, 3)
        aux_base: torch.Tensor = self.logit.square()
        quark_objective_losses: dict[str, torch.Tensor] = {}

        if self.include_routing_loss:
            quark_objective_losses["loss_attention_bucket_routing"] = self.routing_loss_factor * aux_base

        return logits, ReformerEncoderOutput(
            hidden_states=torch.empty(0),
            all_hidden_states=[],
            quark_objective_losses=quark_objective_losses,
        )


class _TinyProductsRunModel(torch.nn.Module):
    """Minimal Products-like model for full runner tests."""

    def __init__(self) -> None:
        """Initialize the linear classifier used by the fake runner."""
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)

    def forward(
        self,
        data: Data,
    ) -> tuple[torch.Tensor, ReformerEncoderOutput]:
        """
        Return logits for the seed nodes in a fake Products batch.

        Args:
            data: Fake sampled node batch.

        Returns:
            Tuple `(logits, encoder_outputs)`.
        """
        batch_size: int = int(data.batch_size)
        return self.linear(data.x[:batch_size]), ReformerEncoderOutput(
            hidden_states=torch.empty(0),
            all_hidden_states=[],
            quark_objective_losses={},
        )


class _FakeProductsDataset:
    """Small in-memory stand-in for `PygNodePropPredDataset`."""

    def __init__(self, name: str, root: Path) -> None:
        """
        Args:
            name: Dataset name passed by the runner.
            root: Dataset root passed by the runner.
        """
        del root
        self.name: str = name
        self.data: Data = _tiny_products_graph()

    def __getitem__(self, index: int) -> Data:
        """
        Returns:
            The only fake graph.
        """
        assert index == 0
        return self.data

    def get_idx_split(self) -> dict[str, torch.Tensor]:
        """
        Returns:
            Fixed train/validation/test node splits.
        """
        return {
            "train": torch.tensor([0, 1]),
            "valid": torch.tensor([2, 3]),
            "test": torch.tensor([4, 5]),
        }


class _FakeProductsEvaluator:
    """Small evaluator compatible with the Products runner."""

    eval_metric: str = "acc"

    def __init__(self, name: str) -> None:
        """
        Args:
            name: Dataset name passed by the runner.
        """
        del name

    def eval(self, input_dict: dict[str, torch.Tensor]) -> dict[str, float]:
        """
        Args:
            input_dict: Dictionary containing `y_true` and `y_pred`.

        Returns:
            Accuracy metric dictionary.
        """
        y_true: torch.Tensor = input_dict["y_true"].view(-1)
        y_pred: torch.Tensor = input_dict["y_pred"].view(-1)
        return {"acc": float((y_true == y_pred).float().mean().item())}


def _single_batch_loader(data: Data) -> NeighborLoader:
    """
    Wrap one synthetic batch for `train_epoch` tests.

    Args:
        data: Synthetic PyG batch.

    Returns:
        A cast one-batch iterable accepted by the runner.
    """
    return cast(NeighborLoader, [data])


def test_products_expected_nodes_helper_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    module_path = "quark_attention.benchmarks.gnn.configs.products._products_base"
    sys.modules.pop(module_path, None)
    calculate_expected_nodes = importlib.import_module(module_path).calculate_expected_nodes

    assert calculate_expected_nodes(
        batch_size_=2,
        num_neighbors_=[3, 4],
        deduplication_scaler=0.5,
    ) == (32, 16)

    with pytest.raises(ValueError, match="batch_size_"):
        calculate_expected_nodes(
            batch_size_=0,
            num_neighbors_=[3],
            deduplication_scaler=0.5,
        )

    with pytest.raises(ValueError, match="nonnegative"):
        calculate_expected_nodes(
            batch_size_=2,
            num_neighbors_=[-1],
            deduplication_scaler=0.5,
        )

    with pytest.raises(ValueError, match="deduplication_scaler"):
        calculate_expected_nodes(
            batch_size_=2,
            num_neighbors_=[3],
            deduplication_scaler=1.5,
        )


@pytest.mark.parametrize(
    ("config_name", "attention_type"),
    [
        ("products_quark", "quark"),
        ("products_lsh", "lsh"),
        ("products_performer", "performer"),
        ("products_linear_transformer", "linear_transformer"),
        ("products_isab", "isab"),
        ("products_efficient_attention", "efficient_attention"),
    ],
)
def test_products_attention_config_imports(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_name: str,
    attention_type: str,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    module_path = f"quark_attention.benchmarks.gnn.configs.products.{config_name}"
    sys.modules.pop(module_path, None)
    cfg = importlib.import_module(module_path)

    assert cfg.reformer_config.config_attention is not None
    assert len(cfg.reformer_config.attn_layers) == cfg.num_hidden_layers
    assert set(cfg.reformer_config.attn_layers) == {attention_type}
    assert cfg.batch_size == 32
    assert cfg.inference_batch_size == 32
    assert cfg.num_neighbors == [25, 25, 20]
    assert cfg.num_epochs == 13
    assert cfg.total_nodes_upper_bound == 420_832
    assert cfg.dataloader_pin_memory is True
    assert cfg.dataloader_persistent_workers is True
    assert cfg.dataloader_prefetch_factor == 2
    assert cfg.validate_every_steps is None
    assert cfg.min_steps_between_validations is None
    assert cfg.min_steps_between_validations_fraction == 0.25

    bucket_config = cfg.reformer_config.config_attention.config_bucket_attention

    if attention_type in {"quark", "lsh"}:
        assert bucket_config is not None
        assert bucket_config.num_chunks_before == cfg.num_chunks_before
        assert bucket_config.num_chunks_after == cfg.num_chunks_after

    if attention_type == "quark":
        assert bucket_config is not None
        quark_config = bucket_config.config_quark_attention
        assert quark_config is not None
        assert quark_config.attention_bucket_routing_loss_weight == 0.005
        assert quark_config.attention_bucket_auto_uniformity is True
        assert quark_config.attention_bucket_uniformity_weight == 1.0
        assert quark_config.attention_bucket_uniformity_controller_interval_steps == 100
        assert quark_config.attention_bucket_target_utilization == 0.025

    if attention_type == "lsh":
        assert bucket_config is not None
        assert bucket_config.config_lsh_attention is not None
        assert bucket_config.config_lsh_attention.num_buckets == [64, 64]

    if attention_type in {
        "performer",
        "linear_transformer",
        "isab",
        "efficient_attention",
    }:
        assert bucket_config is None


def test_products_get_experiment_config_accepts_bare_config_name(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    sys.modules.pop(
        "quark_attention.benchmarks.gnn.configs.products.products_performer",
        None,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_products_exp.py",
            "--config",
            "products_performer",
            "--num-experiments",
            "1",
            "--num-epochs",
            "2",
            "--seed",
            "123",
            "--disable-tqdm",
            "--disable-tensorboard",
            "--experiments-dir",
            str(tmp_path / "experiments"),
            "--unique-postfix",
            "products_test",
        ],
    )

    cfg = get_experiment_config()

    assert cfg.num_experiments == 1
    assert cfg.num_epochs == 2
    assert cfg.seed == 123
    assert cfg.disable_tqdm is True
    assert cfg.log_to_tensorboard_global is False
    assert cfg.tensorboard_log_steps == 0
    assert cfg.experiments_dir == (tmp_path / "experiments").absolute()
    assert cfg.unique_postfix == "products_test"
    assert set(cfg.reformer_config.attn_layers) == {"performer"}


@pytest.mark.parametrize(
    ("target", "cap", "accepted"),
    [
        ("0.05", "10", True),
        ("0.20", "100", True),
        ("1.5", "10", False),
        ("0.05", "nan", False),
    ],
)
def test_products_cli_validates_controller_sweep_settings(
    target: str,
    cap: str,
    accepted: bool,
) -> None:
    """Apply the paper's controller overrides to a copy of the routing config."""
    initial = get_experiment_config([])
    original = initial.config_quark_attention
    original_values = (original.attention_bucket_target_utilization, original.attention_bucket_uniformity_weight_max)
    argv = ["--quark-target-utilization", target, "--quark-uniformity-weight-max", cap]
    if not accepted:
        with pytest.raises(SystemExit, match="2"):
            get_experiment_config(argv)
    else:
        selected = get_experiment_config(argv)
        assert selected.reformer_config is not initial.reformer_config
        router = selected.reformer_config.config_attention.config_bucket_attention.config_quark_attention
        assert router is selected.config_quark_attention
        assert router.attention_bucket_target_utilization == float(target)
        assert router.attention_bucket_uniformity_weight_max == float(cap)

    later = get_experiment_config([]).config_quark_attention
    assert (later.attention_bucket_target_utilization, later.attention_bucket_uniformity_weight_max) == original_values


def test_products_get_experiment_config_can_override_loader_transport(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify Products NeighborLoader transport settings can be changed from CLI.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary dataset root.
    """
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    sys.modules.pop(
        "quark_attention.benchmarks.gnn.configs.products.products_quark",
        None,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_products_exp.py",
            "--config",
            "products_quark",
            "--num-workers",
            "0",
            "--dataloader-prefetch-factor",
            "4",
        ],
    )

    cfg = get_experiment_config()

    assert cfg.num_workers == 0
    assert cfg.dataloader_prefetch_factor == 4


def test_products_get_experiment_config_can_disable_step_tensorboard_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify TensorBoard writer logging can stay enabled while step summaries stop.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary dataset root.
    """
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    sys.modules.pop(
        "quark_attention.benchmarks.gnn.configs.products.products_quark",
        None,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_products_exp.py",
            "--config",
            "products_quark",
            "--tensorboard-log-steps",
            "0",
        ],
    )

    cfg = get_experiment_config()

    assert cfg.log_to_tensorboard_global is True
    assert cfg.tensorboard_log_steps == 0


def test_products_get_experiment_config_can_override_validation_interval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify Products step-level validation cadence can be changed from CLI.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary dataset root.
    """
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    sys.modules.pop(
        "quark_attention.benchmarks.gnn.configs.products.products_quark",
        None,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_products_exp.py",
            "--config",
            "products_quark",
            "--validate-every-steps",
            "1200",
        ],
    )

    cfg = get_experiment_config()

    assert cfg.validate_every_steps == 1_200


def test_products_effective_config_materializes_inherited_base_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Verify persisted Products config includes base values inherited by module getattr.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Temporary path used for dataset root environment isolation.
    """
    monkeypatch.setenv("QUA_DATA_DIR", str(tmp_path / "data"))
    sys.modules.pop("quark_attention.benchmarks.gnn.configs.products._products_base", None)
    module_path = "quark_attention.benchmarks.gnn.configs.products.products_lsh"
    sys.modules.pop(module_path, None)
    cfg = importlib.import_module(module_path)

    effective_config = _effective_products_config(
        experiment_config=cfg,
        run_id=2,
        seed=53,
    )

    assert effective_config["learning_rate"] == cfg.learning_rate
    assert effective_config["batch_size"] == cfg.batch_size
    assert effective_config["num_neighbors"] == cfg.num_neighbors
    assert effective_config["dataloader_pin_memory"] == cfg.dataloader_pin_memory
    assert effective_config["dataloader_persistent_workers"] == cfg.dataloader_persistent_workers
    assert effective_config["dataloader_prefetch_factor"] == cfg.dataloader_prefetch_factor
    assert effective_config["warmup_steps_fraction"] == cfg.warmup_steps_fraction
    assert effective_config["validate_every_steps"] == cfg.validate_every_steps
    assert effective_config["min_steps_between_validations"] == cfg.min_steps_between_validations
    assert effective_config["min_steps_between_validations_fraction"] == cfg.min_steps_between_validations_fraction
    assert effective_config["run_id"] == 2
    assert effective_config["run_seed"] == 53
    assert effective_config["reformer_config"] is cfg.reformer_config
    assert effective_config["config_lsh_attention"] is cfg.config_lsh_attention
    assert "base" not in effective_config


def test_products_neighbor_loader_kwargs_use_configured_transport() -> None:
    """Verify Products `NeighborLoader` kwargs are read from config."""

    config = SimpleNamespace(
        num_workers=2,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=4,
    )

    assert _neighbor_loader_kwargs(experiment_config=config) == {
        "num_workers": 2,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 4,
    }


def test_products_neighbor_loader_kwargs_omit_worker_only_args_without_workers() -> None:
    """Verify worker-only DataLoader kwargs are omitted with zero workers."""

    config = SimpleNamespace(
        num_workers=0,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=4,
    )

    assert _neighbor_loader_kwargs(experiment_config=config) == {
        "num_workers": 0,
        "pin_memory": True,
    }


def test_products_model_factory_copies_reformer_config(mocker: MockerFixture) -> None:
    """
    Verify model construction isolates mutable attention config from the module.

    LSH can infer and store `num_buckets` inside the model's config during the
    first forward pass. The factory must not pass the shared experiment config
    object directly, otherwise one run can leak mutable state into later runs.
    """
    experiment_config = mocker.Mock()
    experiment_config.reformer_config = _tiny_attention_config("lsh")
    dataset = mocker.Mock()
    dataset.num_features = 4
    dataset.num_classes = 3

    model = node_reformer_model_factory(
        experiment_config=experiment_config,
        dataset=dataset,
        device=torch.device("cpu"),
    )

    assert model.config is not experiment_config.reformer_config
    assert model.config.config_attention is not None
    assert experiment_config.reformer_config.config_attention is not None
    assert model.config.config_attention is not experiment_config.reformer_config.config_attention


def test_products_neighbor_loader_consumes_sampled_batch() -> None:
    """
    Verify that Products' PyG neighbor-sampling backend is available.

    Products benchmark training uses `NeighborLoader`, which requires either
    `pyg-lib` or `torch-sparse` at runtime. Consuming one batch catches
    environments that declare `torch-geometric` but omit both sampler backends.
    """
    data = _tiny_products_batch(include_batch_vector=False)
    loader = NeighborLoader(
        data=data,
        input_nodes=torch.arange(2),
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    assert batch.batch_size == 2
    assert batch.x.shape[0] >= 2
    assert batch.edge_index.shape[0] == 2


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
def test_products_model_forward_and_backward_for_attention_types(
    attention_type: str,
) -> None:
    data = _tiny_products_batch(include_batch_vector=False)
    model = NodeReformer(
        config=_tiny_attention_config(attention_type),
        in_channels=data.x.shape[-1],
        num_classes=3,
    )
    assert isinstance(model.bn, torch.nn.BatchNorm1d)
    logits, encoder_outputs = model(data=data)
    loss = torch.nn.functional.cross_entropy(logits, data.y)

    if "loss_attention_bucket_routing" in encoder_outputs.quark_objective_losses:
        quark_config = _tiny_quark_config()
        assert quark_config.config_attention is not None
        assert quark_config.config_attention.config_bucket_attention is not None
        configured_quark = quark_config.config_attention.config_bucket_attention.config_quark_attention
        assert configured_quark is not None
        loss = (
            loss
            + configured_quark.attention_bucket_routing_loss_weight
            * encoder_outputs.quark_objective_losses["loss_attention_bucket_routing"]
        )

    loss.backward()

    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_products_model_rejects_missing_attention_config() -> None:
    config = ConfigCustomReformerEncoder(
        attn_layers=["performer"],
        chunk_size_feed_forward=0,
        feed_forward_size=32,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        hidden_size=16,
        layer_norm_eps=1e-12,
        max_sequence_length=16,
        config_attention=None,
    )

    with pytest.raises(ValueError, match="config_attention"):
        NodeReformer(config=config, in_channels=4, num_classes=3)


def test_products_train_epoch_runs_single_device_neighbor_loader() -> None:
    """
    Verify that Products training runs through the single-device runner API.

    The Products benchmark is intentionally single-device, matching the MalNet
    Tiny and OpenABC-D runners. This catches accidental reintroduction of DDP
    arguments or rank-gated training behavior.
    """
    torch.manual_seed(0)
    data = _tiny_products_graph()
    loader = NeighborLoader(
        data=data,
        input_nodes=torch.arange(4),
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    model = NodeReformer(
        config=_tiny_attention_config("linear_transformer"),
        in_channels=data.x.shape[-1],
        num_classes=3,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    tensorboard_logs["global_step"] = 0

    loss, stopped_early = train_epoch(
        model=model,
        device=torch.device("cpu"),
        train_loader=loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=torch.nn.CrossEntropyLoss(),
        log_to_tensorboard=False,
        tensorboard_log_steps=0,
        grad_clip_norm=1.0,
        disable_tqdm=True,
        max_train_batches=1,
    )

    assert stopped_early is False
    assert torch.isfinite(torch.tensor(loss))
    assert int(tensorboard_logs["global_step"]) == 1


def test_products_train_epoch_stops_when_validation_callback_requests_stop() -> None:
    """
    Verify Products training supports step-level validation stop callbacks.
    """
    torch.manual_seed(0)
    data = _tiny_products_graph()
    batch = Data(x=data.x, edge_index=data.edge_index, y=data.y[:2].view(-1))
    batch.batch_size = 2
    model = NodeReformer(
        config=_tiny_attention_config("linear_transformer"),
        in_channels=data.x.shape[-1],
        num_classes=3,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    tensorboard_logs["global_step"] = 0
    callback_losses: list[float] = []

    def validation_callback(train_loss: float) -> bool:
        """
        Args:
            train_loss: Running training loss supplied by `train_epoch`.

        Returns:
            True to request early termination after the first optimizer step.
        """
        callback_losses.append(train_loss)
        return True

    loss, stopped_early = train_epoch(
        model=model,
        device=torch.device("cpu"),
        train_loader=cast(NeighborLoader, [batch, batch]),
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=torch.nn.CrossEntropyLoss(),
        log_to_tensorboard=False,
        tensorboard_log_steps=0,
        grad_clip_norm=1.0,
        disable_tqdm=True,
        validation_callback=validation_callback,
    )

    assert stopped_early is True
    assert callback_losses == [loss]
    assert int(tensorboard_logs["global_step"]) == 1


@pytest.mark.parametrize("validate_every_steps", [None, 1])
def test_products_run_single_experiment_reports_memory_and_timing(
    mocker: MockerFixture,
    tmp_path: Path,
    validate_every_steps: Optional[int],
) -> None:
    """
    Verify Products timing separates training from validation at either cadence.

    Args:
        mocker: Pytest mock fixture.
        tmp_path: Temporary experiment and dataset root.
        validate_every_steps: Step interval, or None for epoch-end validation.
    """

    def fake_neighbor_loader(**kwargs: Any) -> list[Data]:
        """
        Args:
            kwargs: Loader constructor arguments from the runner.

        Returns:
            One fake sampled batch.
        """
        captured_loader_kwargs.append(kwargs)
        batch: Data = _tiny_products_batch()
        batch.y = torch.tensor([0, 1], dtype=torch.long)
        return [batch]

    def fake_model_factory(
        experiment_config: Any,
        dataset: Any,
        device: torch.device,
    ) -> NodeReformer:
        """
        Args:
            experiment_config: Fake experiment configuration.
            dataset: Fake Products dataset.
            device: Device used by the runner.

        Returns:
            Tiny Products-compatible model.
        """
        del experiment_config, dataset
        return cast(NodeReformer, _TinyProductsRunModel().to(device))

    class PositiveMetricEvaluator:
        """Evaluator that makes the first validation check a best checkpoint."""

        eval_metric: str = "acc"

        def __init__(self, name: str) -> None:
            """
            Args:
                name: Dataset name passed by the runner.
            """
            del name

        def eval(self, input_dict: dict[str, torch.Tensor]) -> dict[str, float]:
            """
            Args:
                input_dict: Dictionary containing predictions and labels.

            Returns:
                Fixed positive accuracy metric.
            """
            del input_dict
            return {"acc": 1.0}

    mocker.patch.object(run_node_prop, "PygNodePropPredDataset", _FakeProductsDataset)
    mocker.patch.object(run_node_prop, "NeighborLoader", fake_neighbor_loader)
    mocker.patch.object(run_node_prop, "Evaluator", PositiveMetricEvaluator)
    now = 0.0

    def timed_train(**kwargs: Any) -> tuple[float, bool]:
        """Account for a fixed amount of time during training."""
        nonlocal now
        now += 7.0
        return train_epoch(**kwargs)

    def timed_eval(**kwargs: Any) -> dict[str, float]:
        """Account for evaluation time separately from training."""
        nonlocal now
        now += 11.0
        return eval_epoch(**kwargs)

    original_save = run_node_prop.save_best_model_checkpoint

    def timed_save(**kwargs: Any) -> None:
        """Account for checkpoint writes separately from validation and training."""
        nonlocal now
        now += 17.0
        original_save(**kwargs)

    mocker.patch.object(train, "perf_counter", lambda: now)
    mocker.patch.object(
        run_node_prop,
        "time",
        SimpleNamespace(perf_counter=lambda: now, time=lambda: now),
    )
    mocker.patch.object(run_node_prop, "train_epoch", timed_train)
    mocker.patch.object(run_node_prop, "eval_epoch", timed_eval)
    save = mocker.patch.object(run_node_prop, "save_best_model_checkpoint", side_effect=timed_save)
    captured_loader_kwargs: list[dict[str, Any]] = []
    experiment_config = SimpleNamespace(
        dataset_name="ogbn-products",
        dataset_root_dir=tmp_path / "dataset",
        log_to_tensorboard_global=False,
        tensorboard_log_steps=0,
        validate_every_steps=validate_every_steps,
        min_steps_between_validations=None,
        min_steps_between_validations_fraction=0.25,
        disable_tqdm=True,
        patience=None,
        patience_delta=0.0,
        patience_min_epochs=0,
        num_workers=2,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        dataloader_prefetch_factor=3,
        num_neighbors=[1],
        batch_size=2,
        inference_batch_size=3,
        num_epochs=1,
        warmup_steps_fraction=0.0,
        learning_rate=1e-3,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        use_bf16_amp=False,
        max_train_batches=1,
        max_eval_batches=1,
    )

    checkpoint_path = tmp_path / "best.pt"
    result = run_single_experiment(
        model_factory=fake_model_factory,
        experiment_dir=tmp_path / "experiment",
        experiment_config=experiment_config,
        device=torch.device("cpu"),
        best_model_checkpoint_path=checkpoint_path,
    )

    assert "gpu_memory_allocated_max_mib" in result
    assert "gpu_memory_reserved_max_mib" in result
    assert "gpu_memory_device_used_max_mib" in result
    assert "gpu_memory_peak_allocated_max_mib" in result
    assert result["best_validation_kind"] == ("step" if validate_every_steps is not None else "epoch")
    assert result["train_seconds"] == 7.0
    assert result["optimizer_steps"] == 1
    assert result["train_seconds_per_100_steps"] == 700.0
    assert result["validation_seconds"] == 11.0
    assert result["validation_passes"] == 1
    assert result["validation_seconds_per_pass"] == 11.0
    assert save.call_count == 2
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["metadata"]["best_epoch"] == 1
    assert checkpoint["metadata"]["global_step"] == 1
    assert checkpoint["metadata"]["best_validation_kind"] == result["best_validation_kind"]
    assert len(captured_loader_kwargs) == 3
    assert [kwargs["shuffle"] for kwargs in captured_loader_kwargs] == [True, False, False]
    assert [kwargs["batch_size"] for kwargs in captured_loader_kwargs] == [2, 3, 3]
    assert all(
        loader_kwargs["num_workers"] == 2
        and loader_kwargs["pin_memory"] is True
        and loader_kwargs["persistent_workers"] is True
        and loader_kwargs["prefetch_factor"] == 3
        for loader_kwargs in captured_loader_kwargs
    )
    assert result["gpu_memory_allocated_max_mib"] == 0.0


def test_products_eval_epoch_runs_single_device_neighbor_loader() -> None:
    """
    Verify that Products evaluation runs without distributed prediction gather.

    Returns from `eval_epoch` should be the evaluator output for the local full
    loader, not an empty dictionary for a non-main rank.
    """
    torch.manual_seed(0)
    data = _tiny_products_graph()
    loader = NeighborLoader(
        data=data,
        input_nodes=torch.arange(4),
        num_neighbors=[2],
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )
    model = NodeReformer(
        config=_tiny_attention_config("linear_transformer"),
        in_channels=data.x.shape[-1],
        num_classes=3,
    )

    result = eval_epoch(
        model=model,
        device=torch.device("cpu"),
        loader=loader,
        evaluator=Evaluator(name="ogbn-products"),
        global_step=0,
        disable_tqdm=True,
        max_eval_batches=1,
    )

    assert "acc" in result
    assert torch.isfinite(torch.tensor(result["acc"]))


def test_products_train_epoch_uses_configured_quark_auxiliary_weights() -> None:
    """
    Verify Products QuARK routing loss uses config weight in loss and grads.

    The chosen weights deliberately differ from the historical hard-coded
    `0.25` value, so this test fails if that constant is reused.
    """
    routing_weight: float = 0.7
    routing_factor: float = 2.0
    learning_rate: float = 0.05
    model = _ControlledQuarkAuxLossModel(
        attention_bucket_routing_loss_weight=routing_weight,
        routing_loss_factor=routing_factor,
    )
    data = Data(
        x=torch.zeros(2, 4),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        y=torch.tensor([0, 1], dtype=torch.long),
    )
    data.batch_size = 2
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    tensorboard_logs["global_step"] = 0

    loss, stopped_early = train_epoch(
        model=cast(NodeReformer, model),
        device=torch.device("cpu"),
        train_loader=_single_batch_loader(data),
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=torch.nn.CrossEntropyLoss(),
        log_to_tensorboard=False,
        tensorboard_log_steps=0,
        grad_clip_norm=1000.0,
        disable_tqdm=True,
        max_train_batches=1,
    )

    assert stopped_early is False
    weighted_aux_loss: float = routing_weight * routing_factor
    expected_loss: float = float(torch.log(torch.tensor(3.0))) + weighted_aux_loss
    expected_grad: float = 2.0 * weighted_aux_loss
    hard_coded_aux_loss: float = 0.25 * routing_factor

    assert loss == pytest.approx(expected_loss)
    assert loss != pytest.approx(float(torch.log(torch.tensor(3.0))) + hard_coded_aux_loss)
    assert model.logit.grad is not None
    assert float(model.logit.grad) == pytest.approx(expected_grad)
    assert float(model.logit.detach()) == pytest.approx(1.0 - learning_rate * expected_grad)


@pytest.mark.parametrize(
    ("include_routing_loss", "expected_message"),
    [
        (False, "quark_objective_losses.*loss_attention_bucket_routing"),
    ],
)
def test_products_train_epoch_requires_quark_auxiliary_loss_keys(
    include_routing_loss: bool,
    expected_message: str,
) -> None:
    """
    Verify QuARK Products training fails clearly when expected routing loss vanishes.

    Args:
        include_routing_loss: Whether the controlled model emits routing loss.
        expected_message: Error-message pattern expected from the runner.
    """
    model = _ControlledQuarkAuxLossModel(
        attention_bucket_routing_loss_weight=0.7,
        routing_loss_factor=2.0,
        include_routing_loss=include_routing_loss,
    )
    data = Data(
        x=torch.zeros(2, 4),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        y=torch.tensor([0, 1], dtype=torch.long),
    )
    data.batch_size = 2
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)

    with pytest.raises(ValueError, match=expected_message):
        train_epoch(
            model=cast(NodeReformer, model),
            device=torch.device("cpu"),
            train_loader=_single_batch_loader(data),
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=torch.nn.CrossEntropyLoss(),
            log_to_tensorboard=False,
            tensorboard_log_steps=0,
            grad_clip_norm=1000.0,
            disable_tqdm=True,
            max_train_batches=1,
        )
