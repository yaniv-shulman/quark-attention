"""Exercise full-context training, masking, and checkpoint restoration on CPU."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from pytest_mock import MockerFixture
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch_geometric.data import Data

from quark_attention.benchmarks.gnn.city_networks_data import CLASSES, FEATURES, synthetic_city_graph
from quark_attention.benchmarks.gnn.common import run_city_networks as training
from quark_attention.benchmarks.gnn.common.train import get_cosine_schedule_with_warmup
from quark_attention.benchmarks.gnn.models.products_custom_reformer import NodeReformer
from quark_attention.benchmarks.gnn.run_scripts import run_city_networks_exp as runner
from quark_attention.models.transformer.custom_reformer.lsh_attention import LSHSelfAttention
from quark_attention.utils.gnn_common import clone_state_dict_to_cpu

METHODS = ("quark", "lsh", "performer", "linear_transformer", "efficient_attention", "isab")


def _model(method: str, nodes: int, *args: str) -> NodeReformer:
    """Build the exact method config, including full-context padding."""
    config = runner.get_experiment_config(["--backbone", "products", "--config", f"city_networks_{method}", *args])
    runner.set_context_length(config=config, nodes=nodes)
    return NodeReformer(
        config=config.reformer_config,
        in_channels=FEATURES,
        num_classes=CLASSES,
        use_batch_norm=config.use_batch_norm,
        use_gcn=config.use_gcn,
    )


def _step(model: NodeReformer, data: Data, targets: training.SplitTargets) -> tuple[training.NodeMetrics, float, float]:
    """Exercise one common CPU update with the existing optimizer and schedule."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    return training.train_step(
        model=model,
        data=data,
        targets=targets,
        optimizer=optimizer,
        scheduler=get_cosine_schedule_with_warmup(optimizer, 0, 2),
        grad_clip_norm=5.0,
        record_diagnostics=False,
    )


@pytest.mark.parametrize("method", METHODS)
def test_common_model_emits_every_node(method: str, mocker: MockerFixture) -> None:
    """Send train and held-out nodes through one padded context with no labels."""
    graph = synthetic_city_graph()
    model = _model(method, len(graph.labels)).eval()
    data = training.model_input(graph, device=torch.device("cpu"))
    assert "y" not in data and data.batch_size == 67
    forward = mocker.spy(model.reformer_encoder, "forward")
    with torch.no_grad():
        logits, _ = model(data=data)
    assert logits.shape == (67, 10)
    assert torch.isfinite(logits).all()
    assert forward.call_args.kwargs["hidden_states"].shape == (1, 128, 128)
    attention_mask = forward.call_args.kwargs["attention_mask"]
    assert attention_mask[0, :67].all() and not attention_mask[0, 67:].any()
    assert len(model.reformer_encoder.layers) == 2
    assert isinstance(model.bn, torch.nn.Identity)


def test_no_gcn_removes_graph_convolution_and_preserves_shared_initialization() -> None:
    """Reuse seeded weights while removing graph convolution and its parameters."""
    graph = synthetic_city_graph()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        control = _model("linear_transformer", len(graph.labels))
        control_rng = torch.get_rng_state()
        torch.manual_seed(52)
        ablation = _model("linear_transformer", len(graph.labels), "--no-gcn").eval()
        assert torch.equal(torch.get_rng_state(), control_rng)
    assert control.conv is not None and ablation.conv is None
    expected = {name: tensor for name, tensor in control.state_dict().items() if not name.startswith("conv.")}
    torch.testing.assert_close(ablation.state_dict(), expected, rtol=0, atol=0, equal_nan=True)
    with torch.no_grad():
        logits, _ = ablation(Data(x=graph.features, batch_size=len(graph.labels)))
    assert logits.shape == (len(graph.labels), CLASSES)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("method", ("quark", "lsh"))
def test_sparse_forward_returns_original_node_order(method: str) -> None:
    """Check inverse sorting via node relabeling inside a single attention chunk."""
    graph = synthetic_city_graph(nodes=19)
    model = _model(method, 19).eval()
    order = torch.randperm(19, generator=torch.Generator().manual_seed(99))
    relabeled = replace(graph, features=graph.features[order], edges=order.argsort()[graph.edges])
    with torch.no_grad():
        torch.manual_seed(50)
        original = model(data=training.model_input(graph, device=torch.device("cpu")))[0]
        torch.manual_seed(50)
        permuted = model(data=training.model_input(relabeled, device=torch.device("cpu")))[0]
    torch.testing.assert_close(permuted, original[order], atol=3e-6, rtol=1e-5)


def test_quark_gradient_uses_training_labels_only() -> None:
    """Change every held-out label and check the full QuARK update is unchanged."""
    graph = synthetic_city_graph()
    changed = replace(graph, labels=torch.where(graph.masks[0], graph.labels, (graph.labels + 1) % CLASSES))
    model = _model("quark", len(graph.labels))
    same_model = _model("quark", len(graph.labels))
    same_model.load_state_dict(deepcopy(model.state_dict()))
    steps = []
    for instance, candidate in ((model, graph), (same_model, changed)):
        torch.manual_seed(52)
        train, _, _ = training.split_targets(candidate, device=torch.device("cpu"))
        steps.append(_step(instance, training.model_input(candidate, device=torch.device("cpu")), train))
    assert steps[0] == steps[1]
    task, auxiliary, total = steps[0]
    assert auxiliary > 0
    assert total == pytest.approx(task.loss + auxiliary)
    for original, unaffected in zip(model.parameters(), same_model.parameters(), strict=True):
        if original.grad is not None:
            assert torch.isfinite(original.grad).all()
            torch.testing.assert_close(original.grad, unaffected.grad, rtol=0, atol=0)
        torch.testing.assert_close(original, unaffected, rtol=0, atol=0)


def test_validation_and_test_use_their_own_indices() -> None:
    """Evaluate exactly the validation or test labels supplied to the objective."""
    logits = torch.tensor([[9.0, 0.0], [0.0, 9.0], [9.0, 0.0], [0.0, 9.0]])
    validation = training.SplitTargets(torch.tensor([1]), torch.tensor([1]))
    test = training.SplitTargets(torch.tensor([0, 2]), torch.tensor([1, 1]))
    val_loss, val_acc = training.masked_metrics(logits, validation)
    test_loss, test_acc = training.masked_metrics(logits, test)
    assert val_acc.item() == 1.0 and test_acc.item() == 0.0
    assert val_loss.item() < test_loss.item()


def test_controller_interval_and_checkpoint_state(tmp_path: Path) -> None:
    """Update at real training forwards 0 and 2, then restore the chosen state."""
    graph = synthetic_city_graph()
    model = _model("quark", len(graph.labels), "--quark-controller-interval-steps", "2")
    device = torch.device("cpu")
    train, val, _ = training.split_targets(graph, device=device)
    data = training.model_input(graph, device=device)
    encoder = model.reformer_encoder
    observed = []
    for _ in range(3):
        _step(model, data, train)
        observed.append(encoder.quark_uniformity_last_update_step.item())
        training.evaluate(model, data, val)
    assert observed == [0, 0, 2]
    assert encoder.quark_uniformity_controller_step.item() == 3

    path = tmp_path / "best.pt"
    training.save_best_model_checkpoint(
        checkpoint_path=path, model_state_dict=clone_state_dict_to_cpu(model), metadata={"best_epoch": 3}
    )
    fresh = _model("quark", len(graph.labels), "--quark-controller-interval-steps", "2")
    metadata = training.restore_best_checkpoint(model=fresh, checkpoint_path=path)
    assert metadata == {"best_epoch": 3}
    assert fresh.reformer_encoder.quark_uniformity_controller_step.item() == 3
    assert training.evaluate(model, data, val) == training.evaluate(fresh, data, val)


@pytest.mark.parametrize(
    "args",
    (
        ["--city", "rome"],
        ["--phase", "comparison", "--backbone", "products"],
        ["--split-seed", "52"],
        ["--use-bf16-amp"],
        ["--validate-every-epochs", "0"],
        ["--patience-epochs", "0"],
        ["--patience-epochs", "50", "--disable-early-stopping"],
        ["--tensorboard-log-steps", "1"],
        ["--config", "city_networks_lsh", "--quark-controller-interval-steps", "2"],
        ["--config", "city_networks_lsh", "--quark-routing-loss-weight", "0.05"],
        ["--quark-routing-loss-weight", "nan"],
        ["--quark-routing-loss-weight", "-1"],
        ["--backbone", "graphgps", "--config", "city_networks_dense"],
        ["--backbone", "products", "--offload-saved-tensors"],
        ["--graphgps-width", "32"],
        ["--backbone", "graphgps", "--random-walk-pe"],
        ["--backbone", "graphgps", "--warmup-steps-fraction", "-0.01"],
        ["--phase", "comparison", "--num-epochs", "9999"],
        ["--phase", "comparison", "--num-epochs", "10001"],
        ["--phase", "comparison", "--patience", "25"],
        ["--phase", "comparison", "--patience-epochs", "2500"],
        ["--phase", "comparison", "--warmup-steps-fraction", "0"],
        ["--phase", "comparison", "--warmup-steps", "99"],
        ["--phase", "smoke", "--num-epochs", "5", "--warmup-steps", "6"],
        ["--warmup-steps", "-1"],
        ["--warmup-steps", "100", "--warmup-steps-fraction", "0.01"],
        ["--quark-fixed-uniformity-weight", "1", "--quark-target-utilization", "0.1"],
        ["--quark-num-bits", "31"],
        ["--config", "city_networks_lsh", "--lsh-bucket-factors", "15", "16"],
        ["--lsh-num-hashes", "2"],
        ["--config", "city_networks_lsh", "--lsh-num-hashes", "0"],
        ["--config", "city_networks_lsh", "--lsh-num-hashes", "-1"],
        ["--config", "city_networks_lsh", "--lsh-num-hashes", "2.5"],
        ["--isab-num-inducing-points", "64"],
        ["--config", "city_networks_isab", "--isab-num-inducing-points", "0"],
    ),
)
def test_runner_rejects_incompatible_settings(args: list[str]) -> None:
    """Fail early when a command cannot satisfy the declared protocol."""
    with pytest.raises(SystemExit) as error:
        runner.get_experiment_config(args)
    assert error.value.code == 2


def test_graphgps_defaults_match_the_fixed_weight_paris_pilot() -> None:
    """Resolve the archived Paris architecture and routing settings with a fixed training budget."""
    config = runner.get_experiment_config([])
    settings = training.protocol_settings(config)
    assert config.backbone == "graphgps" and config.offload_saved_tensors
    assert config.method == "quark" and config.seed == 0 and config.patience is None
    assert config.num_epochs == 10_000 and config.validation_every_epochs == 100
    assert settings["hidden_size"] == 128 and settings["feed_forward_size"] == 256
    assert settings["num_layers"] == 16 and settings["num_heads"] == 1
    assert settings["use_gcn"] and settings["use_batch_norm"] and settings["random_walk_pe_steps"] == 0
    assert settings["trunk_dropout"] == 0.2
    assert settings["learning_rate"] == 0.0005 and settings["weight_decay"] == 1e-5
    assert settings["learning_rate_schedule"] == "constant" and settings["grad_clip_norm"] is None
    assert settings["warmup_steps_fraction"] == 0
    attention = config.reformer_config.config_attention
    assert attention is not None and attention.config_bucket_attention is not None
    router = attention.config_bucket_attention.config_quark_attention
    assert router is not None and router.num_bits == 10 and router.share_routing_encoder
    assert not router.quark_auxiliary_detach_samples and not router.attention_bucket_auto_uniformity
    assert router.quark_attention_backend == "sorted_chunk_plus_chunk_summary"
    assert router.attention_bucket_uniformity_weight == 2.0
    assert router.attention_bucket_routing_loss_weight == 0.00213333312


@pytest.mark.parametrize(("method", "padded_nodes"), [("performer", 67), ("quark", 128), ("lsh", 128)])
def test_graphgps_cli_persists_metrics_checkpoint_and_tensorboard(
    tmp_path: Path, method: str, padded_nodes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the GraphGPS CLI on CPU and check its metrics, checkpoint, and TensorBoard events.

    Args:
        tmp_path: Temporary directory for the experiment outputs.
        method: Global attention operator under test.
        padded_nodes: Expected attention context length after internal padding.
        monkeypatch: Pytest fixture used to set the subprocess import path.
    """
    arguments: list[str] = [
        "--backbone",
        "graphgps",
        "--config",
        f"city_networks_{method}",
        "--phase",
        "smoke",
        "--num-epochs",
        "3",
        "--validate-every-epochs",
        "5",
        "--tensorboard-log-steps",
        "2",
        "--disable-tqdm",
        "--experiments-dir",
        str(tmp_path),
        "--unique-postfix",
        "smoke",
    ]
    if method == "lsh":
        arguments.extend(["--lsh-bucket-factors", "32", "32", "--lsh-num-hashes", "2", "--warmup-steps", "2"])
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[4] / "src"))
    subprocess.run([sys.executable, "-m", runner.__name__, *arguments], check=True)

    run = tmp_path / f"city_networks_synthetic_graphgps_{method}_smoke" / "run_01"
    result = json.loads((run / "run_result.json").read_text())
    config = json.loads((run / "effective_config.json").read_text())
    assert result["protocol"]["backbone"] == config["backbone"] == "graphgps"
    assert config["graphgps_config"]["feed_forward_size"] == config["feed_forward_size"] == 256
    assert result["phase"] == "smoke" and result["optimizer_steps"] == 3
    assert result["context_nodes"] == 67 and result["padded_context_nodes"] == padded_nodes
    assert result["validation_passes"] == 2 and 0 <= result["test_acc"] <= 1
    checkpoint_path = run / "best_model_checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["metadata"]["global_step"] == result["best_global_step"]
    best = runner.get_experiment_config(arguments)
    runner.set_context_length(config=best, nodes=67)
    restored = training._build_model(best, in_channels=FEATURES)
    training.restore_best_checkpoint(model=restored, checkpoint_path=checkpoint_path)
    graph = synthetic_city_graph()
    device = torch.device("cpu")
    _, _, test = training.split_targets(graph, device=device)
    # LSH test accuracy depends on the RNG state after training.
    if method == "lsh":
        bucket = config["graphgps_config"]["config_attention"]["config_bucket_attention"]["config_lsh_attention"]
        assert bucket == {"num_buckets": [32, 32], "num_hashes": 2}
        assert config["warmup_steps"] == result["protocol"]["warmup_steps"] == 2
        layers = [layer for layer in restored.modules() if isinstance(layer, LSHSelfAttention)]
        assert len(layers) == 16 and all(layer.num_hashes == 2 for layer in layers)
        assert 0 <= training.evaluate(restored, training.model_input(graph, device=device), test).accuracy <= 1
    else:
        assert (
            training.evaluate(restored, training.model_input(graph, device=device), test).accuracy == result["test_acc"]
        )
    events = EventAccumulator(str(run / "tensorboard_logs")).Reload()
    assert [point.step for point in events.Scalars("train/epoch/loss")] == [1, 2, 3]
    rates = [point.value for point in events.Scalars("train/epoch/lr")]
    assert rates == pytest.approx([2.5e-4 if method == "lsh" else 5e-4, 5e-4, 5e-4])
    assert [point.step for point in events.Scalars("validate/epoch/acc")] == [1, 3]
    if method == "quark":
        assert events.Scalars("train/epoch/loss_attention_bucket_routing")[0].value > 0
        tags = events.Tags()
        bucket = "train/step/bucket_attention/layer_0/"
        assert bucket + "bucket_ids" in tags["histograms"]
        assert bucket + "same_bucket_attention_mass_lift" in tags["scalars"]
        assert [point.step for point in events.Histograms(bucket + "hard_one_fraction_per_head_bit")] == [1]


def test_repeated_city_cli_preserves_all_existing_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject reuse of a completed output identifier before changing metadata or logs."""
    command = [
        sys.executable,
        "-m",
        runner.__name__,
        "--phase",
        "smoke",
        "--config",
        "city_networks_linear_transformer",
        "--num-epochs",
        "1",
        "--experiments-dir",
        str(tmp_path),
        "--unique-postfix",
        "repeat",
        "--disable-tqdm",
    ]
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[4] / "src"))
    subprocess.run(command, check=True, capture_output=True, text=True)
    series = tmp_path / "city_networks_synthetic_graphgps_linear_transformer_repeat"

    def snapshot() -> dict[Path, tuple[int, bytes]]:
        """Capture content and modification times of the completed output files."""
        return {
            path.relative_to(series): (path.stat().st_mtime_ns, path.read_bytes())
            for path in series.rglob("*")
            if path.is_file()
        }

    original = snapshot()
    assert Path("run_01/run_result.json") in original
    assert Path("effective_config.json") in original
    repeated = subprocess.run([*command, "--learning-rate", "0.0002"], capture_output=True, text=True, check=False)
    assert repeated.returncode != 0
    assert "Experiment directory is already in use" in repeated.stderr
    assert snapshot() == original


@pytest.mark.parametrize(("diagnostic_interval", "random_walk_steps", "use_gcn"), [(0, 0, True), (1, 16, False)])
def test_cpu_smoke_persists_selected_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diagnostic_interval: int, random_walk_steps: int, use_gcn: bool
) -> None:
    """Run the CLI end to end and check saved metadata and validation-selected testing."""
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[4] / "src"))
    subprocess.run(
        [
            sys.executable,
            "-m",
            runner.__name__,
            "--backbone",
            "products",
            "--phase",
            "smoke",
            "--num-epochs",
            "2",
            "--validate-every-epochs",
            "4",
            "--tensorboard-log-steps",
            str(diagnostic_interval),
            "--disable-tqdm",
            "--disable-early-stopping",
            "--experiments-dir",
            str(tmp_path),
            "--unique-postfix",
            "smoke",
            *(["--random-walk-pe"] if random_walk_steps > 0 else []),
            *([] if use_gcn else ["--no-gcn"]),
        ],
        check=True,
    )
    run = tmp_path / "city_networks_synthetic_quark_smoke" / "run_01"
    result = json.loads((run / "run_result.json").read_text())
    config = json.loads((run / "effective_config.json").read_text())
    assert result["phase"] == "smoke" and result["device"] == "cpu"
    assert result["optimizer_steps"] == result["best_epoch"] == result["best_global_step"] == 2
    assert result["context_nodes"] == config["context_nodes"] == 67
    assert result["input_features"] == config["input_features"] == FEATURES + random_walk_steps
    assert result["protocol"]["random_walk_pe_steps"] == config["random_walk_pe_steps"] == random_walk_steps
    assert result["padded_context_nodes"] == 128
    assert result["protocol"]["num_layers"] == config["num_layers"] == 2
    assert result["protocol"]["use_batch_norm"] is config["use_batch_norm"] is False
    assert result["protocol"]["use_gcn"] is config["use_gcn"] is use_gcn
    assert result["validation_passes"] == 1 and result["test_acc"] >= 0
    assert result["split_sha256"] == config["split_sha256"]
    assert len((run / "history.jsonl").read_text().splitlines()) == 2
    events = EventAccumulator(str(run / "tensorboard_logs")).Reload()
    assert [point.step for point in events.Scalars("train/epoch/loss")] == [1, 2]
    assert [point.step for point in events.Scalars("train/epoch/acc")] == [1, 2]
    assert [point.step for point in events.Scalars("train/epoch/lr")] == [1, 2]
    (val_accuracy,) = events.Scalars("validate/epoch/acc")
    assert val_accuracy.step == 2 and val_accuracy.value == pytest.approx(result["val_acc"])
    assert [point.step for point in events.Scalars("validate/epoch/loss")] == [2]
    tags = events.Tags()
    if diagnostic_interval == 0:
        assert len(tags["histograms"]) == 0
        assert not any(tag.startswith("train/step/") for tag in tags["scalars"])
    else:
        bucket = "train/step/bucket_attention/layer_0/"
        assert bucket + "bucket_ids" in tags["histograms"]
        assert bucket + "hard_one_fraction_per_head_bit" in tags["histograms"]
        assert bucket + "same_bucket_attention_mass_lift" in tags["scalars"]
        assert "train/step/attention_bucket_uniformity_controller/utilization_ema" in tags["scalars"]
    assert (run / "best_model_checkpoint.pt").is_file()
    masks = torch.load(run / result["split_masks_file"], weights_only=True)
    graph = synthetic_city_graph()
    for name, mask in zip(graph.split_names, graph.masks, strict=True):
        assert torch.equal(masks[name], mask)


def test_graphgps_comparison_warms_up_then_keeps_learning_rate_constant(tmp_path: Path, mocker: MockerFixture) -> None:
    """Verify learning-rate logging and full-budget execution when validation accuracy ties."""
    config = runner.get_experiment_config(
        [
            "--phase",
            "comparison",
            "--config",
            "city_networks_linear_transformer",
            "--device",
            "cpu",
            "--validate-every-epochs",
            "2",
            "--disable-tqdm",
        ]
    )
    assert config.num_warmup_steps == 100
    config.num_epochs = 102
    config.reformer_config.attn_layers = config.reformer_config.attn_layers[:1]
    graph = synthetic_city_graph()
    runner.set_context_length(config=config, nodes=len(graph.labels))
    mocker.patch.object(training, "evaluate", return_value=training.NodeMetrics(1.03, 0.2))

    result = training.run_city_networks_experiment(
        graph=graph,
        config=config,
        experiment_dir=tmp_path,
        device=torch.device("cpu"),
        best_model_checkpoint_path=tmp_path / "best.pt",
    )

    events = EventAccumulator(str(tmp_path / "tensorboard_logs")).Reload()
    rates = [point.value for point in events.Scalars("train/epoch/lr")]
    assert rates[:100] == pytest.approx([config.learning_rate * step / 100 for step in range(1, 101)])
    assert rates[99:] == pytest.approx([config.learning_rate] * 3)
    assert result["optimizer_steps"] == 102 and result["best_epoch"] == 1
    assert result["stopped_early"] is False
    assert result["protocol"]["warmup_steps"] == 100
    assert result["protocol"]["learning_rate_schedule"] == "linear_warmup_then_constant"


@pytest.mark.parametrize("phase", ("preliminary", "diagnostics"))
def test_graphgps_tuning_supports_fixed_warmup_with_patience_and_test(phase: str) -> None:
    """Preserve optional test evaluation and early stopping with an exact warmup count."""
    args = ["--phase", phase, "--num-epochs", "1200", "--patience", "25", "--evaluate-test"]
    config = runner.get_experiment_config([*args, "--warmup-steps", "100"])
    settings = training.protocol_settings(config)
    assert settings["warmup_steps"] == 100 and settings["warmup_steps_fraction"] == 100 / 1200
    assert settings["learning_rate_schedule"] == "linear_warmup_then_constant"
    assert settings["patience"] == 25 and settings["evaluate_test"] is True
    assert runner.get_experiment_config(args).num_warmup_steps == 0


def test_epoch_patience_stops_between_regular_validation_checks(tmp_path: Path, mocker: MockerFixture) -> None:
    """Validate at the patience deadline, retaining the earlier best on a tie."""
    config = runner.get_experiment_config(
        [
            "--backbone",
            "products",
            "--phase",
            "smoke",
            "--num-epochs",
            "8",
            "--validate-every-epochs",
            "3",
            "--patience-epochs",
            "2",
            "--patience-min-epochs",
            "0",
            "--disable-tensorboard",
            "--disable-tqdm",
        ]
    )
    graph = synthetic_city_graph()
    runner.set_context_length(config=config, nodes=len(graph.labels))
    validation = mocker.patch.object(training, "evaluate", return_value=training.NodeMetrics(1.03, 0.2))

    result = training.run_city_networks_experiment(
        graph=graph,
        config=config,
        experiment_dir=tmp_path,
        device=torch.device("cpu"),
        best_model_checkpoint_path=tmp_path / "best.pt",
    )

    rows = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows if "val_acc" in row] == [3, 5]
    assert result["stopped_early"] is True
    assert result["epochs_trained"] == 5 and result["best_epoch"] == 3
    assert validation.call_count == 3  # Two validation checks and the final smoke-test evaluation.


def test_quark_routing_loss_override_is_local_to_run() -> None:
    """Raise the auxiliary coefficient while preserving fixed uniformity and the default config."""
    override = runner.get_experiment_config(["--quark-routing-loss-weight", "0.05"])
    default = runner.get_experiment_config([])
    for config, weight in ((override, 0.05), (default, 0.00213333312)):
        attention = config.reformer_config.config_attention
        assert attention is not None and attention.config_bucket_attention is not None
        router = attention.config_bucket_attention.config_quark_attention
        assert router is not None
        assert router.attention_bucket_routing_loss_weight == weight
        assert router.attention_bucket_uniformity_weight == 2.0
        assert not router.attention_bucket_auto_uniformity
