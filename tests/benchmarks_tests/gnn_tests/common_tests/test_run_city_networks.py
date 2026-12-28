"""Exercise full-context training, masking, and checkpoint restoration on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pytest_mock import MockerFixture
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from quark_attention.benchmarks.gnn.city_networks_data import FEATURES, synthetic_city_graph
from quark_attention.benchmarks.gnn.common import run_city_networks as training
from quark_attention.benchmarks.gnn.run_scripts import run_city_networks_exp as runner
from quark_attention.models.transformer.custom_reformer.lsh_attention import LSHSelfAttention
from quark_attention.utils.gnn_common import clone_state_dict_to_cpu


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
    config = runner.get_experiment_config(["--quark-auto-uniformity", "--quark-controller-interval-steps", "2"])
    runner.set_context_length(config=config, nodes=len(graph.labels))
    model = training._build_model(config, in_channels=FEATURES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    device = torch.device("cpu")
    train, val, _ = training.split_targets(graph, device=device)
    data = training.model_input(graph, device=device)
    encoder = model.trunk
    observed = []
    for _ in range(3):
        training.train_step(
            model=model, data=data, targets=train, optimizer=optimizer, scheduler=None, record_diagnostics=False
        )
        observed.append(encoder.quark_uniformity_last_update_step.item())
        training.evaluate(model, data, val)
    assert observed == [0, 0, 2]
    assert encoder.quark_uniformity_controller_step.item() == 3

    path = tmp_path / "best.pt"
    training.save_best_model_checkpoint(
        checkpoint_path=path, model_state_dict=clone_state_dict_to_cpu(model), metadata={"best_epoch": 3}
    )
    fresh = training._build_model(config, in_channels=FEATURES)
    metadata = training.restore_best_checkpoint(model=fresh, checkpoint_path=path)
    assert metadata == {"best_epoch": 3}
    assert fresh.trunk.quark_uniformity_controller_step.item() == 3
    assert training.evaluate(model, data, val) == training.evaluate(fresh, data, val)


@pytest.mark.parametrize(
    "args",
    (
        ["--city", "rome"],
        ["--backbone", "products"],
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
        ["--config", "city_networks_dense"],
        ["--graphgps-width", "32"],
        ["--random-walk-pe"],
        ["--no-gcn"],
        ["--warmup-steps-fraction", "-0.01"],
        ["--phase", "comparison", "--num-epochs", "6999"],
        ["--phase", "comparison", "--num-epochs", "10000"],
        ["--phase", "comparison", "--patience", "25"],
        ["--phase", "comparison", "--patience-epochs", "2500"],
        ["--phase", "comparison", "--warmup-steps-fraction", "0"],
        ["--phase", "comparison", "--warmup-steps", "99"],
        ["--phase", "comparison", "--learning-rate", "0.001"],
        ["--phase", "comparison", "--validate-every-epochs", "50"],
        ["--phase", "comparison", "--timing-warmup-steps", "0"],
        ["--phase", "comparison", "--no-offload-saved-tensors"],
        ["--phase", "comparison", "--device", "cpu"],
        ["--phase", "comparison", "--config", "city_networks_custom"],
        ["--phase", "comparison", "--seed", "54"],
        ["--phase", "comparison", "--quark-fixed-uniformity-weight", "2.5"],
        ["--phase", "comparison", "--config", "city_networks_lsh", "--lsh-num-hashes", "2"],
        ["--phase", "comparison", "--config", "city_networks_isab", "--isab-num-inducing-points", "32"],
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


def test_graphgps_defaults_match_the_paper() -> None:
    """Use the paper model and schedule with one run when invoked outside comparison."""
    config = runner.get_experiment_config([])
    settings = training.protocol_settings(config)
    assert settings["backbone"] == "graphgps" and config.offload_saved_tensors
    assert config.method == "quark" and config.seed == 52 and config.patience is None
    assert config.num_epochs == 7_000 and config.num_experiments == 1 and config.validation_every_epochs == 100
    assert settings["hidden_size"] == 128 and settings["feed_forward_size"] == 256
    assert settings["num_layers"] == 16 and settings["num_heads"] == 1
    assert settings["head_dim"] == 128 and settings["chunk_length"] == 64
    assert settings["use_gcn"] and settings["use_batch_norm"] and settings["random_walk_pe_steps"] == 0
    assert settings["trunk_dropout"] == 0.2
    assert settings["learning_rate"] == 0.0005 and settings["weight_decay"] == 1e-5
    assert settings["learning_rate_schedule"] == "linear_warmup_then_constant" and settings["grad_clip_norm"] is None
    assert settings["warmup_steps"] == 100 and settings["warmup_steps_fraction"] == 100 / 7_000
    attention = config.graphgps_config.config_attention
    assert attention.config_bucket_attention is not None
    router = attention.config_bucket_attention.config_quark_attention
    assert router is not None and router.num_bits == 12 and router.share_routing_encoder
    assert not router.quark_auxiliary_detach_samples and not router.attention_bucket_auto_uniformity
    assert router.quark_attention_backend == "sorted_chunk_plus_chunk_summary"
    assert router.attention_bucket_uniformity_weight == 2.25
    assert router.attention_bucket_routing_loss_weight == 0.00213333312
    assert router.encoder_dropout_prob == 0.1 and router.num_samples == 1024


def test_paris_lsh_defaults_match_the_paper() -> None:
    """Keep Paris at one hash round and 4,096 buckets with adjacent chunks."""
    config = runner.get_experiment_config(["--config", "city_networks_lsh", "--phase", "comparison"])
    attention = config.graphgps_config.config_attention
    assert attention.config_bucket_attention is not None
    bucket = attention.config_bucket_attention
    assert bucket.num_chunks_before == bucket.num_chunks_after == 1
    lsh = bucket.config_lsh_attention
    assert lsh is not None and lsh.num_buckets == [64, 64] and lsh.num_hashes == 1


def test_paris_performer_and_isab_defaults_match_the_paper() -> None:
    """Keep the selected Paris random-feature and inducing-point counts."""
    performer = runner.get_experiment_config(["--config", "city_networks_performer", "--phase", "comparison"])
    isab = runner.get_experiment_config(["--config", "city_networks_isab", "--phase", "comparison"])
    performer_attention = performer.graphgps_config.config_attention
    isab_attention = isab.graphgps_config.config_attention
    assert performer_attention.performer_num_random_features == 266
    assert isab_attention.isab_num_inducing_points == 64


def test_paris_comparison_accepts_an_explicit_paper_seed() -> None:
    """Allow reproducing one seed with explicitly stated matching settings."""
    config = runner.get_experiment_config(
        [
            "--phase",
            "comparison",
            "--seed",
            "54",
            "--num-experiments",
            "1",
            "--learning-rate",
            "0.0005",
            "--validate-every-epochs",
            "100",
            "--quark-fixed-uniformity-weight",
            "2.25",
            "--quark-routing-loss-weight",
            "0.00213333312",
        ]
    )
    assert config.seed == 54 and config.num_experiments == 1


@pytest.mark.parametrize("error_type", (FloatingPointError, torch.cuda.OutOfMemoryError, KeyboardInterrupt))
def test_city_run_persists_failures_without_a_result(
    tmp_path: Path, mocker: MockerFixture, error_type: type[BaseException]
) -> None:
    """Record the failure and propagate the exception even without a completed run."""
    graph = synthetic_city_graph()
    config = runner.get_experiment_config(["--phase", "smoke", "--disable-tensorboard"])
    runner.set_context_length(config=config, nodes=len(graph.labels))
    error = error_type("training failure")
    mocker.patch.object(training, "_fit", side_effect=error)

    with pytest.raises(error_type) as raised:
        training.run_city_networks_experiment(
            graph=graph,
            config=config,
            experiment_dir=tmp_path,
            device=torch.device("cpu"),
            best_model_checkpoint_path=tmp_path / "best.pt",
        )

    assert raised.value is error
    failure = json.loads((tmp_path / "failure.json").read_text())
    assert failure["error_type"] == error_type.__name__ and failure["error"] == "training failure"
    assert failure["optimizer_steps"] == 0 and failure["stage"] == "construction"
    assert failure["graph_sha256"] == graph.graph_sha256
    expected_status = "out_of_memory" if error_type is torch.cuda.OutOfMemoryError else "failed"
    assert failure["status"] == expected_status
    assert not (tmp_path / "run_result.json").exists()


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
    model_config = config["graphgps_config"]
    assert set(model_config) == {
        "attn_layers",
        "hidden_size",
        "feed_forward_size",
        "dropout",
        "config_attention",
        "max_sequence_length",
    }
    assert model_config["feed_forward_size"] == config["feed_forward_size"] == 256
    assert model_config["dropout"] == config["trunk_dropout"] == 0.2
    assert result["protocol"]["num_layers"] == config["num_layers"] == 16
    assert result["input_features"] == FEATURES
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
    warmup_steps = 2 if method == "lsh" else 3
    assert rates == pytest.approx([5e-4 * min(step / warmup_steps, 1.0) for step in range(1, 4)])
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


def test_graphgps_comparison_warms_up_then_keeps_learning_rate_constant(tmp_path: Path, mocker: MockerFixture) -> None:
    """Verify learning-rate logging and full-budget execution when validation accuracy ties."""
    config = runner.get_experiment_config(
        ["--phase", "comparison", "--config", "city_networks_linear_transformer", "--disable-tqdm"]
    )
    assert config.num_warmup_steps == 100
    config.device_name = "cpu"
    config.offload_saved_tensors = False
    config.validation_every_epochs = 2
    config.num_epochs = 102
    config.graphgps_config.attn_layers = config.graphgps_config.attn_layers[:1]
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
    config = runner.get_experiment_config([*args, "--warmup-steps", "40"])
    settings = training.protocol_settings(config)
    assert settings["warmup_steps"] == 40 and settings["warmup_steps_fraction"] == 40 / 1200
    assert settings["learning_rate_schedule"] == "linear_warmup_then_constant"
    assert settings["patience"] == 25 and settings["evaluate_test"] is True
    assert runner.get_experiment_config(args).num_warmup_steps == 100
    assert runner.get_experiment_config([*args, "--warmup-steps", "0"]).num_warmup_steps == 0


def test_graphgps_default_warmup_fits_a_short_smoke_run() -> None:
    """A budget shorter than the default warmup reaches the base rate on the last update."""
    config = runner.get_experiment_config(["--phase", "smoke", "--num-epochs", "3"])
    assert config.num_experiments == 1
    assert config.num_warmup_steps == 3 and config.warmup_steps_fraction == 1.0


def test_epoch_patience_stops_between_regular_validation_checks(tmp_path: Path, mocker: MockerFixture) -> None:
    """Validate at the patience deadline, retaining the earlier best on a tie."""
    config = runner.get_experiment_config(
        [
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
    config.graphgps_config.attn_layers = config.graphgps_config.attn_layers[:1]
    graph = synthetic_city_graph()
    runner.set_context_length(config=config, nodes=len(graph.labels))
    validation = mocker.patch.object(
        training, "evaluate", side_effect=[training.NodeMetrics(1.03, score) for score in (0.1, 0.2, 0.2, 0.2)]
    )

    result = training.run_city_networks_experiment(
        graph=graph,
        config=config,
        experiment_dir=tmp_path,
        device=torch.device("cpu"),
        best_model_checkpoint_path=tmp_path / "best.pt",
    )

    rows = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [row["epoch"] for row in rows if "val_acc" in row] == [1, 3, 5]
    assert result["stopped_early"] is True
    assert result["epochs_trained"] == 5 and result["best_epoch"] == 3
    assert validation.call_count == 4  # Three validation checks and the final smoke-test evaluation.


def test_quark_routing_loss_override_is_local_to_run() -> None:
    """Raise the auxiliary coefficient while preserving fixed uniformity and the default config."""
    override = runner.get_experiment_config(["--quark-routing-loss-weight", "0.05"])
    default = runner.get_experiment_config([])
    for config, weight in ((override, 0.05), (default, 0.00213333312)):
        attention = config.graphgps_config.config_attention
        assert attention.config_bucket_attention is not None
        router = attention.config_bucket_attention.config_quark_attention
        assert router is not None
        assert router.attention_bucket_routing_loss_weight == weight
        assert router.attention_bucket_uniformity_weight == 2.25
        assert not router.attention_bucket_auto_uniformity
