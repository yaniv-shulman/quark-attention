"""Check the paper experiment launcher commands."""

import shlex
import subprocess
from pathlib import Path

import pytest

from quark_attention.benchmarks.gnn.common.run_city_networks import protocol_settings
from quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp import get_experiment_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("suite", "commands", "runs", "epochs"),
    [
        ("malnet-tiny", 6, 18, 100),
        ("openabc-d", 7, 18, 5),
        ("products", 6, 18, 13),
        ("malnet-ablations", 4, 12, 100),
        ("malnet-router-sharing", 4, 12, 100),
        ("malnet-diagnostics", 7, 7, 100),
        ("products-diagnostics", 7, 7, 10),
    ],
)
def test_launcher_lists_the_paper_runs(
    suite: str,
    commands: int,
    runs: int,
    epochs: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the reported run matrix and that dry runs leave no outputs."""
    output = tmp_path / "path with spaces"
    monkeypatch.setenv("QUA_OUT_DIR", str(output))
    result = subprocess.run(
        ["bash", str(ROOT / "experiments/reproduce.sh"), suite, "--dry-run"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    arguments = [shlex.split(line) for line in result.stdout.splitlines()]
    assert len(arguments) == commands
    assert sum(int(args[args.index("--num-experiments") + 1]) for args in arguments) == runs
    assert {int(args[args.index("--num-epochs") + 1]) for args in arguments} == {epochs}
    assert not output.exists()
    if suite == "openabc-d":
        diagnostic, *timed = arguments
        assert diagnostic[diagnostic.index("--seed") + 1] == "52"
        assert "--disable-tensorboard" not in diagnostic
        assert all("--disable-tensorboard" in args for args in timed)
    if suite == "malnet-router-sharing":
        assert [args[args.index("--config") + 1] for args in arguments] == [
            "malnet_tiny.malnet_tiny_quark",
            "malnet_tiny.malnet_tiny_quark_layerwise_param_matched",
            "malnet_tiny.malnet_tiny_quark_shared_wide",
            "malnet_tiny.malnet_tiny_quark_layerwise",
        ]
        for args in arguments:
            assert args[args.index("--seed") + 1] == "52"
            assert args[args.index("--num-experiments") + 1] == "3"
            assert "--disable-early-stopping" in args
            assert "--disable-tensorboard" in args
    if suite == "products-diagnostics":
        quark = arguments[:-1]
        caps = {
            float(args[args.index("--quark-target-utilization") + 1]): int(
                args[args.index("--quark-uniformity-weight-max") + 1]
            )
            for args in quark
        }
        assert caps == {
            0.015: 100,
            0.025: 100,
            0.0375: 100,
            0.05: 10,
            0.10: 10,
            0.20: 100,
        }


@pytest.mark.parametrize("city", ("paris", "shanghai", "la", "london"))
def test_city_launcher_defaults_to_the_graphgps_protocol(
    city: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve all six default launcher commands to the same fixed-budget GraphGPS protocol."""
    output = tmp_path / "city results"
    monkeypatch.setenv("QUA_OUT_DIR", str(output))
    result = subprocess.run(
        ["bash", str(ROOT / "experiments/reproduce.sh"), f"city-networks-{city}", "--dry-run"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [shlex.split(line) for line in result.stdout.splitlines()]
    assert len(rows) == 6
    for row in rows:
        assert row[row.index("--city") + 1] == city
        assert row[row.index("--phase") + 1] == "preliminary"
        config = get_experiment_config(row[5:])
        assert config.backbone == "graphgps" and config.reformer_config.hidden_size == 128
        assert config.num_epochs == 10_000 and config.num_experiments == 1 and config.seed == 0
        assert config.validation_every_epochs == 100 and config.evaluate_test and config.offload_saved_tensors
        assert config.tensorboard_log_steps == 0 and config.log_to_tensorboard_global
        assert config.patience is None and config.patience_epochs is None
        assert Path(row[row.index("--experiments-dir") + 1]).parent == (
            output / "experiments" / "city-networks" / city / "preliminary"
        )
    assert not output.exists()


def test_city_comparison_uses_the_same_budget_and_warmup_for_all_methods(tmp_path: Path) -> None:
    """Resolve all six final Paris commands to the same fixed-budget protocol."""
    command = [
        "bash",
        str(ROOT / "experiments/reproduce.sh"),
        "city-networks-paris",
        "--dry-run",
        "--phase",
        "comparison",
    ]
    output = subprocess.run(
        command,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [shlex.split(line) for line in output.stdout.splitlines()]
    assert len(rows) == 6
    protocols = []
    for row in rows:
        config = get_experiment_config(row[5:])
        assert config.backbone == "graphgps" and config.phase == "comparison"
        assert config.seed == 52 and config.num_experiments == 3
        assert config.num_epochs == 10_000 and config.warmup_steps_fraction == 0.01
        assert config.patience is None and config.patience_epochs is None
        assert config.validation_every_epochs == 100 and config.tensorboard_log_steps == 0
        protocols.append(protocol_settings(config))

    assert all(protocol == protocols[0] for protocol in protocols)

    rejected = subprocess.run(
        [*command, "--patience-epochs", "2500"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert rejected.returncode == 2


def test_city_diagnostic_launcher_sets_requested_logging_interval(tmp_path: Path) -> None:
    """Forward the full step diagnostic cadence only to an instrumented run."""
    base = [
        "bash",
        str(ROOT / "experiments/reproduce.sh"),
        "city-networks-paris",
        "--dry-run",
        "--method",
        "quark",
        "--tensorboard-log-steps",
        "25",
    ]
    rejected = subprocess.run(base, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert rejected.returncode == 2

    result = subprocess.run([*base, "--phase", "diagnostics"], cwd=tmp_path, capture_output=True, text=True, check=True)
    args = shlex.split(result.stdout)
    assert args[args.index("--tensorboard-log-steps") + 1] == "25"
    assert args[args.index("--phase") + 1] == "diagnostics"
    assert "--disable-tensorboard" not in args


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--phase", "diagnostics"], None),
        (["--phase", "diagnostics", "--backbone", "products"], "50"),
        (["--phase", "preliminary", "--patience-epochs", "75"], "75"),
        (["--phase", "diagnostics", "--disable-early-stopping"], None),
        (["--phase", "profile"], None),
    ],
)
def test_city_launcher_selects_epoch_patience(tmp_path: Path, options: list[str], expected: str | None) -> None:
    """Route the default, override and fixed-budget settings to the runner."""
    command = [
        "bash",
        str(ROOT / "experiments/reproduce.sh"),
        "city-networks-paris",
        "--dry-run",
        "--method",
        "quark",
        *options,
    ]
    output = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    args = shlex.split(output.stdout)
    if expected is None:
        assert "--disable-early-stopping" in args and "--patience-epochs" not in args
    else:
        assert "--disable-early-stopping" not in args
        assert args[args.index("--patience-epochs") + 1] == expected


def test_city_launcher_forwards_weight_only_to_quark(tmp_path: Path) -> None:
    """Keep the five baselines free of the QuARK routing-loss override."""
    command = [
        "bash",
        str(ROOT / "experiments/reproduce.sh"),
        "city-networks-paris",
        "--dry-run",
        "--quark-routing-loss-weight",
        "0.05",
    ]
    output = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    quark, *baselines = [shlex.split(line) for line in output.stdout.splitlines()]
    assert len(baselines) == 5
    assert quark[quark.index("--quark-routing-loss-weight") + 1] == "0.05"
    assert all("--quark-routing-loss-weight" not in args for args in baselines)


@pytest.mark.parametrize("option", ["--random-walk-pe", "--no-gcn"])
def test_city_model_options_are_city_only(tmp_path: Path, option: str) -> None:
    """Forward opt-in model options to City-Networks and reject them for published suites."""
    base = ["bash", str(ROOT / "experiments/reproduce.sh")]
    options = ["--dry-run", "--method", "quark", option]
    rejected = subprocess.run(
        [*base, "city-networks-paris", *options], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert rejected.returncode == 2
    city = subprocess.run(
        [*base, "city-networks-paris", *options, "--backbone", "products"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert option in shlex.split(city.stdout)
    products = subprocess.run([*base, "products", *options], cwd=tmp_path, capture_output=True, check=False)
    assert products.returncode == 2
