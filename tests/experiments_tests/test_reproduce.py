"""Check the paper experiment launcher commands."""

import json
import shlex
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest

from quark_attention.benchmarks.gnn.common.run_city_networks import protocol_settings
from quark_attention.benchmarks.gnn.run_scripts.run_city_networks_exp import get_experiment_config, set_context_length

ROOT = Path(__file__).resolve().parents[2]

# Fingerprints of the selected Paris attention configurations and shared protocol.
PARIS_ATTENTION_HASHES = {
    "quark": "2a939ec5ac43e75871da0020957385da40989c6f0bccc2254fcd91632a47f840",
    "lsh": "05193520cdf1bf42c420945aecd9c9c2f86e399d87974c9cb82bcef0f8feca2b",
    "performer": "994b6ddad9112cff195f0852adf3c6b61fa711a939cd7c1fde578007208c8310",
    "linear_transformer": "95ad7230a7b059ca19e7a0695c9b610e284d588d9bc35fb35b613587cc0c06bc",
    "efficient_attention": "95ad7230a7b059ca19e7a0695c9b610e284d588d9bc35fb35b613587cc0c06bc",
    "isab": "1696124db916f9fe485ab9c58fe81151ff929d1221c3b53d19006c5ed499aaa2",
}
PARIS_PROTOCOL_HASH = "17a66a46d7f92053bffe1f1c173680d65e4b81ca58b34321f0322113b837a73d"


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
        assert protocol_settings(config)["backbone"] == "graphgps"
        assert config.graphgps_config.hidden_size == 128
        assert config.num_epochs == 7_000 and config.num_experiments == 1 and config.seed == 52
        assert config.validation_every_epochs == 100 and config.evaluate_test and config.offload_saved_tensors
        assert config.tensorboard_log_steps == 0 and config.log_to_tensorboard_global
        assert config.patience is None and config.patience_epochs is None
        if config.method == "isab":
            attention = config.graphgps_config.config_attention
            assert attention.isab_num_inducing_points == 64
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
        assert protocol_settings(config)["backbone"] == "graphgps" and config.phase == "comparison"
        assert config.seed == 52 and config.num_experiments == 3
        assert config.num_epochs == 7_000 and config.warmup_steps_fraction == 100 / 7_000
        assert config.num_warmup_steps == 100
        assert config.patience is None and config.patience_epochs is None
        assert config.validation_every_epochs == 100 and config.tensorboard_log_steps == 0
        attention = config.graphgps_config.config_attention
        if config.method == "isab":
            assert attention.isab_num_inducing_points == 64
        elif config.method == "quark":
            bucket = attention.config_bucket_attention
            assert bucket is not None and bucket.config_quark_attention is not None
            router = bucket.config_quark_attention
            assert router.num_bits == 12 and router.share_routing_encoder
            assert router.attention_bucket_uniformity_weight == 2.25 and not router.attention_bucket_auto_uniformity
            assert router.attention_bucket_routing_loss_weight == 0.00213333312
            assert router.quark_attention_backend == "sorted_chunk_plus_chunk_summary"
            assert not router.quark_auxiliary_detach_samples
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


@pytest.mark.parametrize("failed_method", ("", "linear_transformer"))
def test_documented_paris_recipe_matches_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_method: str
) -> None:
    """Resolve the timed documentation command for each method without starting training."""
    monkeypatch.setenv("QUA_OUT_DIR", str(tmp_path))
    monkeypatch.setenv("PARIS_TEST_FAILURE", failed_method)
    docs = (ROOT / "docs" / "reproduction.md").read_text()
    paris = docs.split("### City-Networks Paris\n", 1)[1]
    recipe = paris.split("```bash\n", 1)[1].split("\n```", 1)[0]
    stub = 'poetry() { printf "%q " "$@"; printf "\\n"; [[ "${*: -1}" != "$PARIS_TEST_FAILURE" ]]; }\n'
    result = subprocess.run(["bash", "-c", stub + recipe], cwd=ROOT, capture_output=True, text=True, check=False)
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    methods = list(PARIS_ATTENTION_HASHES)
    for method, command in zip(methods, commands[:6], strict=True):
        assert command[:8] == [
            "run",
            "/usr/bin/time",
            "-f",
            "%M",
            "-o",
            command[5],
            "python",
            "-m",
        ]
        assert Path(command[5]).name == f"{method}.rss-kib"
        config = get_experiment_config(command[9:])
        assert config.method == method and config.phase == "comparison"
        assert config.seed == 52 and config.num_experiments == 3
        assert config.device_name == "cuda" and config.tensorboard_log_steps == 0
        context_length = set_context_length(config=config, nodes=114_127)
        assert context_length == (114_176 if method in ("quark", "lsh") else 114_127)
        assert config.graphgps_config.attn_layers == [method] * 16
        attention_snapshot = json.dumps(asdict(config.graphgps_config.config_attention), sort_keys=True).encode()
        protocol_snapshot = json.dumps(protocol_settings(config), sort_keys=True).encode()
        assert sha256(attention_snapshot).hexdigest() == PARIS_ATTENTION_HASHES[method], method
        assert sha256(protocol_snapshot).hexdigest() == PARIS_PROTOCOL_HASH

    if len(failed_method) == 0:
        assert result.returncode == 0 and len(commands) == 7
        assert commands[6][:4] == ["run", "python", "experiments/summarize_results.py", "city-networks-paris"]
    else:
        assert result.returncode == 1 and len(commands) == 6


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--phase", "diagnostics"], None),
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


@pytest.mark.parametrize("options", (["--backbone", "products"], ["--random-walk-pe"], ["--no-gcn"]))
def test_city_launcher_rejects_alternate_backbone_options(tmp_path: Path, options: list[str]) -> None:
    """Reject options for the removed City-Networks backbone and its feature ablations."""
    launcher = str(ROOT / "experiments/reproduce.sh")
    result = subprocess.run(
        ["bash", launcher, "city-networks-paris", "--dry-run", *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
