"""Check the paper experiment launcher commands."""

import shlex
import subprocess
from pathlib import Path

import pytest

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
