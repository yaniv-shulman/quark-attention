"""Check routing diagnostics used in the paper figures."""

from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

from paper.scripts import plot_routing_diagnostics as diagnostics


def test_retained_mass_is_averaged_after_multiplying_layer_values(
    tmp_path: Path,
) -> None:
    """Preserve the association between coverage and lift within each layer."""
    suite = diagnostics.SUITES["malnet-router"]._replace(metrics=(diagnostics.RETAINED_MASS,), tail=1)
    with SummaryWriter(str(tmp_path / "tensorboard_logs")) as writer:
        writer.add_scalar(diagnostics.VALIDATION, 0.5, 1)
        for layer in range(8):
            prefix = f"train/step/bucket_attention/layer_{layer}/"
            writer.add_scalar(prefix + diagnostics.PAIR_FRACTION, 0.125 * layer, 20)
            writer.add_scalar(prefix + diagnostics.MASS_LIFT, 1 + layer, 20)
    series = diagnostics.read_diagnostics(run=tmp_path, suite=suite)
    assert series[diagnostics.RETAINED_MASS] == [(20, 2.625)]
