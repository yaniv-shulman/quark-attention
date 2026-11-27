import torch
from torch import nn

from quark_attention.utils.gnn_common import (
    clone_state_dict_to_cpu,
    require_config_bool,
    require_config_float,
    require_config_int,
    require_config_str,
    require_config_str_sequence,
    require_optional_config_int,
    resolve_patience,
    resolve_patience_delta,
    resolve_patience_min_epochs,
    safe_divide,
    setup_single_device,
    zero_loss,
)


class _PatienceConfig:
    def __init__(
        self,
        *,
        num_epochs: int = 20,
        patience: int | None = 7,
        patience_delta: float = 1e-4,
        patience_min_epochs: int | None = None,
        patience_min_epoch_fraction: float = 0.5,
    ) -> None:
        self.num_epochs = num_epochs
        self.patience = patience
        self.patience_delta = patience_delta
        self.patience_min_epochs = patience_min_epochs
        self.patience_min_epoch_fraction = patience_min_epoch_fraction


class _GenericConfig:
    pass


def test_clone_state_dict_to_cpu_detaches_and_clones_tensors() -> None:
    model = nn.Linear(2, 1)
    snapshot = clone_state_dict_to_cpu(model)

    original_weight = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(10.0)

    assert set(snapshot) == set(model.state_dict())
    assert snapshot["weight"].device.type == "cpu"
    assert not snapshot["weight"].requires_grad
    assert torch.equal(snapshot["weight"], original_weight)
    assert not torch.equal(snapshot["weight"], model.weight.detach())


def test_zero_loss_returns_scalar_on_requested_device_and_dtype() -> None:
    loss = zero_loss(device=torch.device("cpu"), dtype=torch.float64)

    assert loss.shape == torch.Size([])
    assert loss.device.type == "cpu"
    assert loss.dtype is torch.float64
    assert loss.item() == 0.0


def test_safe_divide_returns_ratio_for_active_denominator() -> None:
    numerator = torch.tensor(6.0, dtype=torch.float64)
    denominator = torch.tensor(3.0, dtype=torch.float64)

    result = safe_divide(numerator=numerator, denominator=denominator, eps=1e-6)

    assert result.dtype is torch.float64
    assert torch.equal(result, torch.tensor(2.0, dtype=torch.float64))


def test_safe_divide_returns_zero_for_inactive_denominator() -> None:
    numerator = torch.tensor(6.0, dtype=torch.float64)
    denominator = torch.tensor(0.0, dtype=torch.float64)

    result = safe_divide(numerator=numerator, denominator=denominator, eps=1e-6)

    assert result.dtype is torch.float64
    assert torch.equal(result, torch.tensor(0.0, dtype=torch.float64))


def test_require_config_bool_returns_explicit_bool() -> None:
    config = _GenericConfig()
    config.enabled = False

    assert require_config_bool(config, "enabled") is False


def test_require_config_int_returns_explicit_int() -> None:
    config = _GenericConfig()
    config.num_workers = 2

    assert require_config_int(config, "num_workers") == 2


def test_require_config_str_returns_explicit_string() -> None:
    config = _GenericConfig()
    config.posenc_type = "random_walk"

    assert require_config_str(config, "posenc_type") == "random_walk"


def test_require_config_str_sequence_returns_tuple() -> None:
    config = _GenericConfig()
    config.target_names = ["node_count", "delay"]

    assert require_config_str_sequence(config, "target_names") == (
        "node_count",
        "delay",
    )


def test_require_optional_config_int_allows_explicit_none_and_int() -> None:
    config = _GenericConfig()
    config.max_graphs = None
    config.max_nodes_per_graph = 140_000

    assert require_optional_config_int(config, "max_graphs") is None
    assert require_optional_config_int(config, "max_nodes_per_graph") == 140_000


def test_require_config_float_returns_numeric_as_float() -> None:
    config = _GenericConfig()
    config.jitter = 50

    assert require_config_float(config, "jitter") == 50.0


def test_require_config_attr_rejects_missing_field() -> None:
    config = _GenericConfig()

    try:
        require_config_int(config, "num_workers")
    except ValueError as exc:
        assert "num_workers" in str(exc)
        assert "missing required field" in str(exc)
    else:
        raise AssertionError("Missing config fields should fail fast")


def test_require_config_attr_rejects_none_field() -> None:
    config = _GenericConfig()
    config.num_workers = None

    try:
        require_config_int(config, "num_workers")
    except ValueError as exc:
        assert "num_workers" in str(exc)
        assert "must not be None" in str(exc)
    else:
        raise AssertionError("None config fields should fail fast")


def test_require_config_int_rejects_bool_and_float() -> None:
    for value in (True, 1.5):
        config = _GenericConfig()
        config.num_workers = value

        try:
            require_config_int(config, "num_workers")
        except ValueError as exc:
            assert "num_workers" in str(exc)
            assert "must be an int" in str(exc)
        else:
            raise AssertionError("Invalid integer config field should fail fast")


def test_require_optional_config_int_rejects_missing_bool_and_float() -> None:
    missing_config = _GenericConfig()

    try:
        require_optional_config_int(missing_config, "max_graphs")
    except ValueError as exc:
        assert "max_graphs" in str(exc)
        assert "missing required field" in str(exc)
    else:
        raise AssertionError("Missing optional config field should fail fast")

    for value in (True, 1.5):
        config = _GenericConfig()
        config.max_graphs = value

        try:
            require_optional_config_int(config, "max_graphs")
        except ValueError as exc:
            assert "max_graphs" in str(exc)
            assert "must be an int or None" in str(exc)
        else:
            raise AssertionError("Invalid optional integer config field should fail")


def test_require_config_bool_rejects_non_bool() -> None:
    config = _GenericConfig()
    config.enabled = 1

    try:
        require_config_bool(config, "enabled")
    except ValueError as exc:
        assert "enabled" in str(exc)
        assert "must be a bool" in str(exc)
    else:
        raise AssertionError("Invalid boolean config field should fail fast")


def test_require_config_str_rejects_non_string() -> None:
    config = _GenericConfig()
    config.posenc_type = 1

    try:
        require_config_str(config, "posenc_type")
    except ValueError as exc:
        assert "posenc_type" in str(exc)
        assert "must be a str" in str(exc)
    else:
        raise AssertionError("Invalid string config field should fail fast")


def test_require_config_str_sequence_rejects_bare_string_and_non_string_items() -> None:
    for value in ("node_count", ("node_count", 1)):
        config = _GenericConfig()
        config.target_names = value

        try:
            require_config_str_sequence(config, "target_names")
        except ValueError as exc:
            assert "target_names" in str(exc)
            assert "string" in str(exc)
        else:
            raise AssertionError("Invalid string sequence field should fail fast")


def test_require_config_float_rejects_bool_and_string() -> None:
    for value in (False, "0.5"):
        config = _GenericConfig()
        config.jitter = value

        try:
            require_config_float(config, "jitter")
        except ValueError as exc:
            assert "jitter" in str(exc)
            assert "must be numeric" in str(exc)
        else:
            raise AssertionError("Invalid float config field should fail fast")


def test_resolve_patience_accepts_none_and_positive_values() -> None:
    assert resolve_patience(_PatienceConfig(patience=None)) is None
    assert resolve_patience(_PatienceConfig(patience=3)) == 3


def test_resolve_patience_rejects_nonpositive_values() -> None:
    for patience in (0, -1):
        config = _PatienceConfig(patience=patience)
        try:
            resolve_patience(config)
        except ValueError as exc:
            assert "patience" in str(exc)
        else:
            raise AssertionError("resolve_patience should reject nonpositive values")


def test_resolve_patience_delta_accepts_zero_and_positive_values() -> None:
    assert resolve_patience_delta(_PatienceConfig(patience_delta=0.0)) == 0.0
    assert resolve_patience_delta(_PatienceConfig(patience_delta=0.25)) == 0.25


def test_resolve_patience_delta_rejects_negative_values() -> None:
    try:
        resolve_patience_delta(_PatienceConfig(patience_delta=-1e-3))
    except ValueError as exc:
        assert "patience_delta" in str(exc)
    else:
        raise AssertionError("resolve_patience_delta should reject negative values")


def test_resolve_patience_min_epochs_uses_explicit_value_capped_by_epochs() -> None:
    assert resolve_patience_min_epochs(_PatienceConfig(num_epochs=10, patience_min_epochs=12)) == 10
    assert resolve_patience_min_epochs(_PatienceConfig(num_epochs=10, patience_min_epochs=4)) == 4


def test_resolve_patience_min_epochs_uses_fraction_ceil_capped_by_epochs() -> None:
    assert resolve_patience_min_epochs(_PatienceConfig(num_epochs=11, patience_min_epoch_fraction=0.5)) == 6
    assert resolve_patience_min_epochs(_PatienceConfig(num_epochs=11, patience_min_epoch_fraction=1.0)) == 11


def test_resolve_patience_min_epochs_rejects_invalid_inputs() -> None:
    invalid_configs = (
        _PatienceConfig(num_epochs=-1),
        _PatienceConfig(patience_min_epochs=-1),
        _PatienceConfig(patience_min_epoch_fraction=-0.1),
        _PatienceConfig(patience_min_epoch_fraction=1.1),
    )

    for config in invalid_configs:
        try:
            resolve_patience_min_epochs(config)
        except ValueError:
            pass
        else:
            raise AssertionError("resolve_patience_min_epochs should reject config")


def test_setup_single_device_resolves_cpu_and_cuda_names() -> None:
    assert setup_single_device(device_name="cpu", device_id=3) == torch.device("cpu")
    assert setup_single_device(device_name="cuda", device_id=2) == torch.device("cuda:2")
