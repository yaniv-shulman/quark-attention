import math
import os
from typing import Any, Dict, Optional, Protocol, Sequence

import torch

from quark_attention.utils.logs import logger_qa

DEFAULT_PATIENCE_DELTA: float = 1e-4

_main_distributed_device_id: int = 0  # The main device ID for distributed training (usually rank 0)


class GNNExperimentConfig(Protocol):
    """
    Minimal experiment config surface required by shared GNN helpers.
    """

    num_epochs: int
    patience: Optional[int]
    patience_delta: float
    patience_min_epochs: Optional[int]
    patience_min_epoch_fraction: float


def clone_state_dict_to_cpu(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """
    Create an immutable CPU snapshot of a model state dict.

    Args:
        model: Model whose current parameters and buffers should be snapshotted.

    Returns:
        A state dict with detached, cloned tensors stored on CPU.
    """
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def zero_loss(
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Return a scalar zero tensor for loss accumulation.

    Args:
        device: Device on which to allocate the scalar.
        dtype: Floating-point dtype for the scalar.

    Returns:
        Scalar zero tensor.
    """
    return torch.tensor(0.0, device=device, dtype=dtype)


def safe_divide(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Divide scalar tensors, returning zero when the denominator is inactive.

    Args:
        numerator: Scalar numerator.
        denominator: Scalar denominator.
        eps: Numerical stability epsilon.

    Returns:
        Scalar division result, or zero when `denominator <= 0`.
    """
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(eps),
        zero_loss(device=numerator.device, dtype=numerator.dtype),
    )


def require_config_attr(experiment_config: object, name: str) -> Any:
    """
    Return a required experiment config attribute or fail before training starts.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required attribute name.

    Returns:
        The configured attribute value.

    Raises:
        ValueError: If the attribute is missing or explicitly set to `None`.
    """
    if not hasattr(experiment_config, name):
        raise ValueError(
            f"Experiment config is missing required field `{name}`. "
            "Add it explicitly instead of relying on runner defaults."
        )

    value: Any = getattr(experiment_config, name)

    if value is None:
        raise ValueError(
            f"Experiment config field `{name}` must not be None. Set it explicitly to preserve benchmark semantics."
        )

    return value


def require_optional_config_attr(experiment_config: object, name: str) -> Any:
    """
    Return an explicitly declared config field that may intentionally be `None`.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required attribute name.

    Returns:
        The configured attribute value, including `None` when explicitly set.

    Raises:
        ValueError: If the attribute is missing.
    """
    if not hasattr(experiment_config, name):
        raise ValueError(
            f"Experiment config is missing required field `{name}`. "
            "Add it explicitly instead of relying on runner defaults."
        )

    return getattr(experiment_config, name)


def require_config_bool(experiment_config: object, name: str) -> bool:
    """
    Return a required boolean experiment config field.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required boolean field name.

    Returns:
        Configured boolean value.

    Raises:
        ValueError: If the field is missing, `None`, or not a boolean.
    """
    value: Any = require_config_attr(experiment_config=experiment_config, name=name)

    if not isinstance(value, bool):
        raise ValueError(f"Experiment config field `{name}` must be a bool, got {type(value).__name__}.")

    return value


def require_config_str(experiment_config: object, name: str) -> str:
    """
    Return a required string experiment config field.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required string field name.

    Returns:
        Configured string value.

    Raises:
        ValueError: If the field is missing, `None`, or not a string.
    """
    value: Any = require_config_attr(experiment_config=experiment_config, name=name)

    if not isinstance(value, str):
        raise ValueError(f"Experiment config field `{name}` must be a str, got {type(value).__name__}.")

    return value


def require_config_str_sequence(experiment_config: object, name: str) -> tuple[str, ...]:
    """
    Return a required sequence of string experiment config values.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required sequence field name.

    Returns:
        Configured string sequence as a tuple.

    Raises:
        ValueError: If the field is missing, `None`, a bare string, or contains
            non-string entries.
    """
    value: Any = require_config_attr(experiment_config=experiment_config, name=name)

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"Experiment config field `{name}` must be a sequence of strings, got {type(value).__name__}.")

    values = tuple(value)

    for item in values:
        if not isinstance(item, str):
            raise ValueError(f"Experiment config field `{name}` must contain only strings, got {type(item).__name__}.")

    return values


def require_config_float(experiment_config: object, name: str) -> float:
    """
    Return a required numeric experiment config field as a float.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required numeric field name.

    Returns:
        Configured value converted to float.

    Raises:
        ValueError: If the field is missing, `None`, boolean, or non-numeric.
    """
    value: Any = require_config_attr(experiment_config=experiment_config, name=name)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Experiment config field `{name}` must be numeric, got {type(value).__name__}.")

    return float(value)


def require_config_int(experiment_config: object, name: str) -> int:
    """
    Return a required integer experiment config field.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required integer field name.

    Returns:
        Configured integer value.

    Raises:
        ValueError: If the field is missing, `None`, boolean, or not an integer.
    """
    value: Any = require_config_attr(experiment_config=experiment_config, name=name)

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Experiment config field `{name}` must be an int, got {type(value).__name__}.")

    return value


def require_optional_config_int(
    experiment_config: object,
    name: str,
) -> Optional[int]:
    """
    Return an optional integer config field that must be explicitly declared.

    Args:
        experiment_config: Imported experiment config module or config object.
        name: Required optional-integer field name.

    Returns:
        Configured integer value, or `None` when explicitly disabled.

    Raises:
        ValueError: If the field is missing, boolean, or not an integer/`None`.
    """
    value: Any = require_optional_config_attr(
        experiment_config=experiment_config,
        name=name,
    )

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Experiment config field `{name}` must be an int or None, got {type(value).__name__}.")

    return value


def resolve_patience(experiment_config: GNNExperimentConfig) -> Optional[int]:
    """
    Resolve the early-stopping patience from an experiment config.

    Args:
        experiment_config: Experiment config with an explicit `patience` value.

    Returns:
        Number of validation epochs to tolerate without improvement, or `None`
        when early stopping is disabled.

    Raises:
        ValueError: If `patience` is not `None` and is less than or equal to zero.
    """
    patience_value: Optional[int] = experiment_config.patience

    if patience_value is None:
        return None

    patience = int(patience_value)

    if patience <= 0:
        raise ValueError("patience must be positive or None.")

    return patience


def resolve_patience_delta(experiment_config: GNNExperimentConfig) -> float:
    """
    Resolve the metric slack that resets the early-stopping patience counter.

    Args:
        experiment_config: Experiment config with an explicit `patience_delta`.

    Returns:
        Nonnegative delta below which a current validation metric is treated as
        close enough to the best metric to reset patience.

    Raises:
        ValueError: If `patience_delta` is negative.
    """
    patience_delta = float(experiment_config.patience_delta)

    if patience_delta < 0.0:
        raise ValueError("patience_delta must be nonnegative.")

    return patience_delta


def resolve_patience_min_epochs(experiment_config: GNNExperimentConfig) -> int:
    """
    Resolve the minimum completed epochs before patience starts counting.

    Args:
        experiment_config: Experiment config with `num_epochs` and explicit
            `patience_min_epochs` and `patience_min_epoch_fraction` fields.

    Returns:
        Minimum epoch threshold, capped at `num_epochs`.

    Raises:
        ValueError: If `num_epochs` is negative, `patience_min_epochs` is
            negative, or `patience_min_epoch_fraction` is outside `[0.0, 1.0]`.
    """
    explicit_min_epochs: Optional[int] = experiment_config.patience_min_epochs
    num_epochs = int(experiment_config.num_epochs)

    if num_epochs < 0:
        raise ValueError("num_epochs must be nonnegative.")

    if explicit_min_epochs is not None:
        patience_min_epochs = int(explicit_min_epochs)
        if patience_min_epochs < 0:
            raise ValueError("patience_min_epochs must be nonnegative or None.")
        return min(patience_min_epochs, num_epochs)

    patience_min_epoch_fraction = float(experiment_config.patience_min_epoch_fraction)

    if patience_min_epoch_fraction < 0.0 or patience_min_epoch_fraction > 1.0:
        raise ValueError("patience_min_epoch_fraction must be between 0.0 and 1.0.")

    return min(math.ceil(num_epochs * patience_min_epoch_fraction), num_epochs)


def log_worker_info() -> None:
    """
    Log the distributed launcher environment variables visible to this process.
    """
    env_dict: Dict[str, str] = {
        k: os.environ[k]
        for k in (
            "LOCAL_RANK",
            "RANK",
            "GROUP_RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TORCHELASTIC_RESTART_COUNT",
            "TORCHELASTIC_MAX_RESTARTS",
        )
        if k in os.environ
    }

    logger_qa.info(f"Distributed training environment variables set by the agent on PID {os.getpid()}:")

    if len(env_dict) == 0:
        logger_qa.info("No distributed training environment variables set by the agent.")
        return

    logger_qa.info(env_dict)


def setup_single_device(device_name: str, device_id: int) -> torch.device:
    return torch.device(f"{device_name}:{device_id}" if device_name == "cuda" else "cpu")
