"""Convert common Python and tensor types and write JSON files atomically."""

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch


def json_safe(value: object) -> object:
    """Convert dataclasses, paths, arrays, tensors, and nested containers for JSON.

    Args:
        value: Value to normalize recursively.

    Returns:
        A representation suitable for JSON for supported types. Other values pass through unchanged.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_safe(dataclasses.asdict(value))

    if isinstance(value, Path):
        return value.as_posix()

    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()

        return value.detach().cpu().tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_safe(item) for item in value]

    return value


def write_json_atomically(*, path: Path, value: object) -> None:
    """Write indented JSON with sorted keys and publish it in one replacement.

    Args:
        path: Destination file. Missing parent directories are created.
        value: Data to normalize with `json_safe` and serialize.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")

    with temporary_path.open("w") as handle:
        json.dump(json_safe(value), handle, indent=2, sort_keys=True)
        handle.write("\n")

    temporary_path.replace(path)
