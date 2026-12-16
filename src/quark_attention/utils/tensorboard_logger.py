from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from quark_attention.utils.logs import logger_qa

tensorboard_logs: Dict[str, int | float | torch.Tensor | np.ndarray] = {"global_step": 0}

writer: Optional[SummaryWriter] = None
should_record_step_summaries: bool = False


def record_summary(key: str, value: int | float | torch.Tensor | np.ndarray) -> None:
    """
    Store a TensorBoard value for the next summary flush.

    Tensor values are detached before being stored so the process-global logging
    dictionary cannot keep autograd graphs alive between training steps.

    Args:
        key: TensorBoard tag.
        value: Scalar or tensor value to record.
    """
    if isinstance(value, torch.Tensor):
        tensorboard_logs[key] = value.detach()
        return

    tensorboard_logs[key] = value


def create_summary_writer(tensorboard_logs_dir: Path, flush_secs: int = 30) -> SummaryWriter:
    """
    Create and register the process-global TensorBoard writer.

    Args:
        tensorboard_logs_dir: The logs directory.
        flush_secs: Flush interval in seconds.

    Returns:
        The created writer.
    """
    global writer
    writer = SummaryWriter(log_dir=tensorboard_logs_dir.as_posix(), flush_secs=flush_secs)
    logger_qa.info(f"Created tensorboard writer: {writer}")
    return writer


def close_and_destroy_summary_writer() -> None:
    """
    Close and clear the process-global TensorBoard writer.
    """
    global writer
    if writer is None:
        logger_qa.warning("Tensorboard writer is already None.")
        return
    writer.close()
    writer = None
    logger_qa.info("Closed tensorboard writer.")


def write_scalar_summaries(*, step: int, scalars: Mapping[str, float], flush: bool = False) -> None:
    """Write a set of scalar events directly to the active benchmark writer.

    Args:
        step: Shared epoch or optimizer-step coordinate for the scalar values.
        scalars: Mapping of TensorBoard tags to values.
        flush: Whether to make the events immediately visible.
    """
    if writer is None:
        return
    for key, value in scalars.items():
        writer.add_scalar(key, value, step)
    if flush:
        writer.flush()


def write_summaries(global_step: int) -> None:
    """
    Flush currently accumulated scalar and histogram logs.

    Args:
        global_step: The current global step.

    Raises:
        ValueError: If writer was not created.
    """
    global writer
    if writer is None:
        raise ValueError("The tensorboard writer has not been created. Call create_summary_writer() first.")

    keys_to_clear: List[str] = []
    key: str
    value: int | float | torch.Tensor | np.ndarray

    for key, value in list(tensorboard_logs.items()):
        if key == "global_step":
            continue

        keys_to_clear.append(key)

        if isinstance(value, (int, float)):
            writer.add_scalar(key, value, global_step)
            continue

        if isinstance(value, torch.Tensor):
            value = value.detach()

            if value.dim() == 0:
                writer.add_scalar(key, value.item(), global_step)
            else:
                writer.add_histogram(key, value, global_step)
            continue

        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                writer.add_scalar(key, value.item(), global_step)
            else:
                writer.add_histogram(key, value, global_step)
            continue

        raise ValueError(f"Unsupported tensorboard log type for key {key}: {type(value)}")

    for key in keys_to_clear:
        tensorboard_logs.pop(key, None)
