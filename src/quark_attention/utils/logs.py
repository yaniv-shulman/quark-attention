import logging
import threading
import warnings
from logging import Logger
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

logger_qa: Logger = logging.getLogger("quark")
_logger_setup_lock: threading.Lock = threading.Lock()
_logger_setup_done: bool = False


def setup_local_logging(
    logs_dir: Optional[Path] = None,
    file_name: str = "log.txt",
    qa_level: int = logging.INFO,
    root_level: int = logging.INFO,
    std_out: bool = True,
) -> None:
    """
    Configures the standard loggers. If logs_dir is None, logging to file is disabled. If std_out is False, logging to
    the terminal is disabled. Logging can be configured once per process.

    Args:
        logs_dir: The directory where the log file will be stored. If None, logging to file is disabled.
        file_name: The name of the log file.
        qa_level: The logging level for the qa logger.
        root_level: The logging level for the root logger.
        std_out: Whether to log to the terminal (stdout).

    Raises:
        RuntimeError: If an error occurs during the setup.
    """
    global _logger_setup_done

    with _logger_setup_lock:
        if _logger_setup_done:
            raise RuntimeError("Logging is already set up.")

        try:
            _logger_setup_done = True

            # Set up the root logger
            root_logger = logging.getLogger()
            root_logger.setLevel(level=root_level)

            # Set up the qa logger
            logger_qa.setLevel(level=qa_level)

            formatter = logging.Formatter(
                fmt="%(asctime)s - %(name)s - %(thread)d - %(module)s - %(levelname)s - %(message)s"
            )

            if logs_dir is not None:
                logs_dir.mkdir(parents=True, exist_ok=True)
                file_handler = RotatingFileHandler(
                    filename=logs_dir.joinpath(file_name),
                    maxBytes=10 * 1024 * 1024,
                    backupCount=5,
                )
                file_handler.setFormatter(fmt=formatter)
                root_logger.addHandler(file_handler)

            if std_out:
                console_handler = logging.StreamHandler()
                console_handler.setFormatter(fmt=formatter)
                root_logger.addHandler(console_handler)

        except (OSError, IOError) as e:
            warnings.warn(f"Failed to set up logging: {e}")
            _logger_setup_done = False
            raise RuntimeError(f"Failed to set up logging: {e}")
