"""Consistent console and file logging.

Use Python's `logging` module rather than scattered `print()` statements in production
code. Logs should explain what happened, at which stage, and where artifacts were written.
"""

import logging
from pathlib import Path


def configure_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure the project logger with console output and optional file output."""
    logger = logging.getLogger("ml_template")
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger, e.g. `ml_template.data.validation`."""
    return logging.getLogger(f"ml_template.{name}")
