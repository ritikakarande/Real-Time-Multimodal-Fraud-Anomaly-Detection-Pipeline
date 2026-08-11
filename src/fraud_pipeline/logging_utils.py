"""Lightweight, structured logging helpers shared across the pipeline.

A single :func:`get_logger` entry point ensures every component emits logs with
a consistent format and honours the ``FRAUD_PIPELINE_LOG_LEVEL`` environment
variable, which is convenient when running inside containers.
"""

from __future__ import annotations

import logging
import os

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_CONFIGURED = False


def configure_logging(level: str | int | None = None, *, force: bool = False) -> None:
    """Configure the root logging handlers exactly once.

    Args:
        level: Logging level name or numeric value. Falls back to the
            ``FRAUD_PIPELINE_LOG_LEVEL`` environment variable, then ``INFO``.
        force: Reconfigure even if logging was already set up.
    """

    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    resolved = level or os.environ.get("FRAUD_PIPELINE_LOG_LEVEL", "INFO")
    logging.basicConfig(level=resolved, format=_DEFAULT_FORMAT, force=force)
    _CONFIGURED = True


def get_logger(name: str, level: str | int | None = None) -> logging.Logger:
    """Return a configured logger for ``name``.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Optional level override applied to the returned logger.

    Returns:
        A :class:`logging.Logger` ready for use.
    """

    configure_logging(level)
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    return logger


__all__ = ["configure_logging", "get_logger"]
