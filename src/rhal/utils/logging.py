"""Minimal logging helper."""

from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str = "rhal", level: int = logging.INFO) -> logging.Logger:
    """Stdout logger. RHAL_QUIET=1 keeps only warnings, so progress bars stay readable (scripts/experiments/rerun_all.py)."""
    if os.environ.get("RHAL_QUIET") == "1":
        level = max(level, logging.WARNING)
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(level)
        logger.propagate = False
    return logger
