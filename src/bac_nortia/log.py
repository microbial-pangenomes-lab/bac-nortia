"""Logging setup shared by train and predict."""

from __future__ import annotations

import logging
import shlex
import sys
from pathlib import Path

logger = logging.getLogger("bac_nortia")


def setup_logging(log_path: Path) -> None:
    """INFO to the console and log_path; logs the version and command line."""
    from bac_nortia import __version__

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
    )
    logger.info("bac-nortia %s", __version__)
    logger.info("Command: %s", shlex.join(sys.argv))
