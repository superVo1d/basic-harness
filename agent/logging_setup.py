"""Logging setup for the agent."""

from __future__ import annotations
import logging
import os
from pathlib import Path

from agent.config import BASE_PATH


LOG_PATH = BASE_PATH / Path("logs/agent.log")


def configure_logging(*, console: bool = False):
    """Write logs to logs/agent.log.

    The terminal is the transcript. A stream handler is attached only when
    `console` is set, so CLI mode stays quiet.
    """
    os.makedirs(LOG_PATH.parent, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        root.addHandler(stream)
