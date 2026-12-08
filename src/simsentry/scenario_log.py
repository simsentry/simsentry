# SPDX-License-Identifier: MIT
"""The scenario's own log file, written at INFO beside its children's logs."""

from __future__ import annotations

import logging
from pathlib import Path

from simsentry.log_format import LOG_DATE_FORMAT, LOG_FORMAT

RUN_LOG_NAME: str = "simsentry_run.log"


class _PriorLevelFloor(logging.Filter):
    """Drop the records a handler would not have received at the root's earlier level."""

    def __init__(self, root_level: int) -> None:
        super().__init__()
        self._root_level = root_level

    def filter(self, record: logging.LogRecord) -> bool:
        owner = logging.getLogger(record.name)
        while owner.level == logging.NOTSET and owner.parent is not None:
            owner = owner.parent
        floor = self._root_level if owner.parent is None else owner.level
        return record.levelno >= floor


class ScenarioLog:
    """Write every log record at INFO and above to *work_dir*'s run log until :meth:`close`.

    The root logger is lowered to INFO while the log is open. Each handler
    already on the root logger keeps receiving exactly the records it received
    before, so a terminal at WARNING stays at WARNING.

    Args:
        work_dir: The scenario's work folder. The file is truncated on open.
    """

    def __init__(self, work_dir: Path) -> None:
        self.path = Path(work_dir) / RUN_LOG_NAME
        self._root = logging.getLogger()
        self._prior_level = self._root.level
        self._floor: _PriorLevelFloor | None = None
        self._handlers: list[logging.Handler] = []
        if self._prior_level > logging.INFO:
            self._floor = _PriorLevelFloor(self._prior_level)
            self._handlers = list(self._root.handlers)
            for handler in self._handlers:
                handler.addFilter(self._floor)
            self._root.setLevel(logging.INFO)
        self._file = logging.FileHandler(self.path, mode="w", encoding="utf-8")
        self._file.setLevel(logging.INFO)
        self._file.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        self._root.addHandler(self._file)

    def close(self) -> None:
        """Stop writing the file and restore the root logger's level and handlers."""
        self._root.removeHandler(self._file)
        self._file.close()
        if self._floor is not None:
            for handler in self._handlers:
                handler.removeFilter(self._floor)
            self._root.setLevel(self._prior_level)
