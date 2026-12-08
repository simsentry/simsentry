# SPDX-License-Identifier: MIT
"""Tests for the scenario's own log file."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from simsentry.scenario_log import RUN_LOG_NAME, ScenarioLog


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def root_at_warning() -> Iterator[_Collect]:
    """Give the root logger one terminal-like handler at WARNING, as the CLI does."""
    root = logging.getLogger()
    saved_level, saved_handlers = root.level, list(root.handlers)
    for handler in saved_handlers:
        root.removeHandler(handler)
    terminal = _Collect()
    root.addHandler(terminal)
    root.setLevel(logging.WARNING)
    try:
        yield terminal
    finally:
        root.removeHandler(terminal)
        for handler in saved_handlers:
            root.addHandler(handler)
        root.setLevel(saved_level)


class TestScenarioLog:
    def test_the_file_gets_info_and_the_terminal_keeps_warning(
        self, root_at_warning: _Collect, tmp_path: Path
    ) -> None:
        log = ScenarioLog(tmp_path)
        logging.getLogger("simsentry.runner").info("Phase 1: Validating seed")
        logging.getLogger("simsentry.runner").warning("recorder exited")
        logging.getLogger("simsentry.runner").debug("layout details")
        log.close()

        text = (tmp_path / RUN_LOG_NAME).read_text(encoding="utf-8")
        assert "simsentry.runner INFO  Phase 1: Validating seed" in text
        assert "simsentry.runner WARNING  recorder exited" in text
        assert "layout details" not in text
        assert root_at_warning.messages == ["recorder exited"]

    def test_close_restores_the_root_logger(
        self, root_at_warning: _Collect, tmp_path: Path
    ) -> None:
        root = logging.getLogger()
        handlers = list(root.handlers)
        log = ScenarioLog(tmp_path)
        assert root.level == logging.INFO
        log.close()

        assert root.level == logging.WARNING
        assert root.handlers == handlers
        assert all(handler.filters == [] for handler in handlers)
        logging.getLogger("simsentry.runner").info("after the scenario")
        assert "after the scenario" not in (tmp_path / RUN_LOG_NAME).read_text(encoding="utf-8")

    def test_a_logger_with_its_own_level_still_reaches_the_terminal(
        self, root_at_warning: _Collect, tmp_path: Path
    ) -> None:
        chatty = logging.getLogger("simsentry.test_chatty")
        chatty.setLevel(logging.INFO)
        try:
            log = ScenarioLog(tmp_path)
            chatty.info("its own INFO line")
            log.close()
        finally:
            chatty.setLevel(logging.NOTSET)
        assert root_at_warning.messages == ["its own INFO line"]

    def test_a_root_already_at_info_is_left_alone(self, tmp_path: Path) -> None:
        root = logging.getLogger()
        saved = root.level
        root.setLevel(logging.INFO)
        try:
            log = ScenarioLog(tmp_path)
            logging.getLogger("simsentry_pro.vectorized_runner").info("child started")
            log.close()
            assert root.level == logging.INFO
        finally:
            root.setLevel(saved)
        assert "child started" in (tmp_path / RUN_LOG_NAME).read_text(encoding="utf-8")

    def test_each_scenario_starts_a_fresh_file(
        self, root_at_warning: _Collect, tmp_path: Path
    ) -> None:
        first = ScenarioLog(tmp_path)
        logging.getLogger("simsentry.runner").info("[wh_nav_bas_001] Phase 1")
        first.close()
        second = ScenarioLog(tmp_path)
        logging.getLogger("simsentry.runner").info("[wh_nav_bas_002] Phase 1")
        second.close()

        text = (tmp_path / RUN_LOG_NAME).read_text(encoding="utf-8")
        assert "wh_nav_bas_001" not in text
        assert "wh_nav_bas_002" in text
