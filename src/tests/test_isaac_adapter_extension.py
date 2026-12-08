# SPDX-License-Identifier: MIT
"""Tests for the free-side engine-adapter extension point.

Covers:

* :func:`simsentry.adapters.isaac._get_isaac_adapter` returns the Pro
  adapter class when ``simsentry-pro`` is installed and ``None``
  otherwise.
* :class:`EngineAdapter` is a runtime-checkable structural Protocol: a
  class missing any contract member fails an ``isinstance`` check.
* :class:`EngineExit` names the process, its exit status and its log's
  last line.

Pure free-side tests: they do not import ``isaacsim`` or ``omni.*``.
The Pro adapter import in the discovery test is gated through
:func:`pytest.importorskip`.
"""

from __future__ import annotations

import sys

import pytest

from simsentry.adapters.isaac import EngineAdapter, EngineExit, _get_isaac_adapter


class TestGetIsaacAdapter:
    def test_returns_pro_class_when_installed(self) -> None:
        pytest.importorskip("simsentry_pro.adapters.isaac")
        from simsentry_pro.adapters.isaac import IsaacAdapter

        assert _get_isaac_adapter() is IsaacAdapter

    def test_returns_none_when_pro_module_unimportable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Setting an entry in sys.modules to None forces ImportError on
        # any subsequent ``from <module> import ...`` per the import
        # system's documented behavior. monkeypatch restores sys.modules
        # automatically on test teardown.
        monkeypatch.setitem(sys.modules, "simsentry_pro.adapters.isaac", None)
        assert _get_isaac_adapter() is None


class TestEngineAdapterProtocol:
    def test_class_missing_method_fails_protocol_check(self) -> None:
        class Incomplete:
            def __enter__(self) -> "Incomplete":
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                pass

            # Missing generate_world / launch_engine / spawn_robot /
            # run_blocking / the capability properties.

        assert not isinstance(Incomplete(), EngineAdapter)


class TestEngineExit:
    def test_signal_is_named(self) -> None:
        exit_ = EngineExit(
            process="gzserver",
            returncode=-6,
            log_name="gzserver.log",
            last_log_line="Assertion `px != 0' failed.",
        )
        assert exit_.describe("before Nav2 launch") == (
            "gzserver exited with signal SIGABRT before Nav2 launch. "
            "Last line of gzserver.log: Assertion `px != 0' failed."
        )

    def test_unknown_signal_keeps_its_number(self) -> None:
        exit_ = EngineExit(process="gzserver", returncode=-200, log_name="gzserver.log")
        assert exit_.describe("x").startswith("gzserver exited with signal 200 x.")

    def test_exit_code_and_consequence_come_before_the_log(self) -> None:
        exit_ = EngineExit(process="gzserver", returncode=255, log_name="gzserver.log")
        assert exit_.describe("3 s after goal dispatch", consequence="No verdict.") == (
            "gzserver exited with code 255 3 s after goal dispatch. No verdict. "
            "gzserver.log is empty or missing."
        )
