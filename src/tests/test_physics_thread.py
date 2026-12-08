# SPDX-License-Identifier: MIT
"""Tests for finding gzserver's physics thread and lowering its priority."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from simsentry.adapters import physics_thread
from simsentry.adapters.physics_thread import (
    PhysicsThreadPriority,
    lower_physics_thread,
    measure_running_share,
    pick_physics_thread,
)
from simsentry.adapters.process_group import RUN_PROCESS_NICE

_PID = 64
_MAIN = _PID
_MASTER = 71
_TRANSPORT = 102
_PHYSICS = 145


class _FakeGzserver:
    """A ``/proc`` tree for one process whose threads sleep and work at set rates."""

    def __init__(self, root: Path, threads: dict[int, tuple[float, float]]) -> None:
        self._task = root / str(_PID) / "task"
        self.threads = dict(threads)
        self.clock_s = 0.0
        self.sleeps: list[float] = []
        self._counters: dict[int, tuple[float, float]] = {}
        for thread_id in threads:
            self._write(thread_id, 1000.0, 5e9)

    def _write(self, thread_id: int, switches: float, cpu_ns: float) -> None:
        self._counters[thread_id] = (switches, cpu_ns)
        folder = self._task / str(thread_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "schedstat").write_text(f"{int(cpu_ns)} 1234 99\n")
        (folder / "status").write_text(
            "Name:\tgzserver\n"
            f"voluntary_ctxt_switches:\t{int(switches)}\n"
            "nonvoluntary_ctxt_switches:\t7\n"
        )

    def remove(self, thread_id: int) -> None:
        del self.threads[thread_id]
        folder = self._task / str(thread_id)
        for name in ("schedstat", "status"):
            (folder / name).unlink()
        folder.rmdir()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock_s = round(self.clock_s + seconds, 6)
        for thread_id, (sleeps_per_s, cpu_share) in self.threads.items():
            switches, cpu_ns = self._counters.get(thread_id, (0.0, 0.0))
            self._write(
                thread_id, switches + sleeps_per_s * seconds, cpu_ns + cpu_share * seconds * 1e9
            )


_PAUSED = {
    _MAIN: (784.0, 0.015),
    _MASTER: (88.0, 0.002),
    _TRANSPORT: (12.0, 0.001),
    _PHYSICS: (994.0, 0.028),
}


@pytest.fixture
def gzserver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _FakeGzserver:
    fake = _FakeGzserver(tmp_path, _PAUSED)
    monkeypatch.setattr(physics_thread, "_PROC", tmp_path)
    monkeypatch.setattr(physics_thread.time, "sleep", fake.sleep)
    monkeypatch.setattr(physics_thread.time, "monotonic", lambda: fake.clock_s)
    return fake


def _picked() -> PhysicsThreadPriority:
    return PhysicsThreadPriority(
        outcome="picked",
        thread_id=_PHYSICS,
        paused_sleeps_per_s=994.0,
        next_sleeps_per_s=88.0,
        paused_cpu_share=0.028,
    )


def _measured() -> PhysicsThreadPriority:
    return _picked().model_copy(update={"running_cpu_share": 0.25})


class TestPick:
    def test_the_one_thread_that_sleeps_at_the_paused_worlds_rate_is_picked(
        self, gzserver: _FakeGzserver
    ) -> None:
        pick = pick_physics_thread(_PID, 1000)

        assert pick == PhysicsThreadPriority(
            outcome="picked",
            thread_id=_PHYSICS,
            paused_sleeps_per_s=994.0,
            next_sleeps_per_s=88.0,
            paused_cpu_share=0.028,
        )
        assert gzserver.sleeps == [0.5]

    def test_the_main_thread_is_never_picked(self, gzserver: _FakeGzserver) -> None:
        gzserver.remove(_PHYSICS)

        pick = pick_physics_thread(_PID, 1000)

        assert pick == PhysicsThreadPriority(
            outcome="no_thread", paused_sleeps_per_s=88.0, next_sleeps_per_s=12.0
        )

    def test_two_threads_at_the_worlds_rate_give_no_pick(self, gzserver: _FakeGzserver) -> None:
        gzserver.threads[_TRANSPORT] = (1004.0, 0.08)

        pick = pick_physics_thread(_PID, 1000)

        assert pick.outcome == "no_thread"
        assert pick.thread_id is None
        assert (pick.paused_sleeps_per_s, pick.next_sleeps_per_s) == (1004.0, 994.0)

    def test_a_thread_under_a_quarter_of_the_worlds_rate_is_not_picked(
        self, gzserver: _FakeGzserver
    ) -> None:
        gzserver.threads[_PHYSICS] = (240.0, 0.028)

        assert pick_physics_thread(_PID, 1000).outcome == "no_thread"

    def test_a_thread_woken_late_is_still_picked(self, gzserver: _FakeGzserver) -> None:
        gzserver.threads[_PHYSICS] = (400.0, 0.028)
        gzserver.threads[_MASTER] = (60.0, 0.002)

        assert pick_physics_thread(_PID, 1000).thread_id == _PHYSICS

    def test_a_world_that_is_still_loading_is_read_again(
        self, gzserver: _FakeGzserver, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        physics = gzserver.threads.pop(_PHYSICS)
        windows = iter([None, physics])
        plain_sleep = gzserver.sleep

        def sleep(seconds: float) -> None:
            plain_sleep(seconds)
            started = next(windows, None)
            if started is not None:
                gzserver.threads[_PHYSICS] = started

        monkeypatch.setattr(physics_thread.time, "sleep", sleep)

        pick = pick_physics_thread(_PID, 1000)

        assert pick.thread_id == _PHYSICS
        assert len(gzserver.sleeps) == 3

    def test_the_reads_stop_after_four_windows(self, gzserver: _FakeGzserver) -> None:
        gzserver.remove(_PHYSICS)

        pick_physics_thread(_PID, 1000)

        assert gzserver.sleeps == [0.5] * 4

    def test_a_host_without_proc_gives_no_pick_and_no_wait(
        self, gzserver: _FakeGzserver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(physics_thread, "_PROC", tmp_path / "absent")

        assert pick_physics_thread(_PID, 1000) == PhysicsThreadPriority(outcome="no_thread")
        assert gzserver.sleeps == []

    def test_the_involuntary_count_is_not_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = tmp_path / "1" / "task" / "2"
        task.mkdir(parents=True)
        (task / "schedstat").write_text("500 1 1\n")
        (task / "status").write_text(
            "nonvoluntary_ctxt_switches:\t7\nvoluntary_ctxt_switches:\t31\n"
        )
        monkeypatch.setattr(physics_thread, "_PROC", tmp_path)

        assert physics_thread._read_thread(1, 2) == (31, 500)

    def test_a_thread_without_scheduler_statistics_is_left_out(
        self, gzserver: _FakeGzserver, tmp_path: Path
    ) -> None:
        (tmp_path / str(_PID) / "task" / str(_PHYSICS) / "schedstat").write_text("")

        assert physics_thread._read_thread(_PID, _PHYSICS) is None


class TestMeasure:
    def test_the_threads_share_once_the_world_runs_is_recorded(
        self, gzserver: _FakeGzserver
    ) -> None:
        gzserver.threads[_PHYSICS] = (978.0, 0.246)

        record = measure_running_share(_PID, _picked())

        assert record == _picked().model_copy(update={"running_cpu_share": 0.246})
        assert gzserver.sleeps == [0.5]

    def test_a_share_that_did_not_rise_leaves_the_pick_standing(
        self, gzserver: _FakeGzserver
    ) -> None:
        gzserver.threads[_PHYSICS] = (994.0, 0.028)

        record = measure_running_share(_PID, _picked())

        assert (record.outcome, record.running_cpu_share) == ("picked", 0.028)

    def test_a_thread_that_is_gone_leaves_the_record_without_a_share(
        self, gzserver: _FakeGzserver
    ) -> None:
        gzserver.remove(_PHYSICS)

        assert measure_running_share(_PID, _picked()) == _picked()

    def test_a_record_without_a_pick_comes_back_unchanged(self, gzserver: _FakeGzserver) -> None:
        record = PhysicsThreadPriority(outcome="no_thread", paused_sleeps_per_s=88.0)

        assert measure_running_share(_PID, record) is record
        assert gzserver.sleeps == []


class TestLower:
    @pytest.fixture
    def kernel(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        calls = MagicMock()
        calls.getpriority.return_value = 0
        monkeypatch.setattr(physics_thread.os, "getpriority", calls.getpriority)
        monkeypatch.setattr(physics_thread.os, "setpriority", calls.setpriority)
        monkeypatch.setattr(physics_thread, "lower_autogroup", calls.lower_autogroup)
        return calls

    def test_the_thread_gets_the_nice_value_of_the_runs_own_processes(
        self, gzserver: _FakeGzserver, kernel: MagicMock
    ) -> None:
        kernel.getpriority.return_value = 2

        record = lower_physics_thread(_PID, _measured())

        kernel.getpriority.assert_called_once_with(os.PRIO_PROCESS, 0)
        kernel.setpriority.assert_called_once_with(os.PRIO_PROCESS, _PHYSICS, 2 + RUN_PROCESS_NICE)
        assert record == _measured().model_copy(
            update={"outcome": "lowered", "nice": 2 + RUN_PROCESS_NICE}
        )

    def test_a_pick_without_a_running_share_is_lowered(
        self, gzserver: _FakeGzserver, kernel: MagicMock
    ) -> None:
        assert lower_physics_thread(_PID, _picked()).outcome == "lowered"
        kernel.setpriority.assert_called_once()

    def test_the_nice_value_stops_at_19(self, gzserver: _FakeGzserver, kernel: MagicMock) -> None:
        kernel.getpriority.return_value = 15

        assert lower_physics_thread(_PID, _measured()).nice == 19

    def test_gzservers_session_is_set_level_with_the_other_sessions(
        self, gzserver: _FakeGzserver, kernel: MagicMock
    ) -> None:
        lower_physics_thread(_PID, _measured())

        kernel.lower_autogroup.assert_called_once_with(_PID)

    def test_a_thread_that_left_gzserver_is_not_touched(
        self, gzserver: _FakeGzserver, kernel: MagicMock
    ) -> None:
        gzserver.remove(_PHYSICS)

        record = lower_physics_thread(_PID, _measured())

        kernel.setpriority.assert_not_called()
        kernel.lower_autogroup.assert_not_called()
        assert (record.outcome, record.nice) == ("not_lowered", None)

    def test_a_refused_change_is_recorded(self, gzserver: _FakeGzserver, kernel: MagicMock) -> None:
        kernel.setpriority.side_effect = PermissionError(1, "Operation not permitted")

        record = lower_physics_thread(_PID, _measured())

        kernel.lower_autogroup.assert_not_called()
        assert (record.outcome, record.nice) == ("not_lowered", None)

    @pytest.mark.parametrize("outcome", ["no_thread", "not_lowered", "lowered"])
    def test_only_a_picked_thread_is_lowered(
        self, gzserver: _FakeGzserver, kernel: MagicMock, outcome: str
    ) -> None:
        record = _picked().model_copy(update={"outcome": outcome})

        assert lower_physics_thread(_PID, record) is record
        kernel.setpriority.assert_not_called()
        assert gzserver.sleeps == []

    def test_the_change_waits_until_gzserver_starts_no_more_threads(
        self, gzserver: _FakeGzserver, kernel: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plain_sleep = gzserver.sleep

        def sleep(seconds: float) -> None:
            plain_sleep(seconds)
            if len(gzserver.sleeps) == 3:
                gzserver.threads[200] = (10.0, 0.001)

        monkeypatch.setattr(physics_thread.time, "sleep", sleep)

        lower_physics_thread(_PID, _measured())

        # The new thread appears 0.4 s in, and the change waits 0.5 s after that.
        assert gzserver.clock_s == pytest.approx(0.9)
        kernel.setpriority.assert_called_once()

    def test_the_wait_for_new_threads_has_a_limit(
        self, gzserver: _FakeGzserver, kernel: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plain_sleep = gzserver.sleep

        def sleep(seconds: float) -> None:
            plain_sleep(seconds)
            gzserver.threads[200 + len(gzserver.sleeps)] = (10.0, 0.001)

        monkeypatch.setattr(physics_thread.time, "sleep", sleep)

        lower_physics_thread(_PID, _measured())

        assert gzserver.clock_s == pytest.approx(5.0)
        kernel.setpriority.assert_called_once()
