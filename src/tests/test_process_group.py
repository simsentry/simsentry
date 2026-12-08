# SPDX-License-Identifier: MIT
"""Tests for ``simsentry.adapters.process_group``.

The teardown tests patch ``os.killpg`` so they run without a real process
group. The session-registry reap tests at the end launch a real detached
child (the way gzserver is launched) to prove the parent-side backstop
actually kills an orphaned group.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters import process_group as pg
from simsentry.adapters.process_group import (
    RUN_PROCESS_NICE,
    interrupt_process_group,
    kill_orphan_session_groups,
    lower_run_processes,
    popen_session_leader,
    read_log_tail,
    release_exited_session_leader,
    ros2_run_exit_text,
    run_command,
    session_registry_path,
    set_session_registry,
    subprocess_environment,
    terminate_process_group,
    topic_reader_exit_text,
    track_session_leader,
)

_KILLPG = "simsentry.adapters.process_group.os.killpg"


def _proc(pid: int = 4321) -> MagicMock:
    """A Popen stand-in whose ``wait`` exits cleanly by default."""
    proc = MagicMock(spec=subprocess.Popen)
    proc.pid = pid
    proc.wait.return_value = 0
    return proc


@pytest.fixture
def _registry_reset():
    """Disable the process-global registry after a test so it never leaks
    an enabled state into the rest of the (in-process) suite."""
    yield
    set_session_registry(None)


class TestRos2RunExitText:
    """ros2 run reports its node's signal on one line and in an exit status above 128."""

    def test_a_node_a_signal_ended_is_named_by_the_signal(self) -> None:
        assert ros2_run_exit_text(
            245, "lifecycle node launched.\n[ros2run]: Segmentation fault\n"
        ) == ("died of signal SIGSEGV (exit code 245)")
        assert (
            ros2_run_exit_text(250, "[ros2run]: Aborted")
            == "died of signal SIGABRT (exit code 250)"
        )

    def test_a_nodes_own_failure_exit_keeps_its_code(self) -> None:
        assert ros2_run_exit_text(245, "[ros2run]: Process exited with failure 245") == (
            "exited with code 245"
        )
        assert ros2_run_exit_text(1, "[ros2run]: Process exited with failure 1") == (
            "exited with code 1"
        )
        assert ros2_run_exit_text(200, "nothing from ros2run") == "exited with code 200"

    def test_the_ros2_run_process_itself_killed_is_named(self) -> None:
        assert ros2_run_exit_text(-9, "") == "died of signal SIGKILL (exit code -9)"


class TestTopicReaderExitText:
    """A topic reader's exit is named with the last line it printed."""

    def test_the_last_line_of_the_first_output_holding_one_is_quoted(self) -> None:
        assert topic_reader_exit_text("/odom", 1, "", "Traceback\n\x1b[31mFault: x\x1b[0m\n\n") == (
            'the /odom subscriber exited with code 1 after printing "Fault: x"'
        )

    def test_a_reader_that_printed_nothing_says_so(self) -> None:
        assert topic_reader_exit_text("/scan", -11, None, b"") == (
            "the /scan subscriber exited with signal SIGSEGV and printed nothing"
        )


class TestTerminateProcessGroup:
    """Group-scoped SIGTERM → SIGKILL teardown."""

    @patch(_KILLPG)
    def test_clean_exit_sends_one_sigterm_to_the_group(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        terminate_process_group(proc, name="gzserver")

        # One signal only: SIGTERM to the leader's own pid (== pgid).
        mock_killpg.assert_called_once_with(proc.pid, signal.SIGTERM)
        proc.wait.assert_called_once_with(timeout=5.0)

    @patch(_KILLPG)
    def test_escalates_to_sigkill_on_timeout(self, mock_killpg: MagicMock) -> None:
        proc = _proc()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="x", timeout=5.0),
            0,  # exits after SIGKILL
        ]

        terminate_process_group(proc, name="Nav2", term_timeout=10.0)

        assert mock_killpg.call_args_list == [
            ((proc.pid, signal.SIGTERM),),
            ((proc.pid, signal.SIGKILL),),
        ]
        assert proc.wait.call_count == 2

    @patch(_KILLPG)
    def test_targets_the_pid_as_the_group_id(self, mock_killpg: MagicMock) -> None:
        # Contract: launched with start_new_session=True, so pgid == pid.
        proc = _proc(pid=99999)

        terminate_process_group(proc)

        assert mock_killpg.call_args[0][0] == 99999

    @patch(_KILLPG, side_effect=ProcessLookupError)
    def test_already_gone_group_is_swallowed(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        # An empty/gone group must not raise out of teardown.
        terminate_process_group(proc)

        mock_killpg.assert_called_once()

    @patch(_KILLPG, side_effect=PermissionError)
    def test_permission_error_is_swallowed(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        terminate_process_group(proc)  # must not raise

    @patch(_KILLPG)
    def test_undead_leader_after_sigkill_does_not_raise(self, mock_killpg: MagicMock) -> None:
        proc = _proc()
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="x", timeout=5.0)

        terminate_process_group(proc, kill_timeout=2.0)  # must not raise

        assert proc.wait.call_count == 2

    @patch(_KILLPG)
    def test_custom_timeouts_forwarded_to_wait(self, mock_killpg: MagicMock) -> None:
        proc = _proc()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="x", timeout=8.0),
            0,
        ]

        terminate_process_group(proc, term_timeout=8.0, kill_timeout=3.0)

        assert proc.wait.call_args_list[0].kwargs["timeout"] == 8.0
        assert proc.wait.call_args_list[1].kwargs["timeout"] == 3.0


class TestInterruptProcessGroup:
    """Group-scoped SIGINT-first teardown (flush path for ros2 bag record)."""

    @patch(_KILLPG)
    def test_clean_exit_sends_one_sigint_to_the_group(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        interrupt_process_group(proc, name="rosbag recorder")

        mock_killpg.assert_called_once_with(proc.pid, signal.SIGINT)
        proc.wait.assert_called_once_with(timeout=5.0)

    @patch(_KILLPG)
    def test_escalates_to_sigterm_then_sigkill(self, mock_killpg: MagicMock) -> None:
        proc = _proc()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="x", timeout=5.0),  # after SIGINT
            subprocess.TimeoutExpired(cmd="x", timeout=5.0),  # after SIGTERM
            0,  # exits after SIGKILL
        ]

        interrupt_process_group(proc, name="rosbag recorder")

        assert mock_killpg.call_args_list == [
            ((proc.pid, signal.SIGINT),),
            ((proc.pid, signal.SIGTERM),),
            ((proc.pid, signal.SIGKILL),),
        ]
        assert proc.wait.call_count == 3

    @patch(_KILLPG)
    def test_custom_timeouts_forwarded_to_wait(self, mock_killpg: MagicMock) -> None:
        proc = _proc()
        proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="x", timeout=2.0),
            0,  # exits after SIGTERM
        ]

        interrupt_process_group(proc, int_timeout=2.0, term_timeout=7.0, kill_timeout=3.0)

        assert proc.wait.call_args_list[0].kwargs["timeout"] == 2.0
        assert proc.wait.call_args_list[1].kwargs["timeout"] == 7.0

    @patch(_KILLPG, side_effect=ProcessLookupError)
    def test_already_gone_group_is_swallowed(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        interrupt_process_group(proc)  # must not raise

    @patch(_KILLPG)
    def test_sigint_exit_releases_leader_from_registry(
        self, mock_killpg: MagicMock, tmp_path, _registry_reset
    ) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=556)
        track_session_leader(leader)

        interrupt_process_group(leader)

        assert reg.read_text() == ""

    @patch(_KILLPG)
    def test_escalated_teardown_releases_leader_from_registry(
        self, mock_killpg: MagicMock, tmp_path, _registry_reset
    ) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=557)
        leader.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="x", timeout=5.0),
            0,
        ]
        track_session_leader(leader)

        interrupt_process_group(leader)

        assert reg.read_text() == ""

    @patch(_KILLPG)
    def test_no_sigterm_step_goes_from_sigint_to_sigkill(
        self, mock_killpg: MagicMock, tmp_path, _registry_reset
    ) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=558)
        leader.wait.side_effect = [subprocess.TimeoutExpired(cmd="x", timeout=5.0), 0]
        track_session_leader(leader)

        interrupt_process_group(leader, term_timeout=None, kill_timeout=3.0)

        assert mock_killpg.call_args_list == [
            ((558, signal.SIGINT),),
            ((558, signal.SIGKILL),),
        ]
        assert [c.kwargs["timeout"] for c in leader.wait.call_args_list] == [5.0, 3.0]
        assert reg.read_text() == ""


class TestInstallInterruptHandlers:
    """The first SIGINT or SIGTERM raises, and a later one cannot cut the teardown short."""

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_the_first_signal_raises_with_its_name(self, sig, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers()
        with pytest.raises(KeyboardInterrupt) as excinfo:
            os.kill(os.getpid(), sig)
        assert pg.interrupt_signal_name(excinfo.value) == signal.Signals(sig).name

    def test_a_later_signal_is_logged_not_raised(
        self, _restore_signal_handlers, caplog: pytest.LogCaptureFixture
    ) -> None:
        pg.install_interrupt_handlers()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)
        assert "SIGTERM received while stopping after SIGINT" in caplog.text

    def test_a_child_started_after_the_signal_keeps_the_default_dispositions(
        self, _restore_signal_handlers
    ) -> None:
        """An ignored disposition would be inherited, and the child could not be stopped."""
        pg.install_interrupt_handlers()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                "import signal; print(signal.getsignal(signal.SIGTERM) == signal.SIG_DFL)",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert child.stdout.strip() == "True"

    def test_a_plain_keyboard_interrupt_reads_as_sigint(self) -> None:
        assert pg.interrupt_signal_name(KeyboardInterrupt()) == "SIGINT"


@pytest.fixture
def _unmarked(monkeypatch: pytest.MonkeyPatch):
    """Leave this process without a run ID after a test that sets one."""
    monkeypatch.setattr(pg, "_run_id", None)
    monkeypatch.delenv(pg.RUN_ID_ENV, raising=False)
    yield
    os.environ.pop(pg.RUN_ID_ENV, None)


class _FakeProc:
    """A stand-in ``proc`` folder whose processes die when ``os.kill`` reaches them."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.signals: list[tuple[int, int]] = []
        self.on_kill: dict[int, object] = {}
        self.unkillable: set[int] = set()
        monkeypatch.setattr(pg.os, "kill", self._kill)
        monkeypatch.setattr(pg.time, "sleep", lambda _s: None)

    def add(self, pid: int, name: str, *entries: str) -> None:
        folder = self.root / str(pid)
        folder.mkdir()
        (folder / "environ").write_bytes(b"".join(e.encode() + b"\0" for e in entries))
        (folder / "comm").write_text(name + "\n")

    def alive(self) -> set[int]:
        return {int(p.name) for p in self.root.iterdir() if (p / "environ").read_bytes()}

    def _kill(self, pid: int, sig: int) -> None:
        self.signals.append((pid, sig))
        effect = self.on_kill.get(pid)
        if isinstance(effect, BaseException):
            raise effect
        if callable(effect):
            effect()
        if pid not in self.unkillable:
            (self.root / str(pid) / "environ").write_bytes(b"")


class TestMarkRunProcesses:
    """A run gives each process it starts the run's own ID."""

    def test_a_child_started_after_the_mark_holds_the_value(self, _unmarked) -> None:
        pg.mark_run_processes()
        child = subprocess.run(
            [sys.executable, "-c", f"import os; print(os.environ[{pg.RUN_ID_ENV!r}])"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert child.stdout.strip() == os.environ[pg.RUN_ID_ENV] != ""

    def test_each_run_gets_another_value(self, _unmarked) -> None:
        pg.mark_run_processes()
        first = os.environ[pg.RUN_ID_ENV]
        pg.mark_run_processes()
        assert os.environ[pg.RUN_ID_ENV] != first


class TestKillMarkedProcesses:
    """An interrupted run kills the processes whose environment holds its run ID, and no other."""

    def _entry(self) -> str:
        pg.mark_run_processes()
        return f"{pg.RUN_ID_ENV}={os.environ[pg.RUN_ID_ENV]}"

    def test_kills_each_holder_and_names_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        entry = self._entry()
        proc.add(101, "Xvfb", "PATH=/usr/bin", entry)
        proc.add(102, "ros2", entry, "HOME=/root")

        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            killed = pg.kill_marked_processes(tmp_path)

        assert killed == {101: "Xvfb", 102: "ros2"}
        assert sorted(proc.signals) == [(101, signal.SIGKILL), (102, signal.SIGKILL)]
        assert "Killed 2 process(es) the interrupted run had left running" in caplog.text
        assert "Xvfb (pid 101), ros2 (pid 102)" in caplog.text

    def test_leaves_a_process_of_another_run_or_of_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        entry = self._entry()
        proc.add(201, "gzserver", f"{pg.RUN_ID_ENV}=0123456789abcdef0123456789abcdef")
        proc.add(202, "bash", "PATH=/usr/bin")
        proc.add(203, "other", entry + "0")
        proc.add(204, "other", "X" + entry)

        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            assert pg.kill_marked_processes(tmp_path) == {}

        assert proc.signals == []
        assert caplog.text == ""

    def test_leaves_this_process_and_the_resource_tracker(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        entry = self._entry()
        proc.add(os.getpid(), "simsentry", entry)
        proc.add(301, "python3", entry)
        proc.add(302, "nav2_container", entry)
        monkeypatch.setattr(pg.resource_tracker._resource_tracker, "_pid", 301)

        assert pg.kill_marked_processes(tmp_path) == {302: "nav2_container"}

    def test_reads_again_for_a_process_started_while_it_killed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        entry = self._entry()
        proc.add(401, "ros2", entry)
        proc.on_kill[401] = lambda: proc.add(402, "nav2_container", entry)

        assert pg.kill_marked_processes(tmp_path) == {401: "ros2", 402: "nav2_container"}
        assert proc.alive() == set()

    def test_a_process_that_exits_first_is_not_counted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        proc.add(501, "ros2", self._entry())
        proc.on_kill[501] = ProcessLookupError()
        monkeypatch.setattr(pg, "_KILL_ROUNDS", 3)

        assert pg.kill_marked_processes(tmp_path) == {}

    def test_a_process_it_may_not_kill_is_named_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        proc.add(601, "sudo", self._entry())
        proc.on_kill[601] = PermissionError()

        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            assert pg.kill_marked_processes(tmp_path) == {}

        assert proc.signals == [(601, signal.SIGKILL)]
        assert caplog.text.count("Not permitted to kill sudo (pid 601)") == 1

    def test_a_process_that_outlives_the_kill_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        entry = self._entry()
        proc.add(701, "kit", entry)
        proc.unkillable.add(701)
        monkeypatch.setattr(pg, "_KILL_ROUNDS", 3)

        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            assert pg.kill_marked_processes(tmp_path) == {701: "kit"}

        assert proc.signals == [(701, signal.SIGKILL)] * 3
        assert "Still running after SIGKILL: kit (pid 701)" in caplog.text

    def test_an_unmarked_run_reads_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _unmarked
    ) -> None:
        proc = _FakeProc(tmp_path, monkeypatch)
        proc.add(801, "Xvfb", f"{pg.RUN_ID_ENV}=")

        assert pg.kill_marked_processes(tmp_path) == {}
        assert proc.signals == []

    def test_a_host_without_proc_kills_nothing(self, tmp_path: Path, _unmarked) -> None:
        pg.mark_run_processes()
        assert pg.kill_marked_processes(tmp_path / "missing") == {}

    @pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs a proc filesystem")
    def test_kills_a_real_process_whose_parent_is_gone(self, tmp_path: Path, _unmarked) -> None:
        """The process is found by its value, with no handle and no parent left."""
        pg.mark_run_processes()
        pid_file = tmp_path / "pid"
        launcher = (
            "import subprocess, sys; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
            "start_new_session=True); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))"
        )
        subprocess.run([sys.executable, "-c", launcher], check=True, timeout=30)
        orphan = int(pid_file.read_text())
        try:
            killed = pg.kill_marked_processes()
            assert orphan in killed
            assert (
                pg._proc_starttime(orphan) is None
                or not Path(f"/proc/{orphan}/environ").read_bytes()
            )
        finally:
            try:
                os.kill(orphan, signal.SIGKILL)
            except ProcessLookupError:
                pass


class TestDeferredInterrupts:
    """A teardown runs to its end, and the signal that arrived in it stops the caller."""

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_the_block_finishes_and_raises_the_signal_at_its_end(
        self, sig, _restore_signal_handlers, caplog: pytest.LogCaptureFixture
    ) -> None:
        pg.install_interrupt_handlers()
        steps = []
        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            with pytest.raises(KeyboardInterrupt) as excinfo:
                with pg.deferred_interrupts():
                    os.kill(os.getpid(), sig)
                    steps.append("after the signal")
        assert steps == ["after the signal"]
        assert pg.interrupt_signal_name(excinfo.value) == signal.Signals(sig).name
        assert f"{signal.Signals(sig).name} received during a teardown" in caplog.text

    def test_a_later_signal_inside_the_block_is_logged(
        self, _restore_signal_handlers, caplog: pytest.LogCaptureFixture
    ) -> None:
        pg.install_interrupt_handlers()
        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            with pytest.raises(KeyboardInterrupt):
                with pg.deferred_interrupts():
                    os.kill(os.getpid(), signal.SIGINT)
                    os.kill(os.getpid(), signal.SIGTERM)
        assert "SIGTERM received while stopping after SIGINT" in caplog.text

    def test_an_interrupt_raised_before_the_block_is_not_raised_again(
        self, _restore_signal_handlers
    ) -> None:
        """The teardown runs while that first interrupt unwinds; a second one would mask it."""
        pg.install_interrupt_handlers()
        steps = []
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            finally:
                with pg.deferred_interrupts():
                    steps.append("teardown")
        assert steps == ["teardown"]

    def test_a_block_with_no_signal_raises_nothing(self, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers()
        with pg.deferred_interrupts():
            pass

    def test_a_nested_block_defers_until_the_outer_one_ends(self, _restore_signal_handlers) -> None:
        steps = []
        pg.install_interrupt_handlers()
        with pytest.raises(KeyboardInterrupt):
            with pg.deferred_interrupts():
                with pg.deferred_interrupts():
                    os.kill(os.getpid(), signal.SIGTERM)
                steps.append("after the inner block")
        assert steps == ["after the inner block"]


class TestSignalReceived:
    """The handlers' own record of a signal, which a save after a signal reads."""

    def test_false_until_a_handled_signal(self, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers()
        assert pg.signal_received() is False
        with pytest.raises(KeyboardInterrupt):
            with pg.deferred_interrupts():
                os.kill(os.getpid(), signal.SIGTERM)
                assert pg.signal_received() is True
        assert pg.signal_received() is True


class TestKillProcessGroup:
    @patch(_KILLPG)
    def test_sends_sigkill_to_the_group_and_releases_it(self, mock_killpg: MagicMock) -> None:
        proc = _proc()

        with patch.object(pg, "_release_session_leader") as released:
            pg.kill_process_group(proc, name="Contact recorder")

        mock_killpg.assert_called_once_with(proc.pid, signal.SIGKILL)
        proc.wait.assert_called_once_with(timeout=5.0)
        released.assert_called_once_with(proc.pid)


class TestInterruptHold:
    """A signal during a run's setup is held until ``end_interrupt_hold`` raises it."""

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_a_held_signal_is_raised_when_the_hold_ends(
        self, sig, _restore_signal_handlers, caplog: pytest.LogCaptureFixture
    ) -> None:
        pg.install_interrupt_handlers(hold=True)
        steps = []
        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            os.kill(os.getpid(), sig)
            steps.append("after the signal")
            with pytest.raises(KeyboardInterrupt) as excinfo:
                pg.end_interrupt_hold()
        assert steps == ["after the signal"]
        assert pg.interrupt_signal_name(excinfo.value) == signal.Signals(sig).name
        assert f"{signal.Signals(sig).name} received during the run's setup" in caplog.text

    def test_a_hold_with_no_signal_ends_without_raising(self, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers(hold=True)
        pg.end_interrupt_hold()

    def test_a_signal_after_the_hold_raises_at_once(self, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers(hold=True)
        pg.end_interrupt_hold()
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            os.kill(os.getpid(), signal.SIGTERM)

    def test_a_later_signal_during_the_hold_is_logged_and_the_first_is_raised(
        self, _restore_signal_handlers, caplog: pytest.LogCaptureFixture
    ) -> None:
        pg.install_interrupt_handlers(hold=True)
        with caplog.at_level("WARNING", logger="simsentry.adapters.process_group"):
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt, match="SIGINT"):
            pg.end_interrupt_hold()
        assert "SIGTERM received while stopping after SIGINT" in caplog.text

    def test_a_teardown_block_during_the_hold_leaves_the_signal_to_the_hold(
        self, _restore_signal_handlers
    ) -> None:
        """A ``deferred_interrupts`` block that raised the signal during setup would skip the seed list."""
        pg.install_interrupt_handlers(hold=True)
        with pg.deferred_interrupts():
            os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            pg.end_interrupt_hold()

    def test_installing_again_drops_a_held_signal(self, _restore_signal_handlers) -> None:
        pg.install_interrupt_handlers(hold=True)
        os.kill(os.getpid(), signal.SIGTERM)
        pg.install_interrupt_handlers()
        with pytest.raises(KeyboardInterrupt, match="SIGINT"):
            os.kill(os.getpid(), signal.SIGINT)


class TestSessionRegistry:
    """Per-process tracking of session leaders for the parent backstop."""

    def test_path_lives_under_work_dir(self, tmp_path) -> None:
        assert session_registry_path(tmp_path) == tmp_path / "sim_pgids"

    def test_set_enables_and_empties_the_file(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        assert reg.exists() and reg.read_text() == ""

    def test_track_then_release_round_trip(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)

        track_session_leader(_proc(pid=4242))
        # One line per leader, pgid first (a starttime token may follow).
        lines = [line.split() for line in reg.read_text().splitlines() if line]
        assert [parts[0] for parts in lines] == ["4242"]

        pg._release_session_leader(4242)
        assert reg.read_text() == ""

    def test_track_records_leader_starttime(self, tmp_path, _registry_reset) -> None:
        """The (pgid, starttime) pair lets the reaper detect pid recycling."""
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)

        with patch.object(pg, "_proc_starttime", return_value="777"):
            track_session_leader(_proc(pid=4242))

        assert reg.read_text().splitlines() == ["4242 777"]

    def test_registry_write_leaves_no_tmp_residue(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        track_session_leader(_proc(pid=4242))

        assert reg.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_track_is_noop_when_disabled(self, _registry_reset) -> None:
        set_session_registry(None)
        track_session_leader(_proc(pid=7))  # no registry path -> no error

    @patch(_KILLPG)
    def test_terminate_releases_leader_from_registry(
        self, mock_killpg: MagicMock, tmp_path, _registry_reset
    ) -> None:
        """A leader torn down through our own path drops from the registry,
        so the parent backstop will not re-kill it."""
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=555)
        track_session_leader(leader)
        lines = [line.split() for line in reg.read_text().splitlines() if line]
        assert [parts[0] for parts in lines] == ["555"]

        terminate_process_group(leader)

        assert reg.read_text() == ""

    def test_a_stale_snapshot_cannot_drop_a_pgid_another_thread_added(
        self, tmp_path, _registry_reset
    ) -> None:
        """One Isaac child launches session leaders from one thread per env.
        A thread that reads the live pgids and is then held up must not write
        that stale set over a newer one, or the parent sweep never sees the
        group the other thread registered."""
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        first_write_reached = threading.Event()
        release_first_write = threading.Event()
        real_write_text = Path.write_text

        def _hold_the_first_write(self, data, *args, **kwargs):
            if self.name.startswith("sim_pgids") and not first_write_reached.is_set():
                first_write_reached.set()
                release_first_write.wait(timeout=10)
            return real_write_text(self, data, *args, **kwargs)

        with patch.object(Path, "write_text", _hold_the_first_write):
            held = threading.Thread(target=track_session_leader, args=(_proc(pid=8001),))
            held.start()
            assert first_write_reached.wait(timeout=10)
            other = threading.Thread(target=track_session_leader, args=(_proc(pid=8002),))
            other.start()
            other.join(timeout=0.25)
            release_first_write.set()
            other.join(timeout=10)
            held.join(timeout=10)

        recorded = {int(line.split()[0]) for line in reg.read_text().splitlines() if line}
        assert recorded == {8001, 8002}


class TestReleaseExitedSessionLeader:
    """Self-exited leaders (a goal client finishing its job) drop from the
    registry so the sweep never 'reaps' the dead group with a warning."""

    def test_exited_leader_dropped_from_registry(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=558)
        leader.poll.return_value = 0  # exited on its own
        track_session_leader(leader)

        release_exited_session_leader(leader)

        assert reg.read_text() == ""

    def test_running_leader_kept(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        leader = _proc(pid=559)
        leader.poll.return_value = None  # still running
        track_session_leader(leader)

        release_exited_session_leader(leader)

        lines = [line.split() for line in reg.read_text().splitlines() if line]
        assert [parts[0] for parts in lines] == ["559"]


class TestKillpgTypeGuard:
    """``_killpg`` refuses a non-int pgid.

    ``os.killpg`` coerces its argument through ``__index__``, and a
    ``MagicMock``'s reads as 1, so a test stand-in that reaches a real
    teardown would signal the init group rather than fail.
    """

    def test_mock_pid_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="pgid must be an int"):
            pg._killpg(MagicMock(), signal.SIGTERM)

    def test_int_pgid_is_passed_through(self) -> None:
        with patch("os.killpg") as mock_killpg:
            pg._killpg(4242, signal.SIGTERM)
        mock_killpg.assert_called_once_with(4242, signal.SIGTERM)


class TestKillOrphanSessionGroups:
    """Parent-side reap of groups a dead worker or engine child left registered."""

    def test_missing_file_is_noop(self, tmp_path) -> None:
        assert kill_orphan_session_groups(tmp_path / "nope", owner="worker 0") == 0

    def test_empty_file_is_noop(self, tmp_path) -> None:
        (tmp_path / "empty").write_text("")
        assert kill_orphan_session_groups(tmp_path / "empty", owner="worker 0") == 0

    def test_garbage_tokens_skipped(self, tmp_path) -> None:
        f = tmp_path / "sim_pgids"
        f.write_text("not_a_pid\n\n")
        assert kill_orphan_session_groups(f, owner="worker 0") == 0

    @patch(_KILLPG)
    def test_each_listed_group_sigkilled(self, mock_killpg: MagicMock, tmp_path) -> None:
        f = tmp_path / "sim_pgids"
        f.write_text("111\n222\n")

        assert kill_orphan_session_groups(f, owner="worker 0") == 2

        assert mock_killpg.call_args_list == [
            ((111, signal.SIGKILL),),
            ((222, signal.SIGKILL),),
        ]

    @patch(_KILLPG)
    def test_recycled_pid_is_skipped(self, mock_killpg: MagicMock, tmp_path) -> None:
        """A live process at the registered pid with a different start time
        is a recycled pid; killpg would hit a stranger's group."""
        f = tmp_path / "sim_pgids"
        f.write_text("111 100\n")

        with patch.object(pg, "_proc_starttime", return_value="999"):
            assert kill_orphan_session_groups(f, owner="worker 0") == 0

        mock_killpg.assert_not_called()

    @patch(_KILLPG)
    def test_matching_starttime_is_killed(self, mock_killpg: MagicMock, tmp_path) -> None:
        f = tmp_path / "sim_pgids"
        f.write_text("111 100\n")

        with patch.object(pg, "_proc_starttime", return_value="100"):
            assert kill_orphan_session_groups(f, owner="worker 0") == 1

        mock_killpg.assert_called_once_with(111, signal.SIGKILL)

    @patch(_KILLPG)
    def test_warning_names_the_owner_and_the_consequence(
        self, mock_killpg: MagicMock, tmp_path, caplog
    ) -> None:
        """The same sweep runs for a pool worker and for an engine child, so
        the line has to say whose groups these were."""
        f = tmp_path / "sim_pgids"
        f.write_text("111\n")

        with caplog.at_level("WARNING", logger=pg.logger.name):
            kill_orphan_session_groups(f, owner="the Isaac scenario child")

        assert "the Isaac scenario child" in caplog.text
        assert "publish into the next run on this host" in caplog.text

    @patch(_KILLPG)
    def test_gone_leader_still_killpged(self, mock_killpg: MagicMock, tmp_path) -> None:
        """No process at the pid is not proof the group is gone: a leader
        can exit while its group lives on, and the pgid cannot have been
        recycled while the group is non-empty."""
        f = tmp_path / "sim_pgids"
        f.write_text("111 100\n")

        with patch.object(pg, "_proc_starttime", return_value=None):
            assert kill_orphan_session_groups(f, owner="worker 0") == 1

        mock_killpg.assert_called_once_with(111, signal.SIGKILL)


class TestPopenSessionLeaderReap:
    """End-to-end: a tracked detached child is reaped by the parent sweep."""

    def test_detached_tracked_and_reaped(self, tmp_path, _registry_reset) -> None:
        reg = tmp_path / "sim_pgids"
        set_session_registry(reg)
        proc = popen_session_leader([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            # Own session: pgid == pid (the killpg-scoping contract).
            assert os.getpgid(proc.pid) == proc.pid
            # Recorded for the parent backstop.
            assert str(proc.pid) in reg.read_text().split()
            # The parent sweep killpgs the orphaned group.
            assert kill_orphan_session_groups(reg, owner="worker 0") == 1
            proc.wait(timeout=10)
            assert proc.returncode is not None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


class TestPopenSessionLeaderLog:
    """``log_path`` captures the child's stdout and stderr in one file."""

    def test_both_streams_land_in_the_file(self, tmp_path, _registry_reset) -> None:
        log = tmp_path / "child.log"
        proc = popen_session_leader(
            [
                sys.executable,
                "-c",
                "import sys; print('to stdout'); print('to stderr', file=sys.stderr)",
            ],
            log_path=log,
        )
        proc.wait(timeout=10)
        text = log.read_text()
        assert "to stdout" in text
        assert "to stderr" in text

    def test_truncates_a_stale_file(self, tmp_path, _registry_reset) -> None:
        log = tmp_path / "child.log"
        log.write_text("prior run\n")
        proc = popen_session_leader([sys.executable, "-c", "print('fresh')"], log_path=log)
        proc.wait(timeout=10)
        assert "prior run" not in log.read_text()

    @patch("simsentry.adapters.process_group.subprocess.Popen")
    def test_parent_handle_closed_after_launch(
        self, mock_popen: MagicMock, tmp_path, _registry_reset
    ) -> None:
        popen_session_leader(["cmd"], log_path=tmp_path / "child.log")
        kwargs = mock_popen.call_args.kwargs
        assert kwargs["stderr"] is subprocess.STDOUT
        assert kwargs["stdout"].closed


@pytest.fixture
def _lowered():
    lower_run_processes(True)
    yield
    lower_run_processes(False)


class TestRunCommand:
    """While a run lowers its processes, a command runs under ``nice``."""

    def test_unchanged_while_not_lowered(self) -> None:
        assert run_command(("ros2", "service", "list")) == ["ros2", "service", "list"]

    def test_behind_nice_while_lowered(self, _lowered) -> None:
        assert run_command([sys.executable, "-c", "pass"]) == [
            "nice",
            "-n",
            str(RUN_PROCESS_NICE),
            sys.executable,
            "-c",
            "pass",
        ]

    def test_a_missing_program_raises_as_popen_would(self, _lowered) -> None:
        with pytest.raises(FileNotFoundError):
            run_command(["simsentry-no-such-program"])

    def test_the_program_is_found_on_the_given_path(self, tmp_path: Path, _lowered) -> None:
        program = tmp_path / "tool"
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)

        assert run_command(["tool"], {"PATH": str(tmp_path)})[-1] == "tool"
        with pytest.raises(FileNotFoundError):
            run_command(["tool"], {"PATH": "/nonexistent"})


class TestPopenSessionLeaderPriority:
    """A lowered run starts every session below the simulated world's priority."""

    def _nice_of_child(self, tmp_path: Path, **kwargs) -> int:
        log = tmp_path / "nice.log"
        proc = popen_session_leader(
            [sys.executable, "-c", "import os; print(os.getpriority(os.PRIO_PROCESS, 0))"],
            log_path=log,
            **kwargs,
        )
        proc.wait(timeout=10)
        return int(log.read_text().split()[-1])

    def test_a_run_process_runs_lowered(self, tmp_path: Path, _registry_reset, _lowered) -> None:
        own = os.getpriority(os.PRIO_PROCESS, 0)
        assert self._nice_of_child(tmp_path) == min(own + RUN_PROCESS_NICE, 19)

    def test_a_world_process_keeps_this_priority(
        self, tmp_path: Path, _registry_reset, _lowered
    ) -> None:
        own = os.getpriority(os.PRIO_PROCESS, 0)
        assert self._nice_of_child(tmp_path, world_process=True) == own

    def test_nothing_is_lowered_outside_a_lowered_run(
        self, tmp_path: Path, _registry_reset
    ) -> None:
        assert self._nice_of_child(tmp_path) == os.getpriority(os.PRIO_PROCESS, 0)

    @patch("simsentry.adapters.process_group.lower_autogroup")
    @patch("simsentry.adapters.process_group.subprocess.Popen")
    def test_the_session_autogroup_is_lowered_with_it(
        self, mock_popen: MagicMock, mock_autogroup: MagicMock, _registry_reset, _lowered
    ) -> None:
        mock_popen.return_value.pid = 4321
        popen_session_leader([sys.executable, "-c", "pass"])
        popen_session_leader([sys.executable, "-c", "pass"], world_process=True)
        mock_autogroup.assert_called_once_with(4321)

    @patch("simsentry.adapters.process_group.subprocess.Popen")
    def test_a_session_is_registered_before_its_autogroup_is_lowered(
        self, mock_popen: MagicMock, tmp_path: Path, _registry_reset, _lowered
    ) -> None:
        mock_popen.return_value.pid = 4321
        registry = tmp_path / "sessions.json"
        set_session_registry(registry)
        held_at_the_lowering: list[str] = []

        with patch(
            "simsentry.adapters.process_group.lower_autogroup",
            side_effect=lambda _pid: held_at_the_lowering.append(registry.read_text()),
        ):
            popen_session_leader([sys.executable, "-c", "pass"])

        assert "4321" in held_at_the_lowering[0]


class TestLowerAutogroup:
    """The session's autogroup nice goes above this process's own."""

    def _fake_proc(
        self, monkeypatch: pytest.MonkeyPatch, own_text: str | None, refusals: int = 0
    ) -> list[tuple[str, str]]:
        writes: list[tuple[str, str]] = []
        left = [refusals]

        def read_text(path: Path, *args, **kwargs) -> str:
            if own_text is None:
                raise FileNotFoundError(str(path))
            return own_text

        def write_text(path: Path, data: str, *args, **kwargs) -> int:
            writes.append((str(path), data))
            if left[0]:
                left[0] -= 1
                raise BlockingIOError()
            return len(data)

        monkeypatch.setattr(pg.Path, "read_text", read_text)
        monkeypatch.setattr(pg.Path, "write_text", write_text)
        monkeypatch.setattr(pg.time, "sleep", lambda _s: None)
        return writes

    def test_writes_its_own_plus_the_offset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        writes = self._fake_proc(monkeypatch, "/autogroup-7 nice 2\n")
        pg.lower_autogroup(99)
        assert writes == [("/proc/99/autogroup", str(2 + RUN_PROCESS_NICE))]

    def test_caps_at_nineteen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        writes = self._fake_proc(monkeypatch, "/autogroup-7 nice 15\n")
        pg.lower_autogroup(99)
        assert writes == [("/proc/99/autogroup", "19")]

    def test_retries_while_the_kernel_refuses_for_its_rate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        writes = self._fake_proc(monkeypatch, "/autogroup-7 nice 0\n", refusals=2)
        pg.lower_autogroup(99)
        assert len(writes) == 3

    def test_a_host_without_autogroups_is_left_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        writes = self._fake_proc(monkeypatch, None)
        pg.lower_autogroup(99)
        assert writes == []


class TestReadLogTail:
    """``read_log_tail`` returns the trailing lines of a child's log file."""

    def test_returns_last_n_lines(self, tmp_path) -> None:
        log = tmp_path / "child.log"
        log.write_text("\n".join(f"line {i}" for i in range(50)), encoding="utf-8")
        tail = read_log_tail(log, last_n=5)
        assert tail.splitlines() == [f"line {i}" for i in range(45, 50)]

    def test_missing_file_returns_empty(self, tmp_path) -> None:
        assert read_log_tail(tmp_path / "nope.log") == ""

    def test_empty_file_returns_empty(self, tmp_path) -> None:
        log = tmp_path / "child.log"
        log.write_text("", encoding="utf-8")
        assert read_log_tail(log) == ""

    def test_strips_terminal_color_codes(self, tmp_path) -> None:
        """gzserver --verbose colors its lines; an escape byte would break the JUnit XML."""
        log = tmp_path / "gzserver.log"
        log.write_text(
            "\x1b[1;31m[Err] [Master.cc:96] EXCEPTION: bind\n\x1b[0m\x1b[1;33m[Wrn] late\n\x1b[0m",
            encoding="utf-8",
        )
        tail = read_log_tail(log)
        assert "\x1b" not in tail
        assert tail.splitlines() == ["[Err] [Master.cc:96] EXCEPTION: bind", "[Wrn] late"]


class TestSubprocessEnvironment:
    """A subprocess gets a copy of the environment it is given, or of this process's."""

    def test_copies_the_given_environment(self) -> None:
        source = {"A": "1"}
        env = subprocess_environment(source)
        env["B"] = "2"
        assert source == {"A": "1"}
        assert env == {"A": "1", "B": "2"}

    def test_copies_this_process_when_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIMSENTRY_TEST_MARKER", "x")
        env = subprocess_environment(None)
        assert env["SIMSENTRY_TEST_MARKER"] == "x"
        env["SIMSENTRY_TEST_MARKER"] = "y"
        assert os.environ["SIMSENTRY_TEST_MARKER"] == "x"
