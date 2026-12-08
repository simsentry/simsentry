# SPDX-License-Identifier: MIT
"""Tests for the watch of the processes a run owns during the drive."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

from simsentry.owned_processes import OwnedExit, OwnedProcess, OwnedProcessWatch


def _proc(pid: int, returncode: int | None = None) -> MagicMock:
    proc = MagicMock(spec=subprocess.Popen)
    proc.pid = pid
    proc.poll.return_value = returncode
    return proc


class TestOwnedProcessWatch:
    def test_nothing_is_returned_while_every_process_runs(self) -> None:
        watch = OwnedProcessWatch(
            [OwnedProcess("the scan merger", _proc(11), "ends_drive", "Nav2 reads its /scan.")],
            lambda: 50.0,
            40.0,
        )
        assert watch.poll() is None
        assert watch.exits == []

    def test_an_exit_that_ends_the_drive_is_returned_with_when_it_was_seen(self) -> None:
        merger = _proc(11)
        watch = OwnedProcessWatch(
            [OwnedProcess("the scan merger", merger, "ends_drive", "Nav2 reads its /scan.")],
            lambda: 52.25,
            40.0,
        )
        watch.poll()
        merger.poll.return_value = -9

        seen = watch.poll()

        assert seen == OwnedExit(
            name="the scan merger",
            pid=11,
            status="signal SIGKILL",
            role="ends_drive",
            consequence="Nav2 reads its /scan.",
            seen_sim_s=52.25,
            after_dispatch_s=12.25,
        )
        assert seen.describe() == (
            "the scan merger (PID 11) exited with signal SIGKILL, seen 12.2 s after goal "
            "dispatch. Nav2 reads its /scan."
        )

    def test_a_named_exit_is_kept_and_not_returned(self) -> None:
        watch = OwnedProcessWatch(
            [
                OwnedProcess("robot_state_publisher", _proc(7, 1), "named", "It is named."),
                OwnedProcess("the scan merger", _proc(11), "ends_drive", "Nav2 reads its /scan."),
            ],
            lambda: None,
            None,
        )
        assert watch.poll() is None
        assert [(e.name, e.status, e.after_dispatch_s) for e in watch.exits] == [
            ("robot_state_publisher", "code 1", None)
        ]

    def test_an_exit_is_recorded_once(self) -> None:
        clock = iter([50.0, 60.0])
        watch = OwnedProcessWatch(
            [OwnedProcess("the scan merger", _proc(11, 0), "ends_drive", "Nav2 reads its /scan.")],
            lambda: next(clock),
            40.0,
        )
        first = watch.poll()
        assert watch.poll() == first
        assert len(watch.exits) == 1
