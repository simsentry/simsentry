# SPDX-License-Identifier: MIT
"""Tests for simsentry.adapters.clock: the streaming /clock monitor.

The parser is exercised against a log file written directly (no
subprocess); lifecycle tests patch the session-leader launcher.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters.clock import (
    CLOCK_LOG_NAME,
    ClockControlReader,
    ClockPublisherPresentError,
    SecondClock,
    SecondClockError,
    SimClockMonitor,
    check_no_clock_publisher,
)


def _clock_msg(sec: int, nanosec: int) -> str:
    return f"clock:\n  sec: {sec}\n  nanosec: {nanosec}\n---\n"


def _append(log: Path, *seconds: float) -> None:
    with open(log, "a", encoding="utf-8") as fh:
        for s in seconds:
            fh.write(_clock_msg(int(s), round((s - int(s)) * 1e9)))


class TestSecondClock:
    """A sample not above the one before it is another publisher's clock."""

    @staticmethod
    def _advice(domain: str) -> str:
        return (
            "It is a simulator left running by an earlier run that was killed or canceled, "
            "another SimSentry run or CI job on this ROS domain, or a node of your own launch. "
            "A run with two clocks has no navigation verdict. "
            "The list can include this run's own simulator, which stops when the run ends. "
            f"Stop the process that still publishes /clock on ROS domain {domain} after that, "
            "or give each run its own ROS_DOMAIN_ID, and rerun."
        )

    def test_a_leftover_that_stopped_before_the_runs_own_clock_started_is_a_second_clock(
        self, tmp_path: Path
    ) -> None:
        """A leftover clock ran to 105.45 s, then the run's own clock started at 2.78 s."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 97.0, 105.45, 2.78, 10.0, 18.0)
        with patch("simsentry.adapters.clock._read_publisher_nodes", return_value=[]):
            second_clock = monitor.second_clock()
        assert second_clock is not None
        assert (second_clock.before_s, second_clock.after_s) == pytest.approx((105.45, 2.78))
        assert monitor.latest_s() == 105.45

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_the_first_fall_is_a_second_clock_named_by_its_publishers(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        """Two clocks publishing at once arrive interleaved, and the first lower sample ends it."""
        mock_run.return_value = _completed(_info())
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(
            tmp_path, env={"ROS_DOMAIN_ID": "31", "PATH": "/bin"}, repeats_stamps=False
        )
        _append(log, 100.0, 2.0, 100.1, 2.1)

        assert monitor.second_clock() == SecondClock(
            topic="/clock", domain="31", before_s=100.0, after_s=2.0, publishers=["/gazebo"]
        )
        cmd = mock_run.call_args.args[0]
        assert cmd[:3] == ["ros2", "topic", "info"]
        assert "--no-daemon" in cmd
        assert cmd[-3:] == ["--spin-time", "5.0", "/clock"]
        assert mock_run.call_args.kwargs["env"] == {"ROS_DOMAIN_ID": "31", "PATH": "/bin"}

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_the_publishers_are_read_once(self, mock_run: MagicMock, tmp_path: Path) -> None:
        mock_run.return_value = _completed(_info())
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 100.0, 2.0, 100.1, 2.1)
        first = monitor.second_clock()
        assert monitor.second_clock() is first
        mock_run.assert_called_once()

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_counting_stops_at_the_second_clock(self, mock_run: MagicMock, tmp_path: Path) -> None:
        mock_run.return_value = _completed(_info())
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 100.0, 2.0, 100.1, 2.1, 7.0, 9.0)
        assert monitor.second_clock() is not None
        assert monitor.latest_s() == 100.0
        with patch("simsentry.adapters.clock.time.monotonic", return_value=1e9):
            assert monitor.stalled(1.0) is True

    def test_a_fall_of_any_size_counts(self, tmp_path: Path) -> None:
        """A clock 0.1 s below the run's clock is a second clock all the same."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 52.0, 51.9)
        with patch("simsentry.adapters.clock._read_publisher_nodes", return_value=[]):
            second_clock = monitor.second_clock()
        assert second_clock is not None
        assert (second_clock.before_s, second_clock.after_s) == (52.0, 51.9)

    def test_an_equal_stamp_is_a_second_clock_when_the_publisher_never_repeats_one(
        self, tmp_path: Path
    ) -> None:
        """Two Gazebo clocks started in the same second deliver the same stamps in lockstep."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 1.3, 1.4, 1.4, 1.5, 1.5)
        with patch("simsentry.adapters.clock._read_publisher_nodes", return_value=[]):
            second_clock = monitor.second_clock()
        assert second_clock is not None
        assert (second_clock.before_s, second_clock.after_s) == (1.4, 1.4)
        assert monitor.latest_s() == 1.4
        assert "the stamp 1.40 s arrived twice" in second_clock.describe("before Nav2 launch")

    def test_an_equal_stamp_is_neither_progress_nor_a_second_clock_when_the_publisher_repeats(
        self, tmp_path: Path
    ) -> None:
        """Isaac's clock graph publishes each stamp twice."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=True)
        _append(log, 5.0, 5.0, 5.0, 6.0, 6.0)
        assert monitor.second_clock() is None
        assert monitor.latest_s() == 6.0
        _append(log, 5.9)
        assert monitor.second_clock() is not None

    def test_a_forward_gap_counts_while_one_clock_publishes(self, tmp_path: Path) -> None:
        """A healthy run's echo can skip seconds of samples; that time still counts."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        _append(log, 10.0, 40.0)
        assert monitor.sim_elapsed_s() == 30.0
        assert monitor.second_clock() is None

    def test_the_check_raises_with_the_record_and_when(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, env={"ROS_DOMAIN_ID": "31"}, repeats_stamps=False)
        _append(log, 100.0, 100.1)
        monitor.raise_if_second_clock("during Nav2's bringup")
        _append(log, 2.1)
        with (
            patch(
                "simsentry.adapters.clock._read_publisher_nodes",
                return_value=["/gazebo", "/gazebo"],
            ),
            pytest.raises(SecondClockError) as excinfo,
        ):
            monitor.raise_if_second_clock("during Nav2's bringup")
        assert str(excinfo.value) == (
            "Another process published /clock on ROS domain 31 during Nav2's bringup: the clock "
            "went from 100.10 s back to 2.10 s. Nodes listed as publishing /clock: /gazebo, "
            f"/gazebo. {self._advice('31')}"
        )

    @pytest.mark.parametrize(
        ("publishers", "listed"),
        [
            ([], "No node is listed as publishing /clock any more."),
            (None, "The nodes publishing /clock could not be read."),
        ],
    )
    def test_the_text_says_when_no_publisher_was_read(
        self, publishers: list[str] | None, listed: str
    ) -> None:
        record = SecondClock(
            topic="/clock", domain="0", before_s=12.5, after_s=0.2, publishers=publishers
        )
        assert record.describe("before Nav2 launch") == (
            "Another process published /clock on ROS domain 0 before Nav2 launch: the clock "
            f"went from 12.50 s back to 0.20 s. {listed} {self._advice('0')}"
        )


def _completed(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


_LIST_CLEAN = """Published topics:
 * /parameter_events [rcl_interfaces/msg/ParameterEvent] 1 publisher
 * /rosout [rcl_interfaces/msg/Log] 1 publisher

Subscribed topics:
 * /clock [rosgraph_msgs/msg/Clock] 1 subscriber
"""

_LIST_CLOCK = """Published topics:
 * /clock [rosgraph_msgs/msg/Clock] 1 publisher
 * /env_1/clock [rosgraph_msgs/msg/Clock] 2 publishers
 * /rosout [rcl_interfaces/msg/Log] 2 publishers

Subscribed topics:
 * /clock [rosgraph_msgs/msg/Clock] 1 subscriber
"""


def _info(publisher_namespace: str = "/") -> str:
    """Return ``ros2 topic info -v /clock`` output with one publisher and one subscriber."""
    return f"""Type: rosgraph_msgs/msg/Clock

Publisher count: 1

Node name: gazebo
Node namespace: {publisher_namespace}
Topic type: rosgraph_msgs/msg/Clock
Endpoint type: PUBLISHER
GID: 01.0f.eb.7d

Subscription count: 1

Node name: amcl
Node namespace: /
Topic type: rosgraph_msgs/msg/Clock
Endpoint type: SUBSCRIPTION
"""


class TestCheckNoClockPublisher:
    """The launch refuses a ROS domain on which another process publishes a clock."""

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_a_domain_with_no_clock_publisher_passes(self, mock_run: MagicMock) -> None:
        """A /clock with only a subscriber, and the query's own topics, are not a publisher."""
        mock_run.return_value = _completed(_LIST_CLEAN)
        check_no_clock_publisher({"ROS_DOMAIN_ID": "3"})
        cmd = mock_run.call_args.args[0]
        assert cmd[:4] == ["ros2", "topic", "list", "-v"]
        # The daemon's cache still lists a publisher for seconds after it was killed.
        assert "--no-daemon" in cmd
        assert mock_run.call_args.kwargs["env"] == {"ROS_DOMAIN_ID": "3"}

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_both_queries_wait_one_announcement_period_and_more(self, mock_run: MagicMock) -> None:
        """A new participant that misses the prompt reply hears the next 3 s announcement."""
        mock_run.side_effect = [_completed(_LIST_CLOCK), _completed(_info()), _completed("")]
        with pytest.raises(ClockPublisherPresentError):
            check_no_clock_publisher({})
        listing, info, _ = [c.args[0] for c in mock_run.call_args_list]
        assert listing[-2:] == ["--spin-time", "5.0"]
        assert info[-3:] == ["--spin-time", "5.0", "/clock"]

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_a_clock_publisher_is_refused_by_topic_node_and_domain(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.side_effect = [_completed(_LIST_CLOCK), _completed(_info()), _completed("")]
        with pytest.raises(ClockPublisherPresentError) as excinfo:
            check_no_clock_publisher({"ROS_DOMAIN_ID": "4"})
        text = str(excinfo.value)
        assert "on ROS domain 4" in text
        assert "/clock from node /gazebo" in text
        assert "/env_1/clock" in text
        assert "amcl" not in text
        assert "left running by an earlier run that was killed or canceled" in text
        assert "Stop that process, or give each run its own ROS_DOMAIN_ID, and rerun." in text

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_the_domain_defaults_to_zero(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = [_completed(_LIST_CLOCK), _completed(""), _completed("")]
        with pytest.raises(ClockPublisherPresentError, match="on ROS domain 0: /clock; "):
            check_no_clock_publisher({})

    @patch("simsentry.adapters.clock.subprocess.run", side_effect=FileNotFoundError("ros2"))
    def test_a_missing_ros2_skips_the_check(self, _mock_run: MagicMock) -> None:
        check_no_clock_publisher({})

    @patch(
        "simsentry.adapters.clock.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="ros2", timeout=20),
    )
    def test_a_query_that_times_out_skips_the_check(self, _mock_run: MagicMock) -> None:
        check_no_clock_publisher({})

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_a_failed_query_skips_the_check(
        self, mock_run: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_run.return_value = _completed(_LIST_CLOCK, returncode=1)
        with caplog.at_level(logging.WARNING, logger="simsentry.adapters.clock"):
            check_no_clock_publisher({})
        assert "exited with code 1" in caplog.text

    @patch("simsentry.adapters.clock.subprocess.run")
    def test_a_namespaced_publisher_keeps_its_namespace(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = [
            _completed(_LIST_CLOCK),
            _completed(_info("/env_0")),
            _completed(""),
        ]
        with pytest.raises(ClockPublisherPresentError, match="node /env_0/gazebo"):
            check_no_clock_publisher({})


class TestParsing:
    """Incremental log parsing into elapsed sim time."""

    def test_none_before_any_sample(self, tmp_path: Path) -> None:
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.sim_elapsed_s() is None

    def test_none_on_empty_log(self, tmp_path: Path) -> None:
        (tmp_path / CLOCK_LOG_NAME).write_text("")
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.sim_elapsed_s() is None

    def test_elapsed_measured_from_first_sample(self, tmp_path: Path) -> None:
        """The origin is the first sample, not zero: a clock that starts
        at 100 s yields elapsed 0 there."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(100, 0))
        assert monitor.sim_elapsed_s() == 0.0

        with open(log, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(112, 500_000_000))
        assert monitor.sim_elapsed_s() == 12.5

    def test_incremental_reads_across_partial_lines(self, tmp_path: Path) -> None:
        """A message split mid-line between two reads parses once complete."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(5, 0))
        assert monitor.sim_elapsed_s() == 0.0

        full = _clock_msg(9, 0)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(full[:10])
        assert monitor.sim_elapsed_s() == 0.0  # incomplete, no new sample
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(full[10:])
        assert monitor.sim_elapsed_s() == 4.0

    def test_nanosec_without_sec_is_ignored(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        log.write_text("  nanosec: 500\n")
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.sim_elapsed_s() is None

    def test_latest_never_regresses(self, tmp_path: Path) -> None:
        """An out-of-order (older) sample cannot pull elapsed time back."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(10, 0) + _clock_msg(20, 0) + _clock_msg(15, 0))
        assert monitor.sim_elapsed_s() == 10.0

    def test_garbage_lines_are_skipped(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text("warning: something\n" + _clock_msg(3, 0) + "???\n" + _clock_msg(7, 0))
        assert monitor.sim_elapsed_s() == 4.0


class TestRebase:
    """Moving the elapsed-time origin to the latest sample."""

    def test_none_and_no_op_before_any_sample(self, tmp_path: Path) -> None:
        """Without a sample there is nothing to rebase to: the origin stays
        the first sample to arrive."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.rebase() is None
        log.write_text(_clock_msg(100, 0) + _clock_msg(104, 0))
        assert monitor.sim_elapsed_s() == 4.0

    def test_returns_elapsed_and_restarts_from_latest(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(100, 0) + _clock_msg(107, 500_000_000))
        assert monitor.rebase() == 7.5
        assert monitor.sim_elapsed_s() == 0.0
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(120, 0))
        assert monitor.sim_elapsed_s() == 12.5

    def test_drains_pending_samples_first(self, tmp_path: Path) -> None:
        """Samples already on disk but not yet read belong before the
        rebase, not after it."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(10, 0))
        assert monitor.sim_elapsed_s() == 0.0
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(40, 0))
        assert monitor.rebase() == 30.0
        assert monitor.sim_elapsed_s() == 0.0

    def test_repeated_rebase_returns_zero(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(10, 0) + _clock_msg(15, 0))
        assert monitor.rebase() == 5.0
        assert monitor.rebase() == 0.0

    def test_origin_is_the_absolute_clock_the_rebase_moved_to(self, tmp_path: Path) -> None:
        """The origin reads on the engine's clock and is exactly the sample the rebase used."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.origin_s() is None
        log.write_text(_clock_msg(10, 0) + _clock_msg(15, 250_000_000))
        assert monitor.rebase() == 5.25
        assert monitor.origin_s() == 15.25

    def test_origin_does_not_move_to_a_sample_that_arrived_after_the_rebase(
        self, tmp_path: Path
    ) -> None:
        """A later sample must not shift the anchor the drive is counted from."""
        log = tmp_path / CLOCK_LOG_NAME
        log.write_text(_clock_msg(10, 0))
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.rebase()
        with log.open("a", encoding="utf-8") as fh:
            fh.write(_clock_msg(12, 0))
        assert monitor.origin_s() == 10.0
        assert monitor.sim_elapsed_s() == 2.0

    def test_does_not_reset_stall_detection(self, tmp_path: Path) -> None:
        """A rebase is not clock progress: a frozen clock stays stalled."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(10, 0))
        monitor.sim_elapsed_s()
        monitor.rebase()
        assert monitor.stalled(0.0) is True


class TestStalled:
    """Stall detection off wall-clock progress timestamps."""

    def test_false_with_no_samples(self, tmp_path: Path) -> None:
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        assert monitor.stalled(0.0) is False

    def test_false_while_progressing(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(1, 0))
        monitor.sim_elapsed_s()
        assert monitor.stalled(1000.0) is False

    def test_true_when_clock_frozen(self, tmp_path: Path) -> None:
        """With a zero window, any drained sample is immediately stale."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(1, 0))
        monitor.sim_elapsed_s()
        assert monitor.stalled(0.0) is True

    def test_repeated_identical_samples_do_not_reset_stall(self, tmp_path: Path) -> None:
        """Re-publishing the same sim time is not progress."""
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        log.write_text(_clock_msg(4, 0))
        monitor.sim_elapsed_s()
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(4, 0))
        assert monitor.stalled(0.0) is True


class TestLifecycle:
    """Subprocess launch and teardown."""

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_start_spawns_topic_echo(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()

        cmd = mock_popen.call_args[0][0]
        assert cmd == ["ros2", "topic", "echo", "/clock", "rosgraph_msgs/msg/Clock"]
        assert (tmp_path / CLOCK_LOG_NAME).exists()

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_without_the_daemon_the_echo_makes_its_own_node(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        SimClockMonitor(tmp_path, repeats_stamps=False, use_daemon=False).start()

        assert mock_popen.call_args[0][0] == [
            "ros2",
            "topic",
            "echo",
            "/clock",
            "rosgraph_msgs/msg/Clock",
            "--no-daemon",
        ]

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_the_subscriber_runs_in_the_given_environment(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        mock_popen.return_value = proc

        monitor = SimClockMonitor(
            tmp_path, env={"ROS_DOMAIN_ID": "71", "PATH": "/bin"}, repeats_stamps=False
        )
        monitor.start()

        assert mock_popen.call_args.kwargs["env"] == {
            "ROS_DOMAIN_ID": "71",
            "PATH": "/bin",
            "PYTHONUNBUFFERED": "1",
        }

    @patch(
        "simsentry.adapters.clock.popen_session_leader",
        side_effect=FileNotFoundError("no ros2"),
    )
    def test_start_failure_is_inert(self, _mock_popen: MagicMock, tmp_path: Path) -> None:
        """A missing ros2 leaves the monitor inert: callers fall back to
        wall-clock semantics rather than erroring."""
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        assert monitor.sim_elapsed_s() is None
        assert monitor.stalled(0.0) is False
        monitor.stop()  # must not raise

    @patch("simsentry.adapters.clock.terminate_process_group")
    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_stop_terminates_group_and_is_idempotent(
        self, mock_popen: MagicMock, mock_term: MagicMock, tmp_path: Path
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None  # still running
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        monitor.stop()
        mock_term.assert_called_once()
        monitor.stop()
        mock_term.assert_called_once()  # no second termination

    @patch("simsentry.adapters.clock.release_exited_session_leader")
    @patch("simsentry.adapters.clock.terminate_process_group")
    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_stop_releases_exited_leader_from_registry(
        self,
        mock_popen: MagicMock,
        mock_term: MagicMock,
        mock_release: MagicMock,
        tmp_path: Path,
    ) -> None:
        """An echo that died mid-scenario is dropped from the session
        registry rather than group-terminated: a stale entry would make
        the pool-end sweep reap the dead group with a spurious warning."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = 0  # already exited
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        monitor.stop()

        mock_term.assert_not_called()
        mock_release.assert_called_once_with(proc)

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_reads_samples_written_while_running(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """End-to-end shape: start, samples appear in the log, elapsed
        tracks them; stop closes handles."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = 0  # already exited by stop time
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        with open(monitor.log_path, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(0, 0) + _clock_msg(30, 250_000_000))
        assert monitor.sim_elapsed_s() == 30.25
        monitor.stop()


class TestSimProgress:
    """The readings a wait on the simulator takes from the clock."""

    @staticmethod
    def _started(mock_popen: MagicMock, tmp_path: Path) -> tuple[SimClockMonitor, MagicMock]:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None
        mock_popen.return_value = proc
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        return monitor, proc

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_no_reading_before_the_first_sample(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        monitor, _proc = self._started(mock_popen, tmp_path)
        assert monitor.sim_now_s() is None
        assert monitor.stood_still_s() is None

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_reads_the_latest_sample_and_the_time_since_it_moved(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        monitor, _proc = self._started(mock_popen, tmp_path)
        _append(tmp_path / CLOCK_LOG_NAME, 3.5)
        assert monitor.sim_now_s() == pytest.approx(3.5)
        stood = monitor.stood_still_s()
        assert stood is not None and 0.0 <= stood < 1.0
        assert monitor.reader_name == "/clock"

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_no_reading_once_the_subscriber_exited(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        monitor, proc = self._started(mock_popen, tmp_path)
        _append(tmp_path / CLOCK_LOG_NAME, 3.5)
        assert monitor.sim_now_s() is not None
        proc.poll.return_value = 1
        assert monitor.sim_now_s() is None
        assert monitor.stood_still_s() is None

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_no_reading_after_a_second_clock(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        monitor, _proc = self._started(mock_popen, tmp_path)
        _append(tmp_path / CLOCK_LOG_NAME, 3.5, 2.0)
        assert monitor.sim_now_s() is None
        assert monitor.stood_still_s() is None

    def test_no_reading_from_a_monitor_that_never_started(self, tmp_path: Path) -> None:
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        (tmp_path / CLOCK_LOG_NAME).write_text(_clock_msg(1, 0))
        assert monitor.sim_now_s() is None
        assert monitor.stood_still_s() is None


class TestSubscriberDeath:
    """A subscriber that dies must be visible in the run log, not silent."""

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_stderr_shares_the_log_file(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """A subscriber that crashes at startup leaves its traceback in the
        clock log instead of vanishing into a discarded stream."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()

        assert mock_popen.call_args.kwargs["stderr"] is subprocess.STDOUT

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_dead_subscriber_with_no_samples_warns_once(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An exited subscriber that never produced a sample is reported
        with its exit code; repeated reads do not repeat the warning."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = 1
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        with open(monitor.log_path, "a", encoding="utf-8") as fh:
            fh.write("Traceback (most recent call last):\nAssertionError: boom\n")

        with caplog.at_level(logging.WARNING):
            assert monitor.sim_elapsed_s() is None
            assert monitor.sim_elapsed_s() is None

        warnings = [r for r in caplog.records if "subscriber exited" in r.getMessage()]
        assert len(warnings) == 1
        assert "(rc=1)" in warnings[0].getMessage()

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_dead_subscriber_after_samples_does_not_warn(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A subscriber that produced samples and then exited is the stall
        guard's case, not a startup death."""
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = 0
        mock_popen.return_value = proc

        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.start()
        with open(monitor.log_path, "a", encoding="utf-8") as fh:
            fh.write(_clock_msg(5, 0))

        with caplog.at_level(logging.WARNING):
            assert monitor.sim_elapsed_s() == 0.0

        assert not [r for r in caplog.records if "subscriber exited" in r.getMessage()]


class TestWallSimPairs:
    """The pairs that place a wall-stamped log line in simulation time."""

    def test_each_read_that_saw_the_clock_advance_adds_one_pair(self, tmp_path: Path) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, env={"ROS_DISTRO": "humble"}, repeats_stamps=False)
        _append(log, 10.0, 10.5)
        with patch("simsentry.adapters.clock.time.time", return_value=1000.0):
            monitor.latest_s()
            monitor.latest_s()
        _append(log, 11.0)
        with patch("simsentry.adapters.clock.time.time", return_value=1000.6):
            monitor.latest_s()
        assert monitor.wall_sim_pairs == [(1000.0, 10.5), (1000.6, 11.0)]

    def test_on_jazzy_each_clock_message_that_moved_is_paired_with_its_receive_time(
        self, tmp_path: Path
    ) -> None:
        log = tmp_path / CLOCK_LOG_NAME
        monitor = SimClockMonitor(tmp_path, env={"ROS_DISTRO": "jazzy"}, repeats_stamps=True)
        with open(log, "a", encoding="utf-8") as fh:
            for received_ns, sim_s in (
                (1000_000_000_000, 10),
                (1000_250_000_000, 10),
                (1000_500_000_000, 11),
            ):
                fh.write(
                    "publication_sequence_number: 3\n"
                    f"received_timestamp: {received_ns}\n"
                    "reception_sequence_number: null\n"
                    f"source_timestamp: {received_ns - 40000}\n---\n" + _clock_msg(sim_s, 0)
                )
        with patch("simsentry.adapters.clock.time.time", return_value=2000.0):
            monitor.latest_s()
        assert monitor.wall_sim_pairs == [(1000.0, 10.0), (1000.5, 11.0)]

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_on_jazzy_the_echo_prints_each_messages_info(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        SimClockMonitor(tmp_path, env={"ROS_DISTRO": "jazzy"}, repeats_stamps=False).start()
        assert mock_popen.call_args.args[0][-1] == "--include-message-info"

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_on_humble_the_echo_gets_no_info_flag(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        SimClockMonitor(tmp_path, env={"ROS_DISTRO": "humble"}, repeats_stamps=False).start()
        assert "--include-message-info" not in mock_popen.call_args.args[0]

    def test_no_sample_leaves_no_pair(self, tmp_path: Path) -> None:
        monitor = SimClockMonitor(tmp_path, repeats_stamps=False)
        monitor.latest_s()
        assert monitor.wall_sim_pairs == []

    def test_the_subscriber_is_none_before_start(self, tmp_path: Path) -> None:
        assert SimClockMonitor(tmp_path, repeats_stamps=False).subscriber is None


class TestClockControlReader:
    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_it_starts_one_echo_of_the_clock_in_the_given_environment(
        self, mock_popen: MagicMock
    ) -> None:
        ClockControlReader({"ROS_DOMAIN_ID": "85"})
        (cmd,), kwargs = mock_popen.call_args
        assert cmd == ["ros2", "topic", "echo", "--once", "/clock", "rosgraph_msgs/msg/Clock"]
        assert kwargs["env"] == {"ROS_DOMAIN_ID": "85"}

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_without_the_daemon_the_echo_gets_a_node_of_its_own(
        self, mock_popen: MagicMock
    ) -> None:
        ClockControlReader({}, use_daemon=False)
        assert mock_popen.call_args.args[0][-1] == "--no-daemon"

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_it_has_heard_once_the_echo_printed_its_message_and_exited(
        self, mock_popen: MagicMock
    ) -> None:
        proc = mock_popen.return_value
        proc.poll.return_value = None
        reader = ClockControlReader({})
        assert not reader.heard()
        assert reader.exit_text() is None
        proc.poll.return_value = 0
        assert reader.heard()
        assert reader.exit_text() is None

    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_an_echo_that_exits_with_an_error_has_not_heard_and_names_its_exit(
        self, mock_popen: MagicMock
    ) -> None:
        proc = mock_popen.return_value
        proc.poll.return_value = 1
        proc.communicate.return_value = ("", "RuntimeError: rcl init failed\n")
        reader = ClockControlReader({})
        assert not reader.heard()
        assert reader.exit_text() == (
            'the /clock subscriber exited with code 1 after printing "RuntimeError: rcl init failed"'
        )

    @patch("simsentry.adapters.clock.popen_session_leader", side_effect=FileNotFoundError("ros2"))
    def test_an_echo_that_cannot_start_has_not_heard_and_says_so(
        self, _mock_popen: MagicMock
    ) -> None:
        reader = ClockControlReader({})
        assert not reader.heard()
        assert reader.exit_text() == "the /clock subscriber could not start: ros2"
        reader.stop()

    @patch("simsentry.adapters.clock.release_exited_session_leader")
    @patch("simsentry.adapters.clock.kill_process_group")
    @patch("simsentry.adapters.clock.popen_session_leader")
    def test_stop_kills_a_running_echo_and_releases_one_that_exited(
        self, mock_popen: MagicMock, mock_kill: MagicMock, mock_release: MagicMock
    ) -> None:
        proc = mock_popen.return_value
        proc.poll.return_value = None
        ClockControlReader({}).stop()
        mock_kill.assert_called_once_with(proc, name="second /clock subscriber")
        mock_release.assert_not_called()
        proc.poll.return_value = 0
        ClockControlReader({}).stop()
        mock_kill.assert_called_once()
        mock_release.assert_called_once_with(proc)
