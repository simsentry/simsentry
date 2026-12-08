# SPDX-License-Identifier: MIT
"""Streaming sim-clock monitor: subprocess-only ``/clock`` sampling.

The scenario's navigation budget is enforced in **simulation time**: on a
host whose real-time factor is well below 1, a wall-clock deadline starves
the robot of the sim-seconds the seed's ``max_runtime_s`` intends. Sampling
``/clock`` with a per-poll ``ros2 topic echo --once`` subprocess would cost
more than the poll interval on exactly the slow hosts that need it, so the
monitor streams one long-lived ``ros2 topic echo /clock`` subprocess to a
log file and parses the file incrementally. A deadline predicate can read
the elapsed sim time at polling frequency for the cost of a file read.

Before an engine launches, :func:`check_no_clock_publisher` refuses a ROS
domain on which another process already publishes a clock. A second clock
that the check missed, or that starts after it, shows in the monitor's samples.
"""

from __future__ import annotations

import logging
import re
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.process_group import (
    kill_process_group,
    popen_session_leader,
    release_exited_session_leader,
    run_command,
    subprocess_environment,
    terminate_process_group,
    topic_reader_exit_text,
)
from simsentry.adapters.ros2_graph import DISCOVERY_SPIN_S, GRAPH_QUERY_TIMEOUT_S, NO_DAEMON_FLAG
from simsentry.adapters.sim_wait import CONTROL_TOPIC

logger = logging.getLogger(__name__)

CLOCK_LOG_NAME: str = "clock.log"

_CLOCK_TOPIC: str = "/clock"
_CLOCK_TYPE: str = "rosgraph_msgs/msg/Clock"

_RE_SEC = re.compile(r"^\s*sec:\s*(-?\d+)\s*$")
_RE_NANOSEC = re.compile(r"^\s*nanosec:\s*(\d+)\s*$")

ECHO_MESSAGE_INFO_FLAG: str = "--include-message-info"
# Jazzy's ros2 topic echo prints each message's receive time under this flag.
# Humble's echo has no such flag and exits on it.
_MESSAGE_INFO_DISTROS: frozenset[str] = frozenset({"jazzy"})
_RE_RECEIVED_TIMESTAMP = re.compile(r"^received_timestamp:\s*(\d+)\s*$", re.MULTILINE)

_PUBLISHED_TOPIC_RE = re.compile(r"^\s*\*\s+(\S+)\s+\[([^\]]+)\]\s+\d+\s+publishers?\s*$")
_NODE_NAME_RE = re.compile(r"^Node name:\s*(\S+)\s*$")
_NODE_NAMESPACE_RE = re.compile(r"^Node namespace:\s*(\S+)\s*$")
_ENDPOINT_TYPE_RE = re.compile(r"^Endpoint type:\s*(\S+)\s*$")


def echo_reports_receive_times(env: Mapping[str, str]) -> bool:
    """Return whether ``ros2 topic echo`` in *env* can print each message's receive time.

    Args:
        env: The environment the echo runs in.

    Returns:
        Whether its ROS 2 distribution's echo takes :data:`ECHO_MESSAGE_INFO_FLAG`.
    """
    return env.get("ROS_DISTRO") in _MESSAGE_INFO_DISTROS


def received_timestamp_s(document: str) -> float | None:
    """Return the receive time ``ros2 topic echo`` printed for one message, or ``None``.

    Args:
        document: The echo's text for one message, its message info included.

    Returns:
        The wall-clock epoch seconds the subscriber received the message
        at, or ``None`` when the text holds no receive time.
    """
    match = _RE_RECEIVED_TIMESTAMP.search(document)
    return None if match is None else int(match.group(1)) / 1e9


class ClockPublisherPresentError(RuntimeError):
    """Another process already publishes a clock on this run's ROS domain."""


class SecondClockError(RuntimeError):
    """Another process published this run's clock topic after the run started."""


class SecondClock(BaseModel):
    """A second clock publisher the monitor saw on the run's ROS domain.

    Attributes:
        topic: The clock topic the monitor streams.
        domain: The run's ROS domain.
        before_s: The latest sample before the second clock showed, in sim
            seconds.
        after_s: The first sample that was not above it, in sim seconds.
        publishers: The nodes listed as publishing the topic when the second
            clock was read, or ``None`` when the graph query did not answer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    topic: str
    domain: str
    before_s: float
    after_s: float
    publishers: list[str] | None = None

    def describe(self, when: str) -> str:
        """Return sentences naming the two samples, the publishers, the consequence and what to do.

        Args:
            when: When the second clock was read, e.g. ``"before Nav2 launch"``.
        """
        if self.publishers is None:
            listed = f"The nodes publishing {self.topic} could not be read."
        elif not self.publishers:
            listed = f"No node is listed as publishing {self.topic} any more."
        else:
            listed = f"Nodes listed as publishing {self.topic}: {', '.join(self.publishers)}."
        if self.after_s == self.before_s:
            stamps = f"the stamp {self.before_s:.2f} s arrived twice"
        else:
            stamps = f"the clock went from {self.before_s:.2f} s back to {self.after_s:.2f} s"
        return (
            f"Another process published {self.topic} on ROS domain {self.domain} {when}: "
            f"{stamps}. {listed} "
            "It is a simulator left running by an earlier run that was killed or canceled, "
            "another SimSentry run or CI job on this ROS domain, or a node of your own launch. "
            "A run with two clocks has no navigation verdict. "
            "The list can include this run's own simulator, which stops when the run ends. "
            f"Stop the process that still publishes {self.topic} on ROS domain {self.domain} "
            "after that, or give each run its own ROS_DOMAIN_ID, and rerun."
        )


def check_no_clock_publisher(env: Mapping[str, str] | None = None) -> None:
    """Raise when a clock topic on this ROS domain already has a publisher.

    A simulator left running by an earlier run keeps publishing its clock,
    and a run started beside it would read that clock as its own. The check
    asks the ROS 2 graph without the ``ros2`` daemon, whose cache still lists
    a publisher for seconds after it was killed. A ``ros2`` CLI that is
    missing, fails or times out skips the check.

    Args:
        env: The environment the ``ros2`` CLI runs in, which sets the ROS
            domain. ``None`` uses this process's environment.

    Raises:
        ClockPublisherPresentError: If any topic of the clock message type
            has a publisher. The message names each topic, its publishing
            nodes and the domain.
    """
    run_env = subprocess_environment(env)
    listing = _run_graph_query(
        ["ros2", "topic", "list", "-v", NO_DAEMON_FLAG, "--spin-time", str(DISCOVERY_SPIN_S)],
        run_env,
    )
    if listing is None:
        return
    topics = _published_clock_topics(listing)
    if not topics:
        return
    described = []
    for topic in topics:
        nodes = _read_publisher_nodes(topic, run_env) or []
        described.append(f"{topic} from node {', '.join(nodes)}" if nodes else topic)
    domain = run_env.get("ROS_DOMAIN_ID") or "0"
    raise ClockPublisherPresentError(
        f"Another process already publishes a clock on ROS domain {domain}: "
        f"{'; '.join(described)}. It is a simulator left running by an earlier run that "
        "was killed or canceled, or another SimSentry run or CI job on this ROS domain, "
        "and its clock would set this run's sim-time budget. Stop that process, or give "
        "each run its own ROS_DOMAIN_ID, and rerun."
    )


def _read_publisher_nodes(topic: str, env: dict[str, str]) -> list[str] | None:
    """Return the nodes publishing *topic*, or ``None`` when the graph query did not answer."""
    info = _run_graph_query(
        [
            "ros2",
            "topic",
            "info",
            "-v",
            NO_DAEMON_FLAG,
            "--spin-time",
            str(DISCOVERY_SPIN_S),
            topic,
        ],
        env,
    )
    return None if info is None else _publisher_nodes(info)


def _run_graph_query(cmd: list[str], env: dict[str, str]) -> str | None:
    """Return the output of a ``ros2`` graph query, or ``None`` when it did not answer."""
    try:
        done = subprocess.run(
            run_command(cmd, env),
            capture_output=True,
            text=True,
            timeout=GRAPH_QUERY_TIMEOUT_S,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Could not check for a clock publisher (%s): %s", " ".join(cmd[:3]), exc)
        return None
    if done.returncode != 0:
        logger.warning(
            "Could not check for a clock publisher: %s exited with code %d",
            " ".join(cmd[:3]),
            done.returncode,
        )
        return None
    return done.stdout


def _published_clock_topics(listing: str) -> list[str]:
    """Return the clock topics a ``ros2 topic list -v`` output lists as published."""
    topics = []
    in_published = False
    for line in listing.splitlines():
        if line.startswith("Published topics:"):
            in_published = True
            continue
        if line.startswith("Subscribed topics:"):
            in_published = False
            continue
        match = _PUBLISHED_TOPIC_RE.match(line)
        if in_published and match and match.group(2) == _CLOCK_TYPE:
            topics.append(match.group(1))
    return topics


def _publisher_nodes(info: str) -> list[str]:
    """Return the full names of the publishing nodes a ``ros2 topic info -v`` output lists."""
    nodes = []
    name: str | None = None
    namespace: str | None = None
    for line in info.splitlines():
        if match := _NODE_NAME_RE.match(line):
            name, namespace = match.group(1), None
        elif match := _NODE_NAMESPACE_RE.match(line):
            namespace = match.group(1)
        elif (match := _ENDPOINT_TYPE_RE.match(line)) and name is not None:
            if match.group(1) == "PUBLISHER":
                prefix = "" if namespace in (None, "/") else namespace.rstrip("/")
                nodes.append(f"{prefix}/{name}")
            name = None
    return nodes


class ClockControlReader:
    """One ``ros2 topic echo --once`` of the clock, started with the object to show whether a new reader receives messages.

    Args:
        env: The environment the echo runs in, which sets the ROS domain.
            ``None`` inherits this process's.
        use_daemon: Whether the echo may start the ros2 daemon and query it.
    """

    def __init__(self, env: Mapping[str, str] | None = None, *, use_daemon: bool = True) -> None:
        cmd = ["ros2", "topic", "echo", "--once", CONTROL_TOPIC, _CLOCK_TYPE]
        if not use_daemon:
            cmd.append(NO_DAEMON_FLAG)
        self._proc: subprocess.Popen | None = None
        self._start_error: str | None = None
        try:
            # The echo prints one clock message and exits, so its pipes never fill.
            self._proc = popen_session_leader(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=subprocess_environment(env),
            )
        except OSError as exc:
            self._start_error = f"the {CONTROL_TOPIC} subscriber could not start: {exc}"

    def heard(self) -> bool:
        """Return whether the echo has printed its message and exited."""
        return self._proc is not None and self._proc.poll() == 0

    def exit_text(self) -> str | None:
        """Return how the echo ended without a message, or ``None`` while it runs or once it has one."""
        if self._proc is None:
            return self._start_error
        returncode = self._proc.poll()
        if returncode is None or returncode == 0:
            return None
        stdout, stderr = self._proc.communicate()
        return topic_reader_exit_text(CONTROL_TOPIC, returncode, stderr, stdout)

    def stop(self) -> None:
        """End the echo if it still runs."""
        if self._proc is None:
            return
        if self._proc.poll() is None:
            kill_process_group(self._proc, name="second /clock subscriber")
        else:
            release_exited_session_leader(self._proc)


class SimClockMonitor:
    """Stream ``/clock`` to a file and serve elapsed-sim-time reads from it.

    Elapsed time is measured from the first sample observed after
    :meth:`start` until :meth:`rebase` moves that origin to the latest
    sample, so a budget can mean "sim-seconds since the rebase" regardless
    of where the engine's clock started or how much sim time passed before
    it.

    Only a sample above the latest one counts as progress. One publisher's
    samples never arrive out of order, so a sample below the one before it
    is another publisher's clock, and so is an equal one from a publisher
    that never repeats a stamp. The first such sample is a second clock:
    :meth:`second_clock` reports it and the monitor stops counting.

    Every failure mode is non-fatal by design: a missing ``ros2``, a world
    that never publishes ``/clock``, or a crashed echo subprocess all leave
    :meth:`sim_elapsed_s` returning ``None`` (or a frozen value), and the
    caller's deadline falls back to wall-clock semantics.
    """

    reader_name: str = "/clock"

    def __init__(
        self,
        work_dir: Path,
        topic: str = _CLOCK_TOPIC,
        env: Mapping[str, str] | None = None,
        *,
        repeats_stamps: bool,
        use_daemon: bool = True,
    ) -> None:
        """Set up a monitor for *topic* under *work_dir*.

        Args:
            work_dir: The directory the clock log is written to.
            topic: The clock topic to stream.
            env: The environment the subscriber and the graph queries run
                in, which sets the ROS domain. ``None`` uses this process's.
            repeats_stamps: Whether the engine's own publisher can deliver
                the same stamp twice. When it cannot, an equal stamp is a
                second clock.
            use_daemon: Whether the subscriber may start the ros2
                daemon. ``False`` gives it a node of its own.
        """
        self._topic = topic
        self._use_daemon = use_daemon
        self._env = subprocess_environment(env)
        self._domain = self._env.get("ROS_DOMAIN_ID") or "0"
        self._log_path = Path(work_dir) / CLOCK_LOG_NAME
        self._proc: subprocess.Popen | None = None
        self._log_fh = None
        self._read_fh = None
        self._partial_line = ""
        self._receive_times = echo_reports_receive_times(self._env)
        self._pending_received_s: float | None = None
        self._pending_sec: int | None = None
        self._first_s: float | None = None
        self._latest_s: float | None = None
        self._last_progress_monotonic: float | None = None
        self._repeats_stamps = repeats_stamps
        self._witness: tuple[float, float] | None = None
        self._second_clock: SecondClock | None = None
        self._subscriber_exit_warned = False
        self._wall_sim_pairs: list[tuple[float, float]] = []

    @property
    def log_path(self) -> Path:
        """Absolute path of the recorded clock log."""
        return self._log_path

    def start(self) -> None:
        """Open the log file and spawn the streaming subscriber.

        Non-fatal: a launch failure logs a warning and leaves the monitor
        inert (``sim_elapsed_s`` stays ``None``).
        """
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self._log_path, "w", encoding="utf-8")
        except OSError as exc:
            logger.warning(
                "Sim-clock monitor: could not open %s (%s): deadline stays wall-clock",
                self._log_path,
                exc,
            )
            self._log_fh = None
            return

        env = dict(self._env)
        # Line-buffered so samples are readable at polling frequency.
        env["PYTHONUNBUFFERED"] = "1"

        cmd = ["ros2", "topic", "echo", self._topic, _CLOCK_TYPE]
        if self._receive_times:
            cmd.append(ECHO_MESSAGE_INFO_FLAG)
        if not self._use_daemon:
            cmd.append(NO_DAEMON_FLAG)
        try:
            # Session leader, like the other per-scenario subscribers, so a
            # SIGKILL'd worker's monitor is reaped by the pool sweep instead
            # of leaking as a reparented subscriber. Stderr shares the log
            # file so a subscriber that dies at startup leaves its traceback
            # on disk; error text never matches the sample regexes.
            self._proc = popen_session_leader(
                cmd,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except (FileNotFoundError, OSError) as exc:
            logger.warning(
                "Sim-clock monitor: could not launch ros2 topic echo (%s): "
                "deadline stays wall-clock",
                exc,
            )
            self._log_fh.close()
            self._log_fh = None
            self._proc = None
            return

        logger.info(
            "Sim-clock monitor started (PID %d, topic=%s, log=%s)",
            self._proc.pid,
            self._topic,
            self._log_path,
        )

    def sim_elapsed_s(self) -> float | None:
        """Return sim-seconds elapsed since the origin sample.

        ``None`` until the first complete sample has been read (including
        forever, when ``/clock`` is never published or the monitor failed
        to start).
        """
        self._drain()
        if self._first_s is None or self._latest_s is None:
            return None
        return self._latest_s - self._first_s

    def origin_s(self) -> float | None:
        """Return the elapsed-time origin in absolute sim seconds.

        Deliberately not drained, so a caller reading it straight after
        :meth:`rebase` gets exactly the sample the rebase moved the origin
        to, not a later one that arrived in between. ``None`` until the
        first complete sample has been read.
        """
        return self._first_s

    def latest_s(self) -> float | None:
        """Return the latest observed sample in absolute sim seconds.

        ``None`` until the first complete sample has been read.
        """
        self._drain()
        return self._latest_s

    def rebase(self) -> float | None:
        """Move the elapsed-time origin to the latest observed sample.

        Returns:
            The sim-seconds elapsed before the rebase, or ``None`` when no
            sample has been observed yet (the origin then stays the first
            sample to arrive).
        """
        self._drain()
        if self._first_s is None or self._latest_s is None:
            return None
        elapsed = self._latest_s - self._first_s
        self._first_s = self._latest_s
        return elapsed

    def stalled(self, window_s: float) -> bool:
        """Return whether the sim clock stopped advancing for *window_s*.

        Measured in wall-clock seconds since the last sample whose sim time
        advanced. ``False`` while no sample has been seen at all. The
        no-``/clock`` case is the caller's wall-clock fallback, not a stall.
        A paused simulator therefore reads as stalled, deliberately: the
        scenario cannot finish and an early timeout verdict is the honest
        outcome.
        """
        self._drain()
        if self._last_progress_monotonic is None:
            return False
        return (time.monotonic() - self._last_progress_monotonic) >= window_s

    def sim_now_s(self) -> float | None:
        """Return the latest clock sample, or ``None`` while the samples cannot tell the simulator's progress."""
        self._drain()
        return self._latest_s if self._tells_progress() else None

    def stood_still_s(self) -> float | None:
        """Return the wall seconds since the clock last advanced, or ``None`` while the samples cannot tell."""
        self._drain()
        if not self._tells_progress() or self._last_progress_monotonic is None:
            return None
        return time.monotonic() - self._last_progress_monotonic

    def _tells_progress(self) -> bool:
        # A subscriber that exited and a monitor that stopped counting at a second clock both
        # hold a clock that stands still while the simulator runs.
        return (
            self._last_progress_monotonic is not None
            and self._witness is None
            and self._proc is not None
            and self._proc.poll() is None
        )

    @property
    def wall_sim_pairs(self) -> list[tuple[float, float]]:
        """``(wall epoch seconds, sim seconds)`` each time the clock moved, oldest first.

        The wall time is the subscriber's receive time of each clock message
        when the echo prints receive times, else the time of each read that
        saw the clock move.
        """
        return list(self._wall_sim_pairs)

    @property
    def subscriber(self) -> subprocess.Popen | None:
        """The ``ros2 topic echo`` process streaming the clock, or ``None`` when it is not running."""
        return self._proc

    def second_clock(self) -> SecondClock | None:
        """Return the second clock the samples showed, or ``None`` while there is one clock.

        The publishing nodes are read from the graph once, when the second
        clock is first returned.
        """
        self._drain()
        if self._witness is None:
            return None
        if self._second_clock is None:
            before_s, after_s = self._witness
            self._second_clock = SecondClock(
                topic=self._topic,
                domain=self._domain,
                before_s=before_s,
                after_s=after_s,
                publishers=_read_publisher_nodes(self._topic, self._env),
            )
        return self._second_clock

    def raise_if_second_clock(self, when: str) -> None:
        """Raise :class:`SecondClockError` once the samples showed a second clock.

        Args:
            when: When the check runs, e.g. ``"during Nav2's bringup"``.
        """
        second_clock = self.second_clock()
        if second_clock is not None:
            raise SecondClockError(second_clock.describe(when))

    def stop(self) -> None:
        """Terminate the subscriber and close file handles. Idempotent."""
        if self._proc is not None:
            if self._proc.poll() is None:
                terminate_process_group(self._proc, name="sim-clock monitor", kill_timeout=2.0)
            else:
                # A self-exited echo must still leave the session registry,
                # or the pool-end sweep spuriously reaps its dead group.
                release_exited_session_leader(self._proc)
        self._proc = None
        for attr in ("_log_fh", "_read_fh"):
            fh = getattr(self, attr)
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                setattr(self, attr, None)

    def _drain(self) -> None:
        """Parse new log content, then surface a subscriber that died silently."""
        before_s = self._latest_s
        self._parse_new_content()
        if not self._receive_times and self._latest_s is not None and self._latest_s != before_s:
            self._wall_sim_pairs.append((time.time(), self._latest_s))
        self._warn_if_subscriber_died()

    def _parse_new_content(self) -> None:
        """Parse any log content written since the previous drain."""
        if self._read_fh is None:
            if not self._log_path.is_file():
                return
            try:
                self._read_fh = open(self._log_path, "r", encoding="utf-8", errors="replace")
            except OSError:
                return
        try:
            chunk = self._read_fh.read()
        except (OSError, ValueError):
            return
        if not chunk:
            return
        buffer = self._partial_line + chunk
        lines = buffer.split("\n")
        # The final element is an incomplete line (or "" after a newline).
        self._partial_line = lines.pop()
        for line in lines:
            received_m = _RE_RECEIVED_TIMESTAMP.match(line)
            if received_m:
                self._pending_received_s = int(received_m.group(1)) / 1e9
                continue
            sec_m = _RE_SEC.match(line)
            if sec_m:
                self._pending_sec = int(sec_m.group(1))
                continue
            nano_m = _RE_NANOSEC.match(line)
            if nano_m and self._pending_sec is not None:
                before_s = self._latest_s
                self._take_sample(self._pending_sec + int(nano_m.group(1)) / 1e9)
                if (
                    self._pending_received_s is not None
                    and self._latest_s is not None
                    and self._latest_s != before_s
                ):
                    self._wall_sim_pairs.append((self._pending_received_s, self._latest_s))
                self._pending_sec = None
                self._pending_received_s = None

    def _take_sample(self, sample_s: float) -> None:
        """Count *sample_s* as progress, or record it as a second clock."""
        if self._witness is not None:
            return
        if self._first_s is None or self._latest_s is None:
            self._first_s = self._latest_s = sample_s
            self._last_progress_monotonic = time.monotonic()
            return
        if sample_s > self._latest_s:
            self._latest_s = sample_s
            self._last_progress_monotonic = time.monotonic()
        elif sample_s < self._latest_s or not self._repeats_stamps:
            self._witness = (self._latest_s, sample_s)

    def _warn_if_subscriber_died(self) -> None:
        """Warn once when the subscriber exited before producing a sample."""
        if self._subscriber_exit_warned or self._proc is None or self._first_s is not None:
            return
        rc = self._proc.poll()
        if rc is None:
            return
        self._subscriber_exit_warned = True
        logger.warning(
            "Sim-clock monitor subscriber exited (rc=%s) with no samples; "
            "deadline stays wall-clock (see %s)",
            rc,
            self._log_path,
        )
