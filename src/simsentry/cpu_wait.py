# SPDX-License-Identifier: MIT
"""How long the threads a run started at a lower priority than its own waited for a CPU, and whether the host left it short of CPU."""

from __future__ import annotations

import heapq
import logging
import os
import threading
import time
from collections import Counter, deque
from pathlib import Path

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

PROC_PATH: Path = Path("/proc")

HOST_CPU_SHORT_STATUS: str = "host_cpu_short"

WAIT_LINE_S: float = 0.5
WINDOW_S: float = 60.0
SHORT_SECONDS: int = 8

# About twice the largest share read on hosts with no sign of outside load (1.53 %).
CONTACT_GAP_WAITING_SHARE: float = 0.03

SAME_PRIORITY_WAIT_LINE_S: float = 0.05
_SAME_PRIORITY_WAITS_A_READ: int = 3
_SAME_PRIORITY_WAITS_KEPT: int = 120

_READ_PERIOD_S: float = 1.0


class ContactGapWait(BaseModel):
    """A gap in a contact sensor's messages in a drive whose container waited for its CPUs.

    Attributes:
        bumper: The bumper whose contact sensor sent no message.
        from_stamp_s: The last message before the gap, in simulator-clock seconds.
        to_stamp_s: The first message after it.
        steps: Physics steps between the two.
        kept_steps: How many physics steps the contact sensor keeps.
        all_waiting_share: The share of the drive in which every task of the
            run's container that could run waited for a CPU.
    """

    model_config = ConfigDict(extra="forbid")

    bumper: str
    from_stamp_s: float
    to_stamp_s: float
    steps: int
    kept_steps: int
    all_waiting_share: float


class ThreadWait(BaseModel):
    """How long one thread the run started at its own nice value waited for a CPU between two reads.

    Attributes:
        wall_s: The later read's time, in wall-clock epoch seconds.
        since_s: Seconds between the two reads.
        process: The thread's process.
        tid: The thread's id.
        waited_s: How long it was ready to run and waited for a CPU.
    """

    model_config = ConfigDict(extra="forbid")

    wall_s: float
    since_s: float
    process: str
    tid: int
    waited_s: float


class CpuWaitRead(BaseModel):
    """What one run read of the waits for a CPU of the threads it started at a lower priority than its own.

    Attributes:
        waited_seconds: Seconds of the run in which one of those threads waited
            :data:`WAIT_LINE_S` or more for a CPU.
        busiest_window_seconds: The most such seconds within any
            :data:`WINDOW_S` of the run.
        longest_wait_s: The longest wait of one thread between two reads,
            which are about a second apart.
        process: The process whose thread waited longest in the most of
            those seconds, or ``None`` when there was no such second.
        same_priority_waits: The longest waits of the threads the run started
            at its own nice value, the simulator's among them: up to
            :data:`_SAME_PRIORITY_WAITS_A_READ` threads a read that waited
            :data:`SAME_PRIORITY_WAIT_LINE_S` or more of each second, the
            :data:`_SAME_PRIORITY_WAITS_KEPT` longest of the run, in time order.
        contact_gap: The gap in a contact sensor's messages that makes the run count as
            short of CPU, or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    waited_seconds: int
    busiest_window_seconds: int
    longest_wait_s: float
    process: str | None = None
    same_priority_waits: list[ThreadWait] = []
    contact_gap: ContactGapWait | None = None


class ShortRun(BaseModel):
    """One run that ran short of CPU and ran again.

    Attributes:
        seed_id: The scenario.
        rep: Which rep of it, or ``None`` on a suite without reps.
        waited_seconds: The run's :attr:`CpuWaitRead.busiest_window_seconds`.
        max_concurrent_runs: The most runs that ran at once during it, itself
            included. At 1 it ran once more after the suite's other runs.
        workers: How many workers the suite went on with.
        contact_gap: The run's :attr:`CpuWaitRead.contact_gap`.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    rep: int | None = None
    waited_seconds: int
    max_concurrent_runs: int
    workers: int
    contact_gap: ContactGapWait | None = None


class SuiteCpuWait(BaseModel):
    """What a Gazebo suite read of its runs' waits for a CPU.

    Attributes:
        counter_live: Whether the host counts each thread's wait for a CPU.
            Without the counter no run can be read as short.
        workers_started: How many workers the suite started with, or
            ``None`` when its scenarios ran one at a time.
        workers_ended: How many workers it ran at once at its end, or
            ``None`` when its scenarios ran one at a time.
        retried_runs: Every run that ran again, in order.
        retry_cpu_starved: Whether a run that ran once more with no other run
            beside it was short of CPU again and had no verdict. After that the
            suite runs no run a second time.
    """

    model_config = ConfigDict(extra="forbid")

    counter_live: bool
    workers_started: int | None = None
    workers_ended: int | None = None
    retried_runs: list[ShortRun] = []
    retry_cpu_starved: bool = False

    def runs_that_lowered(self) -> list[ShortRun]:
        """Return the runs after which the suite went on with fewer workers."""
        lowered = []
        workers = self.workers_started
        for short in self.retried_concurrent():
            if workers is None or short.workers < workers:
                lowered.append(short)
            workers = short.workers
        return lowered

    def retried_concurrent(self) -> list[ShortRun]:
        """Return the runs that ran short beside other runs and ran again."""
        return [short for short in self.retried_runs if short.max_concurrent_runs > 1]

    def retried_alone(self) -> list[ShortRun]:
        """Return the runs that ran short with no other run beside them and ran once more."""
        return [short for short in self.retried_runs if short.max_concurrent_runs < 2]


def wait_counter_live(proc: Path = PROC_PATH) -> bool:
    """Return whether the kernel counts each thread's wait for a CPU.

    Args:
        proc: The proc file system.

    Returns:
        ``False`` when this process's ``schedstat`` is absent or reads all
        zeros, which is what a kernel that keeps no scheduler statistics
        prints.
    """
    fields = _read_fields(f"{proc}/self/schedstat")
    return len(fields) == 3 and fields[0] != b"0"


def ran_short(read: CpuWaitRead) -> bool:
    """Return whether *read* is of a run the host left short of CPU."""
    return read.busiest_window_seconds >= SHORT_SECONDS or read.contact_gap is not None


def contact_gap_counts(all_waiting_share: float | None, throttled: int | None) -> bool:
    """Return whether a gap in a contact sensor's messages in a drive with these readings makes the run count as short of CPU.

    Args:
        all_waiting_share: The share of the drive in which every task of
            the run's container that could run waited for a CPU, or ``None``
            without a reading.
        throttled: How many times the container's own quota throttled it in
            the drive, or ``None`` without a reading.
    """
    return (
        all_waiting_share is not None
        and all_waiting_share >= CONTACT_GAP_WAITING_SHARE
        and throttled == 0
    )


def _gap_text(gap: ContactGapWait) -> str:
    return (
        f"{gap.steps} physics steps passed between two contact messages from {gap.bumper} "
        f"(sim {gap.from_stamp_s:.2f} to {gap.to_stamp_s:.2f} s), and Gazebo's contact sensor "
        f"buffers {gap.kept_steps} steps. In {gap.all_waiting_share:.1%} of the drive all "
        "runnable tasks in the run's container were waiting for a CPU. A run with such a gap is "
        f"CPU-starved when that share is {CONTACT_GAP_WAITING_SHARE:.0%} or more and the "
        "container's CPU quota did not throttle it."
    )


def no_container_reading_text() -> str:
    """Return the sentence a run with a gap in a contact sensor's messages ends with on a host that gives no reading of its container's waits."""
    return (
        "This host does not report how long the run's container waited for a CPU (no full "
        "line in the cgroup's cpu.pressure, or no nr_throttled count in its cpu.stat), so the "
        "run cannot be classified as CPU-starved."
    )


def _short_by_contact_gap(read: CpuWaitRead) -> bool:
    return read.contact_gap is not None and read.busiest_window_seconds < SHORT_SECONDS


def _count_text(read: CpuWaitRead) -> str:
    if read.contact_gap is not None and _short_by_contact_gap(read):
        return _gap_text(read.contact_gap)
    process = f" (process {read.process})" if read.process else ""
    return (
        f"In {read.busiest_window_seconds} of {WINDOW_S:g} seconds, one of the run's "
        f"lower-priority threads{process} waited {WAIT_LINE_S:g} s or more for a CPU. The "
        f"threshold for CPU starvation is {SHORT_SECONDS} such seconds."
    )


def short_run_text(
    read: CpuWaitRead,
    own_error: str | None = None,
    again: ShortRun | None = None,
    map_odom_age: str | None = None,
    own_end: str | None = None,
) -> str:
    """Return the error text of a run the host left short of CPU.

    Args:
        read: The run's reading.
        own_error: The error text the run ended with by itself, if it ended
            in an error.
        again: The run's record when it runs again.
        map_odom_age: The sentences on how old the localizer's ``map`` to
            ``odom`` transform was in the drive.
        own_end: The sentence on the run's own end when a host short of CPU
            can have caused it.
    """
    text = f"{HOST_CPU_SHORT_STATUS}: {_count_text(read)}"
    if map_odom_age and not _short_by_contact_gap(read):
        text += f" {map_odom_age}"
    if _short_by_contact_gap(read):
        text += " Its contact record does not show whether the robot touched anything in that span, so it has no verdict."
    else:
        text += (
            " The result of such a run may not reflect what the robot does, so it has no verdict."
        )
    if own_end:
        text += f" {own_end}"
    if again is None:
        text += " Run it on a host with more free CPU."
    else:
        text += f" {_retry_text(again)}"
    if own_error:
        text += f" The run itself ended with this error: {own_error}"
    return text


def kept_verdict_text(read: CpuWaitRead, map_odom_age: str) -> str:
    """Return the line a run logs when it was short of CPU and keeps its verdict.

    Args:
        read: The run's reading.
        map_odom_age: The sentences on how old the localizer's ``map`` to
            ``odom`` transform was in the drive.
    """
    return (
        f"{_count_text(read)} {map_odom_age} No other run of the suite was running at the same "
        "time, and the transform's age stayed under that tolerance for the whole drive, so the run "
        "keeps its verdict."
    )


def _retry_text(short: ShortRun) -> str:
    if short.max_concurrent_runs < 2:
        return "It is retried after the suite's other runs."
    return (
        f"It is retried, and the suite continues with {short.workers} "
        f"worker{'s' if short.workers != 1 else ''}."
    )


def retried_run_text(short: ShortRun) -> str:
    """Return the line a suite reports when a run short of CPU runs again."""
    name = short.seed_id if short.rep is None else f"{short.seed_id} rep {short.rep}"
    if short.max_concurrent_runs < 2:
        beside = "while no other run of the suite was running"
    else:
        beside = (
            f"while {short.max_concurrent_runs - 1} other "
            f"run{'s were' if short.max_concurrent_runs != 2 else ' was'} running"
        )
    if short.contact_gap is not None and short.waited_seconds < SHORT_SECONDS:
        gap = short.contact_gap
        measured = (
            f"{gap.steps} physics steps between two contact messages from {gap.bumper}, and "
            f"all runnable tasks in its container waiting for a CPU in "
            f"{gap.all_waiting_share:.1%} of the drive"
        )
    else:
        measured = (
            f"{short.waited_seconds} of {WINDOW_S:g} seconds in which a lower-priority thread "
            f"waited {WAIT_LINE_S:g} s or more for a CPU"
        )
    return f"{name} was CPU-starved {beside} ({measured}). {_retry_text(short)}"


def retry_cpu_starved_text() -> str:
    """Return the line a suite reports when a run that ran once more had no verdict again."""
    return (
        "A retried run that ran alone was CPU-starved again and has no verdict. The suite "
        "retries no further runs."
    )


def retried_runs_summary(record: SuiteCpuWait) -> str | None:
    """Return the sentences on the runs a suite ran again, or ``None`` when it ran none again."""
    sentences = []
    beside = len(record.retried_concurrent())
    if beside:
        sentences.append(
            f"{beside} run{'s were' if beside != 1 else ' was'} CPU-starved while other runs "
            f"were running and {'were' if beside != 1 else 'was'} retried. The suite ended with "
            f"{record.workers_ended} worker{'s' if record.workers_ended != 1 else ''}."
        )
    alone = len(record.retried_alone())
    if alone:
        sentences.append(
            f"{alone} run{'s were' if alone != 1 else ' was'} CPU-starved while no other run "
            f"was running and {'were' if alone != 1 else 'was'} retried after the suite's other "
            "runs."
        )
    if record.retry_cpu_starved:
        sentences.append(retry_cpu_starved_text())
    return " ".join(sentences) or None


def no_wait_counter_text() -> str:
    """Return the line a suite reports on a host that does not count a thread's wait for a CPU."""
    return (
        "This host does not report how long a thread waits for a CPU (no working "
        "/proc/<pid>/schedstat), so the suite cannot detect CPU starvation. It runs with the "
        "requested worker count."
    )


def _read_fields(path: str) -> list[bytes]:
    try:
        with open(path, "rb") as handle:
            return handle.read().split()
    except OSError:
        return []


def _parents_sessions_and_nices(proc: str) -> dict[int, tuple[int, int, int]]:
    """Return each live process's parent, session and nice value by its pid."""
    found: dict[int, tuple[int, int, int]] = {}
    try:
        names = os.listdir(proc)
    except OSError:
        return found
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"{proc}/{name}/stat", "rb") as handle:
                # The name is in parentheses and may itself hold spaces and parentheses.
                fields = handle.read().rpartition(b")")[2].split()
            found[int(name)] = (int(fields[1]), int(fields[3]), int(fields[16]))
        except (OSError, ValueError, IndexError):
            continue
    return found


class CpuWaitReader:
    """Read, once a second, how long each thread a run started at a lower priority than its own waited for a CPU.

    The run's processes are every process under *root_pid* and every process
    of a session one of those started, so a process whose parent exited
    still counts. A thread is counted when its process runs at a nice value
    above *root_pid*'s, which leaves out the simulator.

    Args:
        root_pid: The process that starts the run's processes. ``None``
            means this process.
        proc: The proc file system.
    """

    def __init__(self, root_pid: int | None = None, proc: Path = PROC_PATH) -> None:
        self._root = os.getpid() if root_pid is None else root_pid
        self._proc = str(proc)
        self._live = wait_counter_live(proc)
        self._sessions: set[int] = set()
        self._waits: dict[int, int] | None = None
        self._read_at: float | None = None
        self._window: deque[tuple[float, int]] = deque()
        self._waited = 0
        self._busiest = 0
        self._longest_ns = 0
        self._processes: Counter[str] = Counter()
        self._same_priority: list[tuple[float, float, int, ThreadWait]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start reading on a thread of this process, when the host counts the waits."""
        if not self._live or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._read_until_stopped, daemon=True)
        self._thread.start()

    def stop(self) -> CpuWaitRead | None:
        """Stop reading.

        Returns:
            What was read, or ``None`` when the host does not count the waits.
        """
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if not self._live:
            return None
        top = self._processes.most_common(1)
        return CpuWaitRead(
            waited_seconds=self._waited,
            busiest_window_seconds=self._busiest,
            longest_wait_s=round(self._longest_ns / 1e9, 3),
            process=top[0][0] if top else None,
            same_priority_waits=[
                kept[3] for kept in sorted(self._same_priority, key=lambda k: k[1:3])
            ],
        )

    def _read_until_stopped(self) -> None:
        due = time.monotonic()
        while not self._stop.wait(max(0.0, due - time.monotonic())):
            now = time.monotonic()
            try:
                self.read(now)
            except Exception:
                logger.exception("Could not read the run's threads' waits for a CPU")
            due += _READ_PERIOD_S
            # A read soon after a late one would count a whole second against a fraction of the threshold.
            while due - now < _READ_PERIOD_S / 2:
                due += _READ_PERIOD_S

    def read(self, now: float) -> None:
        """Read every thread's wait and count the time since the last read when a counted one waited long.

        Args:
            now: This read's time in monotonic seconds.
        """
        waits, longest_ns, longest_pid, same_priority = self._read_waits()
        since = None if self._read_at is None else now - self._read_at
        self._waits, self._read_at = waits, now
        if since is None or since <= 0:
            return
        self._keep_same_priority(same_priority, since)
        self._longest_ns = max(self._longest_ns, longest_ns)
        if longest_ns < WAIT_LINE_S * since * 1e9:
            return
        # A read the host held up covers more than one second, and counts as each of them.
        seconds = max(1, round(since / _READ_PERIOD_S))
        self._waited += seconds
        self._window.append((now, seconds))
        while self._window[0][0] <= now - WINDOW_S:
            self._window.popleft()
        # Each read counts whole seconds at its end, which can put more into the window than it has.
        in_window = min(int(WINDOW_S), sum(count for _, count in self._window))
        self._busiest = max(self._busiest, in_window)
        name = _read_fields(f"{self._proc}/{longest_pid}/comm")
        self._processes[b" ".join(name).decode(errors="replace") or str(longest_pid)] += 1

    def _keep_same_priority(self, risen: list[tuple[int, int, int]], since: float) -> None:
        """Keep the longest waits of the threads the run started at its own nice value.

        Args:
            risen: Each such thread's rise in wait since the last read, as
                nanoseconds, thread id and process id.
            since: Seconds since the last read.
        """
        wall_s = time.time()
        for grown_ns, tid, pid in heapq.nlargest(_SAME_PRIORITY_WAITS_A_READ, risen):
            if grown_ns < SAME_PRIORITY_WAIT_LINE_S * since * 1e9:
                break
            name = b" ".join(_read_fields(f"{self._proc}/{pid}/comm")).decode(errors="replace")
            wait = ThreadWait(
                wall_s=round(wall_s, 3),
                since_s=round(since, 3),
                process=name or str(pid),
                tid=tid,
                waited_s=round(grown_ns / 1e9, 3),
            )
            kept = (wait.waited_s, wall_s, tid, wait)
            if len(self._same_priority) < _SAME_PRIORITY_WAITS_KEPT:
                heapq.heappush(self._same_priority, kept)
            elif kept[:3] > self._same_priority[0][:3]:
                heapq.heapreplace(self._same_priority, kept)

    def _read_waits(self) -> tuple[dict[int, int], int, int, list[tuple[int, int, int]]]:
        """Return each thread's wait so far, a counted thread's largest rise in wait since the last read with its pid, and the rises of the other threads."""
        processes = _parents_sessions_and_nices(self._proc)
        _, root_session, root_nice = processes.get(self._root, (0, 0, 0))
        children: dict[int, list[int]] = {}
        for pid, (parent, _, _) in processes.items():
            children.setdefault(parent, []).append(pid)
        own: set[int] = set()
        queue = [self._root]
        while queue:
            for child in children.get(queue.pop(), ()):
                if child not in own:
                    own.add(child)
                    queue.append(child)
        self._sessions.update(processes[pid][1] for pid in own)
        self._sessions.discard(root_session)
        own.update(
            pid
            for pid, (_, session, _) in processes.items()
            if session in self._sessions and pid != self._root
        )
        waits: dict[int, int] = {}
        longest_ns, longest_pid = 0, 0
        same_priority: list[tuple[int, int, int]] = []
        for pid in own:
            counted = processes[pid][2] > root_nice
            try:
                tids = os.listdir(f"{self._proc}/{pid}/task")
            except OSError:
                continue
            for tid in tids:
                fields = _read_fields(f"{self._proc}/{pid}/task/{tid}/schedstat")
                if len(fields) != 3:
                    continue
                wait = int(fields[1])
                waits[int(tid)] = wait
                if self._waits is None:
                    continue
                # A thread first read here started since the last read, so all of its wait is new.
                last = self._waits.get(int(tid), 0)
                grown = wait - last if wait >= last else wait
                if not counted:
                    same_priority.append((grown, int(tid), pid))
                elif grown > longest_ns:
                    longest_ns, longest_pid = grown, pid
        return waits, longest_ns, longest_pid, same_priority
