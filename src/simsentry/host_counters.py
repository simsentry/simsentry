# SPDX-License-Identifier: MIT
"""What the kernel reports of the host's CPU, memory and IO stalls around a run's drive."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

HOST_COUNTERS_NAME: str = "host_counters.json"

PROC_PATH: Path = Path("/proc")
CGROUP_PATH: Path = Path("/sys/fs/cgroup")

PRESSURE_RESOURCES: tuple[str, ...] = ("cpu", "memory", "io")

# Page faults, swap, reclaim and compaction: what a stalled file-backed read or
# memory reclaim moves.
VMSTAT_FIELDS: tuple[str, ...] = (
    "pgmajfault",
    "pswpin",
    "pswpout",
    "pgscan_direct",
    "pgsteal_direct",
    "allocstall_normal",
    "allocstall_movable",
    "compact_stall",
    "workingset_refault_file",
    "oom_kill",
)


class ThreadCounters(BaseModel):
    """One thread's page faults and scheduler times, as the kernel counts them.

    Attributes:
        pid: The process the thread belongs to.
        tid: The thread's id.
        process: The process's name, cut at 15 characters by the kernel.
        thread: The thread's name, cut the same way.
        majflt: Page faults that needed a read from disk.
        run_ns: Nanoseconds the thread ran on a CPU.
        wait_ns: Nanoseconds the thread was ready to run but waited for a CPU.
        timeslices: How many times it was given a CPU.
    """

    model_config = ConfigDict(extra="forbid")

    pid: int
    tid: int
    process: str
    thread: str
    majflt: int | None
    run_ns: int | None
    wait_ns: int | None
    timeslices: int | None


class HostRead(BaseModel):
    """One read of the host's stall counters, each ``None`` when its file is absent.

    Attributes:
        wall_s: When it was read, in wall-clock epoch seconds.
        pressure: The text of ``/proc/pressure/<resource>`` for cpu, memory and io.
        vmstat: The chosen ``/proc/vmstat`` fields, a missing field ``None``.
        cgroup_cpu_stat: The run's own cgroup ``cpu.stat``, whose throttle counts leave out a quota set above it.
        cgroup_cpu_max: The run's cgroup ``cpu.max``.
        cgroup_cpu_pressure: The run's cgroup ``cpu.pressure``.
        nav2_threads: Every thread of every process the Nav2 launch started,
            or ``None`` when no Nav2 launch was given.
    """

    model_config = ConfigDict(extra="forbid")

    wall_s: float
    pressure: dict[str, str | None]
    vmstat: dict[str, int | None] | None
    cgroup_cpu_stat: dict[str, int] | None
    cgroup_cpu_max: str | None
    cgroup_cpu_pressure: str | None
    nav2_threads: list[ThreadCounters] | None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_key_values(path: Path) -> dict[str, int] | None:
    text = _read_text(path)
    if text is None:
        return None
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        try:
            values[key] = int(value)
        except ValueError:
            continue
    return values


def _stat_fields(path: Path) -> tuple[str, list[str]] | None:
    """Return a ``stat`` file's name and the fields after it, or ``None`` when unreadable."""
    text = _read_text(path)
    if text is None or ")" not in text:
        return None
    # The name is in parentheses and may itself hold spaces and parentheses.
    head, _, tail = text.rpartition(")")
    return head.partition("(")[2], tail.split()


def _descendants(root_pid: int, proc: Path) -> list[int]:
    """Return the processes under *root_pid*, *root_pid* itself first when it still runs."""
    children: dict[int, list[int]] = {}
    try:
        entries = list(proc.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        parsed = _stat_fields(entry / "stat")
        if parsed is None or len(parsed[1]) < 2:
            continue
        try:
            children.setdefault(int(parsed[1][1]), []).append(int(entry.name))
        except ValueError:
            continue
    found: list[int] = [root_pid] if (proc / str(root_pid)).is_dir() else []
    queue = [root_pid]
    while queue:
        for child in children.get(queue.pop(), []):
            found.append(child)
            queue.append(child)
    return found


def _thread_counters(pid: int, proc: Path) -> list[ThreadCounters]:
    process = _read_text(proc / str(pid) / "comm") or ""
    threads: list[ThreadCounters] = []
    try:
        tids = sorted(int(t.name) for t in (proc / str(pid) / "task").iterdir() if t.name.isdigit())
    except OSError:
        return threads
    for tid in tids:
        task = proc / str(pid) / "task" / str(tid)
        parsed = _stat_fields(task / "stat")
        # majflt is the 12th field of stat, the 10th after the name.
        majflt = int(parsed[1][9]) if parsed is not None and len(parsed[1]) > 9 else None
        sched = (_read_text(task / "schedstat") or "").split()
        run_ns, wait_ns, slices = (int(v) for v in sched) if len(sched) == 3 else (None,) * 3
        threads.append(
            ThreadCounters(
                pid=pid,
                tid=tid,
                process=process,
                thread=_read_text(task / "comm") or "",
                majflt=majflt,
                run_ns=run_ns,
                wait_ns=wait_ns,
                timeslices=slices,
            )
        )
    return threads


def read_host(nav2_pid: int | None, proc: Path = PROC_PATH, cgroup: Path = CGROUP_PATH) -> HostRead:
    """Read the host's stall counters and those of the Nav2 launch's threads.

    Args:
        nav2_pid: The Nav2 launch's process id, or ``None`` to read no threads.
        proc: The proc file system.
        cgroup: The run's cgroup folder.

    Returns:
        The reading. A file that is absent or unreadable reads ``None``.
    """
    vmstat_all = _read_key_values(proc / "vmstat")
    threads: list[ThreadCounters] | None = None
    if nav2_pid is not None:
        threads = []
        for pid in _descendants(nav2_pid, proc):
            threads.extend(_thread_counters(pid, proc))
    return HostRead(
        wall_s=time.time(),
        pressure={r: _read_text(proc / "pressure" / r) for r in PRESSURE_RESOURCES},
        vmstat=None if vmstat_all is None else {f: vmstat_all.get(f) for f in VMSTAT_FIELDS},
        cgroup_cpu_stat=_read_key_values(cgroup / "cpu.stat"),
        cgroup_cpu_max=_read_text(cgroup / "cpu.max"),
        cgroup_cpu_pressure=_read_text(cgroup / "cpu.pressure"),
        nav2_threads=threads,
    )


def _all_waiting_usec(read: HostRead) -> int | None:
    """Return the ``full`` total of *read*'s cgroup CPU pressure in microseconds, or ``None`` without one."""
    for line in (read.cgroup_cpu_pressure or "").splitlines():
        if line.startswith("full "):
            _, _, total = line.rpartition("total=")
            return int(total) if total.isdigit() else None
    return None


def all_waiting_share(earlier: HostRead | None, later: HostRead | None) -> float | None:
    """Return the share of the time between two reads in which every task of the run's cgroup that could run waited for a CPU.

    Args:
        earlier: The read at the start of the span.
        later: The read at its end.

    Returns:
        The share, from 0 to 1. ``None`` when a read is missing or holds no
        ``full`` line of the cgroup's CPU pressure, or when the reads are
        not in order.
    """
    if earlier is None or later is None or later.wall_s <= earlier.wall_s:
        return None
    before, after = _all_waiting_usec(earlier), _all_waiting_usec(later)
    if before is None or after is None or after < before:
        return None
    return min(1.0, (after - before) / 1e6 / (later.wall_s - earlier.wall_s))


def throttled_between(earlier: HostRead | None, later: HostRead | None) -> int | None:
    """Return how many times the run's cgroup was throttled by its own quota between two reads.

    Args:
        earlier: The read at the start of the span.
        later: The read at its end.

    Returns:
        The rise of the cgroup's ``nr_throttled``, or ``None`` when a read
        or its count is missing.
    """
    counts = [
        None
        if read is None or read.cgroup_cpu_stat is None
        else read.cgroup_cpu_stat.get("nr_throttled")
        for read in (earlier, later)
    ]
    if counts[0] is None or counts[1] is None:
        return None
    return counts[1] - counts[0]


def write_host_counters(work_dir: Path, reads: Mapping[str, HostRead | None]) -> None:
    """Write the run's reads to :data:`HOST_COUNTERS_NAME` in *work_dir*.

    Args:
        work_dir: The run's work folder, which the replay bundle copies from.
        reads: Each read by when it was taken, e.g. ``"dispatch"``. A read
            that was not taken is ``None``.
    """
    document = {when: None if read is None else read.model_dump() for when, read in reads.items()}
    try:
        (Path(work_dir) / HOST_COUNTERS_NAME).write_text(
            json.dumps(document, indent=1), encoding="utf-8"
        )
    except OSError as exc:
        logger.warning("Could not write %s: %s", HOST_COUNTERS_NAME, exc)
