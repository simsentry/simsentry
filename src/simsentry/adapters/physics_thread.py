# SPDX-License-Identifier: MIT
"""Find gzserver's physics thread and give it the priority of the run processes.

gzserver's physics thread never waits for the navigation stack. While it
keeps a higher priority than the stack, a host that cuts the run's CPU share
takes the whole loss from the stack. At the stack's priority, the world slows
with it. gzserver's other threads keep their priority.

Pure stdlib and pydantic; no ``rclpy``.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.process_group import RUN_PROCESS_NICE, lower_autogroup

logger = logging.getLogger(__name__)

_PROC: Path = Path("/proc")

_WINDOW_S: float = 0.5

# gzserver can still be loading its world when its services appear.
_PICK_TRIES: int = 4

# A paused world's step sleeps once per update period, and a host that wakes
# it late lowers the count. The thread of gzserver's transport master sleeps
# 100 times a second.
_MIN_SLEEP_SHARE: float = 0.25

_MIN_LEAD_OVER_NEXT_THREAD: float = 2.0

# A robot's model plugins start their threads on the physics thread, and a
# thread starts at the priority of the thread that made it.
_SETTLE_QUIET_S: float = 0.5
_SETTLE_LIMIT_S: float = 5.0
_SETTLE_POLL_S: float = 0.1


class PhysicsThreadPriority(BaseModel):
    """What a Gazebo run recorded about gzserver's physics thread and the priority SimSentry gave it.

    Attributes:
        outcome: ``"lowered"`` when the thread runs at ``nice``. Every other
            value means the thread kept gzserver's priority: ``"no_thread"``
            (no single thread slept at the paused world's rate),
            ``"picked"`` (the run ended before the robot was spawned) and
            ``"not_lowered"`` (the thread was gone, or the kernel refused the
            change).
        thread_id: The picked thread, or ``None`` when no thread was picked.
        nice: The nice value the thread was set to, or ``None``.
        paused_sleeps_per_s: How often the thread that slept most, the main
            thread left out, slept while the world was paused.
        next_sleeps_per_s: The same count for the thread that slept second most.
        paused_cpu_share: The picked thread's share of one CPU while paused.
        running_cpu_share: Its share once the world ran, or ``None`` when it
            could not be read.
    """

    model_config = ConfigDict(extra="forbid")

    outcome: Literal["lowered", "no_thread", "picked", "not_lowered"]
    thread_id: int | None = None
    nice: int | None = None
    paused_sleeps_per_s: float | None = None
    next_sleeps_per_s: float | None = None
    paused_cpu_share: float | None = None
    running_cpu_share: float | None = None


def _thread_ids(pid: int) -> frozenset[int]:
    try:
        return frozenset(int(name) for name in os.listdir(_PROC / str(pid) / "task"))
    except (OSError, ValueError):
        return frozenset()


def _read_thread(pid: int, thread_id: int) -> tuple[int, int] | None:
    """Return a thread's voluntary switch count and its CPU time in nanoseconds."""
    task = _PROC / str(pid) / "task" / str(thread_id)
    try:
        cpu_ns = int((task / "schedstat").read_text().split()[0])
        for line in (task / "status").read_text().splitlines():
            if line.startswith("voluntary_ctxt_switches:"):
                return int(line.split()[1]), cpu_ns
    except (OSError, IndexError, ValueError):
        pass
    return None


def _read_threads(pid: int) -> dict[int, tuple[int, int]]:
    threads = {}
    for thread_id in _thread_ids(pid):
        counters = _read_thread(pid, thread_id)
        if counters is not None:
            threads[thread_id] = counters
    return threads


def pick_physics_thread(pid: int, update_rate_hz: float) -> PhysicsThreadPriority:
    """Find the physics thread of a gzserver whose world is paused.

    Args:
        pid: gzserver's process id.
        update_rate_hz: The world's ``real_time_update_rate``.

    Returns:
        A record with ``outcome="picked"`` when exactly one thread other than
        the main thread sleeps at the paused world's rate, else
        ``outcome="no_thread"``. On a host with no ``/proc`` no thread is picked.
    """
    pick = PhysicsThreadPriority(outcome="no_thread")
    for _ in range(_PICK_TRIES):
        before = _read_threads(pid)
        if not before:
            return pick
        start = time.monotonic()
        time.sleep(_WINDOW_S)
        after = _read_threads(pid)
        elapsed_s = time.monotonic() - start
        # The main thread sleeps 1 ms a loop whether or not the world is paused.
        sleepers = sorted(
            (
                ((after[tid][0] - before[tid][0]) / elapsed_s, tid)
                for tid in after
                if tid in before and tid != pid
            ),
            reverse=True,
        )
        if not sleepers:
            continue
        sleeps_per_s, thread_id = sleepers[0]
        next_sleeps_per_s = sleepers[1][0] if len(sleepers) > 1 else 0.0
        pick = PhysicsThreadPriority(
            outcome="no_thread",
            paused_sleeps_per_s=round(sleeps_per_s, 1),
            next_sleeps_per_s=round(next_sleeps_per_s, 1),
        )
        if (
            sleeps_per_s >= _MIN_SLEEP_SHARE * update_rate_hz
            and sleeps_per_s >= _MIN_LEAD_OVER_NEXT_THREAD * next_sleeps_per_s
        ):
            cpu_share = (after[thread_id][1] - before[thread_id][1]) / 1e9 / elapsed_s
            return pick.model_copy(
                update={
                    "outcome": "picked",
                    "thread_id": thread_id,
                    "paused_cpu_share": round(cpu_share, 4),
                }
            )
    return pick


def measure_running_share(pid: int, pick: PhysicsThreadPriority) -> PhysicsThreadPriority:
    """Record the picked thread's CPU share over one window once the world is unpaused.

    Args:
        pid: gzserver's process id.
        pick: The record :func:`pick_physics_thread` returned.

    Returns:
        *pick* unchanged without a picked thread. Otherwise the record with
        the thread's running CPU share, which stays ``None`` when the thread
        could not be read.
    """
    if pick.outcome != "picked" or pick.thread_id is None:
        return pick
    before = _read_thread(pid, pick.thread_id)
    start = time.monotonic()
    time.sleep(_WINDOW_S)
    after = _read_thread(pid, pick.thread_id)
    elapsed_s = time.monotonic() - start
    if before is None or after is None:
        return pick
    cpu_share = (after[1] - before[1]) / 1e9 / elapsed_s
    return pick.model_copy(update={"running_cpu_share": round(cpu_share, 4)})


def _wait_for_settled_threads(pid: int) -> None:
    """Wait, up to a limit, until gzserver has started no new thread for a short time."""
    deadline = time.monotonic() + _SETTLE_LIMIT_S
    seen = _thread_ids(pid)
    quiet_since = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(_SETTLE_POLL_S)
        now = time.monotonic()
        current = _thread_ids(pid)
        if current != seen:
            seen, quiet_since = current, now
        elif now - quiet_since >= _SETTLE_QUIET_S:
            return


def lower_physics_thread(pid: int, pick: PhysicsThreadPriority) -> PhysicsThreadPriority:
    """Give the picked physics thread the nice value of the processes the run starts under ``nice``.

    Args:
        pid: gzserver's process id.
        pick: The record :func:`measure_running_share` returned.

    Returns:
        *pick* unchanged without a picked thread. Otherwise the record with
        ``outcome="lowered"`` and the nice value, or ``"not_lowered"`` when
        the thread is gone or the kernel refused the change.
    """
    if pick.outcome != "picked" or pick.thread_id is None:
        return pick
    _wait_for_settled_threads(pid)
    nice = min(os.getpriority(os.PRIO_PROCESS, 0) + RUN_PROCESS_NICE, 19)
    try:
        # Once the thread exits, the kernel can give its id to another process.
        if pick.thread_id not in _thread_ids(pid):
            raise ProcessLookupError(pick.thread_id)
        os.setpriority(os.PRIO_PROCESS, pick.thread_id, nice)
    except OSError as exc:
        logger.warning(
            "Could not lower gzserver's physics thread %d (%s); the world keeps its priority",
            pick.thread_id,
            exc,
        )
        return pick.model_copy(update={"outcome": "not_lowered"})
    lower_autogroup(pid)
    logger.info(
        "gzserver's physics thread %d runs at nice %d, the same as the run processes",
        pick.thread_id,
        nice,
    )
    return pick.model_copy(update={"outcome": "lowered", "nice": nice})
