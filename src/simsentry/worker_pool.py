# SPDX-License-Identifier: MIT
"""Bounded process-per-worker pool for concurrent scenario execution.

Concurrency for the Gazebo path is *process*-per-worker, not threads:
each worker is its own OS process that calls :func:`apply_isolation_env`
once at startup, so every ``os.environ.copy()`` the adapters already do
inherits that worker's ``ROS_DOMAIN_ID`` / ``GAZEBO_MASTER_URI`` /
``DISPLAY`` with zero adapter changes. Threads share one ``os.environ``
and would force an explicit ``env`` through every subprocess site with
global-state races: the opposite of the product's isolated-verdict
guarantee.

Workers are spawned (not forked): the pool is launched from inside a
live Rich progress context whose spinner thread ``fork`` would copy into
the children. The per-worker re-import cost is negligible against the
time a navigation goal takes.

Pure stdlib plus :mod:`simsentry.isolation`; no ``rclpy``.
"""

from __future__ import annotations

import logging
import multiprocessing
import queue
import signal
import time
from collections.abc import Callable, MutableSequence, Sequence
from pathlib import Path
from typing import Any

from simsentry.adapters.process_group import (
    install_interrupt_handlers,
    kill_orphan_session_groups,
    session_registry_path,
    set_session_registry,
)
from simsentry.log_format import LOG_DATE_FORMAT, LOG_FORMAT
from simsentry.isolation import (
    _DEFAULT_BASE_DISPLAY,
    _DEFAULT_BASE_DOMAIN_ID,
    _DEFAULT_BASE_GAZEBO_PORT,
    apply_isolation_env,
    check_gazebo_master_ports,
    check_pids_ceiling,
    compute_worker_isolation,
    read_ephemeral_port_range,
    read_pids_ceiling,
    usable_cpu_count,
)

logger = logging.getLogger(__name__)

# How often the parent wakes to check whether the workers are still alive
# while draining results: long enough not to busy-spin, short enough to
# notice a crashed worker without waiting out a multi-minute nav goal.
_POLL_TIMEOUT_S: float = 2.0

# After every worker has exited, give the queue this long to surface a
# result a worker flushed just before exiting before declaring it lost.
_DRAIN_TIMEOUT_S: float = 1.0

# Worker join budget on teardown. Workers exit promptly once they pull the
# stop sentinel; this only bounds a wedged worker.
_JOIN_TIMEOUT_S: float = 10.0

# On interrupt the worker tears down its sim group through run_scenario's
# killpg finally; that is the sequential killpg of up to ~4 sim stacks
# (gzserver, Nav2, filter servers, RSP), each ≤10 s, plus slack under emulation. Give
# the whole pool one shared window (teardowns run in parallel, so this is a
# wall-clock bound, not a per-worker sum) before the SIGKILL backstop.
_INTERRUPT_TEARDOWN_BUDGET_S: float = 45.0

# How long one read of the result queue waits while interrupted workers stop.
_RESULT_READ_S: float = 0.2

WORKER_LOG_NAME: str = "worker.log"

# A task's entry in the shared worker table before a worker takes it.
_NO_WORKER: int = -1

# What the review callback returns to hold a task back until every other task is recorded.
RUN_LAST: int = 0


class WorkerLostError(RuntimeError):
    """A task that returned no result because its worker exited or the pool stalled.

    Attributes:
        worker_id: The worker that held the task, or ``None`` when no
            worker had taken it.
        exit_code: That worker's exit code, negative for the signal that
            ended it, or ``None`` when no worker had taken the task.
        work_dir: That worker's work folder, which holds its log and the
            logs of the processes it started, or ``None``.
        finished: Whether the worker had finished the task, so only its
            result was lost on the way to the pool.
    """

    def __init__(
        self,
        message: str,
        *,
        worker_id: int | None = None,
        exit_code: int | None = None,
        work_dir: Path | None = None,
        finished: bool = False,
    ) -> None:
        super().__init__(message)
        self.worker_id = worker_id
        self.exit_code = exit_code
        self.work_dir = work_dir
        self.finished = finished


def describe_exit(exit_code: int | None) -> str:
    """Return how a worker process ended, from its ``exitcode``."""
    if exit_code is None:
        return "was still running"
    if exit_code < 0:
        try:
            return f"ended by signal {signal.Signals(-exit_code).name}"
        except ValueError:
            return f"ended by signal {-exit_code}"
    return f"exited with code {exit_code}"


def _setup_worker_logging(work_dir: Path, level: int) -> None:
    """Redirect this worker's logging to a private file.

    Spawned workers don't inherit the parent's logging handler and would
    log nowhere without this setup. The format is every run log's
    (:data:`~simsentry.log_format.LOG_FORMAT`), so
    ``tools/profile_phases.py`` can parse a worker log the same way it
    parses a captured single-run log.

    Args:
        work_dir: Per-worker directory; the log is written to ``worker.log``.
        level: Root log level (mirrors the parent's verbosity).
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.FileHandler(work_dir / WORKER_LOG_NAME, mode="w")
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(handler)
    root.setLevel(level)


def _worker_loop(
    worker_id: int,
    worker_fn: Callable[[Any, Any], Any],
    task_q: "multiprocessing.Queue",
    result_q: "multiprocessing.Queue",
    task_workers: MutableSequence[int],
    task_finished: MutableSequence[int],
    worker_limit: Any,
    base_dir: Path,
    base_domain_id: int,
    base_gazebo_port: int,
    base_display: int,
    keep_display: bool,
    log_level: int,
) -> None:
    """Body of a single worker process.

    Applies this worker's isolation env once, then pulls
    ``(index, payload)`` tasks until the ``None`` stop sentinel and runs
    each through *worker_fn*, putting ``(index, result)`` back. A task's
    entry in *task_workers* is set to this worker's id as it is taken, and
    its entry in *task_finished* once *worker_fn* returns. The parent reads
    both to tell what happened to a task whose result never arrived. A
    worker whose id is at or above *worker_limit*'s value puts the task it
    pulled back and exits, so the pool runs that many tasks at once. A
    *worker_fn* exception is captured and returned in the result slot so
    a bug there can never hang the parent's drain. A SIGINT/SIGTERM (a
    pool Ctrl-C or the parent's teardown escalation) raises
    ``KeyboardInterrupt`` through the installed handlers, unwinding
    *worker_fn*'s own killpg teardown before this loop exits without
    pulling more work.
    """
    install_interrupt_handlers()
    iso = compute_worker_isolation(
        worker_id,
        base_dir=base_dir,
        base_domain_id=base_domain_id,
        base_gazebo_port=base_gazebo_port,
        base_display=base_display,
    )
    apply_isolation_env(iso, keep_display=keep_display)
    iso.work_dir.mkdir(parents=True, exist_ok=True)
    # Record this worker's sim-group pgids so the parent can reap them if it
    # has to SIGKILL this worker before its own killpg teardown runs.
    set_session_registry(session_registry_path(iso.work_dir))
    _setup_worker_logging(iso.work_dir, log_level)
    logger.info(
        "Worker %d online: domain=%d gazebo=%s display=%s work_dir=%s",
        worker_id,
        iso.ros_domain_id,
        iso.gazebo_master_uri,
        iso.display,
        iso.work_dir,
    )

    try:
        while True:
            item = task_q.get()
            if item is None:  # stop sentinel
                break
            if worker_id >= worker_limit.value:
                task_q.put(item)
                logger.info("Worker %d exits: the pool runs fewer workers", worker_id)
                break
            idx, payload = item
            task_workers[idx] = worker_id
            try:
                result = worker_fn(payload, iso)
            except Exception as exc:  # never strand the parent on a worker bug
                logger.exception("Worker %d: task %d raised", worker_id, idx)
                result = exc
            # Set before the put: put() only queues the result for a feeder
            # thread, which can still lose it after this worker moves on.
            task_finished[idx] = 1
            result_q.put((idx, result))
    except KeyboardInterrupt:
        # A signal unwound worker_fn's killpg teardown (or interrupted an
        # idle queue wait); stop pulling work and exit so we never start a
        # seed mid-shutdown or strand the parent's join.
        logger.warning("Worker %d interrupted; exiting after teardown", worker_id)


def _join_within(
    workers: Sequence[Any],
    budget_s: float,
    read_result: Callable[[float], bool] | None = None,
) -> None:
    """Join every worker under one shared *budget_s* wall-clock deadline.

    Teardowns run in parallel across worker processes, so a shared deadline
    bounds the whole pool by wall-clock instead of summing a per-worker
    timeout. With *read_result*, the results the workers put while they stop
    are read during the wait.
    """
    deadline = time.monotonic() + budget_s
    if read_result is not None:
        # A worker whose result does not fit in the queue's pipe cannot exit
        # until the parent reads it, so a plain join would wait out the budget.
        while any(proc.is_alive() for proc in workers):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            read_result(min(_RESULT_READ_S, remaining))
    for proc in workers:
        proc.join(timeout=max(0.0, deadline - time.monotonic()))


def _teardown_pool(
    workers: Sequence[Any],
    *,
    interrupted: bool,
    registry_path_for: Callable[[int], Path] | None = None,
    budget_s: float = _INTERRUPT_TEARDOWN_BUDGET_S,
    read_result: Callable[[float], bool] | None = None,
) -> None:
    """Join and, on interrupt, signal-tear-down every worker, then reap orphans.

    On the normal path workers have already pulled their stop sentinel, so
    this joins and only terminates a wedged straggler. On interrupt it
    proactively drives each live worker through its SIGTERM-handler killpg
    teardown, joins within one shared window, then SIGKILLs whatever is still
    alive. Finally it reaps any sim group a SIGKILL'd worker left registered
    (that worker never ran its own teardown, and a SIGKILL cannot run a
    ``finally``). A cleanly torn-down worker leaves an empty registry, so the
    reap is a no-op on the normal path.

    Args:
        workers: The pool's worker processes (index == worker id).
        interrupted: Tear down aggressively (proactively SIGTERM every live
            worker, join within the budget, then SIGKILL any straggler). Set
            on a Ctrl-C or a detected pool stall (a wedged worker that a plain
            join would never reap).
        registry_path_for: Maps a worker index to its session-registry path;
            ``None`` skips the orphan reap.
        budget_s: Shared teardown window before the SIGKILL backstop.
        read_result: On interrupt, reads one result from the result queue
            within the given seconds and returns whether it read one. It is
            called while the workers stop and until the queue is empty.
    """
    if interrupted:
        for proc in workers:
            if proc.is_alive():
                proc.terminate()  # -> worker SIGTERM handler -> killpg finally
        _join_within(workers, budget_s, read_result)
        for proc in workers:
            if proc.is_alive():
                logger.warning(
                    "Worker pid %s did not tear down within %.0fs; SIGKILL",
                    proc.pid,
                    budget_s,
                )
                proc.kill()
                proc.join(timeout=_JOIN_TIMEOUT_S)
        if read_result is not None:
            while read_result(_DRAIN_TIMEOUT_S):
                pass
    else:
        _join_within(workers, _JOIN_TIMEOUT_S)
        for proc in workers:
            if proc.is_alive():
                logger.warning("Worker pid %s did not exit; terminating", proc.pid)
                proc.terminate()
                proc.join(timeout=_JOIN_TIMEOUT_S)

    if registry_path_for is not None:
        for index in range(len(workers)):
            kill_orphan_session_groups(registry_path_for(index), owner=f"worker {index}")


def run_pool(
    items: Sequence[Any],
    worker_fn: Callable[[Any, Any], Any],
    *,
    num_workers: int,
    base_dir: Path,
    base_domain_id: int = _DEFAULT_BASE_DOMAIN_ID,
    base_gazebo_port: int = _DEFAULT_BASE_GAZEBO_PORT,
    base_display: int = _DEFAULT_BASE_DISPLAY,
    keep_display: bool = False,
    log_level: int = logging.WARNING,
    on_result: Callable[[int, Any], None] | None = None,
    progress_timeout_s: float | None = None,
    review: Callable[[int, Any, int], int | None] | None = None,
    runs_last: Callable[[int], bool] | None = None,
) -> list[Any]:
    """Run *items* through *worker_fn* across a bounded process pool.

    Each of ``min(num_workers, len(items))`` worker processes is handed a
    stable zero-based id, derives its :class:`WorkerIsolation` from it,
    and pulls work off a shared queue, so work is balanced dynamically
    while every worker keeps a fixed, collision-free resource set for its
    whole lifetime.

    *worker_fn* must be importable by qualified name (module-level) and
    is called as ``worker_fn(item, isolation)``. Its return value, *item*,
    and the isolation must all be picklable (the pool spawns workers).

    Args:
        items: Work items, one per task.
        worker_fn: Picklable callable invoked as ``worker_fn(item, iso)``.
        num_workers: Upper bound on concurrent worker processes.
        base_dir: Parent dir for per-worker work dirs. The caller owns it
            and removes it.
        base_domain_id: ``ROS_DOMAIN_ID`` of worker 0.
        base_gazebo_port: Gazebo master port of worker 0.
        base_display: X display number of worker 0.
        keep_display: When ``True``, workers keep the inherited real
            ``DISPLAY`` instead of a private virtual one (GUI runs).
            Requires a single worker; a shared display would let one
            worker's teardown pull the framebuffer out from under
            another.
        log_level: Root log level set inside each worker.
        on_result: Optional parent-side callback ``(index, value)``
            invoked once per item as results arrive (completion order),
            for incremental progress / report refresh.
        progress_timeout_s: Max wall-clock seconds between two recorded
            results before the pool is declared stalled. This is the
            backstop for a worker OS-killed while its queue feeder holds
            the result queue's write lock. Every sibling's feeder then
            waits on that lock forever, so no result arrives while the
            siblings stay alive and keep taking tasks. ``None`` disables
            the watchdog. The remaining slots are then resolved as errors
            and the wedged workers force-torn-down.
        review: Called in the parent as ``(index, value, max_concurrent_runs)`` with
            each result before it is recorded, where *max_concurrent_runs* is the
            most tasks that ran at once while this one ran, itself included.
            ``None`` from it records the result. A worker count from it
            queues the task again without recording the result, and from
            then on at most that many workers take tasks. The count never
            rises. :data:`RUN_LAST` from it holds the task back with this
            result. A result that arrives while the pool stops is recorded
            without the call.
        runs_last: Called in the parent with a held task's index once every
            other task is recorded, one held task at a time. ``True`` queues
            the task again, so it runs with no other task beside it.
            ``False``, or no live worker to take it, records the held result.

    Returns:
        A list the length of *items*, in *items* order. A slot holds the
        *worker_fn* return value, the :class:`Exception` *worker_fn*
        raised, or a :class:`WorkerLostError` naming the worker and how it
        ended when it returned no result.

    Raises:
        ValueError: If the pool cannot start on this host: a worker's ROS
            domain is outside the safe domains, its master port or display
            is past its ceiling, a master port is in the ephemeral port
            range, or the container's process limit cannot hold the workers.
    """
    n = len(items)
    if n == 0:
        return []
    num_workers = max(1, min(num_workers, n))
    if keep_display and num_workers > 1:
        raise ValueError(
            f"keep_display requires a single worker, got num_workers={num_workers}: "
            "concurrent workers sharing one real X display would corrupt each "
            "other's rendering."
        )

    check_gazebo_master_ports(
        num_workers, read_ephemeral_port_range(), base_gazebo_port=base_gazebo_port
    )
    check_pids_ceiling(num_workers, read_pids_ceiling(), usable_cpu_count())

    def _work_dir(worker_id: int) -> Path:
        return compute_worker_isolation(
            worker_id,
            base_dir=base_dir,
            base_domain_id=base_domain_id,
            base_gazebo_port=base_gazebo_port,
            base_display=base_display,
        ).work_dir

    # Pre-validate every worker's isolation in the parent so an
    # over-subscribed pool fails here with a clear message rather than
    # via N workers crashing in their initializer. The safe domains are two
    # ranges, so the highest worker alone does not show the lower ones fit.
    for worker_id in range(num_workers):
        _work_dir(worker_id)

    ctx = multiprocessing.get_context("spawn")
    task_q: "multiprocessing.Queue" = ctx.Queue()
    result_q: "multiprocessing.Queue" = ctx.Queue()
    # No lock: a lock a killed worker held would wedge the parent's read. The
    # worker that took a task writes its entries, and the parent resets them
    # only between that task's result and queueing it again.
    task_workers = ctx.Array("i", [_NO_WORKER] * n, lock=False)
    task_finished = ctx.Array("b", [0] * n, lock=False)
    worker_limit = ctx.Value("i", num_workers, lock=False)

    for idx, item in enumerate(items):
        task_q.put((idx, item))

    workers = [
        ctx.Process(
            target=_worker_loop,
            args=(
                wid,
                worker_fn,
                task_q,
                result_q,
                task_workers,
                task_finished,
                worker_limit,
                base_dir,
                base_domain_id,
                base_gazebo_port,
                base_display,
                keep_display,
                log_level,
            ),
        )
        for wid in range(num_workers)
    ]

    results: list[Any] = [None] * n
    seen: set[int] = set()

    def _record(idx: int, value: Any) -> None:
        if idx in seen:
            return
        seen.add(idx)
        results[idx] = value
        if on_result is not None:
            on_result(idx, value)

    def _read_result(timeout_s: float) -> bool:
        try:
            idx, value = result_q.get(timeout=timeout_s)
        except queue.Empty:
            return False
        except Exception:
            logger.exception("Could not read a worker's result while the pool stops")
            return False
        _record(idx, value)
        return True

    max_concurrent_runs = [0] * n

    def _count_running() -> None:
        running = [
            idx
            for idx in range(n)
            if idx not in seen and task_workers[idx] != _NO_WORKER and not task_finished[idx]
        ]
        for idx in running:
            max_concurrent_runs[idx] = max(max_concurrent_runs[idx], len(running))

    held: list[tuple[int, Any]] = []

    def _no_worker_holds_the_rest() -> bool:
        if not any(proc.is_alive() for proc in workers):
            return True
        waiting = {idx for idx, _ in held}
        return all(
            task_workers[idx] != _NO_WORKER and not workers[task_workers[idx]].is_alive()
            for idx in range(n)
            if idx not in seen and idx not in waiting
        )

    def _queue_again(idx: int) -> None:
        max_concurrent_runs[idx] = 0
        task_workers[idx] = _NO_WORKER
        task_finished[idx] = 0
        task_q.put((idx, items[idx]))

    def _release_held() -> None:
        while held and len(seen) + len(held) == n:
            idx, value = held.pop(0)
            takers = workers[: worker_limit.value]
            if runs_last is not None and runs_last(idx) and any(p.is_alive() for p in takers):
                _queue_again(idx)
                return
            _record(idx, value)

    def _handle_result(idx: int, value: Any) -> None:
        limit = None
        if review is not None and idx not in seen:
            limit = review(idx, value, max(1, max_concurrent_runs[idx]))
        if limit == RUN_LAST:
            held.append((idx, value))
            return
        if limit is not None:
            limit = max(1, min(worker_limit.value, limit))
            # With no worker left under the count, the task queued again would never run.
            if not any(proc.is_alive() for proc in workers[:limit]):
                limit = None
        if limit is None:
            _record(idx, value)
            return
        worker_limit.value = limit
        _queue_again(idx)

    interrupted = False
    stalled = False
    try:
        for proc in workers:
            proc.start()

        # A worker stays alive until the parent sends its stop sentinel, so
        # a missing slot is lost only when the worker that took it has exited.
        last_progress = time.monotonic()
        while len(seen) < n:
            if review is not None:
                _count_running()
            try:
                idx, value = result_q.get(timeout=_POLL_TIMEOUT_S)
            except queue.Empty:
                if progress_timeout_s is not None and (
                    time.monotonic() - last_progress > progress_timeout_s
                ):
                    logger.error(
                        "Worker pool stalled: no result in %.0fs (%d/%d done); stopping the workers",
                        progress_timeout_s,
                        len(seen),
                        n,
                    )
                    stalled = True
                    break
                if not _no_worker_holds_the_rest():
                    continue
                # Collect a result a worker flushed just before it exited.
                try:
                    idx, value = result_q.get(timeout=_DRAIN_TIMEOUT_S)
                except queue.Empty:
                    break
            _handle_result(idx, value)
            _release_held()
            last_progress = time.monotonic()

        while stalled and len(seen) < n:
            try:
                idx, value = result_q.get(timeout=_DRAIN_TIMEOUT_S)
            except queue.Empty:
                break
            _record(idx, value)

        for _ in workers:
            task_q.put(None)

    except KeyboardInterrupt:
        # A Ctrl-C or a SIGTERM reached the pool. Re-raise after the finally
        # drives every worker through its killpg teardown, so the caller
        # still observes the interrupt.
        interrupted = True
        logger.warning("Pool interrupted; tearing down %d worker(s)", len(workers))
        raise
    finally:
        # A pool that stops early still reports each held task's result.
        for idx, value in held:
            _record(idx, value)
        # A stall can leave workers wedged behind an orphaned queue lock, so
        # they go down as on an interrupt (SIGTERM → SIGKILL backstop). A plain
        # join would hang on a worker that cannot flush its feeder.
        _teardown_pool(
            workers,
            interrupted=interrupted or stalled,
            registry_path_for=lambda i: session_registry_path(_work_dir(i)),
            read_result=_read_result if interrupted else None,
        )
        task_q.close()
        result_q.close()

    # Whatever is still missing belongs to a worker that died or wedged. It is
    # resolved after the teardown, so the worker's exit status is known.
    for idx in range(n):
        if idx in seen:
            continue
        worker_id = task_workers[idx]
        if worker_id == _NO_WORKER:
            _record(idx, _unstarted_task_error(stalled, progress_timeout_s))
            continue
        _record(
            idx,
            _taken_task_error(
                worker_id,
                finished=bool(task_finished[idx]),
                exit_code=workers[worker_id].exitcode,
                work_dir=_work_dir(worker_id),
                stalled=stalled,
                progress_timeout_s=progress_timeout_s,
            ),
        )

    return results


def _stall_text(progress_timeout_s: float | None) -> str:
    return f"No result arrived for {progress_timeout_s:.0f} s, so the pool stopped its workers"


def _unstarted_task_error(stalled: bool, progress_timeout_s: float | None) -> WorkerLostError:
    """Return the error for a task no worker had taken when the pool stopped."""
    if stalled:
        return WorkerLostError(
            f"{_stall_text(progress_timeout_s)} before one started this scenario."
        )
    return WorkerLostError("Every worker had exited before one started this scenario.")


def _taken_task_error(
    worker_id: int,
    *,
    finished: bool,
    exit_code: int | None,
    work_dir: Path,
    stalled: bool,
    progress_timeout_s: float | None,
) -> WorkerLostError:
    """Return the error for a task a worker had taken whose result never arrived.

    Args:
        worker_id: The worker that took the task.
        finished: Whether that worker had finished the task.
        exit_code: That worker's exit code after the teardown.
        work_dir: That worker's work folder.
        stalled: Whether the pool stopped its workers because no result arrived.
        progress_timeout_s: The stall bound the text names.
    """
    how = describe_exit(exit_code)
    if stalled and finished:
        message = (
            f"{_stall_text(progress_timeout_s)}. Worker {worker_id} had finished this scenario, "
            f"but its result never reached the pool. The worker {how}."
        )
    elif stalled:
        message = (
            f"{_stall_text(progress_timeout_s)}. Worker {worker_id} was running this scenario "
            f"and {how}."
        )
    elif finished:
        message = (
            f"Worker {worker_id} finished this scenario, but {how} before its result reached "
            "the pool."
        )
    else:
        message = (
            f"Worker {worker_id} {how} while it ran this scenario, before it returned a result."
        )
    return WorkerLostError(
        message,
        worker_id=worker_id,
        exit_code=exit_code,
        work_dir=work_dir,
        finished=finished,
    )
