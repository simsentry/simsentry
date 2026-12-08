# SPDX-License-Identifier: MIT
"""Tests for simsentry.worker_pool: the bounded process-per-worker pool.

These spin up REAL spawned worker processes (process isolation is the
pool's whole point), driven by trivial module-level worker functions
rather than ``run_scenario``. They prove the pool's mechanics: stable
per-worker isolation env, ordered aggregation, streamed results, no-hang
on a crashed or raising worker, independently of the runner. The live
cross-process determinism of actual scenarios is the Docker/host check,
not these.

The worker functions are module-level so the spawn start method can
pickle them by qualified name and re-import them in each child.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from simsentry.adapters.process_group import session_registry_path
from simsentry.isolation import PRIVATE_DISPLAY_ENV, PidsCeiling, compute_worker_isolation
from simsentry.worker_pool import (
    RUN_LAST,
    WorkerLostError,
    _taken_task_error,
    _teardown_pool,
    _unstarted_task_error,
    _worker_loop,
    describe_exit,
    run_pool,
)


@pytest.fixture(autouse=True)
def _stock_ephemeral_port_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the stock Linux range so the pool pre-flight reads the same on every host."""
    monkeypatch.setattr("simsentry.worker_pool.read_ephemeral_port_range", lambda: (32768, 60999))


@pytest.fixture(autouse=True)
def _no_pids_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no container process limit, so a CI container's own limit cannot refuse a pool."""
    monkeypatch.setattr("simsentry.worker_pool.read_pids_ceiling", lambda: None)


# Module-level worker fns: spawn pickling needs importable functions.


def _echo_env(item: object, iso: object) -> dict:
    """Report the isolation env this worker process actually sees."""
    return {
        "item": item,
        "worker_id": iso.worker_id,
        "domain": os.environ["ROS_DOMAIN_ID"],
        "gazebo": os.environ["GAZEBO_MASTER_URI"],
        "display": os.environ["DISPLAY"],
        "pid": os.getpid(),
    }


def _echo_env_once_both_run(item: object, iso: object) -> dict:
    """Report the worker's env once both workers of a two-worker pool hold an item, so both report."""
    shared = Path(str(item))
    (shared / f"started_{iso.worker_id}").touch()
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline and len(list(shared.glob("started_*"))) < 2:
        time.sleep(0.05)
    return _echo_env(item, iso)


def _double(item: int, iso: object) -> int:
    return item * 2


def _echo_display(item: object, iso: object) -> dict:
    """Report the display env this worker process actually sees."""
    return {
        "display": os.environ.get("DISPLAY"),
        "private_stamp": os.environ.get(PRIVATE_DISPLAY_ENV),
        "domain": os.environ["ROS_DOMAIN_ID"],
    }


def _raise_on_boom(item: object, iso: object) -> object:
    if item == "boom":
        raise ValueError("worker_fn blew up")
    return item


def _die_on_marker(item: object, iso: object) -> object:
    if item == "die":
        os._exit(1)  # crash the worker without producing a result
    return item


def _die_late_on_marker(item: object, iso: object) -> object:
    """Crash on the marker only after an earlier result has left this worker."""
    if item == "die":
        time.sleep(0.5)
        os._exit(1)
    return item


def _sigkill_self_on_marker(item: object, iso: object) -> object:
    """Die the way an out-of-memory killer ends a worker."""
    if item == "die":
        os.kill(os.getpid(), signal.SIGKILL)
    return item


def _block_recording_teardown(item: object, iso: object) -> object:
    """Block 'in a sim', recording that the finally ran: the stand-in for
    run_scenario's killpg teardown that a signal must not skip."""
    try:
        (iso.work_dir / "started").write_text("x")
        while True:
            time.sleep(0.05)
    finally:
        (iso.work_dir / "teardown").write_text("ran")


def _block_in_subprocess_loop(item: object, iso: object) -> object:
    """Mirror a readiness loop: block inside a ``subprocess.run`` loop,
    the case where a swallowed signal leaves a worker spinning instead
    of tearing down."""
    try:
        (iso.work_dir / "started").write_text("x")
        while True:
            subprocess.run(
                [sys.executable, "-c", "import time; time.sleep(2)"],
                capture_output=True,
                timeout=5,
            )
    finally:
        (iso.work_dir / "teardown").write_text("ran")


def _slow_teardown(item: object, iso: object) -> object:
    """A teardown that takes a second, long enough for a second signal to land in it."""
    try:
        (iso.work_dir / "started").write_text("x")
        while True:
            time.sleep(0.05)
    finally:
        (iso.work_dir / "tearing_down").write_text("x")
        time.sleep(1.0)
        (iso.work_dir / "teardown").write_text("ran")


def _hang_in_teardown(item: object, iso: object) -> object:
    """A wedged teardown the parent's SIGKILL backstop must cut short."""
    try:
        (iso.work_dir / "started").write_text("x")
        while True:
            time.sleep(0.05)
    finally:
        while True:
            time.sleep(0.05)


def _hang_forever(item: object, iso: object) -> object:
    """Never reports a result: the stand-in for a worker wedged on a sibling's
    orphaned result-queue lock, which the progress watchdog must break out of."""
    while True:
        time.sleep(0.05)


def _big_result_then_block(item: object, iso: object) -> object:
    """Return a result larger than a pipe holds, then block in the next task.

    The stand-in for a worker that finished one scenario before an interrupt
    reached it in the next.
    """
    if item == "big":
        return b"x" * 2_000_000
    (iso.work_dir / "started").write_text("x")
    while True:
        time.sleep(0.05)


def _count_runs(item: object, iso: object) -> int:
    """Return how many times this item has run, counted in the folder it names."""
    folder = Path(str(item))
    runs = len(list(folder.glob("run_*"))) + 1
    (folder / f"run_{runs}").touch()
    return runs


def _hold_once_both_run(item: object, iso: object) -> int:
    """Return the worker's id half a second after both workers of a two-worker pool hold an item."""
    _echo_env_once_both_run(item, iso)
    time.sleep(0.5)
    return iso.worker_id


def _report_worker_slowly(item: object, iso: object) -> int:
    time.sleep(0.3)
    return iso.worker_id


def _spawn_blocking_worker(worker_fn, base_dir: Path, items: tuple = (None,)):
    """Spawn a single ``_worker_loop`` on tasks the last of which blocks (no stop
    sentinel), so it can be signaled mid-task."""
    ctx = multiprocessing.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()
    task_workers = ctx.Array("i", [-1] * len(items), lock=False)
    task_finished = ctx.Array("b", [0] * len(items), lock=False)
    for index, item in enumerate(items):
        task_q.put((index, item))  # no sentinel -> the worker blocks in the last
    proc = ctx.Process(
        target=_worker_loop,
        args=(
            0,
            worker_fn,
            task_q,
            result_q,
            task_workers,
            task_finished,
            ctx.Value("i", 1, lock=False),
            base_dir,
            0,
            11346,
            99,
            False,
            logging.WARNING,
        ),
    )
    proc.start()
    # Keep the queues alive for the worker's lifetime: if the parent drops its
    # refs they are GC'd and the SemLock backing file is unlinked, so the
    # child's unpickling of them fails. Stash them on the proc the caller holds.
    proc._simsentry_queues = (task_q, result_q)
    proc._simsentry_task_tables = (task_workers, task_finished)
    return proc


def _wait_for(path: Path, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return False


class TestRunPool:
    def test_empty_items(self, tmp_path: Path) -> None:
        assert run_pool([], _double, num_workers=4, base_dir=tmp_path) == []

    def test_all_items_processed_in_order(self, tmp_path: Path) -> None:
        results = run_pool(list(range(10)), _double, num_workers=4, base_dir=tmp_path)
        assert results == [i * 2 for i in range(10)]

    def test_per_worker_isolation_env(self, tmp_path: Path) -> None:
        """Each worker process saw the env apply_isolation_env set for its
        own worker_id, not the parent's, not another worker's."""
        results = run_pool(list(range(12)), _echo_env, num_workers=4, base_dir=tmp_path)
        for r in results:
            iso = compute_worker_isolation(r["worker_id"], base_dir=tmp_path)
            assert r["domain"] == str(iso.ros_domain_id)
            assert r["gazebo"] == iso.gazebo_master_uri
            assert r["display"] == iso.display
        # Worker ids stay within the pool size.
        assert {r["worker_id"] for r in results} <= {0, 1, 2, 3}
        # One OS process per worker id (a fixed process, reused across tasks).
        by_worker: dict[int, set[int]] = {}
        for r in results:
            by_worker.setdefault(r["worker_id"], set()).add(r["pid"])
        assert all(len(pids) == 1 for pids in by_worker.values())

    def test_num_workers_clamped_to_item_count(self, tmp_path: Path) -> None:
        results = run_pool(list(range(3)), _echo_env, num_workers=10, base_dir=tmp_path)
        assert {r["worker_id"] for r in results} <= {0, 1, 2}

    def test_on_result_streams_every_index(self, tmp_path: Path) -> None:
        seen: dict[int, int] = {}
        run_pool(
            [1, 2, 3, 4, 5],
            _double,
            num_workers=3,
            base_dir=tmp_path,
            on_result=lambda idx, value: seen.__setitem__(idx, value),
        )
        assert seen == {0: 2, 1: 4, 2: 6, 3: 8, 4: 10}

    def test_worker_fn_exception_isolated(self, tmp_path: Path) -> None:
        """A raising worker_fn yields an Exception in that slot only:
        pool neither hangs nor drops the other results."""
        results = run_pool(["a", "boom", "c"], _raise_on_boom, num_workers=2, base_dir=tmp_path)
        assert results[0] == "a"
        assert isinstance(results[1], ValueError)
        assert results[2] == "c"

    def test_dead_worker_does_not_hang(self, tmp_path: Path) -> None:
        """A worker that exits mid-task without reporting resolves every
        slot (a value or an error) rather than blocking forever.

        ``os._exit`` is an abrupt crash: it skips the Queue feeder flush,
        so a result the worker put just before crashing may also be lost.
        The contract is no-hang + every slot resolved, not which survive.
        """
        results = run_pool(
            ["ok", "die", "after"],
            _die_on_marker,
            num_workers=1,  # one worker dies → the rest are lost, not hung
            base_dir=tmp_path,
        )
        assert len(results) == 3
        assert all(r is not None for r in results)  # no slot left hanging
        assert isinstance(results[1], Exception)  # the crashing task: no result
        assert all(r in ("ok", "after") or isinstance(r, Exception) for r in results)

    def test_dead_worker_names_itself_and_its_exit(self, tmp_path: Path) -> None:
        results = run_pool(["ok", "die"], _die_on_marker, num_workers=1, base_dir=tmp_path)
        lost = results[1]
        assert isinstance(lost, WorkerLostError)
        assert str(lost) == (
            "Worker 0 exited with code 1 while it ran this scenario, before it returned a result."
        )
        assert lost.worker_id == 0
        assert lost.exit_code == 1
        assert lost.work_dir == compute_worker_isolation(0, base_dir=tmp_path).work_dir
        assert (lost.work_dir / "worker.log").is_file()

    def test_a_sigkilled_worker_names_the_signal(self, tmp_path: Path) -> None:
        results = run_pool(["die"], _sigkill_self_on_marker, num_workers=1, base_dir=tmp_path)
        assert isinstance(results[0], WorkerLostError)
        assert "Worker 0 ended by signal SIGKILL while it ran this scenario" in str(results[0])
        assert results[0].exit_code == -signal.SIGKILL

    def test_a_task_no_worker_took_names_no_worker(self, tmp_path: Path) -> None:
        results = run_pool(["die", "never"], _die_on_marker, num_workers=1, base_dir=tmp_path)
        unstarted = results[1]
        assert isinstance(unstarted, WorkerLostError)
        assert str(unstarted) == "Every worker had exited before one started this scenario."
        assert unstarted.worker_id is None
        assert unstarted.work_dir is None

    def test_a_live_worker_runs_the_tasks_a_dead_one_left(self, tmp_path: Path) -> None:
        results = run_pool(["die", "a", "b", "c"], _die_on_marker, num_workers=2, base_dir=tmp_path)
        assert isinstance(results[0], WorkerLostError)
        assert results[0].worker_id in (0, 1)
        assert results[1:] == ["a", "b", "c"]

    def test_pids_ceiling_raises_before_spawn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A container that cannot hold the workers' threads is refused in the parent."""
        ceiling = PidsCeiling(limit=800, current=12, path=Path("/sys/fs/cgroup/pids.max"))
        monkeypatch.setattr("simsentry.worker_pool.read_pids_ceiling", lambda: ceiling)
        monkeypatch.setattr("simsentry.worker_pool.usable_cpu_count", lambda: 24)
        with pytest.raises(ValueError, match="allows 800 processes and threads"):
            run_pool(list(range(3)), _double, num_workers=3, base_dir=tmp_path)
        assert not list(tmp_path.glob("worker_*"))

    def test_domain_ceiling_raises_before_spawn(self, tmp_path: Path) -> None:
        """Over-subscription fails in the parent, not via N crashing workers."""
        with pytest.raises(ValueError, match="ros_domain_id 102 is outside the safe domains"):
            run_pool(list(range(200)), _double, num_workers=200, base_dir=tmp_path)

    def test_a_base_between_the_safe_ranges_raises_before_spawn(self, tmp_path: Path) -> None:
        """Workers 214 to 217 end in the upper range, so worker 0 is checked too."""
        with pytest.raises(ValueError, match="ros_domain_id 214 is outside the safe domains"):
            run_pool(list(range(4)), _double, num_workers=4, base_dir=tmp_path, base_domain_id=214)

    def test_ephemeral_port_range_overlap_raises_before_spawn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Master ports the kernel may hand to a listener fail in the parent, not as launch errors."""
        monkeypatch.setattr(
            "simsentry.worker_pool.read_ephemeral_port_range", lambda: (1024, 65535)
        )
        with pytest.raises(ValueError, match="ephemeral port range 1024 to 65535"):
            run_pool(list(range(3)), _double, num_workers=3, base_dir=tmp_path)
        assert not list(tmp_path.glob("worker_*"))

    def test_keep_display_multiple_workers_raises(self, tmp_path: Path) -> None:
        """keep_display with a concurrent pool fails in the parent: workers
        sharing one real display would corrupt each other's rendering."""
        with pytest.raises(ValueError, match="requires a single worker"):
            run_pool(list(range(3)), _double, num_workers=2, keep_display=True, base_dir=tmp_path)

    def test_keep_display_worker_keeps_inherited_display(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A keep_display worker sees the parent's DISPLAY, no private stamp,
        and still gets its private ROS domain."""
        monkeypatch.setenv("DISPLAY", ":42")
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        results = run_pool([0], _echo_display, num_workers=1, keep_display=True, base_dir=tmp_path)
        iso = compute_worker_isolation(0, base_dir=tmp_path)
        assert results == [
            {"display": ":42", "private_stamp": None, "domain": str(iso.ros_domain_id)}
        ]

    def test_progress_watchdog_breaks_stalled_pool(self, tmp_path: Path) -> None:
        """Workers that never report (the crashed-mid-``put()`` deadlock
        stand-in, where a sibling's orphaned queue lock wedges every other
        worker's ``put()``) are abandoned after ``progress_timeout_s`` with an
        error per slot, the multi-worker case ``test_dead_worker_does_not_hang``
        cannot reach with a single worker. Without the watchdog the parent
        would spin forever (the workers stay alive, so the liveness check never
        breaks)."""
        t0 = time.monotonic()
        results = run_pool(
            ["a", "b"],
            _hang_forever,
            num_workers=2,
            base_dir=tmp_path,
            progress_timeout_s=0.5,
        )
        elapsed = time.monotonic() - t0
        assert len(results) == 2
        assert all(isinstance(r, WorkerLostError) for r in results)
        for lost in results:
            assert str(lost).startswith(
                "No result arrived for 0 s, so the pool stopped its workers. "
                f"Worker {lost.worker_id} was running this scenario and "
            )
            assert "lock" not in str(lost)
        assert {r.worker_id for r in results} == {0, 1}
        assert elapsed < 60.0  # the watchdog ended it; it did not hang

    def test_normal_run_leaves_empty_session_registry(self, tmp_path: Path) -> None:
        """A worker that exits via the stop sentinel tore everything down, so
        its session registry is empty and the parent's orphan sweep is a
        no-op on the happy path."""
        run_pool(list(range(4)), _double, num_workers=2, base_dir=tmp_path)
        for wid in range(2):
            work_dir = compute_worker_isolation(wid, base_dir=tmp_path).work_dir
            reg = session_registry_path(work_dir)
            assert reg.exists()  # the worker enabled the registry
            assert reg.read_text() == ""  # nothing launched, nothing leaked


class TestReviewedResults:
    """A review can queue a task again and lower how many workers take tasks."""

    def test_a_task_queued_again_runs_again_and_its_last_result_is_recorded(
        self, tmp_path: Path
    ) -> None:
        folders = [tmp_path / "a", tmp_path / "b"]
        for folder in folders:
            folder.mkdir()
        reviewed: list[tuple[int, int]] = []
        recorded: list[tuple[int, int]] = []

        def _review(idx: int, value: int, max_concurrent_runs: int) -> int | None:
            reviewed.append((idx, value))
            return 1 if value == 1 else None

        results = run_pool(
            folders,
            _count_runs,
            num_workers=1,
            base_dir=tmp_path / "pool",
            on_result=lambda idx, value: recorded.append((idx, value)),
            review=_review,
        )

        assert results == [2, 2]
        assert sorted(recorded) == [(0, 2), (1, 2)]
        assert sorted(reviewed) == [(0, 1), (0, 2), (1, 1), (1, 2)]

    def test_the_review_sees_how_many_tasks_ran_at_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.worker_pool._POLL_TIMEOUT_S", 0.05)
        shared = tmp_path / "shared"
        shared.mkdir()
        beside: dict[int, int] = {}

        run_pool(
            [shared, shared],
            _hold_once_both_run,
            num_workers=2,
            base_dir=tmp_path / "pool",
            review=lambda idx, value, max_concurrent_runs: beside.__setitem__(
                idx, max_concurrent_runs
            ),
        )

        assert beside == {0: 2, 1: 2}

    def test_a_task_that_ran_alone_is_reviewed_as_one(self, tmp_path: Path) -> None:
        beside: list[int] = []

        run_pool(
            [1],
            _double,
            num_workers=1,
            base_dir=tmp_path,
            review=lambda idx, value, max_concurrent_runs: beside.append(max_concurrent_runs),
        )

        assert beside == [1]

    def test_the_pool_goes_on_with_the_reviewed_worker_count(self, tmp_path: Path) -> None:
        workers: list[int] = []
        lowered: list[int] = []

        def _review(idx: int, value: int, max_concurrent_runs: int) -> int | None:
            if lowered:
                return None
            lowered.append(idx)
            return 1

        results = run_pool(
            list(range(8)),
            _report_worker_slowly,
            num_workers=2,
            base_dir=tmp_path,
            on_result=lambda idx, value: workers.append(value),
            review=_review,
        )

        assert len(results) == 8 and None not in results
        # Worker 1 finishes the task it holds and may take one more before it reads the count.
        assert workers.count(1) <= 2
        assert workers.count(0) >= 6

    def test_the_worker_count_never_rises(self, tmp_path: Path) -> None:
        """Every task runs twice, and no second run starts until the count is 1."""
        workers: list[int] = []
        reviewed: set[int] = set()

        def _review(idx: int, value: int, max_concurrent_runs: int) -> int | None:
            if idx in reviewed:
                return None
            reviewed.add(idx)
            return 1 if len(reviewed) == 1 else 3

        results = run_pool(
            list(range(6)),
            _report_worker_slowly,
            num_workers=3,
            base_dir=tmp_path,
            on_result=lambda idx, value: workers.append(value),
            review=_review,
        )

        assert results == [0] * 6
        assert workers == [0] * 6


class TestHeldTasks:
    """A review can hold a task back, and it runs again alone once every other task is recorded."""

    def test_a_held_task_runs_again_after_every_other_task(self, tmp_path: Path) -> None:
        folders = [tmp_path / name for name in ("a", "b", "c")]
        for folder in folders:
            folder.mkdir()
        order: list[tuple[int, int]] = []
        beside: list[int] = []

        def _review(idx: int, value: int, max_concurrent_runs: int) -> int | None:
            order.append((idx, value))
            if idx == 0 and value == 1:
                return RUN_LAST
            if idx == 0:
                beside.append(max_concurrent_runs)
            return None

        recorded: list[tuple[int, int]] = []
        results = run_pool(
            folders,
            _count_runs,
            num_workers=1,
            base_dir=tmp_path / "pool",
            on_result=lambda idx, value: recorded.append((idx, value)),
            review=_review,
            runs_last=lambda idx: True,
        )

        assert results == [2, 1, 1]
        assert order == [(0, 1), (1, 1), (2, 1), (0, 2)]
        assert recorded == [(1, 1), (2, 1), (0, 2)]
        assert beside == [1]

    def test_held_tasks_are_retried_one_at_a_time(self, tmp_path: Path) -> None:
        asked: list[int] = []
        beside: list[int] = []
        held: set[int] = set()

        def _review(idx: int, value: int, max_concurrent_runs: int) -> int | None:
            if idx in held:
                beside.append(max_concurrent_runs)
                return None
            held.add(idx)
            return RUN_LAST

        results = run_pool(
            list(range(4)),
            _report_worker_slowly,
            num_workers=2,
            base_dir=tmp_path,
            review=_review,
            runs_last=lambda idx: asked.append(idx) is None,
        )

        assert len(results) == 4 and None not in results
        assert sorted(asked) == [0, 1, 2, 3]
        assert beside == [1, 1, 1, 1]

    def test_a_held_task_that_is_not_retried_keeps_its_first_result(self, tmp_path: Path) -> None:
        folders = [tmp_path / name for name in ("a", "b", "c")]
        for folder in folders:
            folder.mkdir()
        asked: list[int] = []

        def _runs_last(idx: int) -> bool:
            asked.append(idx)
            return idx == 0

        results = run_pool(
            folders,
            _count_runs,
            num_workers=1,
            base_dir=tmp_path / "pool",
            review=lambda idx, value, max_concurrent_runs: RUN_LAST if value == 1 else None,
            runs_last=_runs_last,
        )

        assert asked == [0, 1, 2]
        assert results == [2, 1, 1]

    def test_a_held_task_keeps_its_result_when_the_other_task_is_lost(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.worker_pool._POLL_TIMEOUT_S", 0.05)
        asked: list[int] = []

        results = run_pool(
            ["ok", "die"],
            _die_late_on_marker,
            num_workers=2,
            base_dir=tmp_path,
            review=lambda idx, value, max_concurrent_runs: RUN_LAST,
            runs_last=lambda idx: asked.append(idx) is None,
        )

        assert asked == []

        assert results[0] == "ok"
        assert isinstance(results[1], WorkerLostError)

    def test_without_the_question_a_held_task_keeps_its_first_result(self, tmp_path: Path) -> None:
        results = run_pool(
            [1, 2],
            _double,
            num_workers=1,
            base_dir=tmp_path,
            review=lambda idx, value, max_concurrent_runs: RUN_LAST,
        )

        assert results == [2, 4]


class TestDescribeExit:
    @pytest.mark.parametrize(
        ("exit_code", "text"),
        [
            (-9, "ended by signal SIGKILL"),
            (-15, "ended by signal SIGTERM"),
            (1, "exited with code 1"),
            (0, "exited with code 0"),
            (None, "was still running"),
        ],
    )
    def test_names_how_a_worker_ended(self, exit_code: int | None, text: str) -> None:
        assert describe_exit(exit_code) == text


class TestLostTaskErrors:
    """Each way a task can lose its result names only what the pool saw."""

    _WORK_DIR = Path("/tmp/simsentry_pool_x/worker_1")

    def _taken(self, *, finished: bool, stalled: bool) -> WorkerLostError:
        return _taken_task_error(
            1,
            finished=finished,
            exit_code=-signal.SIGKILL,
            work_dir=self._WORK_DIR,
            stalled=stalled,
            progress_timeout_s=560.0,
        )

    def test_a_running_task(self) -> None:
        lost = self._taken(finished=False, stalled=False)
        assert str(lost) == (
            "Worker 1 ended by signal SIGKILL while it ran this scenario, before it returned a result."
        )
        assert not lost.finished
        assert lost.work_dir == self._WORK_DIR

    def test_a_finished_task_whose_result_was_lost(self) -> None:
        lost = self._taken(finished=True, stalled=False)
        assert str(lost) == (
            "Worker 1 finished this scenario, but ended by signal SIGKILL before its result "
            "reached the pool."
        )
        assert lost.finished

    def test_a_running_task_in_a_stalled_pool(self) -> None:
        assert str(self._taken(finished=False, stalled=True)) == (
            "No result arrived for 560 s, so the pool stopped its workers. Worker 1 was running "
            "this scenario and ended by signal SIGKILL."
        )

    def test_a_finished_task_in_a_stalled_pool(self) -> None:
        """A sibling behind a wedged queue writer finishes tasks whose results never arrive."""
        lost = self._taken(finished=True, stalled=True)
        assert str(lost) == (
            "No result arrived for 560 s, so the pool stopped its workers. Worker 1 had finished "
            "this scenario, but its result never reached the pool. The worker ended by signal "
            "SIGKILL."
        )
        assert lost.finished

    def test_the_worker_records_each_task_it_took_and_finished(self, tmp_path: Path) -> None:
        proc = _spawn_blocking_worker(_big_result_then_block, tmp_path, items=("big", "block"))
        task_workers, task_finished = proc._simsentry_task_tables
        try:
            assert _wait_for(compute_worker_isolation(0, base_dir=tmp_path).work_dir / "started")
            assert list(task_workers) == [0, 0]
            assert list(task_finished) == [1, 0]
        finally:
            proc.kill()
            proc.join(timeout=5)

    def test_a_task_no_worker_took_in_a_stalled_pool(self) -> None:
        lost = _unstarted_task_error(True, 560.0)
        assert str(lost) == (
            "No result arrived for 560 s, so the pool stopped its workers before one started "
            "this scenario."
        )
        assert lost.worker_id is None
        assert not lost.finished


class TestWorkerSignalTeardown:
    """A signaled worker must unwind worker_fn's teardown, not die in place.

    These spawn a real worker blocked mid-task and signal it directly. The
    teardown marker proves the worker_fn ``finally`` ran: the property that
    keeps a SIGTERM/SIGINT from orphaning a worker's sim group.
    """

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_signal_unwinds_worker_teardown(self, tmp_path: Path, sig: int) -> None:
        proc = _spawn_blocking_worker(_block_recording_teardown, tmp_path)
        work_dir = compute_worker_isolation(0, base_dir=tmp_path).work_dir
        try:
            assert _wait_for(work_dir / "started")
            os.kill(proc.pid, sig)
            proc.join(timeout=20)
            assert not proc.is_alive()
            assert (work_dir / "teardown").read_text() == "ran"
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    def test_a_second_signal_does_not_cut_the_teardown_short(self, tmp_path: Path) -> None:
        """The SIGTERM a CI runner sends after its SIGINT must not leave the sim group running."""
        proc = _spawn_blocking_worker(_slow_teardown, tmp_path)
        work_dir = compute_worker_isolation(0, base_dir=tmp_path).work_dir
        try:
            assert _wait_for(work_dir / "started")
            os.kill(proc.pid, signal.SIGINT)
            assert _wait_for(work_dir / "tearing_down")
            os.kill(proc.pid, signal.SIGTERM)
            proc.join(timeout=20)
            assert not proc.is_alive()
            assert (work_dir / "teardown").read_text() == "ran"
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_signal_interrupts_subprocess_readiness_loop(self, tmp_path: Path, sig: int) -> None:
        """The startup-window bug: a worker blocked in a ``subprocess.run``
        loop must still tear down on signal."""
        proc = _spawn_blocking_worker(_block_in_subprocess_loop, tmp_path)
        work_dir = compute_worker_isolation(0, base_dir=tmp_path).work_dir
        try:
            assert _wait_for(work_dir / "started")
            os.kill(proc.pid, sig)
            proc.join(timeout=20)
            assert not proc.is_alive()
            assert (work_dir / "teardown").read_text() == "ran"
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)


class TestInterruptTeardownBudget:
    """Parent-side teardown drives workers down, then SIGKILL-backstops a wedge."""

    def test_sigkill_backstop_kills_wedged_worker(self, tmp_path: Path) -> None:
        proc = _spawn_blocking_worker(_hang_in_teardown, tmp_path)
        work_dir = compute_worker_isolation(0, base_dir=tmp_path).work_dir
        try:
            assert _wait_for(work_dir / "started")
            t0 = time.monotonic()
            _teardown_pool([proc], interrupted=True, budget_s=1.0)
            assert not proc.is_alive()  # SIGKILL cut the hung teardown short
            assert time.monotonic() - t0 >= 1.0  # waited the budget first
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)

    def test_results_are_read_while_interrupted_workers_stop(self, tmp_path: Path) -> None:
        """A worker whose result fills the pipe exits as soon as the parent reads it.

        Without the read it waits on the pipe until the SIGKILL backstop.
        """
        proc = _spawn_blocking_worker(_big_result_then_block, tmp_path, items=("big", "block"))
        _, result_q = proc._simsentry_queues
        work_dir = compute_worker_isolation(0, base_dir=tmp_path).work_dir
        read: list[tuple] = []

        def _read_result(timeout_s: float) -> bool:
            try:
                read.append(result_q.get(timeout=timeout_s))
            except queue.Empty:
                return False
            return True

        try:
            assert _wait_for(work_dir / "started")
            t0 = time.monotonic()
            _teardown_pool([proc], interrupted=True, budget_s=30.0, read_result=_read_result)
            assert not proc.is_alive()
            assert time.monotonic() - t0 < 20.0
            assert [(idx, len(value)) for idx, value in read] == [(0, 2_000_000)]
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)


class TestPoolDomainBase:
    """The workers' domains count up from the base the pool is given."""

    def test_workers_take_consecutive_domains_from_the_base(self, tmp_path: Path) -> None:
        results = run_pool(
            [str(tmp_path)] * 4,
            _echo_env_once_both_run,
            num_workers=2,
            base_dir=tmp_path,
            base_domain_id=30,
        )
        by_worker = {r["worker_id"]: r["domain"] for r in results}
        assert by_worker == {0: "30", 1: "31"}
