# SPDX-License-Identifier: MIT
"""How the waits for a CPU of the threads a run started at a lower priority than its own are read, counted and reported."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from simsentry import cpu_wait
from simsentry.cpu_wait import (
    SHORT_SECONDS,
    ContactGapWait,
    CpuWaitRead,
    CpuWaitReader,
    ShortRun,
    SuiteCpuWait,
    ThreadWait,
    contact_gap_counts,
    kept_verdict_text,
    no_container_reading_text,
    no_wait_counter_text,
    ran_short,
    retried_runs_summary,
    retried_run_text,
    short_run_text,
    wait_counter_live,
)

ROOT = 100
SECOND_NS = 1_000_000_000
LOWERED_NICE = 10


def _stat_line(pid: int, name: str, parent: int, session: int, nice: int) -> str:
    # A name with a space and a parenthesis, as a real one can hold.
    return f"{pid} ({name} (x)) S {parent} {pid} {session} 0 -1 0 0 0 0 0 0 0 0 0 {20 + nice} {nice} 1\n"


class FakeProc:
    """A proc file system holding the processes a test adds, under one root process."""

    def __init__(self, path: Path) -> None:
        self.path = path
        (path / "self").mkdir(parents=True)
        (path / "self" / "schedstat").write_text("5000 0 3\n")
        self.add(ROOT, parent=1, session=50, name="simsentry", nice=0)

    def add(
        self, pid: int, *, parent: int, session: int, name: str = "node", nice: int = LOWERED_NICE
    ) -> None:
        folder = self.path / str(pid)
        (folder / "task").mkdir(parents=True, exist_ok=True)
        (folder / "stat").write_text(_stat_line(pid, name, parent, session, nice))
        (folder / "comm").write_text(f"{name}\n")

    def wait(self, pid: int, tid: int, wait_s: float) -> None:
        task = self.path / str(pid) / "task" / str(tid)
        task.mkdir(exist_ok=True)
        (task / "schedstat").write_text(f"1000 {int(wait_s * SECOND_NS)} 7\n")


@pytest.fixture
def proc(tmp_path: Path) -> FakeProc:
    return FakeProc(tmp_path / "proc")


def _reader(proc: FakeProc) -> CpuWaitReader:
    return CpuWaitReader(root_pid=ROOT, proc=proc.path)


class TestWaitCounterLive:
    def test_a_counter_that_has_counted_is_live(self, proc: FakeProc) -> None:
        assert wait_counter_live(proc.path)

    def test_all_zeros_is_a_kernel_that_keeps_no_statistics(self, proc: FakeProc) -> None:
        (proc.path / "self" / "schedstat").write_text("0 0 0\n")

        assert not wait_counter_live(proc.path)

    def test_no_file_is_not_live(self, tmp_path: Path) -> None:
        assert not wait_counter_live(tmp_path / "absent")


class TestCpuWaitReader:
    def test_a_second_counts_when_one_thread_waited_half_of_it(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="nav2")
        proc.wait(200, 200, 0.0)
        proc.wait(200, 201, 3.0)
        reader = _reader(proc)
        reader.read(10.0)
        proc.wait(200, 200, 0.4)
        proc.wait(200, 201, 3.5)
        reader.read(11.0)
        proc.wait(200, 200, 0.8)
        proc.wait(200, 201, 3.9)
        reader.read(12.0)

        assert reader.stop() == CpuWaitRead(
            waited_seconds=1, busiest_window_seconds=1, longest_wait_s=0.5, process="nav2"
        )

    def test_waits_spread_over_threads_do_not_add_up(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        for tid in (200, 201, 202):
            proc.wait(200, tid, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        for tid in (200, 201, 202):
            proc.wait(200, tid, 0.4)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s, read.process) == (0, 0.4, None)

    def test_the_first_read_only_sets_the_start(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 40.0)
        reader = _reader(proc)
        reader.read(0.0)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert read.waited_seconds == 0

    def test_a_thread_that_started_since_the_last_read_counts_its_whole_wait(
        self, proc: FakeProc
    ) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 205, 0.7)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s) == (1, 0.7)

    def test_a_late_read_counts_as_each_second_it_covers(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 1.6)
        reader.read(3.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.busiest_window_seconds) == (3, 3)

    def test_a_late_read_needs_half_of_the_time_it_covers(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 1.0)
        reader.read(3.0)

        read = reader.stop()
        assert read is not None
        assert read.waited_seconds == 0

    @staticmethod
    def _read_with_a_wait_in_each(proc: FakeProc, seconds: list[int]) -> CpuWaitRead:
        """Return the reading of a run whose one thread waited 0.9 s in each second that ends at *seconds*."""
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        waited = 0.0
        for second in seconds:
            reader.read(float(second - 1))
            waited += 0.9
            proc.wait(200, 200, waited)
            reader.read(float(second))
        read = reader.stop()
        assert read is not None
        return read

    def test_the_busiest_window_is_one_minute(self, proc: FakeProc) -> None:
        read = self._read_with_a_wait_in_each(proc, [1, 2, 3, 4, 5, 61, 62, 63, 64])

        assert (read.waited_seconds, read.busiest_window_seconds) == (9, 5)

    def test_eight_seconds_within_a_minute_are_short(self, proc: FakeProc) -> None:
        read = self._read_with_a_wait_in_each(proc, [10, 15, 20, 25, 30, 35, 40, 45])

        assert read.busiest_window_seconds == SHORT_SECONDS
        assert ran_short(read)

    def test_eight_seconds_spread_past_a_minute_are_not_short(self, proc: FakeProc) -> None:
        read = self._read_with_a_wait_in_each(proc, [10, 20, 30, 40, 50, 60, 70, 80])

        assert (read.waited_seconds, read.busiest_window_seconds) == (8, 6)
        assert not ran_short(read)

    def test_the_busiest_window_holds_no_more_seconds_than_its_length(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        for number in range(1, 91):
            proc.wait(200, 200, 0.9 * number)
            reader.read(0.99 * number)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.busiest_window_seconds) == (90, 60)

    def test_only_the_runs_own_processes_are_read(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="launch")
        proc.add(201, parent=200, session=200, name="child")
        proc.add(300, parent=1, session=300, name="other_job")
        proc.add(301, parent=1, session=50, name="shell")
        for pid in (ROOT, 200, 201, 300, 301):
            proc.wait(pid, pid, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(ROOT, ROOT, 0.9)
        proc.wait(300, 300, 0.9)
        proc.wait(301, 301, 0.9)
        proc.wait(201, 201, 0.3)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s) == (0, 0.3)

    def test_a_process_at_the_runs_own_priority_is_not_counted(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=0)
        proc.add(201, parent=ROOT, session=201, name="nav2")
        proc.wait(200, 200, 0.0)
        proc.wait(201, 201, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.9)
        proc.wait(201, 201, 0.3)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s, read.process) == (0, 0.3, None)

    def test_a_process_counts_from_a_nice_value_above_the_runs_own(self, proc: FakeProc) -> None:
        proc.add(ROOT, parent=1, session=50, name="simsentry", nice=5)
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=5)
        proc.add(201, parent=ROOT, session=201, name="nav2", nice=15)
        proc.wait(200, 200, 0.0)
        proc.wait(201, 201, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.9)
        proc.wait(201, 201, 0.6)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s, read.process) == (1, 0.6, "nav2")

    def test_a_wait_from_before_a_process_was_lowered_is_not_counted(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="nice", nice=0)
        proc.wait(200, 200, 5.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.add(200, parent=ROOT, session=200, name="nav2")
        proc.wait(200, 200, 5.1)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.longest_wait_s) == (0, 0.1)

    def test_a_process_whose_parent_exited_still_counts_by_its_session(
        self, proc: FakeProc
    ) -> None:
        proc.add(200, parent=ROOT, session=200, name="launch")
        proc.add(201, parent=200, session=200, name="orphan")
        proc.wait(201, 201, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        (proc.path / "201" / "stat").write_text(_stat_line(201, "orphan", 1, 200, LOWERED_NICE))
        for name in ("stat", "comm"):
            (proc.path / "200" / name).unlink()
        (proc.path / "200" / "task").rmdir()
        (proc.path / "200").rmdir()
        proc.wait(201, 201, 0.8)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.process) == (1, "orphan")

    def test_the_process_named_waited_in_the_most_seconds(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="amcl")
        proc.add(201, parent=ROOT, session=201, name="controller")
        proc.wait(200, 200, 0.0)
        proc.wait(201, 201, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.9)
        reader.read(1.0)
        for second in (2, 3):
            proc.wait(201, 201, 0.6 * second)
            reader.read(float(second))

        read = reader.stop()
        assert read is not None
        assert (read.waited_seconds, read.process) == (3, "controller")

    def test_a_host_without_the_counter_reads_nothing(self, proc: FakeProc) -> None:
        (proc.path / "self" / "schedstat").write_text("0 0 0\n")
        reader = _reader(proc)
        reader.start()

        assert reader.stop() is None

    def test_the_reading_thread_stops(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.start()

        assert reader.stop() == CpuWaitRead(
            waited_seconds=0, busiest_window_seconds=0, longest_wait_s=0.0
        )

    @staticmethod
    def _read_times(
        proc: FakeProc, monkeypatch: pytest.MonkeyPatch, late: Callable[[int], float], count: int
    ) -> list[float]:
        """Return when the reading loop reads, with each wake late by *late* of the reads so far."""
        clock = [0.0]
        reads: list[float] = []

        class _Stop:
            def wait(self, timeout: float) -> bool:
                clock[0] += timeout + late(len(reads))
                return len(reads) >= count

        reader = _reader(proc)
        monkeypatch.setattr(cpu_wait, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        monkeypatch.setattr(reader, "_stop", _Stop())
        monkeypatch.setattr(reader, "read", reads.append)
        reader._read_until_stopped()
        return reads

    def test_a_read_after_a_late_one_covers_half_a_period_or_more(
        self, proc: FakeProc, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        late = {2: 2.5, 4: 0.75}

        reads = self._read_times(proc, monkeypatch, lambda done: late.get(done, 0.0), 6)

        assert reads == [0.0, 1.0, 4.5, 5.0, 6.75, 8.0]

    def test_reads_late_by_the_same_time_stay_a_period_apart(
        self, proc: FakeProc, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reads = self._read_times(proc, monkeypatch, lambda done: 0.25, 5)

        assert reads == [0.25, 1.25, 2.25, 3.25, 4.25]


class TestOwnPriorityWaits:
    """The waits kept of the threads the run started at its own nice value."""

    @staticmethod
    def _kept(reader: CpuWaitReader) -> list[tuple[str, int, float, float]]:
        read = reader.stop()
        assert read is not None
        return [(w.process, w.tid, w.waited_s, w.since_s) for w in read.same_priority_waits]

    def test_a_simulator_thread_that_waited_is_kept_and_not_counted(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=0)
        proc.wait(200, 200, 0.0)
        proc.wait(200, 205, 1.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.02)
        proc.wait(200, 205, 1.9)
        reader.read(1.0)

        read = reader.stop()
        assert read is not None
        assert read.waited_seconds == 0
        assert [(w.process, w.tid, w.waited_s, w.since_s) for w in read.same_priority_waits] == [
            ("gzserver", 205, 0.9, 1.0)
        ]
        assert isinstance(read.same_priority_waits[0], ThreadWait)

    def test_a_thread_of_a_lowered_process_is_not_kept(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="nav2")
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.9)
        reader.read(1.0)

        assert self._kept(reader) == []

    def test_a_wait_under_a_twentieth_of_the_time_is_not_kept(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=0)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        proc.wait(200, 200, 0.09)
        reader.read(2.0)
        proc.wait(200, 200, 0.14)
        reader.read(3.0)

        assert self._kept(reader) == [("gzserver", 200, 0.05, 1.0)]

    def test_the_three_longest_of_a_read_are_kept(self, proc: FakeProc) -> None:
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=0)
        for tid in range(200, 205):
            proc.wait(200, tid, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        for tid in range(200, 205):
            proc.wait(200, tid, (tid - 199) / 10)
        reader.read(1.0)

        assert sorted(self._kept(reader)) == [
            ("gzserver", 202, 0.3, 1.0),
            ("gzserver", 203, 0.4, 1.0),
            ("gzserver", 204, 0.5, 1.0),
        ]

    def test_the_longest_of_the_run_are_kept_in_time_order(
        self, proc: FakeProc, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cpu_wait, "_SAME_PRIORITY_WAITS_KEPT", 2)
        walls = iter([1000.0, 1001.0, 1002.0])
        monkeypatch.setattr(cpu_wait.time, "time", lambda: next(walls))
        proc.add(200, parent=ROOT, session=200, name="gzserver", nice=0)
        proc.wait(200, 200, 0.0)
        reader = _reader(proc)
        reader.read(0.0)
        total = 0.0
        for now, waited in ((1.0, 0.6), (2.0, 0.2), (3.0, 0.4)):
            total += waited
            proc.wait(200, 200, total)
            reader.read(now)

        read = reader.stop()
        assert read is not None
        assert [(w.wall_s, w.waited_s) for w in read.same_priority_waits] == [
            (1000.0, 0.6),
            (1002.0, 0.4),
        ]


def _gap(share: float = 0.106) -> ContactGapWait:
    return ContactGapWait(
        bumper="base_link",
        from_stamp_s=36.547,
        to_stamp_s=36.652,
        steps=105,
        kept_steps=100,
        all_waiting_share=share,
    )


class TestContactGap:
    """A gap in a contact sensor's messages in a drive whose container waited for its CPUs."""

    def test_the_gap_counts_from_three_percent_with_no_throttling(self) -> None:
        assert contact_gap_counts(0.03, 0)
        assert contact_gap_counts(0.106, 0)
        assert not contact_gap_counts(0.0299, 0)

    def test_a_throttled_container_does_not_count(self) -> None:
        assert not contact_gap_counts(0.106, 2)

    def test_a_missing_reading_does_not_count(self) -> None:
        assert not contact_gap_counts(None, 0)
        assert not contact_gap_counts(0.106, None)

    def test_a_read_with_the_gap_is_short_under_the_count(self) -> None:
        read = _read(busiest=0, process=None).model_copy(update={"contact_gap": _gap()})

        assert ran_short(read)

    def test_the_error_states_the_gap_and_the_share(self) -> None:
        read = _read(busiest=0, process=None).model_copy(update={"contact_gap": _gap()})
        alone = ShortRun(
            seed_id="wh_nav_adv_010",
            waited_seconds=0,
            max_concurrent_runs=1,
            workers=1,
            contact_gap=_gap(),
        )

        assert short_run_text(
            read,
            own_error="gates_inconclusive: collisions (no message)",
            again=alone,
            map_odom_age="The transform was 0.2 s old.",
        ) == (
            "host_cpu_short: 105 physics steps passed between two contact messages from base_link "
            "(sim 36.55 to 36.65 s), and Gazebo's contact sensor buffers 100 steps. In 10.6% of "
            "the drive all runnable tasks in the run's container were waiting for a CPU. A run "
            "with such a gap is CPU-starved when that share is 3% or more and the container's CPU "
            "quota did not throttle it. Its contact record does "
            "not show whether the robot touched anything in that span, so it has no verdict. It is "
            "retried after the suite's other runs. The run itself ended with this error: "
            "gates_inconclusive: collisions (no message)"
        )

    def test_a_run_over_the_count_keeps_the_counts_text(self) -> None:
        read = _read().model_copy(update={"contact_gap": _gap()})

        assert short_run_text(read).startswith(
            "host_cpu_short: In 12 of 60 seconds, one of the run's lower-priority threads"
        )

    def test_the_line_for_a_run_that_runs_again_states_both_measurements(self) -> None:
        beside = ShortRun(
            seed_id="wh_nav_adv_010",
            waited_seconds=0,
            max_concurrent_runs=2,
            workers=1,
            contact_gap=_gap(),
        )

        assert retried_run_text(beside) == (
            "wh_nav_adv_010 was CPU-starved while 1 other run was running (105 physics steps "
            "between two contact messages from base_link, and all runnable tasks in its container "
            "waiting for a CPU in 10.6% of the drive). It is retried, and the suite continues with "
            "1 worker."
        )

    def test_the_host_without_a_container_reading(self) -> None:
        assert no_container_reading_text() == (
            "This host does not report how long the run's container waited for a CPU (no full line "
            "in the cgroup's cpu.pressure, or no nr_throttled count in its cpu.stat), so the run "
            "cannot be classified as CPU-starved."
        )


def _read(busiest: int = 12, process: str | None = "component_conta") -> CpuWaitRead:
    return CpuWaitRead(
        waited_seconds=busiest + 3,
        busiest_window_seconds=busiest,
        longest_wait_s=0.93,
        process=process,
    )


def _short(
    seed_id: str, max_concurrent_runs: int, workers: int, rep: int | None = None
) -> ShortRun:
    return ShortRun(
        seed_id=seed_id,
        rep=rep,
        waited_seconds=12,
        max_concurrent_runs=max_concurrent_runs,
        workers=workers,
    )


class TestTexts:
    def test_a_run_short_by_itself_names_the_host(self) -> None:
        assert short_run_text(_read()) == (
            "host_cpu_short: In 12 of 60 seconds, one of the run's lower-priority threads (process "
            "component_conta) waited 0.5 s or more for a CPU. The threshold for CPU starvation is "
            "8 such seconds. The result of such a run may not reflect what the robot does, so it "
            "has no verdict. Run it on a host with more free CPU."
        )

    def test_the_runs_own_error_is_kept(self) -> None:
        text = short_run_text(_read(process=None), own_error="nav2_exited: code 1")

        assert "one of the run's lower-priority threads waited 0.5 s" in text
        assert text.endswith(
            "Run it on a host with more free CPU. The run itself ended with this error: "
            "nav2_exited: code 1"
        )

    def test_the_runs_own_end_follows_the_verdict_sentence(self) -> None:
        own_end = "The run itself timed out: the simulator clock stopped advancing."

        text = short_run_text(_read(), own_end=own_end, map_odom_age="")

        assert text.endswith(
            "so it has no verdict. The run itself timed out: the simulator clock stopped "
            "advancing. Run it on a host with more free CPU."
        )

    def test_the_transform_age_follows_the_count(self) -> None:
        age = (
            "In the drive the localizer's map to odom transform was up to 3.41 s old, and AMCL's "
            "transform_tolerance is 1 s."
        )

        text = short_run_text(_read(), map_odom_age=age)

        assert (
            "The threshold for CPU starvation is 8 such seconds. In the drive the localizer's map to "
            "odom transform was up to 3.41 s old, and AMCL's transform_tolerance is 1 s. The "
            "result of such a run may not reflect what the robot does" in text
        )

    def test_a_run_that_keeps_its_verdict(self) -> None:
        age = (
            "In the drive the localizer's map to odom transform was up to 0.30 s old, and AMCL's "
            "transform_tolerance is 1 s."
        )

        assert kept_verdict_text(_read(), age) == (
            "In 12 of 60 seconds, one of the run's lower-priority threads (process "
            "component_conta) waited 0.5 s or more for a CPU. The threshold for CPU starvation is "
            "8 such seconds. In the drive the localizer's map to odom transform was up to 0.30 s "
            "old, and AMCL's transform_tolerance is 1 s. No other run of the suite was running at "
            "the same time, and the transform's age stayed under that tolerance for the whole "
            "drive, so the run keeps its verdict."
        )

    def test_a_run_queued_again_says_so(self) -> None:
        text = short_run_text(_read(), again=_short("wh_nav_bas_001", 4, 3))

        assert text.endswith(
            "so it has no verdict. It is retried, and the suite continues with 3 workers."
        )

    def test_the_line_for_a_run_queued_again(self) -> None:
        assert retried_run_text(_short("wh_nav_bas_001", 2, 1)) == (
            "wh_nav_bas_001 was CPU-starved while 1 other run was running (12 of 60 seconds in "
            "which a lower-priority thread waited 0.5 s or more for a CPU). It is retried, and the "
            "suite continues with 1 worker."
        )
        assert retried_run_text(_short("wh_nav_bas_001", 4, 3, rep=2)).startswith(
            "wh_nav_bas_001 rep 2 was CPU-starved while 3 other runs were running ("
        )

    def test_a_run_that_waits_to_run_once_more_says_so(self) -> None:
        alone = ShortRun(
            seed_id="wh_nav_bas_001", waited_seconds=12, max_concurrent_runs=1, workers=1
        )

        assert short_run_text(_read(), again=alone).endswith(
            "so it has no verdict. It is retried after the suite's other runs."
        )
        assert retried_run_text(alone) == (
            "wh_nav_bas_001 was CPU-starved while no other run of the suite was running (12 of 60 "
            "seconds in which a lower-priority thread waited 0.5 s or more for a CPU). It is "
            "retried after the suite's other runs."
        )

    def test_the_host_without_a_counter(self) -> None:
        assert no_wait_counter_text() == (
            "This host does not report how long a thread waits for a CPU (no working "
            "/proc/<pid>/schedstat), so the suite cannot detect CPU starvation. It runs with the "
            "requested worker count."
        )


class TestSuiteCpuWait:
    @staticmethod
    def _alone(seed_id: str) -> ShortRun:
        return ShortRun(seed_id=seed_id, waited_seconds=12, max_concurrent_runs=1, workers=1)

    def test_runs_run_once_more_alone_are_counted_apart_and_lower_nothing(self) -> None:
        beside = _short("wh_nav_bas_001", 2, 1)
        alone = [self._alone("wh_nav_bas_002"), self._alone("wh_nav_bas_003")]
        record = SuiteCpuWait(
            counter_live=True, workers_started=2, workers_ended=1, retried_runs=[beside, *alone]
        )

        assert retried_runs_summary(record) == (
            "1 run was CPU-starved while other runs were running and was retried. The suite ended "
            "with 1 worker. 2 runs were CPU-starved while no other run was running and were "
            "retried after the suite's other runs."
        )
        assert record.runs_that_lowered() == [beside]
        assert record.retried_concurrent() == [beside]
        assert record.retried_alone() == alone

    def test_a_suite_run_one_at_a_time_names_the_short_second_run(self) -> None:
        record = SuiteCpuWait(
            counter_live=True, retried_runs=[self._alone("wh_nav_bas_002")], retry_cpu_starved=True
        )

        assert retried_runs_summary(record) == (
            "1 run was CPU-starved while no other run was running and was retried after the "
            "suite's other runs. A retried run that ran alone was CPU-starved again and has no "
            "verdict. The suite retries no further runs."
        )
        assert record.runs_that_lowered() == []

    def test_a_suite_that_ran_nothing_again_has_no_summary(self) -> None:
        record = SuiteCpuWait(counter_live=True, workers_started=4, workers_ended=4)

        assert retried_runs_summary(record) is None
        assert record.runs_that_lowered() == []

    def test_the_summary_counts_the_runs_and_names_the_last_count(self) -> None:
        first, second, third = (
            _short("wh_nav_bas_001", 4, 3),
            _short("wh_nav_bas_002", 4, 3),
            _short("wh_nav_bas_003", 3, 2),
        )
        record = SuiteCpuWait(
            counter_live=True,
            workers_started=4,
            workers_ended=2,
            retried_runs=[first, second, third],
        )

        assert retried_runs_summary(record) == (
            "3 runs were CPU-starved while other runs were running and were retried. The suite "
            "ended with 2 workers."
        )
        assert record.runs_that_lowered() == [first, third]

    def test_one_run_and_one_worker_read_in_the_singular(self) -> None:
        record = SuiteCpuWait(
            counter_live=True,
            workers_started=2,
            workers_ended=1,
            retried_runs=[_short("wh_nav_bas_001", 2, 1)],
        )

        assert retried_runs_summary(record) == (
            "1 run was CPU-starved while other runs were running and was retried. The suite ended "
            "with 1 worker."
        )
