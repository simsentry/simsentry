# SPDX-License-Identifier: MIT
"""The host counters each run writes into its bundle, read from a proc tree laid out on disk."""

from __future__ import annotations

import json
from pathlib import Path

from simsentry.host_counters import (
    HOST_COUNTERS_NAME,
    HostRead,
    all_waiting_share,
    read_host,
    throttled_between,
    write_host_counters,
)


def _process(proc: Path, pid: int, ppid: int, comm: str, threads: dict[int, tuple[str, int]]):
    """Lay out one process: its stat, comm, and per thread its name, majflt and schedstat."""
    root = proc / str(pid)
    (root / "task").mkdir(parents=True)
    (root / "stat").write_text(f"{pid} ({comm}) S {ppid} 1 1 0 -1 4194560 10 0 0 0\n")
    (root / "comm").write_text(f"{comm}\n")
    for tid, (name, majflt) in threads.items():
        task = root / "task" / str(tid)
        task.mkdir()
        # Fields after the name: state, ppid, pgrp, session, tty, tpgid, flags, minflt, cminflt, majflt.
        task.joinpath("stat").write_text(f"{tid} ({name}) S {ppid} 1 1 0 -1 0 5 0 {majflt} 0\n")
        task.joinpath("comm").write_text(f"{name}\n")
        task.joinpath("schedstat").write_text(f"{tid * 1000} {tid * 10} {tid}\n")


def _proc_tree(tmp_path: Path) -> Path:
    proc = tmp_path / "proc"
    _process(proc, 100, 1, "ros2", {100: ("ros2", 0)})
    _process(
        proc, 101, 100, "component_conta", {101: ("component_conta", 3), 102: ("bt (nav) 1", 7)}
    )
    _process(proc, 200, 1, "gzserver", {200: ("gzserver", 1)})
    (proc / "pressure").mkdir()
    (proc / "pressure" / "cpu").write_text("some avg10=1.00 avg60=0.50 avg300=0.10 total=1234\n")
    (proc / "vmstat").write_text("pgmajfault 42\npswpin 0\nnr_free_pages 9\n")
    return proc


class TestReadHost:
    def test_every_thread_under_the_launch_is_read_and_others_are_not(self, tmp_path: Path) -> None:
        proc = _proc_tree(tmp_path)
        cgroup = tmp_path / "cgroup"
        cgroup.mkdir()
        (cgroup / "cpu.stat").write_text("usage_usec 9\nnr_periods 4\nnr_throttled 2\n")
        (cgroup / "cpu.max").write_text("300000 100000\n")

        read = read_host(100, proc=proc, cgroup=cgroup)

        threads = {(t.pid, t.tid): t for t in read.nav2_threads}
        assert set(threads) == {(100, 100), (101, 101), (101, 102)}
        named = threads[(101, 102)]
        assert (named.process, named.thread, named.majflt) == ("component_conta", "bt (nav) 1", 7)
        assert (named.run_ns, named.wait_ns, named.timeslices) == (102000, 1020, 102)
        assert read.cgroup_cpu_stat == {"usage_usec": 9, "nr_periods": 4, "nr_throttled": 2}
        assert read.cgroup_cpu_max == "300000 100000"

    def test_an_absent_file_reads_null(self, tmp_path: Path) -> None:
        read = read_host(None, proc=_proc_tree(tmp_path), cgroup=tmp_path / "none")

        assert read.pressure["cpu"].startswith("some avg10=1.00")
        assert read.pressure["memory"] is None
        assert read.vmstat["pgmajfault"] == 42
        assert read.vmstat["pgscan_direct"] is None
        assert read.cgroup_cpu_stat is None
        assert read.cgroup_cpu_max is None
        assert read.nav2_threads is None

    def test_a_host_with_no_proc_reads_all_null(self, tmp_path: Path) -> None:
        read = read_host(100, proc=tmp_path / "none", cgroup=tmp_path / "none")
        assert read.vmstat is None
        assert read.nav2_threads == []


def test_the_reads_are_written_for_the_bundle(tmp_path: Path) -> None:
    read = read_host(None, proc=_proc_tree(tmp_path), cgroup=tmp_path / "none")

    write_host_counters(tmp_path, {"dispatch": read, "drive_end": None})

    written = json.loads((tmp_path / HOST_COUNTERS_NAME).read_text())
    assert written["drive_end"] is None
    assert written["dispatch"]["vmstat"]["pgmajfault"] == 42


def _host_read(
    wall_s: float, all_waiting_usec: int | None = None, throttled: int | None = None
) -> HostRead:
    pressure = "some avg10=1.00 avg60=0.50 avg300=0.10 total=900000"
    if all_waiting_usec is not None:
        pressure += f"\nfull avg10=0.50 avg60=0.20 avg300=0.05 total={all_waiting_usec}"
    return HostRead(
        wall_s=wall_s,
        pressure={},
        vmstat=None,
        cgroup_cpu_stat=None if throttled is None else {"nr_periods": 9, "nr_throttled": throttled},
        cgroup_cpu_max=None,
        cgroup_cpu_pressure=pressure,
        nav2_threads=None,
    )


class TestAllWaitingShare:
    def test_the_share_is_the_counters_rise_over_the_time_between_the_reads(self) -> None:
        earlier, later = _host_read(100.0, 2_000_000), _host_read(140.0, 6_000_000)

        assert all_waiting_share(earlier, later) == 0.1

    def test_a_cgroup_with_only_a_some_line_gives_no_share(self) -> None:
        assert all_waiting_share(_host_read(100.0), _host_read(140.0)) is None

    def test_a_missing_read_gives_no_share(self) -> None:
        assert all_waiting_share(None, _host_read(140.0, 6_000_000)) is None
        assert all_waiting_share(_host_read(100.0, 2_000_000), None) is None

    def test_reads_out_of_order_give_no_share(self) -> None:
        earlier, later = _host_read(100.0, 2_000_000), _host_read(100.0, 6_000_000)

        assert all_waiting_share(earlier, later) is None

    def test_a_counter_that_fell_gives_no_share(self) -> None:
        assert all_waiting_share(_host_read(100.0, 6_000_000), _host_read(140.0, 2_000_000)) is None

    def test_a_host_without_the_file_gives_no_share(self) -> None:
        bare = _host_read(100.0).model_copy(update={"cgroup_cpu_pressure": None})

        assert all_waiting_share(bare, _host_read(140.0, 6_000_000)) is None


class TestThrottledBetween:
    def test_the_count_is_the_rise_between_the_reads(self) -> None:
        assert (
            throttled_between(_host_read(100.0, throttled=4), _host_read(140.0, throttled=4)) == 0
        )
        assert (
            throttled_between(_host_read(100.0, throttled=4), _host_read(140.0, throttled=7)) == 3
        )

    def test_a_missing_read_or_count_gives_none(self) -> None:
        counted = _host_read(140.0, throttled=4)

        assert throttled_between(None, counted) is None
        assert throttled_between(_host_read(100.0), counted) is None
        no_count = counted.model_copy(update={"cgroup_cpu_stat": {"nr_periods": 9}})
        assert throttled_between(_host_read(100.0, throttled=4), no_count) is None
