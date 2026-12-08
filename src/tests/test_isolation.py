# SPDX-License-Identifier: MIT
"""Tests for simsentry.isolation: per-worker resource mapping + env apply.

Covers:
- Each worker_id maps to a distinct work_dir, ROS_DOMAIN_ID, and Gazebo port.
- The mapping is deterministic and offsets from the configured bases.
- A domain outside the safe ranges, and the Gazebo-port and X-display
  ceilings, raise rather than silently colliding DDS ports / overflowing the
  port or display range.
- The default Gazebo master ports stay below the stock ephemeral port
  ranges, and a host range that includes them is refused.
- A container's process limit is read from cgroup v2 or v1, and a pool it
  cannot hold is refused with both numbers and the per-worker need.
- Negative inputs raise; the model forbids extra fields.
- apply_isolation_env sets the transport vars (ROS domain, Gazebo master,
  X DISPLAY) plus the private-display marker, and nothing else.
- The run's ROS domains come from ROS_DOMAIN_ID, read as digits only, and a
  run with a domain outside the safe ranges is refused with the fix named.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from simsentry.isolation import (
    BLAS_THREADS_ENV,
    CPUS_PER_WORKER,
    PRIVATE_DISPLAY_ENV,
    ROS_DOMAIN_ID_ENV,
    SAFE_ROS_DOMAIN_RANGES,
    SHM_BYTES_PER_WORKER,
    CpuBudget,
    CpuSizing,
    PidsCeiling,
    RosDomainError,
    RosDomainPlan,
    ShmSpace,
    ShmSpaceError,
    WorkerIsolation,
    _MAX_TCP_PORT,
    _MAX_X_DISPLAY,
    apply_blas_thread_env,
    apply_isolation_env,
    check_gazebo_master_ports,
    check_pids_ceiling,
    check_shm_space,
    compute_worker_isolation,
    lowered_workers_text,
    plan_ros_domains,
    probe_delivered_cpus,
    read_cpu_budget,
    read_ephemeral_port_range,
    read_pids_ceiling,
    read_ros_domain_id,
    read_shm_space,
    ros_domain_environment,
    size_workers,
    worker_thread_need,
)

# base_dir is required (no fixed shared default); tests pin one here.
_BASE_DIR = Path("/scratch/base")

_LARGEST_POOL = max(high - low + 1 for low, high in SAFE_ROS_DOMAIN_RANGES)


def _iso(worker_id: int, **kwargs):
    kwargs.setdefault("base_dir", _BASE_DIR)
    return compute_worker_isolation(worker_id, **kwargs)


class TestComputeWorkerIsolation:
    def test_distinct_resources_per_worker(self) -> None:
        a = _iso(0)
        b = _iso(1)
        c = _iso(2)
        assert len({i.work_dir for i in (a, b, c)}) == 3
        assert len({i.ros_domain_id for i in (a, b, c)}) == 3
        assert len({i.gazebo_master_uri for i in (a, b, c)}) == 3
        assert len({i.display for i in (a, b, c)}) == 3

    def test_deterministic(self) -> None:
        assert _iso(3) == _iso(3)

    def test_worker_zero_defaults(self) -> None:
        iso = _iso(0)
        assert iso.worker_id == 0
        assert iso.work_dir == _BASE_DIR / "worker_0"
        assert iso.ros_domain_id == 0
        assert iso.gazebo_master_uri == "http://localhost:11346"
        assert iso.display == ":100"

    def test_worker_band_clears_single_run_display(self) -> None:
        # The single-run path defaults to :99; the worker band must start
        # above it so worker 0 never adopts a stale single-run Xvfb.
        assert _iso(0).display != ":99"

    def test_offsets_increment_with_worker_id(self) -> None:
        iso = _iso(5)
        assert iso.work_dir == _BASE_DIR / "worker_5"
        assert iso.ros_domain_id == 5
        assert iso.gazebo_master_uri == "http://localhost:11351"
        assert iso.display == ":105"

    def test_custom_bases(self) -> None:
        iso = _iso(
            2,
            base_dir=Path("/scratch/run"),
            base_domain_id=40,
            base_gazebo_port=20000,
            base_display=10,
        )
        assert iso.work_dir == Path("/scratch/run/worker_2")
        assert iso.ros_domain_id == 42
        assert iso.gazebo_master_uri == "http://localhost:20002"
        assert iso.display == ":12"

    def test_domain_between_the_safe_ranges_raises(self) -> None:
        with pytest.raises(ValueError, match="is outside the safe domains 0 to 101 and 215 to 232"):
            _iso(102)

    def test_domain_check_respects_base_offset(self) -> None:
        with pytest.raises(ValueError, match="ros_domain_id 102 is outside the safe domains"):
            _iso(2, base_domain_id=100)

    def test_domain_above_the_upper_range_raises(self) -> None:
        with pytest.raises(ValueError, match="ros_domain_id 233 is outside the safe domains"):
            _iso(3, base_domain_id=230)

    @pytest.mark.parametrize("domain", [0, 101, 215, 232])
    def test_domain_at_a_safe_range_edge_ok(self, domain: int) -> None:
        assert _iso(0, base_domain_id=domain).ros_domain_id == domain

    def test_gazebo_port_ceiling_raises(self) -> None:
        # base 65534 + worker 2 = 65536 > 65535.
        with pytest.raises(ValueError, match="TCP port ceiling"):
            _iso(2, base_gazebo_port=_MAX_TCP_PORT - 1)

    def test_gazebo_port_at_ceiling_ok(self) -> None:
        iso = _iso(2, base_gazebo_port=_MAX_TCP_PORT - 2)
        assert iso.gazebo_master_uri == f"http://localhost:{_MAX_TCP_PORT}"

    def test_display_ceiling_raises(self) -> None:
        with pytest.raises(ValueError, match="display ceiling"):
            _iso(2, base_display=_MAX_X_DISPLAY - 1)

    def test_display_at_ceiling_ok(self) -> None:
        iso = _iso(2, base_display=_MAX_X_DISPLAY - 2)
        assert iso.display == f":{_MAX_X_DISPLAY}"

    def test_negative_worker_id_raises(self) -> None:
        with pytest.raises(ValueError, match="worker_id must be non-negative"):
            _iso(-1)

    def test_negative_base_domain_raises(self) -> None:
        with pytest.raises(ValueError, match="base_domain_id must be non-negative"):
            _iso(0, base_domain_id=-1)

    def test_default_gazebo_ports_clear_stock_ephemeral_ranges(self) -> None:
        # Linux starts its ephemeral port range at 32768 and IANA at 49152. The
        # largest pool the safe domains allow must stay below both.
        highest_port = int(_iso(_LARGEST_POOL - 1).gazebo_master_uri.rsplit(":", 1)[1])
        assert highest_port < 32768
        check_gazebo_master_ports(_LARGEST_POOL, (32768, 60999))
        check_gazebo_master_ports(_LARGEST_POOL, (49152, 65535))

    def test_default_gazebo_ports_stay_below_ros2_daemon_ports(self) -> None:
        # A ros2 daemon listens on 127.0.0.1:11511 + ROS_DOMAIN_ID, and a pool
        # worker's daemon uses the worker's domain.
        highest_port = int(_iso(_LARGEST_POOL - 1).gazebo_master_uri.rsplit(":", 1)[1])
        assert highest_port < 11511


class TestCheckGazeboMasterPorts:
    def test_range_covering_every_port_raises(self) -> None:
        with pytest.raises(ValueError, match="ephemeral port range 1024 to 65535") as excinfo:
            check_gazebo_master_ports(3, (1024, 65535))
        message = str(excinfo.value)
        assert "ports 11346 to 11348" in message
        assert "Move the start of the range above 11348 (sysctl" in message

    def test_range_starting_inside_the_ports_raises(self) -> None:
        with pytest.raises(ValueError, match="includes the workers' Gazebo master") as excinfo:
            check_gazebo_master_ports(3, (11348, 60999))
        assert "Move the start of the range above 11348 (sysctl" in str(excinfo.value)

    def test_range_ending_inside_the_ports_raises(self) -> None:
        with pytest.raises(ValueError, match="includes the workers' Gazebo master") as excinfo:
            check_gazebo_master_ports(3, (1024, 11346))
        assert "Move the range below 11346 (sysctl" in str(excinfo.value)

    def test_range_inside_the_ports_raises(self) -> None:
        with pytest.raises(ValueError, match="ephemeral port range") as excinfo:
            check_gazebo_master_ports(8, (11348, 11349))
        assert "Move the range below 11346 (sysctl" in str(excinfo.value)

    def test_single_worker_names_one_port(self) -> None:
        with pytest.raises(ValueError, match="Gazebo master port 11346\\."):
            check_gazebo_master_ports(1, (1024, 65535))

    def test_range_just_above_the_ports_passes(self) -> None:
        check_gazebo_master_ports(3, (11349, 60999))

    def test_range_just_below_the_ports_passes(self) -> None:
        check_gazebo_master_ports(3, (1024, 11345))

    def test_custom_base_port(self) -> None:
        with pytest.raises(ValueError, match="ports 40000 to 40001"):
            check_gazebo_master_ports(2, (32768, 60999), base_gazebo_port=40000)

    def test_unknown_range_passes(self) -> None:
        check_gazebo_master_ports(3, None)


class TestReadEphemeralPortRange:
    def test_reads_the_sysctl_format(self, tmp_path: Path) -> None:
        sysctl = tmp_path / "ip_local_port_range"
        sysctl.write_text("32768\t60999\n")
        assert read_ephemeral_port_range(sysctl) == (32768, 60999)

    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        assert read_ephemeral_port_range(tmp_path / "absent") is None

    def test_malformed_file_returns_none(self, tmp_path: Path) -> None:
        sysctl = tmp_path / "ip_local_port_range"
        sysctl.write_text("32768\n")
        assert read_ephemeral_port_range(sysctl) is None


def _cgroup(root: Path, limit: str, current: str = "40\n") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pids.max").write_text(limit)
    (root / "pids.current").write_text(current)
    return root / "pids.max"


class TestReadPidsCeiling:
    def test_reads_limit_and_use(self, tmp_path: Path) -> None:
        max_path = _cgroup(tmp_path / "v2", "3840\n", "117\n")
        ceiling = read_pids_ceiling((max_path,))
        assert ceiling == PidsCeiling(limit=3840, current=117, path=max_path)

    def test_falls_back_to_the_v1_file(self, tmp_path: Path) -> None:
        v1 = _cgroup(tmp_path / "pids", "4352\n")
        ceiling = read_pids_ceiling((tmp_path / "absent" / "pids.max", v1))
        assert ceiling is not None
        assert ceiling.limit == 4352
        assert ceiling.path == v1

    def test_no_limit_returns_none(self, tmp_path: Path) -> None:
        assert read_pids_ceiling((_cgroup(tmp_path, "max\n"),)) is None

    def test_no_file_returns_none(self, tmp_path: Path) -> None:
        assert read_pids_ceiling((tmp_path / "pids.max",)) is None

    def test_unreadable_use_returns_none(self, tmp_path: Path) -> None:
        assert read_pids_ceiling((_cgroup(tmp_path, "3840\n", "\n"),)) is None


class TestCheckPidsCeiling:
    _PATH = Path("/sys/fs/cgroup/pids.max")

    def _ceiling(self, limit: int, current: int = 40) -> PidsCeiling:
        return PidsCeiling(limit=limit, current=current, path=self._PATH)

    def test_the_need_covers_the_measured_peaks(self) -> None:
        """Four Pro actor-seed workers on 24 CPUs peaked at 308 threads for one, 1,162 for all four."""
        assert worker_thread_need(24) >= 308
        assert 4 * worker_thread_need(24) >= 1162

    def test_the_part_per_cpu_covers_gzservers_threads(self) -> None:
        """gzserver held 111 threads on 24 CPUs and 135 on 32."""
        assert worker_thread_need(32) - worker_thread_need(24) >= 135 - 111

    def test_a_pool_that_fits_passes(self) -> None:
        need = worker_thread_need(32)
        check_pids_ceiling(4, self._ceiling(40 + 4 * need), 32)

    def test_a_pool_past_the_limit_names_both_numbers(self) -> None:
        need = worker_thread_need(32)
        with pytest.raises(ValueError) as exc:
            check_pids_ceiling(6, self._ceiling(1800, current=45), 32)
        message = str(exc.value)
        assert "allows 1800 processes and threads (/sys/fs/cgroup/pids.max)" in message
        assert "45 are in use" in message
        assert f"6 workers need about {6 * need}: {need} each on 32 CPUs" in message
        assert "Run with --parallel 5 or lower" in message
        assert "--pids-limit" in message

    def test_room_for_one_worker_says_run_without_parallel(self) -> None:
        with pytest.raises(ValueError, match="Run without --parallel"):
            check_pids_ceiling(2, self._ceiling(worker_thread_need(24) + 100), 24)

    def test_a_single_worker_is_not_checked(self) -> None:
        check_pids_ceiling(1, self._ceiling(10), 24)

    def test_no_limit_passes(self) -> None:
        check_pids_ceiling(8, None, 256)


_MIB = 1024 * 1024


class TestReadCpuBudget:
    @pytest.fixture(autouse=True)
    def twelve_cpus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("simsentry.isolation.usable_cpu_count", lambda: 12)

    def _read(
        self,
        tmp_path: Path,
        cpu_max: str | None = None,
        v1: tuple[str, str] | None = None,
        measured: float | None = None,
    ) -> CpuBudget:
        cpu_max_path = tmp_path / "cpu.max"
        quota_path = tmp_path / "cpu" / "cpu.cfs_quota_us"
        if cpu_max is not None:
            cpu_max_path.write_text(cpu_max)
        if v1 is not None:
            quota_path.parent.mkdir()
            quota_path.write_text(v1[0])
            quota_path.with_name("cpu.cfs_period_us").write_text(v1[1])
        return read_cpu_budget(cpu_max_path, quota_path, probe=lambda: measured)

    def test_no_quota_gives_the_cpus_it_may_run_on(self, tmp_path: Path) -> None:
        assert self._read(tmp_path, "max 100000\n") == CpuBudget(cpus=12, limit="its CPU affinity")
        assert self._read(tmp_path).cpus == 12

    def test_a_lower_v2_quota_wins(self, tmp_path: Path) -> None:
        budget = self._read(tmp_path, "1152000 100000\n")
        assert budget.cpus == pytest.approx(11.52)
        assert budget.limit == f"the container's CPU quota, {tmp_path / 'cpu.max'}"

    def test_a_quota_above_the_cpus_gives_the_cpus(self, tmp_path: Path) -> None:
        assert self._read(tmp_path, "2400000 100000\n").cpus == 12

    def test_a_v1_quota_is_read_without_a_v2_file(self, tmp_path: Path) -> None:
        assert self._read(tmp_path, v1=("350000\n", "100000\n")).cpus == pytest.approx(3.5)
        assert self._read(tmp_path / "none", v1=None).cpus == 12

    def test_a_v1_quota_of_minus_one_sets_none(self, tmp_path: Path) -> None:
        assert self._read(tmp_path, v1=("-1\n", "100000\n")).cpus == 12

    def test_an_unreadable_quota_sets_none(self, tmp_path: Path) -> None:
        assert self._read(tmp_path, "100000\n").cpus == 12

    def test_a_probe_well_under_the_cpus_sets_the_budget(self, tmp_path: Path) -> None:
        """A 300 % quota above the container read 3.06 to 3.09 CPUs on 8, its own cpu.max ``max``."""
        budget = self._read(tmp_path, "max 100000\n", measured=3.0812)
        assert budget == CpuBudget(
            cpus=3.08,
            limit="measured by a 2 s busy loop on each CPU",
            measured_cpus=3.08,
        )

    def test_a_probe_short_by_less_than_the_margin_keeps_the_cpus(self, tmp_path: Path) -> None:
        """A host with no slowdown read 6.91 to 7.97 CPUs on 8, so a small shortfall is noise."""
        budget = self._read(tmp_path, "max 100000\n", measured=10.6)
        assert budget == CpuBudget(cpus=12, limit="its CPU affinity", measured_cpus=10.6)
        assert self._read(tmp_path, "max 100000\n", measured=10.5).cpus == 10.5

    def test_the_margin_counts_from_the_run_s_own_quota(self, tmp_path: Path) -> None:
        budget = self._read(tmp_path, "350000 100000\n", measured=3.1)
        assert budget.cpus == pytest.approx(3.5)
        assert budget.measured_cpus == 3.1
        assert self._read(tmp_path, "350000 100000\n", measured=2.0).cpus == 2.0

    def test_no_reading_keeps_the_files_budget_and_says_so(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simsentry.isolation"):
            assert self._read(tmp_path, "max 100000\n", measured=None).measured_cpus is None
        assert "The CPU probe did not finish" in caplog.text


class TestProbeDeliveredCpus:
    def test_one_loop_on_an_idle_cpu_reads_about_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("simsentry.isolation.usable_cpu_count", lambda: 1)
        delivered = probe_delivered_cpus(0.2)
        assert delivered is not None
        assert 0.2 < delivered <= 1.05

    def test_a_loop_that_cannot_start_reads_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("simsentry.isolation.usable_cpu_count", lambda: 2)
        monkeypatch.setattr("simsentry.isolation.sys.executable", "/nonexistent/python3")
        assert probe_delivered_cpus(0.1) is None

    @pytest.mark.parametrize(
        "child",
        [
            "import time\ntime.sleep(60)\n",
            "import sys, time\nprint('ready', flush=True)\nsys.stdin.read(1)\ntime.sleep(60)\n",
        ],
        ids=["never_ready", "never_reports"],
    )
    def test_a_loop_that_stays_silent_reads_none_by_the_deadline(
        self, child: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.isolation.usable_cpu_count", lambda: 1)
        monkeypatch.setattr("simsentry.isolation._CPU_PROBE_CHILD", child)
        monkeypatch.setattr("simsentry.isolation._CPU_PROBE_WAIT_S", 0.5)
        started = time.monotonic()

        assert probe_delivered_cpus(0.1) is None
        assert time.monotonic() - started < 10


class TestSizeWorkers:
    def test_two_cpus_a_worker_keep_the_count(self) -> None:
        """Four workers on 8 CPUs ran with no error and no step over 60 ms."""
        assert CPUS_PER_WORKER == 2
        assert size_workers(2, CpuBudget(cpus=4, limit="its CPU affinity")) == 2
        assert size_workers(4, CpuBudget(cpus=8, limit="its CPU affinity")) == 4

    def test_a_short_budget_lowers_the_count(self) -> None:
        quota = CpuBudget(cpus=11.52, limit="the container's CPU quota, /sys/fs/cgroup/cpu.max")
        assert size_workers(6, quota) == 5
        assert size_workers(4, CpuBudget(cpus=4, limit="its CPU affinity")) == 2

    def test_never_under_one_worker(self) -> None:
        assert size_workers(4, CpuBudget(cpus=1.2, limit="its CPU affinity")) == 1

    def test_no_budget_keeps_the_count(self) -> None:
        assert size_workers(8, None) == 8

    def test_the_warning_names_both_counts_and_the_budget(self) -> None:
        budget = CpuBudget(
            cpus=3.08,
            limit="measured by a 2 s busy loop on each CPU",
            measured_cpus=3.08,
        )
        assert lowered_workers_text(CpuSizing(requested=4, actual=1, budget=budget)) == (
            "Running 1 Gazebo worker instead of the requested 4: the run has 3.08 usable CPUs "
            "(measured by a 2 s busy loop on each CPU), and each worker needs 2. The suite takes "
            "longer. Give the run more CPUs to run 4 workers."
        )


class TestShmSpace:
    def test_the_need_covers_the_heaviest_measured_seed(self) -> None:
        """One worker held up to 13.75 MiB of /dev/shm on the heaviest shipped seed."""
        assert SHM_BYTES_PER_WORKER >= 14_081 * 1024

    def test_a_mount_is_read(self, tmp_path: Path) -> None:
        space = read_shm_space(tmp_path)
        assert space is not None
        assert 0 <= space.free <= space.total

    def test_a_missing_mount_is_not_checked(self, tmp_path: Path) -> None:
        assert read_shm_space(tmp_path / "missing") is None
        check_shm_space(8, None)

    def test_workers_that_fit_pass(self) -> None:
        check_shm_space(4, ShmSpace(free=4 * SHM_BYTES_PER_WORKER, total=64 * _MIB))

    def test_docker_default_holds_four_workers_and_names_the_setting_for_eight(self) -> None:
        check_shm_space(4, ShmSpace(free=64 * _MIB, total=64 * _MIB))
        with pytest.raises(ShmSpaceError) as exc:
            check_shm_space(8, ShmSpace(free=64 * _MIB, total=64 * _MIB))
        message = str(exc.value)
        assert "/dev/shm has 64 MiB free of 64 MiB, and 8 workers need about 112 MiB" in message
        assert "14 MiB each, for Fast DDS's shared memory" in message
        assert "A process whose segment does not fit runs over UDP instead. Run with" in message
        assert "Run with --parallel 4 or lower, or raise the container's /dev/shm" in message
        assert "docker run --shm-size=512m" in message
        assert "config.toml" in message

    def test_room_for_one_worker_says_run_without_parallel(self) -> None:
        with pytest.raises(ShmSpaceError, match="Run without --parallel, or raise"):
            check_shm_space(3, ShmSpace(free=20 * _MIB, total=64 * _MIB))

    def test_a_single_worker_without_room_is_refused(self) -> None:
        with pytest.raises(ShmSpaceError) as exc:
            check_shm_space(1, ShmSpace(free=10 * _MIB, total=64 * _MIB))
        message = str(exc.value)
        assert "1 worker needs about 14 MiB" in message
        assert "Raise the container's /dev/shm" in message
        assert "--parallel" not in message


class TestWorkerIsolationModel:
    def test_extra_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            WorkerIsolation(
                worker_id=0,
                work_dir=Path("/tmp/x"),
                ros_domain_id=0,
                gazebo_master_uri="http://localhost:11346",
                display=":99",
                extra_field="nope",
            )


class TestApplyIsolationEnv:
    def test_sets_transport_vars(self) -> None:
        iso = _iso(3)
        env: dict[str, str] = {}
        apply_isolation_env(iso, env)
        assert env["ROS_DOMAIN_ID"] == "3"
        assert env["GAZEBO_MASTER_URI"] == "http://localhost:11349"
        assert env["DISPLAY"] == ":103"
        assert env[PRIVATE_DISPLAY_ENV] == "1"

    def test_touches_nothing_else(self) -> None:
        iso = _iso(1)
        env = {"PATH": "/usr/bin", "HOME": "/root"}
        apply_isolation_env(iso, env)
        assert env["PATH"] == "/usr/bin"
        assert env["HOME"] == "/root"
        assert set(env) == {
            "PATH",
            "HOME",
            "ROS_DOMAIN_ID",
            "GAZEBO_MASTER_URI",
            "DISPLAY",
            PRIVATE_DISPLAY_ENV,
        }

    def test_returns_env(self) -> None:
        iso = _iso(0)
        env: dict[str, str] = {}
        assert apply_isolation_env(iso, env) is env

    def test_keep_display_preserves_inherited_display(self) -> None:
        iso = _iso(2)
        env = {"DISPLAY": ":0"}
        apply_isolation_env(iso, env, keep_display=True)
        assert env["DISPLAY"] == ":0"
        assert PRIVATE_DISPLAY_ENV not in env
        assert env["ROS_DOMAIN_ID"] == "2"
        assert env["GAZEBO_MASTER_URI"] == "http://localhost:11348"

    def test_keep_display_leaves_display_unset(self) -> None:
        iso = _iso(2)
        env: dict[str, str] = {}
        apply_isolation_env(iso, env, keep_display=True)
        assert "DISPLAY" not in env
        assert PRIVATE_DISPLAY_ENV not in env

    def test_defaults_to_os_environ(self) -> None:
        import os

        iso = _iso(7)
        # patch.dict restores os.environ wholesale, including the vars
        # apply_isolation_env adds (monkeypatch.delenv on an absent var
        # registers no undo, so those would leak into later tests).
        with patch.dict(os.environ):
            for var in (
                "ROS_DOMAIN_ID",
                "GAZEBO_MASTER_URI",
                "DISPLAY",
                PRIVATE_DISPLAY_ENV,
            ):
                os.environ.pop(var, None)
            apply_isolation_env(iso)

            assert os.environ["ROS_DOMAIN_ID"] == "7"
            assert os.environ["GAZEBO_MASTER_URI"] == "http://localhost:11353"
            assert os.environ["DISPLAY"] == ":107"
            assert os.environ[PRIVATE_DISPLAY_ENV] == "1"


class TestApplyBlasThreadEnv:
    def test_an_unset_count_becomes_one_thread(self) -> None:
        env: dict[str, str] = {}
        apply_blas_thread_env(env)
        assert env == {BLAS_THREADS_ENV: "1"}

    def test_a_callers_count_is_kept_and_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        env = {BLAS_THREADS_ENV: "8"}
        with caplog.at_level("INFO", logger="simsentry.isolation"):
            apply_blas_thread_env(env)
        assert env == {BLAS_THREADS_ENV: "8"}
        assert "Child processes keep OPENBLAS_NUM_THREADS=8 from the environment" in caplog.text

    def test_a_second_call_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        env: dict[str, str] = {}
        with caplog.at_level("INFO", logger="simsentry.isolation"):
            apply_blas_thread_env(env)
            apply_blas_thread_env(env)
        assert env == {BLAS_THREADS_ENV: "1"}
        assert caplog.text == ""

    def test_defaults_to_os_environ(self) -> None:
        import os

        with patch.dict(os.environ):
            os.environ.pop(BLAS_THREADS_ENV, None)
            apply_blas_thread_env()
            assert os.environ[BLAS_THREADS_ENV] == "1"


class TestRosDomainPlan:
    """The run's domains come from ROS_DOMAIN_ID, one per concurrent scenario from the base up."""

    @pytest.mark.parametrize(
        ("env", "expected"),
        [
            ({}, 0),
            ({ROS_DOMAIN_ID_ENV: ""}, 0),
            ({ROS_DOMAIN_ID_ENV: "0"}, 0),
            ({ROS_DOMAIN_ID_ENV: "42"}, 42),
            ({ROS_DOMAIN_ID_ENV: "101"}, 101),
            ({ROS_DOMAIN_ID_ENV: "232"}, 232),
        ],
    )
    def test_reads_a_plain_decimal_and_defaults_to_zero(self, env: dict, expected: int) -> None:
        assert read_ros_domain_id(env) == expected

    @pytest.mark.parametrize(
        "value",
        ["042", "0x2A", "abc", "-1", "42abc", "+42", "4 2", " 42 ", "42\n", "0 ", "   ", "\t"],
    )
    def test_refuses_every_form_ros_2_could_read_differently(self, value: str) -> None:
        """A leading zero is octal to rcl and rcl refuses "0 ", so one text must never mean two domains."""
        with pytest.raises(RosDomainError, match="is not a plain decimal number") as info:
            read_ros_domain_id({ROS_DOMAIN_ID_ENV: value})
        assert repr(value) in str(info.value)
        assert "no sign, prefix, leading zero or space" in str(info.value)
        assert "leading zero as octal" in str(info.value)

    def test_reads_the_process_environment_by_default(self) -> None:
        import os

        with patch.dict(os.environ, {ROS_DOMAIN_ID_ENV: "7"}):
            assert read_ros_domain_id() == 7
            assert plan_ros_domains(2).base == 7

    def test_a_plan_counts_up_from_the_base(self) -> None:
        plan = plan_ros_domains(4, {ROS_DOMAIN_ID_ENV: "42"})
        assert plan == RosDomainPlan(base=42, count=4)
        assert [plan.domain(i) for i in range(4)] == [42, 43, 44, 45]
        assert plan.highest == 45

    @pytest.mark.parametrize(
        ("base", "count"),
        [(0, 102), (101, 1), (100, 2), (215, 18), (215, 1), (232, 1), (229, 4)],
    )
    def test_a_run_inside_one_safe_range_is_planned(self, base: int, count: int) -> None:
        plan = plan_ros_domains(count, {ROS_DOMAIN_ID_ENV: str(base)})
        assert (plan.base, plan.highest) == (base, base + count - 1)

    def test_one_scenario_outside_the_safe_ranges_names_both_ranges(self) -> None:
        with pytest.raises(RosDomainError) as info:
            plan_ros_domains(1, {ROS_DOMAIN_ID_ENV: "150"})
        text = str(info.value)
        assert text == (
            "ROS_DOMAIN_ID=150 is outside the domains the run uses. The run uses only the "
            "domains the ROS 2 docs call safe from Linux's default ephemeral port range "
            "(32768 to 60999): 0 to 101 and 215 to 232. Set ROS_DOMAIN_ID between 0 and 101 "
            "or between 215 and 232."
        )

    @pytest.mark.parametrize("base", [102, 214, 233])
    def test_each_domain_outside_the_safe_ranges_is_refused(self, base: int) -> None:
        with pytest.raises(RosDomainError, match=f"ROS_DOMAIN_ID={base} is outside the domains"):
            plan_ros_domains(1, {ROS_DOMAIN_ID_ENV: str(base)})

    def test_a_pool_past_the_lower_range_names_the_domains_and_both_fixes(self) -> None:
        with pytest.raises(RosDomainError) as info:
            plan_ros_domains(3, {ROS_DOMAIN_ID_ENV: "100"})
        text = str(info.value)
        assert text.startswith(
            "ROS_DOMAIN_ID=100 with 3 concurrent scenarios (--parallel) would use "
            "domains 100 to 102, and 102 is outside the domains the run uses. "
        )
        assert "0 to 101 and 215 to 232" in text
        assert text.endswith(
            "Set ROS_DOMAIN_ID between 0 and 99 or between 215 and 230, or run --parallel 2."
        )

    def test_a_pool_past_the_upper_range_names_the_fewer_workers_that_fit(self) -> None:
        with pytest.raises(RosDomainError) as info:
            plan_ros_domains(4, {ROS_DOMAIN_ID_ENV: "230"})
        text = str(info.value)
        assert "would use domains 230 to 233, and 233 is outside" in text
        assert text.endswith(
            "Set ROS_DOMAIN_ID between 0 and 98 or between 215 and 229, or run --parallel 3."
        )

    def test_a_pool_whose_base_lies_between_the_ranges_names_only_the_base(self) -> None:
        with pytest.raises(RosDomainError) as info:
            plan_ros_domains(2, {ROS_DOMAIN_ID_ENV: "214"})
        text = str(info.value)
        assert "would use domains 214 to 215, and 214 is outside" in text
        assert text.endswith("Set ROS_DOMAIN_ID between 0 and 100 or between 215 and 231.")

    def test_a_pool_wider_than_the_upper_range_is_sent_to_the_lower_one(self) -> None:
        with pytest.raises(RosDomainError) as info:
            plan_ros_domains(20, {ROS_DOMAIN_ID_ENV: "220"})
        assert str(info.value).endswith("Set ROS_DOMAIN_ID between 0 and 82, or run --parallel 13.")

    def test_a_pool_wider_than_every_range_never_names_a_negative_base(self) -> None:
        with pytest.raises(RosDomainError) as at_zero:
            plan_ros_domains(103, {})
        assert str(at_zero.value).endswith("Run --parallel 102.")
        with pytest.raises(RosDomainError) as at_150:
            plan_ros_domains(103, {ROS_DOMAIN_ID_ENV: "150"})
        assert str(at_150.value).endswith("Run --parallel 102 or lower with ROS_DOMAIN_ID unset.")
        with pytest.raises(RosDomainError) as at_one:
            plan_ros_domains(102, {ROS_DOMAIN_ID_ENV: "1"})
        assert str(at_one.value).endswith("Set ROS_DOMAIN_ID to 0, or run --parallel 101.")

    def test_an_unreadable_value_is_refused_before_the_ranges(self) -> None:
        with pytest.raises(RosDomainError, match="is not a plain decimal number"):
            plan_ros_domains(1, {ROS_DOMAIN_ID_ENV: "042"})

    def test_a_count_below_one_is_a_programming_error(self) -> None:
        with pytest.raises(ValueError, match="count must be at least 1"):
            plan_ros_domains(0, {})

    def test_domains_lists_every_domain_from_the_base(self) -> None:
        plan = plan_ros_domains(4, {ROS_DOMAIN_ID_ENV: "70"})
        assert plan.domains == [70, 71, 72, 73]
        assert plan.domains == [plan.domain(i) for i in range(4)]
        assert plan.highest == 73

    def test_extra_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            RosDomainPlan(base=0, count=1, stride=2)  # type: ignore[call-arg]

    def test_the_worker_guard_checks_the_same_ranges(self) -> None:
        assert (
            compute_worker_isolation(3, base_dir=_BASE_DIR, base_domain_id=215).ros_domain_id == 218
        )
        with pytest.raises(ValueError, match="ros_domain_id 102 is outside the safe domains"):
            compute_worker_isolation(1, base_dir=_BASE_DIR, base_domain_id=101)


class TestRosDomainEnvironment:
    """A copy of an environment on one domain, for the subprocesses that serve a worker or an env."""

    def test_sets_the_domain_on_a_copy(self) -> None:
        source = {"PATH": "/opt/ros/bin", ROS_DOMAIN_ID_ENV: "0"}

        env = ros_domain_environment(73, source)

        assert env == {"PATH": "/opt/ros/bin", ROS_DOMAIN_ID_ENV: "73"}
        assert source[ROS_DOMAIN_ID_ENV] == "0"

    def test_copies_this_process_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SIMSENTRY_TEST_MARKER", "x")
        monkeypatch.delenv(ROS_DOMAIN_ID_ENV, raising=False)

        env = ros_domain_environment(5)

        assert env["SIMSENTRY_TEST_MARKER"] == "x"
        assert env[ROS_DOMAIN_ID_ENV] == "5"
        assert ROS_DOMAIN_ID_ENV not in os.environ
