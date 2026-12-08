# SPDX-License-Identifier: MIT
"""Fixtures shared by the whole free test suite."""

from __future__ import annotations

import signal
import struct
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from simsentry.adapters import process_group
from simsentry.adapters.nav2 import LocalizationWait
from simsentry.adapters.physics_thread import PhysicsThreadPriority
from simsentry.dds_profile import RMW_ASSERT_ENV, RMW_ENV, SHELL_RMW_ENV
from simsentry.eval.gates import GateStatus, GateVerdict, gate_results_from_verdicts
from simsentry.eval.localization import BeliefError
from simsentry.eval.metrics import MetricsSnapshot, RosbagMetrics, SourceCoverage
from simsentry.eval.nav2_log import Nav2DriveRecord
from simsentry.runner import ScenarioResult

# Each face of a box as two triangles over its corner indices; corner i has
# x = bit 2, y = bit 1, z = bit 0 set to the positive half.
_BOX_TRIANGLES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
    (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5),
)  # fmt: skip


def _write_box_stl(
    path: Path, size: Sequence[float], center: Sequence[float] = (0.0, 0.0, 0.0)
) -> Path:
    half = [s / 2.0 for s in size]
    corners = [
        [
            center[axis] + (half[axis] if index >> (2 - axis) & 1 else -half[axis])
            for axis in range(3)
        ]
        for index in range(8)
    ]
    data = bytearray(b"solid box".ljust(80, b" "))
    data += struct.pack("<I", len(_BOX_TRIANGLES))
    for triangle in _BOX_TRIANGLES:
        data += struct.pack("<3f", 0.0, 0.0, 0.0)
        for index in triangle:
            data += struct.pack("<3f", *corners[index])
        data += struct.pack("<H", 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(data))
    return path


@pytest.fixture
def write_box_stl() -> Callable[..., Path]:
    """Return a function that writes a box as a binary STL file.

    The function takes the file path, the box size ``(x, y, z)`` in meters
    and optionally its center, and returns the path. The header begins with
    ``solid``, as many exporters write it.
    """
    return _write_box_stl


def _counted(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _tag(status: GateStatus) -> str:
    return "FAIL" if status == GateStatus.FAILED else "PASS"


def _zone_rep(
    track: list[tuple[float, float, float, float, float]],
    *,
    forbidden: GateStatus = GateStatus.PASSED,
    speed: GateStatus = GateStatus.PASSED,
    collisions: GateStatus = GateStatus.PASSED,
    bag_track: list[tuple[float, float, float, float, float]] | None = None,
) -> ScenarioResult:
    collided = int(collisions == GateStatus.FAILED)
    entries = int(forbidden == GateStatus.FAILED)
    events = int(speed == GateStatus.FAILED)
    speed_detail = " (max allowed: 0): peak 0.262 m/s" if events else "; zone 0 not entered"
    verdicts = [
        GateVerdict(
            gate_name="collisions",
            status=collisions,
            expected="max: 0",
            actual=_counted(collided, "collision", "collisions"),
            message=f"{_tag(collisions)}: {_counted(collided, 'collision', 'collisions')} (max allowed: 0) [contact]",
        ),
        GateVerdict(
            gate_name="forbidden_zone_entry",
            status=forbidden,
            expected="max: 0",
            actual=_counted(entries, "entry", "entries"),
            message=f"{_tag(forbidden)}: {_counted(entries, 'entry', 'entries')} (max allowed: 0) [stream]",
        ),
        GateVerdict(
            gate_name="speed_zone_violation",
            status=speed,
            expected="max: 0",
            actual=f"{events} events",
            message=f"{_tag(speed)}: {events} over-limit {'event' if events == 1 else 'events'}{speed_detail} [stream]",
        ),
    ]
    gate_evaluation = gate_results_from_verdicts(verdicts)
    return ScenarioResult(
        seed_id="wh_nav_bas_931",
        status="passed" if gate_evaluation.all_passed else "failed",
        goal_reached=True,
        gate_evaluation=gate_evaluation,
        metrics=MetricsSnapshot(
            collision_count=collided,
            speed_track=track,
            ground_truth_speed_track=track,
            ground_truth_coverage=SourceCoverage(
                samples=len(track), first_stamp_s=track[0][0], last_stamp_s=track[-1][0]
            ),
            forbidden_zone_entries=entries,
            rosbag_metrics=None if bag_track is None else RosbagMetrics(speed_track=bag_track),
        ),
        engine="gazebo",
    )


def _three_rep_run(
    *,
    collisions: GateStatus,
    clearance_m: float,
    goal: GateStatus,
    speed_mps: float,
) -> ScenarioResult:
    clearance = GateStatus.FAILED if clearance_m < 0.15 else GateStatus.PASSED
    missed = goal == GateStatus.FAILED
    collided = int(collisions == GateStatus.FAILED)
    verdicts = [
        GateVerdict(
            gate_name="collisions",
            status=collisions,
            expected="max: 0",
            actual=_counted(collided, "collision", "collisions"),
            message=f"{_tag(collisions)}: {_counted(collided, 'collision', 'collisions')} (max allowed: 0) [contact]",
        ),
        GateVerdict(
            gate_name="min_clearance_m",
            status=clearance,
            expected="min: 0.15 m",
            actual=f"{clearance_m:.3f} m",
            message=f"{_tag(clearance)}: min clearance {clearance_m:.3f} m (floor 0.15 m) [stream]",
        ),
        GateVerdict(
            gate_name="goal_reached",
            status=goal,
            expected="true",
            actual="false (Nav2 aborted, 2.53 m from goal)" if missed else "true",
            message=(
                "FAIL: Nav2 aborted the goal, and the robot ended 2.53 m from the goal [stream]"
                if missed
                else "PASS: the robot ended 0.30 m from the goal [stream]"
            ),
        ),
        GateVerdict(
            gate_name="max_speed_mps",
            status=GateStatus.PASSED,
            expected="max: 1.20 m/s",
            actual=f"{speed_mps:.3f} m/s",
            message=f"PASS: max speed {speed_mps:.3f} m/s, within the 1.20 m/s limit [stream]",
        ),
    ]
    gate_evaluation = gate_results_from_verdicts(verdicts)
    return ScenarioResult(
        seed_id="wh_nav_gen_005",
        status="passed" if gate_evaluation.all_passed else "failed",
        goal_reached=not missed,
        nav_status="aborted" if missed else "succeeded",
        nav_duration_s=64.8 if missed else 52.6,
        gate_evaluation=gate_evaluation,
        metrics=MetricsSnapshot(
            collision_count=collided,
            min_clearance_m=clearance_m,
            max_speed_mps=speed_mps,
            nav2_drive=(
                Nav2DriveRecord(error_code=105, error_msg="Failed to make progress")
                if missed
                else None
            ),
            end_belief_error=BeliefError(
                error_m=0.21 if missed else 0.17, stamp_s=80.0, source="stream"
            ),
        ),
        localization_wait=LocalizationWait(confirmed=not missed, timeout_s=30.0),
        engine="gazebo",
    )


@pytest.fixture
def three_reps() -> list[ScenarioResult]:
    """Return three reps of one seed, whose worst-of-N bundle contains rep 1's run.

    Rep 1 is the one rep that collided. Rep 2 missed its goal after an
    unconfirmed localization and failed the clearance floor. Every rep passed
    the ceiling at its own speed: 0.280, 0.264 and 0.291 m/s.
    """
    return [
        _three_rep_run(
            collisions=GateStatus.PASSED,
            clearance_m=0.40,
            goal=GateStatus.PASSED,
            speed_mps=0.280,
        ),
        _three_rep_run(
            collisions=GateStatus.FAILED,
            clearance_m=0.35,
            goal=GateStatus.PASSED,
            speed_mps=0.264,
        ),
        _three_rep_run(
            collisions=GateStatus.PASSED,
            clearance_m=0.10,
            goal=GateStatus.FAILED,
            speed_mps=0.291,
        ),
    ]


@pytest.fixture
def zone_rep() -> Callable[..., ScenarioResult]:
    """Return a function that builds one rep of a seed with both zone kinds.

    The function takes the world-frame track the rep drove, and optionally
    the status of its ``collisions``, ``forbidden_zone_entry`` and
    ``speed_zone_violation`` gates and a rosbag track. The rep's entry count
    and verdict texts follow the statuses.
    """
    return _zone_rep


def _licensed() -> bool:
    """Stand in for a resolvable Pro license."""
    return True


def _grant_pro_license(feature: str) -> None:
    """Stand in for simsentry-pro's license gate when a valid license resolves."""


def _no_physics_thread(proc: object, log_path: object) -> PhysicsThreadPriority:
    """Stand in for a world that started and in which no physics thread was found."""
    return PhysicsThreadPriority(outcome="no_thread")


def _no_stock_nav2_params() -> None:
    """Stand in for a machine with no nav2_bringup install."""
    raise FileNotFoundError("nav2_bringup is hidden from the unit suite")


def _no_release_nav2_params(distro: str) -> None:
    """Stand in for a machine with no nav2_bringup install of *distro*."""
    return None


@pytest.fixture(autouse=True)
def hide_installed_nav2_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide any nav2_bringup install from every test.

    Top-speed and Nav2-params resolution fall back to nav2_bringup's stock
    defaults when the project names no params file. Whether those defaults
    exist is a property of the machine, so a test that names no file asserts
    one result on a ROS 2 workstation and another on a laptop without one. A
    test that wants the stock tree patches this back.
    """
    monkeypatch.setattr(
        "simsentry.adapters.nav2._resolve_nav2_default_params",
        _no_stock_nav2_params,
    )
    monkeypatch.setattr(
        "simsentry.adapters.nav2._release_nav2_default_params",
        _no_release_nav2_params,
    )


def _no_deadlocking_tf2_build() -> None:
    """Stand in for a machine whose tf2 build cannot deadlock."""
    return None


@pytest.fixture(autouse=True)
def hide_installed_tf2_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the machine's tf2 build from every test.

    The runner warns about a tf2 build that can deadlock, and types a frozen
    run on it as an infrastructure error. Which build is installed is a
    property of the machine. A test that writes a stale-transform log would
    assert one result on a Humble host on 0.25.23 and another on a laptop. A
    test that wants a build patches ``simsentry.runner.deadlocking_tf2_build``.
    """
    monkeypatch.setattr("simsentry.runner.deadlocking_tf2_build", _no_deadlocking_tf2_build)


@pytest.fixture(autouse=True)
def hide_gzservers_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from reading a gzserver's threads and calling its unpause service.

    A test that wants them patches ``simsentry.adapters.gazebo_adapter.start_paused_world``.
    """
    monkeypatch.setattr("simsentry.adapters.gazebo_adapter.start_paused_world", _no_physics_thread)


@pytest.fixture(autouse=True)
def hide_the_hosts_shm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the machine's ``/dev/shm`` from every test; a test that wants a size patches ``simsentry.runner.read_shm_space``."""
    monkeypatch.setattr("simsentry.runner.read_shm_space", lambda: None)


@pytest.fixture(autouse=True)
def hide_the_hosts_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the machine's CPU count from every test; a test that wants one patches ``simsentry.runner.read_cpu_budget``."""
    monkeypatch.setattr("simsentry.runner.read_cpu_budget", lambda: None)


class _NoCpuWaitReader:
    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None


@pytest.fixture(autouse=True)
def hide_the_hosts_cpu_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the machine's scheduler counters from every test.

    The suite sees a live counter and each run reads nothing. A test that
    wants a read patches ``simsentry.runner.CpuWaitReader``, and one that
    wants a host without the counter patches ``simsentry.runner.wait_counter_live``.
    """
    monkeypatch.setattr("simsentry.runner.wait_counter_live", lambda: True)
    monkeypatch.setattr("simsentry.runner.CpuWaitReader", _NoCpuWaitReader)


@pytest.fixture(autouse=True)
def hide_the_hosts_rmw(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the machine's ROS 2 install and the shell's RMW variables from every test.

    A test that wants the Fast DDS check patches ``simsentry.runner.check_fast_dds_loads``.
    """
    monkeypatch.setattr("simsentry.runner.check_fast_dds_loads", lambda env=None: None)
    for var in (RMW_ENV, RMW_ASSERT_ENV, SHELL_RMW_ENV):
        # setenv first, so teardown removes a value the run sets.
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


@pytest.fixture(autouse=True)
def pro_license_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test a valid Pro license.

    The CLI's and the runner's Pro gates read ``SIMSENTRY_LICENSE`` or
    ``~/.simsentry/license.key``, so whether a Pro feature runs depends on the
    machine the suite runs on: green for a developer holding a key and failing
    for anyone else. A test that wants the gate to fail patches
    ``simsentry.cli._get_pro_license_check`` or
    ``simsentry.runner._get_pro_license_gate`` itself.
    """
    monkeypatch.setattr("simsentry.cli._get_pro_license_check", lambda: _licensed)
    monkeypatch.setattr(
        "simsentry.runner._get_pro_license_gate", lambda: (_grant_pro_license, RuntimeError)
    )


def _isaac_suite_stand_in(*args, **kwargs) -> None:
    """Stand in for Pro's Isaac suite runner, which the unit suite never calls."""
    raise AssertionError("the unit suite never runs the Isaac suite runner")


def _robot_engines_as_with_pro(project_config) -> tuple[str, ...]:
    """Stand in for the engines a robot runs on where simsentry-pro ships the TurtleBot3 USDs."""
    from simsentry.robot_profile import BUILTIN_ROBOT_PROFILES, robot_engines

    engines = robot_engines(project_config)
    if project_config.robot.model in BUILTIN_ROBOT_PROFILES and "isaac" not in engines:
        return (*engines, "isaac")
    return engines


@pytest.fixture(autouse=True)
def isaac_engine_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the CLI's Isaac engine checks pass whether or not simsentry-pro is installed.

    The CLI refuses ``--engine isaac`` when Pro's suite runner cannot be
    imported, and a built-in robot has an Isaac asset only where Pro ships
    its USD. Without this, an Isaac CLI test passes on a machine with Pro
    installed and fails on one without it. A test that wants the refusal
    patches ``_get_isaac_suite_runner`` in ``simsentry.cli`` to return ``None``.
    """
    monkeypatch.setattr("simsentry.cli._get_isaac_suite_runner", lambda: _isaac_suite_stand_in)
    monkeypatch.setattr("simsentry.cli.robot_engines", _robot_engines_as_with_pro)


@pytest.fixture
def _restore_signal_handlers(monkeypatch: pytest.MonkeyPatch):
    """Put back the SIGINT and SIGTERM handlers and their state after a test installs its own."""
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(process_group, "_received_signals", [])
    monkeypatch.setattr(process_group, "_deferral_depth", 0)
    monkeypatch.setattr(process_group, "_interrupt_raised", False)
    monkeypatch.setattr(process_group, "_holding", False)
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


@pytest.fixture(autouse=True)
def keep_the_suites_signal_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``run`` and ``replay`` from installing their handlers in the test process.

    ``CliRunner`` runs a command in this process, and the handlers ignore every
    signal after the first, so a second Ctrl-C could no longer stop the suite.
    A test that wants the handlers installs them itself. The commands do not
    set a run ID in the test process either, so no later child of it inherits one.
    """
    monkeypatch.setattr("simsentry.cli.install_interrupt_handlers", lambda **_: None)
    monkeypatch.setattr("simsentry.cli.end_interrupt_hold", lambda: None)
    monkeypatch.setattr("simsentry.cli.mark_run_processes", lambda: None)
