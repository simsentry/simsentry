# SPDX-License-Identifier: MIT
"""Tests for the drive preflight (``adapters/drive_preflight``).

The pure evaluators are exercised directly. The probe itself runs against
:class:`_SimulatedRobot`, which stands in for the ROS 2 side of the probe:
it integrates a robot's motion on a sim clock, publishes stamped ``/odom``
documents and echoes a command on ``/cmd_vel`` once its publisher has been
discovered. No ROS 2 stack is required.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters.drive_preflight import (
    DRIVE_PROBE_CMD_VEL_LOG_NAME,
    DRIVE_PROBE_ODOM_LOG_NAME,
    GAZEBO_DRIVE_HINTS,
    PROBE_FORWARD_SPEED_MPS,
    YAW_PROBE_RATES_RADPS,
    _IDLE_DRIFT_DECIMALS,
    DrivePreflightOutcome,
    DriveProbeReaderExited,
    DriveProbeRecord,
    _DriveProbe,
    DriveState,
    Displacement,
    HeldStop,
    IdleDrift,
    OdomSample,
    _ProbeIO,
    StartOffset,
    classify_no_motion,
    describe_idle_drift,
    displacement,
    evaluate_backward_motion,
    evaluate_drive_motion,
    evaluate_idle_drift,
    evaluate_turn_level,
    fill_start_offset,
    measure_idle_drift,
    measure_turn_rate,
    net_displacement,
    parse_odom_sample,
    parse_twist_command,
    probe_drive,
    read_start_pose,
    START_POSE_READ_FAILED,
    StartPoseReadError,
    twist_yaml,
)
from simsentry.adapters.sim_wait import (
    SimulatorStoppedError,
    SimWaitRecord,
    simulator_stopped_text,
)

_MOD = "simsentry.adapters.drive_preflight"


def _odom_echo(t: float, x: float, y: float, yaw: float) -> str:
    """Build one ``ros2 topic echo /odom --no-arr`` document."""
    sec = int(t)
    nanosec = int(round((t - sec) * 1e9))
    return (
        "header:\n"
        "  stamp:\n"
        f"    sec: {sec}\n"
        f"    nanosec: {nanosec}\n"
        "  frame_id: odom\n"
        "child_frame_id: base_footprint\n"
        "pose:\n"
        "  pose:\n"
        "    position:\n"
        f"      x: {x}\n"
        f"      y: {y}\n"
        "      z: 0.008\n"
        "    orientation:\n"
        "      x: 0.0\n"
        "      y: 0.0\n"
        f"      z: {math.sin(yaw / 2.0)}\n"
        f"      w: {math.cos(yaw / 2.0)}\n"
        "  covariance: '<array type: double[36]>'\n"
        "twist:\n"
        "  twist:\n"
        "    linear:\n"
        "      x: 0.0\n"
        "      y: 0.0\n"
        "      z: 0.0\n"
        "    angular:\n"
        "      x: 0.0\n"
        "      y: 0.0\n"
        "      z: 0.0\n"
        "  covariance: '<array type: double[36]>'\n"
    )


def _twist_echo(linear_x: float, angular_z: float) -> str:
    """Build one ``ros2 topic echo /cmd_vel`` document."""
    return (
        "linear:\n"
        f"  x: {linear_x}\n"
        "  y: 0.0\n"
        "  z: 0.0\n"
        "angular:\n"
        "  x: 0.0\n"
        "  y: 0.0\n"
        f"  z: {angular_z}\n"
    )


class _Publisher:
    def __init__(self, command: tuple[float, float], discovered_at_s: float) -> None:
        self.command = command
        self.discovered_at_s = discovered_at_s
        self.robot_extra_s = 0.0
        self.ended = False


class _Control:
    """The probe's second reader, simulated: it has a message once the robot's readers receive messages."""

    def __init__(self, robot: "_SimulatedRobot") -> None:
        self._robot = robot
        self._started = robot.wall
        self._t = robot.t

    def heard(self) -> bool:
        robot = self._robot
        after = robot.control_heard_after_s
        if after is None or robot.wall < robot.readers_held_until_s:
            return False
        return robot.wall - self._started >= after and robot.t > self._t

    def exit_text(self) -> str | None:
        return None

    def stop(self) -> None:
        self._robot.controls_stopped += 1


class _SimulatedRobot:
    """The probe's ROS 2 side, simulated: a robot, its odometry and the command topic.

    Args:
        forward_gain: Measured forward speed per commanded m/s (negative
            drives against the command, zero holds the robot).
        turn_floor_radps: Commanded turn rate below which the robot does not turn.
        turn_gain: Measured turn rate per commanded rad/s above the floor.
        drift_mps: Planar ``(vx, vy)`` motion the robot adds to every command.
        drift_until_s: Sim time the drift stops at, or ``None`` for a drift
            that never stops.
        yaw_drift_radps: Yaw motion with nothing commanded.
        discovery_s: Wall seconds before a new publisher's command reaches
            the ``/cmd_vel`` echo.
        robot_lag_s: Further wall seconds before it reaches the robot, which
            holds its previous command until then.
        echo_commands: Whether commands appear on the ``/cmd_vel`` stream.
        odom_documents: Replace the odometry stream: ``"silent"`` publishes
            nothing, ``"unparseable"`` publishes documents without a stamp.
        sim_rate: Sim seconds per wall second, zero for a stalled clock.
        odom_exit: What the ``/odom`` reader's exit reads as once it has
            exited, or ``None`` for a reader that never exits.
        odom_exit_at_s: Wall seconds at which that reader exits. It
            records nothing from then on.
        command_exit: What the ``/cmd_vel`` reader's exit reads as. A
            reader given one has exited from the start and records nothing.
    """

    ODOM_HZ = 50.0

    def __init__(
        self,
        *,
        forward_gain: float = 1.0,
        turn_floor_radps: float = 0.0,
        turn_gain: float = 1.0,
        drift_mps: tuple[float, float] = (0.0, 0.0),
        drift_until_s: float | None = None,
        yaw_drift_radps: float = 0.0,
        discovery_s: float = 0.3,
        robot_lag_s: float = 0.0,
        echo_commands: bool = True,
        odom_documents: str = "normal",
        sim_rate: float = 1.0,
        start_yaw: float = 0.0,
        odom_exit: str | None = None,
        odom_exit_at_s: float = 0.0,
        command_exit: str | None = None,
    ) -> None:
        self.forward_gain = forward_gain
        self.turn_floor_radps = turn_floor_radps
        self.turn_gain = turn_gain
        self.drift_mps = drift_mps
        self.drift_until_s = drift_until_s
        self.yaw_drift_radps = yaw_drift_radps
        self.discovery_s = discovery_s
        self.robot_lag_s = robot_lag_s
        self.echo_commands = echo_commands
        self.odom_documents = odom_documents
        self.sim_rate = sim_rate
        self.odom_exit = odom_exit
        self.odom_exit_at_s = odom_exit_at_s
        self.command_exit = command_exit
        self.wall = 0.0
        self.t = 100.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = start_yaw
        self.command = (0.0, 0.0)
        self.publishers: list[_Publisher] = []
        self.started = False
        self.closed = False
        self.control_heard_after_s: float | None = 0.0
        self.readers_held_until_s = 0.0
        self.controls_started = 0
        self.controls_stopped = 0
        self._odom: list[str] = []
        self._commands: list[str] = []
        self._odom_accumulator = 0.0

    def start(self) -> None:
        self.started = True

    def read_odom(self) -> list[str]:
        documents, self._odom = self._odom, []
        return documents if self.wall >= self.readers_held_until_s else []

    def read_commands(self) -> list[str]:
        documents, self._commands = self._commands, []
        return documents

    def start_control(self) -> _Control:
        self.controls_started += 1
        return _Control(self)

    def odom_reader_exit(self) -> str | None:
        return self.odom_exit if self.wall >= self.odom_exit_at_s else None

    def command_reader_exit(self) -> str | None:
        return self.command_exit

    def publish(self, linear_x: float, angular_z: float) -> _Publisher:
        publisher = _Publisher((linear_x, angular_z), self.wall + self.discovery_s)
        self.publishers.append(publisher)
        return publisher

    def end(self, publisher: _Publisher) -> None:
        publisher.ended = True

    def close(self) -> None:
        self.closed = True

    def monotonic(self) -> float:
        return self.wall

    def sleep(self, seconds: float) -> None:
        self.wall += seconds
        echoed = [p for p in self.publishers if not p.ended and p.discovered_at_s <= self.wall]
        if self.echo_commands and self.command_exit is None:
            self._commands.extend(_twist_echo(*p.command) for p in echoed)
        applied = [
            p
            for p in self.publishers
            if not p.ended and p.discovered_at_s + self.robot_lag_s + p.robot_extra_s <= self.wall
        ]
        if applied:
            self.command = applied[-1].command
        step = 1.0 / self.ODOM_HZ
        self._odom_accumulator += seconds * self.sim_rate
        while self._odom_accumulator >= step:
            self._odom_accumulator -= step
            self._advance(step)

    @property
    def publish_calls(self) -> int:
        return len(self.publishers)

    def _advance(self, dt: float) -> None:
        linear, angular = self.command
        speed = self.forward_gain * linear
        turn = 0.0 if abs(angular) < self.turn_floor_radps else self.turn_gain * angular
        drifting = self.drift_until_s is None or self.t < self.drift_until_s
        drift_x, drift_y = self.drift_mps if drifting else (0.0, 0.0)
        self.x += (speed * math.cos(self.yaw) + drift_x) * dt
        self.y += (speed * math.sin(self.yaw) + drift_y) * dt
        self.yaw = math.remainder(self.yaw + (turn + self.yaw_drift_radps) * dt, 2.0 * math.pi)
        self.t += dt
        if self.odom_reader_exit() is not None:
            return
        if self.odom_documents == "normal":
            self._odom.append(_odom_echo(self.t, self.x, self.y, self.yaw))
        elif self.odom_documents == "unparseable":
            self._odom.append("pose:\n  pose:\n    position:\n      x: 0.0\n")


class _DriveReadings:
    """A drive state source with fixed readings over a chassis that moves *chassis_step_m* once."""

    def __init__(
        self,
        robot: _SimulatedRobot,
        state: DriveState,
        chassis_moves: bool,
        chassis_step_m: float = 0.05,
    ) -> None:
        self._robot = robot
        self._state = state
        self._chassis_moves = chassis_moves
        self._chassis_step_m = chassis_step_m
        self._readings = 0

    def chassis_pose(self) -> tuple[float, float, float]:
        self._readings += 1
        moved = self._chassis_step_m if self._chassis_moves and self._readings > 1 else 0.0
        return (moved, 0.0, 0.0)

    def drive_response(self) -> DriveState:
        return self._state

    def drive_target(self) -> float | None:
        return self._state.drive_target_radps

    def sim_waits(self) -> list[SimWaitRecord]:
        return []


class _AppliedTarget:
    """A drive state source whose target follows the command the simulated robot applies."""

    def __init__(self, robot: _SimulatedRobot) -> None:
        self._robot = robot

    def chassis_pose(self) -> None:
        return None

    def drive_response(self) -> DriveState:
        return DriveState(drive_target_radps=self.drive_target())

    def drive_target(self) -> float:
        linear, angular = self._robot.command
        return round(abs(linear) + abs(angular), 4)

    def sim_waits(self) -> list[SimWaitRecord]:
        return []


class _RobotClock:
    """The simulated robot's clock, read the way a run reads its simulator's progress."""

    reader_name = "a test clock"

    def __init__(self, robot: _SimulatedRobot) -> None:
        self._robot = robot
        self._last_t = robot.t
        self._last_change = robot.wall

    def sim_now_s(self) -> float:
        if self._robot.t != self._last_t:
            self._last_t = self._robot.t
            self._last_change = self._robot.wall
        return self._robot.t

    def stood_still_s(self) -> float:
        self.sim_now_s()
        return self._robot.wall - self._last_change


class _RealTimeClock:
    """A simulation clock that runs at real time whatever the robot's odometry stamps do."""

    reader_name = "a test clock"

    def __init__(self, robot: _SimulatedRobot) -> None:
        self._robot = robot

    def sim_now_s(self) -> float:
        return self._robot.wall

    def stood_still_s(self) -> float:
        return 0.0


def _slow_reading(past_limit_s: float) -> SimWaitRecord:
    return SimWaitRecord(
        what="a reading of the drive joints",
        ended="done",
        reader="a test clock",
        reading_age_s=0.0,
        limit_s=10.0,
        wall_s=10.0 + past_limit_s,
        sim_s=0.1,
        past_limit_s=past_limit_s,
        longest_still_s=10.0 + past_limit_s,
        still_stretches=1,
        still_sum_s=10.0 + past_limit_s,
        stood_still_s=0.0,
    )


class _SlowTargetReadings:
    """A drive state source whose every drive target reading waited 30 s past its limit."""

    def __init__(self) -> None:
        self._waits: list[SimWaitRecord] = []

    def chassis_pose(self) -> None:
        return None

    def drive_response(self) -> DriveState:
        return DriveState(drive_target_radps=self.drive_target())

    def drive_target(self) -> float:
        self._waits.append(_slow_reading(30.0))
        return 0.0

    def sim_waits(self) -> list[SimWaitRecord]:
        return list(self._waits)


class _StoppedReadings:
    """A drive state source whose drive readings fail because the simulator stopped."""

    def __init__(self) -> None:
        self._waits: list[SimWaitRecord] = []
        self.readings = 0

    def chassis_pose(self) -> None:
        return None

    def drive_response(self) -> DriveState:
        self.readings += 1
        record = _slow_reading(110.0).model_copy(
            update={"ended": "simulator_stopped", "stood_still_s": 120.0}
        )
        self._waits.append(record)
        raise SimulatorStoppedError(simulator_stopped_text(record), record)

    def drive_target(self) -> float | None:
        return self.drive_response().drive_target_radps

    def sim_waits(self) -> list[SimWaitRecord]:
        return list(self._waits)


def _robot_that_stalls_once(stalls, **kwargs) -> _SimulatedRobot:
    """Return a robot whose simulator stands still from the first ``sleep`` call at which *stalls* holds."""
    robot = _SimulatedRobot(**kwargs)

    def sleep(seconds: float, _orig=robot.sleep) -> None:
        if stalls(robot):
            robot.sim_rate = 0.0
        _orig(seconds)

    robot.sleep = sleep  # type: ignore[method-assign]
    return robot


def _turn_commanded(robot: _SimulatedRobot) -> bool:
    return any(p.command[1] != 0.0 for p in robot.publishers)


def _stop_commanded(robot: _SimulatedRobot) -> bool:
    return robot.publish_calls >= 2


def _robot_stopped_until(wall_s: float) -> _SimulatedRobot:
    """Return a robot whose simulator stands still until *wall_s* on the wall clock."""
    robot = _SimulatedRobot(sim_rate=0.0)

    def sleep(seconds: float, _orig=robot.sleep) -> None:
        if robot.wall >= wall_s:
            robot.sim_rate = 1.0
        _orig(seconds)

    robot.sleep = sleep  # type: ignore[method-assign]
    return robot


_ODOM_EXIT = (
    'the /odom subscriber exited with code 1 after printing "xmlrpc.client.Fault: <Fault 1: '
    '"<class \'RuntimeError\'>:!rclpy.ok()">"'
)
_COMMAND_EXIT = "the /cmd_vel subscriber exited with signal SIGSEGV and printed nothing"


def _probe(
    robot: _SimulatedRobot, held_stop: HeldStop | None = None, **kwargs
) -> DrivePreflightOutcome:
    with patch(f"{_MOD}._ProbeIO", return_value=robot):
        return probe_drive(
            work_dir=Path("/tmp/unused"), held_stop=held_stop or HeldStop(), **kwargs
        )


class TestParsing:
    def test_odom_sample_carries_stamp_position_and_yaw(self) -> None:
        sample = parse_odom_sample(_odom_echo(12.34, -2.0, -0.5, 0.7))
        assert sample is not None
        assert sample.t == pytest.approx(12.34)
        assert (sample.x, sample.y) == (-2.0, -0.5)
        assert sample.yaw == pytest.approx(0.7, abs=1e-4)

    def test_odom_without_stamp_is_no_sample(self) -> None:
        text = _odom_echo(1.0, 0.0, 0.0, 0.0).replace("  stamp:\n    sec: 1\n    nanosec: 0\n", "")
        assert parse_odom_sample(text) is None

    def test_twist_command_reads_linear_x_and_angular_z(self) -> None:
        assert parse_twist_command(_twist_echo(0.1, -0.15)) == (0.1, -0.15)

    def test_garbage_is_no_command(self) -> None:
        assert parse_twist_command("hello") is None

    def test_twist_yaml_names_both_components(self) -> None:
        assert twist_yaml(0.1, 0.2) == (
            "{linear: {x: 0.1, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.2}}"
        )


def _samples(points: list[tuple[float, float, float, float]]) -> list[OdomSample]:
    return [OdomSample(*p) for p in points]


class TestIdleDrift:
    def test_drift_is_net_displacement_per_second(self) -> None:
        drift = measure_idle_drift(_samples([(10.0, 0.0, 0.0, 0.0), (12.0, 0.06, 0.08, 0.1)]))
        assert drift is not None
        assert drift.speed_mps == pytest.approx(0.05)
        assert (drift.vx_mps, drift.vy_mps) == (pytest.approx(0.03), pytest.approx(0.04))
        assert drift.yaw_rate_radps == pytest.approx(0.05)
        assert drift.window_s == (10.0, 12.0)

    def test_yaw_drift_unwraps_across_pi(self) -> None:
        drift = measure_idle_drift(
            _samples([(0.0, 0.0, 0.0, 3.1), (1.0, 0.0, 0.0, -3.1), (2.0, 0.0, 0.0, -3.0)])
        )
        assert drift is not None
        assert drift.yaw_rate_radps == pytest.approx((2 * math.pi - 6.1) / 2.0)

    def test_samples_without_span_are_no_reading(self) -> None:
        assert measure_idle_drift(_samples([(1.0, 0.0, 0.0, 0.0)])) is None
        assert measure_idle_drift(_samples([(1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)])) is None

    def test_drift_below_the_command_is_no_refusal(self) -> None:
        drift = IdleDrift(0.061, 0.061, 0.0, 0.0, (0.0, 2.0))
        assert evaluate_idle_drift(drift, 0.1) is None

    def test_drift_at_the_command_is_refused_without_naming_the_spawn_pose(self) -> None:
        outcome = evaluate_idle_drift(IdleDrift(0.1, 0.1, 0.0, 0.0, (0.0, 2.0)), 0.1)
        assert outcome is not None
        assert not outcome.ok
        assert "no drive verdict can be attributed" in outcome.message
        assert "0.100 m/s over 2.0 s of sim time" in outcome.message
        assert "spawn pose" not in outcome.message

    def test_drift_that_rounds_to_the_command_is_refused(self) -> None:
        drift = IdleDrift(0.09996, 0.09996, 0.0, 0.0, (0.0, 2.0))
        assert evaluate_idle_drift(drift, 0.1) is not None


def _drift_record(idle_drift_mps: float, **updates: object) -> DriveProbeRecord:
    return DriveProbeRecord(
        baseline_window_s=(7.7, 9.717),
        idle_drift_mps=idle_drift_mps,
        idle_yaw_drift_radps=-0.0205,
        forward_command_mps=PROBE_FORWARD_SPEED_MPS,
        **updates,
    )


class TestDescribeIdleDrift:
    """The report text for a robot that moves with nothing commanded."""

    def test_drift_at_the_warning_names_speed_yaw_rate_and_window(self) -> None:
        text = describe_idle_drift(_drift_record(0.005), measured=True)
        assert text == (
            "the robot moved at 0.005 m/s and turned at 0.021 rad/s with nothing commanded "
            "(sim time 7.7 to 9.7 s). The run's gate readings can include that motion; "
            "check the asset's wheel and caster contact with the floor"
        )

    def test_drift_before_measurement_does_not_mention_gate_readings(self) -> None:
        text = describe_idle_drift(_drift_record(0.005), measured=False)
        assert text == (
            "the robot moved at 0.005 m/s and turned at 0.021 rad/s with nothing commanded "
            "(sim time 7.7 to 9.7 s); check the asset's wheel and caster contact with the floor"
        )

    def test_start_offset_is_named_when_recorded(self) -> None:
        offset = StartOffset(distance_m=1.4631, heading_rad=-1.849, stamp_s=73.25)
        text = describe_idle_drift(_drift_record(0.0269, start_offset=offset), measured=True)
        assert text is not None
        assert "the robot moved at 0.027 m/s and turned at 0.021 rad/s" in text
        assert ". When measurement began it was 1.46 m and 1.85 rad from the seed start. " in text

    def test_drift_below_the_warning_is_not_described(self) -> None:
        assert describe_idle_drift(_drift_record(0.0049), measured=True) is None

    def test_drift_the_probe_refused_is_not_described_again(self) -> None:
        assert describe_idle_drift(_drift_record(PROBE_FORWARD_SPEED_MPS), measured=True) is None

    @pytest.mark.parametrize("speed_mps", [0.09994, 0.09995, 0.09996])
    def test_drift_near_the_command_is_either_refused_or_described(self, speed_mps: float) -> None:
        drift = IdleDrift(speed_mps, speed_mps, 0.0, 0.0, (0.0, 2.0))
        refused = evaluate_idle_drift(drift, PROBE_FORWARD_SPEED_MPS) is not None
        record = _drift_record(round(speed_mps, _IDLE_DRIFT_DECIMALS))
        described = describe_idle_drift(record, measured=True) is not None
        assert refused != described

    def test_no_record_is_not_described(self) -> None:
        assert describe_idle_drift(None, measured=True) is None


class TestFillStartOffset:
    """The robot's offset from the seed start at the first ground-truth sample."""

    def test_offset_is_read_from_the_first_track_sample(self) -> None:
        track = [(73.25, 4.0, 3.0, -3.0, 0.02), (73.267, 9.0, 9.0, 0.0, 0.02)]
        record = fill_start_offset(_drift_record(0.0), track, (1.0, -1.0, 3.0), label="s")
        assert record is not None
        assert record.start_offset == StartOffset(
            distance_m=5.0, heading_rad=round(2 * math.pi - 6.0, 4), stamp_s=73.25
        )

    def test_empty_track_leaves_the_record_unchanged(self) -> None:
        record = _drift_record(0.0269)
        assert fill_start_offset(record, [], (0.0, 0.0, 0.0), label="s") == record

    def test_no_record_stays_none(self) -> None:
        assert (
            fill_start_offset(None, [(1.0, 0.0, 0.0, 0.0, 0.0)], (0.0, 0.0, 0.0), label="s") is None
        )

    def test_drift_at_the_warning_logs_the_offset(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=_MOD):
            fill_start_offset(
                _drift_record(0.0269),
                [(73.25, 1.2, 0.0, 0.5, 0.0)],
                (0.0, 0.0, 0.0),
                label="bas_018",
            )
        assert (
            "[bas_018] When measurement began the robot was 1.20 m and 0.50 rad from the seed "
            "start, after it moved on its own at 0.027 m/s during the drive probe"
        ) in caplog.text

    def test_settled_robot_logs_nothing(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=_MOD):
            fill_start_offset(
                _drift_record(0.0002), [(73.25, 1.2, 0.0, 0.5, 0.0)], (0.0, 0.0, 0.0), label="s"
            )
        assert caplog.text == ""


class TestReadStartPose:
    """The pose AMCL is given after the probe, read from the engine with three tries."""

    def test_the_first_read_is_returned_and_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.INFO, logger=_MOD):
            pose = read_start_pose(lambda: (1.3, -0.4, 0.05), (1.0, -0.4, 0.0), label="s")
        assert pose == (1.3, -0.4, 0.05)
        assert (
            "[s] AMCL starts at (1.300, -0.400, 0.050 rad), the robot's pose after the drive "
            "probe, 0.300 m and 0.050 rad from the seed start"
        ) in caplog.text

    def test_a_missed_read_is_tried_again(self, caplog: pytest.LogCaptureFixture) -> None:
        answers = iter([None, RuntimeError("no answer"), (2.0, 0.0, 0.0)])

        def read():
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with (
            patch(f"{_MOD}.time.sleep") as m_sleep,
            caplog.at_level(logging.WARNING, logger=_MOD),
        ):
            assert read_start_pose(read, (0.0, 0.0, 0.0), label="s") == (2.0, 0.0, 0.0)
        assert m_sleep.call_count == 2
        assert "[s] Robot pose read 2 failed: no answer" in caplog.text

    def test_three_misses_raise_and_are_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        read = MagicMock(return_value=None)
        with (
            patch(f"{_MOD}.time.sleep") as m_sleep,
            caplog.at_level(logging.ERROR, logger=_MOD),
            pytest.raises(StartPoseReadError) as raised,
        ):
            read_start_pose(read, (0.0, 0.0, 0.0), label="s")
        assert str(raised.value) == START_POSE_READ_FAILED
        assert read.call_count == 3
        assert m_sleep.call_count == 2
        assert f"[s] {START_POSE_READ_FAILED}" in caplog.text

    def test_the_error_names_what_the_last_read_raised(self) -> None:
        read = MagicMock(
            side_effect=[None, RuntimeError("first"), RuntimeError("the /odom subscriber exited")]
        )
        with patch(f"{_MOD}.time.sleep"), pytest.raises(StartPoseReadError) as raised:
            read_start_pose(read, (0.0, 0.0, 0.0), label="s")
        assert str(raised.value) == (
            f"{START_POSE_READ_FAILED}. The last read failed: the /odom subscriber exited"
        )

    def test_a_last_read_without_a_pose_leaves_the_earlier_failure_out(self) -> None:
        read = MagicMock(side_effect=[RuntimeError("first"), None, None])
        with patch(f"{_MOD}.time.sleep"), pytest.raises(StartPoseReadError) as raised:
            read_start_pose(read, (0.0, 0.0, 0.0), label="s")
        assert str(raised.value) == START_POSE_READ_FAILED


class TestDisplacement:
    def test_projects_on_the_reference_heading(self) -> None:
        drift = IdleDrift(0.0, 0.0, 0.0, 0.0, (0.0, 0.0))
        forward, total = net_displacement(
            OdomSample(0.0, 1.0, 1.0, math.pi / 2), OdomSample(1.0, 1.0, 1.05, math.pi / 2), drift
        )
        assert forward == pytest.approx(0.05)
        assert total == pytest.approx(0.05)

    def test_subtracts_the_idle_drift_over_the_elapsed_time(self) -> None:
        drift = IdleDrift(0.02, 0.02, 0.0, 0.0, (0.0, 2.0))
        forward, _ = net_displacement(
            OdomSample(0.0, 0.0, 0.0, 0.0), OdomSample(1.0, 0.03, 0.0, 0.0), drift
        )
        assert forward == pytest.approx(0.01)

    def test_absolute_displacement_keeps_the_drift(self) -> None:
        moved = displacement(OdomSample(0.0, 0.0, 0.0, math.pi), OdomSample(1.0, -0.03, 0.04, 0.0))
        assert moved == Displacement(forward=pytest.approx(0.03), total=pytest.approx(0.05))


def _moved(forward: float, total: float | None = None) -> Displacement:
    return Displacement(forward, abs(forward) if total is None else total)


class TestEvaluateDriveMotion:
    def test_forward_motion_passes(self) -> None:
        outcome = evaluate_drive_motion(_moved(0.02), _moved(0.02))
        assert outcome is not None and outcome.ok

    def test_threshold_boundary_passes(self) -> None:
        outcome = evaluate_drive_motion(_moved(0.015), _moved(0.015))
        assert outcome is not None and outcome.ok

    def test_backward_motion_is_inverted_with_the_engine_hint(self) -> None:
        outcome = evaluate_drive_motion(_moved(-0.03), _moved(-0.03))
        assert outcome is not None and not outcome.ok
        assert "opposite to its commands" in outcome.message
        assert GAZEBO_DRIVE_HINTS.inverted in outcome.message

    def test_off_heading_motion_names_the_drive_geometry(self) -> None:
        outcome = evaluate_drive_motion(_moved(0.001, 0.04), _moved(0.001, 0.04))
        assert outcome is not None and not outcome.ok
        assert "drive geometry" in outcome.message

    def test_no_motion_is_left_to_classification(self) -> None:
        assert evaluate_drive_motion(_moved(0.001, 0.002), _moved(0.05)) is None

    def test_backward_net_of_a_drift_that_slowed_is_no_drive_verdict(self) -> None:
        outcome = evaluate_drive_motion(_moved(-0.019), _moved(0.027))
        assert outcome is not None and not outcome.ok
        assert "opposite to its commands" not in outcome.message
        assert "odom moved +0.027 m along the robot's heading" in outcome.message
        assert "-0.019 m (0.019 m in total) net of the idle drift" in outcome.message
        assert "no drive verdict can be attributed to the robot's commands" in outcome.message
        assert outcome.detail["drive_motion"].endswith("(idle drift decides)")

    def test_backward_motion_with_readings_is_judged_on_them(self) -> None:
        state = DriveState(chassis_forward_m=0.04, wheel_speed_radps=3.0, drive_target_radps=3.0)
        outcome = evaluate_drive_motion(_moved(-0.03), _moved(-0.03), state=state)
        assert outcome is not None and not outcome.ok
        assert "odometry reports the chassis with the opposite sign" in outcome.message

    def test_forward_net_of_a_drift_that_slowed_does_not_pass(self) -> None:
        outcome = evaluate_drive_motion(_moved(0.027), _moved(-0.019))
        assert outcome is not None and not outcome.ok
        assert (
            "The robot's own motion is as large as its response to the command" in outcome.message
        )

    def test_sideways_net_of_a_drift_that_stopped_is_no_geometry_verdict(self) -> None:
        outcome = evaluate_drive_motion(_moved(0.001, 0.05), _moved(0.001, 0.004))
        assert outcome is not None and not outcome.ok
        assert "drive geometry" not in outcome.message
        assert (
            "The robot's own motion is as large as its response to the command" in outcome.message
        )


class TestEvaluateBackwardMotion:
    def test_turning_wheels_under_a_chassis_that_went_backward_name_both_causes(self) -> None:
        state = DriveState(chassis_forward_m=-0.04, wheel_speed_radps=3.0, drive_target_radps=3.0)
        outcome = evaluate_backward_motion(-0.03, state)
        assert not outcome.ok
        assert outcome.message == (
            "odom moved -0.030 m against a forward /cmd_vel command while the drive joints held "
            "a velocity target of 3.00 rad/s, the wheels turned at 3.00 rad/s and the chassis "
            "moved -0.040 m along its heading in ground truth: the robot drives opposite to its "
            "commands, or its body moved against its wheels; "
            f"{GAZEBO_DRIVE_HINTS.inverted}. {GAZEBO_DRIVE_HINTS.held}"
        )
        assert outcome.detail["drive_motion"] == "-0.0300 m (inverted or body against wheels)"

    def test_turning_wheels_without_a_target_reading_name_both_causes(self) -> None:
        state = DriveState(chassis_forward_m=-0.04, wheel_speed_radps=3.0)
        outcome = evaluate_backward_motion(-0.03, state)
        assert "or its body moved against its wheels" in outcome.message
        assert "velocity target" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0300 m (inverted or body against wheels)"

    def test_a_drive_target_alone_names_both_causes(self) -> None:
        outcome = evaluate_backward_motion(-0.03, DriveState(drive_target_radps=3.0))
        assert "while the drive joints held a velocity target of 3.00 rad/s:" in outcome.message
        assert "or its body moved against its wheels" in outcome.message

    def test_chassis_forward_and_odometry_backward_is_the_odometry_sign(self) -> None:
        state = DriveState(chassis_forward_m=0.04, wheel_speed_radps=3.0, drive_target_radps=3.0)
        outcome = evaluate_backward_motion(-0.03, state)
        assert not outcome.ok
        assert "odometry reports the chassis with the opposite sign" in outcome.message
        assert "check the sign of the robot's odometry against its own chassis" in outcome.message
        assert GAZEBO_DRIVE_HINTS.inverted not in outcome.message
        assert "against its wheels" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0300 m (odometry sign)"

    def test_still_chassis_means_odometry_does_not_follow(self) -> None:
        outcome = evaluate_backward_motion(-0.03, DriveState(chassis_forward_m=0.005))
        assert "/odom does not follow the robot's motion" in outcome.message
        assert "opposite to its commands" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0300 m (odometry does not follow)"

    def test_turning_wheels_under_no_drive_target_mean_the_robot_moved_on_its_own(self) -> None:
        state = DriveState(
            chassis_forward_m=-0.0559, wheel_speed_radps=2.1359, drive_target_radps=0.0
        )
        outcome = evaluate_backward_motion(-0.0161, state)
        assert not outcome.ok
        assert "velocity target of 0.00 rad/s, the wheels turned at 2.14 rad/s" in outcome.message
        assert "the robot moved on its own, not by its drive" in outcome.message
        assert "no drive verdict can be attributed to the robot's commands" in outcome.message
        assert "opposite to its commands" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0161 m (moved on its own)"

    def test_still_wheels_under_a_target_name_the_joint_drive(self) -> None:
        state = DriveState(chassis_forward_m=-0.04, wheel_speed_radps=0.0, drive_target_radps=3.0)
        outcome = evaluate_backward_motion(-0.03, state)
        assert "the joint drives do not turn the wheels, and the robot moved on its own" in (
            outcome.message
        )
        assert GAZEBO_DRIVE_HINTS.no_torque in outcome.message
        assert "opposite to its commands" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0300 m (wheels still under a target)"

    def test_still_wheels_without_a_target_reading_mean_the_robot_moved_on_its_own(self) -> None:
        state = DriveState(chassis_forward_m=-0.04, wheel_speed_radps=0.0)
        outcome = evaluate_backward_motion(-0.03, state)
        assert "the robot moved on its own, not by its drive" in outcome.message
        assert "opposite to its commands" not in outcome.message
        assert outcome.detail["drive_motion"] == "-0.0300 m (moved on its own)"

    def test_chassis_backward_without_a_drive_reading_names_an_inverted_drive(self) -> None:
        outcome = evaluate_backward_motion(-0.03, DriveState(chassis_forward_m=-0.04))
        assert outcome.message == (
            "odom moved -0.030 m against a forward /cmd_vel command while the chassis moved "
            "-0.040 m along its heading in ground truth: the robot drives opposite to its "
            f"commands; {GAZEBO_DRIVE_HINTS.inverted}"
        )
        assert outcome.detail["drive_motion"] == "-0.0300 m (inverted)"

    def test_no_readings_keeps_the_odometry_reading_only(self) -> None:
        outcome = evaluate_backward_motion(-0.03, None)
        assert not outcome.ok
        assert outcome.message == (
            "odom moved -0.030 m against a forward /cmd_vel command: the robot drives "
            f"opposite to its commands; {GAZEBO_DRIVE_HINTS.inverted}"
        )


class TestClassifyNoMotion:
    def test_chassis_that_moved_means_odometry_does_not_follow(self) -> None:
        outcome = classify_no_motion(0.0, DriveState(chassis_moved_m=0.05, drive_target_radps=3.0))
        assert "/odom does not follow the robot's motion" in outcome.message

    def test_drive_target_with_turning_wheels_and_a_still_chassis_is_held(self) -> None:
        outcome = classify_no_motion(
            0.0, DriveState(chassis_moved_m=0.0, drive_target_radps=0.81, wheel_speed_radps=0.81)
        )
        assert not outcome.ok
        assert "held in place, not unwired" in outcome.message
        assert "0.81 rad/s" in outcome.message
        assert "robot.spawn_z_offset" in outcome.message
        assert outcome.detail["drive_motion"].endswith("(held)")

    def test_drive_target_without_a_wheel_reading_is_held(self) -> None:
        outcome = classify_no_motion(0.0, DriveState(drive_target_radps=0.81))
        assert "held in place, not unwired" in outcome.message

    def test_drive_target_with_still_wheels_names_the_joint_drive(self) -> None:
        outcome = classify_no_motion(
            0.0,
            DriveState(chassis_moved_m=0.0006, drive_target_radps=3.03, wheel_speed_radps=0.0025),
        )
        assert not outcome.ok
        assert "held a velocity target of 3.03 rad/s and the wheels turned at 0.00 rad/s" in (
            outcome.message
        )
        assert "the joint drives do not turn the wheels" in outcome.message
        assert GAZEBO_DRIVE_HINTS.no_torque in outcome.message
        assert "held in place" not in outcome.message
        assert outcome.detail["drive_motion"].endswith("(wheels still under a target)")

    def test_no_drive_target_is_unwired(self) -> None:
        outcome = classify_no_motion(0.0, DriveState(drive_target_radps=0.0, wheel_speed_radps=2.0))
        assert "received no velocity target" in outcome.message
        assert "is not wired" in outcome.message
        assert "held" not in outcome.message

    def test_turning_wheels_without_a_target_reading_are_held(self) -> None:
        outcome = classify_no_motion(0.0, DriveState(wheel_speed_radps=3.2))
        assert "held in place, not unwired" in outcome.message
        assert "wheels turned at 3.20 rad/s" in outcome.message

    def test_still_wheels_without_a_target_reading_are_unwired_or_without_torque(self) -> None:
        outcome = classify_no_motion(0.0, DriveState(wheel_speed_radps=0.01))
        assert "wheel joints did not turn" in outcome.message
        assert "is not wired, or the wheels get no torque" in outcome.message
        assert GAZEBO_DRIVE_HINTS.unwired in outcome.message
        assert GAZEBO_DRIVE_HINTS.no_torque in outcome.message

    def test_no_reading_says_the_two_cannot_be_told_apart(self) -> None:
        for state in (None, DriveState()):
            outcome = classify_no_motion(0.0, state)
            assert "not wired, or the robot is held in place" in outcome.message
            assert "no wheel reading could tell the two apart" in outcome.message


class TestTurnMeasurement:
    def test_rate_is_net_of_idle_yaw_drift(self) -> None:
        samples = _samples([(t / 10, 0.0, 0.0, 0.2 * t / 10) for t in range(11)])
        assert measure_turn_rate(samples, 0.05) == pytest.approx(0.15)

    def test_rate_unwraps_across_pi(self) -> None:
        samples = _samples([(0.0, 0, 0, 3.0), (0.5, 0, 0, 3.1), (1.0, 0, 0, -3.083)])
        assert measure_turn_rate(samples, 0.0) == pytest.approx(0.2, abs=0.01)

    def test_too_few_samples_are_no_rate(self) -> None:
        assert measure_turn_rate(_samples([(0.0, 0, 0, 0.0), (1.0, 0, 0, 0.1)]), 0.0) is None

    @pytest.mark.parametrize(
        ("ccw", "cw", "level"),
        [
            (0.05, -0.05, "turned"),
            (-0.05, 0.05, "opposite"),
            (0.05, 0.0, "none"),
            (0.001, -0.002, "none"),
        ],
    )
    def test_level_needs_both_directions(self, ccw: float, cw: float, level: str) -> None:
        assert evaluate_turn_level(ccw, cw) == level


class TestProbeDrive:
    def test_healthy_robot_passes_and_records_every_measurement(self) -> None:
        robot = _SimulatedRobot(turn_floor_radps=0.13)
        outcome = _probe(robot)

        assert outcome.ok, outcome.message
        assert "turns in place from 0.15 rad/s" in outcome.message
        record = outcome.record
        assert record is not None
        assert record.idle_drift_mps == pytest.approx(0.0, abs=1e-3)
        assert record.forward_command_mps == PROBE_FORWARD_SPEED_MPS
        assert record.forward_moved_m >= 0.015
        assert record.forward_response_mps == pytest.approx(0.1, abs=0.01)
        assert record.yaw_floor_radps == 0.15
        assert record.yaw_probe_complete
        assert [s.commanded_radps for s in record.yaw_steps] == [0.05, 0.10, 0.15]
        slow = record.yaw_steps[0]
        assert slow.ccw_radps == pytest.approx(0.0, abs=1e-3)
        turned = record.yaw_steps[-1]
        assert turned.ccw_radps == pytest.approx(0.15, abs=0.01)
        assert turned.cw_radps == pytest.approx(-0.15, abs=0.01)
        assert abs(record.heading_offset_rad) <= 0.06
        assert robot.started and robot.closed
        *ended, last = robot.publishers
        assert all(p.ended for p in ended)
        assert last.command == (0.0, 0.0)
        assert not last.ended

    def test_forward_response_is_read_when_the_robot_moves_before_the_echo(self) -> None:
        """A robot that takes the command before the probe's echo shows it has already moved."""
        robot = _SimulatedRobot(robot_lag_s=-0.5)
        robot.ODOM_HZ = 30.0
        outcome = _probe(robot)

        assert outcome.ok, outcome.message
        assert outcome.record is not None
        assert outcome.record.forward_response_mps == pytest.approx(0.1, abs=0.01)

    def test_ramp_goes_up_in_order_and_stops_at_the_first_turn(self) -> None:
        robot = _SimulatedRobot()
        outcome = _probe(robot)
        commands = [p.command for p in robot.publishers]
        assert commands[:5] == [(0.1, 0.0), (0.0, 0.0), (0.0, 0.05), (0.0, 0.0), (0.0, -0.05)]
        assert outcome.record is not None
        assert outcome.record.yaw_floor_radps == 0.05

    def test_robot_that_takes_a_command_late_is_measured_on_its_own_response(self) -> None:
        robot = _SimulatedRobot(turn_floor_radps=0.13, robot_lag_s=1.4)
        outcome = _probe(robot)
        assert outcome.ok, outcome.message
        record = outcome.record
        assert record is not None
        assert record.yaw_floor_radps == 0.15
        turned = record.yaw_steps[-1]
        assert turned.ccw_radps == pytest.approx(0.15, abs=0.01)
        assert turned.cw_radps == pytest.approx(-0.15, abs=0.01)
        assert all(abs(s.ccw_radps) < 0.005 for s in record.yaw_steps[:-1])
        assert abs(record.heading_offset_rad) <= 0.06

    def test_slow_discovery_leaves_the_heading_near_the_start(self) -> None:
        robot = _SimulatedRobot(turn_floor_radps=0.13, discovery_s=1.5)
        outcome = _probe(robot)
        assert outcome.record is not None
        assert abs(outcome.record.heading_offset_rad) <= 0.06

    def test_silent_odom_fails_with_the_engine_hint(self) -> None:
        robot = _SimulatedRobot(odom_documents="silent")
        outcome = _probe(robot, presence_timeout_s=2.0)
        assert not outcome.ok
        assert outcome.detail == {"odom": "silent"}
        assert GAZEBO_DRIVE_HINTS.no_odometry in outcome.message
        assert outcome.record is None
        assert robot.publish_calls == 0

    def test_probe_that_commanded_nothing_holds_nothing(self) -> None:
        held = HeldStop()
        _probe(_SimulatedRobot(odom_documents="silent"), held_stop=held, presence_timeout_s=2.0)
        held.release()

    def test_unparseable_odom_fails(self) -> None:
        outcome = _probe(_SimulatedRobot(odom_documents="unparseable"))
        assert not outcome.ok
        assert outcome.detail == {"odom": "unparseable"}

    @staticmethod
    def _stalling_robot() -> _SimulatedRobot:
        robot = _SimulatedRobot()
        robot.sim_rate = 1.0

        def stall_after_first_sample(seconds: float, _orig=robot.sleep) -> None:
            if robot.t > 100.1:
                robot.sim_rate = 0.0
            _orig(seconds)

        robot.sleep = stall_after_first_sample  # type: ignore[method-assign]
        return robot

    def test_stalled_stamps_on_a_standing_simulator_end_without_a_drive_verdict(self) -> None:
        robot = self._stalling_robot()
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 1.0):
            outcome = _probe(robot, progress=_RobotClock(robot))
        assert not outcome.ok
        assert outcome.simulator_stopped
        assert outcome.message.startswith(
            "simulator_stopped: the /odom stamps did not advance through the probe's"
        )
        assert "the simulation clock, read from a test clock, advanced 0.1 s" in outcome.message
        assert robot.publish_calls == 0

    def test_stalled_stamps_on_a_running_simulator_are_the_robots(self) -> None:
        robot = self._stalling_robot()
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0):
            outcome = _probe(robot, progress=_RealTimeClock(robot))
        assert not outcome.ok
        assert not outcome.simulator_stopped
        assert outcome.detail == {"odom": "stamps behind the simulation clock"}
        assert "/odom messages arrived in that time and their stamps advanced 0.1 s" in (
            outcome.message
        )
        assert robot.publish_calls == 0

    def test_a_clock_that_barely_covers_the_window_is_not_the_robots(self) -> None:
        robot = self._stalling_robot()
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 2.5):
            outcome = _probe(robot, progress=_RealTimeClock(robot))
        assert outcome.simulator_stopped
        assert "advanced 2.5 s in that time" in outcome.message

    def test_odometry_that_goes_silent_on_a_running_simulator_says_so(self) -> None:
        robot = _SimulatedRobot()

        def silent_after_first_sample(seconds: float, _orig=robot.sleep) -> None:
            if robot.t > 100.0:
                robot.odom_documents = "silent"
            _orig(seconds)

        robot.sleep = silent_after_first_sample  # type: ignore[method-assign]
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0):
            outcome = _probe(robot, progress=_RealTimeClock(robot))
        assert not outcome.ok
        assert not outcome.simulator_stopped
        assert outcome.detail == {"odom": "silent while the simulation ran"}
        assert "no /odom message arrived in that time" in outcome.message

    def test_a_stall_under_the_forward_command_is_the_simulators(self) -> None:
        robot = _SimulatedRobot()

        def stall_once_commanded(seconds: float, _orig=robot.sleep) -> None:
            if robot.publish_calls > 0:
                robot.sim_rate = 0.0
            _orig(seconds)

        robot.sleep = stall_once_commanded  # type: ignore[method-assign]
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0):
            outcome = _probe(robot, progress=_RobotClock(robot))
        assert outcome.simulator_stopped
        assert "while the forward /cmd_vel command ran" in outcome.message

    def test_stalled_stamps_without_a_clock_reading_keep_the_robots_type(self) -> None:
        robot = self._stalling_robot()
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 1.0):
            outcome = _probe(robot)
        assert not outcome.ok
        assert not outcome.simulator_stopped
        assert outcome.detail == {"odom": "stamps stalled"}
        assert "the simulation clock was not read" in outcome.message

    def test_a_stall_in_a_turn_window_is_the_simulators(self) -> None:
        robot = _robot_that_stalls_once(_turn_commanded)
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0):
            outcome = _probe(robot, progress=_RobotClock(robot))
        assert not outcome.ok
        assert outcome.simulator_stopped
        assert outcome.detail == {"odom": "simulator stopped"}
        assert outcome.message.startswith(
            "simulator_stopped: the /odom stamps did not advance through the probe's"
        )
        assert "while waiting for a +0.05 rad/s turn to start" in outcome.message
        assert outcome.message.endswith("so the drive probe cannot finish")
        assert outcome.record is not None
        assert outcome.record.forward_moved_m >= 0.015
        assert robot.publishers[-1].command == (0.0, 0.0)
        assert not robot.publishers[-1].ended

    @pytest.mark.parametrize("clock", [_RealTimeClock, None])
    def test_a_turn_window_that_runs_out_on_no_stopped_clock_leaves_the_turn_probe_incomplete(
        self, clock: type[_RealTimeClock] | None, caplog: pytest.LogCaptureFixture
    ) -> None:
        robot = _robot_that_stalls_once(_turn_commanded)
        progress = clock(robot) if clock is not None else None
        with (
            patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0),
            caplog.at_level(logging.WARNING, logger=_MOD),
        ):
            outcome = _probe(robot, progress=progress)
        assert outcome.ok, outcome.message
        assert not outcome.simulator_stopped
        assert "the turn probe did not finish" in outcome.message
        assert outcome.record is not None
        assert not outcome.record.yaw_probe_complete
        assert "Drive probe turn measurement stopped while waiting for a +0.05 rad/s turn" in (
            caplog.text
        )

    def test_a_stall_while_the_robot_stops_is_the_simulators(self) -> None:
        robot = _robot_that_stalls_once(_stop_commanded)
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 10.0):
            outcome = _probe(robot, progress=_RobotClock(robot))
        assert outcome.simulator_stopped
        assert "while the robot stopped" in outcome.message
        assert outcome.message.endswith("so the drive probe cannot finish")
        assert outcome.record is not None
        assert outcome.record.yaw_steps == []

    @staticmethod
    def _probe_on_a_standing_simulator(clock: type[_RobotClock] | None) -> _DriveProbe:
        robot = _SimulatedRobot()
        probe = _DriveProbe(
            robot,  # type: ignore[arg-type]
            forward_speed_mps=0.1,
            hints=GAZEBO_DRIVE_HINTS,
            drive_state=None,
            held_stop=HeldStop(),
            presence_timeout_s=60.0,
            wall_deadline=None,
            progress=clock(robot) if clock is not None else None,
        )
        robot.sleep(0.1)
        probe._poll()
        robot.sim_rate = 0.0
        return probe

    def test_a_window_with_an_early_end_that_runs_out_on_a_standing_simulator_raises(self) -> None:
        probe = self._probe_on_a_standing_simulator(_RobotClock)
        target = probe._samples[-1].t + 2.0
        with (
            patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 1.0),
            pytest.raises(SimulatorStoppedError, match="so the drive probe cannot finish"),
        ):
            probe._wait_sim_or(lambda: False, target, "while the robot stopped")

    def test_a_window_with_an_early_end_that_runs_out_without_a_clock_reading_returns(
        self,
    ) -> None:
        probe = self._probe_on_a_standing_simulator(None)
        target = probe._samples[-1].t + 2.0
        with patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 1.0):
            probe._wait_sim_or(lambda: False, target, "while the robot stopped")

    def test_a_drive_target_reading_that_ends_on_a_stalled_simulator_ends_the_probe(self) -> None:
        readings = _StoppedReadings()
        outcome = _probe(_SimulatedRobot(), drive_state=readings)
        assert not outcome.ok
        assert outcome.simulator_stopped
        assert outcome.detail == {"odom": "simulator stopped"}
        assert outcome.message.startswith(
            "simulator_stopped: the simulation clock, read from a test clock, did not advance "
            "for 120 s while the run waited for a reading of the drive joints."
        )
        drive_readings = [
            wait for wait in outcome.sim_waits if wait.what == "a reading of the drive joints"
        ]
        assert [wait.ended for wait in drive_readings] == ["simulator_stopped"]
        assert readings.readings == 1

    def test_a_drive_reading_that_ends_on_a_stalled_simulator_gives_no_drive_verdict(
        self,
    ) -> None:
        readings = _StoppedReadings()
        outcome = _probe(_SimulatedRobot(forward_gain=0.0), drive_state=readings)
        assert outcome.simulator_stopped
        assert "a reading of the drive joints" in outcome.message
        assert outcome.record is not None
        assert outcome.record.drive_state is None
        assert readings.readings == 1

    def test_a_stop_before_the_first_sample_costs_the_wait_no_time(self) -> None:
        robot = _robot_stopped_until(90.0)
        outcome = _probe(robot, progress=_RobotClock(robot))
        assert outcome.ok
        assert not outcome.simulator_stopped
        (first_odom,) = outcome.sim_waits
        assert first_odom.ended == "done"
        assert first_odom.what == "the drive probe's first /odom message"
        assert first_odom.past_limit_s == pytest.approx(30.0, abs=1.0)

    def test_without_a_clock_reading_the_same_stop_still_gives_the_drive_verdict(self) -> None:
        robot = _robot_stopped_until(90.0)
        outcome = _probe(robot)
        assert outcome.ok
        assert (robot.controls_started, robot.controls_stopped) == (1, 1)
        first_odom = outcome.sim_waits[0]
        assert first_odom.ended == "done"
        assert first_odom.control_started_s == pytest.approx(60.0, abs=0.1)
        assert first_odom.control_heard_s is None

    def test_without_a_clock_reading_a_simulator_that_never_steps_again_is_not_the_robots(
        self,
    ) -> None:
        robot = _robot_stopped_until(float("inf"))
        outcome = _probe(robot)
        assert not outcome.ok
        assert outcome.readers_silent
        assert not outcome.simulator_stopped
        assert outcome.detail == {"odom": "topic readers silent"}
        assert outcome.message.startswith(
            "topic_readers_silent: the run waited 60 s for the drive probe's first /odom "
            "message and received nothing. A second subscriber, started on /clock, received no "
            "message in 120 s. "
        )
        assert robot.publish_calls == 0

    def test_silent_odometry_on_a_running_simulator_names_both_clocks(self) -> None:
        robot = _SimulatedRobot(odom_documents="silent")
        outcome = _probe(robot, progress=_RobotClock(robot))
        assert outcome.detail == {"odom": "silent"}
        assert not outcome.readers_silent
        assert "in 120 s (120 s on the simulation clock):" in outcome.message
        assert outcome.message.endswith(
            " A second subscriber, started on /clock 60 s into the wait, received a message 0 s later."
        )

    def test_a_robot_with_odometry_starts_no_control_reader(self) -> None:
        robot = _SimulatedRobot()
        assert _probe(robot, progress=_RobotClock(robot)).ok
        assert robot.controls_started == 0

    def test_readers_held_past_the_first_sample_limit_still_give_the_drive_verdict(self) -> None:
        robot = _SimulatedRobot()
        robot.readers_held_until_s = 26.0
        outcome = _probe(robot, progress=_RobotClock(robot), presence_timeout_s=10.0)
        assert outcome.ok
        first_odom = outcome.sim_waits[0]
        assert first_odom.ended == "done"
        assert first_odom.wall_s == pytest.approx(26.0, abs=0.1)
        assert first_odom.control_started_s == pytest.approx(10.0, abs=0.1)
        assert (robot.controls_started, robot.controls_stopped) == (1, 1)

    def test_readers_that_receive_nothing_on_a_running_simulator_are_not_the_robots(self) -> None:
        robot = _SimulatedRobot()
        robot.readers_held_until_s = 200.0
        outcome = _probe(robot, progress=_RobotClock(robot), presence_timeout_s=10.0)
        assert not outcome.ok
        assert outcome.readers_silent
        assert outcome.detail == {"odom": "topic readers silent"}
        assert outcome.message.startswith(
            "topic_readers_silent: the run waited 10 s for the drive probe's first /odom "
            "message and received nothing. A second subscriber, started on /clock, received no "
            "message in 120 s while the simulation clock, read from a test clock, advanced "
            "120 s. "
        )
        assert outcome.record is None
        assert robot.publish_calls == 0

    def test_a_simulator_that_never_steps_again_is_not_the_robots_failure(self) -> None:
        robot = _robot_stopped_until(float("inf"))
        outcome = _probe(robot, progress=_RobotClock(robot))
        assert not outcome.ok
        assert outcome.simulator_stopped
        assert outcome.detail == {"odom": "simulator stopped"}
        assert outcome.message.startswith(
            "simulator_stopped: the simulation clock, read from a test clock, did not advance "
            "for 120 s"
        )
        assert "the drive probe's first /odom message" in outcome.message
        assert robot.publish_calls == 0

    def test_the_first_sample_wait_moves_the_budget_deadline_by_what_it_ran_over(self) -> None:
        robot = _robot_stopped_until(90.0)
        probe = _DriveProbe(
            robot,  # type: ignore[arg-type]
            forward_speed_mps=0.1,
            hints=GAZEBO_DRIVE_HINTS,
            drive_state=None,
            held_stop=HeldStop(),
            presence_timeout_s=60.0,
            wall_deadline=500.0,
            progress=_RobotClock(robot),
        )
        assert probe._wait_for_first_sample() is None
        assert probe._wall_deadline == pytest.approx(530.0, abs=1.0)

    def test_a_slow_drive_reading_is_kept_and_moves_the_budget_deadline(self) -> None:
        robot = _SimulatedRobot()
        probe = _DriveProbe(
            robot,  # type: ignore[arg-type]
            forward_speed_mps=0.1,
            hints=GAZEBO_DRIVE_HINTS,
            drive_state=_SlowTargetReadings(),
            held_stop=HeldStop(),
            presence_timeout_s=60.0,
            wall_deadline=500.0,
        )
        assert probe._read_drive_target() == 0.0
        assert probe._read_drive_target() == 0.0
        assert [wait.what for wait in probe._sim_waits] == ["a reading of the drive joints"] * 2
        assert probe._wall_deadline == pytest.approx(560.0)

    def test_a_probes_slow_drive_readings_are_in_its_outcome(self) -> None:
        outcome = _probe(_SimulatedRobot(), drive_state=_SlowTargetReadings())
        assert outcome.ok
        assert "a reading of the drive joints" in [wait.what for wait in outcome.sim_waits]

    def test_a_budget_shorter_than_the_wait_still_ends_it_as_a_timeout(self) -> None:
        robot = _SimulatedRobot(odom_documents="silent")
        outcome = _probe(robot, progress=_RobotClock(robot), wall_deadline=10.0)
        assert outcome.timed_out
        assert not outcome.simulator_stopped

    def test_drift_at_the_command_refuses_before_any_command(self) -> None:
        robot = _SimulatedRobot(drift_mps=(0.12, 0.0))
        outcome = _probe(robot)
        assert not outcome.ok
        assert "no drive verdict can be attributed" in outcome.message
        assert outcome.record is not None
        assert outcome.record.idle_drift_mps == pytest.approx(0.12, abs=1e-3)
        assert robot.publish_calls == 0

    def test_drift_below_the_command_runs_and_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        robot = _SimulatedRobot(drift_mps=(0.0, 0.05))
        with caplog.at_level(logging.WARNING, logger=_MOD):
            outcome = _probe(robot)
        assert outcome.ok, outcome.message
        assert outcome.record is not None
        assert outcome.record.idle_drift_mps == pytest.approx(0.05, abs=1e-3)
        assert "The robot moves at 0.050 m/s and turns at 0.000 rad/s with nothing commanded" in (
            caplog.text
        )
        start, end = outcome.record.baseline_window_s
        assert f"(sim time {start:.1f} to {end:.1f} s)" in caplog.text

    def test_settled_robot_does_not_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=_MOD):
            _probe(_SimulatedRobot(drift_mps=(0.002, 0.0)))
        assert "with nothing commanded" not in caplog.text

    def test_inverted_drive_fails_with_the_record(self) -> None:
        robot = _SimulatedRobot(forward_gain=-1.0, start_yaw=2.0)
        outcome = _probe(robot)
        assert not outcome.ok
        assert "opposite to its commands" in outcome.message
        assert outcome.record is not None
        assert outcome.record.forward_moved_m <= -0.015
        assert outcome.record.yaw_steps == []

    def test_backward_motion_under_turning_wheels_records_the_readings(self) -> None:
        robot = _SimulatedRobot(forward_gain=-1.0)
        readings = _DriveReadings(
            robot,
            DriveState(wheel_speed_radps=3.0, drive_target_radps=3.0),
            chassis_moves=True,
            chassis_step_m=-0.05,
        )
        outcome = _probe(robot, drive_state=readings)
        assert not outcome.ok
        assert (
            "the robot drives opposite to its commands, or its body moved against its wheels"
            in outcome.message
        )
        assert outcome.record is not None
        assert outcome.record.drive_state == DriveState(
            chassis_moved_m=0.05,
            chassis_forward_m=-0.05,
            wheel_speed_radps=3.0,
            drive_target_radps=3.0,
        )
        assert outcome.record.yaw_steps == []

    def test_inverted_odometry_over_a_chassis_that_went_forward_names_the_sign(self) -> None:
        robot = _SimulatedRobot(forward_gain=-1.0)
        readings = _DriveReadings(
            robot, DriveState(wheel_speed_radps=3.0, drive_target_radps=3.0), chassis_moves=True
        )
        outcome = _probe(robot, drive_state=readings)
        assert not outcome.ok
        assert "odometry reports the chassis with the opposite sign" in outcome.message
        assert outcome.record is not None
        assert outcome.record.drive_state is not None
        assert outcome.record.drive_state.chassis_forward_m == 0.05

    def test_backward_roll_with_no_drive_target_gives_no_drive_verdict(self) -> None:
        robot = _SimulatedRobot(forward_gain=-1.0)
        readings = _DriveReadings(
            robot,
            DriveState(wheel_speed_radps=2.14, drive_target_radps=0.0),
            chassis_moves=True,
            chassis_step_m=-0.05,
        )
        outcome = _probe(robot, drive_state=readings)
        assert not outcome.ok
        assert "the robot moved on its own, not by its drive" in outcome.message
        assert "opposite to its commands" not in outcome.message
        assert outcome.detail["drive_motion"].endswith("(moved on its own)")

    def test_inverted_drive_under_a_forward_drift_is_still_named_inverted(self) -> None:
        robot = _SimulatedRobot(forward_gain=-1.0, drift_mps=(0.02, 0.0), robot_lag_s=1.5)
        outcome = _probe(robot)
        assert not outcome.ok
        assert "opposite to its commands" in outcome.message

    def test_healthy_drive_under_a_backward_drift_passes(self) -> None:
        robot = _SimulatedRobot(drift_mps=(-0.02, 0.0), robot_lag_s=1.5)
        outcome = _probe(robot)
        assert outcome.ok, outcome.message
        assert outcome.record is not None
        assert outcome.record.forward_moved_m >= 0.015

    def test_forward_drift_that_stops_is_not_named_inverted(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, drift_mps=(0.02, 0.0), drift_until_s=102.5)
        outcome = _probe(robot)
        assert not outcome.ok
        assert "opposite to its commands" not in outcome.message
        assert (
            "The robot's own motion is as large as its response to the command" in outcome.message
        )
        assert outcome.record is not None
        assert outcome.record.forward_moved_m <= -0.015
        assert outcome.record.yaw_steps == []

    def test_backward_drift_that_stops_does_not_pass(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, drift_mps=(-0.02, 0.0), drift_until_s=102.5)
        outcome = _probe(robot)
        assert not outcome.ok
        assert (
            "The robot's own motion is as large as its response to the command" in outcome.message
        )

    def test_held_robot_is_named_held(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0)
        readings = _DriveReadings(robot, DriveState(drive_target_radps=0.8), chassis_moves=False)
        outcome = _probe(robot, drive_state=readings)
        assert not outcome.ok
        assert "held in place, not unwired" in outcome.message
        assert outcome.record is not None
        assert outcome.record.drive_state == DriveState(
            chassis_moved_m=0.0, chassis_forward_m=0.0, drive_target_radps=0.8
        )

    def test_unwired_robot_without_readings_says_it_cannot_tell(self) -> None:
        outcome = _probe(_SimulatedRobot(forward_gain=0.0))
        assert not outcome.ok
        assert "no wheel reading could tell the two apart" in outcome.message
        assert outcome.record is not None
        assert outcome.record.drive_state == DriveState()

    def test_odometry_that_does_not_follow_the_chassis_is_named(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0)
        readings = _DriveReadings(robot, DriveState(), chassis_moves=True)
        outcome = _probe(robot, drive_state=readings)
        assert "/odom does not follow the robot's motion" in outcome.message

    def test_robot_that_turns_against_its_commands_warns_and_runs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=_MOD):
            outcome = _probe(_SimulatedRobot(turn_gain=-1.0))
        assert outcome.ok
        assert "the robot turned against both 0.05 rad/s turn commands" in outcome.message
        record = outcome.record
        assert record is not None
        assert record.yaw_floor_radps is None
        assert not record.yaw_probe_complete
        assert [s.commanded_radps for s in record.yaw_steps] == [0.05]
        assert "so its minimum turn rate is unmeasured" in caplog.text

    def test_robot_that_never_turns_records_no_floor_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=_MOD):
            outcome = _probe(_SimulatedRobot(turn_floor_radps=1.0))
        assert outcome.ok
        assert "made no in-place turn up to 0.50 rad/s" in outcome.message
        record = outcome.record
        assert record is not None
        assert record.yaw_floor_radps is None
        assert record.yaw_probe_complete
        assert len(record.yaw_steps) == len(YAW_PROBE_RATES_RADPS)
        assert "no in-place turn" in caplog.text

    def test_an_odom_reader_that_exited_before_a_sample_raises_its_exit(self) -> None:
        robot = _SimulatedRobot(odom_exit=_ODOM_EXIT)
        with pytest.raises(DriveProbeReaderExited) as raised:
            _probe(robot, presence_timeout_s=2.0)
        assert str(raised.value) == _ODOM_EXIT
        assert robot.publish_calls == 0
        assert robot.closed

    def test_an_odom_reader_that_exited_after_its_first_samples_raises_its_exit(self) -> None:
        robot = _SimulatedRobot(odom_exit=_ODOM_EXIT, odom_exit_at_s=0.5)
        with (
            patch(f"{_MOD}._SIM_WINDOW_WALL_CAP_S", 1.0),
            pytest.raises(DriveProbeReaderExited) as raised,
        ):
            _probe(robot)
        assert str(raised.value) == _ODOM_EXIT
        assert robot.closed

    def test_a_command_reader_that_exited_raises_its_exit_and_holds_a_zero(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, command_exit=_COMMAND_EXIT)
        with (
            patch(f"{_MOD}._COMMAND_WAIT_S", 2.0),
            pytest.raises(DriveProbeReaderExited) as raised,
        ):
            _probe(robot)
        assert str(raised.value) == _COMMAND_EXIT
        assert robot.publishers[-1].command == (0.0, 0.0)
        assert not robot.publishers[-1].ended
        assert robot.closed

    def test_a_command_reader_that_exited_leaves_a_moving_robot_its_verdict(self) -> None:
        """Odometry alone shows the command reached the robot, so the reader's exit decides nothing."""
        robot = _SimulatedRobot(command_exit=_COMMAND_EXIT)
        with patch(f"{_MOD}._COMMAND_WAIT_S", 2.0):
            outcome = _probe(robot)
        assert outcome.ok, outcome.message

    def test_command_that_never_reaches_the_topic_is_no_drive_verdict(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, echo_commands=False)
        with patch(f"{_MOD}._COMMAND_WAIT_S", 2.0):
            outcome = _probe(robot)
        assert not outcome.ok
        assert "did not appear on /cmd_vel" in outcome.message
        assert robot.publishers[-1].command == (0.0, 0.0)
        assert not robot.publishers[-1].ended

    def test_unseen_turn_command_leaves_the_turn_probe_incomplete(self) -> None:
        robot = _SimulatedRobot()

        def drop_turns(linear_x: float, angular_z: float, _orig=robot.publish):
            publisher = _orig(linear_x, angular_z)
            if angular_z != 0.0:
                publisher.discovered_at_s = math.inf
            return publisher

        robot.publish = drop_turns  # type: ignore[method-assign]
        with patch(f"{_MOD}._COMMAND_WAIT_S", 2.0):
            outcome = _probe(robot)
        assert outcome.ok
        assert "the turn probe did not finish" in outcome.message
        assert outcome.record is not None
        assert not outcome.record.yaw_probe_complete
        assert outcome.record.yaw_steps[0].ccw_radps is None

    def test_expired_budget_before_the_first_sample_times_out(self) -> None:
        robot = _SimulatedRobot(odom_documents="silent")
        outcome = _probe(robot, wall_deadline=1.0)
        assert outcome.timed_out
        assert not outcome.ok
        assert "while waiting for the first /odom sample" in outcome.message

    def test_budget_expiring_during_the_forward_command_times_out_with_the_record(self) -> None:
        robot = _SimulatedRobot(forward_gain=0.0)
        outcome = _probe(robot, wall_deadline=4.0)
        assert outcome.timed_out
        assert outcome.record is not None
        *ended, last = robot.publishers
        assert all(p.ended for p in ended)
        assert last.command == (0.0, 0.0)
        assert not last.ended

    def test_budget_expiring_records_the_stop_target_it_read(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        robot = _SimulatedRobot(forward_gain=0.0)
        readings = _DriveReadings(robot, DriveState(drive_target_radps=0.2182), chassis_moves=False)
        with caplog.at_level(logging.WARNING, logger=_MOD):
            outcome = _probe(robot, drive_state=readings, wall_deadline=4.0)
        assert outcome.timed_out
        assert outcome.record is not None
        assert outcome.record.stop_drive_target_radps == pytest.approx(0.2182)
        assert "still hold a 0.218 rad/s velocity target" in caplog.text

    def test_budget_expiring_during_the_turn_probe_keeps_the_drive_verdict(self) -> None:
        robot = _SimulatedRobot(turn_floor_radps=1.0)
        outcome = _probe(robot, wall_deadline=12.0)
        assert outcome.ok
        assert not outcome.timed_out
        assert outcome.record is not None
        assert not outcome.record.yaw_probe_complete
        assert robot.publishers[-1].command == (0.0, 0.0)
        assert not robot.publishers[-1].ended

    def test_budget_expiring_while_waiting_on_an_exited_odom_reader_raises_its_exit(self) -> None:
        robot = _SimulatedRobot(odom_exit=_ODOM_EXIT)
        with pytest.raises(DriveProbeReaderExited) as raised:
            _probe(robot, wall_deadline=1.0)
        assert str(raised.value) == _ODOM_EXIT
        assert robot.closed

    def test_budget_expiring_while_waiting_on_an_exited_command_reader_raises_its_exit(
        self,
    ) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, command_exit=_COMMAND_EXIT)
        with pytest.raises(DriveProbeReaderExited) as raised:
            _probe(robot, wall_deadline=4.0)
        assert str(raised.value) == _COMMAND_EXIT
        assert robot.publishers[-1].command == (0.0, 0.0)
        assert not robot.publishers[-1].ended

    def test_budget_expiring_in_the_rest_window_on_an_exited_odom_reader_raises_its_exit(
        self,
    ) -> None:
        robot = _SimulatedRobot(odom_exit=_ODOM_EXIT, odom_exit_at_s=0.5)
        with pytest.raises(DriveProbeReaderExited) as raised:
            _probe(robot, wall_deadline=1.0)
        assert str(raised.value) == _ODOM_EXIT

    def test_budget_expiring_in_the_forward_window_on_an_exited_odom_reader_raises_its_exit(
        self,
    ) -> None:
        robot = _SimulatedRobot(forward_gain=0.0, odom_exit=_ODOM_EXIT, odom_exit_at_s=3.0)
        with pytest.raises(DriveProbeReaderExited) as raised:
            _probe(robot, wall_deadline=4.0)
        assert str(raised.value) == _ODOM_EXIT

    def test_budget_expiring_in_the_turn_probe_after_an_odom_exit_keeps_the_drive_verdict(
        self,
    ) -> None:
        robot = _SimulatedRobot(turn_floor_radps=1.0, odom_exit=_ODOM_EXIT, odom_exit_at_s=11.5)
        outcome = _probe(robot, wall_deadline=12.0)
        assert outcome.ok
        assert outcome.record is not None
        assert not outcome.record.yaw_probe_complete

    def test_outcome_model_forbids_extras(self) -> None:
        with pytest.raises(ValueError):
            DrivePreflightOutcome(ok=True, message="m", surprise=1)  # type: ignore[call-arg]


def _probe_with_motion(yaw_rate: float, speed: float, drift: IdleDrift) -> _DriveProbe:
    probe = _DriveProbe(
        MagicMock(),
        forward_speed_mps=0.1,
        hints=GAZEBO_DRIVE_HINTS,
        drive_state=None,
        held_stop=HeldStop(),
        presence_timeout_s=1.0,
        wall_deadline=None,
    )
    probe._drift = drift
    probe._samples = [
        OdomSample(10.0 + i * 0.02, speed * i * 0.02, 0.0, yaw_rate * i * 0.02) for i in range(20)
    ]
    return probe


class TestHeldStop:
    """The probe's last zero stays published until the caller releases it."""

    def test_release_ends_the_held_publisher_once(self) -> None:
        ended: list[str] = []
        held = HeldStop()
        held.hold("zero", ended.append)
        held.release()
        held.release()
        assert ended == ["zero"]

    def test_hold_ends_the_publisher_it_replaces(self) -> None:
        ended: list[str] = []
        held = HeldStop()
        held.hold("first", ended.append)
        held.hold("second", ended.append)
        assert ended == ["first"]

    def test_robot_that_matches_the_last_zero_late_still_gets_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The body pauses under the clockwise step while its subscriber matches the zero late."""
        robot = _SimulatedRobot()

        def late_zero(linear_x: float, angular_z: float, _orig=robot.publish):
            after_clockwise = bool(robot.publishers) and robot.publishers[-1].command[1] < 0.0
            publisher = _orig(linear_x, angular_z)
            if after_clockwise and (linear_x, angular_z) == (0.0, 0.0):
                publisher.robot_extra_s = 30.0
                robot.turn_floor_radps = 1.0
            return publisher

        robot.publish = late_zero  # type: ignore[method-assign]
        held = HeldStop()
        with caplog.at_level(logging.WARNING, logger=_MOD):
            outcome = _probe(robot, held_stop=held, drive_state=_AppliedTarget(robot))
        assert outcome.ok
        assert outcome.record is not None
        assert outcome.record.stop_drive_target_radps == pytest.approx(0.05)
        assert "still hold a 0.050 rad/s velocity target" in caplog.text
        assert robot.command[1] < 0.0
        robot.turn_floor_radps = 0.0
        robot.sleep(30.0)
        assert robot.command == (0.0, 0.0)
        held.release()
        assert all(p.ended for p in robot.publishers)

    def test_stop_confirmed_on_the_drive_target_is_recorded_as_zero(self) -> None:
        robot = _SimulatedRobot(robot_lag_s=1.0)
        outcome = _probe(robot, drive_state=_AppliedTarget(robot))
        assert outcome.ok
        assert outcome.record is not None
        assert outcome.record.stop_drive_target_radps == 0.0

    def test_engine_without_a_target_reading_records_none(self) -> None:
        outcome = _probe(_SimulatedRobot())
        assert outcome.record is not None
        assert outcome.record.stop_drive_target_radps is None


class _FixedTarget:
    def __init__(self, target: float | None) -> None:
        self._target = target

    def drive_target(self) -> float | None:
        return self._target

    def sim_waits(self) -> list[SimWaitRecord]:
        return []


class TestStoppedOnTheDriveTarget:
    """A robot can pause under a turn command its drive still holds."""

    _STILL = IdleDrift(0.0, 0.0, 0.0, 0.0, (0.0, 2.0))

    @pytest.mark.parametrize(
        ("target", "stopped"), [(0.2182, False), (0.0, True), (0.0005, True), (None, True)]
    )
    def test_still_robot_counts_as_stopped_only_under_a_zero_target(
        self, target: float | None, stopped: bool
    ) -> None:
        probe = _probe_with_motion(0.0, 0.0, self._STILL)
        probe._drive_state = _FixedTarget(target)  # type: ignore[assignment]
        assert probe._stopped() is stopped

    def test_moving_robot_is_not_stopped_under_a_zero_target(self) -> None:
        probe = _probe_with_motion(0.0, 0.05, self._STILL)
        probe._drive_state = _FixedTarget(0.0)  # type: ignore[assignment]
        assert not probe._stopped()


class TestRestAndTurning:
    """Idle drift is subtracted only where it applies, because a robot can drift in bursts."""

    _BURSTY = IdleDrift(0.0, 0.0, 0.0, 0.07, (0.0, 2.0))

    def test_still_robot_with_a_bursty_yaw_drift_is_at_rest(self) -> None:
        probe = _probe_with_motion(0.0, 0.0, self._BURSTY)
        assert probe._at_rest()
        assert not probe._turning()

    def test_robot_moving_at_its_steady_drift_is_at_rest(self) -> None:
        probe = _probe_with_motion(0.07, 0.0, self._BURSTY)
        assert probe._at_rest()
        assert not probe._turning()

    def test_turning_needs_both_readings_to_clear_the_threshold(self) -> None:
        assert _probe_with_motion(0.2, 0.0, self._BURSTY)._turning()
        assert not _probe_with_motion(0.08, 0.0, self._BURSTY)._turning()

    def test_driving_robot_is_not_at_rest(self) -> None:
        assert not _probe_with_motion(0.0, 0.05, self._BURSTY)._at_rest()


def _probe_off_heading(robot: _SimulatedRobot, stop_lag_s: float) -> _DriveProbe:
    probe = _DriveProbe(
        robot,  # type: ignore[arg-type]
        forward_speed_mps=0.1,
        hints=GAZEBO_DRIVE_HINTS,
        drive_state=None,
        held_stop=HeldStop(),
        presence_timeout_s=1.0,
        wall_deadline=None,
    )
    probe._drift = IdleDrift(0.0, 0.0, 0.0, 0.0, (0.0, 0.0))
    probe._stop_lag_s = stop_lag_s
    robot.sleep(0.5)
    probe._poll()
    return probe


def _heading_offset(probe: _DriveProbe) -> float:
    return math.remainder(probe._samples[-1].yaw, 2.0 * math.pi)


class TestHeadingRestore:
    _REFERENCE = OdomSample(100.0, 0.0, 0.0, 0.0)

    def test_turn_that_cannot_stop_inside_the_offset_is_not_started(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        robot = _SimulatedRobot(start_yaw=0.14, robot_lag_s=3.7)
        probe = _probe_off_heading(robot, stop_lag_s=4.0)
        with caplog.at_level(logging.INFO, logger=_MOD):
            probe._restore_heading(self._REFERENCE, 0.10)
            probe._stop()
        assert abs(_heading_offset(probe)) <= 0.14 + 1e-9
        assert robot.publish_calls == 0
        assert "leaves the heading 0.140 rad from its start" in caplog.text
        assert "a 0.15 rad/s turn back needs a stop lag under 0.9 s" in caplog.text
        assert "the longest stop lag measured is 4.0 s" in caplog.text

    def test_turn_that_can_stop_inside_the_offset_turns_back(self) -> None:
        robot = _SimulatedRobot(start_yaw=0.5)
        probe = _probe_off_heading(robot, stop_lag_s=0.6)
        probe._restore_heading(self._REFERENCE, 0.10)
        probe._stop()
        assert abs(_heading_offset(probe)) <= 0.1
        assert robot.publishers[0].command == (0.0, -0.15)

    def test_unmeasured_stop_lag_starts_no_turn(self, caplog: pytest.LogCaptureFixture) -> None:
        robot = _SimulatedRobot(start_yaw=0.5)
        probe = _probe_off_heading(robot, stop_lag_s=0.0)
        with caplog.at_level(logging.INFO, logger=_MOD):
            probe._restore_heading(self._REFERENCE, 0.10)
        assert robot.publish_calls == 0
        assert "the longest stop lag measured is unknown" in caplog.text

    def test_offset_within_the_tolerance_starts_no_turn(self) -> None:
        robot = _SimulatedRobot(start_yaw=0.04)
        probe = _probe_off_heading(robot, stop_lag_s=0.6)
        probe._restore_heading(self._REFERENCE, 0.10)
        assert robot.publish_calls == 0


class TestProbeIO:
    _ENV = {"ROS_DOMAIN_ID": "71", "PATH": "/opt/ros/bin"}

    def test_each_reader_exit_comes_from_its_own_stream(self, tmp_path: Path) -> None:
        odom, commands = MagicMock(), MagicMock()
        odom.exit_reason.return_value = _ODOM_EXIT
        commands.exit_reason.return_value = None
        with patch(f"{_MOD}.TopicStreamReader", side_effect=[odom, commands]):
            io = _ProbeIO(tmp_path, env=self._ENV)
        assert io.odom_reader_exit() == _ODOM_EXIT
        assert io.command_reader_exit() is None

    def test_streams_and_publisher_run_in_the_given_environment(self, tmp_path: Path) -> None:
        with (
            patch(f"{_MOD}.TopicStreamReader") as m_reader,
            patch(f"{_MOD}.popen_session_leader") as m_popen,
        ):
            io = _ProbeIO(tmp_path, env=self._ENV)
            io.publish(0.0, 0.15)

        odom_call, cmd_call = m_reader.call_args_list
        assert odom_call.args[:3] == (
            "/odom",
            "nav_msgs/msg/Odometry",
            tmp_path / DRIVE_PROBE_ODOM_LOG_NAME,
        )
        assert odom_call.kwargs["extra_args"] == ("--no-arr",)
        assert odom_call.kwargs["env"] == self._ENV
        assert cmd_call.args[:3] == (
            "/cmd_vel",
            "geometry_msgs/msg/Twist",
            tmp_path / DRIVE_PROBE_CMD_VEL_LOG_NAME,
        )
        assert cmd_call.kwargs["env"] == self._ENV
        cmd = m_popen.call_args.args[0]
        assert cmd[:3] == ["ros2", "topic", "pub"]
        assert "/cmd_vel" in cmd
        assert cmd[-1] == twist_yaml(0.0, 0.15)
        assert m_popen.call_args.kwargs["env"] == self._ENV

    def test_an_absent_environment_inherits_this_process(self, tmp_path: Path) -> None:
        with patch(f"{_MOD}.TopicStreamReader") as m_reader:
            _ProbeIO(tmp_path, env=None)
        assert [c.args[0] for c in m_reader.call_args_list] == ["/odom", "/cmd_vel"]
        assert [c.kwargs["env"] for c in m_reader.call_args_list] == [dict(os.environ)] * 2

    def test_publisher_launch_failure_is_no_publisher(self, tmp_path: Path) -> None:
        with (
            patch(f"{_MOD}.TopicStreamReader"),
            patch(f"{_MOD}.popen_session_leader", side_effect=FileNotFoundError("ros2")),
        ):
            assert _ProbeIO(tmp_path, env=None).publish(0.1, 0.0) is None

    def test_end_terminates_the_publisher_group(self, tmp_path: Path) -> None:
        proc = MagicMock()
        with (
            patch(f"{_MOD}.TopicStreamReader"),
            patch(f"{_MOD}.terminate_process_group") as m_terminate,
        ):
            _ProbeIO(tmp_path, env=None).end(proc)
        assert m_terminate.call_args.args[0] is proc
