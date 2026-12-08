# SPDX-License-Identifier: MIT
"""Tests for the closed-loop ``hold_and_clear`` vehicle, stepped against scripted robots."""

from __future__ import annotations

import math
from typing import Callable, Iterator

import pytest

from simsentry.robot_outline import OUTLINE_SOURCE_CONFIG, RobotOutline
from simsentry.scenarios.held_vehicle import (
    REST_GAP_S,
    STEP_CLEARANCE_M,
    HeldVehicle,
    HeldVehiclePlan,
)
from simsentry.scenarios.loader import ActorTrigger, DynamicActor, PathPoint, Pose
from simsentry.scenarios.stopping import stopping_time_s
from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT

_DT_S = 0.05
_VEHICLE_RADIUS_M = 0.2
_ROBOT_FRONT_M = 0.35
_ROBOT_RADIUS_M = 0.4

Robot = Callable[[float], "tuple[tuple[float, float] | None, tuple[float, float] | None]"]


def _plan(**overrides: object) -> HeldVehiclePlan:
    fields: dict = {
        "start_x": 10.0,
        "start_y": 0.0,
        "yaw": math.pi,
        "speed_mps": 0.5,
        "enter_m": 3.0,
        "hold_s": 45.0,
        "stop_lead_s": 2.0,
        "clear_path": [(14.0, 0.0), (14.0, 2.0)],
        "vehicle_radius_m": _VEHICLE_RADIUS_M,
        "robot_front_m": _ROBOT_FRONT_M,
        "robot_radius_m": _ROBOT_RADIUS_M,
    }
    fields.update(overrides)
    return HeldVehiclePlan(**fields)


def _clearance_m(vehicle: HeldVehicle, robot_xy: tuple[float, float]) -> float:
    distance = math.hypot(vehicle.x - robot_xy[0], vehicle.y - robot_xy[1])
    return distance - _VEHICLE_RADIUS_M - _ROBOT_RADIUS_M


def _drive(vehicle: HeldVehicle, robot: Robot, end_s: float) -> Iterator[tuple]:
    """Step *vehicle* against *robot* to *end_s*, yielding ``(t, robot_xy, x, y, phase)``."""
    for k in range(int(round(end_s / _DT_S)) + 1):
        t = k * _DT_S
        xy, vxy = robot(t)
        x, y = vehicle.step(t, xy, vxy)
        yield t, xy, x, y, vehicle.phase


def _head_on(speed: float) -> Robot:
    def robot(t: float):
        return (speed * t, 0.0), (speed, 0.0)

    return robot


def _standing(x: float, y: float) -> Robot:
    def robot(t: float):
        return (x, y), (0.0, 0.0)

    return robot


class TestStoppingTime:
    def test_reaction_plus_braking(self) -> None:
        assert stopping_time_s(0.0) == pytest.approx(0.7)
        assert stopping_time_s(3.0) == pytest.approx(1.2)


class TestHeadOn:
    """A robot that drives at the vehicle and does not yield finds it held, at every speed."""

    @pytest.mark.parametrize("speed", [0.15, 0.5, 2.0, 2.5])
    def test_held_for_the_stopping_time_before_arrival(self, speed: float) -> None:
        vehicle = HeldVehicle(_plan())
        arrival = None
        for t, xy, _, _, phase in _drive(vehicle, _head_on(speed), 120.0):
            if vehicle.gap_m(xy) <= 0.0:
                arrival = (t, phase)
                break
        assert arrival is not None
        t_arrive, phase = arrival
        assert phase == "hold"
        assert t_arrive - vehicle.record.stop.t_s >= stopping_time_s(speed)

    @pytest.mark.parametrize("speed", [1.0, 2.0, 2.5])
    def test_a_timed_robot_gets_the_lead_plus_its_stopping_time(self, speed: float) -> None:
        vehicle = HeldVehicle(_plan(enter_m=8.0))
        for t, xy, *_ in _drive(vehicle, _head_on(speed), 60.0):
            if vehicle.gap_m(xy) <= 0.0:
                break
        stop = vehicle.record.stop
        assert stop.reason == "lead"
        assert t - stop.t_s >= 2.0 + stopping_time_s(speed) - 2 * _DT_S

    def test_a_slow_robot_meets_the_longest_approach(self) -> None:
        vehicle = HeldVehicle(_plan())
        list(_drive(vehicle, _head_on(0.15), 10.0))
        stop = vehicle.record.stop
        assert stop.reason == "enter_end"
        assert stop.x == pytest.approx(7.0)

    def test_the_vehicle_never_moves_toward_the_robot_once_stopped(self) -> None:
        vehicle = HeldVehicle(_plan())
        ticks = list(_drive(vehicle, _head_on(0.5), 60.0))
        held = [x for *_, x, _, phase in ticks if phase != "approach"]
        assert all(b >= a - 1e-9 for a, b in zip(held, held[1:]))


class TestWaitingRobot:
    """A robot that stands in the lane is approached to the rest gap, waited for, then cleared."""

    def test_rest_gap_stop_then_clear_and_park(self) -> None:
        vehicle = HeldVehicle(_plan())
        robot = _standing(6.0, 0.0)
        list(_drive(vehicle, robot, 80.0))
        record = vehicle.record
        assert record.stop.reason == "rest_gap"
        assert REST_GAP_S * 0.5 - 0.5 * _DT_S <= record.stop.gap_m <= REST_GAP_S * 0.5
        assert record.clear_start_s == pytest.approx(record.stop.t_s + 45.0)
        assert vehicle.parked
        assert (vehicle.x, vehicle.y) == pytest.approx((14.0, 2.0))
        assert record.paused_ticks == 0

    def test_the_wait_never_brings_the_vehicle_nearer_than_its_stop(self) -> None:
        vehicle = HeldVehicle(_plan())
        robot = _standing(6.0, 0.0)
        gaps = [vehicle.gap_m(xy) for _, xy, *_ in _drive(vehicle, robot, 80.0)]
        assert min(gaps) == pytest.approx(vehicle.record.stop.gap_m, abs=1e-3)


class TestRobotBeside:
    """A robot that stands in the gap beside the held vehicle does not stop the clear."""

    def test_clears_past_a_robot_beside_it(self) -> None:
        vehicle = HeldVehicle(_plan())
        ticks = list(_drive(vehicle, _head_on(0.15), 30.0))
        assert vehicle.phase == "hold"
        beside = _standing(vehicle.x, 0.775)
        start = ticks[-1][0]
        for k in range(1, 2000):
            vehicle.step(start + k * _DT_S, *beside(0.0))
            if vehicle.parked:
                break
        assert vehicle.parked
        assert vehicle.record.paused_ticks == 0


class TestRobotInTheClear:
    """A robot standing on the clear path pauses the vehicle; it goes on once the robot leaves."""

    def test_pauses_short_of_the_robot_then_parks(self) -> None:
        vehicle = HeldVehicle(_plan())
        leave_s = 90.0

        def robot(t: float):
            if t < leave_s:
                return (13.0, 0.0), (0.0, 0.0)
            return (13.0, -3.0), (0.0, 0.0)

        clearances = []
        for t, xy, _, _, phase in _drive(vehicle, robot, 140.0):
            if phase == "clear" and t < leave_s:
                clearances.append(_clearance_m(vehicle, xy))
        assert vehicle.record.paused_ticks > 0
        assert min(clearances) >= STEP_CLEARANCE_M - 1e-9
        assert vehicle.parked

    def test_never_steps_closer_to_a_robot_already_near(self) -> None:
        vehicle = HeldVehicle(_plan())
        list(_drive(vehicle, _head_on(0.15), 30.0))
        near = (vehicle.x + 0.7, 0.0)
        before = _clearance_m(vehicle, near)
        assert before < STEP_CLEARANCE_M
        for k in range(1, 200):
            vehicle.step(60.0 + k * _DT_S, near, (0.0, 0.0))
        assert _clearance_m(vehicle, near) >= before - 1e-9


class TestStalePoses:
    """No step is taken on a tick without a fresh robot pose."""

    def test_holds_still_without_a_pose_and_records_its_age(self) -> None:
        vehicle = HeldVehicle(_plan())

        def robot(t: float):
            if 1.0 <= t < 3.0:
                return None, None
            return (0.0, 0.0), (0.15, 0.0)

        positions = {round(t, 2): x for t, _, x, _, _ in _drive(vehicle, robot, 4.0)}
        assert positions[1.0] == positions[2.95]
        assert positions[3.5] < positions[2.95]
        assert vehicle.record.max_pose_age_s == pytest.approx(2.0)

    def test_never_released_vehicle_stays_at_its_start(self) -> None:
        vehicle = HeldVehicle(_plan())
        assert vehicle.phase == "waiting"
        assert not vehicle.live
        assert (vehicle.x, vehicle.y) == (10.0, 0.0)


class TestRobotAtRest:
    """A robot at rest has no arrival time, so the rest gap stops the approach."""

    def test_rest_gap_without_a_velocity(self) -> None:
        vehicle = HeldVehicle(_plan())

        def robot(t: float):
            return (7.5, 0.0), None

        list(_drive(vehicle, robot, 10.0))
        assert vehicle.record.stop.reason == "rest_gap"
        assert vehicle.record.stop.gap_m <= REST_GAP_S * 0.5


class TestPlanFromActor:
    def _actor(self) -> DynamicActor:
        return DynamicActor(
            type="robot",
            behavior="hold_and_clear",
            start=Pose(x=10.0, y=0.0, yaw=math.pi),
            speed_mps=0.5,
            enter_m=3.0,
            hold_s=45.0,
            stop_lead_s=2.0,
            clear_path=[PathPoint(x=14.0, y=0.0), PathPoint(x=14.0, y=2.0)],
            trigger=ActorTrigger(x=2.0, y=0.0, radius_m=1.0),
        )

    def test_default_robot(self) -> None:
        plan = HeldVehiclePlan.from_actor(self._actor(), vehicle_radius_m=0.2, outline=None)
        assert plan.robot_front_m == ROBOT_RADIUS_DEFAULT
        assert plan.robot_radius_m == ROBOT_RADIUS_DEFAULT
        assert plan.clear_path == [(14.0, 0.0), (14.0, 2.0)]

    def test_robot_outline(self) -> None:
        outline = RobotOutline(
            footprint=[(0.4, 0.3), (-0.2, 0.3), (-0.2, -0.3), (0.4, -0.3)],
            footprint_source=OUTLINE_SOURCE_CONFIG,
        )
        plan = HeldVehiclePlan.from_actor(self._actor(), vehicle_radius_m=0.2, outline=outline)
        assert plan.robot_front_m == pytest.approx(0.4)
        assert plan.robot_radius_m == pytest.approx(0.5)
