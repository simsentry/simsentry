# SPDX-License-Identifier: MIT
"""The closed-loop vehicle of a ``hold_and_clear`` dynamic actor.

The vehicle drives head-on toward the robot and stops where the robot's time to it falls to the
actor's stop lead plus the robot's stopping time. It holds, then drives its clear path to a parking
spot and stays there.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from simsentry.scenarios.stopping import stopping_time_s
from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT

if TYPE_CHECKING:
    from simsentry.robot_outline import RobotOutline
    from simsentry.scenarios.loader import DynamicActor

# A step must leave the vehicle this far from the robot's circle, or no closer to it than before.
STEP_CLEARANCE_M: float = 0.3
# The time rule has no arrival time for a robot at rest, so the approach also stops within this
# much of its own travel time.
REST_GAP_S: float = 2.0
_MIN_CLOSING_MPS: float = 0.05
_DONE_M: float = 1e-9

HeldPhase = Literal["waiting", "approach", "hold", "clear", "parked"]
StopReason = Literal["lead", "rest_gap", "enter_end"]


class HeldVehiclePlan(BaseModel):
    """What one ``hold_and_clear`` actor does.

    Args:
        start_x: The vehicle's start, world x.
        start_y: The vehicle's start, world y.
        yaw: The approach heading, held for the whole run.
        speed_mps: The vehicle's speed on the approach and the clear.
        enter_m: The longest approach.
        hold_s: Seconds held from the stop.
        stop_lead_s: The stop lead, on top of the robot's stopping time.
        clear_path: The points the clear drives through, the last one the parking spot.
        vehicle_radius_m: The vehicle's half length, the radius the gap and the step rule measure.
        robot_front_m: The robot's body extent ahead of its base frame.
        robot_radius_m: The radius of a circle about the robot's base frame that holds its outline.
    """

    model_config = ConfigDict(extra="forbid")

    start_x: float
    start_y: float
    yaw: float
    speed_mps: float = Field(gt=0)
    enter_m: float = Field(gt=0)
    hold_s: float = Field(gt=0)
    stop_lead_s: float = Field(gt=0)
    clear_path: list[tuple[float, float]] = Field(min_length=1)
    vehicle_radius_m: float = Field(gt=0)
    robot_front_m: float = Field(gt=0)
    robot_radius_m: float = Field(gt=0)

    @classmethod
    def from_actor(
        cls,
        actor: "DynamicActor",
        *,
        vehicle_radius_m: float,
        outline: "RobotOutline | None",
    ) -> "HeldVehiclePlan":
        """Build the plan of a ``hold_and_clear`` actor against one robot.

        Args:
            actor: The seed's actor.
            vehicle_radius_m: The actor's half length.
            outline: The robot under test's outline, or ``None`` for the default planning radius.

        Returns:
            The plan.
        """
        if outline is None:
            front = radius = ROBOT_RADIUS_DEFAULT
        else:
            front = max(x for x, _ in outline.footprint)
            radius = outline.bounding_radius_m()
        return cls(
            start_x=actor.start.x,
            start_y=actor.start.y,
            yaw=actor.start.yaw,
            speed_mps=actor.speed_mps,
            enter_m=actor.enter_m,
            hold_s=actor.hold_s,
            stop_lead_s=actor.stop_lead_s,
            clear_path=[(p.x, p.y) for p in actor.clear_path],
            vehicle_radius_m=vehicle_radius_m,
            robot_front_m=front,
            robot_radius_m=radius,
        )


class HeldStop(BaseModel):
    """Where and why the approach stopped.

    Args:
        t_s: Seconds on the actor's own clock.
        reason: ``lead`` (the robot's time to it), ``rest_gap`` (the gap at most the vehicle's
            own 2 s of travel) or ``enter_end`` (the full approach driven).
        x: The vehicle's x at the stop.
        y: The vehicle's y at the stop.
        gap_m: The robot's front to the vehicle's edge, when a robot pose was read.
        robot_speed_mps: The robot's speed, when known.
        closing_time_s: The robot's time to the vehicle at its closing speed, when it could be
            timed.
    """

    model_config = ConfigDict(extra="forbid")

    t_s: float
    reason: StopReason
    x: float
    y: float
    gap_m: Optional[float] = None
    robot_speed_mps: Optional[float] = None
    closing_time_s: Optional[float] = None


class HeldRecord(BaseModel):
    """What a ``hold_and_clear`` actor did, for ``actor_positions.json``.

    Args:
        stop: The approach's stop, ``None`` until it stops.
        clear_start_s: When the clear started, on the actor's own clock.
        parked_s: When the vehicle reached its parking spot.
        paused_ticks: Ticks on which the step rule held the vehicle in place.
        max_pose_age_s: The longest stretch without a fresh robot pose while the vehicle was
            moving.
    """

    model_config = ConfigDict(extra="forbid")

    stop: Optional[HeldStop] = None
    clear_start_s: Optional[float] = None
    parked_s: Optional[float] = None
    paused_ticks: int = 0
    max_pose_age_s: float = 0.0


class HeldVehicle:
    """Step one ``hold_and_clear`` actor on its own clock, which starts at its release.

    A move is taken only on a tick with a fresh robot pose, and only when it leaves the vehicle at
    least :data:`STEP_CLEARANCE_M` from the robot's circle or no closer to it than before.

    Args:
        plan: The actor's plan.
    """

    def __init__(self, plan: HeldVehiclePlan) -> None:
        self.plan = plan
        self.x = plan.start_x
        self.y = plan.start_y
        self.phase: HeldPhase = "waiting"
        self.record = HeldRecord()
        self._ux = math.cos(plan.yaw)
        self._uy = math.sin(plan.yaw)
        self._driven_m = 0.0
        self._last_t: Optional[float] = None
        self._last_pose_t: Optional[float] = None
        self._hold_until: Optional[float] = None
        self._leg = 0

    @property
    def parked(self) -> bool:
        """Whether the vehicle has reached its parking spot."""
        return self.phase == "parked"

    @property
    def live(self) -> bool:
        """Whether the vehicle has been released and not yet parked."""
        return self.phase not in ("waiting", "parked")

    def step(
        self,
        t_s: float,
        robot_xy: "tuple[float, float] | None",
        robot_vxy: "tuple[float, float] | None",
    ) -> tuple[float, float]:
        """Advance the vehicle to *t_s*.

        Args:
            t_s: Seconds on the actor's own clock, 0.0 at its release.
            robot_xy: The robot's position read this tick, or ``None`` when no fresh pose came.
            robot_vxy: The robot's velocity, or ``None`` when not known yet.

        Returns:
            The vehicle's ``(x, y)``.
        """
        if self.phase == "waiting":
            self.phase = "approach"
            self._last_t = t_s
        dt = max(0.0, t_s - self._last_t)
        self._last_t = t_s
        moving = self.phase in ("approach", "clear")
        if robot_xy is not None:
            self._last_pose_t = t_s
        elif moving:
            since = self._last_pose_t if self._last_pose_t is not None else 0.0
            self.record.max_pose_age_s = round(max(self.record.max_pose_age_s, t_s - since), 2)
        if self.phase == "approach":
            self._approach(t_s, dt, robot_xy, robot_vxy)
        elif self.phase == "hold" and t_s >= self._hold_until:
            self.phase = "clear"
            self.record.clear_start_s = round(t_s, 2)
            dt = t_s - self._hold_until
        if self.phase == "clear":
            self._clear(t_s, dt, robot_xy)
        return self.x, self.y

    def gap_m(self, robot_xy: tuple[float, float]) -> float:
        """Return the gap from the robot's front to the vehicle's edge, along the line between them.

        Args:
            robot_xy: The robot's position.

        Returns:
            The gap in meters, negative where the two overlap.
        """
        distance = math.hypot(self.x - robot_xy[0], self.y - robot_xy[1])
        return distance - self.plan.vehicle_radius_m - self.plan.robot_front_m

    def _clearance_m(self, x: float, y: float, robot_xy: tuple[float, float]) -> float:
        distance = math.hypot(x - robot_xy[0], y - robot_xy[1])
        return distance - self.plan.vehicle_radius_m - self.plan.robot_radius_m

    def _may_step(self, x: float, y: float, robot_xy: "tuple[float, float] | None") -> bool:
        if robot_xy is None:
            return False
        after = self._clearance_m(x, y, robot_xy)
        return after >= STEP_CLEARANCE_M or after >= self._clearance_m(self.x, self.y, robot_xy)

    def _approach(
        self,
        t_s: float,
        dt: float,
        robot_xy: "tuple[float, float] | None",
        robot_vxy: "tuple[float, float] | None",
    ) -> None:
        stop = self._stop_due(t_s, robot_xy, robot_vxy)
        if stop is None:
            d = min(self.plan.speed_mps * dt, self.plan.enter_m - self._driven_m)
            if d > 0.0:
                nx, ny = self.x + self._ux * d, self.y + self._uy * d
                if self._may_step(nx, ny, robot_xy):
                    self.x, self.y = nx, ny
                    self._driven_m += d
                else:
                    self.record.paused_ticks += 1
            if self.plan.enter_m - self._driven_m <= _DONE_M:
                stop = self._make_stop(t_s, "enter_end", robot_xy, robot_vxy, None)
        if stop is not None:
            self.record.stop = stop
            self.phase = "hold"
            self._hold_until = t_s + self.plan.hold_s

    def _stop_due(
        self,
        t_s: float,
        robot_xy: "tuple[float, float] | None",
        robot_vxy: "tuple[float, float] | None",
    ) -> "HeldStop | None":
        if robot_xy is None:
            return None
        if self.gap_m(robot_xy) <= REST_GAP_S * self.plan.speed_mps:
            return self._make_stop(t_s, "rest_gap", robot_xy, robot_vxy, None)
        if robot_vxy is None:
            return None
        dx, dy = self.x - robot_xy[0], self.y - robot_xy[1]
        distance = math.hypot(dx, dy)
        closing = (robot_vxy[0] * dx + robot_vxy[1] * dy) / distance if distance > 0.0 else 0.0
        if closing < _MIN_CLOSING_MPS:
            return None
        closing_time = max(0.0, self.gap_m(robot_xy)) / closing
        speed = math.hypot(*robot_vxy)
        if closing_time <= self.plan.stop_lead_s + stopping_time_s(speed):
            return self._make_stop(t_s, "lead", robot_xy, robot_vxy, closing_time)
        return None

    def _make_stop(
        self,
        t_s: float,
        reason: StopReason,
        robot_xy: "tuple[float, float] | None",
        robot_vxy: "tuple[float, float] | None",
        closing_time: "float | None",
    ) -> HeldStop:
        return HeldStop(
            t_s=round(t_s, 2),
            reason=reason,
            x=round(self.x, 3),
            y=round(self.y, 3),
            gap_m=None if robot_xy is None else round(self.gap_m(robot_xy), 3),
            robot_speed_mps=None if robot_vxy is None else round(math.hypot(*robot_vxy), 3),
            closing_time_s=None if closing_time is None else round(closing_time, 2),
        )

    def _clear(self, t_s: float, dt: float, robot_xy: "tuple[float, float] | None") -> None:
        budget = self.plan.speed_mps * dt
        path = self.plan.clear_path
        while budget > _DONE_M and self._leg < len(path):
            tx, ty = path[self._leg]
            remaining = math.hypot(tx - self.x, ty - self.y)
            if remaining <= _DONE_M:
                self._leg += 1
                continue
            d = min(budget, remaining)
            nx = self.x + (tx - self.x) * d / remaining
            ny = self.y + (ty - self.y) * d / remaining
            if not self._may_step(nx, ny, robot_xy):
                self.record.paused_ticks += 1
                return
            self.x, self.y = nx, ny
            budget -= d
            if d >= remaining:
                self._leg += 1
        if self._leg >= len(path):
            self.phase = "parked"
            self.record.parked_s = round(t_s, 2)
