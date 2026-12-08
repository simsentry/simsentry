# SPDX-License-Identifier: MIT
"""Drive preflight: measure how the robot answers commands before Nav2 launches.

After the robot is spawned and before any navigation infrastructure
launches, the probe measures the robot with nothing commanded, then under
a forward ``/cmd_vel`` command, then under in-place turns of increasing
rate. It records how fast the robot moves on its own, whether a forward
command moves ``/odom`` along the robot's heading, and the slowest turn
the robot makes. A drivetrain defect that no file reveals statically
becomes an immediate, named error instead of an opaque ``goal_reached``
timeout after the whole navigation budget.

Subprocess-only, matching SimSentry's ROS 2 interaction model: one
long-lived ``ros2 topic echo`` streams ``/odom``, one streams ``/cmd_vel``,
and every command is a ``ros2 topic pub``. Every window is measured on the
odometry header stamps, so it is a window of sim time and does not depend
on how fast the host runs. The ``/cmd_vel`` stream shows when a command
has reached the topic. The robot's own subscriber can take a second or more
longer. Each turn is therefore measured only once odometry shows the robot
at rest before it and turning after it, so publisher discovery never reads
as a robot that did not respond.

The pure evaluators take recorded samples, so unit tests and recorded
fixtures reach every verdict without a ROS 2 stack.
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field

from simsentry.adapters.process_group import (
    popen_session_leader,
    subprocess_environment,
    terminate_process_group,
)
from simsentry.adapters.clock import ClockControlReader
from simsentry.adapters.sim_wait import (
    SIMULATOR_STOPPED_STATUS,
    ControlReader,
    SimProgress,
    SimulatorStoppedError,
    SimWaitRecord,
    past_limit_s,
    simulator_stopped_text,
    topic_readers_silent_text,
    wait_on_simulator,
)
from simsentry.eval.metrics import TopicStreamReader, parse_odom_document

logger = logging.getLogger(__name__)

_ODOM_TOPIC: str = "/odom"
_ODOM_TYPE: str = "nav_msgs/msg/Odometry"
_CMD_VEL_TOPIC: str = "/cmd_vel"
_CMD_VEL_TYPE: str = "geometry_msgs/msg/Twist"

DRIVE_PROBE_ODOM_LOG_NAME: str = "drive_probe_odom.log"
DRIVE_PROBE_CMD_VEL_LOG_NAME: str = "drive_probe_cmd_vel.log"

# Seconds to wait for the first stamped /odom sample, on the wall clock and on
# the simulation clock. A freshly launched engine can spend tens of wall
# seconds initializing sensors before its first publish on a host far below
# real time. A healthy robot must never lose that race.
_PRESENCE_TIMEOUT_S: float = 60.0

# Documents that arrive without a parseable stamp and pose before the probe
# stops waiting for one that parses.
_UNPARSEABLE_LIMIT: int = 5

# Wall seconds for a published command to appear on /cmd_vel. A fresh
# ros2 topic pub pays node startup and DDS discovery, which takes tens of
# seconds on a host running several stacks at once.
_COMMAND_WAIT_S: float = 30.0

# Wall seconds for any sim-time window to elapse. The slowest host tolerated
# runs at a tenth of real time.
_SIM_WINDOW_WALL_CAP_S: float = 120.0

# Odometry can trail the simulation clock by one publish period, and 1 s covers a 1 Hz publisher.
_STAMP_LAG_ALLOWANCE_S: float = 1.0

_POLL_INTERVAL_S: float = 0.05
_PUBLISH_RATE_HZ: float = 10.0

_BASELINE_WINDOW_S: float = 2.0

# Planar speed with nothing commanded above which the run warns that the
# robot is not at rest. A robot that settles reads a few millimeters per
# second at most, and one that rolls on its own reads tens.
IDLE_DRIFT_TOLERANCE_MPS: float = 0.005

# The probe refuses a robot whose idle drift reaches this command, because
# commanded motion could then not be told apart from the drift.
PROBE_FORWARD_SPEED_MPS: float = 0.1

# Decimal places of the recorded idle drift. The refusal compares the same
# rounded value the report reads, so no drift near the forward command falls
# between the two.
_IDLE_DRIFT_DECIMALS: int = 4

_IDLE_DRIFT_HINT: str = "check the asset's wheel and caster contact with the floor"

_ODOMETRY_SOURCE_HINT: str = (
    "check that odometry is computed from the robot's own chassis or wheels"
)

DRIVE_PREFLIGHT_BUDGET_EXHAUSTED: str = "Wall-clock budget exhausted during drive preflight"

# Displacement along the heading, net of idle drift, that counts as the drive
# moving the robot: well below what the nudge produces and well above
# millimeter-scale odometry noise.
_MIN_FORWARD_M: float = 0.015

# Sim seconds the forward command holds before a robot that has not moved is
# judged not to respond. At the probe speed that is half a meter of travel.
_NUDGE_WINDOW_S: float = 5.0

# Sim seconds between a command appearing on /cmd_vel and the start of its
# measurement, so the robot's own subscriber has matched and the drive has
# accelerated.
_COMMAND_SETTLE_S: float = 0.5

_FORWARD_RESPONSE_WINDOW_S: float = 0.5
_YAW_MEASURE_WINDOW_S: float = 1.0
_MIN_SLOPE_POINTS: int = 3

# Sim seconds of samples behind a reading of whether the robot is stopped or
# turning.
_MOTION_SPAN_S: float = 0.3

# Sim seconds the probe waits for the robot to stop, and for a turn to start.
# The robot's own subscriber can match a new publisher a second or more after
# the probe's /cmd_vel echo does, so a command is in effect only once odometry
# shows it. A turn that has not started by then reads as no turn.
_REST_WAIT_S: float = 5.0
_ONSET_WAIT_S: float = 4.0

# Planar speed, net of idle drift, below which the robot counts as stopped.
_REST_SPEED_MPS: float = 0.01

# Drive target below which the drive counts as stopped. A zero command sets the
# target to 0, and the waffle's slowest probe turn sets each wheel's target to 0.22 rad/s.
_STOPPED_TARGET_RADPS: float = 0.001

YAW_PROBE_RATES_RADPS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50)

# Turn rate, net of idle yaw drift, that counts as the robot turning. Below a
# drive's turn floor the chassis reads a few thousandths of a radian per second.
_MIN_YAW_RESPONSE_RADPS: float = 0.02

_HEADING_RESTORE_TOLERANCE_RAD: float = 0.05
_HEADING_RESTORE_WINDOW_S: float = 5.0

# A forward command at the probe speed asks a wheel of any plausible radius
# for well over this rate.
_WHEEL_TURNING_MIN_RADPS: float = 0.1

_FLOAT = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"

_RE_TWIST_LINEAR_X = re.compile(r"^linear:\s*\n\s+x:\s*" + _FLOAT, re.MULTILINE)
_RE_TWIST_ANGULAR_Z = re.compile(
    r"^angular:\s*\n\s+x:\s*[^\n]+\n\s+y:\s*[^\n]+\n\s+z:\s*" + _FLOAT, re.MULTILINE
)


class OdomSample(NamedTuple):
    """One stamped odometry pose: sim time, planar position and heading."""

    t: float
    x: float
    y: float
    yaw: float


class IdleDrift(NamedTuple):
    """Motion measured over a window with nothing commanded.

    Attributes:
        speed_mps: Planar speed of the net displacement over the window.
        vx_mps: The x component of that velocity, in the odometry frame.
        vy_mps: The y component of that velocity, in the odometry frame.
        yaw_rate_radps: Signed heading change over the window per second.
        window_s: First and last sample stamps of the window.
    """

    speed_mps: float
    vx_mps: float
    vy_mps: float
    yaw_rate_radps: float
    window_s: tuple[float, float]


class Displacement(NamedTuple):
    """Planar displacement of an odometry sample from a reference sample.

    Attributes:
        forward: The component along the reference sample's heading.
        total: The magnitude.
    """

    forward: float
    total: float


class DriveHints(NamedTuple):
    """Engine-specific advice appended to each drive verdict."""

    no_odometry: str
    unwired: str
    inverted: str
    off_heading: str
    held: str
    no_torque: str


GAZEBO_DRIVE_HINTS = DriveHints(
    no_odometry=(
        "check the URDF's diff-drive plugin exists, publishes odometry, and is not "
        "under a ROS namespace (odometry must reach /odom exactly)"
    ),
    unwired=(
        "check the diff-drive plugin's joint names match the URDF and that /cmd_vel "
        "is not remapped or namespaced"
    ),
    inverted=(
        "check the drive-wheel joint <axis> signs in the URDF against the diff-drive "
        "plugin's forward convention (a sign-flipped axis drives the robot away from "
        "every goal)"
    ),
    off_heading="check the wheel joint axes and wheel separation in the diff-drive plugin",
    held=(
        "Check that the wheels are not inside the floor or another collider "
        "(robot.spawn_z_offset lifts the spawn) and that they have friction against the floor"
    ),
    no_torque="Check that the diff-drive plugin's <max_wheel_torque> is above zero",
)


class YawResponse(BaseModel):
    """The robot's measured turn at one commanded rate.

    Attributes:
        commanded_radps: The commanded turn rate magnitude.
        ccw_radps: Measured yaw rate under the counterclockwise command, net
            of idle yaw drift, or ``None`` when it was not measured.
        cw_radps: Measured yaw rate under the clockwise command, likewise.
        ccw_window_s: Sim-time window the counterclockwise rate was read over.
        cw_window_s: Sim-time window the clockwise rate was read over.
    """

    model_config = ConfigDict(extra="forbid")

    commanded_radps: float
    ccw_radps: float | None = None
    cw_radps: float | None = None
    ccw_window_s: tuple[float, float] | None = None
    cw_window_s: tuple[float, float] | None = None


class DriveState(BaseModel):
    """Readings that separate a held robot from an unwired drive.

    Attributes:
        chassis_moved_m: Ground-truth planar distance the chassis moved under
            the forward command, or ``None`` without ground truth.
        chassis_forward_m: Ground-truth displacement of the chassis along the
            heading it had when the command started, or ``None`` without
            ground truth.
        wheel_speed_radps: Fastest drive wheel speed under the command, or
            ``None`` without a wheel reading.
        drive_target_radps: Largest velocity target the drive joints held
            under the command, or ``None`` without a target reading.
    """

    model_config = ConfigDict(extra="forbid")

    chassis_moved_m: float | None = None
    chassis_forward_m: float | None = None
    wheel_speed_radps: float | None = None
    drive_target_radps: float | None = None


class FirstTurnStep(BaseModel):
    """The first turn step a Nav2 node allows from rest.

    Attributes:
        node: The node and plugin id, e.g. ``"controller_server FollowPath"``.
        plugin: The plugin class the parameters name.
        step_radps: The turn rate the node's first step from rest is limited to.
        formula: The parameters behind the step, e.g.
            ``"az_max 3.5 × model_dt 0.05"``.
    """

    model_config = ConfigDict(extra="forbid")

    node: str
    plugin: str
    step_radps: float
    formula: str


class StartOffset(BaseModel):
    """The robot's ground-truth offset from the seed start when measurement began.

    Attributes:
        distance_m: Planar distance from the seed start.
        heading_rad: Heading minus the seed start's heading, wrapped to ``[-π, π)``.
        stamp_s: Sim time of the ground-truth sample.
    """

    model_config = ConfigDict(extra="forbid")

    distance_m: float
    heading_rad: float
    stamp_s: float


class DriveProbeRecord(BaseModel):
    """What the drive probe measured, recorded in the replay bundle.

    Attributes:
        baseline_window_s: Sim-time window of the idle drift reading.
        idle_drift_mps: Planar speed with nothing commanded.
        idle_yaw_drift_radps: Signed yaw rate with nothing commanded.
        forward_command_mps: The forward command the probe published.
        forward_window_s: Sim-time window of the forward command, from the
            last idle sample to the verdict sample.
        forward_moved_m: Displacement along the heading under the forward
            command, net of idle drift.
        forward_response_mps: Measured speed along the heading at the end of
            the forward command, or ``None`` when too few samples covered it.
        drive_state: Readings taken when the forward command moved nothing,
            or moved the robot backward.
        yaw_steps: One entry per turn rate probed, slowest first.
        yaw_floor_radps: The slowest probed rate the robot turned at in both
            directions, or ``None`` when it turned at none of them.
        yaw_probe_complete: Whether the turn probe reached a verdict. A probe
            cut short by the wall-clock budget or by stalled odometry stamps
            leaves ``yaw_floor_radps`` unmeasured rather than absent.
        heading_offset_rad: Heading change from before the probe to after it.
        first_turn_steps: The first turn steps Nav2's parameters allow from
            rest, filled in once the parameters are built.
        first_turn_step_notes: Nodes whose first turn step could not be
            compared with the turn floor, and why.
        turn_step_conflict: The conflict between the turn floor and a first
            turn step, or ``None`` when there is none.
        stop_drive_target_radps: Largest velocity target the drive joints
            held when the probe returned, or ``None`` without a target reading.
        start_offset: The robot's offset from the seed start at the first
            ground-truth sample the engine recorded after measurement began,
            filled in once measurement stops. ``None`` when the engine records
            no ground-truth track or the run ended before measurement.
    """

    model_config = ConfigDict(extra="forbid")

    baseline_window_s: tuple[float, float]
    idle_drift_mps: float
    idle_yaw_drift_radps: float
    forward_command_mps: float
    forward_window_s: tuple[float, float] | None = None
    forward_moved_m: float | None = None
    forward_response_mps: float | None = None
    drive_state: DriveState | None = None
    yaw_steps: list[YawResponse] = Field(default_factory=list)
    yaw_floor_radps: float | None = None
    yaw_probe_complete: bool = False
    heading_offset_rad: float | None = None
    first_turn_steps: list[FirstTurnStep] = Field(default_factory=list)
    first_turn_step_notes: list[str] = Field(default_factory=list)
    turn_step_conflict: str | None = None
    stop_drive_target_radps: float | None = None
    start_offset: StartOffset | None = None


class DrivePreflightOutcome(BaseModel):
    """Verdict of a drive preflight probe.

    Attributes:
        ok: Whether the drive moved the robot the way it was told.
        timed_out: The caller's wall-clock budget expired before the probe
            reached a verdict; ``ok`` is ``False`` but says nothing about
            the drivetrain.
        message: Human-readable summary suitable for an error or log line.
        detail: Per-check status, for logging and test assertions.
        record: What the probe measured, or ``None`` when it ended before
            the idle drift reading.
        simulator_stopped: The simulator stalled, or advanced too little,
            for the probe to finish; ``ok`` is ``False`` but says nothing
            about the drivetrain.
        readers_silent: The probe's ``/odom`` reader and a second reader of
            the clock both received nothing; ``ok`` is ``False`` but says
            nothing about the drivetrain.
        sim_waits: The record of each wait the probe ended at its limit only
            once the limit had passed on the wall clock and on the simulation clock.
    """

    model_config = ConfigDict(extra="forbid")

    ok: bool
    timed_out: bool = False
    simulator_stopped: bool = False
    readers_silent: bool = False
    sim_waits: list[SimWaitRecord] = Field(default_factory=list)
    message: str
    detail: dict[str, str] = Field(default_factory=dict)
    record: DriveProbeRecord | None = None


class DrivePreflightTimeout(RuntimeError):
    """The setup budget expired before the adapter's drive probe reached a verdict.

    The message is the probe's own, and says nothing about the drivetrain.
    """


class DriveProbeReaderExited(RuntimeError):
    """A topic reader of the drive probe exited, so the probe reached no verdict on the robot.

    The message is the reader's exit and the last line it printed.
    """


class DriveStateSource(Protocol):
    """Engine readings the probe takes when a forward command moves nothing."""

    def chassis_pose(self) -> tuple[float, float, float] | None:
        """Return the chassis ground-truth ``(x, y, yaw)``, or ``None``."""

    def drive_response(self) -> DriveState:
        """Return the wheel speed and drive target under the current command."""

    def drive_target(self) -> float | None:
        """Return the drive joints' largest velocity target, or ``None`` without a reading."""

    def sim_waits(self) -> list[SimWaitRecord]:
        """Return the record of each reading that waited a second or more on the simulator, oldest first."""


# A drive with no publisher left keeps its last command, so the zero stays until Nav2 takes over.
class HeldStop:
    """The drive probe's last zero ``/cmd_vel`` publisher, kept until the caller releases it."""

    def __init__(self) -> None:
        self._publisher: Any = None
        self._end: Callable[[Any], None] | None = None

    def hold(self, publisher: Any, end: Callable[[Any], None]) -> None:
        """Keep *publisher* running until :meth:`release`, which calls *end* on it."""
        self.release()
        self._publisher, self._end = publisher, end

    def release(self) -> None:
        """End the held publisher, if one is held."""
        publisher, end = self._publisher, self._end
        self._publisher, self._end = None, None
        if publisher is not None and end is not None:
            end(publisher)


def twist_yaml(linear_x: float, angular_z: float = 0.0) -> str:
    """Build the YAML argument for a planar ``geometry_msgs/Twist`` publish."""
    return (
        f"{{linear: {{x: {linear_x}, y: 0.0, z: 0.0}}, "
        f"angular: {{x: 0.0, y: 0.0, z: {angular_z}}}}}"
    )


def parse_odom_sample(text: str) -> OdomSample | None:
    """Parse one ``/odom`` echo document, or return ``None`` without a stamp and pose."""
    parsed = parse_odom_document(text)
    if parsed is None:
        return None
    t, x, y, yaw, _speed = parsed
    return OdomSample(t, x, y, yaw)


def parse_twist_command(text: str) -> tuple[float, float] | None:
    """Parse ``(linear.x, angular.z)`` from one ``/cmd_vel`` echo document, or ``None``."""
    linear = _RE_TWIST_LINEAR_X.search(text)
    angular = _RE_TWIST_ANGULAR_Z.search(text)
    if linear is None or angular is None:
        return None
    return (float(linear.group(1)), float(angular.group(1)))


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _unwrapped_yaws(samples: Sequence[OdomSample]) -> list[float]:
    if not samples:
        return []
    yaws = [samples[0].yaw]
    for previous, sample in zip(samples, samples[1:]):
        yaws.append(yaws[-1] + _wrap_angle(sample.yaw - previous.yaw))
    return yaws


def _slope(points: Sequence[tuple[float, float]]) -> float | None:
    """Least-squares slope of ``(t, value)`` points, or ``None`` below three distinct stamps."""
    if len(points) < _MIN_SLOPE_POINTS:
        return None
    n = len(points)
    mean_t = sum(t for t, _ in points) / n
    mean_v = sum(v for _, v in points) / n
    var_t = sum((t - mean_t) ** 2 for t, _ in points)
    if var_t <= 0.0:
        return None
    return sum((t - mean_t) * (v - mean_v) for t, v in points) / var_t


def measure_idle_drift(samples: Sequence[OdomSample]) -> IdleDrift | None:
    """Measure the robot's motion over samples taken with nothing commanded.

    Args:
        samples: Stamped odometry samples, oldest first.

    Returns:
        The net velocity and yaw rate over the samples, or ``None`` when
        they span no sim time.
    """
    if len(samples) < 2:
        return None
    first, last = samples[0], samples[-1]
    span = last.t - first.t
    if span <= 0.0:
        return None
    vx = (last.x - first.x) / span
    vy = (last.y - first.y) / span
    yaws = _unwrapped_yaws(samples)
    return IdleDrift(
        speed_mps=math.hypot(vx, vy),
        vx_mps=vx,
        vy_mps=vy,
        yaw_rate_radps=(yaws[-1] - yaws[0]) / span,
        window_s=(first.t, last.t),
    )


def evaluate_idle_drift(
    drift: IdleDrift, forward_speed_mps: float
) -> Optional[DrivePreflightOutcome]:
    """Refuse a robot whose idle drift reaches the probe's forward command.

    Args:
        drift: The idle drift reading.
        forward_speed_mps: The forward command the probe publishes.

    Returns:
        A failing outcome when the drift speed, rounded as the record stores
        it, is at least *forward_speed_mps*, else ``None``.
    """
    if round(drift.speed_mps, _IDLE_DRIFT_DECIMALS) < forward_speed_mps:
        return None
    span = drift.window_s[1] - drift.window_s[0]
    return DrivePreflightOutcome(
        ok=False,
        message=(
            f"/odom moved at {drift.speed_mps:.3f} m/s over {span:.1f} s of sim time with "
            f"nothing commanded, at or above the probe's {forward_speed_mps:.2f} m/s forward "
            f"command: no drive verdict can be attributed to the robot's commands. Nothing "
            f"was commanded, so the motion is the robot's own; {_IDLE_DRIFT_HINT}"
        ),
        detail={"odom": "ok", "idle_drift": f"{drift.speed_mps:.4f} m/s (at or above the command)"},
    )


def describe_idle_drift(record: DriveProbeRecord | None, *, measured: bool) -> str | None:
    """Describe an idle drift the probe warned about, or return ``None``.

    Args:
        record: The drive probe record, or ``None`` when no probe ran.
        measured: Whether measurement began. The text says the run's gate
            readings can include the motion only when it did.

    Returns:
        The drift's speed, yaw rate and sim-time window, and the robot's
        offset from the seed start when measurement began where the record
        holds one. ``None`` below :data:`IDLE_DRIFT_TOLERANCE_MPS`, and at or
        above the forward command, where the probe refused the robot with a
        message that names the drift.
    """
    if record is None or not (
        IDLE_DRIFT_TOLERANCE_MPS <= record.idle_drift_mps < record.forward_command_mps
    ):
        return None
    window_start, window_end = record.baseline_window_s
    sentences = [
        f"the robot moved at {record.idle_drift_mps:.3f} m/s and turned at "
        f"{abs(record.idle_yaw_drift_radps):.3f} rad/s with nothing commanded "
        f"(sim time {window_start:.1f} to {window_end:.1f} s)"
    ]
    offset = record.start_offset
    if offset is not None:
        sentences.append(
            f"When measurement began it was {offset.distance_m:.2f} m and "
            f"{abs(offset.heading_rad):.2f} rad from the seed start"
        )
    if measured:
        sentences.append("The run's gate readings can include that motion")
    sentences[-1] += f"; {_IDLE_DRIFT_HINT}"
    return ". ".join(sentences)


def fill_start_offset(
    record: DriveProbeRecord | None,
    track: Sequence[tuple[float, float, float, float, float]],
    start: tuple[float, float, float],
    *,
    label: str,
) -> DriveProbeRecord | None:
    """Fill in the robot's offset from the seed start when measurement began.

    Logs a warning naming the offset when the probe measured an idle drift at
    or above :data:`IDLE_DRIFT_TOLERANCE_MPS`.

    Args:
        record: The drive probe record, or ``None`` when no probe ran.
        track: The engine's ground-truth ``(t, x, y, yaw, speed)`` samples
            from measurement start, oldest first, in the frame of *start*.
        start: The seed's start pose ``(x, y, yaw)``.
        label: The scenario (and env) the log line names.

    Returns:
        *record* with ``start_offset`` read from the track's first sample, or
        *record* unchanged when either is empty.
    """
    if record is None or not track:
        return record
    stamp, x, y, yaw, _speed = track[0]
    offset = StartOffset(
        distance_m=round(math.hypot(x - start[0], y - start[1]), 4),
        heading_rad=round(_wrap_angle(yaw - start[2]), 4),
        stamp_s=stamp,
    )
    if record.idle_drift_mps >= IDLE_DRIFT_TOLERANCE_MPS:
        logger.warning(
            "[%s] When measurement began the robot was %.2f m and %.2f rad from the seed "
            "start, after it moved on its own at %.3f m/s during the drive probe",
            label,
            offset.distance_m,
            abs(offset.heading_rad),
            record.idle_drift_mps,
        )
    return record.model_copy(update={"start_offset": offset})


ROBOT_POSE_READ_TRIES: int = 3
_ROBOT_POSE_RETRY_S: float = 1.0

START_POSE_READ_FAILED: str = (
    f"Start pose read failed: the engine reported no robot pose in {ROBOT_POSE_READ_TRIES} reads, "
    "so AMCL cannot start at the robot's pose"
)


class StartPoseReadError(RuntimeError):
    """The engine reported no robot pose in :data:`ROBOT_POSE_READ_TRIES` reads."""


def read_start_pose(
    read: Callable[[], tuple[float, float, float] | None],
    start: tuple[float, float, float],
    *,
    label: str,
) -> tuple[float, float, float]:
    """Return where the robot stands after its drive probe, as the engine reports it.

    The pose and its offset from the seed start are logged, so a bundle's
    log names the start AMCL was given.

    Args:
        read: Returns the robot's ``(x, y, yaw)`` in the seed frame, or
            ``None`` when the engine reported none.
        start: The seed's start pose ``(x, y, yaw)``.
        label: Names the run in log lines.

    Returns:
        The pose.

    Raises:
        StartPoseReadError: If :data:`ROBOT_POSE_READ_TRIES` reads in a row
            gave no pose. The message is :data:`START_POSE_READ_FAILED`,
            followed by what the last read raised when it raised.
    """
    last_error: str | None = None
    for attempt in range(1, ROBOT_POSE_READ_TRIES + 1):
        try:
            pose = read()
            last_error = None
        except Exception as exc:
            logger.warning("[%s] Robot pose read %d failed: %s", label, attempt, exc)
            pose = None
            last_error = str(exc)
        if pose is not None:
            x, y, yaw = pose
            logger.info(
                "[%s] AMCL starts at (%.3f, %.3f, %.3f rad), the robot's pose after the "
                "drive probe, %.3f m and %.3f rad from the seed start",
                label,
                x,
                y,
                yaw,
                math.hypot(x - start[0], y - start[1]),
                abs(_wrap_angle(yaw - start[2])),
            )
            return (x, y, yaw)
        if attempt < ROBOT_POSE_READ_TRIES:
            time.sleep(_ROBOT_POSE_RETRY_S)
    message = START_POSE_READ_FAILED
    if last_error is not None:
        message = f"{message}. The last read failed: {last_error}"
    logger.error("[%s] %s", label, message)
    raise StartPoseReadError(message)


def _project(reference: OdomSample, dx: float, dy: float) -> Displacement:
    forward = dx * math.cos(reference.yaw) + dy * math.sin(reference.yaw)
    return Displacement(forward, math.hypot(dx, dy))


def displacement(reference: OdomSample, sample: OdomSample) -> Displacement:
    """Return the displacement of *sample* from *reference* as odometry reports it.

    Odometry anchored at the world spawn pose and odometry zeroed at the
    start pose both read correctly, because the projection uses the
    reference sample's own heading.
    """
    return _project(reference, sample.x - reference.x, sample.y - reference.y)


def net_displacement(reference: OdomSample, sample: OdomSample, drift: IdleDrift) -> Displacement:
    """Return the displacement of *sample* from *reference*, net of idle drift.

    The drift is subtracted at its measured velocity over the time between
    the two samples, so the reading is right only while the drift stays constant.
    """
    dt = sample.t - reference.t
    return _project(
        reference,
        sample.x - reference.x - drift.vx_mps * dt,
        sample.y - reference.y - drift.vy_mps * dt,
    )


def _motion_direction(
    moved: Displacement, min_forward_m: float
) -> Literal["forward", "backward", "sideways", "none"]:
    if moved.forward >= min_forward_m:
        return "forward"
    if moved.forward <= -min_forward_m:
        return "backward"
    if moved.total >= min_forward_m:
        return "sideways"
    return "none"


def evaluate_drive_motion(
    net: Displacement,
    absolute: Displacement,
    *,
    hints: DriveHints = GAZEBO_DRIVE_HINTS,
    min_forward_m: float = _MIN_FORWARD_M,
    state: DriveState | None = None,
) -> Optional[DrivePreflightOutcome]:
    """Judge the displacement a forward command produced.

    Args:
        net: Displacement under the command, net of idle drift.
        absolute: The same displacement as odometry reports it.
        hints: Engine-specific advice for the failure messages.
        min_forward_m: Magnitude that separates motion from noise.
        state: Chassis and drive readings taken under the command, read
            when odometry moved backward, or ``None`` without them.

    Returns:
        ``None`` when the net displacement shows no motion, which
        :func:`classify_no_motion` decides. Otherwise the two readings must
        move the same way: a passing outcome for motion along the heading,
        a failing outcome for motion against it or off it (drive geometry
        mismatch). Motion against the command is judged by
        :func:`evaluate_backward_motion`. Readings that move different ways
        fail with no drive verdict: the robot's own motion is as large as
        its response to the command, either because the drift changed or
        because the drive moves the robot only a little.
    """
    direction = _motion_direction(net, min_forward_m)
    if direction == "none":
        return None
    if _motion_direction(absolute, min_forward_m) != direction:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"odom moved {absolute.forward:+.3f} m along the robot's heading "
                f"({absolute.total:.3f} m in total) under a forward /cmd_vel command, and "
                f"{net.forward:+.3f} m ({net.total:.3f} m in total) net of the idle drift "
                f"measured before it. The robot's own motion is as large as its response to the "
                f"command, so no drive verdict can be attributed to the robot's commands; "
                f"{_IDLE_DRIFT_HINT}"
            ),
            detail={
                "drive_motion": (
                    f"{net.forward:+.4f} m net, {absolute.forward:+.4f} m (idle drift decides)"
                )
            },
        )
    forward, total = net
    if direction == "forward":
        return DrivePreflightOutcome(
            ok=True,
            message=f"forward /cmd_vel advanced odom {forward:+.3f} m along the robot's heading",
            detail={"drive_motion": f"{forward:+.4f} m"},
        )
    if direction == "backward":
        return evaluate_backward_motion(forward, state, hints=hints, min_forward_m=min_forward_m)
    return DrivePreflightOutcome(
        ok=False,
        message=(
            f"odom moved {total:.3f} m under a forward /cmd_vel command but only "
            f"{forward:+.3f} m along the robot's heading: the drive geometry does not "
            f"match the commanded direction; {hints.off_heading}"
        ),
        detail={"drive_motion": f"{forward:+.4f} m of {total:.4f} m (off-heading)"},
    )


def evaluate_backward_motion(
    forward: float,
    state: DriveState | None,
    *,
    hints: DriveHints = GAZEBO_DRIVE_HINTS,
    min_forward_m: float = _MIN_FORWARD_M,
) -> DrivePreflightOutcome:
    """Name what the readings show about a robot that moved backward under a forward command.

    Args:
        forward: Displacement along the heading, net of idle drift, which
            is at most ``-min_forward_m``.
        state: Chassis and drive readings taken under the command, or
            ``None`` when the engine offers none.
        hints: Engine-specific advice for the failure messages.
        min_forward_m: Magnitude that separates motion from noise.

    Returns:
        A failing outcome. A chassis that did not move backward in ground
        truth means odometry does not follow it, with the opposite sign when
        the chassis went forward. Still wheels under a velocity target mean
        the joint drives do not turn the wheels. No velocity target on the
        drive joints, or still wheels without a target reading, mean the
        robot moved on its own, which gives no drive verdict. A drive that
        answered the command fits both
        an inverted drive and a body that moved against its wheels, and the
        message names both. Without a drive reading the message names an
        inverted drive.
    """
    observed = f"odom moved {forward:.3f} m against a forward /cmd_vel command"
    state = state or DriveState()
    chassis = state.chassis_forward_m
    target = state.drive_target_radps
    wheels = state.wheel_speed_radps
    readings = _describe_drive_readings(state)
    if chassis is not None and chassis >= min_forward_m:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}{readings}: odometry reports the chassis with the opposite sign; "
                f"check the sign of the robot's odometry against its own chassis"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (odometry sign)"},
        )
    if chassis is not None and chassis > -min_forward_m:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}{readings}: /odom does not follow the robot's motion; "
                f"{_ODOMETRY_SOURCE_HINT}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (odometry does not follow)"},
        )
    no_target = target is not None and target < _WHEEL_TURNING_MIN_RADPS
    still_wheels = wheels is not None and wheels < _WHEEL_TURNING_MIN_RADPS
    if still_wheels and target is not None and not no_target:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}{readings}: the joint drives do not turn the wheels, and the robot "
                f"moved on its own. {hints.no_torque}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (wheels still under a target)"},
        )
    if no_target or still_wheels:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}{readings}: the robot moved on its own, not by its drive, so no drive "
                f"verdict can be attributed to the robot's commands; {_IDLE_DRIFT_HINT}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (moved on its own)"},
        )
    # Both drive readings are magnitudes, so they show that the drive answered but not which way.
    if target is not None or wheels is not None:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}{readings}: the robot drives opposite to its commands, or its body "
                f"moved against its wheels; {hints.inverted}. {hints.held}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (inverted or body against wheels)"},
        )
    return DrivePreflightOutcome(
        ok=False,
        message=f"{observed}{readings}: the robot drives opposite to its commands; {hints.inverted}",
        detail={"drive_motion": f"{forward:+.4f} m (inverted)"},
    )


def _describe_drive_readings(state: DriveState) -> str:
    parts = []
    if state.drive_target_radps is not None:
        parts.append(
            f"the drive joints held a velocity target of {state.drive_target_radps:.2f} rad/s"
        )
    if state.wheel_speed_radps is not None:
        parts.append(f"the wheels turned at {state.wheel_speed_radps:.2f} rad/s")
    if state.chassis_forward_m is not None:
        parts.append(
            f"the chassis moved {state.chassis_forward_m:+.3f} m along its heading in ground truth"
        )
    if not parts:
        return ""
    if len(parts) == 1:
        return f" while {parts[0]}"
    return f" while {', '.join(parts[:-1])} and {parts[-1]}"


def classify_no_motion(
    forward: float,
    state: DriveState | None,
    *,
    hints: DriveHints = GAZEBO_DRIVE_HINTS,
    min_forward_m: float = _MIN_FORWARD_M,
) -> DrivePreflightOutcome:
    """Name why a forward command produced no odometry motion.

    Args:
        forward: Displacement along the heading, net of idle drift.
        state: Chassis and drive readings taken under the command, or
            ``None`` when the engine offers none.
        hints: Engine-specific advice for the failure messages.
        min_forward_m: Magnitude that separates motion from noise.

    Returns:
        A failing outcome. A chassis that moved means odometry does not
        follow the robot. A drive that answered the command (a velocity
        target on the drive joints, or turning wheels) with the chassis
        still means the robot is held in place. A velocity target with
        still wheels means the joint drives do not turn the wheels. No
        target means the drive chain is not wired. Still wheels without a
        target reading mean the drive chain is not wired or the wheels get
        no torque.
        Without either reading the message says the robot is not wired or
        held in place and cannot tell the two apart.
    """
    observed = (
        f"a forward /cmd_vel command produced no odom motion "
        f"(forward {forward:+.4f} m, threshold {min_forward_m:.3f} m)"
    )
    unwired = "the drive chain (/cmd_vel → wheel joints → odometry) is not wired"
    state = state or DriveState()
    chassis = state.chassis_moved_m
    target = state.drive_target_radps
    wheels = state.wheel_speed_radps
    if chassis is not None and chassis >= min_forward_m:
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed}, but the chassis moved {chassis:.3f} m: /odom does not follow "
                f"the robot's motion; {_ODOMETRY_SOURCE_HINT}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (odometry does not follow)"},
        )
    if target is not None:
        if target >= _WHEEL_TURNING_MIN_RADPS:
            if wheels is not None and wheels < _WHEEL_TURNING_MIN_RADPS:
                return DrivePreflightOutcome(
                    ok=False,
                    message=(
                        f"{observed} while the drive joints held a velocity target of "
                        f"{target:.2f} rad/s and the wheels turned at {wheels:.2f} rad/s: the "
                        f"joint drives do not turn the wheels. {hints.no_torque}"
                    ),
                    detail={"drive_motion": f"{forward:+.4f} m (wheels still under a target)"},
                )
            return DrivePreflightOutcome(
                ok=False,
                message=(
                    f"{observed} while the drive joints held a velocity target of "
                    f"{target:.2f} rad/s: the robot is held in place, not unwired. {hints.held}"
                ),
                detail={"drive_motion": f"{forward:+.4f} m (held)"},
            )
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed} and the drive joints received no velocity target: "
                f"{unwired}; {hints.unwired}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (no drive target)"},
        )
    if wheels is not None:
        if wheels >= _WHEEL_TURNING_MIN_RADPS:
            return DrivePreflightOutcome(
                ok=False,
                message=(
                    f"{observed} while the wheels turned at {wheels:.2f} rad/s: the robot is "
                    f"held in place, not unwired. {hints.held}"
                ),
                detail={"drive_motion": f"{forward:+.4f} m (held)"},
            )
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{observed} and the wheel joints did not turn: {unwired}, or the wheels get no "
                f"torque; {hints.unwired}. {hints.no_torque}"
            ),
            detail={"drive_motion": f"{forward:+.4f} m (wheels still)"},
        )
    return DrivePreflightOutcome(
        ok=False,
        message=(
            f"{observed}: {unwired}, or the robot is held in place, and no wheel reading "
            f"could tell the two apart; {hints.unwired}"
        ),
        detail={"drive_motion": f"{forward:+.4f} m (no motion)"},
    )


def measure_turn_rate(samples: Sequence[OdomSample], idle_yaw_rate_radps: float) -> float | None:
    """Return the yaw rate over *samples*, net of idle yaw drift, or ``None`` below three samples."""
    yaws = _unwrapped_yaws(samples)
    slope = _slope([(s.t, yaw) for s, yaw in zip(samples, yaws)])
    if slope is None:
        return None
    return slope - idle_yaw_rate_radps


def evaluate_turn_level(
    ccw_radps: float, cw_radps: float, *, min_response_radps: float = _MIN_YAW_RESPONSE_RADPS
) -> Literal["turned", "opposite", "none"]:
    """Classify one probed turn rate from its two measured responses.

    Args:
        ccw_radps: Yaw rate measured under the counterclockwise command.
        cw_radps: Yaw rate measured under the clockwise command.
        min_response_radps: Rate that separates a turn from noise.

    Returns:
        ``"turned"`` when the robot turned the commanded way in both
        directions, ``"opposite"`` when it turned against the command in
        both, else ``"none"``.
    """
    if ccw_radps >= min_response_radps and cw_radps <= -min_response_radps:
        return "turned"
    if ccw_radps <= -min_response_radps and cw_radps >= min_response_radps:
        return "opposite"
    return "none"


def _budget_expired_outcome(
    where: str, *, detail: dict[str, str], record: DriveProbeRecord | None = None
) -> DrivePreflightOutcome:
    return DrivePreflightOutcome(
        ok=False,
        timed_out=True,
        message=f"the scenario's wall-clock budget expired {where}: no drivetrain verdict",
        detail=detail,
        record=record,
    )


class _ProbeIO:
    """The ROS 2 side of the probe: two topic streams and the command publishers, in one environment."""

    def __init__(
        self, work_dir: Path, *, env: Mapping[str, str] | None, use_daemon: bool = True
    ) -> None:
        self._env = subprocess_environment(env)
        self._use_daemon = use_daemon
        self._odom = TopicStreamReader(
            _ODOM_TOPIC,
            _ODOM_TYPE,
            Path(work_dir) / DRIVE_PROBE_ODOM_LOG_NAME,
            label="drive probe /odom stream",
            consequence="the drive probe reads no odometry",
            extra_args=("--no-arr",),
            env=self._env,
            use_daemon=use_daemon,
        )
        self._commands = TopicStreamReader(
            _CMD_VEL_TOPIC,
            _CMD_VEL_TYPE,
            Path(work_dir) / DRIVE_PROBE_CMD_VEL_LOG_NAME,
            label="drive probe /cmd_vel stream",
            consequence="the drive probe cannot see a command reach the topic",
            env=self._env,
            use_daemon=use_daemon,
        )

    def start(self) -> None:
        self._odom.prepare()
        self._commands.prepare()
        self._odom.start()
        self._commands.start()

    def read_odom(self) -> list[str]:
        return self._odom.drain()

    def read_commands(self) -> list[str]:
        return self._commands.drain()

    def odom_reader_exit(self) -> str | None:
        return self._odom.exit_reason()

    def command_reader_exit(self) -> str | None:
        return self._commands.exit_reason()

    def publish(self, linear_x: float, angular_z: float) -> subprocess.Popen | None:
        cmd = [
            "ros2",
            "topic",
            "pub",
            "--rate",
            str(_PUBLISH_RATE_HZ),
            _CMD_VEL_TOPIC,
            _CMD_VEL_TYPE,
            twist_yaml(linear_x, angular_z),
        ]
        try:
            return popen_session_leader(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self._env
            )
        except (FileNotFoundError, OSError) as exc:
            logger.warning("Drive probe could not launch a /cmd_vel publisher: %s", exc)
            return None

    def end(self, proc: subprocess.Popen) -> None:
        terminate_process_group(
            proc, name="drive probe /cmd_vel publisher", term_timeout=2.0, kill_timeout=2.0
        )

    def start_control(self) -> ControlReader:
        return ClockControlReader(self._env, use_daemon=self._use_daemon)

    def close(self) -> None:
        self._odom.stop()
        self._commands.stop()

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()

    @staticmethod
    def sleep(seconds: float) -> None:
        time.sleep(seconds)


class _BudgetExpired(Exception):
    """The caller's wall-clock budget expired while the probe waited."""


class _SimStalled(Exception):
    """The odometry stamps stopped advancing while the probe waited."""


def _raise_if_exited(reader_exit: str | None) -> None:
    if reader_exit is not None:
        raise DriveProbeReaderExited(reader_exit)


def _same_command(observed: tuple[float, float], commanded: tuple[float, float]) -> bool:
    return abs(observed[0] - commanded[0]) < 1e-6 and abs(observed[1] - commanded[1]) < 1e-6


class _DriveProbe:
    """One run of the probe against one robot."""

    def __init__(
        self,
        io: _ProbeIO,
        *,
        forward_speed_mps: float,
        hints: DriveHints,
        drive_state: DriveStateSource | None,
        held_stop: HeldStop,
        presence_timeout_s: float,
        wall_deadline: float | None,
        progress: SimProgress | None = None,
    ) -> None:
        self._io = io
        self._forward_speed = forward_speed_mps
        self._hints = hints
        self._drive_state = drive_state
        self._held_stop = held_stop
        self._presence_timeout_s = presence_timeout_s
        self._wall_deadline = wall_deadline
        self._progress = progress
        self._sim_waits: list[SimWaitRecord] = []
        self._drive_state_waits_taken = 0 if drive_state is None else len(drive_state.sim_waits())
        self._stall_sim_s: float | None = None
        self._stall_needed_s = 0.0
        self._stall_documents = 0
        self._stall_stamps_s = 0.0
        self._odom_documents = 0
        self._presence_took = ""
        self._presence_control = ""
        self._samples: list[OdomSample] = []
        self._unparseable = 0
        self._commands: list[tuple[float, float]] = []
        self._publisher: subprocess.Popen | None = None
        self._published: tuple[float, float] | None = None
        self._stop_confirmed = True
        self._stop_lag_s = 0.0
        self._drift: IdleDrift | None = None
        self._record: DriveProbeRecord | None = None

    def run(self) -> DrivePreflightOutcome:
        self._io.start()
        try:
            outcome = self._run()
        except _BudgetExpired as exc:
            outcome = _budget_expired_outcome(
                str(exc), detail={"odom": "budget-expired"}, record=self._record
            )
        except SimulatorStoppedError as exc:
            outcome = self._simulator_stopped_outcome(exc)
        finally:
            self._hold_zero()
            self._io.close()
        # A drive reading waits for the simulator's next step, so a stopped simulator is not asked for one.
        if not outcome.simulator_stopped:
            try:
                outcome = self._with_stop_target(outcome)
            except SimulatorStoppedError as exc:
                outcome = self._simulator_stopped_outcome(exc)
        return outcome.model_copy(update={"sim_waits": list(self._sim_waits)})

    def _simulator_stopped_outcome(self, exc: SimulatorStoppedError) -> DrivePreflightOutcome:
        return DrivePreflightOutcome(
            ok=False,
            simulator_stopped=True,
            message=str(exc),
            detail={"odom": "simulator stopped"},
            record=self._record,
        )

    def _hold_zero(self) -> None:
        """Leave a zero command published in the held stop once anything was commanded."""
        publisher, self._publisher = self._publisher, None
        if self._published is None:
            return
        if publisher is not None and self._published == (0.0, 0.0):
            self._held_stop.hold(publisher, self._io.end)
            return
        zero = self._io.publish(0.0, 0.0)
        if publisher is not None:
            self._io.end(publisher)
        if zero is not None:
            self._held_stop.hold(zero, self._io.end)

    def _with_stop_target(self, outcome: DrivePreflightOutcome) -> DrivePreflightOutcome:
        record = outcome.record
        if record is None or self._published is None:
            return outcome
        target = self._read_drive_target()
        if target is not None and target > _STOPPED_TARGET_RADPS:
            logger.warning(
                "The drive joints still hold a %.3f rad/s velocity target when the drive probe "
                "returns. Its zero /cmd_vel command stays published until the goal is sent or "
                "the run ends",
                target,
            )
        return outcome.model_copy(
            update={"record": record.model_copy(update={"stop_drive_target_radps": target})}
        )

    def _run(self) -> DrivePreflightOutcome:
        presence = self._wait_for_first_sample()
        if presence is not None:
            return presence
        if not self._samples:
            if self._unparseable:
                return DrivePreflightOutcome(
                    ok=False,
                    message=(
                        "/odom published messages without a parseable stamp and pose: cannot "
                        "verify the drive; check the robot publishes a standard "
                        "nav_msgs/Odometry with a header stamp"
                    ),
                    detail={"odom": "unparseable"},
                )
            _raise_if_exited(self._io.odom_reader_exit())
            return DrivePreflightOutcome(
                ok=False,
                message=(
                    f"/odom published no stamped message in {self._presence_took}: "
                    f"the robot publishes no odometry; {self._hints.no_odometry}."
                    f"{self._presence_control}"
                ),
                detail={"odom": "silent"},
            )

        start = self._samples[0]
        try:
            self._wait_sim(
                start.t + _BASELINE_WINDOW_S,
                "while measuring the robot at rest",
                reader_exit=self._io.odom_reader_exit,
            )
        except _SimStalled as exc:
            return self._stalled_outcome(str(exc))
        drift = measure_idle_drift(self._samples)
        assert drift is not None
        self._record = DriveProbeRecord(
            baseline_window_s=drift.window_s,
            idle_drift_mps=round(drift.speed_mps, _IDLE_DRIFT_DECIMALS),
            idle_yaw_drift_radps=round(drift.yaw_rate_radps, 4),
            forward_command_mps=self._forward_speed,
        )
        self._drift = drift
        refusal = evaluate_idle_drift(drift, self._forward_speed)
        if refusal is not None:
            return refusal.model_copy(update={"record": self._record})
        if self._record.idle_drift_mps >= IDLE_DRIFT_TOLERANCE_MPS:
            logger.warning(
                "The robot moves at %.3f m/s and turns at %.3f rad/s with nothing commanded "
                "(sim time %.1f to %.1f s): the run's gate readings can include that motion",
                self._record.idle_drift_mps,
                abs(self._record.idle_yaw_drift_radps),
                drift.window_s[0],
                drift.window_s[1],
            )

        reference = self._samples[-1]
        motion = self._drive_forward(reference, drift)
        if not motion.ok:
            return motion.model_copy(update={"record": self._record})
        turned_against = self._probe_turns(reference, drift)
        record = self._record
        if record.yaw_floor_radps is not None:
            turns = f"the robot turns in place from {record.yaw_floor_radps:.2f} rad/s"
        elif turned_against is not None:
            turns = f"the robot turned against both {turned_against:.2f} rad/s turn commands"
        elif record.yaw_probe_complete:
            turns = f"the robot made no in-place turn up to {YAW_PROBE_RATES_RADPS[-1]:.2f} rad/s"
        else:
            turns = "the turn probe did not finish"
        return DrivePreflightOutcome(
            ok=True,
            message=f"{motion.message}; {turns}",
            detail={
                "odom": "ok",
                "idle_drift": f"{drift.speed_mps:.4f} m/s",
                **motion.detail,
                "yaw_floor": turns,
            },
            record=record,
        )

    def _reader_exit(self) -> str | None:
        return self._io.command_reader_exit() or self._io.odom_reader_exit()

    def _stalled_outcome(self, where: str) -> DrivePreflightOutcome:
        _raise_if_exited(self._io.odom_reader_exit())
        return self._stall_reading(where, "no drive verdict can be reached")

    def _stall_reading(self, where: str, unreached: str) -> DrivePreflightOutcome:
        """Return the outcome of a wait that timed out, typed by how far the simulation clock got."""
        stalled = (
            f"the /odom stamps did not advance through the probe's "
            f"{self._stall_needed_s:.1f} s window in {_SIM_WINDOW_WALL_CAP_S:.0f} s {where}"
        )
        sim_s = self._stall_sim_s
        if sim_s is None:
            return DrivePreflightOutcome(
                ok=False,
                message=(
                    f"{stalled}, and the simulation clock was not read, so no drive verdict can "
                    f"be reached"
                ),
                detail={"odom": "stamps stalled"},
                record=self._record,
            )
        reader = self._progress.reader_name if self._progress is not None else "no reading"
        clock = f"the simulation clock, read from {reader}, advanced {sim_s:.1f} s in that time"
        if sim_s < self._stall_needed_s + _STAMP_LAG_ALLOWANCE_S:
            return DrivePreflightOutcome(
                ok=False,
                simulator_stopped=True,
                message=f"{SIMULATOR_STOPPED_STATUS}: {stalled}, and {clock}, so {unreached}",
                detail={"odom": "stamps stalled"},
                record=self._record,
            )
        if self._stall_documents == 0:
            return DrivePreflightOutcome(
                ok=False,
                message=(
                    f"{stalled}, while {clock}: no /odom message arrived in that time, so the "
                    f"robot's odometry stopped publishing or the probe's /odom subscriber stopped "
                    f"receiving it"
                ),
                detail={"odom": "silent while the simulation ran"},
                record=self._record,
            )
        return DrivePreflightOutcome(
            ok=False,
            message=(
                f"{stalled}, while {clock}: {self._stall_documents} /odom messages arrived in that "
                f"time and their stamps advanced {self._stall_stamps_s:.1f} s; check that the "
                f"robot's odometry publisher stamps each message with the simulation time"
            ),
            detail={"odom": "stamps behind the simulation clock"},
            record=self._record,
        )

    def _wait_for_first_sample(self) -> DrivePreflightOutcome | None:
        """Wait for the first ``/odom`` sample, and return an outcome only when the wait says nothing about the robot."""
        where = "while waiting for the first /odom sample"
        limit_s = self._presence_timeout_s
        if self._wall_deadline is not None:
            limit_s = min(limit_s, max(self._wall_deadline - self._io.monotonic(), 0.0))

        def first_sample_read() -> bool:
            self._poll()
            return bool(self._samples) or self._unparseable >= _UNPARSEABLE_LIMIT

        record = wait_on_simulator(
            first_sample_read,
            limit_s,
            self._progress,
            what="the drive probe's first /odom message",
            start_control=self._io.start_control,
            pause=self._io.sleep,
            monotonic=self._io.monotonic,
        )
        self._sim_waits.append(record)
        self._presence_took = record.took()
        self._presence_control = record.control_heard_text()
        if self._wall_deadline is not None:
            self._wall_deadline += record.past_limit_s
        if record.ended == "simulator_stopped":
            return DrivePreflightOutcome(
                ok=False,
                simulator_stopped=True,
                message=simulator_stopped_text(record),
                detail={"odom": "simulator stopped"},
            )
        if record.ended == "topic_readers_silent":
            return DrivePreflightOutcome(
                ok=False,
                readers_silent=True,
                message=topic_readers_silent_text(record),
                detail={"odom": "topic readers silent"},
            )
        if record.ended == "limit" and limit_s < self._presence_timeout_s:
            # A dead reader is why such a wait cannot end, so the error names it, not the setup timeout.
            _raise_if_exited(self._io.odom_reader_exit())
            raise _BudgetExpired(where)
        return None

    def _poll(self) -> None:
        for document in self._io.read_odom():
            self._odom_documents += 1
            sample = parse_odom_sample(document)
            if sample is None:
                self._unparseable += 1
            elif not self._samples or sample.t > self._samples[-1].t:
                self._samples.append(sample)
        for document in self._io.read_commands():
            command = parse_twist_command(document)
            if command is not None:
                self._commands.append(command)

    def _wait(
        self,
        done: Callable[[], bool],
        wall_cap_s: float,
        where: str,
        reader_exit: Callable[[], str | None] | None = None,
    ) -> bool:
        cap = self._io.monotonic() + wall_cap_s
        while True:
            self._poll()
            if done():
                return True
            now = self._io.monotonic()
            if self._wall_deadline is not None and now >= self._wall_deadline:
                # A dead reader is why such a wait cannot end, so the error names it, not the setup timeout.
                if reader_exit is not None:
                    _raise_if_exited(reader_exit())
                raise _BudgetExpired(where)
            if now >= cap:
                return False
            self._io.sleep(_POLL_INTERVAL_S)

    def _wait_sim(
        self,
        t_target: float,
        where: str,
        reader_exit: Callable[[], str | None] | None = None,
    ) -> None:
        needed_s = t_target - self._samples[-1].t
        if not self._sim_window(
            lambda: self._samples[-1].t >= t_target, needed_s, where, reader_exit
        ):
            raise _SimStalled(where)

    def _wait_sim_or(self, done: Callable[[], bool], t_target: float, where: str) -> None:
        """Wait until *done* or the odometry stamps reach *t_target*, for at most 120 s on the wall clock.

        Raises:
            SimulatorStoppedError: If the wait timed out and the simulation
                clock shows the simulator stopped.
        """
        needed_s = t_target - self._samples[-1].t
        if not self._sim_window(lambda: done() or self._samples[-1].t >= t_target, needed_s, where):
            self._end_if_stopped(where)

    def _end_if_stopped(self, where: str) -> None:
        """Raise when the simulation clock shows the simulator stopped during the wait that timed out."""
        outcome = self._stall_reading(where, "the drive probe cannot finish")
        if outcome.simulator_stopped:
            raise SimulatorStoppedError(outcome.message)

    def _sim_window(
        self,
        done: Callable[[], bool],
        needed_s: float,
        where: str,
        reader_exit: Callable[[], str | None] | None = None,
    ) -> bool:
        """Wait for *done* for at most 120 s on the wall clock, and on a timeout keep how far the simulation clock got."""
        started = self._sim_now()
        documents = self._odom_documents
        first_stamp = self._samples[-1].t
        if self._wait(done, _SIM_WINDOW_WALL_CAP_S, where, reader_exit):
            return True
        ended = self._sim_now()
        self._stall_sim_s = None if started is None or ended is None else ended - started
        self._stall_needed_s = needed_s
        self._stall_documents = self._odom_documents - documents
        self._stall_stamps_s = self._samples[-1].t - first_stamp
        return False

    def _sim_now(self) -> float | None:
        return None if self._progress is None else self._progress.sim_now_s()

    def _take_drive_state_waits(self) -> None:
        """Keep the drive state's new readings that took a second or more, and move the deadline by their time past the limit."""
        if self._drive_state is None:
            return
        taken = self._drive_state.sim_waits()[self._drive_state_waits_taken :]
        self._drive_state_waits_taken += len(taken)
        self._sim_waits.extend(taken)
        if self._wall_deadline is not None:
            self._wall_deadline += past_limit_s(taken)

    def _command(
        self,
        linear_x: float,
        angular_z: float,
        where: str,
        reader_exit: Callable[[], str | None] | None = None,
    ) -> bool:
        """Switch the published command and return whether it reached /cmd_vel.

        The new publisher starts before the previous one ends, so the robot
        is never left without a publisher while the new one pays discovery.
        """
        target = (linear_x, angular_z)
        first_new = len(self._commands)
        previous = self._publisher
        self._publisher = self._io.publish(linear_x, angular_z)
        self._published = target
        self._stop_confirmed = False
        try:
            seen = self._wait(
                lambda: any(_same_command(c, target) for c in self._commands[first_new:]),
                _COMMAND_WAIT_S,
                where,
                reader_exit,
            )
            self._stop_confirmed = seen and target == (0.0, 0.0)
            return seen
        finally:
            if previous is not None:
                self._io.end(previous)

    def _recent_motion(self) -> tuple[float, float, float] | None:
        """Return ``(yaw rate, vx, vy)`` over the latest samples."""
        latest = self._samples[-1].t
        recent = [s for s in self._samples[-60:] if s.t >= latest - _MOTION_SPAN_S]
        yaws = _unwrapped_yaws(recent)
        yaw_rate = _slope([(s.t, yaw) for s, yaw in zip(recent, yaws)])
        vx = _slope([(s.t, s.x) for s in recent])
        vy = _slope([(s.t, s.y) for s in recent])
        if yaw_rate is None or vx is None or vy is None:
            return None
        return yaw_rate, vx, vy

    # Idle drift is subtracted only where it applies. A robot that creeps
    # steadily is at rest when it moves at its idle drift, but a robot that
    # stick-slips drifts in bursts, and between bursts it stands still.
    def _at_rest(self) -> bool:
        motion = self._recent_motion()
        drift = self._drift
        if motion is None or drift is None:
            return False
        yaw_rate, vx, vy = motion
        still_yaw = min(abs(yaw_rate), abs(yaw_rate - drift.yaw_rate_radps))
        still_speed = min(math.hypot(vx, vy), math.hypot(vx - drift.vx_mps, vy - drift.vy_mps))
        return still_yaw < _MIN_YAW_RESPONSE_RADPS and still_speed < _REST_SPEED_MPS

    # A robot can pause under a turn its drive still holds, so a target reading must be 0 too.
    def _stopped(self) -> bool:
        if not self._at_rest():
            return False
        target = self._read_drive_target()
        return target is None or target <= _STOPPED_TARGET_RADPS

    def _read_drive_target(self) -> float | None:
        if self._drive_state is None:
            return None
        try:
            return self._drive_state.drive_target()
        except SimulatorStoppedError:
            raise
        except Exception as exc:
            logger.debug("Drive probe drive target reading failed: %s", exc)
            return None
        finally:
            self._take_drive_state_waits()

    def _turning(self) -> bool:
        motion = self._recent_motion()
        drift = self._drift
        if motion is None or drift is None:
            return False
        yaw_rate = motion[0]
        return min(abs(yaw_rate), abs(yaw_rate - drift.yaw_rate_radps)) >= _MIN_YAW_RESPONSE_RADPS

    def _stop(self) -> None:
        """Publish a zero command and wait until odometry and the drive show the robot stopped."""
        try:
            published_at = self._samples[-1].t
            if not self._stop_confirmed and not self._command(0.0, 0.0, "while stopping the robot"):
                return
            seen_at = self._samples[-1].t
            self._wait_sim(seen_at + _MOTION_SPAN_S, "while the robot stopped")
            self._wait_sim_or(self._stopped, seen_at + _REST_WAIT_S, "while the robot stopped")
            if self._stopped():
                self._stop_lag_s = max(self._stop_lag_s, self._samples[-1].t - published_at)
        except (_BudgetExpired, _SimStalled) as exc:
            if isinstance(exc, _SimStalled):
                self._end_if_stopped(str(exc))
            logger.debug("Drive probe stop did not settle %s", exc)

    def _await_turn(self, where: str) -> bool:
        """Wait until odometry shows the robot turning; return whether it started."""
        seen_at = self._samples[-1].t
        self._wait_sim(seen_at + _MOTION_SPAN_S, where)
        self._wait_sim_or(self._turning, seen_at + _ONSET_WAIT_S, where)
        return self._turning()

    def _drive_forward(self, reference: OdomSample, drift: IdleDrift) -> DrivePreflightOutcome:
        chassis_before = self._read_chassis()
        seen = self._command(
            self._forward_speed,
            0.0,
            "before the forward /cmd_vel command reached the topic",
            reader_exit=self._reader_exit,
        )
        seen_at = self._samples[-1].t

        # A drift that changes during the command shifts the net reading, so
        # the wait ends early only when odometry's own reading moved the same way.
        def moved() -> bool:
            sample = self._samples[-1]
            direction = _motion_direction(
                net_displacement(reference, sample, drift), _MIN_FORWARD_M
            )
            return direction in ("forward", "backward") and direction == _motion_direction(
                displacement(reference, sample), _MIN_FORWARD_M
            )

        # The robot can take the command before the probe's own echo shows
        # it, and move _MIN_FORWARD_M within a sample or two of it. The wait
        # therefore also holds for enough samples to read the response from.
        def response_covered() -> bool:
            since = sum(1 for s in self._samples[-_MIN_SLOPE_POINTS:] if s.t >= seen_at)
            return since >= _MIN_SLOPE_POINTS

        if seen and not self._sim_window(
            lambda: (
                (moved() and response_covered()) or self._samples[-1].t >= seen_at + _NUDGE_WINDOW_S
            ),
            _NUDGE_WINDOW_S,
            "while the forward /cmd_vel command ran",
            reader_exit=self._io.odom_reader_exit,
        ):
            return self._stalled_outcome("while the forward /cmd_vel command ran")

        end = self._samples[-1]
        net = net_displacement(reference, end, drift)
        forward = net.forward
        record = self._record
        assert record is not None
        updates: dict = {
            "forward_window_s": (reference.t, end.t),
            "forward_moved_m": round(forward, 4),
        }
        state: DriveState | None = None
        if _motion_direction(net, _MIN_FORWARD_M) == "backward":
            state = self._read_drive_state(chassis_before)
            updates["drive_state"] = state
        outcome = evaluate_drive_motion(
            net, displacement(reference, end), hints=self._hints, state=state
        )
        if outcome is None and not seen:
            _raise_if_exited(self._reader_exit())
            outcome = DrivePreflightOutcome(
                ok=False,
                message=(
                    f"the probe's forward command did not appear on /cmd_vel within "
                    f"{_COMMAND_WAIT_S:.0f} s and odom did not move, so the probe reached no "
                    f"drive verdict; check that ros2 topic pub reaches the robot's ROS domain"
                ),
                detail={"drive_motion": "command never appeared"},
            )
        elif outcome is None:
            state = self._read_drive_state(chassis_before)
            updates["drive_state"] = state
            outcome = classify_no_motion(forward, state, hints=self._hints)
        else:
            window_start = max(seen_at, end.t - _FORWARD_RESPONSE_WINDOW_S)
            points = []
            for sample in self._samples:
                if window_start <= sample.t <= end.t:
                    along, _ = net_displacement(reference, sample, drift)
                    points.append((sample.t, along))
            response = _slope(points)
            if response is not None:
                updates["forward_response_mps"] = round(response, 4)
        self._record = record.model_copy(update=updates)
        self._stop()
        return outcome.model_copy(update={"detail": {"odom": "ok", **outcome.detail}})

    def _read_chassis(self) -> tuple[float, float, float] | None:
        if self._drive_state is None:
            return None
        try:
            return self._drive_state.chassis_pose()
        except Exception as exc:
            logger.debug("Drive probe chassis reading failed: %s", exc)
            return None
        finally:
            self._take_drive_state_waits()

    def _read_drive_state(self, chassis_before: tuple[float, float, float] | None) -> DriveState:
        if self._drive_state is None:
            return DriveState()
        try:
            state = self._drive_state.drive_response()
        except SimulatorStoppedError:
            raise
        except Exception as exc:
            logger.debug("Drive probe drive reading failed: %s", exc)
            state = DriveState()
        finally:
            self._take_drive_state_waits()
        chassis_after = self._read_chassis()
        if chassis_before is not None and chassis_after is not None:
            dx = chassis_after[0] - chassis_before[0]
            dy = chassis_after[1] - chassis_before[1]
            heading = chassis_before[2]
            state = state.model_copy(
                update={
                    "chassis_moved_m": round(math.hypot(dx, dy), 4),
                    "chassis_forward_m": round(dx * math.cos(heading) + dy * math.sin(heading), 4),
                }
            )
        return state

    def _turn_rate(
        self, rate: float, drift: IdleDrift
    ) -> tuple[float | None, tuple[float, float] | None]:
        self._stop()
        if not self._command(0.0, rate, f"before a {rate:+.2f} rad/s turn reached /cmd_vel"):
            return None, None
        started = self._await_turn(f"while waiting for a {rate:+.2f} rad/s turn to start")
        t0 = self._samples[-1].t + (_COMMAND_SETTLE_S if started else 0.0)
        t1 = t0 + _YAW_MEASURE_WINDOW_S
        self._wait_sim(t1, f"while measuring a {rate:+.2f} rad/s turn")
        window = [s for s in self._samples if t0 <= s.t <= t1]
        measured = measure_turn_rate(window, drift.yaw_rate_radps)
        if measured is None:
            return None, None
        return round(measured, 4), (round(t0, 3), round(t1, 3))

    def _probe_turns(self, reference: OdomSample, drift: IdleDrift) -> float | None:
        """Probe in-place turns from the slowest rate up and record them.

        Returns:
            The commanded rate at which the robot turned against both turn
            commands, which stops the probe with the turn floor unmeasured,
            or ``None``. A robot that stick-slips can turn against a command
            at one rate, so this is a warning and never a refusal.
        """
        steps: list[YawResponse] = []
        floor: float | None = None
        complete = False
        turned_against: float | None = None
        try:
            for rate in YAW_PROBE_RATES_RADPS:
                ccw, ccw_window = self._turn_rate(rate, drift)
                cw, cw_window = (None, None)
                if ccw is not None:
                    cw, cw_window = self._turn_rate(-rate, drift)
                steps.append(
                    YawResponse(
                        commanded_radps=rate,
                        ccw_radps=ccw,
                        cw_radps=cw,
                        ccw_window_s=ccw_window,
                        cw_window_s=cw_window,
                    )
                )
                if ccw is None or cw is None:
                    break
                level = evaluate_turn_level(ccw, cw)
                if level == "turned":
                    floor = rate
                    complete = True
                    break
                if level == "opposite":
                    turned_against = rate
                    logger.warning(
                        "The robot turned against both %.2f rad/s turn commands (%+.3f and "
                        "%+.3f rad/s), so its minimum turn rate is unmeasured. A drive with swapped "
                        "wheels turns this way at every rate, and a robot that stick-slips can "
                        "turn this way at one",
                        rate,
                        ccw,
                        cw,
                    )
                    break
            else:
                complete = True
            if floor is not None:
                self._stop()
                self._restore_heading(reference, floor)
        except (_BudgetExpired, _SimStalled) as exc:
            if isinstance(exc, _SimStalled):
                self._end_if_stopped(str(exc))
            logger.warning("Drive probe turn measurement stopped %s", exc)
        self._stop()
        if floor is None and complete:
            logger.warning(
                "The robot made no in-place turn up to %.2f rad/s: a controller that turns "
                "in place from rest can stall",
                YAW_PROBE_RATES_RADPS[-1],
            )
        assert self._record is not None
        self._record = self._record.model_copy(
            update={
                "yaw_steps": steps,
                "yaw_floor_radps": floor,
                "yaw_probe_complete": complete,
                "heading_offset_rad": round(_wrap_angle(self._samples[-1].yaw - reference.yaw), 4),
            }
        )
        return turned_against

    def _restore_heading(self, reference: OdomSample, floor: float) -> None:
        def offset() -> float:
            return _wrap_angle(self._samples[-1].yaw - reference.yaw)

        initial = offset()
        if abs(initial) <= _HEADING_RESTORE_TOLERANCE_RAD:
            return
        index = YAW_PROBE_RATES_RADPS.index(floor)
        rate = YAW_PROBE_RATES_RADPS[min(index + 1, len(YAW_PROBE_RATES_RADPS) - 1)]
        # A turn runs on for at least the stop lag after its stop is published. A
        # turn back that cannot stop inside the offset would leave the heading
        # further off, so it is never started.
        if self._stop_lag_s <= 0.0 or rate * self._stop_lag_s > abs(initial):
            logger.info(
                "The drive probe leaves the heading %.3f rad from its start: a %.2f rad/s turn "
                "back needs a stop lag under %.1f s, and the longest stop lag measured is %s",
                abs(initial),
                rate,
                abs(initial) / rate,
                f"{self._stop_lag_s:.1f} s" if self._stop_lag_s > 0.0 else "unknown",
            )
            return
        if not self._command(0.0, -math.copysign(rate, initial), "before the heading restore turn"):
            return
        if not self._await_turn("while waiting for the heading restore turn to start"):
            return
        motion = self._recent_motion()
        # A stop takes the measured stop lag to bring the robot to rest, so it
        # goes out while that much turn is still left.
        lead = abs(motion[0]) * self._stop_lag_s if motion is not None else 0.0
        deadline = self._samples[-1].t + _HEADING_RESTORE_WINDOW_S
        self._wait_sim_or(
            lambda: (
                abs(offset()) <= max(lead, _HEADING_RESTORE_TOLERANCE_RAD)
                or math.copysign(1.0, offset()) != math.copysign(1.0, initial)
            ),
            deadline,
            "while restoring the heading",
        )


def probe_drive(
    *,
    work_dir: Path,
    held_stop: HeldStop,
    env: Mapping[str, str] | None = None,
    drive_state: DriveStateSource | None = None,
    hints: DriveHints = GAZEBO_DRIVE_HINTS,
    forward_speed_mps: float = PROBE_FORWARD_SPEED_MPS,
    presence_timeout_s: float = _PRESENCE_TIMEOUT_S,
    wall_deadline: float | None = None,
    use_daemon: bool = True,
    progress: SimProgress | None = None,
) -> DrivePreflightOutcome:
    """Probe the robot's drive: idle drift, forward response and turn floor.

    Subprocess-only. An engine that steps physics on its main thread calls
    this from a worker thread so the robot moves while the probe samples.

    Args:
        work_dir: Directory the probe's topic streams are written to.
        held_stop: Receives the probe's last zero ``/cmd_vel`` publisher once
            anything was commanded. The caller releases it when the goal is
            sent, and on every path that ends the run before that.
        env: The environment the streams and the publishers run in, which
            sets the ROS domain. ``None`` inherits this process's.
        drive_state: Engine readings that separate a held robot from an
            unwired drive, or ``None`` when the engine offers none.
        hints: Engine-specific advice appended to failure messages.
        forward_speed_mps: The forward command, and the idle drift at which
            the probe refuses the robot.
        presence_timeout_s: Seconds to wait for the first stamped ``/odom``
            sample, on the wall clock and on the simulation clock.
        wall_deadline: Absolute ``time.monotonic()`` deadline of the caller's
            wall-clock budget. When it expires before the drive verdict the
            outcome carries ``timed_out=True``, so a budget overrun is never
            reported as a drivetrain defect. When it expires during the turn
            probe the record says the turn probe is incomplete.
        use_daemon: Whether the two topic streams may start the ros2
            daemon. ``False`` gives each a node of its own.
        progress: The simulator's progress, or ``None`` when nothing reads
            it. The wait for the first sample then follows the wall clock
            alone.

    Returns:
        A passing outcome when ``/odom`` publishes, the idle drift is below
        the forward command and the forward command moves the robot along its
        heading; otherwise the first failing check's outcome. ``record`` holds
        every measurement taken.

    Raises:
        DriveProbeReaderExited: If the probe found no sample, no command or
            no advancing stamp because its ``/odom`` or ``/cmd_vel`` reader
            had exited.
    """
    io = _ProbeIO(work_dir, env=env, use_daemon=use_daemon)
    probe = _DriveProbe(
        io,
        forward_speed_mps=forward_speed_mps,
        hints=hints,
        drive_state=drive_state,
        held_stop=held_stop,
        presence_timeout_s=presence_timeout_s,
        wall_deadline=wall_deadline,
        progress=progress,
    )
    return probe.run()
