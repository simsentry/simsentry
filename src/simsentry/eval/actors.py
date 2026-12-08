# SPDX-License-Identifier: MIT
"""Per-actor release records: which dynamic actors the robot's progress started.

A moving actor holds its first waypoint until the robot enters its
trigger area. A robot that plans another route past the encounter never
enters it, and the actor never moves. The run is still measured, so the
records are evidence beside the verdict, not a gate: the reports name an
actor that was never released and how close the robot came to the center
of its area.

The release itself is read from the actor driver's own ``triggers``
records in ``actor_positions.json``, which both engines write. The
distance to the trigger center is measured on the run's world-frame track.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.identifiers import actor_pose_key
from simsentry.scenarios.loader import ActorTrigger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from simsentry.eval.gates import SpeedTrack
    from simsentry.scenarios.loader import DynamicActor

logger = logging.getLogger(__name__)

ACTOR_POSITIONS_NAME: str = "actor_positions.json"
# Below this the actor driver's lead rule treats the robot as at rest, so the
# speed ranges start here.
SPEED_RANGE_MIN_MPS: float = 0.05
# The actor driver's names for the bound that held a placed stop, and their report wording.
_STOP_CLAMP_BOUNDS: dict[str, str] = {
    "start": "the start of its track",
    "end": "the end of its walk",
    "near_face": "the obstacle on the side it came from",
    "far_face": "the obstacle on the side it walks to",
    "near_side": "the least width kept on the side it came from",
}


def describe_speeds(speeds_mps: "tuple[tuple[float, float], ...]") -> str:
    """Return a speed range's intervals as text, e.g. ``"0.42-0.58 m/s"``, or ``"no speed"``."""
    if not speeds_mps:
        return "no speed"
    return ", ".join(f"{lo:.2f}-{hi:.2f}" for lo, hi in speeds_mps) + " m/s"


class ActorRelease(BaseModel):
    """Whether one dynamic actor's timeline started, and what the robot did near its area.

    Attributes:
        name: The actor's identifier in the engine and in the position log.
        actor_type: The seed's actor type, e.g. ``"human"``.
        released: Whether the actor's timeline started. An actor without
            a trigger starts at goal dispatch, so it is always released.
        released_at_s: Seconds after goal dispatch when the trigger
            fired, or ``None`` when it never fired.
        trigger: The actor's trigger area, or ``None`` when it has none.
        closest_to_trigger_center_m: How close the robot came to the
            trigger center, or ``None`` when the actor has no trigger or
            the run recorded no world-frame track.
        release: ``"lead"`` when the trigger's lead rule released the
            actor, ``"area"`` when the robot entered its area, ``None``
            when it was never released or the driver did not say.
        robot_speed_mps: The robot's ground-truth speed at the release.
        time_ahead_s: For a lead release, the robot's time to the actor's
            track less the actor's time to the robot's lane at that
            instant, which the lead was authored to hold.
        presented_speeds_mps: The robot speeds at which ``simsentry validate`` finds the
            actor's encounter presented to this robot, or ``None`` when the
            actor neither crosses the route nor stops in the lane, or the
            speed_range could not be measured.
        entry_held_s: Seconds the actor waited short of the robot's lane because the
            robot could not have stopped for it, or ``None`` when it never waited.
        cleared_area_held_s: Seconds the actor waited because its next step would have
            ended inside the robot's cleared area and deeper in it than before the step, or
            ``None`` when it never waited for that.
        line_shift_m: For an actor whose stop the driver placed from the robot's own line,
            how far along its track that line met it past the planned route's crossing,
            negative toward the side the actor came from, or ``None`` for no placed stop.
        stop_shift_m: How far along its track the placed stop moved from its authored place.
        stop_clamp: The bound that held the stop short of the robot's line, or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    actor_type: str
    released: bool
    released_at_s: float | None = None
    trigger: ActorTrigger | None = None
    closest_to_trigger_center_m: float | None = None
    release: str | None = None
    robot_speed_mps: float | None = None
    time_ahead_s: float | None = None
    presented_speeds_mps: tuple[tuple[float, float], ...] | None = None
    entry_held_s: float | None = None
    cleared_area_held_s: float | None = None
    line_shift_m: float | None = None
    stop_shift_m: float | None = None
    stop_clamp: str | None = None

    def describe(self) -> str:
        """Return the report line for an actor the robot never released."""
        line = f"{self.name} ({self.actor_type}) was never released"
        if self.trigger is None:
            return line
        line += (
            f": its trigger area is at ({self.trigger.x:.2f}, {self.trigger.y:.2f}), "
            f"radius {self.trigger.radius_m:.2f} m"
        )
        if self.closest_to_trigger_center_m is None:
            return f"{line}, and the run recorded no track to measure against"
        return (
            f"{line}, and the robot came no closer than "
            f"{self.closest_to_trigger_center_m:.2f} m to its center"
        )

    def describe_speed_range(self) -> str | None:
        """Return the report line for an actor released while the robot was outside its speed_range.

        Returns:
            The line, or ``None`` when the robot's speed at the release was
            inside the speed_range, unknown, or below the slowest speed measured.
        """
        speed = self.robot_speed_mps
        if not self.released or self.presented_speeds_mps is None or speed is None:
            return None
        if speed < SPEED_RANGE_MIN_MPS or any(
            lo <= round(speed, 2) <= hi for lo, hi in self.presented_speeds_mps
        ):
            return None
        return (
            f"{self.name} ({self.actor_type}) was released with the robot at {speed:.2f} m/s, "
            f"and its encounter is presented at {describe_speeds(self.presented_speeds_mps)}: the robot "
            f"may not have met it as the seed describes"
        )

    def describe_entry_hold(self) -> str | None:
        """Return the report line for an actor that waited short of the robot's lane.

        Returns:
            The line, or ``None`` when the actor never waited.
        """
        if not self.entry_held_s:
            return None
        return (
            f"{self.name} ({self.actor_type}) stopped for {self.entry_held_s:.1f} s before "
            f"the robot's lane, because the robot was within its stopping time or on the "
            f"actor's track"
        )

    def describe_cleared_area_hold(self) -> str | None:
        """Return the report line for an actor that waited at the robot's cleared area.

        Returns:
            The line, or ``None`` when the cleared area never held the actor.
        """
        if not self.cleared_area_held_s:
            return None
        return (
            f"{self.name} ({self.actor_type}) waited {self.cleared_area_held_s:.1f} s, because "
            f"its next step would have ended inside the robot's cleared area and deeper in it "
            f"than before the step"
        )

    def describe_stop_clamp(self) -> str | None:
        """Return the report line for a stop a bound held short of the robot's own line.

        Returns:
            The line, or ``None`` when no stop was placed or no bound held it.
        """
        if self.stop_clamp is None or self.line_shift_m is None or self.stop_shift_m is None:
            return None
        moved = (
            "is at its authored place"
            if abs(self.stop_shift_m) < 0.0005
            else f"is {abs(self.stop_shift_m):.2f} m along its track from its authored place"
        )
        side = "past" if self.line_shift_m >= 0.0 else "short of"
        bound = _STOP_CLAMP_BOUNDS.get(self.stop_clamp, self.stop_clamp)
        return (
            f"{self.name} ({self.actor_type}) {moved}, where the robot's own line met its track "
            f"{abs(self.line_shift_m):.2f} m {side} the route's crossing: the stop was clamped at "
            f"{bound}"
        )


def _read_actor_log(work_dir: "Path | None") -> "dict | None":
    if work_dir is None:
        return None
    path = Path(work_dir) / ACTOR_POSITIONS_NAME
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return log if isinstance(log, dict) else None


def _read_hold_map(work_dir: "Path | None", key: str) -> dict[str, float]:
    log = _read_actor_log(work_dir)
    holds = {} if log is None else log.get(key, {})
    return holds if isinstance(holds, dict) else {}


def read_lane_entry_holds(work_dir: "Path | None") -> dict[str, float]:
    """Return the seconds each actor waited short of the robot's lane.

    Args:
        work_dir: The scenario work directory the driver logs into.

    Returns:
        The ``lane_entry_holds`` map of ``actor_positions.json``, empty when no actor waited
        or the log could not be read.
    """
    return _read_hold_map(work_dir, "lane_entry_holds")


def read_cleared_area_holds(work_dir: "Path | None") -> dict[str, float]:
    """Return the seconds each actor waited at the robot's cleared area.

    Args:
        work_dir: The scenario work directory the driver logs into.

    Returns:
        The ``cleared_area_holds`` map of ``actor_positions.json``, empty when the area held
        no actor or the log could not be read.
    """
    return _read_hold_map(work_dir, "cleared_area_holds")


def read_trigger_records(work_dir: "Path | None") -> "dict[str, dict | None] | None":
    """Return the actor driver's trigger records, or ``None`` when it wrote none.

    Args:
        work_dir: The scenario work directory the driver logs into.

    Returns:
        The ``triggers`` map of ``actor_positions.json``, ``{}`` when the
        log has no triggered actor, or ``None`` when no log was written
        or it could not be read.
    """
    log = _read_actor_log(work_dir)
    if log is None:
        return None
    triggers = log.get("triggers", {})
    return triggers if isinstance(triggers, dict) else {}


def actor_releases(
    actors: "Sequence[DynamicActor]",
    trigger_records: "dict[str, dict | None] | None",
    track: "SpeedTrack | None",
    speed_ranges: "dict[int, tuple[tuple[float, float], ...]] | None" = None,
    entry_holds: "dict[str, float] | None" = None,
    cleared_area_holds: "dict[str, float] | None" = None,
) -> list[ActorRelease]:
    """Record for every dynamic actor whether it was released.

    Args:
        actors: The seed's dynamic actors, in the order they were injected.
        trigger_records: The driver's ``triggers`` map, as
            :func:`read_trigger_records` returns it. ``None`` means the
            driver recorded nothing, and no release can be read.
        track: The run's world-frame speed track, for the distance to each
            trigger center.
        speed_ranges: Each crossing or stopping actor's speed range for the robot
            under test, keyed by its index, or ``None`` when not measured.
        entry_holds: The seconds each actor waited short of the robot's lane, as
            :func:`read_lane_entry_holds` returns them.
        cleared_area_holds: The seconds each actor waited at the robot's cleared area, as
            :func:`read_cleared_area_holds` returns them.

    Returns:
        One record per actor, or an empty list when the driver recorded
        nothing: an actor's release is only ever reported from evidence.
    """
    if trigger_records is None:
        return []
    records = []
    for index, actor in enumerate(actors):
        name = actor_pose_key(index)
        entry_held_s = (entry_holds or {}).get(name)
        cleared_area_held_s = (cleared_area_holds or {}).get(name)
        if actor.trigger is None:
            records.append(
                ActorRelease(
                    name=name,
                    actor_type=actor.type,
                    released=True,
                    entry_held_s=entry_held_s,
                    cleared_area_held_s=cleared_area_held_s,
                )
            )
            continue
        fired = trigger_records.get(name)
        record = fired if isinstance(fired, dict) else {}
        records.append(
            ActorRelease(
                name=name,
                actor_type=actor.type,
                released=fired is not None,
                released_at_s=record.get("t_s"),
                trigger=actor.trigger,
                closest_to_trigger_center_m=_closest_to_center_m(track, actor.trigger),
                release=record.get("release"),
                robot_speed_mps=record.get("robot_speed_mps"),
                time_ahead_s=record.get("time_ahead_s"),
                presented_speeds_mps=(speed_ranges or {}).get(index),
                entry_held_s=entry_held_s,
                cleared_area_held_s=cleared_area_held_s,
                line_shift_m=record.get("line_shift_m"),
                stop_shift_m=record.get("stop_shift_m"),
                stop_clamp=record.get("stop_clamp"),
            )
        )
    return records


def _closest_to_center_m(track: "SpeedTrack | None", trigger: ActorTrigger) -> float | None:
    """Return how close the track came to *trigger*'s center, or ``None`` without a track."""
    if not track:
        return None
    return min(math.hypot(x - trigger.x, y - trigger.y) for _, x, y, _, _ in track)
