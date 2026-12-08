# SPDX-License-Identifier: MIT
"""How far AMCL's believed pose was from where the robot was at the end of the run.

AMCL publishes ``/amcl_pose`` after each filter update, stamped with the scan
the update used, so its last message is where AMCL last placed the robot. This
module pairs that pose with the world-frame track sample nearest its stamp, so
the distance between them is the localizer's error at that moment.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from simsentry.eval.series import STAMP_DECIMALS, VALUE_DECIMALS

# At the TurtleBot3 waffle's 0.26 m/s top speed the robot moves 0.026 m in this
# time, and a 30 Hz odometry stream holds three samples in it.
PAIRING_LIMIT_S: float = 0.1
"""Farthest a track sample's stamp may be from the pose's stamp to pair with it."""


class AmclPose(BaseModel):
    """One pose AMCL published on ``/amcl_pose``.

    Attributes:
        stamp_s: The message's header stamp, in simulator-clock seconds.
        x: Believed x in the map frame, in meters.
        y: Believed y in the map frame, in meters.
        yaw: Believed heading in radians.
    """

    model_config = ConfigDict(extra="forbid")

    stamp_s: float
    x: float
    y: float
    yaw: float


class BeliefError(BaseModel):
    """How far AMCL's last pose was from the robot's recorded position at its stamp.

    Attributes:
        error_m: Distance between the believed and the recorded position.
        stamp_s: The pose's stamp, in simulator-clock seconds.
        source: The source tag of the world-frame track the pose was
            paired with.
    """

    model_config = ConfigDict(extra="forbid")

    error_m: float
    stamp_s: float
    source: str

    def describe(self) -> str:
        """Return the report line: the distance and what it was measured against."""
        return (
            f"Nav2 believed the robot was {self.error_m:.2f} m from where it was "
            f"[amcl_pose against {self.source}]"
        )


def end_belief_error(
    track: list[tuple[float, float, float, float, float]],
    source: str,
    pose: AmclPose,
) -> BeliefError | None:
    """Return the distance from *pose* to the track sample nearest its stamp.

    Args:
        track: The world-frame ``(t_s, x, y, yaw, speed_mps)`` track, on
            the simulator clock.
        source: The track's source tag.
        pose: AMCL's last published pose.

    Returns:
        The error, or ``None`` when the track holds no sample within
        :data:`PAIRING_LIMIT_S` of the pose's stamp.
    """
    if not track:
        return None
    nearest = min(track, key=lambda sample: abs(sample[0] - pose.stamp_s))
    if abs(nearest[0] - pose.stamp_s) > PAIRING_LIMIT_S:
        return None
    _, x, y, _, _ = nearest
    return BeliefError(
        error_m=round(math.hypot(pose.x - x, pose.y - y), VALUE_DECIMALS),
        stamp_s=round(pose.stamp_s, STAMP_DECIMALS),
        source=source,
    )
