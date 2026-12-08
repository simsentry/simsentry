# SPDX-License-Identifier: MIT
"""The part of a run the gates judge when something other than the robot ended its drive.

A moving actor follows its path whatever the robot does, so after its first
contact with the robot the engine can push the robot out of its way. The
gates judge the run up to that contact. The contact counts as a collision,
and the speed, zone and clearance gates read only the samples from before it.
A stack input that went silent or whose publisher exited is cut the same way,
at the instant the run measured.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from simsentry.adapters.identifiers import actor_pose_key
from simsentry.eval.series import STAMP_DECIMALS

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from simsentry.eval.metrics import ActorContact, MetricsSnapshot
    from simsentry.scenarios.loader import DynamicActor


def moving_actor_types(actors: "Sequence[DynamicActor]") -> dict[str, str]:
    """Return each moving actor's name mapped to its type.

    Args:
        actors: The seed's dynamic actors, in the order they were injected.

    Returns:
        One entry per actor whose behavior is neither ``stationary`` nor
        ``hold_and_clear``. A stationary actor stays where the seed put it,
        and a held vehicle steps only where it stays 0.3 m from a circle around
        the robot's outline or comes no closer, so a contact with either is the
        robot's own, like a contact with a rack.
    """
    return {
        actor_pose_key(index): actor.type
        for index, actor in enumerate(actors)
        if actor.behavior not in ("stationary", "hold_and_clear")
    }


def goal_withhold_reason(contact: "ActorContact") -> str:
    """Return why a goal that failed after *contact* has no verdict, as the start of a sentence."""
    return (
        f"{contact.actor} ({contact.actor_type}) came into contact with the robot at "
        f"t={contact.stamp_s:.1f} s, and a moving actor keeps to its path whatever the robot does"
    )


def before_actor_contact(snapshot: "MetricsSnapshot") -> "MetricsSnapshot":
    """Return the part of *snapshot* the gates judge.

    Args:
        snapshot: A run's finalized metrics, with its goal outcome set.

    Returns:
        *snapshot* itself when no moving actor touched the robot. Otherwise
        a copy whose collision count holds the collisions that started up
        to and including the contact, whose speed and track series hold
        only the samples from before it, with their peaks read from those
        samples, and which ends at the contact. The
        goal outcome and where the robot ended stay as measured.
    """
    contact = snapshot.actor_contact
    if contact is None:
        return snapshot
    return _cut(snapshot, contact.precedes, contact.collision_count, contact.stamp_s)


def before_instant(snapshot: "MetricsSnapshot", instant_s: float) -> "MetricsSnapshot":
    """Return the part of *snapshot* from before *instant_s*.

    Args:
        snapshot: A run's metrics, with its goal outcome set.
        instant_s: An absolute simulator-clock time.

    Returns:
        A copy whose collision count holds the collisions that started
        before *instant_s* (and any whose sample had no stamp), whose speed
        and track series hold only the samples from before it, with their
        peaks read from those samples, and which ends at it. A moving actor's contact from after it is left out. The goal
        outcome and where the robot ended stay as measured.
    """
    cut_s = round(instant_s, STAMP_DECIMALS)

    def precedes(t_s: float) -> bool:
        return round(t_s, STAMP_DECIMALS) < cut_s

    collision_count = (
        None
        if snapshot.collision_count is None
        else sum(1 for stamp_s in snapshot.collision_stamps if stamp_s is None or precedes(stamp_s))
    )
    judged = _cut(snapshot, precedes, collision_count, instant_s)
    contact = judged.actor_contact
    if contact is not None and not precedes(contact.stamp_s):
        judged.actor_contact = None
    return judged


def _cut(
    snapshot: "MetricsSnapshot",
    precedes: "Callable[[float], bool]",
    collision_count: int | None,
    stop_stamp_s: float,
) -> "MetricsSnapshot":
    """Return a copy of *snapshot* holding the samples *precedes* keeps, ending at *stop_stamp_s*."""

    def before(samples: list) -> list:
        return [s for s in samples if precedes(s[0])]

    speed_samples = before(snapshot.speed_samples)
    updates: dict[str, object] = {
        "collision_count": collision_count,
        "speed_samples": speed_samples,
        "max_speed_mps": max((v for _, v in speed_samples), default=None),
        "speed_track": before(snapshot.speed_track),
        "ground_truth_speed_track": before(snapshot.ground_truth_speed_track),
        "stop_stamp_s": stop_stamp_s,
    }
    rb = snapshot.rosbag_metrics
    if rb is not None:
        offset = rb.first_stamp_s or 0.0

        def bag_before(samples: list) -> list:
            return [s for s in samples if precedes(s[0] + offset)]

        bag_speed = bag_before(rb.speed_samples)
        bag_updates: dict[str, object] = {
            "speed_samples": bag_speed,
            "speed_track": bag_before(rb.speed_track),
        }
        if rb.max_speed_mps is not None:
            bag_updates["max_speed_mps"] = max((v for _, v in bag_speed), default=None)
        updates["rosbag_metrics"] = rb.model_copy(update=bag_updates)
    return snapshot.model_copy(update=updates)
