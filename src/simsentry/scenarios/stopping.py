# SPDX-License-Identifier: MIT
"""A robot's stopping distance as a time at its speed, which every actor encounter must leave it."""

from __future__ import annotations

# The reference stacks cut their speed by a fifth within 0.33 to 0.67 s of a pedestrian entering
# their lane, then brake at the controller's default deceleration.
STOP_REACTION_S: float = 0.7
STOP_DECEL_MPS2: float = 3.0


def stopping_time_s(speed_mps: float) -> float:
    """Return the time a robot takes at *speed_mps* to cover the distance it needs to react and brake.

    Args:
        speed_mps: The robot's speed.

    Returns:
        Seconds, at that speed, over the reaction distance plus the braking distance.
    """
    return STOP_REACTION_S + speed_mps / (2.0 * STOP_DECEL_MPS2)
