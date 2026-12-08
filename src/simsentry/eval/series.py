# SPDX-License-Identifier: MIT
"""Precision every recorded series shares: stamps to 1 ms, values to 0.1 mm, 0.1 mrad and 0.1 mm/s.

The collector's odom track, the engine's ground-truth track and the bag
analyzer's series all round through this module, so the series in a
bundle agree to the digit whichever source produced them.

This module must stay standard-library-only so it imports under a bare
system interpreter with no third-party packages installed.
"""

from __future__ import annotations

STAMP_DECIMALS: int = 3
"""Decimals a sample stamp keeps: 1 ms on the simulator clock."""

# Far below every gate tolerance; full doubles triple the size of a bundle's series.
VALUE_DECIMALS: int = 4
"""Decimals a position, heading or speed keeps: 0.1 mm, 0.1 mrad, 0.1 mm/s."""


def round_timed_sample(t_s: float, value: float) -> tuple[float, float]:
    """Round a ``(t_s, value)`` sample to the series precision."""
    return (round(t_s, STAMP_DECIMALS), round(value, VALUE_DECIMALS))


def round_pose(pose: tuple[float, float, float]) -> tuple[float, float, float]:
    """Round an ``(x, y, yaw)`` pose to the series precision."""
    x, y, yaw = pose
    return (round(x, VALUE_DECIMALS), round(y, VALUE_DECIMALS), round(yaw, VALUE_DECIMALS))


def round_track_sample(
    t_s: float, x: float, y: float, yaw: float, speed_mps: float
) -> tuple[float, float, float, float, float]:
    """Round a ``(t_s, x, y, yaw, speed_mps)`` sample to the series precision."""
    return (
        round(t_s, STAMP_DECIMALS),
        round(x, VALUE_DECIMALS),
        round(y, VALUE_DECIMALS),
        round(yaw, VALUE_DECIMALS),
        round(speed_mps, VALUE_DECIMALS),
    )
