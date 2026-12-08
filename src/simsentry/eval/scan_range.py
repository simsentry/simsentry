# SPDX-License-Identifier: MIT
"""The nearest valid return in a lidar scan, as the lidar reported it.

This module must stay standard-library-only so it imports under a bare
system interpreter with no third-party packages installed.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional


def nearest_valid_range_m(ranges: Iterable[float], range_min: float) -> Optional[float]:
    """Return the smallest valid range, or ``None`` when no ray is valid.

    A ray is valid when it is finite, positive and at or above *range_min*:
    zero and infinite returns are the sensor's no-return markers and a
    return under its declared minimum is noise.
    """
    valid = [r for r in ranges if math.isfinite(r) and r > 0.0 and r >= range_min]
    return min(valid) if valid else None
