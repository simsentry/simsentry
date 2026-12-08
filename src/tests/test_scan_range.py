# SPDX-License-Identifier: MIT
"""Tests for ``simsentry.eval.scan_range``: the raw lidar minimum."""

from __future__ import annotations

import math

from simsentry.eval.scan_range import nearest_valid_range_m


class TestNearestValidRange:
    def test_skips_no_return_markers_and_noise_under_range_min(self) -> None:
        assert nearest_valid_range_m([0.0, math.inf, 0.05, 0.3, math.nan], 0.12) == 0.3

    def test_no_valid_ray_reads_none(self) -> None:
        assert nearest_valid_range_m([0.0, math.inf], 0.0) is None
        assert nearest_valid_range_m([], 0.0) is None
