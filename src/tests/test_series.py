# SPDX-License-Identifier: MIT
"""Tests for simsentry.eval.series: the precision every recorded series shares."""

from __future__ import annotations

from simsentry.eval.series import (
    STAMP_DECIMALS,
    VALUE_DECIMALS,
    round_pose,
    round_timed_sample,
    round_track_sample,
)


class TestSeriesPrecision:
    def test_stamps_keep_a_millisecond_and_values_a_tenth_of_a_millimeter(self) -> None:
        assert (STAMP_DECIMALS, VALUE_DECIMALS) == (3, 4)

    def test_track_sample_rounds_each_component(self) -> None:
        assert round_track_sample(1.23456, 2.345678, -3.456789, 0.123456, 0.987654) == (
            1.235,
            2.3457,
            -3.4568,
            0.1235,
            0.9877,
        )

    def test_pose_rounds_each_component(self) -> None:
        assert round_pose((1.23456789, -2.98765432, 0.1234567)) == (1.2346, -2.9877, 0.1235)

    def test_timed_sample_rounds_stamp_and_value(self) -> None:
        assert round_timed_sample(8.3333333, 0.51594) == (8.333, 0.5159)
