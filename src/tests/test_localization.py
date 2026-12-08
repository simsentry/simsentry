# SPDX-License-Identifier: MIT
"""Tests for how far AMCL's last pose was from the recorded track."""

from __future__ import annotations

import pytest

from simsentry.eval.localization import (
    PAIRING_LIMIT_S,
    AmclPose,
    BeliefError,
    end_belief_error,
)

_TRACK = [
    (10.0, 0.0, 0.0, 0.0, 0.2),
    (10.033, 0.01, 0.0, 0.0, 0.2),
    (10.067, 0.02, 0.0, 0.0, 0.2),
]


def _pose(stamp_s: float, x: float = 1.5, y: float = 2.0) -> AmclPose:
    return AmclPose(stamp_s=stamp_s, x=x, y=y, yaw=0.0)


class TestEndBeliefError:
    def test_the_pose_is_paired_with_the_nearest_sample(self) -> None:
        error = end_belief_error(_TRACK, "stream", _pose(10.06, x=0.02, y=1.0))

        assert error == BeliefError(error_m=1.0, stamp_s=10.06, source="stream")

    def test_the_distance_is_planar(self) -> None:
        error = end_belief_error(_TRACK, "rosbag", _pose(10.0, x=3.0, y=4.0))

        assert error is not None
        assert error.error_m == pytest.approx(5.0)

    def test_a_sample_at_the_limit_still_pairs(self) -> None:
        stamp = 10.067 + PAIRING_LIMIT_S

        assert end_belief_error(_TRACK, "stream", _pose(stamp)) is not None

    def test_no_sample_near_the_stamp_records_no_value(self) -> None:
        """A pose from before the track began is not paired with the track's first sample."""
        assert end_belief_error(_TRACK, "stream", _pose(10.0 - PAIRING_LIMIT_S - 0.01)) is None
        assert end_belief_error(_TRACK, "stream", _pose(4.2)) is None

    def test_an_empty_track_records_no_value(self) -> None:
        assert end_belief_error([], "ground-truth", _pose(10.0)) is None

    def test_values_round_to_the_series_precision(self) -> None:
        error = end_belief_error(_TRACK, "stream", _pose(10.0334567, x=0.01, y=0.123456789))

        assert error is not None
        assert error.error_m == 0.1235
        assert error.stamp_s == 10.033


class TestBeliefErrorDescribe:
    def test_the_line_names_the_distance_and_both_sources(self) -> None:
        error = BeliefError(error_m=1.5634, stamp_s=98.2, source="ground-truth")

        assert error.describe() == (
            "Nav2 believed the robot was 1.56 m from where it was [amcl_pose against ground-truth]"
        )
