# SPDX-License-Identifier: MIT
"""Tests for :mod:`simsentry.worlds.layout_helpers`.

Covers candidate-count minimums per archetype, clearance and
collision-free guarantees, determinism, edge cases (``num_aisles=1``,
max ``aisle_width_m``), and yaw sanity.
"""

from __future__ import annotations

import math

import pytest

from simsentry.scenarios.loader import Pose
from simsentry.worlds.generator import (
    ROBOT_RADIUS_DEFAULT,
    WI_NUM_DOCK_BAYS,
    WorldGenParams,
)
from simsentry.worlds.layout_helpers import (
    _mixed_flow_obstacles,
    _tight_aisle_obstacles,
    _wide_industrial_obstacles,
    aisle_centers_for,
)

_ARCHETYPE_OBSTACLES = {
    "tight_aisle": _tight_aisle_obstacles,
    "mixed_flow": _mixed_flow_obstacles,
    "wide_industrial": _wide_industrial_obstacles,
}


def _inside(box, x: float, y: float) -> bool:
    return box.contains(x, y)


def _clearance(box, x: float, y: float) -> float:
    return box.distance_to(x, y)


def test_minimum_candidate_counts_per_archetype():
    """Each archetype returns at least one candidate per logical feature."""
    ta = aisle_centers_for(WorldGenParams(archetype="tight_aisle", aisle_width_m=1.7, num_aisles=3))
    # 3 main aisles (num_aisles) + 2 cross-aisles (3-segment layout) = 5.
    assert len(ta) >= 3 + 2

    mf = aisle_centers_for(WorldGenParams(archetype="mixed_flow", aisle_width_m=1.7, num_aisles=3))
    # 3 aisles per bank * 2 banks + crossing + staging = 8.
    assert len(mf) >= 2 * 3 + 2

    wi = aisle_centers_for(
        WorldGenParams(archetype="wide_industrial", aisle_width_m=1.7, num_aisles=3)
    )
    # 3 main corridors + 10 dock bays = 13.
    assert len(wi) >= 3 + WI_NUM_DOCK_BAYS


@pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
@pytest.mark.parametrize("aisle_width_m", [1.5, 1.7, 2.5])
def test_candidates_are_collision_free(archetype: str, aisle_width_m: float):
    """Each pose sits outside every obstacle AABB with >= robot-radius clearance."""
    params = WorldGenParams(archetype=archetype, aisle_width_m=aisle_width_m, num_aisles=3)
    aabbs = _ARCHETYPE_OBSTACLES[archetype](params)
    poses = aisle_centers_for(params)
    assert poses, f"{archetype}/{aisle_width_m} returned no candidates"
    for pose in poses:
        for box in aabbs:
            assert not _inside(box, pose.x, pose.y), (
                f"{archetype}/{aisle_width_m}: pose ({pose.x}, {pose.y}) is inside {box}"
            )
            assert _clearance(box, pose.x, pose.y) >= ROBOT_RADIUS_DEFAULT - 1e-6, (
                f"{archetype}/{aisle_width_m}: pose ({pose.x}, {pose.y}) has clearance "
                f"{_clearance(box, pose.x, pose.y):.4f} < robot radius {ROBOT_RADIUS_DEFAULT}"
            )


@pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
def test_deterministic_for_same_params(archetype: str):
    """Same params -> identical pose list (order, values, yaw)."""
    params = WorldGenParams(archetype=archetype, aisle_width_m=1.5, num_aisles=4)
    first = aisle_centers_for(params)
    second = aisle_centers_for(params)
    assert len(first) == len(second)
    for p1, p2 in zip(first, second):
        assert (p1.x, p1.y, p1.yaw) == (p2.x, p2.y, p2.yaw)


@pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
def test_num_aisles_one_still_returns_candidates(archetype: str):
    """Smallest legal layout still yields at least one usable anchor."""
    params = WorldGenParams(archetype=archetype, aisle_width_m=1.7, num_aisles=1)
    poses = aisle_centers_for(params)
    assert len(poses) >= 1, f"{archetype} with num_aisles=1 returned no candidates"
    # Every pose must still be collision-free.
    aabbs = _ARCHETYPE_OBSTACLES[archetype](params)
    for pose in poses:
        for box in aabbs:
            assert _clearance(box, pose.x, pose.y) >= ROBOT_RADIUS_DEFAULT - 1e-6


@pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
def test_max_aisle_width_returns_sane_candidates(archetype: str):
    """aisle_width_m=6.0 (Pydantic le) yields a non-empty, collision-free pose list.

    The widest permitted aisle still produces candidates for every
    archetype; tight_aisle keeps its standard 3-segment layout (the
    default 5.4 m shelf length stays above TA_MIN_SEGMENT_LENGTH).
    """
    params = WorldGenParams(archetype=archetype, aisle_width_m=6.0, num_aisles=2)
    poses = aisle_centers_for(params)
    assert len(poses) >= 1, f"{archetype} with aisle_width_m=6.0 returned no candidates"
    aabbs = _ARCHETYPE_OBSTACLES[archetype](params)
    for pose in poses:
        for box in aabbs:
            assert _clearance(box, pose.x, pose.y) >= ROBOT_RADIUS_DEFAULT - 1e-6


@pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
def test_yaw_values_are_axis_aligned(archetype: str):
    """Every candidate's yaw is a multiple of pi/2 (within 1e-6)."""
    params = WorldGenParams(archetype=archetype, aisle_width_m=1.7, num_aisles=3)
    allowed = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)
    for pose in aisle_centers_for(params):
        assert any(abs(pose.yaw - a) < 1e-6 for a in allowed), (
            f"{archetype}: yaw {pose.yaw} is not axis-aligned"
        )


def test_pose_return_type_is_loader_pose():
    """Helper returns the Pydantic Pose from scenarios.loader (not a tuple)."""
    params = WorldGenParams(archetype="tight_aisle", aisle_width_m=1.7, num_aisles=3)
    for pose in aisle_centers_for(params):
        assert isinstance(pose, Pose)


def test_unknown_archetype_raises():
    """A Pydantic-validated params with an unknown archetype string is rejected."""
    params = WorldGenParams(archetype="nonexistent", aisle_width_m=1.7, num_aisles=3)
    with pytest.raises(ValueError, match="Unknown archetype"):
        aisle_centers_for(params)
