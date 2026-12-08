# SPDX-License-Identifier: MIT
"""Obstacle AABBs and candidate anchor poses for SimSentry warehouse archetypes.

Exposes ``obstacles_for`` (static-obstacle AABBs per archetype) and
``aisle_centers_for`` (collision-free start/goal candidate poses).
Same ``WorldGenParams`` always yields the same list in the same order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from simsentry.scenarios.loader import Pose

if TYPE_CHECKING:
    from collections.abc import Sequence

    from simsentry.scenarios.loader import StaticObstacle
from simsentry.worlds.generator import (
    ROBOT_RADIUS_DEFAULT,
    WALL_THICKNESS,
    WI_DOCK_WALL_LENGTH,
    WI_ISLAND_DEPTH,
    WI_ISLAND_LENGTH,
    WI_NUM_DOCK_BAYS,
    WorldGenParams,
    compute_mixed_flow_geometry,
    compute_tight_aisle_geometry,
    compute_wide_industrial_geometry,
)


@dataclass(frozen=True)
class Obstacle:
    """Axis-aligned bounding box for a static obstacle."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    kind: str  # "shelf" | "island" | "divider" | "wall" | "obstacle"

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def distance_to(self, x: float, y: float) -> float:
        dx = max(self.x_min - x, 0.0, x - self.x_max)
        dy = max(self.y_min - y, 0.0, y - self.y_max)
        return math.hypot(dx, dy)


def _obstacle(cx: float, cy: float, sx: float, sy: float, kind: str) -> Obstacle:
    hx, hy = sx / 2.0, sy / 2.0
    return Obstacle(cx - hx, cy - hy, cx + hx, cy + hy, kind)


def _wall_obstacles(width_x: float, depth_y: float) -> list[Obstacle]:
    """Four perimeter walls as AABBs sitting outside the interior faces."""
    hx = width_x / 2.0
    hy = depth_y / 2.0
    t = WALL_THICKNESS
    return [
        Obstacle(-hx - t, hy, hx + t, hy + t, "wall"),  # north
        Obstacle(-hx - t, -hy - t, hx + t, -hy, "wall"),  # south
        Obstacle(hx, -hy - t, hx + t, hy + t, "wall"),  # east
        Obstacle(-hx - t, -hy - t, -hx, hy + t, "wall"),  # west
    ]


def _tight_aisle_obstacles(params: WorldGenParams) -> list[Obstacle]:
    geo = compute_tight_aisle_geometry(params)
    seg_len: float = geo["segment_length"]
    return [
        _obstacle(x_c, y_c, seg_len, row_depth, "shelf")
        for y_c, row_depth in zip(geo["row_y_centers"], geo["row_depths"])
        for x_c in geo["segment_x_centers"]
    ]


def _mixed_flow_obstacles(params: WorldGenParams) -> list[Obstacle]:
    geo = compute_mixed_flow_geometry(params)
    shelf_length: float = geo["shelf_length"]
    obstacles: list[Obstacle] = []
    for y_centers in (geo["south_bank_y_centers"], geo["north_bank_y_centers"]):
        for y_c, row_depth in zip(y_centers, geo["row_depths"]):
            for x_c in geo["segment_x_centers"]:
                obstacles.append(_obstacle(x_c, y_c, shelf_length, row_depth, "shelf"))
    return obstacles


def _wide_industrial_obstacles(params: WorldGenParams) -> list[Obstacle]:
    geo = compute_wide_industrial_geometry(params)
    obstacles: list[Obstacle] = []
    for y_c in geo["island_row_y_centers"]:
        for x_c in geo["island_col_x_centers"]:
            obstacles.append(_obstacle(x_c, y_c, WI_ISLAND_LENGTH, WI_ISLAND_DEPTH, "island"))
    for x_c in geo["dock_divider_x_centers"]:
        obstacles.append(
            _obstacle(
                x_c,
                geo["dock_divider_cy"],
                WALL_THICKNESS,
                WI_DOCK_WALL_LENGTH,
                "divider",
            )
        )
    return obstacles


_OBSTACLE_DISPATCH = {
    "tight_aisle": _tight_aisle_obstacles,
    "mixed_flow": _mixed_flow_obstacles,
    "wide_industrial": _wide_industrial_obstacles,
}


def _archetype_geometry(params: WorldGenParams) -> dict:
    if params.archetype == "tight_aisle":
        return compute_tight_aisle_geometry(params)
    if params.archetype == "mixed_flow":
        return compute_mixed_flow_geometry(params)
    if params.archetype == "wide_industrial":
        return compute_wide_industrial_geometry(params)
    raise ValueError(f"Unknown archetype: {params.archetype}")


def obstacles_for(params: WorldGenParams, include_walls: bool = False) -> list[Obstacle]:
    """Return static obstacle AABBs for the archetype's shelves/islands/dividers.

    Args:
        params: Validated world generation parameters.
        include_walls: When True, append the four perimeter-wall AABBs.

    Returns:
        Deterministic list of :class:`Obstacle` boxes.

    Raises:
        ValueError: If ``params.archetype`` is not recognized.
    """
    dispatch = _OBSTACLE_DISPATCH.get(params.archetype)
    if dispatch is None:
        raise ValueError(f"Unknown archetype: {params.archetype}")
    obstacles = dispatch(params)
    if include_walls:
        geo = _archetype_geometry(params)
        obstacles = obstacles + _wall_obstacles(geo["width_x"], geo["depth_y"])
    return obstacles


def seed_obstacle_aabbs(obstacles: "Sequence[StaticObstacle]") -> list[Obstacle]:
    """Return AABBs for a seed's static obstacles (kind ``"obstacle"``).

    A yawed box contributes the AABB of its rotated corners; a cylinder
    contributes its circumscribed square. Conservative envelopes are the
    right shape here: consumers use these for route blocking and
    authoring-time clearance checks, not for collision simulation.

    Args:
        obstacles: Static obstacles from a validated seed layout.

    Returns:
        One :class:`Obstacle` per input, in input order.
    """
    boxes: list[Obstacle] = []
    for obs in obstacles:
        if obs.shape == "box":
            yaw = obs.yaw if obs.yaw is not None else 0.0
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            half_x = (obs.size_x * c + obs.size_y * s) / 2.0
            half_y = (obs.size_x * s + obs.size_y * c) / 2.0
        else:
            half_x = half_y = obs.radius
        boxes.append(
            Obstacle(obs.x - half_x, obs.y - half_y, obs.x + half_x, obs.y + half_y, "obstacle")
        )
    return boxes


def _has_clearance(obstacles: list[Obstacle], x: float, y: float) -> bool:
    return all(obs.distance_to(x, y) >= ROBOT_RADIUS_DEFAULT for obs in obstacles)


def _aisle_center_ys(row_y: list[float], row_depths: list[float]) -> list[float]:
    """Midpoints of the clear aisles between consecutive rows of unequal depth."""
    centers: list[float] = []
    for i in range(len(row_y) - 1):
        south_face = row_y[i] + row_depths[i] / 2.0
        north_face = row_y[i + 1] - row_depths[i + 1] / 2.0
        centers.append((south_face + north_face) / 2.0)
    return centers


def _tight_aisle_centers(params: WorldGenParams) -> list[Pose]:
    geo = compute_tight_aisle_geometry(params)
    segs_x: list[float] = geo["segment_x_centers"]
    obstacles = _tight_aisle_obstacles(params)

    poses: list[Pose] = []
    # Main aisle centers: between consecutive shelf rows, at x = center segment x.
    center_seg_x: float = segs_x[len(segs_x) // 2] if len(segs_x) % 2 == 1 else 0.0
    for y in _aisle_center_ys(geo["row_y_centers"], geo["row_depths"]):
        if _has_clearance(obstacles, center_seg_x, y):
            poses.append(Pose(x=round(center_seg_x, 4), y=round(y, 4), yaw=0.0))
    # Cross-aisle centers: between consecutive x-segments, at y = 0 (warehouse mid).
    for i in range(len(segs_x) - 1):
        x = (segs_x[i] + segs_x[i + 1]) / 2.0
        if _has_clearance(obstacles, x, 0.0):
            poses.append(Pose(x=round(x, 4), y=0.0, yaw=math.pi / 2.0))
    return poses


def _mixed_flow_centers(params: WorldGenParams) -> list[Pose]:
    geo = compute_mixed_flow_geometry(params)
    obstacles = _mixed_flow_obstacles(params)
    poses: list[Pose] = []

    # Main aisle centers per bank: x=0 sits in the central crossing gap
    # between the inner-left and inner-right shelf columns.
    for y_centers in (geo["south_bank_y_centers"], geo["north_bank_y_centers"]):
        for y in _aisle_center_ys(y_centers, geo["row_depths"]):
            if _has_clearance(obstacles, 0.0, y):
                poses.append(Pose(x=0.0, y=round(y, 4), yaw=0.0))
    if _has_clearance(obstacles, 0.0, geo["banks_mid_y"]):
        poses.append(Pose(x=0.0, y=round(geo["banks_mid_y"], 4), yaw=math.pi / 2.0))
    staging_y: float = (geo["staging_y_min"] + geo["staging_y_max"]) / 2.0
    if _has_clearance(obstacles, 0.0, staging_y):
        poses.append(Pose(x=0.0, y=round(staging_y, 4), yaw=math.pi / 2.0))
    return poses


def _wide_industrial_centers(params: WorldGenParams) -> list[Pose]:
    geo = compute_wide_industrial_geometry(params)
    obstacles = _wide_industrial_obstacles(params)
    row_y: list[float] = geo["island_row_y_centers"]
    width_x: float = geo["width_x"]

    poses: list[Pose] = []
    for i in range(len(row_y) - 1):
        y = (row_y[i] + row_y[i + 1]) / 2.0
        if _has_clearance(obstacles, 0.0, y):
            poses.append(Pose(x=0.0, y=round(y, 4), yaw=0.0))

    # Dock-bay approach: midway between the top island row's north face
    # and the dock dividers' south face, at each bay's x-midpoint.
    island_zone_top: float = max(row_y) + WI_ISLAND_DEPTH / 2.0
    divider_south_y: float = geo["dock_divider_cy"] - WI_DOCK_WALL_LENGTH / 2.0
    dock_approach_y: float = (island_zone_top + divider_south_y) / 2.0
    bay_spacing: float = width_x / WI_NUM_DOCK_BAYS
    for d in range(WI_NUM_DOCK_BAYS):
        bay_x: float = -width_x / 2.0 + d * bay_spacing + bay_spacing / 2.0
        if _has_clearance(obstacles, bay_x, dock_approach_y):
            poses.append(Pose(x=round(bay_x, 4), y=round(dock_approach_y, 4), yaw=math.pi / 2.0))
    return poses


_CENTERS_DISPATCH = {
    "tight_aisle": _tight_aisle_centers,
    "mixed_flow": _mixed_flow_centers,
    "wide_industrial": _wide_industrial_centers,
}


def aisle_centers_for(params: WorldGenParams) -> list[Pose]:
    """Return collision-free anchor poses for the archetype's main features.

    Poses include:
    - ``tight_aisle``: one per main aisle plus one per cross-aisle.
    - ``mixed_flow``: one per main aisle in each bank, one at the
      crossing-corridor center, one at the staging-area center.
    - ``wide_industrial``: one per main corridor, one per dock-bay approach.

    Every pose sits at least ``ROBOT_RADIUS_DEFAULT`` m from every
    static obstacle AABB, with yaw along the feature's principal axis.

    Args:
        params: Validated world generation parameters.

    Returns:
        Deterministic list of :class:`~simsentry.scenarios.loader.Pose`
        candidates. Empty iff the archetype admits no safe anchor.

    Raises:
        ValueError: If ``params.archetype`` is not recognized.
    """
    dispatch = _CENTERS_DISPATCH.get(params.archetype)
    if dispatch is None:
        raise ValueError(f"Unknown archetype: {params.archetype}")
    return dispatch(params)
