# SPDX-License-Identifier: MIT
"""Coarse plausible-route model over a warehouse layout.

Plans the shortest traversable start->goal polyline on a coarse
occupancy grid built from the archetype's obstacle AABBs inflated by
the robot footprint radius. The result approximates the route a
well-tuned planner would drive; authoring heuristics measure gate
liveness (forbidden-zone proximity, actor encounters) against it
rather than against the straight start->goal segment, which crosses
shelves.
"""

from __future__ import annotations

import heapq
import math
from typing import Iterable, Optional, Protocol, Sequence

import numpy as np

from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT

ROUTE_RESOLUTION_M: float = 0.1

ROUTE_PLANNING_MARGIN_M: float = 0.04
"""Clearance added to a robot's bounding radius to get its planning radius (meters).

The grid resolves 0.1 m, so a route planned at exactly the body radius can
run along a cell boundary flush against structure. This margin holds it
off, and keeps the reference TurtleBot3 Waffle at the
:data:`~simsentry.worlds.generator.ROBOT_RADIUS_DEFAULT` authoring value.
"""

COSTMAP_RESOLUTION_M: float = 0.05
"""Cell size of nav2_bringup's costmaps and of the generated map (meters)."""

COSTMAP_FOOTPRINT_PADDING_M: float = 0.01
"""Nav2's default ``footprint_padding`` on both costmaps (meters)."""

COSTMAP_MAP_MARGIN_M: float = 0.02
"""How far beyond its face the generated map marks mapped structure (meters)."""

_SQRT2: float = math.sqrt(2.0)
# How far (in cells) start/goal snapping may move a pose that lands on
# a blocked cell, covering poses hugging an inflated obstacle face.
_SNAP_RADIUS_CELLS: int = 3


class AABB(Protocol):
    """Anything with axis-aligned min/max bounds (Obstacle, ForbiddenZone)."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float


def aabb_distance_to(box: AABB, x: float, y: float) -> float:
    """Return the Euclidean distance from a point to *box* (0 inside)."""
    dx = max(box.x_min - x, 0.0, x - box.x_max)
    dy = max(box.y_min - y, 0.0, y - box.y_max)
    return math.hypot(dx, dy)


def planning_radius_m(bounding_radius_m: float) -> float:
    """Return the grid inflation for a robot whose body fits *bounding_radius_m*."""
    return bounding_radius_m + ROUTE_PLANNING_MARGIN_M


def costmap_inscribed_radius_m(robot_radius_m: float) -> float:
    """Return the inscribed radius Nav2 derives from a costmap's ``robot_radius``.

    Args:
        robot_radius_m: The costmap's ``robot_radius`` in meters.

    Returns:
        The inscribed radius in meters, with Nav2's default footprint padding
        applied.
    """

    def padded(value: float) -> float:
        return value + COSTMAP_FOOTPRINT_PADDING_M * ((value > 0) - (value < 0))

    points = [
        (
            padded(robot_radius_m * math.cos(index * math.pi / 8)),
            padded(robot_radius_m * math.sin(index * math.pi / 8)),
        )
        for index in range(16)
    ]
    least = math.inf
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
        dx, dy = bx - ax, by - ay
        along = max(0.0, min(1.0, -(ax * dx + ay * dy) / (dx * dx + dy * dy)))
        least = min(least, math.hypot(ax, ay), math.hypot(ax + along * dx, ay + along * dy))
    return least


def costmap_nearest_center_m(robot_radius_m: float) -> float:
    """Return how near an obstacle cell the center of a robot with a costmap circle can plan.

    Args:
        robot_radius_m: The costmap's ``robot_radius`` in meters.

    Returns:
        The distance in meters from an obstacle cell's center to the nearest
        cell center outside the inscribed radius.
    """
    inscribed_m = costmap_inscribed_radius_m(robot_radius_m)
    reach = math.ceil(inscribed_m / COSTMAP_RESOLUTION_M) + 1
    return min(
        distance
        for i in range(reach + 1)
        for j in range(reach + 1)
        if (distance := COSTMAP_RESOLUTION_M * math.hypot(i, j)) > inscribed_m
    )


def costmap_planning_radius_m(robot_radius_m: float) -> float:
    """Return the grid inflation for a robot whose Nav2 costmaps set *robot_radius_m*.

    Args:
        robot_radius_m: The ``robot_radius`` of the robot's Nav2 costmaps in
            meters.

    Returns:
        The radius in meters: :func:`costmap_nearest_center_m` plus one costmap
        cell's diagonal and :data:`COSTMAP_MAP_MARGIN_M`.
    """
    return (
        costmap_nearest_center_m(robot_radius_m)
        + math.sqrt(2.0) * COSTMAP_RESOLUTION_M
        + COSTMAP_MAP_MARGIN_M
    )


def envelope_planning_radius_m(bounding_radius_m: float, costmap_radius_m: float | None) -> float:
    """Return the grid inflation the envelope check plans a robot's route at.

    Args:
        bounding_radius_m: Radius of the circle the robot's body fits in.
        costmap_radius_m: The ``robot_radius`` the robot's shipped Nav2 tune
            gives its costmaps, or ``None`` when no such tune applies.

    Returns:
        The body's planning radius, or the costmap circle's when that is
        larger.
    """
    radius = planning_radius_m(bounding_radius_m)
    if costmap_radius_m is None:
        return radius
    return max(radius, costmap_planning_radius_m(costmap_radius_m))


class _Grid:
    """Occupancy grid over the warehouse interior."""

    def __init__(self, width_x: float, depth_y: float, resolution_m: float) -> None:
        self.resolution = resolution_m
        self.half_x = width_x / 2.0
        self.half_y = depth_y / 2.0
        self.cols = max(1, int(math.ceil(width_x / resolution_m)))
        self.rows = max(1, int(math.ceil(depth_y / resolution_m)))
        self.blocked: np.ndarray = np.zeros(self.cols * self.rows, dtype=bool)

    def index(self, col: int, row: int) -> int:
        return row * self.cols + col

    def cell_center(self, col: int, row: int) -> tuple[float, float]:
        return (
            -self.half_x + (col + 0.5) * self.resolution,
            -self.half_y + (row + 0.5) * self.resolution,
        )

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        col = int((x + self.half_x) / self.resolution)
        row = int((y + self.half_y) / self.resolution)
        return (
            min(max(col, 0), self.cols - 1),
            min(max(row, 0), self.rows - 1),
        )

    def block_around(self, box: AABB, inflation_m: float) -> None:
        """Block every cell whose center lies within *inflation_m* of *box*."""
        lo_col, lo_row = self.cell_of(box.x_min - inflation_m, box.y_min - inflation_m)
        hi_col, hi_row = self.cell_of(box.x_max + inflation_m, box.y_max + inflation_m)
        cx = -self.half_x + (np.arange(lo_col, hi_col + 1) + 0.5) * self.resolution
        cy = -self.half_y + (np.arange(lo_row, hi_row + 1) + 0.5) * self.resolution
        dx = np.maximum(np.maximum(box.x_min - cx, 0.0), cx - box.x_max)
        dy = np.maximum(np.maximum(box.y_min - cy, 0.0), cy - box.y_max)
        within = np.hypot(dx[np.newaxis, :], dy[:, np.newaxis]) < inflation_m
        view = self.blocked.reshape(self.rows, self.cols)
        view[lo_row : hi_row + 1, lo_col : hi_col + 1] |= within


def _snap_to_free(grid: _Grid, x: float, y: float) -> Optional[tuple[int, int]]:
    """Return the nearest free cell to (x, y) within the snap radius."""
    col0, row0 = grid.cell_of(x, y)
    best: Optional[tuple[int, int]] = None
    best_d = math.inf
    for d_row in range(-_SNAP_RADIUS_CELLS, _SNAP_RADIUS_CELLS + 1):
        for d_col in range(-_SNAP_RADIUS_CELLS, _SNAP_RADIUS_CELLS + 1):
            col, row = col0 + d_col, row0 + d_row
            if not (0 <= col < grid.cols and 0 <= row < grid.rows):
                continue
            if grid.blocked[grid.index(col, row)]:
                continue
            d = d_col * d_col + d_row * d_row
            if d < best_d:
                best_d = d
                best = (col, row)
    return best


_NEIGHBORS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


def _astar(
    grid: _Grid,
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
) -> Optional[list[tuple[int, int]]]:
    """8-connected A* between two free cells; None when unreachable."""
    start_idx = grid.index(*start_cell)
    goal_idx = grid.index(*goal_cell)
    goal_col, goal_row = goal_cell

    def heuristic(col: int, row: int) -> float:
        dx = abs(col - goal_col)
        dy = abs(row - goal_row)
        return max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)

    g_score: dict[int, float] = {start_idx: 0.0}
    came_from: dict[int, int] = {}
    open_heap: list[tuple[float, int, int, int]] = [
        (heuristic(*start_cell), start_idx, start_cell[0], start_cell[1])
    ]
    closed: set[int] = set()

    while open_heap:
        _, idx, col, row = heapq.heappop(open_heap)
        if idx == goal_idx:
            cells = [(col, row)]
            while idx in came_from:
                idx = came_from[idx]
                cells.append((idx % grid.cols, idx // grid.cols))
            cells.reverse()
            return cells
        if idx in closed:
            continue
        closed.add(idx)
        for d_col, d_row, step in _NEIGHBORS:
            n_col, n_row = col + d_col, row + d_row
            if not (0 <= n_col < grid.cols and 0 <= n_row < grid.rows):
                continue
            n_idx = grid.index(n_col, n_row)
            if grid.blocked[n_idx]:
                continue
            # A diagonal step must not cut the corner of a blocked cell.
            if d_col != 0 and d_row != 0:
                if (
                    grid.blocked[grid.index(col + d_col, row)]
                    or grid.blocked[grid.index(col, row + d_row)]
                ):
                    continue
            tentative = g_score[idx] + step
            if tentative < g_score.get(n_idx, math.inf):
                g_score[n_idx] = tentative
                came_from[n_idx] = idx
                heapq.heappush(
                    open_heap,
                    (tentative + heuristic(n_col, n_row), n_idx, n_col, n_row),
                )
    return None


def plan_route(
    width_x: float,
    depth_y: float,
    obstacles: Sequence[AABB],
    start: tuple[float, float],
    goal: tuple[float, float],
    extra_boxes: Iterable[AABB] = (),
    resolution_m: float = ROUTE_RESOLUTION_M,
    inflation_m: float = ROBOT_RADIUS_DEFAULT,
) -> Optional[list[tuple[float, float]]]:
    """Plan the shortest traversable start->goal polyline.

    Args:
        width_x: Interior envelope width (meters, centered on 0).
        depth_y: Interior envelope depth (meters, centered on 0).
        obstacles: Static obstacle AABBs (include the perimeter walls
            so inflation shrinks the interior at its edges).
        start: Start position ``(x, y)``.
        goal: Goal position ``(x, y)``.
        extra_boxes: Additional AABBs treated as obstacles, e.g. a
            forbidden zone, to test whether a detour route exists.
        resolution_m: Grid cell size.
        inflation_m: Clearance radius applied around every AABB.

    Returns:
        Polyline ``[(x, y), ...]`` running exact-start -> cell centers
        -> exact-goal, or ``None`` when no traversable route exists.
    """
    grid = _Grid(width_x, depth_y, resolution_m)
    for box in obstacles:
        grid.block_around(box, inflation_m)
    for box in extra_boxes:
        grid.block_around(box, inflation_m)

    start_cell = _snap_to_free(grid, *start)
    goal_cell = _snap_to_free(grid, *goal)
    if start_cell is None or goal_cell is None:
        return None

    cells = _astar(grid, start_cell, goal_cell)
    if cells is None:
        return None

    route = [start]
    route.extend(grid.cell_center(col, row) for col, row in cells)
    route.append(goal)
    return route


def route_arc_lengths(route: Sequence[tuple[float, float]]) -> list[float]:
    """Return the cumulative arc length at every route vertex."""
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    return lengths


def min_route_distance_to_aabb(route: Sequence[tuple[float, float]], box: AABB) -> float:
    """Return the minimum distance from any route vertex to *box*."""
    return min(aabb_distance_to(box, x, y) for x, y in route)


def point_along_route(
    route: Sequence[tuple[float, float]],
    arc_lengths: Sequence[float],
    arc: float,
) -> tuple[float, float]:
    """Return the point at cumulative arc length *arc* along the route."""
    if arc <= 0.0:
        return route[0]
    if arc >= arc_lengths[-1]:
        return route[-1]
    for i in range(1, len(route)):
        if arc_lengths[i] >= arc:
            seg = arc_lengths[i] - arc_lengths[i - 1]
            if seg <= 0.0:
                return route[i]
            t = (arc - arc_lengths[i - 1]) / seg
            x0, y0 = route[i - 1]
            x1, y1 = route[i]
            return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
    return route[-1]
