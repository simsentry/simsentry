# SPDX-License-Identifier: MIT
"""Tests for :mod:`simsentry.worlds.route_model`.

Covers route planning around obstacles, obstacle inflation, extra-box
detour planning, unreachability, snapping, and the polyline helpers.
"""

from __future__ import annotations

import math

import pytest

from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT, WorldGenParams
from simsentry.worlds.layout_helpers import Obstacle, aisle_centers_for, obstacles_for
from simsentry.robot_profile import _TB3_OUTLINES
from simsentry.worlds.map_generator import _OBSTACLE_INFLATION, DEFAULT_RESOLUTION
from simsentry.worlds.route_model import (
    COSTMAP_MAP_MARGIN_M,
    COSTMAP_RESOLUTION_M,
    ROUTE_PLANNING_MARGIN_M,
    aabb_distance_to,
    costmap_inscribed_radius_m,
    costmap_nearest_center_m,
    costmap_planning_radius_m,
    envelope_planning_radius_m,
    min_route_distance_to_aabb,
    plan_route,
    planning_radius_m,
    point_along_route,
    route_arc_lengths,
)


def _box(x_min: float, y_min: float, x_max: float, y_max: float) -> Obstacle:
    return Obstacle(x_min, y_min, x_max, y_max, "shelf")


def _walls(width_x: float, depth_y: float) -> list[Obstacle]:
    hx, hy = width_x / 2.0, depth_y / 2.0
    t = 0.15
    return [
        Obstacle(-hx - t, hy, hx + t, hy + t, "wall"),
        Obstacle(-hx - t, -hy - t, hx + t, -hy, "wall"),
        Obstacle(hx, -hy - t, hx + t, hy + t, "wall"),
        Obstacle(-hx - t, -hy - t, -hx, hy + t, "wall"),
    ]


class TestAabbDistance:
    def test_zero_inside(self):
        assert aabb_distance_to(_box(-1, -1, 1, 1), 0.0, 0.0) == 0.0

    def test_edge_distance(self):
        assert aabb_distance_to(_box(-1, -1, 1, 1), 3.0, 0.0) == pytest.approx(2.0)

    def test_corner_distance(self):
        assert aabb_distance_to(_box(-1, -1, 1, 1), 2.0, 2.0) == pytest.approx(math.sqrt(2.0))


class TestPlanRoute:
    def test_open_floor_route_is_near_straight(self):
        route = plan_route(10.0, 10.0, _walls(10.0, 10.0), (-4.0, 0.0), (4.0, 0.0))
        assert route is not None
        assert route[0] == (-4.0, 0.0)
        assert route[-1] == (4.0, 0.0)
        assert route_arc_lengths(route)[-1] == pytest.approx(8.0, abs=0.5)

    def test_route_detours_around_wall_gap(self):
        # A wall across the middle with a gap at the north end forces a
        # detour through the gap.
        divider = _box(-0.2, -5.0, 0.2, 3.0)
        route = plan_route(
            10.0,
            10.0,
            _walls(10.0, 10.0) + [divider],
            (-4.0, 0.0),
            (4.0, 0.0),
        )
        assert route is not None
        assert max(y for _, y in route) > 3.0
        assert route_arc_lengths(route)[-1] > 9.0

    def test_route_respects_inflation(self):
        divider = _box(-0.2, -5.0, 0.2, 3.0)
        route = plan_route(
            10.0,
            10.0,
            _walls(10.0, 10.0) + [divider],
            (-4.0, 0.0),
            (4.0, 0.0),
        )
        assert route is not None
        for x, y in route[1:-1]:
            assert aabb_distance_to(divider, x, y) >= ROBOT_RADIUS_DEFAULT - 1e-9

    def test_unreachable_returns_none(self):
        full_divider = _box(-0.2, -5.0, 0.2, 5.0)
        route = plan_route(
            10.0,
            10.0,
            _walls(10.0, 10.0) + [full_divider],
            (-4.0, 0.0),
            (4.0, 0.0),
        )
        assert route is None

    def test_extra_box_forces_detour(self):
        clear = plan_route(10.0, 10.0, _walls(10.0, 10.0), (-4.0, 0.0), (4.0, 0.0))
        blocked = plan_route(
            10.0,
            10.0,
            _walls(10.0, 10.0),
            (-4.0, 0.0),
            (4.0, 0.0),
            extra_boxes=[_box(-1.0, -1.5, 1.0, 1.5)],
        )
        assert clear is not None and blocked is not None
        assert route_arc_lengths(blocked)[-1] > route_arc_lengths(clear)[-1]

    def test_extra_box_sealing_route_returns_none(self):
        route = plan_route(
            10.0,
            10.0,
            _walls(10.0, 10.0),
            (-4.0, 0.0),
            (4.0, 0.0),
            extra_boxes=[_box(-0.5, -5.0, 0.5, 5.0)],
        )
        assert route is None

    def test_start_near_obstacle_face_snaps_to_free(self):
        # 0.30 m from the shelf face: inside the inflated band, so the
        # start cell is blocked and must snap outward.
        shelf = _box(-1.0, -3.0, 1.0, 3.0)
        route = plan_route(
            12.0,
            12.0,
            _walls(12.0, 12.0) + [shelf],
            (-1.3, 0.0),
            (4.0, 0.0),
        )
        assert route is not None

    def test_pose_deep_inside_obstacle_returns_none(self):
        shelf = _box(-2.0, -2.0, 2.0, 2.0)
        route = plan_route(
            12.0,
            12.0,
            _walls(12.0, 12.0) + [shelf],
            (0.0, 0.0),
            (4.0, 0.0),
        )
        assert route is None

    @pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
    def test_archetype_candidates_are_mutually_reachable(self, archetype: str):
        params = WorldGenParams(archetype=archetype, aisle_width_m=1.5, num_aisles=3)
        obstacles = obstacles_for(params, include_walls=True)
        if archetype == "tight_aisle":
            from simsentry.worlds.generator import compute_tight_aisle_geometry

            geo = compute_tight_aisle_geometry(params)
        elif archetype == "mixed_flow":
            from simsentry.worlds.generator import compute_mixed_flow_geometry

            geo = compute_mixed_flow_geometry(params)
        else:
            from simsentry.worlds.generator import compute_wide_industrial_geometry

            geo = compute_wide_industrial_geometry(params)
        poses = aisle_centers_for(params)
        assert len(poses) >= 2
        start, goal = poses[0], poses[-1]
        route = plan_route(
            geo["width_x"],
            geo["depth_y"],
            obstacles,
            (start.x, start.y),
            (goal.x, goal.y),
        )
        assert route is not None

    def test_deterministic(self):
        args = (10.0, 10.0, _walls(10.0, 10.0), (-4.0, 0.0), (4.0, 3.0))
        assert plan_route(*args) == plan_route(*args)


class TestPolylineHelpers:
    def test_arc_lengths_cumulative(self):
        route = [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]
        assert route_arc_lengths(route) == [0.0, 3.0, 7.0]

    def test_min_distance_to_aabb_is_vertex_based(self):
        # Planned routes carry a vertex every grid cell, so the vertex
        # minimum tracks the true segment minimum.
        route = [(0.0, 0.0), (2.5, 0.0), (5.0, 0.0)]
        assert min_route_distance_to_aabb(route, _box(2.0, 2.0, 3.0, 3.0)) == pytest.approx(2.0)

    def test_point_along_route_interpolates(self):
        route = [(0.0, 0.0), (4.0, 0.0)]
        arcs = route_arc_lengths(route)
        assert point_along_route(route, arcs, 1.0) == (1.0, 0.0)
        assert point_along_route(route, arcs, -1.0) == (0.0, 0.0)
        assert point_along_route(route, arcs, 99.0) == (4.0, 0.0)


class TestPlanningRadius:
    def test_reference_robot_matches_the_authoring_default(self):
        """The waffle the packs are authored around resolves to the default radius."""
        waffle = _TB3_OUTLINES["turtlebot3_waffle"].bounding_radius_m()
        assert planning_radius_m(waffle) == pytest.approx(ROBOT_RADIUS_DEFAULT, abs=0.005)

    def test_a_smaller_robot_plans_at_a_smaller_radius(self):
        burger = _TB3_OUTLINES["turtlebot3_burger"].bounding_radius_m()
        waffle = _TB3_OUTLINES["turtlebot3_waffle"].bounding_radius_m()
        assert planning_radius_m(burger) < planning_radius_m(waffle)
        assert planning_radius_m(burger) == pytest.approx(burger + ROUTE_PLANNING_MARGIN_M)


class TestCostmapCircle:
    @pytest.mark.parametrize(
        ("robot_radius_m", "nearest_m"),
        [(0.22, 0.25), (0.24, 0.25), (0.28, 0.2915), (0.38, 0.3905), (0.46, 0.4610)],
    )
    def test_nearest_center_is_the_first_cell_beyond_the_inscribed_radius(
        self, robot_radius_m: float, nearest_m: float
    ) -> None:
        inscribed_m = costmap_inscribed_radius_m(robot_radius_m)
        assert robot_radius_m < inscribed_m < robot_radius_m + 0.01
        assert costmap_nearest_center_m(robot_radius_m) == pytest.approx(nearest_m, abs=0.0001)
        assert costmap_nearest_center_m(robot_radius_m) > inscribed_m

    def test_the_constants_are_the_generated_maps(self) -> None:
        assert COSTMAP_RESOLUTION_M == DEFAULT_RESOLUTION
        assert COSTMAP_MAP_MARGIN_M == _OBSTACLE_INFLATION

    @pytest.mark.parametrize(("robot_radius_m", "planning_m"), [(0.38, 0.4812), (0.28, 0.3822)])
    def test_planning_radius_adds_a_cell_diagonal_and_the_map_margin(
        self, robot_radius_m: float, planning_m: float
    ) -> None:
        assert costmap_planning_radius_m(robot_radius_m) == pytest.approx(planning_m, abs=0.0002)

    def test_envelope_radius_is_the_larger_of_body_and_costmap_circle(self) -> None:
        waffle = _TB3_OUTLINES["turtlebot3_waffle"].bounding_radius_m()
        assert envelope_planning_radius_m(waffle, None) == planning_radius_m(waffle)
        assert envelope_planning_radius_m(waffle, 0.38) == costmap_planning_radius_m(0.38)
        assert envelope_planning_radius_m(0.60, 0.38) == planning_radius_m(0.60)

    @pytest.mark.parametrize(("robot_radius_m", "planned_from_m"), [(0.38, 0.80), (0.28, 0.60)])
    def test_no_gap_the_costmap_circle_closes_is_admitted(
        self, robot_radius_m: float, planned_from_m: float
    ) -> None:
        """A wall gap narrower than the planner routes through has no route at any grid alignment."""
        radius_m = costmap_planning_radius_m(robot_radius_m)
        for step in range(20):
            offset = -0.5 + 0.005 * step
            walls = [
                _box(-3.0, -0.1, offset, 0.1),
                _box(offset + planned_from_m - 0.01, -0.1, 3.0, 0.1),
            ]
            route = plan_route(6.0, 6.0, walls, (0.0, -2.0), (0.0, 2.0), inflation_m=radius_m)
            assert route is None

    @pytest.mark.parametrize(("robot_radius_m", "admitted_from_m"), [(0.38, 1.07), (0.28, 0.87)])
    def test_a_gap_a_grid_cell_wider_than_twice_the_radius_is_admitted(
        self, robot_radius_m: float, admitted_from_m: float
    ) -> None:
        radius_m = costmap_planning_radius_m(robot_radius_m)
        assert admitted_from_m == pytest.approx(2.0 * radius_m + 0.1, abs=0.01)
        for step in range(20):
            offset = -0.5 + 0.005 * step
            walls = [_box(-3.0, -0.1, offset, 0.1), _box(offset + admitted_from_m, -0.1, 3.0, 0.1)]
            route = plan_route(6.0, 6.0, walls, (0.0, -2.0), (0.0, 2.0), inflation_m=radius_m)
            assert route is not None
