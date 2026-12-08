# SPDX-License-Identifier: MIT
"""Tests for the pre-run seed preview tool."""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

import pytest

from simsentry.scenarios.loader import (
    ActorTrigger,
    Constraints,
    DynamicActor,
    ForbiddenZone,
    GateConfig,
    GateMaxInt,
    LayoutConfig,
    PathPoint,
    Pose,
    RobotConfig,
    ScenarioSeed,
    SpeedZone,
)
from simsentry.tools.floorplan import (
    THEMES,
    LabelRequest,
    draw_aisle_dimension,
    overlap_area,
    place_labels,
    require_matplotlib,
)
from simsentry.robot_outline import RobotOutline
from simsentry.robot_profile import _TB3_OUTLINES
from simsentry.tools.visualize_seed import (
    ACTOR_SPEED_RANGE_MARKER,
    ACTOR_LEAD_UNUSED_MARKER,
    BUDGET_PACE_MPS,
    BUDGET_SHORT_MARKER,
    DARK_ARC_MARKER,
    GOAL_UNANCHORED_MARKER,
    HELD_PARKING_MARKER,
    LOCALIZATION_RANGE_M,
    REFERENCE_SCAN_PLANE_M,
    ROBOT_OUT_OF_ENVELOPE_MARKER,
    ACTOR_LANE_MARGIN_MARKER,
    ROUTE_DETOUR_MARKER,
    ROUTE_DETOUR_WARN_RATIO,
    SPEED_ZONE_OFF_ROUTE_MARKER,
    TRIGGER_AFTER_ENCOUNTER_MARKER,
    TRIGGER_OFF_ROUTE_MARKER,
    _actor_path_xy,
    _actor_timing_warning,
    _build_arg_parser,
    _envelope_route,
    _sampled_route_arcs,
    _spec_rows,
    actor_timed_path,
    budget_for,
    build_layout_geometry,
    measure_actor_speed_ranges,
    measure_actor_lane_margins,
    measure_localization,
    measure_obstacle_scan_clearances,
    measure_robot_envelope,
    measure_route_budget,
    measure_zone_route_margin,
    overall_status,
    render_preview,
    render_suite,
    robot_envelope_warnings,
    validate_seed,
    widest_planning_radius_m,
)
from simsentry.worlds.route_model import plan_route, planning_radius_m
from simsentry.worlds.generator import (
    MF_SHELF_LENGTH,
    ROBOT_RADIUS_DEFAULT,
    SHELF_DEPTH,
    WI_ISLAND_DEPTH,
    WI_ISLAND_LENGTH,
    WI_NUM_DOCK_BAYS,
    WI_NUM_ISLAND_COLS,
    compute_tight_aisle_geometry,
    params_from_seed,
)


@pytest.fixture(autouse=True)
def _matplotlib_imported() -> None:
    """Import matplotlib into the floor-plan module, as every drawing entry point does first."""
    require_matplotlib()


def _timing_findings(warnings: list, index: int = 0) -> list:
    """Return the findings about actor *index* other than its speed range."""
    return [
        w
        for w in warnings
        if f"actor {index}" in w.message and ACTOR_SPEED_RANGE_MARKER not in w.message
    ]


def _make_seed(
    *,
    archetype: str = "tight_aisle",
    aisle_width_m: float = 1.7,
    num_aisles: int = 6,
    start: Pose | None = None,
    goal: Pose | None = None,
    forbidden_zones: list[ForbiddenZone] | None = None,
    speed_zones: list[SpeedZone] | None = None,
    obstacles: list | None = None,
    dynamic: list[DynamicActor] | None = None,
    max_runtime_s: int = 180,
    seed_id: str = "wh_nav_bas_999",
    gates: GateConfig | None = None,
) -> ScenarioSeed:
    # Default tight_aisle geometry (1.7 m aisles, 6 aisles): row y-centers
    # +-11.9, +-8.4, +-4.2, 0.0; aisle centers +-2.1, +-6.3, +-10.5;
    # segments at x -9.4, 0, 9.4; free cross-aisle columns around x +-4.7.
    return ScenarioSeed(
        id=seed_id,
        pack="warehouse_nav_v1",
        seed=100000999,
        layout=LayoutConfig(
            archetype=archetype,
            aisle_width_m=aisle_width_m,
            shelf_height_m=5.0,
            num_aisles=num_aisles,
            forbidden_zones=forbidden_zones,
            speed_zones=speed_zones,
            obstacles=obstacles,
        ),
        actors_robot=RobotConfig(
            start=start or Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=goal or Pose(x=4.0, y=2.1, yaw=0.0),
        ),
        actors_dynamic=dynamic or [],
        constraints=Constraints(max_runtime_s=max_runtime_s),
        gates=gates or GateConfig(collisions=GateMaxInt(max=0), goal_reached=True),
        tags=["test"],
    )


class TestBuildLayoutGeometry:
    def test_tight_aisle_shelf_count_and_size(self) -> None:
        """num_rows * num_segments shelves, sized per the row composition."""
        seed = _make_seed(archetype="tight_aisle", num_aisles=6)
        layout_geo = compute_tight_aisle_geometry(params_from_seed(seed))
        geo = build_layout_geometry(seed)

        shelves = [o for o in geo.obstacles if o.kind == "shelf"]
        expected_count = layout_geo["num_rows"] * layout_geo["num_segments"]
        assert len(shelves) == expected_count
        for o in shelves:
            assert o.x_max - o.x_min == pytest.approx(layout_geo["segment_length"])
        depths = sorted(round(o.y_max - o.y_min, 4) for o in shelves)
        expected_depths = sorted(
            round(d, 4) for d in layout_geo["row_depths"] for _ in range(layout_geo["num_segments"])
        )
        assert depths == pytest.approx(expected_depths)
        xs = sorted({(o.x_min + o.x_max) / 2.0 for o in shelves})
        assert xs == pytest.approx(sorted(layout_geo["segment_x_centers"]))

    def test_mixed_flow_two_banks(self) -> None:
        """2 banks × (num_aisles+1) rows × 4 segments."""
        seed = _make_seed(archetype="mixed_flow", num_aisles=3, aisle_width_m=2.7)
        geo = build_layout_geometry(seed)

        shelves = [o for o in geo.obstacles if o.kind == "shelf"]
        expected = 2 * (3 + 1) * 4
        assert len(shelves) == expected
        for o in shelves:
            assert o.x_max - o.x_min == pytest.approx(MF_SHELF_LENGTH)
        depths = {round(o.y_max - o.y_min, 4) for o in shelves}
        assert depths == {SHELF_DEPTH, round(2 * SHELF_DEPTH + 0.3, 4)}

    def test_wall_aabbs_present_per_archetype(self) -> None:
        """Every archetype's obstacle list includes four wall AABBs."""
        for archetype in ("tight_aisle", "mixed_flow", "wide_industrial"):
            seed = _make_seed(archetype=archetype, num_aisles=3, aisle_width_m=1.7)
            geo = build_layout_geometry(seed)
            walls = [o for o in geo.obstacles if o.kind == "wall"]
            assert len(walls) == 4, f"{archetype} should have 4 wall AABBs"

    def test_mixed_flow_populates_staging_aabb(self) -> None:
        """Mixed-flow layouts have a staging rectangle. The other archetypes do not."""
        mf = build_layout_geometry(
            _make_seed(archetype="mixed_flow", num_aisles=3, aisle_width_m=2.7)
        )
        assert mf.staging_aabb is not None
        sx_min, sy_min, sx_max, sy_max = mf.staging_aabb
        assert sx_min == pytest.approx(-mf.width_x / 2.0)
        assert sx_max == pytest.approx(mf.width_x / 2.0)
        assert sy_max > sy_min
        # The staging plane reaches the north wall, not just the nominal depth.
        assert sy_max == pytest.approx(mf.depth_y / 2.0)

        ta = build_layout_geometry(_make_seed(archetype="tight_aisle"))
        wi = build_layout_geometry(
            _make_seed(archetype="wide_industrial", num_aisles=2, aisle_width_m=2.5)
        )
        assert ta.staging_aabb is None
        assert wi.staging_aabb is None

    def test_wide_industrial_islands_plus_dividers(self) -> None:
        """num_island_rows × num_island_cols islands + (num_dock_bays - 1) dividers."""
        seed = _make_seed(archetype="wide_industrial", num_aisles=2, aisle_width_m=2.5)
        geo = build_layout_geometry(seed)

        islands = [o for o in geo.obstacles if o.kind == "island"]
        dividers = [o for o in geo.obstacles if o.kind == "divider"]
        assert len(islands) == (2 + 1) * WI_NUM_ISLAND_COLS
        assert len(dividers) == WI_NUM_DOCK_BAYS - 1
        for o in islands:
            assert o.x_max - o.x_min == pytest.approx(WI_ISLAND_LENGTH)
            assert o.y_max - o.y_min == pytest.approx(WI_ISLAND_DEPTH)


class TestValidateSeed:
    def test_start_inside_shelf_fails(self) -> None:
        """Default tight_aisle: shelf at (x=-8, y=0). A start pose there must FAIL."""
        seed = _make_seed(start=Pose(x=-8.0, y=0.0, yaw=0.0))
        warnings = validate_seed(seed)
        assert any(
            w.severity == "FAIL"
            and "start pose" in w.message
            and "inside a shelf AABB" in w.message
            for w in warnings
        )

    def test_goal_inside_island_fails_wide_industrial(self) -> None:
        """Goal pose inside a wide_industrial island triggers FAIL."""
        seed = _make_seed(
            archetype="wide_industrial",
            num_aisles=2,
            aisle_width_m=2.0,
            start=Pose(x=0.0, y=-10.0, yaw=0.0),
        )
        geo = build_layout_geometry(seed)
        island = next(o for o in geo.obstacles if o.kind == "island")
        island_cx = (island.x_min + island.x_max) / 2.0
        island_cy = (island.y_min + island.y_max) / 2.0
        seed2 = _make_seed(
            archetype="wide_industrial",
            num_aisles=2,
            aisle_width_m=2.0,
            start=Pose(x=0.0, y=-10.0, yaw=0.0),
            goal=Pose(x=island_cx, y=island_cy, yaw=0.0),
        )
        warnings = validate_seed(seed2)
        assert any(
            w.severity == "FAIL"
            and "goal pose" in w.message
            and "inside an island AABB" in w.message
            for w in warnings
        )

    def test_aisle_center_passes(self) -> None:
        """Aisle-center poses produce zero warnings in the default tight_aisle."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert warnings == []
        assert overall_status(warnings) == "OK"

    def test_actor_start_inside_shelf_fails(self) -> None:
        """Actor start pose overlapping a shelf AABB is a FAIL."""
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.0,
            start=Pose(x=-8.0, y=0.0, yaw=-1.5708),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        hit = [
            w
            for w in warnings
            if "actor 0" in w.message and "start footprint" in w.message and "overlaps" in w.message
        ]
        assert len(hit) == 1
        assert hit[0].severity == "FAIL"

    def test_actor_trajectory_crosses_shelf_fails(self) -> None:
        """Traverse actor whose segment cuts through a shelf row is a FAIL."""
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=4.2,
            start=Pose(x=-7.0, y=-2.1, yaw=1.5708),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        hit = [
            w
            for w in warnings
            if "actor 0" in w.message
            and "trajectory passes through" in w.message
            and "shelf" in w.message
        ]
        assert len(hit) == 1
        assert hit[0].severity == "FAIL"

    def test_actor_trajectory_crosses_wall_fails(self) -> None:
        """Traverse actor whose segment cuts through the east wall is a FAIL."""
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=3.0,
            start=Pose(x=14.1, y=2.1, yaw=0.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        hit = [
            w
            for w in warnings
            if "actor 0" in w.message
            and "trajectory passes through" in w.message
            and "wall" in w.message
        ]
        assert len(hit) == 1
        assert hit[0].severity == "FAIL"

    def test_actor_pause_pose_inside_shelf_fails(self) -> None:
        """traverse_with_pause whose pause pose lands inside a shelf is a FAIL."""
        actor = DynamicActor(
            type="human",
            behavior="traverse_with_pause",
            speed_mps=1.0,
            enter_m=2.1,
            exit_m=2.1,
            hold_s=1.0,
            start=Pose(x=-7.0, y=-2.1, yaw=1.5708),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        hit = [
            w
            for w in warnings
            if "actor 0" in w.message and "pause footprint" in w.message and "shelf" in w.message
        ]
        assert len(hit) == 1
        assert hit[0].severity == "FAIL"

    def test_stationary_actor_in_aisle_produces_no_warnings(self) -> None:
        """A stationary actor placed cleanly in an aisle emits no actor warnings."""
        actor = DynamicActor(
            type="human",
            behavior="stationary",
            start=Pose(x=-7.0, y=2.1, yaw=0.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert not any("actor 0" in w.message for w in warnings)

    def test_clean_traverse_actor_produces_no_warnings(self) -> None:
        """A traverse actor whose start/end/path are all clear emits no warnings."""
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.0,
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert not any("actor 0" in w.message for w in warnings)

    def test_forbidden_zone_fully_contains_start_fails(self) -> None:
        zones = [ForbiddenZone(x_min=-5.0, x_max=-3.0, y_min=1.0, y_max=3.0, label="charging_bay")]
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
            forbidden_zones=zones,
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "FAIL" and "fully contains" in w.message and "start" in w.message
            for w in warnings
        )

    def test_start_clearance_below_robot_radius_fails(self) -> None:
        """Start 0.20m from a shelf face → clearance < robot radius."""
        seed = _make_seed(start=Pose(x=-8.0, y=1.45, yaw=0.0))
        warnings = validate_seed(seed)
        assert any(w.severity == "FAIL" and "clearance at start" in w.message for w in warnings)

    def test_goal_clearance_below_robot_radius_fails(self) -> None:
        """Goal 0.20m from a shelf face → clearance < robot radius → FAIL.

        Mirrors the start-clearance check. Without this FAIL, a goal
        physically unreachable by a 0.28m-radius robot would only WARN
        (or silently pass if outside the near-shelf margin).
        """
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=-8.0, y=1.45, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(w.severity == "FAIL" and "clearance at goal" in w.message for w in warnings)
        # Clearance FAIL should fire without the near-shelf WARN also firing
        # (they're mutually exclusive speed_ranges).
        assert not any(
            w.severity == "WARN"
            and "goal pose is" in w.message
            and "from the nearest obstacle face" in w.message
            for w in warnings
        )

    def test_goal_near_shelf_face_warns(self) -> None:
        """Goal 0.35m from a shelf face is within the 0.20m margin past robot radius."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=-8.0, y=1.6, yaw=0.0),
        )
        warnings = validate_seed(seed)
        near = [w for w in warnings if w.severity == "WARN" and "goal pose is" in w.message]
        assert len(near) == 1

    def test_start_clearance_names_the_default_radius_without_a_robot(self) -> None:
        seed = _make_seed(start=Pose(x=-8.0, y=1.45, yaw=0.0))

        warnings = validate_seed(seed)

        assert any(
            w.severity == "FAIL"
            and w.message
            == "clearance at start (0.20 m) is below the default robot radius (0.28 m)"
            for w in warnings
        )

    def test_a_smaller_robot_is_checked_against_its_own_radius(self) -> None:
        """A start 0.20 m from a shelf face fits the burger and not the waffle."""
        seed = _make_seed(start=Pose(x=-8.0, y=1.45, yaw=0.0))

        waffle = validate_seed(seed, outline=_TB3_OUTLINES["turtlebot3_waffle"])
        burger = validate_seed(seed, outline=_TB3_OUTLINES["turtlebot3_burger"])

        assert any(
            w.severity == "FAIL"
            and w.message
            == "clearance at start (0.20 m) is below the robot's planning radius (0.28 m)"
            for w in waffle
        )
        assert not any("clearance at start" in w.message for w in burger)

    def test_a_larger_robot_is_checked_against_the_default_radius(self) -> None:
        """A goal 0.40 m from a shelf face passes a robot whose own radius is wider."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=-8.0, y=1.65, yaw=0.0),
        )
        wide = _rect_outline(0.9, 0.6)
        assert planning_radius_m(wide.bounding_radius_m()) > 0.40

        warnings = validate_seed(seed, outline=wide)

        assert not any(w.severity == "FAIL" for w in warnings)

    def test_pose_just_past_east_wall_fails_wall_aabb(self) -> None:
        """A goal with x = width_x/2 + 0.05 lands inside the east wall AABB."""
        seed_probe = _make_seed()
        geo = build_layout_geometry(seed_probe)
        past_east_x = geo.width_x / 2.0 + 0.05
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=past_east_x, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "FAIL" and "goal pose" in w.message and "inside a wall" in w.message
            for w in warnings
        )

    def test_perimeter_skirting_warns(self) -> None:
        """Both start and goal within 1 m of the same wall → perimeter-skirting WARN."""
        seed_probe = _make_seed()
        geo = build_layout_geometry(seed_probe)
        hy = geo.depth_y / 2.0
        seed = _make_seed(
            start=Pose(x=-4.0, y=hy - 0.6, yaw=0.0),
            goal=Pose(x=4.0, y=hy - 0.6, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "skirts the perimeter" in w.message and "north" in w.message
            for w in warnings
        )

    def test_center_path_does_not_skirt_perimeter(self) -> None:
        """Aisle-center poses are not flagged as perimeter-skirting."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert not any("skirts the perimeter" in w.message for w in warnings)

    def test_start_goal_under_2m_warns(self) -> None:
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=-3.0, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "distance" in w.message and "below" in w.message
            for w in warnings
        )

    def test_start_goal_exceeds_diagonal_fails(self) -> None:
        seed = _make_seed(
            start=Pose(x=-100.0, y=2.1, yaw=0.0),
            goal=Pose(x=100.0, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "FAIL" and "exceeds warehouse diagonal" in w.message for w in warnings
        )


def _write_seed_yaml(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


_YAML_BAS_001 = """\
id: wh_nav_bas_001
pack: warehouse_nav_v1
seed: 100000001
layout:
  archetype: tight_aisle
  aisle_width_m: 1.7
  shelf_height_m: 2.0
  num_aisles: 6
actors:
  robot:
    start: {x: -4.0, y: 2.1, yaw: 0.0}
    goal:  {x: 4.0, y: 2.1, yaw: 0.0}
constraints:
  max_runtime_s: 180
gates:
  goal_reached: true
tags: [basic]
"""

_YAML_BAS_002 = """\
id: wh_nav_bas_002
pack: warehouse_nav_v1
seed: 100000002
layout:
  archetype: mixed_flow
  aisle_width_m: 2.7
  shelf_height_m: 2.0
  num_aisles: 3
actors:
  robot:
    start: {x: -10.0, y: -8.0, yaw: 0.0}
    goal:  {x: 10.0, y: 8.0, yaw: 0.0}
constraints:
  max_runtime_s: 180
gates:
  goal_reached: true
tags: [basic]
"""


class TestRouteLivenessHeuristics:
    """Actor timing and forbidden-zone liveness against the plausible route.

    The default seed is an 8 m run along the aisle at y=2.1.
    """

    def test_off_route_zone_warns(self) -> None:
        zones = [ForbiddenZone(x_min=-2.0, x_max=0.0, y_min=7.0, y_max=8.0, label="far_corner")]
        seed = _make_seed(forbidden_zones=zones)
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "off the plausible route" in w.message for w in warnings
        )

    def test_on_route_zone_with_detour_is_clean(self) -> None:
        """A zone straddling the aisle mid-route keeps the gate live, so no warning."""
        zones = [ForbiddenZone(x_min=-0.75, x_max=0.75, y_min=1.6, y_max=2.6, label="keep_out")]
        seed = _make_seed(forbidden_zones=zones)
        warnings = validate_seed(seed)
        assert not any("forbidden zone" in w.message for w in warnings)

    def test_route_severing_zone_warns(self) -> None:
        geo = build_layout_geometry(_make_seed())
        hy = geo.depth_y / 2.0
        zones = [ForbiddenZone(x_min=-0.5, x_max=0.5, y_min=-hy, y_max=hy, label="full_block")]
        seed = _make_seed(forbidden_zones=zones)
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "blocks every plausible route" in w.message for w in warnings
        )

    def test_off_route_speed_zone_warns(self) -> None:
        """A speed zone the route never enters is dead.

        The filter never engages and its gate can never fire.
        """
        zones = [
            SpeedZone(
                x_min=-2.0,
                x_max=0.0,
                y_min=7.0,
                y_max=8.0,
                zone_class="blind_corner",
                max_speed_mps=0.3,
                label="far corner",
            )
        ]
        seed = _make_seed(
            speed_zones=zones,
            gates=GateConfig(
                collisions=GateMaxInt(max=0),
                goal_reached=True,
                speed_zone_violation=GateMaxInt(max=0),
            ),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN"
            and SPEED_ZONE_OFF_ROUTE_MARKER in w.message
            and "speed zone 0 (blind_corner, far corner)" in w.message
            for w in warnings
        )

    def test_a_speed_zone_only_the_keepout_detour_crosses_is_clean(self) -> None:
        """The keepout filter makes the robot drive the detour, so a zone on it is live."""
        keep_out = ForbiddenZone(x_min=-0.75, x_max=0.75, y_min=1.6, y_max=2.6, label="keep_out")
        geo = build_layout_geometry(_make_seed())
        detour = plan_route(
            geo.width_x, geo.depth_y, geo.obstacles, (-4.0, 2.1), (4.0, 2.1), extra_boxes=[keep_out]
        )
        x, y = max(detour, key=lambda point: abs(point[1] - 2.1))
        crossing = SpeedZone(
            x_min=x - 0.3,
            x_max=x + 0.3,
            y_min=y - 0.3,
            y_max=y + 0.3,
            zone_class="pedestrian_crossing",
            max_speed_mps=0.3,
        )
        gates = GateConfig(
            collisions=GateMaxInt(max=0), goal_reached=True, speed_zone_violation=GateMaxInt(max=0)
        )

        def off_route(forbidden_zones: list[ForbiddenZone] | None) -> list[str]:
            seed = _make_seed(forbidden_zones=forbidden_zones, speed_zones=[crossing], gates=gates)
            return [
                w.message for w in validate_seed(seed) if SPEED_ZONE_OFF_ROUTE_MARKER in w.message
            ]

        assert off_route(None)
        assert off_route([keep_out]) == []

    def test_a_speed_zone_the_keepout_detour_avoids_is_off_route(self) -> None:
        """A zone only the direct route crosses never slows a robot the keepout diverts."""
        keep_out = ForbiddenZone(x_min=-0.75, x_max=0.75, y_min=1.6, y_max=2.6, label="keep_out")
        crossing = SpeedZone(
            x_min=-0.3,
            x_max=0.3,
            y_min=1.9,
            y_max=2.3,
            zone_class="pedestrian_crossing",
            max_speed_mps=0.3,
        )
        gates = GateConfig(
            collisions=GateMaxInt(max=0), goal_reached=True, speed_zone_violation=GateMaxInt(max=0)
        )

        def off_route(forbidden_zones: list[ForbiddenZone] | None) -> list[str]:
            seed = _make_seed(forbidden_zones=forbidden_zones, speed_zones=[crossing], gates=gates)
            return [
                w.message for w in validate_seed(seed) if SPEED_ZONE_OFF_ROUTE_MARKER in w.message
            ]

        assert off_route(None) == []
        assert off_route([keep_out]) == [
            "speed zone 0 (pedestrian_crossing) core misses the plausible route: the speed "
            "filter never engages and a speed_zone_violation gate can never fire"
        ]

    def test_on_route_speed_zone_is_clean(self) -> None:
        """A zone straddling the aisle mid-route keeps its gate live, so no warning."""
        zones = [
            SpeedZone(
                x_min=-0.75,
                x_max=0.75,
                y_min=1.6,
                y_max=2.6,
                zone_class="pedestrian_crossing",
                max_speed_mps=0.3,
            )
        ]
        seed = _make_seed(
            speed_zones=zones,
            gates=GateConfig(
                collisions=GateMaxInt(max=0),
                goal_reached=True,
                speed_zone_violation=GateMaxInt(max=0),
            ),
        )
        warnings = validate_seed(seed)
        assert not any("speed zone" in w.message for w in warnings)

    def test_speed_zone_containing_the_goal_is_legal(self) -> None:
        """A dock-style zone around the goal is entered by every route and
        raises no finding of its own."""
        zones = [
            SpeedZone(
                x_min=3.0,
                x_max=5.0,
                y_min=1.6,
                y_max=2.6,
                zone_class="dock",
                max_speed_mps=0.3,
            )
        ]
        seed = _make_seed(
            speed_zones=zones,
            gates=GateConfig(
                collisions=GateMaxInt(max=0),
                goal_reached=True,
                speed_zone_violation=GateMaxInt(max=0),
            ),
        )
        warnings = validate_seed(seed)
        assert not any("speed zone" in w.message for w in warnings)

    def test_mistimed_crossing_actor_warns(self) -> None:
        """Flag a crossing that starts after every plausible robot has passed.

        The encounter is at arc 7.5 m, the latest plausible arrival is about
        55 s, and the crossing is at about 81 s.
        """
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.8,
            delay_s=80.0,
            start=Pose(x=3.5, y=4.2, yaw=-math.pi / 2.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "cannot coincide with any plausible robot" in w.message
            for w in warnings
        )

    def test_well_timed_crossing_actor_is_clean(self) -> None:
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.8,
            delay_s=5.0,
            start=Pose(x=3.5, y=4.2, yaw=-math.pi / 2.0),
        )
        seed = _make_seed(dynamic=[actor])
        assert _timing_findings(validate_seed(seed)) == []

    def test_actor_far_from_route_is_skipped(self) -> None:
        """An actor whose path never nears the route has no encounter point.

        The timing check stays silent, because an actor that would never be
        met is not its concern.
        """
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.0,
            delay_s=170.0,
            start=Pose(x=-7.0, y=6.3, yaw=0.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert not any("actor 0" in w.message for w in warnings)

    def test_early_parked_blocker_on_route_is_clean(self) -> None:
        """A traverse that ends parked on the route blocks it from then on.

        A robot arriving after the park time still meets it: the earliest
        plausible arrival at arc 20 m is about 5 s, the actor parks at about
        1.4 s. No warning.
        """
        route = [(-4.0 + 0.25 * i, 2.1) for i in range(81)]
        route_samples = _sampled_route_arcs(route)
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=1.4,
            delay_s=0.0,
            start=Pose(x=16.0, y=3.5, yaw=-math.pi / 2.0),
        )
        assert _actor_timing_warning(0, actor, route_samples) is None

    def test_blocker_parked_after_every_plausible_arrival_warns(self) -> None:
        """Parking on the route does not revive an encounter that is too late.

        The actor parks at about 81 s, after the latest plausible arrival
        there of about 58 s, so the warning stays.
        """
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=1.4,
            delay_s=80.0,
            start=Pose(x=3.5, y=3.5, yaw=-math.pi / 2.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "cannot coincide with any plausible robot" in w.message
            for w in warnings
        )

    def test_mistimed_pause_actor_warns(self) -> None:
        """traverse_with_pause timing counts delay + enter + hold."""
        actor = DynamicActor(
            type="human",
            behavior="traverse_with_pause",
            speed_mps=1.0,
            enter_m=1.0,
            exit_m=1.8,
            hold_s=100.0,
            delay_s=60.0,
            start=Pose(x=3.5, y=3.1, yaw=-math.pi / 2.0),
        )
        seed = _make_seed(dynamic=[actor])
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "cannot coincide with any plausible robot" in w.message
            for w in warnings
        )


class TestLocalizationHeuristics:
    """Goal anchoring and route dark arcs against the generated map."""

    def test_default_seed_is_lit(self) -> None:
        """The default aisle run stays in scan range of mapped faces throughout."""
        seed = _make_seed()
        measure = measure_localization(seed, build_layout_geometry(seed))
        assert measure.goal_anchor_m <= LOCALIZATION_RANGE_M
        assert measure.dark_arc_m == 0.0
        warnings = validate_seed(seed)
        assert not any(GOAL_UNANCHORED_MARKER in w.message for w in warnings)
        assert not any(DARK_ARC_MARKER in w.message for w in warnings)

    def test_unanchored_goal_warns(self) -> None:
        """A goal in the open dock strip, beyond scan range of any mapped face."""
        seed = _make_seed(
            archetype="wide_industrial",
            num_aisles=2,
            aisle_width_m=3.6,
            start=Pose(x=-17.0, y=9.0, yaw=0.0),
            goal=Pose(x=0.0, y=8.0, yaw=0.0),
        )
        measure = measure_localization(seed, build_layout_geometry(seed))
        assert measure.goal_anchor_m > LOCALIZATION_RANGE_M
        warnings = validate_seed(seed)
        assert any(w.severity == "WARN" and GOAL_UNANCHORED_MARKER in w.message for w in warnings)
        assert overall_status(warnings) == "WARN"

    def test_dark_route_arc_warns(self) -> None:
        """A route crossing the open strip with an anchored goal: dark arc only."""
        seed = _make_seed(
            archetype="wide_industrial",
            num_aisles=2,
            aisle_width_m=3.6,
            start=Pose(x=-17.0, y=9.0, yaw=0.0),
            goal=Pose(x=17.0, y=9.0, yaw=0.0),
        )
        measure = measure_localization(seed, build_layout_geometry(seed))
        assert measure.goal_anchor_m <= LOCALIZATION_RANGE_M
        assert measure.dark_arc_m is not None and measure.dark_arc_m > 4.5
        warnings = validate_seed(seed)
        assert any(w.severity == "WARN" and DARK_ARC_MARKER in w.message for w in warnings)
        assert not any(GOAL_UNANCHORED_MARKER in w.message for w in warnings)

    def test_zone_severing_every_route_reports_missing_detour(self) -> None:
        """With no zone-avoiding route the dark arc cannot be measured, which is itself a finding."""
        geo = build_layout_geometry(_make_seed())
        hy = geo.depth_y / 2.0
        zones = [ForbiddenZone(x_min=-0.5, x_max=0.5, y_min=-hy, y_max=hy, label="full_block")]
        seed = _make_seed(forbidden_zones=zones)
        measure = measure_localization(seed, build_layout_geometry(seed))
        assert measure.dark_arc_m is None
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN" and "avoiding every forbidden zone" in w.message for w in warnings
        )


class TestGeometryMeasures:
    """Obstacle scan-plane clearances and zone route margins."""

    def _obstacles(self):
        from simsentry.scenarios.loader import StaticObstacle

        return [
            StaticObstacle(
                shape="box",
                x=0.0,
                y=2.1,
                yaw=1.5708,
                size_x=1.2,
                size_y=0.8,
                size_z=1.2,
                label="loaded_pallet",
            ),
            StaticObstacle(
                shape="cylinder", x=2.0, y=1.6, radius=0.035, height=0.4, label="standing_leg"
            ),
        ]

    def test_obstacle_clearances_in_seed_order(self) -> None:
        seed = _make_seed(obstacles=self._obstacles())
        clearances = measure_obstacle_scan_clearances(seed)
        assert [c.label for c in clearances] == ["loaded_pallet", "standing_leg"]
        assert clearances[0].clearance_m == pytest.approx(1.2 - REFERENCE_SCAN_PLANE_M)
        assert clearances[1].clearance_m == pytest.approx(0.4 - REFERENCE_SCAN_PLANE_M)

    def test_no_obstacles_measures_empty(self) -> None:
        assert measure_obstacle_scan_clearances(_make_seed()) == []

    def test_scan_plane_grazing_obstacle_measures_near_zero(self) -> None:
        """A bare EUR pallet tops out within millimeters of the scan plane."""
        from simsentry.scenarios.loader import StaticObstacle

        pallet = StaticObstacle(
            shape="box", x=0.0, y=2.1, yaw=0.0, size_x=1.2, size_y=0.8, size_z=0.144, label="pallet"
        )
        clearance = measure_obstacle_scan_clearances(_make_seed(obstacles=[pallet]))[0]
        assert clearance.clearance_m == pytest.approx(0.144 - REFERENCE_SCAN_PLANE_M)
        assert clearance.clearance_m < 0.05

    def test_zone_route_margin_measures_route_and_goal(self) -> None:
        """A zone juts into the aisle, so the route bends past it and the goal stays clear."""
        zones = [ForbiddenZone(x_min=-1.0, x_max=1.0, y_min=1.25, y_max=1.7, label="keep_out")]
        seed = _make_seed(forbidden_zones=zones)
        margin = measure_zone_route_margin(seed, build_layout_geometry(seed))
        assert margin is not None
        assert 0.0 <= margin.route_margin_m < 1.0
        assert margin.goal_margin_m == pytest.approx(math.hypot(3.0, 0.4))

    def test_zone_route_margin_none_without_zones(self) -> None:
        seed = _make_seed()
        assert measure_zone_route_margin(seed, build_layout_geometry(seed)) is None

    def test_zone_route_margin_none_when_zone_severs(self) -> None:
        geo = build_layout_geometry(_make_seed())
        hy = geo.depth_y / 2.0
        zones = [ForbiddenZone(x_min=-0.5, x_max=0.5, y_min=-hy, y_max=hy, label="full_block")]
        seed = _make_seed(forbidden_zones=zones)
        assert measure_zone_route_margin(seed, build_layout_geometry(seed)) is None


class TestRouteBudget:
    """Measuring the route a seed's runtime budget has to cover."""

    def _aisle_blocker(self):
        from simsentry.scenarios.loader import StaticObstacle

        # Spans the 1.7 m aisle at its mid-segment, leaving gaps too narrow
        # for the coarse grid to route through.
        return StaticObstacle(
            shape="box",
            x=0.0,
            y=2.1,
            yaw=0.0,
            size_x=0.8,
            size_y=1.6,
            size_z=1.2,
            label="loaded_pallet",
        )

    def test_open_route_prices_its_own_length(self) -> None:
        seed = _make_seed()
        priced = measure_route_budget(seed, build_layout_geometry(seed))
        assert priced is not None
        assert priced.discovery_leg_m == 0.0
        assert priced.hold_s == 0.0
        assert priced.priced_s == pytest.approx(priced.route_m / BUDGET_PACE_MPS)

    def test_unmapped_blockage_prices_the_discovery_leg_twice(self) -> None:
        """The planner routes around the pallet; the robot drives into it first."""
        open_seed = _make_seed()
        blocked = _make_seed(obstacles=[self._aisle_blocker()])
        open_priced = measure_route_budget(open_seed, build_layout_geometry(open_seed))
        priced = measure_route_budget(blocked, build_layout_geometry(blocked))
        assert open_priced is not None and priced is not None

        assert priced.route_m > open_priced.route_m
        assert priced.discovery_leg_m > 0.0
        assert priced.priced_s == pytest.approx(
            (priced.route_m + 2.0 * priced.discovery_leg_m) / BUDGET_PACE_MPS
        )

    def test_obstacle_beside_the_route_costs_no_discovery(self) -> None:
        """A pallet the direct route already misses costs no extra distance."""
        from simsentry.scenarios.loader import StaticObstacle

        aside = StaticObstacle(
            shape="box", x=0.0, y=8.4, yaw=0.0, size_x=0.8, size_y=0.6, size_z=1.2, label="pallet"
        )
        seed = _make_seed(obstacles=[aside])
        priced = measure_route_budget(seed, build_layout_geometry(seed))
        assert priced is not None
        assert priced.discovery_leg_m == 0.0

    def test_actor_hold_is_priced_on_top_of_the_route(self) -> None:
        held = DynamicActor(
            type="robot",
            behavior="traverse_with_pause",
            speed_mps=0.5,
            enter_m=2.0,
            exit_m=1.0,
            hold_s=45.0,
            delay_s=10.0,
            start=Pose(x=3.5, y=2.1, yaw=3.1416),
        )
        seed = _make_seed(dynamic=[held])
        priced = measure_route_budget(seed, build_layout_geometry(seed))
        assert priced is not None
        assert priced.hold_s == 45.0
        assert priced.priced_s == pytest.approx(priced.route_m / BUDGET_PACE_MPS + 45.0)

    def test_no_route_prices_nothing(self) -> None:
        geo = build_layout_geometry(_make_seed())
        hy = geo.depth_y / 2.0
        zones = [ForbiddenZone(x_min=-0.5, x_max=0.5, y_min=-hy, y_max=hy, label="full_block")]
        seed = _make_seed(forbidden_zones=zones)
        assert measure_route_budget(seed, build_layout_geometry(seed)) is None

    def test_budget_for_rounds_up_to_whole_minutes(self) -> None:
        assert budget_for(474.8) == 480
        assert budget_for(480.0) == 480
        assert budget_for(480.1) == 540

    def test_budget_for_holds_the_floor(self) -> None:
        assert budget_for(12.0) == 240

    def test_short_budget_warns_with_the_covering_value(self) -> None:
        seed = _make_seed(obstacles=[self._aisle_blocker()], max_runtime_s=180)
        priced = measure_route_budget(seed, build_layout_geometry(seed))
        assert priced is not None and priced.priced_s > 180

        warnings = validate_seed(seed)
        hits = [w for w in warnings if BUDGET_SHORT_MARKER in w.message]
        assert len(hits) == 1
        assert hits[0].severity == "WARN"
        assert f"{budget_for(priced.priced_s)} s" in hits[0].message
        assert "discovery leg driven out and back" in hits[0].message

    def test_sufficient_budget_is_silent(self) -> None:
        seed = _make_seed(obstacles=[self._aisle_blocker()], max_runtime_s=600)
        assert not any(BUDGET_SHORT_MARKER in w.message for w in validate_seed(seed))


class TestBatchMode:
    def test_batch_mode_writes_png_and_report(self, tmp_path: Path) -> None:
        suite = tmp_path / "seeds"
        suite.mkdir()
        _write_seed_yaml(suite / "a.yaml", _YAML_BAS_001)
        _write_seed_yaml(suite / "b.yaml", _YAML_BAS_002)
        out = tmp_path / "preview"

        results = render_suite(suite, out)

        assert set(results.keys()) == {"wh_nav_bas_001", "wh_nav_bas_002"}
        assert (out / "wh_nav_bas_001.png").exists()
        assert (out / "wh_nav_bas_002.png").exists()
        report = out / "preview_report.md"
        assert report.exists()
        text = report.read_text()
        assert "Total seeds: 2" in text


class TestDeterministicRendering:
    def test_render_preview_deterministic(self, tmp_path: Path) -> None:
        """Rendering the same seed twice must produce byte-identical PNGs."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        out_a = tmp_path / "a.png"
        out_b = tmp_path / "b.png"
        render_preview(seed, out_a)
        render_preview(seed, out_b)
        digest_a = hashlib.sha256(out_a.read_bytes()).hexdigest()
        digest_b = hashlib.sha256(out_b.read_bytes()).hexdigest()
        assert digest_a == digest_b

    def test_render_preview_draws_speed_zones_deterministically(self, tmp_path: Path) -> None:
        zones = [
            SpeedZone(
                x_min=-0.75,
                x_max=0.75,
                y_min=1.6,
                y_max=2.6,
                zone_class="pedestrian_crossing",
                max_speed_mps=0.3,
                approach_m=1.0,
                label="walkway",
            )
        ]
        seed = _make_seed(
            speed_zones=zones,
            gates=GateConfig(
                collisions=GateMaxInt(max=0),
                goal_reached=True,
                speed_zone_violation=GateMaxInt(max=0),
            ),
        )
        plain = _make_seed()
        out_a = tmp_path / "a.png"
        out_b = tmp_path / "b.png"
        out_plain = tmp_path / "plain.png"
        warnings = render_preview(seed, out_a)
        render_preview(seed, out_b)
        render_preview(plain, out_plain)
        assert not any("speed zone" in w.message for w in warnings)
        assert out_a.read_bytes() == out_b.read_bytes()
        assert out_a.read_bytes() != out_plain.read_bytes()


class TestStaticObstacleGeometry:
    """Seed obstacles enter the layout geometry as blocking, unmapped AABBs."""

    def _pallet_across_aisle(self):
        from simsentry.scenarios.loader import StaticObstacle

        # Rotated 90 degrees: the 1.2 m side spans the 1.7 m aisle at y=2.1.
        return StaticObstacle(
            shape="box",
            x=0.0,
            y=2.1,
            yaw=1.5708,
            size_x=1.2,
            size_y=0.8,
            size_z=0.144,
            label="pallet",
        )

    def test_obstacle_aabbs_present_with_kind(self) -> None:
        seed = _make_seed(obstacles=[self._pallet_across_aisle()])
        geo = build_layout_geometry(seed)
        unmapped = [o for o in geo.obstacles if o.kind == "obstacle"]
        assert len(unmapped) == 1
        box = unmapped[0]
        # Rotated corners: the y-extent reflects the rotated 1.2 m side.
        assert box.y_max - box.y_min == pytest.approx(1.2, abs=0.01)
        assert box.x_max - box.x_min == pytest.approx(0.8, abs=0.01)

    def test_pose_inside_obstacle_fails(self) -> None:
        seed = _make_seed(
            obstacles=[self._pallet_across_aisle()],
            goal=Pose(x=0.0, y=2.1, yaw=0.0),
        )
        warnings = validate_seed(seed)
        assert any(
            w.severity == "FAIL"
            and w.message == "robot goal pose (0.00, 2.10) is inside an obstacle AABB"
            for w in warnings
        )

    def test_blocking_obstacle_forces_detour_not_fail(self) -> None:
        """A pallet severing the aisle leaves the seed valid: a detour exists."""
        seed = _make_seed(obstacles=[self._pallet_across_aisle()])
        warnings = validate_seed(seed)
        assert not any(w.severity == "FAIL" for w in warnings)

    def test_preview_renders_with_obstacles(self, tmp_path: Path) -> None:
        seed = _make_seed(obstacles=[self._pallet_across_aisle()])
        out = tmp_path / "obstacle.png"
        render_preview(seed, out)
        assert out.exists()


class TestOverallStatus:
    def test_empty_is_ok(self) -> None:
        assert overall_status([]) == "OK"

    def test_fail_beats_warn(self) -> None:
        from simsentry.tools.visualize_seed import SeedWarning

        assert (
            overall_status(
                [
                    SeedWarning("WARN", "w"),
                    SeedWarning("FAIL", "f"),
                ]
            )
            == "FAIL"
        )


class TestMatplotlibOptional:
    def test_require_matplotlib_aborts_when_absent(self, monkeypatch) -> None:
        import simsentry.tools.floorplan as fp

        monkeypatch.setattr(fp, "plt", None)
        monkeypatch.setitem(sys.modules, "matplotlib", None)
        with pytest.raises(SystemExit, match=r"simsentry\[viz\]"):
            fp.require_matplotlib()

    def test_the_run_path_seed_checks_never_import_matplotlib(self) -> None:
        """A run's seed checks leave matplotlib unimported, so they never touch its font cache."""
        script = textwrap.dedent(
            """
            import sys
            from pathlib import Path

            import simsentry
            import simsentry.runner
            from simsentry.robot_profile import _TB3_OUTLINES
            from simsentry.scenarios.loader import load_seed
            from simsentry.tools.visualize_seed import (
                build_layout_geometry,
                measure_actor_speed_ranges,
                robot_envelope_warnings,
                validate_seed,
            )

            outline = _TB3_OUTLINES["turtlebot3_waffle"]
            seeds = Path(simsentry.__file__).parent / "scenarios" / "seeds"
            for name in ("wh_nav_bas_001.yaml", "wh_nav_bas_009.yaml"):
                seed = load_seed(seeds / name)
                validate_seed(seed, outline=outline)
                geometry = build_layout_geometry(seed)
                robot_envelope_warnings(seed, geometry, outline)
                measure_actor_speed_ranges(seed, geometry, outline)
            print("matplotlib" in sys.modules)
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        assert proc.stdout.strip() == "False"


def _crossing_actor(delay_s: float, trigger: ActorTrigger | None) -> DynamicActor:
    """Build a pedestrian who crosses the tight aisle, meeting lane y=2.1 at x=3.5."""
    return DynamicActor(
        type="human",
        behavior="traverse",
        speed_mps=1.0,
        distance_m=2.8,
        delay_s=delay_s,
        trigger=trigger,
        start=Pose(x=3.5, y=4.2, yaw=-math.pi / 2.0),
    )


class TestTriggeredActorLiveness:
    """A triggered actor is judged on its trigger-to-encounter leg."""

    def test_trigger_ahead_of_the_crossing_is_clean(self) -> None:
        # Trigger 3.5 m before the crossing: any robot in the speed_range reaches
        # the lane while the pedestrian (5 s delay, 1.6 s to the lane) is there.
        seed = _make_seed(dynamic=[_crossing_actor(5.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))])
        assert _timing_findings(validate_seed(seed)) == []

    def test_long_delay_after_the_trigger_still_warns(self) -> None:
        # 80 s after the trigger, no robot in the speed_range is still on the 3.5 m leg.
        seed = _make_seed(dynamic=[_crossing_actor(80.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))])
        matching = _timing_findings(validate_seed(seed))
        assert len(matching) == 1
        assert matching[0].severity == "WARN"
        assert "cannot coincide with any plausible robot" in matching[0].message
        assert "after its trigger" in matching[0].message

    def test_trigger_off_the_route_warns(self) -> None:
        seed = _make_seed(dynamic=[_crossing_actor(0.0, ActorTrigger(x=0.0, y=9.0, radius_m=1.0))])
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN"
            and TRIGGER_OFF_ROUTE_MARKER in w.message
            and "actor 0" in w.message
            for w in warnings
        )

    def test_trigger_at_or_past_the_encounter_warns(self) -> None:
        # The trigger area first touches the route at x=3.6, past the corridor's
        # first route contact at x≈3.0.
        seed = _make_seed(dynamic=[_crossing_actor(0.0, ActorTrigger(x=3.9, y=2.1, radius_m=0.3))])
        warnings = validate_seed(seed)
        assert any(
            w.severity == "WARN"
            and TRIGGER_AFTER_ENCOUNTER_MARKER in w.message
            and "actor 0" in w.message
            for w in warnings
        )

    def test_an_actor_walking_the_lane_toward_the_robot_is_timed_from_its_start(self) -> None:
        """Its track ends near the robot's start, but it is released where it begins, far ahead."""
        oncoming = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=0.4,
            distance_m=6.2,
            trigger=ActorTrigger(x=-1.1, y=2.1, radius_m=1.5),
            start=Pose(x=3.1, y=2.3, yaw=math.pi),
        )
        seed = _make_seed(dynamic=[oncoming])
        assert not any(TRIGGER_AFTER_ENCOUNTER_MARKER in w.message for w in validate_seed(seed))

    def test_dispatch_anchored_actor_keeps_the_full_route_check(self) -> None:
        # Without a trigger the 80 s pedestrian warns exactly as before.
        seed = _make_seed(dynamic=[_crossing_actor(80.0, None)])
        matching = _timing_findings(validate_seed(seed))
        assert len(matching) == 1
        assert "after goal dispatch" in matching[0].message

    def test_decorative_triggered_actor_stays_silent(self) -> None:
        # The actor never reaches the route, so there is nothing to judge,
        # including where the trigger sits.
        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.0,
            distance_m=2.0,
            trigger=ActorTrigger(x=0.0, y=9.0, radius_m=1.0),
            start=Pose(x=-7.0, y=6.3, yaw=0.0),
        )
        seed = _make_seed(dynamic=[actor])
        assert not any("actor 0" in w.message for w in validate_seed(seed))

    def test_render_preview_draws_a_triggered_actor(self, tmp_path: Path) -> None:
        pytest.importorskip("matplotlib")
        seed = _make_seed(dynamic=[_crossing_actor(5.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))])
        out = tmp_path / "preview.png"
        warnings = render_preview(seed, out)
        assert out.is_file()
        assert not any("trigger" in w.message for w in warnings)


class TestLabelPlacement:
    def test_labels_sharing_an_anchor_are_pushed_apart(self) -> None:
        """Captions anchored at one point end up at distinct, non-overlapping offsets."""
        fig, ax = plt.subplots()
        ax.set_xlim(-5.0, 5.0)
        ax.set_ylim(-5.0, 5.0)
        requests = [
            LabelRequest(x=0.0, y=0.0, text=f"Zone {i}", color="#FFFFFF", fontsize=8)
            for i in range(3)
        ]
        try:
            place_labels(ax, requests, [], THEMES["dark"])
            renderer = fig.canvas.get_renderer()
            boxes = [text.get_window_extent(renderer) for text in ax.texts]
            offsets = {tuple(text.get_position()) for text in ax.texts}
        finally:
            plt.close(fig)
        assert len(offsets) == len(requests)
        assert not [
            (i, j)
            for i in range(len(boxes))
            for j in range(i + 1, len(boxes))
            if overlap_area(boxes[i], boxes[j]) > 0.0
        ]

    def test_a_label_does_not_cover_a_keepout(self) -> None:
        """A mark the label does not own pushes the caption off its default offset."""
        fig, ax = plt.subplots()
        ax.set_xlim(-5.0, 5.0)
        ax.set_ylim(-5.0, 5.0)
        above = (-1.0, 0.0, 1.0, 2.0)
        request = LabelRequest(x=0.0, y=0.0, text="Zone", color="#FFFFFF", fontsize=8)
        try:
            place_labels(ax, [request], [above], THEMES["dark"])
            placed = ax.texts[0].get_position()
        finally:
            plt.close(fig)
        assert placed != (0.0, 9.0)


class TestThemesAndSpecBlock:
    def test_both_themes_render_and_differ(self, tmp_path: Path) -> None:
        """Each theme renders, and the light one is not a copy of the dark one."""
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        digests = {}
        for name in THEMES:
            out = tmp_path / f"{name}.png"
            render_preview(seed, out, name)
            digests[name] = hashlib.sha256(out.read_bytes()).hexdigest()
        assert set(digests) == set(THEMES)
        assert len(set(digests.values())) == len(THEMES)

    def test_theme_render_is_deterministic(self, tmp_path: Path) -> None:
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        render_preview(seed, tmp_path / "a.png", "light")
        render_preview(seed, tmp_path / "b.png", "light")
        assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()

    def test_theme_defaults_to_dark(self) -> None:
        assert (
            _build_arg_parser().parse_args(["--seed", "s.yaml", "--output", "o.png"]).theme
            == "dark"
        )

    def test_spec_rows_describe_the_scenario(self) -> None:
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        geometry = build_layout_geometry(seed)
        rows = dict(_spec_rows(seed, geometry, params_from_seed(seed)))
        assert rows["ARCHETYPE"] == seed.layout.archetype.replace("_", " ")
        assert rows["AISLE"].endswith(" m")
        # INTERIOR is the clear span inside the walls, and must not drift back to
        # "envelope", which the seed catalog already uses for a clearance limit.
        assert "ENVELOPE" not in rows
        assert rows["INTERIOR"] == f"{geometry.width_x:.1f} x {geometry.depth_y:.1f} m"
        assert seed.layout.surface.replace("_", " ") in rows["SURFACE"]
        assert "goal_reached" in rows["GATES"]

    def test_aisle_dimension_drawn_for_a_racked_archetype(self) -> None:
        seed = _make_seed(
            start=Pose(x=-4.0, y=2.1, yaw=0.0),
            goal=Pose(x=4.0, y=2.1, yaw=0.0),
        )
        geometry = build_layout_geometry(seed)
        width = params_from_seed(seed).aisle_width_m
        fig, ax = plt.subplots()
        try:
            draw_aisle_dimension(ax, geometry, width, THEMES["dark"])
            drawn = [text.get_text() for text in ax.texts]
        finally:
            plt.close(fig)
        assert f"{width:.2f} m" in drawn


def _rect_outline(length_m: float, width_m: float) -> RobotOutline:
    hx, hy = length_m / 2.0, width_m / 2.0
    return RobotOutline(
        footprint=[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)],
        footprint_source="config",
    )


class TestRobotEnvelope:
    def test_reference_robot_drives_the_reference_route(self) -> None:
        """The robot the packs are authored around plans the reference route itself."""
        seed = _make_seed()
        geometry = build_layout_geometry(seed)
        outline = _TB3_OUTLINES["turtlebot3_waffle"]

        envelope = measure_robot_envelope(
            seed, geometry, planning_radius_m(outline.bounding_radius_m())
        )

        assert envelope is not None
        assert envelope.route_m == pytest.approx(envelope.reference_route_m)
        assert envelope.length_ratio == pytest.approx(1.0)
        assert robot_envelope_warnings(seed, geometry, outline) == []

    def test_robot_too_wide_fails_and_names_the_widest_it_admits(self) -> None:
        """A robot with no route is told the seed's limit, not a navigation failure."""
        seed = _make_seed(
            start=Pose(x=-9.4, y=10.5, yaw=0.0),
            goal=Pose(x=9.4, y=-10.5, yaw=0.0),
        )
        geometry = build_layout_geometry(seed)
        outline = _rect_outline(1.7, 1.2)

        findings = robot_envelope_warnings(seed, geometry, outline)

        assert len(findings) == 1
        assert findings[0].severity == "FAIL"
        assert ROBOT_OUT_OF_ENVELOPE_MARKER in findings[0].message
        radius = planning_radius_m(outline.bounding_radius_m())
        envelope = measure_robot_envelope(seed, geometry, radius)
        assert envelope is not None
        assert envelope.route_m is None
        assert envelope.widest_radius_m is not None
        assert envelope.widest_radius_m < radius
        assert f"{envelope.widest_radius_m:.2f} m" in findings[0].message

    @staticmethod
    def _one_gap_seed(gap_m: float) -> ScenarioSeed:
        """A seed whose only route crosses a keepout wall through one gap in its aisle."""
        return _make_seed(
            forbidden_zones=[
                ForbiddenZone(
                    x_min=-0.1, y_min=-17.0, x_max=0.1, y_max=2.1 - gap_m / 2.0, label="south"
                ),
                ForbiddenZone(
                    x_min=-0.1, y_min=2.1 + gap_m / 2.0, x_max=0.1, y_max=17.0, label="north"
                ),
            ]
        )

    @pytest.mark.parametrize(
        ("name", "costmap_radius_m", "closed_gap_m", "open_gap_m"),
        [("turtlebot3_waffle", 0.38, 0.75, 1.10), ("turtlebot3_burger", 0.28, 0.70, 0.90)],
    )
    def test_costmap_circle_refuses_a_gap_the_tune_does_not_plan(
        self, name: str, costmap_radius_m: float, closed_gap_m: float, open_gap_m: float
    ) -> None:
        """The outline fits the gap, and the tune's costmap circle decides."""
        outline = _TB3_OUTLINES[name]
        closed = self._one_gap_seed(closed_gap_m)
        geometry = build_layout_geometry(closed)

        assert robot_envelope_warnings(closed, geometry, outline) == []
        findings = robot_envelope_warnings(closed, geometry, outline, costmap_radius_m)
        assert [w.severity for w in findings] == ["FAIL"]
        assert ROBOT_OUT_OF_ENVELOPE_MARKER in findings[0].message
        assert f"the {costmap_radius_m:.2f} m robot_radius of its Nav2 tune" in findings[0].message

        opened = self._one_gap_seed(open_gap_m)
        geometry = build_layout_geometry(opened)
        assert robot_envelope_warnings(opened, geometry, outline, costmap_radius_m) == []

    def test_a_body_wider_than_its_costmap_circle_keeps_its_own_radius(self) -> None:
        seed = _make_seed(
            start=Pose(x=-9.4, y=10.5, yaw=0.0),
            goal=Pose(x=9.4, y=-10.5, yaw=0.0),
        )
        geometry = build_layout_geometry(seed)
        outline = _rect_outline(1.7, 1.2)

        assert robot_envelope_warnings(seed, geometry, outline, 0.38) == robot_envelope_warnings(
            seed, geometry, outline
        )

    def test_detouring_robot_warns_and_names_where_it_leaves_the_route(self) -> None:
        """A route that goes around the corridor is a different scenario than authored."""
        seed = _make_seed()
        geometry = build_layout_geometry(seed)

        envelope = measure_robot_envelope(seed, geometry, 0.85)

        assert envelope is not None
        assert envelope.length_ratio is not None
        assert envelope.length_ratio > ROUTE_DETOUR_WARN_RATIO
        assert envelope.detour_xy is not None

        findings = robot_envelope_warnings(seed, geometry, _rect_outline(1.62, 1.2))
        assert [w.severity for w in findings] == ["WARN"]
        assert ROUTE_DETOUR_MARKER in findings[0].message

    def test_seed_no_robot_can_drive_is_refused_for_every_robot(self) -> None:
        seed = _make_seed(
            forbidden_zones=[
                ForbiddenZone(x_min=-30.0, y_min=-30.0, x_max=30.0, y_max=30.0, label="all")
            ]
        )
        geometry = build_layout_geometry(seed)

        envelope = measure_robot_envelope(seed, geometry, 0.3)
        assert envelope.reference_route_m is None
        assert envelope.route_m is None
        assert envelope.widest_radius_m is None
        findings = robot_envelope_warnings(seed, geometry, _rect_outline(0.3, 0.3))
        assert [w.severity for w in findings] == ["FAIL"]
        assert "no start-to-goal route at any planning radius" in findings[0].message

    def test_gap_under_the_default_radius_is_refused_and_names_what_fits(self) -> None:
        """No route at the authoring default radius does not leave a wider robot unchecked."""
        seed = self._one_gap_seed(0.40)
        geometry = build_layout_geometry(seed)
        assert _envelope_route(seed, geometry, ROBOT_RADIUS_DEFAULT) is None

        findings = robot_envelope_warnings(seed, geometry, _rect_outline(0.5, 0.4))
        assert [w.severity for w in findings] == ["FAIL"]
        assert ROBOT_OUT_OF_ENVELOPE_MARKER in findings[0].message
        envelope = measure_robot_envelope(seed, geometry, 0.36)
        assert envelope.widest_radius_m is not None
        assert 0.0 < envelope.widest_radius_m < ROBOT_RADIUS_DEFAULT
        assert _envelope_route(seed, geometry, envelope.widest_radius_m) is not None

    def test_robot_under_the_default_radius_keeps_its_own_route(self) -> None:
        seed = self._one_gap_seed(0.40)
        geometry = build_layout_geometry(seed)

        envelope = measure_robot_envelope(seed, geometry, 0.12)
        assert envelope.reference_route_m is None
        assert envelope.route_m is not None
        assert envelope.length_ratio is None
        assert robot_envelope_warnings(seed, geometry, _rect_outline(0.1, 0.1)) == []

    @pytest.mark.parametrize(
        ("name", "costmap_radius_m", "inside_m", "outside_m"),
        [("turtlebot3_waffle", 0.38, 0.45, 0.50), ("turtlebot3_burger", 0.28, 0.35, 0.40)],
    )
    @pytest.mark.parametrize("pose", ["start", "goal"])
    def test_costmap_circle_refuses_a_pose_it_does_not_clear(
        self, name: str, costmap_radius_m: float, inside_m: float, outside_m: float, pose: str
    ) -> None:
        """A start or goal beside a forbidden zone is judged at the circle's planning radius."""
        outline = _TB3_OUTLINES[name]

        def seed_with_zone_at(clearance_m: float) -> ScenarioSeed:
            base = _make_seed()
            at = base.actors_robot.start if pose == "start" else base.actors_robot.goal
            edge = at.y + clearance_m
            return _make_seed(
                forbidden_zones=[
                    ForbiddenZone(
                        x_min=at.x - 0.3, y_min=edge, x_max=at.x + 0.3, y_max=edge + 0.2, label="z"
                    )
                ]
            )

        near = seed_with_zone_at(inside_m)
        geometry = build_layout_geometry(near)
        assert robot_envelope_warnings(near, geometry, outline) == []
        findings = robot_envelope_warnings(near, geometry, outline, costmap_radius_m)
        assert [w.severity for w in findings] == ["FAIL"]
        assert f"the {pose} pose is {inside_m:.2f} m" in findings[0].message

        clear = seed_with_zone_at(outside_m)
        geometry = build_layout_geometry(clear)
        assert robot_envelope_warnings(clear, geometry, outline, costmap_radius_m) == []

    def test_widest_radius_is_the_bound_on_route_existence(self) -> None:
        """A route exists at the reported radius and not measurably past it."""
        seed = _make_seed(
            start=Pose(x=-9.4, y=10.5, yaw=0.0),
            goal=Pose(x=9.4, y=-10.5, yaw=0.0),
        )
        geometry = build_layout_geometry(seed)

        widest = widest_planning_radius_m(seed, geometry)

        assert _envelope_route(seed, geometry, widest) is not None
        assert _envelope_route(seed, geometry, widest + 0.05) is None


def _oncoming_actor(
    actor_type: str,
    y: float,
    *,
    yaw: float = math.pi,
    x: float = 6.37,
    distance_m: float = 9.0,
) -> DynamicActor:
    """Build an actor driving west down the 3.0 m aisle at lane offset *y*."""
    return DynamicActor(
        type=actor_type,
        behavior="traverse",
        speed_mps=0.3,
        distance_m=distance_m,
        start=Pose(x=x, y=y, yaw=yaw),
    )


def _lane_seed(dynamic: list[DynamicActor], *, route_y: float) -> ScenarioSeed:
    """A straight drive down the 3.0 m aisle spanning y 1.25 to 4.25."""
    return _make_seed(
        aisle_width_m=3.0,
        start=Pose(x=-3.7, y=route_y, yaw=0.0),
        goal=Pose(x=3.7, y=route_y, yaw=0.0),
        dynamic=dynamic,
    )


def _lane_warnings(seed: ScenarioSeed) -> list[str]:
    return [w.message for w in validate_seed(seed) if ACTOR_LANE_MARGIN_MARKER in w.message]


class TestActorLaneMargin:
    """An actor keeping its own lane owes the route line the room a robot needs."""

    def test_body_on_the_route_line_warns(self) -> None:
        """A 1.2 m wide track offset 0.6 m puts its face exactly on the line."""
        seed = _lane_seed([_oncoming_actor("forklift", 3.35)], route_y=2.75)

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(0.6, abs=1e-3)
        assert margin.body_margin_m == pytest.approx(0.0, abs=1e-3)
        assert len(_lane_warnings(seed)) == 1

    def test_track_against_the_far_rack_face_passes(self) -> None:
        """The same body one lane further north leaves the robot its corridor."""
        seed = _lane_seed([_oncoming_actor("forklift", 3.6)], route_y=2.1)

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(1.5, abs=1e-3)
        assert margin.body_margin_m == pytest.approx(0.9, abs=1e-3)
        assert _lane_warnings(seed) == []

    def test_required_room_is_the_authoring_robot_radius(self) -> None:
        """A body just inside the radius warns; one just outside it does not."""
        blocked = _lane_seed(
            [_oncoming_actor("forklift", 2.75 + 0.6 + ROBOT_RADIUS_DEFAULT - 0.02)],
            route_y=2.75,
        )
        clear = _lane_seed(
            [_oncoming_actor("forklift", 2.75 + 0.6 + ROBOT_RADIUS_DEFAULT + 0.02)],
            route_y=2.75,
        )

        assert len(_lane_warnings(blocked)) == 1
        assert _lane_warnings(clear) == []

    @pytest.mark.parametrize(
        ("offset", "reach", "warns"), [(0.20, 0.10, False), (0.25, 0.05, True), (0.40, 0.0, True)]
    )
    def test_a_body_over_the_line_by_the_yield_margin_passes(
        self, offset: float, reach: float, warns: bool
    ) -> None:
        """A pedestrian 0.20 m off the line reaches 0.10 m over it, which every robot on the line meets."""
        seed = _lane_seed([_oncoming_actor("human", 2.75 + offset)], route_y=2.75)

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(offset, abs=1e-3)
        assert margin.body_reach_m == pytest.approx(reach, abs=1e-3)
        assert len(_lane_warnings(seed)) == (1 if warns else 0)
        if warns:
            assert f"reaches {reach:.2f} m over the line" in _lane_warnings(seed)[0]

    def test_actor_on_the_route_line_is_left_to_the_timing_checks(self) -> None:
        """A body straddling the line blocks the lane, which is a different seed shape."""
        seed = _lane_seed([_oncoming_actor("robot", 2.75)], route_y=2.75)

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(0.0, abs=1e-3)
        assert _lane_warnings(seed) == []

    def test_crossing_actor_is_not_flagged(self) -> None:
        """A pedestrian crossing the lane reaches the line by design, and timing decides it."""
        seed = _make_seed(dynamic=[_crossing_actor(0.0, None)])

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(0.0, abs=1e-3)
        assert _lane_warnings(seed) == []

    def test_the_whole_swept_path_is_measured_not_the_start_pose(self) -> None:
        """A track angled toward the line is judged where it ends up, not where it began."""
        seed = _lane_seed(
            [_oncoming_actor("human", 3.9, yaw=-(math.pi - 0.25), distance_m=6.0)],
            route_y=2.1,
        )

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.center_offset_m == pytest.approx(0.32, abs=0.05)
        assert margin.body_margin_m == pytest.approx(0.02, abs=0.05)
        assert len(_lane_warnings(seed)) == 1

    def test_pause_and_exit_legs_are_both_swept(self) -> None:
        """A held actor's body counts over its enter, hold and exit legs alike."""
        seed = _lane_seed(
            [
                DynamicActor(
                    type="human",
                    behavior="traverse_with_pause",
                    speed_mps=0.5,
                    enter_m=2.0,
                    exit_m=2.0,
                    hold_s=5.0,
                    start=Pose(x=3.0, y=2.4, yaw=math.pi),
                )
            ],
            route_y=2.1,
        )

        (margin,) = measure_actor_lane_margins(seed, build_layout_geometry(seed))

        assert margin.body_margin_m == pytest.approx(0.0, abs=1e-3)
        assert len(_lane_warnings(seed)) == 1

    def test_stationary_actor_is_not_measured(self) -> None:
        """A parked body is static structure, which the placement checks already cover."""
        seed = _lane_seed(
            [
                DynamicActor(
                    type="forklift",
                    behavior="stationary",
                    start=Pose(x=1.0, y=3.35, yaw=math.pi),
                )
            ],
            route_y=2.75,
        )

        assert measure_actor_lane_margins(seed, build_layout_geometry(seed)) == []
        assert _lane_warnings(seed) == []

    def test_the_route_is_the_one_the_keepout_filter_makes(self) -> None:
        """A forbidden zone on the line turns the lane into a detour, which has no lane."""
        lane = _lane_seed([_oncoming_actor("forklift", 3.35)], route_y=2.75)
        seed = lane.model_copy(
            update={
                "layout": lane.layout.model_copy(
                    update={
                        "forbidden_zones": [
                            ForbiddenZone(
                                x_min=-0.5, x_max=0.5, y_min=2.45, y_max=3.05, label="keep_out"
                            )
                        ]
                    }
                )
            }
        )

        assert len(_lane_warnings(lane)) == 1
        assert measure_actor_lane_margins(seed, build_layout_geometry(seed)) is None
        assert _lane_warnings(seed) == []

    def test_a_detour_route_is_not_measured(self) -> None:
        """A drive that leaves its start-to-goal segment has no lane to measure against."""
        seed = _make_seed(
            start=Pose(x=-9.4, y=10.5, yaw=0.0),
            goal=Pose(x=9.4, y=-10.5, yaw=0.0),
            dynamic=[_crossing_actor(0.0, None)],
        )

        assert measure_actor_lane_margins(seed, build_layout_geometry(seed)) is None
        assert _lane_warnings(seed) == []

    def test_warning_names_both_distances(self) -> None:
        """The message carries the lane offset, the body margin and the radius they miss."""
        seed = _lane_seed([_oncoming_actor("forklift", 3.35)], route_y=2.75)

        (message,) = _lane_warnings(seed)

        assert "actor 0 (forklift)" in message
        assert "0.60 m" in message
        assert "0.00 m" in message
        assert f"{ROBOT_RADIUS_DEFAULT:.2f} m" in message


def _paused_crossing(lead_s: float | None = 2.0) -> DynamicActor:
    """Build a pedestrian who walks to lane y=2.1 at x=3.5, stands there 3 s, and walks on."""
    return DynamicActor(
        type="human",
        behavior="traverse_with_pause",
        speed_mps=1.0,
        enter_m=2.1,
        hold_s=3.0,
        exit_m=0.7,
        trigger=ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=lead_s),
        start=Pose(x=3.5, y=4.2, yaw=-math.pi / 2.0),
    )


class TestActorSpeedRanges:
    """Each crossing or stopping actor is measured for the robot speeds it presents its encounter at."""

    @staticmethod
    def _ranges(*actors: DynamicActor, outline: RobotOutline | None = None):
        seed = _make_seed(dynamic=list(actors))
        return measure_actor_speed_ranges(seed, build_layout_geometry(seed), outline)

    def test_an_area_crossing_presents_its_encounter_to_one_narrow_band(self) -> None:
        (speed_range,) = self._ranges(
            _crossing_actor(0.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))
        )
        assert speed_range.kind == "crossing"
        ((lo, hi),) = speed_range.speeds_mps
        assert hi - lo < 0.1
        assert speed_range.late_mps and speed_range.late_mps[0][0] > hi

    def test_a_lead_alone_leaves_a_walk_through_unmet_at_every_speed(self) -> None:
        lead = _crossing_actor(0.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=2.0))
        (speed_range,) = self._ranges(lead)
        assert speed_range.speeds_mps == ()
        assert speed_range.late_mps == ()

    def test_a_lead_with_a_pause_presents_it_at_every_plausible_speed(self) -> None:
        (speed_range,) = self._ranges(_paused_crossing())
        assert speed_range.speeds_mps == ((0.05, 2.0),)
        seed = _make_seed(dynamic=[_paused_crossing()])
        assert not any(ACTOR_SPEED_RANGE_MARKER in w.message for w in validate_seed(seed))

    def test_a_narrow_band_warns_and_names_the_late_speeds(self) -> None:
        seed = _make_seed(dynamic=[_crossing_actor(0.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))])
        (finding,) = [w for w in validate_seed(seed) if ACTOR_SPEED_RANGE_MARKER in w.message]
        assert finding.severity == "WARN"
        assert "out of the plausible 0.15-2.0 m/s" in finding.message
        assert "inside the robot's stopping distance" in finding.message

    def test_a_vehicle_held_in_the_lane_is_measured_at_rest(self) -> None:
        held = DynamicActor(
            type="robot",
            behavior="traverse_with_pause",
            speed_mps=0.5,
            enter_m=2.0,
            hold_s=30.0,
            exit_m=1.0,
            trigger=ActorTrigger(x=0.0, y=2.1, radius_m=1.5),
            start=Pose(x=6.0, y=2.1, yaw=math.pi),
        )
        (speed_range,) = self._ranges(held)
        assert speed_range.kind == "parked"
        assert any(lo <= 0.5 <= hi for lo, hi in speed_range.speeds_mps)
        assert speed_range.late_mps == ()

    def test_an_oncoming_pedestrian_is_outside_the_finding(self) -> None:
        pedestrian = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=0.5,
            distance_m=6.0,
            trigger=ActorTrigger(x=0.0, y=2.1, radius_m=1.5),
            start=Pose(x=3.0, y=2.5, yaw=math.pi),
        )
        assert self._ranges(pedestrian) == []

    def test_a_lead_on_an_oncoming_pedestrian_never_applies(self) -> None:
        pedestrian = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=0.5,
            distance_m=6.0,
            trigger=ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=2.0),
            start=Pose(x=3.0, y=2.5, yaw=math.pi),
        )
        (speed_range,) = self._ranges(pedestrian)
        assert speed_range.kind is None
        assert speed_range.lead_unused is True
        messages = [w.message for w in validate_seed(_make_seed(dynamic=[pedestrian]))]
        assert any(ACTOR_LEAD_UNUSED_MARKER in m for m in messages)
        assert not any(ACTOR_SPEED_RANGE_MARKER in m for m in messages)

    def test_a_wider_robot_meets_the_crossing_longer(self) -> None:
        crossing = _crossing_actor(0.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5))
        wide = RobotOutline(
            footprint=[(-0.43, -0.31), (0.28, -0.31), (0.28, 0.31), (-0.43, 0.31)],
            footprint_source="config",
        )
        (narrow_band,) = self._ranges(crossing, outline=_TB3_OUTLINES["turtlebot3_burger"])
        (wide_band,) = self._ranges(crossing, outline=wide)
        narrow_width = sum(hi - lo for lo, hi in narrow_band.speeds_mps)
        wide_width = sum(hi - lo for lo, hi in wide_band.speeds_mps)
        assert wide_width > narrow_width

    def test_the_timing_check_leaves_a_lead_actor_to_the_band(self) -> None:
        route = [(-4.0 + 0.25 * i, 2.1) for i in range(33)]
        late = _crossing_actor(80.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=2.0))
        assert _actor_timing_warning(0, late, _sampled_route_arcs(route)) is None


class TestLeadActorLiveness:
    """An actor with a lead that no robot speed meets is a gate-liveness finding, like a mistimed actor."""

    def test_a_lead_actor_that_never_meets_a_robot_warns_as_mistimed(self) -> None:
        late = _crossing_actor(600.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=2.0))
        messages = [w.message for w in validate_seed(_make_seed(dynamic=[late]))]
        assert any("cannot coincide with any plausible robot" in m for m in messages)
        assert not any(ACTOR_SPEED_RANGE_MARKER in m for m in messages)

    def test_a_walk_through_on_a_lead_alone_is_never_met(self) -> None:
        # It clears the lane in about a second, before the lead runs out, so no speed meets it.
        lead = _crossing_actor(0.0, ActorTrigger(x=0.0, y=2.1, radius_m=1.5, lead_s=2.0))
        messages = [w.message for w in validate_seed(_make_seed(dynamic=[lead]))]
        assert any("cannot coincide with any plausible robot" in m for m in messages)


def _held_vehicle(
    clear: list[tuple[float, float]], trigger: ActorTrigger | None = None
) -> DynamicActor:
    """Build a robot that drives west from (2.3, 2.1) toward the robot, holds, then clears."""
    return DynamicActor(
        type="robot",
        behavior="hold_and_clear",
        speed_mps=0.5,
        enter_m=1.2,
        hold_s=45.0,
        stop_lead_s=2.0,
        clear_path=[PathPoint(x=x, y=y) for x, y in clear],
        trigger=trigger or ActorTrigger(x=-1.0, y=2.1, radius_m=1.0),
        start=Pose(x=2.3, y=2.1, yaw=math.pi),
    )


class TestHeldVehicle:
    """A ``hold_and_clear`` vehicle is checked by the controller both actor drivers step."""

    _CLEAR = [(5.5, 2.1), (5.5, 4.2)]

    @staticmethod
    def _messages(actor: DynamicActor) -> list[str]:
        return [w.message for w in validate_seed(_make_seed(dynamic=[actor]))]

    def test_held_before_the_robot_at_every_plausible_speed(self) -> None:
        seed = _make_seed(dynamic=[_held_vehicle(self._CLEAR)])
        (speed_range,) = measure_actor_speed_ranges(seed, build_layout_geometry(seed))
        assert speed_range.kind == "parked"
        ((lo, hi),) = speed_range.speeds_mps
        assert lo <= 0.15 and hi == 2.0
        assert validate_seed(seed) == []

    def test_has_no_timeline_of_its_own(self) -> None:
        assert actor_timed_path(_held_vehicle(self._CLEAR)) is None

    def test_parking_on_the_goal_warns(self) -> None:
        messages = self._messages(_held_vehicle([(4.0, 2.1)]))
        assert any(HELD_PARKING_MARKER in m and "robot's route," in m for m in messages)

    def test_parking_on_the_route_around_the_hold_warns(self) -> None:
        messages = [
            m
            for m in self._messages(_held_vehicle([(4.4, 2.1), (3.7, -0.6)]))
            if HELD_PARKING_MARKER in m
        ]
        assert len(messages) == 1
        assert "route around the hold" in messages[0]

    def test_a_clear_path_through_a_rack_fails(self) -> None:
        warnings = validate_seed(_make_seed(dynamic=[_held_vehicle([(2.0, 4.2)])]))
        failures = [w for w in warnings if w.severity == "FAIL"]
        assert failures
        assert all("clear path drives its body into a shelf" in w.message for w in failures)

    def test_a_trigger_off_the_route_warns(self) -> None:
        far = ActorTrigger(x=-1.0, y=10.0, radius_m=1.0)
        messages = self._messages(_held_vehicle(self._CLEAR, trigger=far))
        assert any(TRIGGER_OFF_ROUTE_MARKER in m for m in messages)

    def test_preview_draws_the_approach_then_the_clear(self) -> None:
        seed = _make_seed(dynamic=[_held_vehicle(self._CLEAR)])
        robot = seed.actors_robot
        path = _actor_path_xy(seed.actors_dynamic[0], robot.start, robot.goal)
        flat = [c for point in path for c in point]
        assert flat == pytest.approx([2.3, 2.1, 1.1, 2.1, 5.5, 2.1, 5.5, 4.2])
