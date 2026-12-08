# SPDX-License-Identifier: MIT
"""Tests for the SimSentry parametric SDF world generator.

Covers geometry correctness, surface friction mapping, parameter extraction
from scenario seeds, archetype dispatch, XML validity, naming conventions,
and symmetry invariants.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from simsentry.scenarios.loader import StaticObstacle
from simsentry.worlds.generator import (
    _candidate_eyes,
    GROUND_AMBIENT,
    GROUND_DIFFUSE,
    GROUND_THICKNESS,
    GUI_CAMERA_AIM_AHEAD_M,
    GUI_CAMERA_MIN_STANDOFF_M,
    GUI_CAMERA_VANTAGES,
    MF_CROSSING_GAP,
    MF_END_MARGIN,
    MF_INNER_CROSS_AISLE,
    MF_SHELF_LENGTH,
    MF_STAGING_AMBIENT,
    MF_STAGING_DEPTH,
    SHELF_DEPTH,
    TA_CROSS_AISLE_WIDTH,
    TA_END_MARGIN,
    TA_MIN_SEGMENT_LENGTH,
    WALL_THICKNESS,
    WI_DOCK_DEPTH,
    WI_DOCK_WALL_LENGTH,
    WI_END_MARGIN,
    WI_ISLAND_DEPTH,
    WI_ISLAND_LENGTH,
    WI_NUM_DOCK_BAYS,
    WI_NUM_ISLAND_COLS,
    WI_WIDTH_X,
    WorldGenParams,
    _compute_island_col_x_centers,
    _compute_tight_aisle_segments,
    _interior_bounds,
    compute_mixed_flow_geometry,
    compute_tight_aisle_geometry,
    compute_wide_industrial_geometry,
    generate_sdf,
    generate_sdf_file,
    gui_camera_framing,
    gui_camera_pose,
    params_from_seed,
    row_depths_for,
)


def _parse_sdf(sdf_str: str) -> ET.Element:
    """Parse an SDF string and return the root element."""
    return ET.fromstring(sdf_str)


def _get_world(root: ET.Element) -> ET.Element:
    """Return the <world> element from an <sdf> root."""
    world = root.find("world")
    assert world is not None, "<world> element not found"
    return world


def _get_models(world: ET.Element) -> list[ET.Element]:
    """Return all <model> elements inside a <world>."""
    return world.findall("model")


def _get_model_by_name(world: ET.Element, name: str) -> ET.Element:
    """Return a specific <model> by its name attribute."""
    for m in world.findall("model"):
        if m.get("name") == name:
            return m
    raise AssertionError(f"Model '{name}' not found in world")


def _parse_pose(model: ET.Element) -> tuple[float, float, float]:
    """Extract (x, y, z) from a model's <pose> text."""
    pose_text = model.findtext("pose")
    assert pose_text is not None
    parts = pose_text.split()
    return float(parts[0]), float(parts[1]), float(parts[2])


def _parse_box_size(model: ET.Element) -> tuple[float, float, float]:
    """Extract (sx, sy, sz) from the collision box of a model."""
    size_text = model.findtext(".//link/collision/geometry/box/size")
    assert size_text is not None, f"No collision box size in model '{model.get('name')}'"
    parts = size_text.split()
    return float(parts[0]), float(parts[1]), float(parts[2])


def _get_ground_friction(
    world: ET.Element,
    name: str = "ground_plane",
) -> tuple[float, float]:
    """Return (mu, mu2) from a ground-plane model's collision."""
    gp = _get_model_by_name(world, name)
    mu = float(gp.findtext(".//collision/surface/friction/ode/mu"))
    mu2 = float(gp.findtext(".//collision/surface/friction/ode/mu2"))
    return mu, mu2


def _default_sdf() -> str:
    """Generate SDF with default parameters."""
    return generate_sdf(WorldGenParams())


def _make_mock_seed(
    archetype: str = "tight_aisle",
    aisle_width_m: float = 1.7,
    shelf_height_m: float = 5.0,
    num_aisles: int = 6,
    surface: str = "dry_concrete",
    lighting_lux: float | None = None,
    forbidden_zones: list | None = None,
    obstacles: list | None = None,
    shelf_length_m: float | None = None,
    shelf_depth_m: float | None = None,
) -> MagicMock:
    """Create a mock ScenarioSeed with the given layout fields."""
    layout = MagicMock()
    layout.archetype = archetype
    layout.aisle_width_m = aisle_width_m
    layout.shelf_height_m = shelf_height_m
    layout.num_aisles = num_aisles
    layout.surface = surface
    layout.lighting_lux = lighting_lux
    layout.forbidden_zones = forbidden_zones
    layout.obstacles = obstacles
    layout.shelf_length_m = shelf_length_m
    layout.shelf_depth_m = shelf_depth_m

    robot = MagicMock()
    robot.start.x, robot.start.y, robot.start.yaw = -4.0, 3.5, 0.0

    seed = MagicMock()
    seed.layout = layout
    seed.actors_robot = robot
    return seed


class TestDefaultParameters:
    """Verify the default-parameter SDF has the correct structure."""

    def test_valid_xml(self) -> None:
        """Output must be parseable XML."""
        sdf_str = _default_sdf()
        root = _parse_sdf(sdf_str)
        assert root.tag == "sdf"
        assert root.get("version") == "1.7"

    def test_xml_declaration(self) -> None:
        """Output must start with an XML declaration."""
        sdf_str = _default_sdf()
        assert sdf_str.startswith('<?xml version="1.0" ?>')

    def test_model_count_default(self) -> None:
        """Default parameters (6 aisles) → 1 ground + 4 walls + 21 shelves = 26."""
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        models = _get_models(world)
        assert len(models) == 26

    def test_world_name(self) -> None:
        """World element must be named 'tight_aisle_warehouse'."""
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        assert world.get("name") == "tight_aisle_warehouse"


class TestSceneLighting:
    """Every archetype lights its racking from two sides."""

    @pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
    def test_key_and_fill_lights(self, archetype: str) -> None:
        world = _get_world(_parse_sdf(generate_sdf(WorldGenParams(archetype=archetype))))
        names = [light.get("name") for light in world.findall("light")]
        assert names == ["sun", "fill"]
        directions = [light.findtext("direction").split()[0] for light in world.findall("light")]
        assert float(directions[0]) * float(directions[1]) < 0

    @pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
    def test_scene_ambient_lifts_shaded_faces(self, archetype: str) -> None:
        world = _get_world(_parse_sdf(generate_sdf(WorldGenParams(archetype=archetype))))
        scene = world.find("scene")
        assert scene is not None
        assert [float(v) for v in scene.findtext("ambient").split()[:3]] == [0.6, 0.6, 0.6]
        assert scene.findtext("background") is not None


class TestAisleVariation:
    """Verify shelf count scales with num_aisles."""

    @pytest.mark.parametrize(
        "num_aisles,expected_shelves",
        [
            (1, (1 + 1) * 3),  # 6
            (6, (6 + 1) * 3),  # 21
            (12, (12 + 1) * 3),  # 39
        ],
    )
    def test_shelf_count(self, num_aisles: int, expected_shelves: int) -> None:
        """num_shelves = (num_aisles + 1) * 3."""
        params = WorldGenParams(num_aisles=num_aisles)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        models = _get_models(world)
        shelf_models = [m for m in models if m.get("name", "").startswith("shelf_")]
        assert len(shelf_models) == expected_shelves

    @pytest.mark.parametrize(
        "num_aisles,expected_total",
        [
            (1, 6 + 5),  # 6 shelves + 1 ground + 4 walls
            (6, 21 + 5),
            (12, 39 + 5),
        ],
    )
    def test_total_model_count(self, num_aisles: int, expected_total: int) -> None:
        params = WorldGenParams(num_aisles=num_aisles)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        assert len(_get_models(world)) == expected_total


class TestAisleWidth:
    """Varying aisle_width_m should change depth_y and wall positions."""

    @pytest.mark.parametrize("aisle_width", [1.5, 1.7, 2.5, 4.0])
    def test_wall_north_y_position(self, aisle_width: float) -> None:
        """North wall y = depth_y/2 + WALL_THICKNESS/2."""
        params = WorldGenParams(aisle_width_m=aisle_width)
        num_rows = params.num_aisles + 1
        total_span = sum(row_depths_for(num_rows, SHELF_DEPTH)) + params.num_aisles * aisle_width
        depth_y = total_span + 2 * TA_END_MARGIN
        expected_y = depth_y / 2.0 + WALL_THICKNESS / 2.0

        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        wall_n = _get_model_by_name(world, "wall_north")
        _, y, _ = _parse_pose(wall_n)
        assert abs(y - expected_y) < 1e-3

    def test_wider_aisles_increase_depth(self) -> None:
        """Wider aisles → larger depth_y → wall_north further from origin."""
        narrow = WorldGenParams(aisle_width_m=1.5)
        wide = WorldGenParams(aisle_width_m=3.0)

        root_n = _parse_sdf(generate_sdf(narrow))
        root_w = _parse_sdf(generate_sdf(wide))

        _, y_narrow, _ = _parse_pose(_get_model_by_name(_get_world(root_n), "wall_north"))
        _, y_wide, _ = _parse_pose(_get_model_by_name(_get_world(root_w), "wall_north"))
        assert y_wide > y_narrow


class TestSurfaceFriction:
    """Each surface type must set the correct mu/mu2 on the ground plane."""

    @pytest.mark.parametrize(
        "surface,expected_mu,expected_mu2",
        [
            ("dry_concrete", 0.85, 0.85),
            ("dusty_concrete", 0.7, 0.7),
            ("wet_concrete", 0.5, 0.5),
            ("tiles", 0.8, 0.8),
            ("ramp_transition", 0.6, 0.6),
            ("metal_grate", 0.6, 0.6),
        ],
    )
    def test_ground_friction(
        self,
        surface: str,
        expected_mu: float,
        expected_mu2: float,
    ) -> None:
        params = WorldGenParams(surface=surface)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        mu, mu2 = _get_ground_friction(world)
        assert abs(mu - expected_mu) < 1e-6
        assert abs(mu2 - expected_mu2) < 1e-6


class TestParamsFromSeed:
    """params_from_seed must correctly extract layout fields."""

    def test_direct_mapping(self) -> None:
        seed = _make_mock_seed(
            archetype="tight_aisle",
            aisle_width_m=1.5,
            shelf_height_m=3.0,
            num_aisles=8,
            surface="wet_concrete",
            lighting_lux=200.0,
        )
        p = params_from_seed(seed)
        assert p.archetype == "tight_aisle"
        assert p.aisle_width_m == 1.5
        assert p.shelf_height_m == 3.0
        assert p.num_aisles == 8
        assert p.surface == "wet_concrete"
        assert p.lighting_lux == 200.0

    def test_defaults_when_none(self) -> None:
        """lighting_lux=None → 300.0, forbidden_zones=None → []."""
        seed = _make_mock_seed(lighting_lux=None, forbidden_zones=None)
        p = params_from_seed(seed)
        assert p.lighting_lux == 300.0
        assert p.forbidden_zones == []

    def test_route_carried_for_the_gui_camera(self) -> None:
        seed = _make_mock_seed()
        p = params_from_seed(seed)
        assert p.route_start == (-4.0, 3.5)
        assert p.route_yaw == 0.0
        assert p.gui_camera_pose is None


class TestGuiCameraPose:
    """The route-derived default GUI camera view."""

    @staticmethod
    def _params(**overrides: object) -> WorldGenParams:
        fields = {
            "archetype": "tight_aisle",
            "aisle_width_m": 1.7,
            "shelf_height_m": 5.0,
            "num_aisles": 6,
            "route_start": (-9.4, 10.5),
            "route_yaw": 0.0,
        }
        fields.update(overrides)
        return WorldGenParams(**fields)

    def test_frames_the_robot_from_behind_at_aisle_level(self) -> None:
        eye, target = gui_camera_framing(self._params())
        assert eye[2] in {height for _, height in GUI_CAMERA_VANTAGES}
        assert math.dist(eye[:2], (-9.4, 10.5)) < math.dist(eye[:2], (4.7, 6.3))
        assert target[2] == pytest.approx(0.3)

    def test_aims_ahead_of_the_start_along_the_heading(self) -> None:
        eye, target = gui_camera_framing(
            self._params(route_start=(0.0, 2.0), route_yaw=math.pi / 2)
        )
        assert target == pytest.approx((0.0, 2.0 + GUI_CAMERA_AIM_AHEAD_M, 0.3))
        assert eye[2] > target[2]

    def test_pose_faces_the_target(self) -> None:
        x, y, z, roll, pitch, yaw = gui_camera_pose((0.0, 0.0, 3.0), (4.0, 0.0, 0.0))
        assert (x, y, z) == (0.0, 0.0, 3.0)
        assert roll == 0.0
        assert yaw == pytest.approx(0.0)
        assert pitch == pytest.approx(math.atan2(3.0, 4.0))

    def test_a_start_against_a_wall_keeps_its_ground_reach(self) -> None:
        # No room behind, so the setback swings around the robot. Shortening
        # it instead would hang the camera overhead, framing bare floor.
        params = self._params(
            archetype="wide_industrial",
            aisle_width_m=3.0,
            num_aisles=3,
            route_start=(-18.93, -4.5),
            route_yaw=0.0,
        )
        eye, _ = gui_camera_framing(params)
        assert math.dist(eye[:2], (-18.93, -4.5)) >= GUI_CAMERA_MIN_STANDOFF_M
        assert eye[2] in {height for _, height in GUI_CAMERA_VANTAGES}

    def test_eye_stays_clear_of_the_perimeter_walls(self) -> None:
        params = self._params(route_start=(-14.0, 0.0))
        eye, _ = gui_camera_framing(params)
        x_min, x_max, y_min, y_max = _interior_bounds(params)
        assert x_min <= eye[0] <= x_max
        assert y_min <= eye[1] <= y_max

    def test_rises_above_racking_that_blocks_every_aisle_level_vantage(self) -> None:
        # A start hemmed in by rack ends blocks the swung vantages as well as
        # the straight-back one, leaving nothing at aisle level.
        params = self._params(
            archetype="mixed_flow",
            aisle_width_m=2.5,
            shelf_height_m=5.5,
            num_aisles=2,
            route_start=(-13.0, -8.65),
            route_yaw=0.0,
        )
        eye, _ = gui_camera_framing(params)
        assert eye[2] > params.shelf_height_m

    def test_every_vantage_directly_behind_is_tried_before_any_swung_one(self) -> None:
        # The robot only recedes toward the vanishing point while the camera
        # looks along its heading, so height is spent before alignment is.
        open_bounds = (-100.0, 100.0, -100.0, 100.0)
        eyes = _candidate_eyes((0.0, 0.0), (1.0, 0.0), [(6.0, 2.4), (4.0, 7.5)], open_bounds)
        assert [eye[:2] for eye in eyes[:2]] == [(-6.0, 0.0), (-4.0, 0.0)]
        assert all(eye[1] != 0.0 for eye in eyes[2:])

    def test_needs_a_route(self) -> None:
        with pytest.raises(ValueError, match="route_start"):
            gui_camera_framing(WorldGenParams())

    def test_needs_a_heading(self) -> None:
        with pytest.raises(ValueError, match="route_yaw"):
            gui_camera_framing(self._params(route_yaw=None))

    def test_sdf_derives_the_camera_from_the_route(self) -> None:
        params = self._params()
        root = ET.fromstring(generate_sdf(params))
        pose = root.findtext("world/gui/camera/pose")
        assert pose is not None, "a route must derive a default view"
        expected = gui_camera_pose(*gui_camera_framing(params))
        assert pose.split() == [f"{value:.4f}" for value in expected]

    def test_explicit_pose_overrides_the_derived_framing(self) -> None:
        params = self._params(gui_camera_pose=(-7.8, 3.5, 2.8, 0.0, 0.38, 0.0))
        root = ET.fromstring(generate_sdf(params))
        assert root.findtext("world/gui/camera/pose").split()[0] == "-7.8000"

    def test_sdf_emits_gui_camera_block(self) -> None:
        params = WorldGenParams(gui_camera_pose=(-7.8, 3.5, 2.8, 0.0, 0.38, 0.0))
        root = ET.fromstring(generate_sdf(params))
        camera = root.find("world/gui/camera")
        assert camera is not None
        assert camera.get("name") == "user_camera"
        assert camera.findtext("pose").split() == [
            "-7.8000",
            "3.5000",
            "2.8000",
            "0.0000",
            "0.3800",
            "0.0000",
        ]

    def test_no_gui_block_when_unset(self) -> None:
        root = ET.fromstring(generate_sdf(WorldGenParams()))
        assert root.find("world/gui") is None


class TestWorldGenParamsModel:
    """WorldGenParams rejects unknown keys."""

    def test_rejects_unknown_key(self) -> None:
        from pydantic import ValidationError

        params = WorldGenParams(archetype="tight_aisle", aisle_width_m=1.5)
        with pytest.raises(ValidationError):
            WorldGenParams.model_validate({**params.model_dump(), "bogus": 1})


class TestArchetypeDispatch:
    """Unsupported archetypes must raise NotImplementedError."""

    def test_mixed_flow_generates_sdf(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", aisle_width_m=3.0)
        sdf_str = generate_sdf(params)
        root = _parse_sdf(sdf_str)
        assert root.tag == "sdf"
        world = _get_world(root)
        assert world.get("name") == "mixed_flow_warehouse"

    def test_wide_industrial_generates_sdf(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", aisle_width_m=5.0)
        sdf_str = generate_sdf(params)
        root = _parse_sdf(sdf_str)
        assert root.tag == "sdf"
        world = _get_world(root)
        assert world.get("name") == "wide_industrial_warehouse"

    def test_unknown_archetype_raises_value_error(self) -> None:
        params = WorldGenParams(archetype="nonexistent")
        with pytest.raises(ValueError, match="Unknown archetype"):
            generate_sdf(params)


class TestXMLValidity:
    """The output must always be parseable by ET.fromstring."""

    @pytest.mark.parametrize("num_aisles", [1, 3, 6, 10, 20])
    def test_parseable(self, num_aisles: int) -> None:
        params = WorldGenParams(num_aisles=num_aisles)
        sdf_str = generate_sdf(params)
        root = ET.fromstring(sdf_str)
        assert root.tag == "sdf"


class TestNamingConvention:
    """All model names must follow the documented convention."""

    def test_expected_names(self) -> None:
        params = WorldGenParams()
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}

        assert "ground_plane" in names
        assert "wall_north" in names
        assert "wall_south" in names
        assert "wall_east" in names
        assert "wall_west" in names

        geo = compute_tight_aisle_geometry(params)
        for row in range(1, geo["num_rows"] + 1):
            for seg in geo["segment_labels"]:
                assert f"shelf_row_{row}_seg_{seg}" in names

    def test_no_extra_models(self) -> None:
        """No unexpected model names present."""
        params = WorldGenParams()
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}

        expected = {"ground_plane", "wall_north", "wall_south", "wall_east", "wall_west"}
        geo = compute_tight_aisle_geometry(params)
        for row in range(1, geo["num_rows"] + 1):
            for seg in geo["segment_labels"]:
                expected.add(f"shelf_row_{row}_seg_{seg}")

        assert names == expected


class TestShelfSymmetry:
    """Shelf row y-centers must be symmetric about y=0."""

    @pytest.mark.parametrize("num_aisles", [1, 6, 12])
    def test_y_symmetry(self, num_aisles: int) -> None:
        params = WorldGenParams(num_aisles=num_aisles)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)

        shelf_models = [m for m in _get_models(world) if m.get("name", "").startswith("shelf_")]
        y_values = sorted({round(_parse_pose(m)[1], 4) for m in shelf_models})

        # The set of y-values should be symmetric: for each y, -y also exists
        for y in y_values:
            assert any(abs(y2 + y) < 1e-3 for y2 in y_values), (
                f"y={y} has no symmetric counterpart in {y_values}"
            )

    def test_centroid_is_zero(self) -> None:
        """Mean of all shelf y-centers should be ~0."""
        params = WorldGenParams(num_aisles=6)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        shelf_models = [m for m in _get_models(world) if m.get("name", "").startswith("shelf_")]
        y_values = [_parse_pose(m)[1] for m in shelf_models]
        mean_y = sum(y_values) / len(y_values)
        assert abs(mean_y) < 1e-6


class TestShelfZPose:
    """Every shelf z-pose must equal shelf_height_m / 2."""

    @pytest.mark.parametrize("shelf_height", [1.0, 2.0, 3.5])
    def test_z_equals_half_height(self, shelf_height: float) -> None:
        params = WorldGenParams(shelf_height_m=shelf_height)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        expected_z = shelf_height / 2.0

        for m in _get_models(world):
            if m.get("name", "").startswith("shelf_"):
                _, _, z = _parse_pose(m)
                assert abs(z - expected_z) < 1e-4, f"{m.get('name')}: z={z}, expected {expected_z}"


class TestTightAisleCrossAisleLayout:
    """Cross-aisle and segment layout invariants for tight_aisle."""

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_segment_length_above_minimum(self, aisle_width: float) -> None:
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        assert geo["segment_length"] >= TA_MIN_SEGMENT_LENGTH

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_cross_aisle_is_transfer_class(self, aisle_width: float) -> None:
        """Cross-aisles are transfer aisles at a fixed real-world class width."""
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        assert geo["cross_aisle_width"] == pytest.approx(TA_CROSS_AISLE_WIDTH)

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_x_footprint_within_width_x(self, aisle_width: float) -> None:
        """All shelves + cross-aisles + end margins must fit inside width_x."""
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        seg_length = geo["segment_length"]
        width_x = geo["width_x"]
        outermost_center = max(abs(x) for x in geo["segment_x_centers"])
        outer_edge = outermost_center + seg_length / 2.0
        assert 2.0 * outer_edge <= width_x + 1e-6

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_no_shelf_overlaps_walls(self, aisle_width: float) -> None:
        """Outermost shelf edges must stay clear of the east/west walls."""
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        seg_length = geo["segment_length"]
        wall_inner_x = geo["width_x"] / 2.0
        for cx in geo["segment_x_centers"]:
            assert cx + seg_length / 2.0 <= wall_inner_x - 1e-6
            assert cx - seg_length / 2.0 >= -wall_inner_x + 1e-6

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_segment_centers_symmetric_about_zero(self, aisle_width: float) -> None:
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        centers = geo["segment_x_centers"]
        for c in centers:
            assert any(abs(c + c2) < 1e-3 for c2 in centers), (
                f"x={c} has no symmetric counterpart in {centers}"
            )

    def test_three_segments_for_all_valid_widths(self) -> None:
        """Every valid aisle width yields a 3-segment layout (no fallback)."""
        for w in [1.5, 1.7, 2.0, 3.0, 4.0, 6.0]:
            geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=w))
            assert geo["num_segments"] == 3, f"aisle_width_m={w} should produce a 3-segment layout"
            assert geo["segment_labels"] == ["a", "b", "c"]

    def test_shelf_count_matches_num_segments(self) -> None:
        """Shelf model count = num_rows * 3 for any valid aisle width."""
        for w in [1.7, 3.0, 6.0]:
            params = WorldGenParams(aisle_width_m=w)
            geo = compute_tight_aisle_geometry(params)
            root = _parse_sdf(generate_sdf(params))
            world = _get_world(root)
            shelf_models = [m for m in _get_models(world) if m.get("name", "").startswith("shelf_")]
            assert len(shelf_models) == geo["num_rows"] * geo["num_segments"]

    def test_map_and_sdf_agree_on_shelf_extent(self) -> None:
        """map_generator and SDF generator must read the same segment_length.

        Both consume compute_tight_aisle_geometry. This guards against
        drift if someone recomputes the layout inline.
        """
        for w in [1.5, 2.0, 6.0]:
            params = WorldGenParams(aisle_width_m=w)
            geo = compute_tight_aisle_geometry(params)
            root = _parse_sdf(generate_sdf(params))
            world = _get_world(root)
            shelf = _get_model_by_name(world, "shelf_row_1_seg_a")
            sx, sy, _ = _parse_box_size(shelf)
            assert abs(sx - geo["segment_length"]) < 1e-3
            assert abs(sy - geo["row_depths"][0]) < 1e-3

    def test_raises_when_shelf_length_below_minimum(self) -> None:
        """An explicit shelf_length_m below TA_MIN_SEGMENT_LENGTH is rejected.

        Pydantic bounds forbid this via WorldGenParams, so we call the
        helper directly to exercise the defensive check.
        """
        with pytest.raises(ValueError, match="below TA_MIN_SEGMENT_LENGTH"):
            _compute_tight_aisle_segments(shelf_length_m=1.0)

    def test_helper_matches_geometry_dict(self) -> None:
        """_compute_tight_aisle_segments matches compute_tight_aisle_geometry."""
        for w in [1.5, 1.7, 3.0, 6.0]:
            params = WorldGenParams(aisle_width_m=w)
            geo = compute_tight_aisle_geometry(params)
            segs = _compute_tight_aisle_segments()
            assert segs["segment_x_centers"] == geo["segment_x_centers"]
            assert segs["segment_labels"] == geo["segment_labels"]
            assert segs["segment_length"] == geo["segment_length"]
            assert segs["cross_aisle_width"] == geo["cross_aisle_width"]
            assert segs["end_margin"] == geo["end_margin"]
            assert segs["width_x"] == geo["width_x"]
            assert segs["num_segments"] == geo["num_segments"]

    @pytest.mark.parametrize("aisle_width", [1.5, 1.6, 1.7, 2.0, 3.0])
    def test_end_margin_equals_cross_aisle(self, aisle_width: float) -> None:
        """Real-warehouse convention. Perimeter aisles match cross-aisles."""
        geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=aisle_width))
        assert geo["end_margin"] == pytest.approx(geo["cross_aisle_width"])

    @pytest.mark.parametrize("shelf_length", [2.7, 5.4, 8.1])
    def test_width_x_grows_with_shelf_length(self, shelf_length: float) -> None:
        """width_x = 3 * seg_len + 4 * cross_aisle_width."""
        geo = compute_tight_aisle_geometry(
            WorldGenParams(aisle_width_m=1.7, shelf_length_m=shelf_length)
        )
        expected = 3.0 * shelf_length + 4.0 * geo["cross_aisle_width"]
        assert geo["width_x"] == pytest.approx(expected)

    @pytest.mark.parametrize("num_aisles", [1, 2, 3, 6])
    def test_row_composition(self, num_aisles: int) -> None:
        """Perimeter rows single-frame, interior rows back-to-back."""
        geo = compute_tight_aisle_geometry(WorldGenParams(num_aisles=num_aisles))
        depths = geo["row_depths"]
        assert len(depths) == num_aisles + 1
        assert depths[0] == pytest.approx(SHELF_DEPTH)
        assert depths[-1] == pytest.approx(SHELF_DEPTH)
        for interior in depths[1:-1]:
            assert interior == pytest.approx(2 * SHELF_DEPTH + 0.3)

    def test_aisles_have_clear_width(self) -> None:
        """The face-to-face gap between consecutive rows equals aisle_width_m."""
        params = WorldGenParams(aisle_width_m=1.7, num_aisles=4)
        geo = compute_tight_aisle_geometry(params)
        rows = geo["row_y_centers"]
        depths = geo["row_depths"]
        for i in range(len(rows) - 1):
            gap = (rows[i + 1] - depths[i + 1] / 2.0) - (rows[i] + depths[i] / 2.0)
            assert gap == pytest.approx(1.7, abs=1e-3)


class TestOuterRowsAgainstWalls:
    """outer_rows_against_walls removes the north and south perimeter corridors."""

    def test_depth_is_the_rack_span(self) -> None:
        params = WorldGenParams(aisle_width_m=1.6, num_aisles=3, outer_rows_against_walls=True)
        geo = compute_tight_aisle_geometry(params)
        assert geo["depth_y"] == pytest.approx(geo["total_span"])

    def test_rows_and_end_corridors_keep_their_place(self) -> None:
        open_geo = compute_tight_aisle_geometry(WorldGenParams(aisle_width_m=1.6, num_aisles=3))
        closed_geo = compute_tight_aisle_geometry(
            WorldGenParams(aisle_width_m=1.6, num_aisles=3, outer_rows_against_walls=True)
        )
        assert closed_geo["depth_y"] == pytest.approx(open_geo["depth_y"] - 2 * TA_END_MARGIN)
        for key in ("row_y_centers", "row_depths", "segment_x_centers", "width_x"):
            assert closed_geo[key] == open_geo[key]

    def test_outer_row_touches_the_north_wall(self) -> None:
        params = WorldGenParams(aisle_width_m=1.6, num_aisles=3, outer_rows_against_walls=True)
        world = _get_world(_parse_sdf(generate_sdf(params)))
        _, wall_y, _ = _parse_pose(_get_model_by_name(world, "wall_north"))
        top_row = _get_model_by_name(world, "shelf_row_4_seg_a")
        _, row_y, _ = _parse_pose(top_row)
        _, row_sy, _ = _parse_box_size(top_row)
        assert row_y + row_sy / 2.0 == pytest.approx(wall_y - WALL_THICKNESS / 2.0)


class TestShelfDimensionParams:
    """shelf_length_m / shelf_depth_m must flow through geometry + SDF + map."""

    def test_shelf_length_m_threads_tight_aisle(self) -> None:
        """Explicit shelf_length_m ends up in geometry dict and in SDF shelf sx."""
        params = WorldGenParams(aisle_width_m=1.7, shelf_length_m=7.0)
        geo = compute_tight_aisle_geometry(params)
        assert geo["segment_length"] == pytest.approx(7.0)

        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        shelf = _get_model_by_name(world, "shelf_row_1_seg_a")
        sx, _, _ = _parse_box_size(shelf)
        assert sx == pytest.approx(7.0)

    def test_shelf_length_m_threads_mixed_flow(self) -> None:
        params = WorldGenParams(
            archetype="mixed_flow",
            aisle_width_m=2.7,
            num_aisles=3,
            shelf_length_m=6.0,
        )
        geo = compute_mixed_flow_geometry(params)
        assert geo["shelf_length"] == pytest.approx(6.0)

        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        shelf = _get_model_by_name(world, "shelf_south_row_1_seg_a")
        sx, _, _ = _parse_box_size(shelf)
        assert sx == pytest.approx(6.0)

    def test_shelf_depth_m_threads_tight_aisle(self) -> None:
        """shelf_depth_m sets the perimeter row depth and derives interior rows."""
        params = WorldGenParams(aisle_width_m=1.7, shelf_depth_m=0.9)
        geo = compute_tight_aisle_geometry(params)
        assert geo["shelf_depth"] == pytest.approx(0.9)
        assert geo["row_depths"][0] == pytest.approx(0.9)
        assert geo["row_depths"][1] == pytest.approx(2 * 0.9 + 0.3)

        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        _, sy_perimeter, _ = _parse_box_size(_get_model_by_name(world, "shelf_row_1_seg_a"))
        assert sy_perimeter == pytest.approx(0.9)
        _, sy_interior, _ = _parse_box_size(_get_model_by_name(world, "shelf_row_2_seg_a"))
        assert sy_interior == pytest.approx(2 * 0.9 + 0.3)

    def test_shelf_depth_m_threads_mixed_flow(self) -> None:
        params = WorldGenParams(
            archetype="mixed_flow",
            aisle_width_m=2.7,
            num_aisles=3,
            shelf_depth_m=1.2,
        )
        geo = compute_mixed_flow_geometry(params)
        assert geo["shelf_depth"] == pytest.approx(1.2)
        assert geo["row_depths"][0] == pytest.approx(1.2)
        assert geo["row_depths"][1] == pytest.approx(2 * 1.2 + 0.3)

        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        shelf = _get_model_by_name(world, "shelf_south_row_1_seg_a")
        _, sy, _ = _parse_box_size(shelf)
        assert sy == pytest.approx(1.2)

    def test_mixed_flow_width_x_grows_with_shelf_length(self) -> None:
        """width_x = 4 * shelf_len + 2 * inner_cross + crossing + 2 * end_margin."""
        params = WorldGenParams(
            archetype="mixed_flow",
            aisle_width_m=2.7,
            num_aisles=3,
            shelf_length_m=6.0,
        )
        geo = compute_mixed_flow_geometry(params)
        expected = 4 * 6.0 + 2 * MF_INNER_CROSS_AISLE + MF_CROSSING_GAP + 2 * MF_END_MARGIN
        assert geo["width_x"] == pytest.approx(expected)

    def test_unset_shelf_params_use_archetype_defaults(self) -> None:
        """shelf_length_m=None / shelf_depth_m=None pick the archetype defaults."""
        params = WorldGenParams(aisle_width_m=1.7)
        geo = compute_tight_aisle_geometry(params)
        assert geo["segment_length"] == pytest.approx(5.4)
        assert geo["shelf_depth"] == pytest.approx(SHELF_DEPTH)

        mf_params = WorldGenParams(
            archetype="mixed_flow",
            aisle_width_m=3.0,
            num_aisles=4,
        )
        mf_geo = compute_mixed_flow_geometry(mf_params)
        assert mf_geo["shelf_length"] == pytest.approx(MF_SHELF_LENGTH)
        assert mf_geo["shelf_depth"] == pytest.approx(SHELF_DEPTH)


class TestFileOutput:
    """generate_sdf_file must write a valid SDF to the given path."""

    def test_writes_file(self, tmp_path: Path) -> None:
        out = tmp_path / "test.sdf"
        result = generate_sdf_file(WorldGenParams(), out)
        assert result == out
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        root = ET.fromstring(content)
        assert root.tag == "sdf"

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        out = tmp_path / "sub" / "dir" / "test.sdf"
        generate_sdf_file(WorldGenParams(), out)
        assert out.exists()


class TestPhysicsConfig:
    """Physics parameters must match the reference SDF."""

    def test_gravity(self) -> None:
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        assert world.findtext("gravity") == "0 0 -9.81"

    def test_ode_solver(self) -> None:
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        physics = world.find("physics")
        assert physics is not None
        assert physics.get("type") == "ode"
        assert physics.findtext("max_step_size") == "0.001"
        assert physics.findtext("real_time_update_rate") == "1000"
        assert physics.findtext(".//solver/type") == "quick"
        assert physics.findtext(".//solver/iters") == "50"


class TestModelStructure:
    """Every model must be static and have both collision and visual."""

    def test_all_static(self) -> None:
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            assert m.findtext("static") == "true", f"Model '{m.get('name')}' is not static"

    def test_all_have_collision_and_visual(self) -> None:
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            name = m.get("name")
            assert m.find(".//collision") is not None, f"{name}: missing collision"
            assert m.find(".//visual") is not None, f"{name}: missing visual"

    def test_all_collisions_have_friction(self) -> None:
        root = _parse_sdf(_default_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            name = m.get("name")
            mu_el = m.find(".//collision/surface/friction/ode/mu")
            assert mu_el is not None, f"{name}: missing friction mu"


def _default_mixed_flow_params() -> WorldGenParams:
    return WorldGenParams(archetype="mixed_flow", aisle_width_m=3.0, num_aisles=4)


def _default_mixed_flow_sdf() -> str:
    return generate_sdf(_default_mixed_flow_params())


class TestMixedFlowParamsFromSeed:
    """params_from_seed must correctly map mixed_flow seeds."""

    def test_mixed_flow_seed_mapping(self) -> None:
        seed = _make_mock_seed(
            archetype="mixed_flow",
            aisle_width_m=3.5,
            shelf_height_m=2.5,
            num_aisles=4,
            surface="dusty_concrete",
            lighting_lux=250.0,
        )
        p = params_from_seed(seed)
        assert p.archetype == "mixed_flow"
        assert p.aisle_width_m == 3.5
        assert p.num_aisles == 4
        assert p.surface == "dusty_concrete"


class TestMixedFlowGeometry:
    """compute_mixed_flow_geometry must return expected structure."""

    def test_keys_present(self) -> None:
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        for key in (
            "num_rows",
            "row_depths",
            "bank_span",
            "depth_y",
            "width_x",
            "south_bank_y_centers",
            "north_bank_y_centers",
            "segment_x_centers",
            "shelf_length",
            "shelf_depth",
            "banks_mid_y",
            "banks_top_y",
            "staging_y_min",
            "staging_y_max",
        ):
            assert key in geo, f"Missing key: {key}"

    def test_two_banks_same_row_count(self) -> None:
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        assert len(geo["south_bank_y_centers"]) == geo["num_rows"]
        assert len(geo["north_bank_y_centers"]) == geo["num_rows"]

    def test_crossing_gap_between_banks(self) -> None:
        """North bank bottom > south bank top by at least MF_CROSSING_GAP."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        south_top = max(geo["south_bank_y_centers"]) + SHELF_DEPTH / 2.0
        north_bottom = min(geo["north_bank_y_centers"]) - SHELF_DEPTH / 2.0
        gap = north_bottom - south_top
        assert gap >= MF_CROSSING_GAP - 0.01

    def test_four_x_segments(self) -> None:
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        assert len(geo["segment_x_centers"]) == 4

    @pytest.mark.parametrize("num_aisles", [2, 4, 8])
    def test_num_rows_equals_aisles_plus_one(self, num_aisles: int) -> None:
        params = WorldGenParams(archetype="mixed_flow", aisle_width_m=3.0, num_aisles=num_aisles)
        geo = compute_mixed_flow_geometry(params)
        assert geo["num_rows"] == num_aisles + 1

    def test_width_x_matches_formula(self) -> None:
        """width_x = 4 * shelf_length + 2 * inner_cross_aisle + crossing_gap + 2 * end_margin."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        expected = (
            4 * MF_SHELF_LENGTH + 2 * MF_INNER_CROSS_AISLE + MF_CROSSING_GAP + 2 * MF_END_MARGIN
        )
        assert geo["width_x"] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "num_aisles,aisle_width",
        [(2, 2.5), (3, 3.0), (4, 3.0), (6, 2.0), (8, 3.5)],
    )
    def test_width_x_invariant_across_aisle_params(
        self,
        num_aisles: int,
        aisle_width: float,
    ) -> None:
        """width_x depends only on shelf/crossing/margin constants, not on aisles."""
        params = WorldGenParams(
            archetype="mixed_flow",
            aisle_width_m=aisle_width,
            num_aisles=num_aisles,
        )
        geo = compute_mixed_flow_geometry(params)
        expected = (
            4 * MF_SHELF_LENGTH + 2 * MF_INNER_CROSS_AISLE + MF_CROSSING_GAP + 2 * MF_END_MARGIN
        )
        assert geo["width_x"] == pytest.approx(expected)

    def test_inner_and_outer_shelves_separated(self) -> None:
        """Outer shelf east edge + MF_INNER_CROSS_AISLE = inner shelf west edge."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        xs = sorted(geo["segment_x_centers"])
        # Left side: xs[0] is far-left (outer), xs[1] is inner-left.
        left_outer_east = xs[0] + MF_SHELF_LENGTH / 2.0
        left_inner_west = xs[1] - MF_SHELF_LENGTH / 2.0
        assert left_inner_west - left_outer_east == pytest.approx(MF_INNER_CROSS_AISLE)
        # Right side mirrors the left.
        right_inner_east = xs[2] + MF_SHELF_LENGTH / 2.0
        right_outer_west = xs[3] - MF_SHELF_LENGTH / 2.0
        assert right_outer_west - right_inner_east == pytest.approx(MF_INNER_CROSS_AISLE)

    def test_shelves_leave_end_margin(self) -> None:
        """Outermost shelf face sits MF_END_MARGIN from the interior walls."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        xs = sorted(geo["segment_x_centers"])
        outer_edge = abs(xs[0]) + MF_SHELF_LENGTH / 2.0
        assert outer_edge == pytest.approx(geo["width_x"] / 2.0 - MF_END_MARGIN)

    def test_staging_y_span_matches_mf_staging_depth(self) -> None:
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        assert geo["staging_y_max"] - geo["staging_y_min"] == pytest.approx(MF_STAGING_DEPTH)

    def test_staging_starts_at_banks_top(self) -> None:
        """Staging opens at the north face of the north bank."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        north_top = max(geo["north_bank_y_centers"]) + SHELF_DEPTH / 2.0
        assert geo["staging_y_min"] == pytest.approx(north_top)
        assert geo["banks_top_y"] == pytest.approx(north_top)

    def test_staging_inside_warehouse_depth(self) -> None:
        """Staging zone plus its north buffer stays inside the warehouse."""
        geo = compute_mixed_flow_geometry(_default_mixed_flow_params())
        assert geo["staging_y_max"] <= geo["depth_y"] / 2.0 + 1e-6


class TestMixedFlowSDF:
    """XML validity and structure for mixed_flow SDF."""

    def test_valid_xml(self) -> None:
        sdf_str = _default_mixed_flow_sdf()
        root = _parse_sdf(sdf_str)
        assert root.tag == "sdf"
        assert root.get("version") == "1.7"

    def test_world_name(self) -> None:
        root = _parse_sdf(_default_mixed_flow_sdf())
        world = _get_world(root)
        assert world.get("name") == "mixed_flow_warehouse"

    def test_model_count(self) -> None:
        """4 aisles → 5 rows/bank, 4 x-segments, 2 banks = 40 shelves + 1 ground + 4 walls = 45."""
        params = _default_mixed_flow_params()
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        models = _get_models(world)
        num_rows = params.num_aisles + 1
        expected_shelves = 2 * num_rows * 4
        expected_total = expected_shelves + 5  # 1 ground plane + 4 walls
        assert len(models) == expected_total

    def test_shelf_naming_convention(self) -> None:
        root = _parse_sdf(_default_mixed_flow_sdf())
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        # Spot-check a few expected names
        assert "shelf_south_row_1_seg_a" in names
        assert "shelf_north_row_1_seg_d" in names

    def test_single_ground_collider_spans_floor(self) -> None:
        """One ground model carries one full-floor collision and no other floor model exists."""
        params = _default_mixed_flow_params()
        geo = compute_mixed_flow_geometry(params)
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        assert "ground_plane" in names
        assert not {n for n in names if n.startswith("ground_plane_")}
        ground = _get_model_by_name(world, "ground_plane")
        assert len(ground.findall(".//collision")) == 1
        sx, sy, sz = _parse_box_size(ground)
        assert sx == pytest.approx(geo["width_x"])
        assert sy == pytest.approx(geo["depth_y"])
        assert sz == pytest.approx(GROUND_THICKNESS)
        assert _parse_pose(ground) == (0.0, 0.0, -GROUND_THICKNESS / 2)

    def test_ground_visuals_abut_at_banks_top(self) -> None:
        """The main and staging visuals meet at banks_top_y and cover the whole depth."""
        params = _default_mixed_flow_params()
        geo = compute_mixed_flow_geometry(params)
        root = _parse_sdf(generate_sdf(params))
        ground = _get_model_by_name(_get_world(root), "ground_plane")
        spans: dict[str, tuple[float, float]] = {}
        for visual in ground.findall(".//visual"):
            cy = float(visual.findtext("pose").split()[1])
            sy = float(visual.findtext("geometry/box/size").split()[1])
            spans[visual.get("name")] = (cy - sy / 2, cy + sy / 2)
        assert set(spans) == {"main", "staging"}
        assert spans["main"][0] == pytest.approx(-geo["depth_y"] / 2)
        assert spans["main"][1] == pytest.approx(geo["banks_top_y"])
        assert spans["staging"][0] == pytest.approx(geo["banks_top_y"])
        assert spans["staging"][1] == pytest.approx(geo["depth_y"] / 2)

    def test_ground_visual_tints(self) -> None:
        """The staging visual carries the warm off-white tint, the main visual the floor gray."""
        root = _parse_sdf(_default_mixed_flow_sdf())
        ground = _get_model_by_name(_get_world(root), "ground_plane")
        tints = {
            v.get("name"): (v.findtext("material/ambient"), v.findtext("material/diffuse"))
            for v in ground.findall(".//visual")
        }
        assert tints["staging"] == (MF_STAGING_AMBIENT, MF_STAGING_AMBIENT)
        assert tints["main"] == (GROUND_AMBIENT, GROUND_DIFFUSE)

    def test_all_models_static(self) -> None:
        root = _parse_sdf(_default_mixed_flow_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            assert m.findtext("static") == "true", f"{m.get('name')} not static"

    def test_all_models_have_collision_and_visual(self) -> None:
        root = _parse_sdf(_default_mixed_flow_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            name = m.get("name")
            assert m.find(".//collision") is not None, f"{name}: missing collision"
            assert m.find(".//visual") is not None, f"{name}: missing visual"

    def test_ground_friction_matches_surface(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", aisle_width_m=3.0, surface="wet_concrete")
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        mu, mu2 = _get_ground_friction(world)
        assert abs(mu - 0.5) < 1e-6
        assert abs(mu2 - 0.5) < 1e-6

    @pytest.mark.parametrize("num_aisles", [2, 4, 8])
    def test_parseable_for_various_aisles(self, num_aisles: int) -> None:
        params = WorldGenParams(archetype="mixed_flow", aisle_width_m=3.0, num_aisles=num_aisles)
        sdf_str = generate_sdf(params)
        root = ET.fromstring(sdf_str)
        assert root.tag == "sdf"


def _default_wide_industrial_params() -> WorldGenParams:
    return WorldGenParams(archetype="wide_industrial", aisle_width_m=5.0, num_aisles=3)


def _default_wide_industrial_sdf() -> str:
    return generate_sdf(_default_wide_industrial_params())


class TestWideIndustrialParamsFromSeed:
    """params_from_seed must correctly map wide_industrial seeds."""

    def test_wide_industrial_seed_mapping(self) -> None:
        seed = _make_mock_seed(
            archetype="wide_industrial",
            aisle_width_m=5.0,
            shelf_height_m=3.0,
            num_aisles=3,
            surface="tiles",
            lighting_lux=350.0,
        )
        p = params_from_seed(seed)
        assert p.archetype == "wide_industrial"
        assert p.aisle_width_m == 5.0
        assert p.shelf_height_m == 3.0
        assert p.num_aisles == 3
        assert p.surface == "tiles"
        assert p.lighting_lux == 350.0


class TestWideIndustrialGeometry:
    """compute_wide_industrial_geometry must return expected structure."""

    def test_keys_present(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        for key in (
            "num_island_rows",
            "row_pitch",
            "island_span",
            "depth_y",
            "width_x",
            "island_row_y_centers",
            "island_col_x_centers",
            "dock_divider_x_centers",
            "dock_divider_cy",
        ):
            assert key in geo, f"Missing key: {key}"

    def test_num_island_rows(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert geo["num_island_rows"] == 4  # 3 aisles + 1

    def test_island_col_count(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert len(geo["island_col_x_centers"]) == WI_NUM_ISLAND_COLS

    def test_dock_divider_count(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert len(geo["dock_divider_x_centers"]) == WI_NUM_DOCK_BAYS - 1

    def test_island_rows_match_num_island_rows(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert len(geo["island_row_y_centers"]) == geo["num_island_rows"]

    def test_island_row_spacing(self) -> None:
        """Consecutive island rows must be separated by at least aisle_width_m."""
        params = _default_wide_industrial_params()
        geo = compute_wide_industrial_geometry(params)
        y_centers = geo["island_row_y_centers"]
        for i in range(len(y_centers) - 1):
            gap = y_centers[i] - y_centers[i + 1] - WI_ISLAND_DEPTH
            assert gap >= params.aisle_width_m - 0.01

    @pytest.mark.parametrize("num_aisles", [1, 3, 6])
    def test_num_rows_equals_aisles_plus_one(self, num_aisles: int) -> None:
        params = WorldGenParams(
            archetype="wide_industrial", aisle_width_m=5.0, num_aisles=num_aisles
        )
        geo = compute_wide_industrial_geometry(params)
        assert geo["num_island_rows"] == num_aisles + 1

    def test_width_x_is_constant(self) -> None:
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert geo["width_x"] == WI_WIDTH_X

    def test_divider_north_face_flush_with_wall(self) -> None:
        """Divider north face sits at y = depth_y/2 (wall inner face)."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        divider_north_face = geo["dock_divider_cy"] + WI_DOCK_WALL_LENGTH / 2.0
        wall_inner_face = geo["depth_y"] / 2.0
        assert abs(divider_north_face - wall_inner_face) < WALL_THICKNESS / 2.0

    def test_island_col_helper_returns_expected_count(self) -> None:
        """Helper returns WI_NUM_ISLAND_COLS x-centers."""
        result = _compute_island_col_x_centers(WI_WIDTH_X)
        assert len(result) == WI_NUM_ISLAND_COLS

    def test_island_col_helper_matches_geometry(self) -> None:
        """Helper output matches geometry dict entry."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        assert geo["island_col_x_centers"] == _compute_island_col_x_centers(WI_WIDTH_X)

    def test_central_corridor_stays_clear(self) -> None:
        """No island covers x=0: the central north-south corridor stays open."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        for island_x in geo["island_col_x_centers"]:
            i_min = island_x - WI_ISLAND_LENGTH / 2.0
            i_max = island_x + WI_ISLAND_LENGTH / 2.0
            assert not (i_min <= 0.0 <= i_max), (
                f"Island at x={island_x} covers x=0 (central corridor)"
            )

    def test_islands_symmetric_about_zero(self) -> None:
        """Island column x-centers mirror across x=0."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        xs = geo["island_col_x_centers"]
        for x in xs:
            assert any(abs(x + x2) < 1e-3 for x2 in xs), (
                f"island at x={x} has no mirror partner in {xs}"
            )

    def test_islands_keep_perimeter_corridor(self) -> None:
        """Outermost island faces sit WI_END_MARGIN from the east/west walls."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        width_x = geo["width_x"]
        outer_face = max(abs(x) for x in geo["island_col_x_centers"]) + WI_ISLAND_LENGTH / 2.0
        assert outer_face == pytest.approx(width_x / 2.0 - WI_END_MARGIN)

    def test_island_gaps_clear_a_forklift(self) -> None:
        """Adjacent island columns leave a gap wider than a counterbalance truck."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        xs = sorted(geo["island_col_x_centers"])
        for left, right in zip(xs, xs[1:]):
            gap = (right - WI_ISLAND_LENGTH / 2.0) - (left + WI_ISLAND_LENGTH / 2.0)
            assert gap >= 3.0

    def test_islands_stay_south_of_dock_zone(self) -> None:
        """The top island row's north face never reaches into the dock zone."""
        geo = compute_wide_industrial_geometry(_default_wide_industrial_params())
        island_zone_top = geo["depth_y"] / 2.0 - WI_END_MARGIN - WI_DOCK_DEPTH
        top_face = max(geo["island_row_y_centers"]) + WI_ISLAND_DEPTH / 2.0
        assert top_face <= island_zone_top + 1e-6


class TestWideIndustrialSDF:
    """XML validity and structure for wide_industrial SDF."""

    def test_valid_xml(self) -> None:
        sdf_str = _default_wide_industrial_sdf()
        root = _parse_sdf(sdf_str)
        assert root.tag == "sdf"
        assert root.get("version") == "1.7"

    def test_world_name(self) -> None:
        root = _parse_sdf(_default_wide_industrial_sdf())
        world = _get_world(root)
        assert world.get("name") == "wide_industrial_warehouse"

    def test_model_count(self) -> None:
        """3 aisles → 4 rows x 4 cols = 16 islands + 5 dividers + 1 ground + 4 walls = 26."""
        params = _default_wide_industrial_params()
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        models = _get_models(world)
        num_island_rows = params.num_aisles + 1
        expected_islands = num_island_rows * WI_NUM_ISLAND_COLS
        expected_dividers = WI_NUM_DOCK_BAYS - 1
        expected_total = expected_islands + expected_dividers + 5  # +ground +4 walls
        assert len(models) == expected_total

    def test_island_naming_convention(self) -> None:
        root = _parse_sdf(_default_wide_industrial_sdf())
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        assert "island_row_1_col_a" in names
        assert "island_row_4_col_d" in names

    def test_dock_divider_naming(self) -> None:
        root = _parse_sdf(_default_wide_industrial_sdf())
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        assert "dock_divider_1" in names
        assert "dock_divider_5" in names

    def test_all_models_static(self) -> None:
        root = _parse_sdf(_default_wide_industrial_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            assert m.findtext("static") == "true", f"{m.get('name')} not static"

    def test_all_models_have_collision_and_visual(self) -> None:
        root = _parse_sdf(_default_wide_industrial_sdf())
        world = _get_world(root)
        for m in _get_models(world):
            name = m.get("name")
            assert m.find(".//collision") is not None, f"{name}: missing collision"
            assert m.find(".//visual") is not None, f"{name}: missing visual"

    def test_ground_friction_matches_surface(self) -> None:
        params = WorldGenParams(
            archetype="wide_industrial", aisle_width_m=5.0, surface="dusty_concrete"
        )
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        mu, mu2 = _get_ground_friction(world)
        assert abs(mu - 0.7) < 1e-6
        assert abs(mu2 - 0.7) < 1e-6

    @pytest.mark.parametrize("num_aisles", [1, 3, 6])
    def test_parseable_for_various_aisles(self, num_aisles: int) -> None:
        params = WorldGenParams(
            archetype="wide_industrial", aisle_width_m=5.0, num_aisles=num_aisles
        )
        sdf_str = generate_sdf(params)
        root = ET.fromstring(sdf_str)
        assert root.tag == "sdf"


def _sample_obstacles() -> list[StaticObstacle]:
    return [
        StaticObstacle(
            shape="box",
            x=0.5,
            y=-4.2,
            yaw=0.7854,
            size_x=1.2,
            size_y=0.8,
            size_z=0.144,
            label="pallet",
        ),
        StaticObstacle(shape="cylinder", x=3.0, y=-0.5, radius=0.035, height=0.4, label="leg"),
    ]


class TestStaticObstacleSDF:
    """Seed obstacles must be emitted as named static models in every archetype."""

    @pytest.mark.parametrize("archetype", ["tight_aisle", "mixed_flow", "wide_industrial"])
    def test_obstacle_models_emitted(self, archetype: str) -> None:
        params = WorldGenParams(
            archetype=archetype, aisle_width_m=3.0, obstacles=_sample_obstacles()
        )
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        assert "obstacle_0_pallet" in names
        assert "obstacle_1_leg" in names

    def test_box_obstacle_pose_and_size(self) -> None:
        params = WorldGenParams(obstacles=_sample_obstacles())
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        pallet = _get_model_by_name(world, "obstacle_0_pallet")
        pose = pallet.findtext("pose").split()
        assert [float(v) for v in pose[:3]] == pytest.approx([0.5, -4.2, 0.144 / 2.0])
        assert float(pose[5]) == pytest.approx(0.7854)
        assert _parse_box_size(pallet) == pytest.approx((1.2, 0.8, 0.144))
        assert pallet.findtext("static") == "true"

    def test_cylinder_obstacle_geometry(self) -> None:
        params = WorldGenParams(obstacles=_sample_obstacles())
        root = _parse_sdf(generate_sdf(params))
        world = _get_world(root)
        leg = _get_model_by_name(world, "obstacle_1_leg")
        radius = leg.findtext(".//collision/geometry/cylinder/radius")
        length = leg.findtext(".//collision/geometry/cylinder/length")
        assert float(radius) == pytest.approx(0.035)
        assert float(length) == pytest.approx(0.4)
        x, y, z = _parse_pose(leg)
        assert (x, y, z) == pytest.approx((3.0, -0.5, 0.2))
        mu = leg.findtext(".//collision/surface/friction/ode/mu")
        assert float(mu) == pytest.approx(1.0)

    def test_no_obstacle_models_without_obstacles(self) -> None:
        root = _parse_sdf(generate_sdf(WorldGenParams()))
        world = _get_world(root)
        names = {m.get("name") for m in _get_models(world)}
        assert not any(n.startswith("obstacle_") for n in names)

    def test_obstacles_flow_from_seed(self) -> None:
        seed = _make_mock_seed(obstacles=_sample_obstacles())
        p = params_from_seed(seed)
        assert [o.label for o in p.obstacles] == ["pallet", "leg"]

    def test_obstacles_default_empty_from_seed(self) -> None:
        seed = _make_mock_seed(obstacles=None)
        p = params_from_seed(seed)
        assert p.obstacles == []
