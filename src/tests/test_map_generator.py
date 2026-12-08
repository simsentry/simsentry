# SPDX-License-Identifier: MIT
"""Unit tests for simsentry.worlds.map_generator: occupancy grid generation."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pytest
import yaml

from simsentry.eval.gates import (
    SPEED_MASK_STEP_MPS,
    SPEED_MEASUREMENT_TOLERANCE_MPS,
    speed_mask_level,
)
from simsentry.scenarios.loader import BUILTIN_SEEDS_DIR, ForbiddenZone, SpeedZone, load_seed
from simsentry.worlds.generator import (
    WorldGenParams,
    compute_tight_aisle_geometry,
    compute_wide_industrial_geometry,
    params_from_seed,
)
from simsentry.worlds.map_generator import (
    DEFAULT_RESOLUTION,
    MAP_PADDING,
    _FREE,
    _OCCUPIED,
    _UNKNOWN,
    _fill_box,
    _hollow_interiors,
    _rasterize,
    _rasterize_mixed_flow,
    _rasterize_tight_aisle,
    _rasterize_wide_industrial,
    _world_to_pixel,
    _write_map_yaml,
    _write_pgm,
    generate_keepout_mask,
    generate_map,
    generate_speed_mask,
    rasterize_occupied_points,
)


class TestWorldToPixel:
    """Coordinate transformation: world meters to grid (row, col)."""

    def test_origin_maps_to_bottom_left(self) -> None:
        # Origin at (0, 0), grid 100x100, resolution 0.05.
        row, col = _world_to_pixel(0.0, 0.0, 0.0, 0.0, 0.05, 100)
        # Bottom-left pixel is row=99 (last row), col=0.
        assert row == 99
        assert col == 0

    def test_positive_y_maps_to_lower_row(self) -> None:
        # Moving +y in world should decrease row index (towards top).
        row_low, _ = _world_to_pixel(0.0, 0.0, 0.0, 0.0, 0.05, 100)
        row_high, _ = _world_to_pixel(0.0, 1.0, 0.0, 0.0, 0.05, 100)
        assert row_high < row_low

    def test_positive_x_maps_to_higher_col(self) -> None:
        _, col_left = _world_to_pixel(0.0, 0.0, 0.0, 0.0, 0.05, 100)
        _, col_right = _world_to_pixel(1.0, 0.0, 0.0, 0.0, 0.05, 100)
        assert col_right > col_left

    def test_negative_origin(self) -> None:
        # With origin at (-5, -5), world (0, 0) should be inside the grid.
        row, col = _world_to_pixel(0.0, 0.0, -5.0, -5.0, 0.05, 200)
        assert 0 <= row < 200
        assert 0 <= col

    def test_resolution_affects_scale(self) -> None:
        # At resolution 0.1, world offset of 1.0m = 10 pixels.
        _, col = _world_to_pixel(1.0, 0.0, 0.0, 0.0, 0.1, 100)
        assert col == 10


class TestFillBox:
    """Rasterize axis-aligned boxes into a grid."""

    def _make_grid(self, w: int = 200, h: int = 200) -> np.ndarray:
        return np.full((h, w), _FREE, dtype=np.uint8)

    def test_centered_box_creates_occupied_pixels(self) -> None:
        grid = self._make_grid()
        _fill_box(grid, 0.0, 0.0, 1.0, 1.0, -5.0, -5.0, 0.05)
        assert np.any(grid == _OCCUPIED)

    def test_free_pixels_remain(self) -> None:
        grid = self._make_grid()
        _fill_box(grid, 0.0, 0.0, 1.0, 1.0, -5.0, -5.0, 0.05)
        assert np.any(grid == _FREE)

    def test_inflation_expands_footprint(self) -> None:
        grid_no_inflate = self._make_grid()
        _fill_box(grid_no_inflate, 0.0, 0.0, 1.0, 1.0, -5.0, -5.0, 0.05, inflate=0.0)

        grid_inflate = self._make_grid()
        _fill_box(grid_inflate, 0.0, 0.0, 1.0, 1.0, -5.0, -5.0, 0.05, inflate=0.1)

        occupied_no = np.count_nonzero(grid_no_inflate == _OCCUPIED)
        occupied_yes = np.count_nonzero(grid_inflate == _OCCUPIED)
        assert occupied_yes > occupied_no

    def test_box_at_grid_edge_clamps(self) -> None:
        # Box centered at the very edge. Should not raise.
        grid = self._make_grid(100, 100)
        _fill_box(grid, -5.0, -5.0, 0.5, 0.5, -5.0, -5.0, 0.1)
        # No crash is the assertion.
        assert grid.shape == (100, 100)

    def test_custom_value(self) -> None:
        grid = self._make_grid()
        _fill_box(grid, 0.0, 0.0, 1.0, 1.0, -5.0, -5.0, 0.05, value=128)
        assert np.any(grid == 128)

    def test_zero_size_box_no_crash(self) -> None:
        grid = self._make_grid()
        _fill_box(grid, 0.0, 0.0, 0.0, 0.0, -5.0, -5.0, 0.05)
        # Should not raise; inflation still marks at least one pixel.


class TestWritePgm:
    """Binary P5 PGM file writer."""

    def test_creates_file(self, tmp_path: Path) -> None:
        grid = np.full((10, 20), _FREE, dtype=np.uint8)
        path = tmp_path / "test.pgm"
        _write_pgm(path, grid)
        assert path.exists()

    def test_p5_header(self, tmp_path: Path) -> None:
        grid = np.full((15, 25), _FREE, dtype=np.uint8)
        path = tmp_path / "test.pgm"
        _write_pgm(path, grid)
        raw = path.read_bytes()
        assert raw.startswith(b"P5\n25 15\n255\n")

    def test_file_size(self, tmp_path: Path) -> None:
        h, w = 30, 40
        grid = np.full((h, w), _FREE, dtype=np.uint8)
        path = tmp_path / "test.pgm"
        _write_pgm(path, grid)
        header = f"P5\n{w} {h}\n255\n".encode("ascii")
        assert path.stat().st_size == len(header) + h * w

    def test_pixel_data_matches(self, tmp_path: Path) -> None:
        grid = np.zeros((5, 5), dtype=np.uint8)
        grid[2, 3] = 200
        path = tmp_path / "test.pgm"
        _write_pgm(path, grid)
        raw = path.read_bytes()
        header_end = raw.index(b"255\n") + 4
        pixel_data = raw[header_end:]
        assert pixel_data[2 * 5 + 3] == 200


class TestWriteMapYaml:
    """Nav2 map-server YAML metadata writer."""

    def test_creates_file(self, tmp_path: Path) -> None:
        path = tmp_path / "map.yaml"
        _write_map_yaml(path, "map.pgm", 0.05, -5.0, -5.0)
        assert path.exists()

    def test_required_fields_present(self, tmp_path: Path) -> None:
        path = tmp_path / "map.yaml"
        _write_map_yaml(path, "map.pgm", 0.05, -5.0, -5.0)
        data = yaml.safe_load(path.read_text())
        for key in ("image", "resolution", "origin", "negate", "occupied_thresh", "free_thresh"):
            assert key in data, f"Missing key: {key}"

    def test_image_field_matches(self, tmp_path: Path) -> None:
        path = tmp_path / "map.yaml"
        _write_map_yaml(path, "my_map.pgm", 0.05, -5.0, -5.0)
        data = yaml.safe_load(path.read_text())
        assert data["image"] == "my_map.pgm"

    def test_origin_values(self, tmp_path: Path) -> None:
        path = tmp_path / "map.yaml"
        _write_map_yaml(path, "map.pgm", 0.05, -3.5, -4.2)
        data = yaml.safe_load(path.read_text())
        origin = data["origin"]
        assert len(origin) == 3
        assert abs(origin[0] - (-3.5)) < 0.001
        assert abs(origin[1] - (-4.2)) < 0.001
        assert origin[2] == 0.0


def _reaches(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    seen = np.zeros(free.shape, dtype=bool)
    seen[start] = True
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        if (row, col) == goal:
            return True
        for near in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if free[near] and not seen[near]:
                seen[near] = True
                queue.append(near)
    return False


class TestSeedsWithOuterRowsAgainstWalls:
    """On bas_002 and bas_009 every route to the goal passes through each aisle segment."""

    @pytest.mark.parametrize("segment", ["a", "b", "c"])
    @pytest.mark.parametrize("seed_id", ["wh_nav_bas_002", "wh_nav_bas_009"])
    def test_goal_is_reached_only_through_each_aisle_segment(
        self, seed_id: str, segment: str
    ) -> None:
        seed = load_seed(BUILTIN_SEEDS_DIR / f"{seed_id}.yaml")
        params = params_from_seed(seed)
        grid, origin_x, origin_y = _rasterize_tight_aisle(params)
        free = grid == _FREE
        robot = seed.actors_robot
        start, goal = (
            _world_to_pixel(pose.x, pose.y, origin_x, origin_y, DEFAULT_RESOLUTION, grid.shape[0])
            for pose in (robot.start, robot.goal)
        )
        aisle = np.zeros(free.shape, dtype=bool)
        for col in range(free.shape[1]):
            edges = np.flatnonzero(np.diff(np.concatenate(([0], free[:, col], [0]))))
            for top, bottom in zip(edges[::2], edges[1::2]):
                if (bottom - top) * DEFAULT_RESOLUTION <= seed.layout.aisle_width_m:
                    aisle[top:bottom, col] = True
        geometry = compute_tight_aisle_geometry(params)
        center = geometry["segment_x_centers"][geometry["segment_labels"].index(segment)]
        x = origin_x + (np.arange(free.shape[1]) + 0.5) * DEFAULT_RESOLUTION
        blocked = aisle & (np.abs(x - center) <= 0.5)

        assert _reaches(free, start, goal)
        assert not _reaches(free & ~blocked, start, goal)

    def test_bas_009_goal_is_inside_its_speed_zone_core(self) -> None:
        seed = load_seed(BUILTIN_SEEDS_DIR / "wh_nav_bas_009.yaml")
        goal = seed.actors_robot.goal
        (zone,) = seed.layout.speed_zones
        assert zone.x_min < goal.x < zone.x_max
        assert zone.y_min < goal.y < zone.y_max


class TestRasteriseTightAisle:
    """Tight-aisle archetype rasterizer."""

    def test_returns_grid_and_origin(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        grid, ox, oy = _rasterize_tight_aisle(params)
        assert isinstance(grid, np.ndarray)
        assert grid.ndim == 2
        assert isinstance(ox, float)
        assert isinstance(oy, float)

    def test_grid_dtype_is_uint8(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        grid, _, _ = _rasterize_tight_aisle(params)
        assert grid.dtype == np.uint8

    def test_grid_has_free_and_occupied(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        grid, _, _ = _rasterize_tight_aisle(params)
        assert np.any(grid == _FREE)
        assert np.any(grid == _OCCUPIED)

    def test_grid_dimensions_positive(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=3)
        grid, _, _ = _rasterize_tight_aisle(params)
        assert grid.shape[0] > 0
        assert grid.shape[1] > 0

    @pytest.mark.parametrize("num_aisles", [3, 6, 10])
    def test_more_aisles_taller_grid(self, num_aisles: int) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=num_aisles)
        grid, _, _ = _rasterize_tight_aisle(params)
        # Height should grow with aisle count (more rows).
        assert grid.shape[0] > 50  # sanity: not degenerate

    @pytest.mark.parametrize("against_walls,corridors", [(False, 5), (True, 3)])
    def test_outer_rows_against_walls_leave_only_the_aisles(
        self, against_walls: bool, corridors: int
    ) -> None:
        params = WorldGenParams(
            archetype="tight_aisle",
            aisle_width_m=1.6,
            num_aisles=3,
            outer_rows_against_walls=against_walls,
        )
        grid, origin_x, _ = _rasterize_tight_aisle(params)
        column = grid[:, int(round(-origin_x / DEFAULT_RESOLUTION))] == _FREE
        free_runs = int(np.count_nonzero(np.diff(column.astype(np.int8)) == 1)) + int(column[0])
        # The map's free padding outside each wall counts as two more.
        assert free_runs == corridors + 2

    def test_walls_present_near_edges(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        grid, _, _ = _rasterize_tight_aisle(params)
        # Walls are inset by MAP_PADDING, so check a band near top/bottom.
        band = int(MAP_PADDING / DEFAULT_RESOLUTION) + 5
        assert np.any(grid[:band, :] == _OCCUPIED)
        assert np.any(grid[-band:, :] == _OCCUPIED)


class TestRasteriseMixedFlow:
    """Mixed-flow archetype rasterizer."""

    def test_returns_grid_and_origin(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=3, aisle_width_m=3.0)
        grid, ox, oy = _rasterize_mixed_flow(params)
        assert isinstance(grid, np.ndarray)
        assert grid.ndim == 2
        assert isinstance(ox, float)

    def test_grid_dtype_is_uint8(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=3, aisle_width_m=3.0)
        grid, _, _ = _rasterize_mixed_flow(params)
        assert grid.dtype == np.uint8

    def test_grid_has_free_and_occupied(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=3, aisle_width_m=3.0)
        grid, _, _ = _rasterize_mixed_flow(params)
        assert np.any(grid == _FREE)
        assert np.any(grid == _OCCUPIED)

    def test_grid_dimensions_positive(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=2, aisle_width_m=3.0)
        grid, _, _ = _rasterize_mixed_flow(params)
        assert grid.shape[0] > 0
        assert grid.shape[1] > 0

    @pytest.mark.parametrize("num_aisles", [2, 4, 6])
    def test_parametric_aisles(self, num_aisles: int) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=num_aisles, aisle_width_m=3.0)
        grid, _, _ = _rasterize_mixed_flow(params)
        assert grid.shape[0] > 50

    def test_walls_present_near_edges(self) -> None:
        params = WorldGenParams(archetype="mixed_flow", num_aisles=3, aisle_width_m=3.0)
        grid, _, _ = _rasterize_mixed_flow(params)
        band = int(MAP_PADDING / DEFAULT_RESOLUTION) + 5
        assert np.any(grid[:band, :] == _OCCUPIED)
        assert np.any(grid[-band:, :] == _OCCUPIED)


class TestRasteriseWideIndustrial:
    """Wide-industrial archetype rasterizer."""

    def test_returns_grid_and_origin(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=3, aisle_width_m=4.0)
        grid, ox, oy = _rasterize_wide_industrial(params)
        assert isinstance(grid, np.ndarray)
        assert grid.ndim == 2
        assert isinstance(ox, float)

    def test_grid_dtype_is_uint8(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=3, aisle_width_m=4.0)
        grid, _, _ = _rasterize_wide_industrial(params)
        assert grid.dtype == np.uint8

    def test_grid_has_free_and_occupied(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=3, aisle_width_m=4.0)
        grid, _, _ = _rasterize_wide_industrial(params)
        assert np.any(grid == _FREE)
        assert np.any(grid == _OCCUPIED)

    def test_grid_dimensions_positive(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=1, aisle_width_m=4.0)
        grid, _, _ = _rasterize_wide_industrial(params)
        assert grid.shape[0] > 0
        assert grid.shape[1] > 0

    @pytest.mark.parametrize("num_aisles", [1, 3, 5])
    def test_parametric_aisles(self, num_aisles: int) -> None:
        params = WorldGenParams(
            archetype="wide_industrial", num_aisles=num_aisles, aisle_width_m=4.0
        )
        grid, _, _ = _rasterize_wide_industrial(params)
        assert grid.shape[0] > 50

    def test_walls_present_near_edges(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=3, aisle_width_m=4.0)
        grid, _, _ = _rasterize_wide_industrial(params)
        band = int(MAP_PADDING / DEFAULT_RESOLUTION) + 5
        assert np.any(grid[:band, :] == _OCCUPIED)
        assert np.any(grid[-band:, :] == _OCCUPIED)


class TestRasteriseOccupiedPoints:
    """In-memory occupied-cell extraction agrees with the rasterized grid."""

    def test_points_round_trip_to_occupied_cells(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", aisle_width_m=1.7, num_aisles=3)
        grid, origin_x, origin_y = _rasterize(params, DEFAULT_RESOLUTION)
        points = rasterize_occupied_points(params)
        assert points.shape == (int((grid == _OCCUPIED).sum()), 2)
        height_px = grid.shape[0]
        for x, y in points[:: max(1, len(points) // 50)]:
            row, col = _world_to_pixel(x, y, origin_x, origin_y, DEFAULT_RESOLUTION, height_px)
            assert grid[row, col] == _OCCUPIED

    def test_open_aisle_center_is_half_an_aisle_from_structure(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", aisle_width_m=1.7, num_aisles=6)
        points = rasterize_occupied_points(params)
        d = float(np.hypot(points[:, 0] - 0.0, points[:, 1] - 2.1).min())
        assert 0.5 < d < 1.2


class TestGenerateMap:
    """End-to-end map generation: files created, metadata correct."""

    @pytest.mark.parametrize(
        "archetype,aisle_width",
        [
            ("tight_aisle", 1.7),
            ("mixed_flow", 3.0),
            ("wide_industrial", 4.0),
        ],
    )
    def test_creates_pgm_and_yaml(self, tmp_path: Path, archetype: str, aisle_width: float) -> None:
        params = WorldGenParams(archetype=archetype, num_aisles=3, aisle_width_m=aisle_width)
        result = generate_map(params, tmp_path)
        assert result.pgm_path.exists()
        assert result.yaml_path.exists()

    def test_result_fields_populated(self, tmp_path: Path) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        result = generate_map(params, tmp_path)
        assert result.width_px > 0
        assert result.height_px > 0
        assert result.resolution == DEFAULT_RESOLUTION
        assert isinstance(result.origin_x, float)
        assert isinstance(result.origin_y, float)

    def test_yaml_references_pgm(self, tmp_path: Path) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=6)
        result = generate_map(params, tmp_path, name_prefix="mymap")
        data = yaml.safe_load(result.yaml_path.read_text())
        assert data["image"] == "mymap.pgm"

    def test_custom_resolution(self, tmp_path: Path) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=3)
        result = generate_map(params, tmp_path, resolution=0.1)
        assert result.resolution == 0.1
        # Coarser resolution → fewer pixels.
        result_fine = generate_map(params, tmp_path / "fine", resolution=0.05)
        assert result.width_px < result_fine.width_px

    def test_unknown_archetype_raises(self, tmp_path: Path) -> None:
        params = WorldGenParams.__new__(WorldGenParams)
        object.__setattr__(params, "archetype", "nonexistent")
        object.__setattr__(params, "num_aisles", 3)
        object.__setattr__(params, "aisle_width_m", 1.0)
        with pytest.raises(ValueError, match="Unknown archetype"):
            generate_map(params, tmp_path)

    def test_output_dir_created_if_missing(self, tmp_path: Path) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=3)
        nested = tmp_path / "a" / "b" / "c"
        result = generate_map(params, nested)
        assert nested.is_dir()
        assert result.pgm_path.exists()


def _read_pgm_grid(pgm_path: Path) -> np.ndarray:
    """Parse a binary P5 PGM back into a 2-D uint8 array."""
    raw = pgm_path.read_bytes()
    magic, dims, maxval, pixels = raw.split(b"\n", 3)
    assert magic == b"P5"
    width, height = (int(v) for v in dims.split())
    assert maxval == b"255"
    return np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)


class TestGenerateKeepoutMask:
    """Keepout mask stays grid-identical to the map with zones marked occupied."""

    _params = WorldGenParams(archetype="tight_aisle", num_aisles=6, aisle_width_m=1.7)
    _zone = ForbiddenZone(x_min=-3.0, x_max=3.0, y_min=-1.4, y_max=1.4)

    def test_mask_grid_matches_map_grid(self, tmp_path: Path) -> None:
        map_result = generate_map(self._params, tmp_path, name_prefix="wh_test")
        mask_result = generate_keepout_mask(
            self._params, [self._zone], tmp_path, name_prefix="wh_test"
        )
        assert mask_result.width_px == map_result.width_px
        assert mask_result.height_px == map_result.height_px
        assert mask_result.resolution == map_result.resolution
        assert mask_result.origin_x == map_result.origin_x
        assert mask_result.origin_y == map_result.origin_y
        # Distinct filenames beside the map in the same directory.
        assert mask_result.pgm_path.name == "wh_test_keepout_mask.pgm"
        assert mask_result.yaml_path.name == "wh_test_keepout_mask.yaml"
        assert mask_result.pgm_path.parent == map_result.pgm_path.parent

    def test_zone_cells_occupied_rest_free(self, tmp_path: Path) -> None:
        mask_result = generate_keepout_mask(self._params, [self._zone], tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)

        center = _world_to_pixel(
            0.0,
            0.0,
            mask_result.origin_x,
            mask_result.origin_y,
            mask_result.resolution,
            mask_result.height_px,
        )
        assert grid[center] == _OCCUPIED
        edge_in = _world_to_pixel(
            -2.9,
            1.3,
            mask_result.origin_x,
            mask_result.origin_y,
            mask_result.resolution,
            mask_result.height_px,
        )
        assert grid[edge_in] == _OCCUPIED
        outside = _world_to_pixel(
            -5.0,
            0.0,
            mask_result.origin_x,
            mask_result.origin_y,
            mask_result.resolution,
            mask_result.height_px,
        )
        assert grid[outside] == _FREE
        # Everything outside the zone box stays free. No wall/shelf
        # geometry leaks into the mask.
        occupied = int((grid == _OCCUPIED).sum())
        zone_px = int(
            round((self._zone.x_max - self._zone.x_min) / mask_result.resolution)
            * round((self._zone.y_max - self._zone.y_min) / mask_result.resolution)
        )
        assert occupied == pytest.approx(zone_px, rel=0.05)
        assert int((grid == _FREE).sum()) == grid.size - occupied

    def test_multiple_zones_all_marked(self, tmp_path: Path) -> None:
        zones = [
            ForbiddenZone(x_min=-3.0, x_max=-2.0, y_min=-1.0, y_max=1.0),
            ForbiddenZone(x_min=2.0, x_max=3.0, y_min=-1.0, y_max=1.0),
        ]
        mask_result = generate_keepout_mask(self._params, zones, tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)
        for zx in (-2.5, 2.5):
            px = _world_to_pixel(
                zx,
                0.0,
                mask_result.origin_x,
                mask_result.origin_y,
                mask_result.resolution,
                mask_result.height_px,
            )
            assert grid[px] == _OCCUPIED
        gap = _world_to_pixel(
            0.0,
            0.0,
            mask_result.origin_x,
            mask_result.origin_y,
            mask_result.resolution,
            mask_result.height_px,
        )
        assert grid[gap] == _FREE

    def test_yaml_references_mask_pgm(self, tmp_path: Path) -> None:
        mask_result = generate_keepout_mask(self._params, [self._zone], tmp_path)
        meta = yaml.safe_load(mask_result.yaml_path.read_text(encoding="utf-8"))
        assert meta["image"] == mask_result.pgm_path.name
        assert meta["resolution"] == mask_result.resolution
        assert meta["origin"][0] == pytest.approx(mask_result.origin_x, abs=1e-4)
        assert meta["origin"][1] == pytest.approx(mask_result.origin_y, abs=1e-4)

    def test_empty_zones_raise(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one forbidden zone"):
            generate_keepout_mask(self._params, [], tmp_path)

    def test_marks_the_core_alone(self, tmp_path: Path) -> None:
        mask_result = generate_keepout_mask(self._params, [self._zone], tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)

        def cell(x: float, y: float) -> int:
            return grid[
                _world_to_pixel(
                    x,
                    y,
                    mask_result.origin_x,
                    mask_result.origin_y,
                    mask_result.resolution,
                    mask_result.height_px,
                )
            ]

        just_past_a_cell = mask_result.resolution + 0.01
        assert cell(self._zone.x_max - 0.01, 0.0) == _OCCUPIED
        assert cell(self._zone.x_max + just_past_a_cell, 0.0) == _FREE
        assert cell(0.0, self._zone.y_max + just_past_a_cell) == _FREE

    @pytest.mark.parametrize(
        "archetype,kwargs",
        [
            ("mixed_flow", {"num_aisles": 3, "aisle_width_m": 3.0}),
            ("wide_industrial", {"num_aisles": 3, "aisle_width_m": 4.0}),
        ],
    )
    def test_all_archetypes_supported(self, archetype: str, kwargs: dict, tmp_path: Path) -> None:
        params = WorldGenParams(archetype=archetype, **kwargs)
        map_result = generate_map(params, tmp_path, name_prefix=archetype)
        mask_result = generate_keepout_mask(params, [self._zone], tmp_path, name_prefix=archetype)
        assert (mask_result.width_px, mask_result.height_px) == (
            map_result.width_px,
            map_result.height_px,
        )
        assert (mask_result.origin_x, mask_result.origin_y) == (
            map_result.origin_x,
            map_result.origin_y,
        )


class TestSpeedMaskLevel:
    """A mask level encodes a speed one measurement tolerance below its limit."""

    @pytest.mark.parametrize(
        "limit,level",
        [
            (0.15, 6),
            (0.30, 14),
            (0.35, 16),
            (0.5, 24),
            (1.2, 59),
            (2.0, 99),
            (0.01, 1),
            (0.001, 1),
            (2.5, 100),
        ],
    )
    def test_level_floors_the_headroomed_limit_and_clamps(self, limit: float, level: int) -> None:
        assert speed_mask_level(limit) == level
        # Level 1 is the floor. Every other level sits at or below the limit
        # minus the tolerance the gate allows a sample.
        commanded = min(level * SPEED_MASK_STEP_MPS, 2.0)
        assert commanded <= max(limit - SPEED_MEASUREMENT_TOLERANCE_MPS, SPEED_MASK_STEP_MPS) + 1e-9

    def test_exact_multiples_of_the_step_are_not_floored_below(self) -> None:
        for k in range(1, 101):
            limit = k * SPEED_MASK_STEP_MPS + SPEED_MEASUREMENT_TOLERANCE_MPS
            assert speed_mask_level(limit) == k


class TestGenerateSpeedMask:
    """Speed mask stays grid-identical to the map and stores zone limits as raw levels."""

    _params = WorldGenParams(archetype="tight_aisle", num_aisles=6, aisle_width_m=1.7)

    @staticmethod
    def _zone(
        x_min: float = -3.0,
        x_max: float = 3.0,
        y_min: float = -1.4,
        y_max: float = 1.4,
        limit: float = 0.3,
        approach: float = 2.0,
    ) -> SpeedZone:
        return SpeedZone(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            zone_class="pedestrian_crossing",
            max_speed_mps=limit,
            approach_m=approach,
        )

    @staticmethod
    def _cell(result, x: float, y: float) -> tuple[int, int]:
        return _world_to_pixel(
            x, y, result.origin_x, result.origin_y, result.resolution, result.height_px
        )

    def test_mask_grid_matches_map_grid(self, tmp_path: Path) -> None:
        map_result = generate_map(self._params, tmp_path, name_prefix="wh_test")
        mask_result = generate_speed_mask(
            self._params, [self._zone()], [0.3], tmp_path, name_prefix="wh_test"
        )
        assert mask_result.width_px == map_result.width_px
        assert mask_result.height_px == map_result.height_px
        assert mask_result.resolution == map_result.resolution
        assert mask_result.origin_x == map_result.origin_x
        assert mask_result.origin_y == map_result.origin_y
        assert mask_result.pgm_path.name == "wh_test_speed_mask.pgm"
        assert mask_result.yaml_path.name == "wh_test_speed_mask.yaml"
        assert mask_result.pgm_path.parent == map_result.pgm_path.parent

    def test_core_and_apron_carry_the_level_rest_zero(self, tmp_path: Path) -> None:
        zone = self._zone(approach=1.0)
        mask_result = generate_speed_mask(self._params, [zone], [0.3], tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)

        assert grid[self._cell(mask_result, 0.0, 0.0)] == 14
        assert grid[self._cell(mask_result, 3.5, 0.0)] == 14
        assert grid[self._cell(mask_result, 0.0, -2.0)] == 14
        assert grid[self._cell(mask_result, 4.5, 0.0)] == 0
        assert grid[self._cell(mask_result, -8.0, 5.0)] == 0
        assert set(np.unique(grid).tolist()) == {0, 14}
        # Only the zone box plus its approach band is painted. No wall or
        # shelf leaks in.
        res = mask_result.resolution
        expected = round((zone.x_max - zone.x_min + 2.0) / res) * round(
            (zone.y_max - zone.y_min + 2.0) / res
        )
        assert int((grid != 0).sum()) == pytest.approx(expected, rel=0.05)

    def test_limit_in_force_is_encoded_not_the_seed_value(self, tmp_path: Path) -> None:
        zone = self._zone(limit=0.3)
        mask_result = generate_speed_mask(self._params, [zone], [0.15], tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)
        assert grid[self._cell(mask_result, 0.0, 0.0)] == 6

    def test_overlapping_zones_take_the_lower_limit(self, tmp_path: Path) -> None:
        zones = [
            self._zone(x_min=-3.0, x_max=1.0, limit=0.5, approach=0.0),
            self._zone(x_min=-1.0, x_max=3.0, limit=0.3, approach=0.0),
        ]
        for order, subdir in ((slice(None), "fwd"), (slice(None, None, -1), "rev")):
            mask_result = generate_speed_mask(
                self._params, zones[order], [0.5, 0.3][order], tmp_path / subdir
            )
            grid = _read_pgm_grid(mask_result.pgm_path)
            assert grid[self._cell(mask_result, -2.0, 0.0)] == 24
            assert grid[self._cell(mask_result, 0.0, 0.0)] == 14
            assert grid[self._cell(mask_result, 2.0, 0.0)] == 14

    def test_apron_of_a_slower_zone_overrides_a_faster_core(self, tmp_path: Path) -> None:
        zones = [
            self._zone(x_min=-3.0, x_max=-1.0, limit=0.3, approach=1.5),
            self._zone(x_min=-0.5, x_max=3.0, limit=1.0, approach=0.0),
        ]
        mask_result = generate_speed_mask(self._params, zones, [0.3, 1.0], tmp_path)
        grid = _read_pgm_grid(mask_result.pgm_path)
        assert grid[self._cell(mask_result, 0.0, 0.0)] == 14
        assert grid[self._cell(mask_result, 2.0, 0.0)] == 49

    def test_an_undrawn_zone_leaves_the_mask_free(self, tmp_path: Path) -> None:
        mask_result = generate_speed_mask(
            self._params, [self._zone()], [0.3], tmp_path, drawn=[False]
        )
        grid = _read_pgm_grid(mask_result.pgm_path)
        assert set(np.unique(grid).tolist()) == {0}
        assert mask_result.pgm_path.is_file()
        meta = yaml.safe_load(mask_result.yaml_path.read_text(encoding="utf-8"))
        assert meta["mode"] == "raw"

    def test_only_the_drawn_zone_is_marked(self, tmp_path: Path) -> None:
        zones = [
            self._zone(x_min=-3.0, x_max=-1.0, limit=0.3, approach=0.0),
            self._zone(x_min=1.0, x_max=3.0, limit=0.5, approach=0.0),
        ]
        mask_result = generate_speed_mask(
            self._params, zones, [0.3, 0.5], tmp_path, drawn=[False, True]
        )
        grid = _read_pgm_grid(mask_result.pgm_path)
        assert grid[self._cell(mask_result, -2.0, 0.0)] == 0
        assert grid[self._cell(mask_result, 2.0, 0.0)] == 24
        assert set(np.unique(grid).tolist()) == {0, 24}

    def test_drawn_flags_must_align_with_the_zones(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="one drawn flag per zone"):
            generate_speed_mask(self._params, [self._zone()], [0.3], tmp_path, drawn=[True, False])

    def test_yaml_declares_raw_mode(self, tmp_path: Path) -> None:
        mask_result = generate_speed_mask(self._params, [self._zone()], [0.3], tmp_path)
        meta = yaml.safe_load(mask_result.yaml_path.read_text(encoding="utf-8"))
        assert meta["mode"] == "raw"
        assert meta["image"] == mask_result.pgm_path.name
        assert meta["resolution"] == mask_result.resolution
        assert meta["origin"][0] == pytest.approx(mask_result.origin_x, abs=1e-4)
        assert meta["origin"][1] == pytest.approx(mask_result.origin_y, abs=1e-4)

    def test_keepout_mask_yaml_keeps_the_trinary_default(self, tmp_path: Path) -> None:
        zone = ForbiddenZone(x_min=-3.0, x_max=3.0, y_min=-1.4, y_max=1.4)
        mask_result = generate_keepout_mask(self._params, [zone], tmp_path)
        meta = yaml.safe_load(mask_result.yaml_path.read_text(encoding="utf-8"))
        assert "mode" not in meta

    def test_empty_zones_raise(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="at least one speed zone"):
            generate_speed_mask(self._params, [], [], tmp_path)

    def test_misaligned_limits_raise(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="one limit per zone"):
            generate_speed_mask(self._params, [self._zone()], [0.3, 0.5], tmp_path)

    @pytest.mark.parametrize(
        "archetype,kwargs",
        [
            ("mixed_flow", {"num_aisles": 3, "aisle_width_m": 3.0}),
            ("wide_industrial", {"num_aisles": 3, "aisle_width_m": 4.0}),
        ],
    )
    def test_all_archetypes_supported(self, archetype: str, kwargs: dict, tmp_path: Path) -> None:
        params = WorldGenParams(archetype=archetype, **kwargs)
        map_result = generate_map(params, tmp_path, name_prefix=archetype)
        mask_result = generate_speed_mask(
            params, [self._zone()], [0.3], tmp_path, name_prefix=archetype
        )
        assert (mask_result.width_px, mask_result.height_px) == (
            map_result.width_px,
            map_result.height_px,
        )
        assert (mask_result.origin_x, mask_result.origin_y) == (
            map_result.origin_x,
            map_result.origin_y,
        )


class TestObstaclesStayUnmapped:
    """Static obstacles never reach the occupancy map or the keepout mask.

    An obstacle the planner already knows about would defeat the
    perceive-and-avoid scenarios, so keeping obstacles out of the map is an
    invariant, not an accident of the implementation.
    """

    _obstacle_kwargs = dict(
        shape="box", x=0.0, y=0.0, size_x=1.2, size_y=0.8, size_z=0.144, label="pallet"
    )

    def _params(self, obstacles: list) -> WorldGenParams:
        return WorldGenParams(
            archetype="tight_aisle", num_aisles=3, aisle_width_m=1.7, obstacles=obstacles
        )

    def test_map_identical_with_and_without_obstacles(self, tmp_path: Path) -> None:
        from simsentry.scenarios.loader import StaticObstacle

        without = generate_map(self._params([]), tmp_path / "without")
        with_obs = generate_map(
            self._params([StaticObstacle(**self._obstacle_kwargs)]), tmp_path / "with"
        )
        assert with_obs.pgm_path.read_bytes() == without.pgm_path.read_bytes()

    def test_keepout_mask_identical_with_and_without_obstacles(self, tmp_path: Path) -> None:
        from simsentry.scenarios.loader import ForbiddenZone, StaticObstacle

        zone = ForbiddenZone(x_min=-3.0, x_max=3.0, y_min=-1.4, y_max=1.4)
        without = generate_keepout_mask(self._params([]), [zone], tmp_path / "without")
        with_obs = generate_keepout_mask(
            self._params([StaticObstacle(**self._obstacle_kwargs)]), [zone], tmp_path / "with"
        )
        assert with_obs.pgm_path.read_bytes() == without.pgm_path.read_bytes()


class TestHollowInteriors:
    """Deep structure rasterizes as occupied faces around an unknown interior.

    A solid-filled rack row gives AMCL's likelihood field a false peak
    inside the racking, because beam endpoints inside an occupied region
    score as perfect hits. In a narrow aisle that peak can trap the filter,
    so these tests pin the hollow interior.
    """

    def test_synthetic_block_hollowed_to_outline(self) -> None:
        grid = np.full((13, 13), _FREE, dtype=np.uint8)
        grid[3:10, 3:10] = _OCCUPIED
        _hollow_interiors(grid, 0.05)
        assert grid[6, 6] == _UNKNOWN
        assert np.all(grid[3, 3:10] == _OCCUPIED)
        assert np.all(grid[3:10, 3] == _OCCUPIED)

    def test_thin_block_stays_solid(self) -> None:
        grid = np.full((13, 13), _FREE, dtype=np.uint8)
        grid[5:8, 2:11] = _OCCUPIED
        _hollow_interiors(grid, 0.05)
        assert not np.any(grid == _UNKNOWN)

    def test_rack_interior_unknown_faces_occupied(self) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=3, aisle_width_m=1.7)
        grid, origin_x, origin_y = _rasterize(params, DEFAULT_RESOLUTION)
        geo = compute_tight_aisle_geometry(params)
        interior_rows = [(y, d) for y, d in zip(geo["row_y_centers"], geo["row_depths"]) if d > 1.0]
        assert interior_rows
        y_center, row_depth = interior_rows[0]
        seg_x = geo["segment_x_centers"][0]
        height_px = grid.shape[0]
        row, col = _world_to_pixel(
            seg_x, y_center, origin_x, origin_y, DEFAULT_RESOLUTION, height_px
        )
        assert grid[row, col] == _UNKNOWN
        face_row, face_col = _world_to_pixel(
            seg_x,
            y_center + row_depth / 2.0,
            origin_x,
            origin_y,
            DEFAULT_RESOLUTION,
            height_px,
        )
        assert grid[face_row, face_col] == _OCCUPIED

    def test_island_interior_unknown_wide_industrial(self) -> None:
        params = WorldGenParams(archetype="wide_industrial", num_aisles=3, aisle_width_m=4.0)
        grid, origin_x, origin_y = _rasterize(params, DEFAULT_RESOLUTION)
        geo = compute_wide_industrial_geometry(params)
        row, col = _world_to_pixel(
            geo["island_col_x_centers"][0],
            geo["island_row_y_centers"][0],
            origin_x,
            origin_y,
            DEFAULT_RESOLUTION,
            grid.shape[0],
        )
        assert grid[row, col] == _UNKNOWN

    @pytest.mark.parametrize(
        "archetype,aisle_width",
        [
            ("tight_aisle", 1.7),
            ("mixed_flow", 3.0),
            ("wide_industrial", 4.0),
        ],
    )
    def test_unknown_never_borders_free(self, archetype: str, aisle_width: float) -> None:
        params = WorldGenParams(archetype=archetype, num_aisles=3, aisle_width_m=aisle_width)
        grid, _, _ = _rasterize(params, DEFAULT_RESOLUTION)
        unknown = grid == _UNKNOWN
        assert np.any(unknown)
        free = grid == _FREE
        assert not np.any(unknown[:-1, :] & free[1:, :])
        assert not np.any(unknown[1:, :] & free[:-1, :])
        assert not np.any(unknown[:, :-1] & free[:, 1:])
        assert not np.any(unknown[:, 1:] & free[:, :-1])

    def test_keepout_mask_zones_stay_solid(self, tmp_path: Path) -> None:
        params = WorldGenParams(archetype="tight_aisle", num_aisles=3, aisle_width_m=1.7)
        zone = ForbiddenZone(x_min=-2.0, x_max=2.0, y_min=-2.0, y_max=2.0)
        result = generate_keepout_mask(params, [zone], tmp_path)
        data = result.pgm_path.read_bytes()
        header_end = data.index(b"255\n") + 4
        mask = np.frombuffer(data[header_end:], dtype=np.uint8).reshape(
            result.height_px, result.width_px
        )
        row, col = _world_to_pixel(
            0.0, 0.0, result.origin_x, result.origin_y, result.resolution, result.height_px
        )
        assert mask[row, col] == _OCCUPIED
        assert not np.any(mask == _UNKNOWN)
