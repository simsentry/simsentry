# SPDX-License-Identifier: MIT
"""Nav2-compatible occupancy-grid map generator for SimSentry.

Rasterizes the same warehouse geometry produced by
:mod:`simsentry.worlds.generator` into a 2-D occupancy grid stored as
a PGM image + YAML metadata pair. The output is directly consumable
by ``nav2_map_server`` via the ``map:=`` launch argument.

This module deliberately reuses the geometry constants and layout
computations from :mod:`~simsentry.worlds.generator` so that the map
and the SDF world are always in agreement.

Seed-authored static obstacles (``layout.obstacles``) are deliberately
**not** rasterized: a pallet left in an aisle is not on the facility
map. The robot must perceive it through its sensors.

Deep storage structure (rack rows, block-storage islands) is rasterized
as an occupied face outline around an unknown interior, the same shape a
SLAM-built map of the facility would record; see :data:`_FACE_DEPTH`.

Typical usage from the runner::

    from simsentry.worlds.map_generator import generate_map, MapResult
    from simsentry.worlds.generator import params_from_seed

    params = params_from_seed(seed)
    map_result = generate_map(params, output_dir=work_dir / "maps")
    # map_result.yaml_path → pass to launch_nav2(map_yaml=...)

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from simsentry.eval.gates import speed_mask_level
from simsentry.worlds.generator import (
    WALL_THICKNESS,
    WI_DOCK_WALL_LENGTH,
    WI_ISLAND_DEPTH,
    WI_ISLAND_LENGTH,
    Archetype,
    WorldGenParams,
    compute_mixed_flow_geometry,
    compute_tight_aisle_geometry,
    compute_wide_industrial_geometry,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from simsentry.scenarios.loader import ForbiddenZone, SpeedZone

logger = logging.getLogger(__name__)


DEFAULT_RESOLUTION: float = 0.05
"""Meters per pixel. 0.05 m gives a 2 cm grid: standard for Nav2."""

MAP_PADDING: float = 0.5
"""Extra free space (meters) around the outermost walls."""

# PGM occupancy values (ROS convention, ``negate: false``).
_FREE: int = 254
_OCCUPIED: int = 0
_UNKNOWN: int = 205

# In raw mode the pixel value is the cell value, and 0 is the speed filter's "no limit" cell.
_SPEED_MASK_NO_LIMIT: int = 0

# Inflate obstacles by this many meters so the occupancy grid has a
# thin margin matching the physical collision boundary. Keeps the
# planner from shaving corners against shelf faces.
_OBSTACLE_INFLATION: float = 0.02

# Occupied structure deeper than this from any free cell is rewritten as
# unknown, leaving an occupied face outline. AMCL's likelihood field
# scores beam endpoints by distance to the nearest occupied cell, unknown
# cells included, so a solid-filled rack row scores poses inside it
# as perfect hits. In a narrow aisle the particle filter can lock onto
# one of those false poses and drift into the racking. Faces around an
# unknown interior are also what a SLAM-built map of the same facility
# records. The closed occupied outline blocks planning and feeds
# costmap inflation exactly as a solid fill does.
_FACE_DEPTH: float = 0.15


@dataclass
class MapResult:
    """Paths to the generated map artifacts.

    Attributes:
        yaml_path: Path to the ``.yaml`` metadata file that
            ``nav2_map_server`` expects.
        pgm_path: Path to the raw PGM occupancy-grid image.
        width_px: Grid width in pixels.
        height_px: Grid height in pixels.
        resolution: Meters per pixel.
        origin_x: World x-coordinate of the bottom-left pixel.
        origin_y: World y-coordinate of the bottom-left pixel.
    """

    yaml_path: Path
    pgm_path: Path
    width_px: int
    height_px: int
    resolution: float
    origin_x: float
    origin_y: float


def _world_to_pixel(
    wx: float,
    wy: float,
    origin_x: float,
    origin_y: float,
    resolution: float,
    height_px: int,
) -> tuple[int, int]:
    """Convert world coordinates to pixel (row, col).

    Row 0 is the *top* of the PGM image (maximum world-y). The YAML
    ``origin`` field tells ``map_server`` where the bottom-left pixel
    sits in the world frame.

    Args:
        wx: World x position (meters).
        wy: World y position (meters).
        origin_x: World x of the bottom-left pixel.
        origin_y: World y of the bottom-left pixel.
        resolution: Meters per pixel.
        height_px: Image height in pixels.

    Returns:
        ``(row, col)`` indices into the numpy grid.
    """
    col = int((wx - origin_x) / resolution)
    row = height_px - 1 - int((wy - origin_y) / resolution)
    return row, col


def _fill_box(
    grid: np.ndarray,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    origin_x: float,
    origin_y: float,
    resolution: float,
    value: int = _OCCUPIED,
    inflate: float = _OBSTACLE_INFLATION,
) -> None:
    """Rasterize an axis-aligned box into *grid*.

    Args:
        grid: 2-D numpy array (rows × cols) of uint8 occupancy values.
        cx: Box center x (world meters).
        cy: Box center y (world meters).
        sx: Box x-extent (meters).
        sy: Box y-extent (meters).
        origin_x: World x of the bottom-left pixel.
        origin_y: World y of the bottom-left pixel.
        resolution: Meters per pixel.
        value: Pixel value to write (default :data:`_OCCUPIED`).
        inflate: Extra margin added to each side (meters).
    """
    height_px = grid.shape[0]

    x_min = cx - sx / 2.0 - inflate
    x_max = cx + sx / 2.0 + inflate
    y_min = cy - sy / 2.0 - inflate
    y_max = cy + sy / 2.0 + inflate

    r_min, c_min = _world_to_pixel(x_min, y_max, origin_x, origin_y, resolution, height_px)
    r_max, c_max = _world_to_pixel(x_max, y_min, origin_x, origin_y, resolution, height_px)

    # Clamp to grid bounds.
    r_min = max(0, min(r_min, height_px - 1))
    r_max = max(0, min(r_max, height_px - 1))
    c_min = max(0, min(c_min, grid.shape[1] - 1))
    c_max = max(0, min(c_max, grid.shape[1] - 1))

    grid[r_min : r_max + 1, c_min : c_max + 1] = value


def _hollow_interiors(grid: np.ndarray, resolution: float) -> None:
    """Rewrite occupied cells deeper than :data:`_FACE_DEPTH` as unknown.

    Args:
        grid: 2-D uint8 occupancy grid, modified in place.
        resolution: Meters per pixel.
    """
    depth_cells = max(1, round(_FACE_DEPTH / resolution))
    near_free = grid == _FREE
    for _ in range(depth_cells):
        dilated = near_free.copy()
        dilated[1:, :] |= near_free[:-1, :]
        dilated[:-1, :] |= near_free[1:, :]
        dilated[:, 1:] |= near_free[:, :-1]
        dilated[:, :-1] |= near_free[:, 1:]
        dilated[1:, 1:] |= near_free[:-1, :-1]
        dilated[1:, :-1] |= near_free[:-1, 1:]
        dilated[:-1, 1:] |= near_free[1:, :-1]
        dilated[:-1, :-1] |= near_free[1:, 1:]
        near_free = dilated
    grid[(grid == _OCCUPIED) & ~near_free] = _UNKNOWN


def _write_pgm(path: Path, grid: np.ndarray) -> None:
    """Write a binary (P5) PGM file.

    Args:
        path: Destination file path.
        grid: 2-D uint8 numpy array.
    """
    height, width = grid.shape
    with open(path, "wb") as fh:
        header = f"P5\n{width} {height}\n255\n".encode("ascii")
        fh.write(header)
        fh.write(grid.tobytes())

    logger.debug("Wrote PGM: %s (%d×%d)", path, width, height)


def _write_map_yaml(
    path: Path,
    pgm_filename: str,
    resolution: float,
    origin_x: float,
    origin_y: float,
    mode: str | None = None,
) -> None:
    """Write the Nav2 map-server YAML metadata file.

    Args:
        path: Destination YAML path.
        pgm_filename: Filename of the PGM image (same directory).
        resolution: Meters per pixel.
        origin_x: World x of the bottom-left pixel.
        origin_y: World y of the bottom-left pixel.
        mode: ``nav2_map_server`` load mode to declare (``"raw"`` passes
            pixel values through as cell values); ``None`` leaves the
            server's default trinary interpretation.
    """
    content = (
        f"image: {pgm_filename}\n"
        f"resolution: {resolution}\n"
        f"origin: [{origin_x:.4f}, {origin_y:.4f}, 0.0]\n"
        f"negate: 0\n"
        f"occupied_thresh: 0.65\n"
        f"free_thresh: 0.196\n"
    )
    if mode is not None:
        content += f"mode: {mode}\n"
    path.write_text(content, encoding="utf-8")
    logger.debug("Wrote map YAML: %s", path)


def _rasterize_tight_aisle(
    params: WorldGenParams,
    resolution: float = DEFAULT_RESOLUTION,
) -> tuple[np.ndarray, float, float]:
    """Produce an occupancy grid for the ``tight_aisle`` archetype.

    Shelf and wall positions come from
    :func:`~simsentry.worlds.generator.compute_tight_aisle_geometry`, the
    same geometry source the SDF world is built from, so the grid and the
    simulation world always agree.

    Args:
        params: World generation parameters.
        resolution: Meters per pixel.

    Returns:
        A tuple of ``(grid, origin_x, origin_y)`` where *grid* is a
        2-D ``uint8`` numpy array and the origins are the world
        coordinates of the bottom-left pixel.
    """
    geo = compute_tight_aisle_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    row_y_centers: list[float] = geo["row_y_centers"]
    row_depths: list[float] = geo["row_depths"]
    segment_x_centers: list[float] = geo["segment_x_centers"]
    segment_length: float = geo["segment_length"]

    # Map extents in world coordinates (include walls + padding).
    world_x_min = -(width_x / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_x_max = width_x / 2.0 + WALL_THICKNESS + MAP_PADDING
    world_y_min = -(depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_y_max = depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING

    grid_w = int((world_x_max - world_x_min) / resolution) + 1
    grid_h = int((world_y_max - world_y_min) / resolution) + 1

    origin_x = world_x_min
    origin_y = world_y_min

    # Start with all-free.
    grid = np.full((grid_h, grid_w), _FREE, dtype=np.uint8)

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS

    _fill_box(grid, 0, north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, 0, -north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)
    _fill_box(grid, -east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)

    for y_center, row_depth in zip(row_y_centers, row_depths):
        for seg_x in segment_x_centers:
            _fill_box(
                grid,
                seg_x,
                y_center,
                segment_length,
                row_depth,
                origin_x,
                origin_y,
                resolution,
            )

    logger.info(
        "Rasterized tight_aisle map: %d×%d px (%.1f×%.1f m) at %.2f m/px",
        grid_w,
        grid_h,
        world_x_max - world_x_min,
        world_y_max - world_y_min,
        resolution,
    )

    return grid, origin_x, origin_y


def _rasterize_mixed_flow(
    params: WorldGenParams,
    resolution: float = DEFAULT_RESOLUTION,
) -> tuple[np.ndarray, float, float]:
    """Produce an occupancy grid for the ``mixed_flow`` archetype.

    Shelf and wall positions come from
    :func:`~simsentry.worlds.generator.compute_mixed_flow_geometry`, the
    same geometry source the SDF world is built from, so the grid and the
    simulation world always agree.

    Args:
        params: World generation parameters.
        resolution: Meters per pixel.

    Returns:
        A tuple of ``(grid, origin_x, origin_y)``.
    """
    geo = compute_mixed_flow_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    south_bank_y_centers: list[float] = geo["south_bank_y_centers"]
    north_bank_y_centers: list[float] = geo["north_bank_y_centers"]
    row_depths: list[float] = geo["row_depths"]
    segment_x_centers: list[float] = geo["segment_x_centers"]
    shelf_length: float = geo["shelf_length"]

    # Map extents in world coordinates (include walls + padding).
    world_x_min = -(width_x / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_x_max = width_x / 2.0 + WALL_THICKNESS + MAP_PADDING
    world_y_min = -(depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_y_max = depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING

    grid_w = int((world_x_max - world_x_min) / resolution) + 1
    grid_h = int((world_y_max - world_y_min) / resolution) + 1

    origin_x = world_x_min
    origin_y = world_y_min

    grid = np.full((grid_h, grid_w), _FREE, dtype=np.uint8)

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS

    _fill_box(grid, 0, north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, 0, -north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)
    _fill_box(grid, -east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)

    for y_centers in (south_bank_y_centers, north_bank_y_centers):
        for y_center, row_depth in zip(y_centers, row_depths):
            for seg_x in segment_x_centers:
                _fill_box(
                    grid,
                    seg_x,
                    y_center,
                    shelf_length,
                    row_depth,
                    origin_x,
                    origin_y,
                    resolution,
                )

    logger.info(
        "Rasterized mixed_flow map: %d×%d px (%.1f×%.1f m) at %.2f m/px",
        grid_w,
        grid_h,
        world_x_max - world_x_min,
        world_y_max - world_y_min,
        resolution,
    )

    return grid, origin_x, origin_y


def _rasterize_wide_industrial(
    params: WorldGenParams,
    resolution: float = DEFAULT_RESOLUTION,
) -> tuple[np.ndarray, float, float]:
    """Produce an occupancy grid for the ``wide_industrial`` archetype.

    Uses :func:`~simsentry.worlds.generator.compute_wide_industrial_geometry`
    to derive island and dock divider positions. The same function is used
    by the SDF generator, so the map is always geometrically consistent
    with the simulation world.

    Args:
        params: World generation parameters.
        resolution: Meters per pixel.

    Returns:
        A tuple of ``(grid, origin_x, origin_y)``.
    """
    geo = compute_wide_industrial_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    island_row_y_centers: list[float] = geo["island_row_y_centers"]
    island_col_x_centers: list[float] = geo["island_col_x_centers"]
    dock_divider_x_centers: list[float] = geo["dock_divider_x_centers"]
    dock_divider_cy: float = geo["dock_divider_cy"]

    # Map extents in world coordinates (include walls + padding).
    world_x_min = -(width_x / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_x_max = width_x / 2.0 + WALL_THICKNESS + MAP_PADDING
    world_y_min = -(depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING)
    world_y_max = depth_y / 2.0 + WALL_THICKNESS + MAP_PADDING

    grid_w = int((world_x_max - world_x_min) / resolution) + 1
    grid_h = int((world_y_max - world_y_min) / resolution) + 1

    origin_x = world_x_min
    origin_y = world_y_min

    grid = np.full((grid_h, grid_w), _FREE, dtype=np.uint8)

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS

    _fill_box(grid, 0, north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, 0, -north_y, ns_x_size, WALL_THICKNESS, origin_x, origin_y, resolution)
    _fill_box(grid, east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)
    _fill_box(grid, -east_x, 0, WALL_THICKNESS, depth_y, origin_x, origin_y, resolution)

    for y_center in island_row_y_centers:
        for col_x in island_col_x_centers:
            _fill_box(
                grid,
                col_x,
                y_center,
                WI_ISLAND_LENGTH,
                WI_ISLAND_DEPTH,
                origin_x,
                origin_y,
                resolution,
            )

    for div_x in dock_divider_x_centers:
        _fill_box(
            grid,
            div_x,
            dock_divider_cy,
            WALL_THICKNESS,
            WI_DOCK_WALL_LENGTH,
            origin_x,
            origin_y,
            resolution,
        )

    logger.info(
        "Rasterized wide_industrial map: %d×%d px (%.1f×%.1f m) at %.2f m/px",
        grid_w,
        grid_h,
        world_x_max - world_x_min,
        world_y_max - world_y_min,
        resolution,
    )

    return grid, origin_x, origin_y


def _rasterize(
    params: WorldGenParams,
    resolution: float,
) -> tuple[np.ndarray, float, float]:
    """Dispatch to the archetype's rasterizer.

    Args:
        params: World generation parameters.
        resolution: Meters per pixel.

    Returns:
        A tuple of ``(grid, origin_x, origin_y)``.

    Raises:
        ValueError: If the archetype has no rasterizer.
    """
    if params.archetype == Archetype.TIGHT_AISLE.value:
        grid, origin_x, origin_y = _rasterize_tight_aisle(params, resolution)
    elif params.archetype == Archetype.MIXED_FLOW.value:
        grid, origin_x, origin_y = _rasterize_mixed_flow(params, resolution)
    elif params.archetype == Archetype.WIDE_INDUSTRIAL.value:
        grid, origin_x, origin_y = _rasterize_wide_industrial(params, resolution)
    else:
        raise ValueError(f"Unknown archetype '{params.archetype}'.")
    _hollow_interiors(grid, resolution)
    return grid, origin_x, origin_y


def generate_map(
    params: WorldGenParams,
    output_dir: Path,
    name_prefix: str = "map",
    resolution: float = DEFAULT_RESOLUTION,
) -> MapResult:
    """Generate a Nav2-compatible occupancy grid map from world parameters.

    Produces two files in *output_dir*:

    - ``<name_prefix>.pgm``: binary PGM occupancy grid.
    - ``<name_prefix>.yaml``: Nav2 map-server metadata.

    Args:
        params: Validated world generation parameters (same object used
            for SDF generation).
        output_dir: Directory to write the map files into.
        name_prefix: Filename stem for both output files.
        resolution: Meters per pixel (default 0.05).

    Returns:
        A :class:`MapResult` with paths and grid metadata.

    Raises:
        NotImplementedError: If the archetype does not have a map
            rasterizer.
        ValueError: If parameters are invalid.
    """
    grid, origin_x, origin_y = _rasterize(params, resolution)

    # Write files.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pgm_path = output_dir / f"{name_prefix}.pgm"
    yaml_path = output_dir / f"{name_prefix}.yaml"

    _write_pgm(pgm_path, grid)
    _write_map_yaml(yaml_path, pgm_path.name, resolution, origin_x, origin_y)

    height_px, width_px = grid.shape

    logger.info(
        "Generated map: %s + %s (%d×%d px, %.2f m/px)",
        pgm_path.name,
        yaml_path.name,
        width_px,
        height_px,
        resolution,
    )

    return MapResult(
        yaml_path=yaml_path,
        pgm_path=pgm_path,
        width_px=width_px,
        height_px=height_px,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
    )


def rasterize_occupied_points(
    params: WorldGenParams,
    resolution: float = DEFAULT_RESOLUTION,
) -> np.ndarray:
    """Return the world-frame centers of every occupied map cell.

    Rasterizes the same grid :func:`generate_map` would write, without
    touching the filesystem.

    Args:
        params: Validated world generation parameters.
        resolution: Meters per pixel (default 0.05).

    Returns:
        An ``(N, 2)`` float array of ``(x, y)`` cell centers rasterized
        as occupied, after interior hollowing: the mapped structure a
        scan-matching localizer can anchor against.
    """
    grid, origin_x, origin_y = _rasterize(params, resolution)
    rows, cols = np.nonzero(grid == _OCCUPIED)
    xs = origin_x + (cols + 0.5) * resolution
    ys = origin_y + (grid.shape[0] - rows - 0.5) * resolution
    return np.column_stack([xs, ys])


def generate_keepout_mask(
    params: WorldGenParams,
    zones: "Sequence[ForbiddenZone]",
    output_dir: Path,
    name_prefix: str = "map",
    resolution: float = DEFAULT_RESOLUTION,
) -> MapResult:
    """Generate a Nav2 keepout-filter mask for the seed's forbidden zones.

    The mask is grid-identical to :func:`generate_map`'s output for the
    same *params* (same dimensions, resolution, and origin, derived
    through the same archetype rasterizer), with every cell free except
    the forbidden zones, which are marked occupied. Serving it through
    ``nav2_map_server`` + ``costmap_filter_info_server`` lets Nav2's
    keepout costmap filter mark the zones lethal, so zone avoidance is
    planned rather than an emergent side effect of cost tuning. Each zone
    is marked exactly, the same box the ``forbidden_zone_entry`` gate
    measures.

    Produces ``<name_prefix>_keepout_mask.pgm`` / ``.yaml`` in
    *output_dir*.

    Args:
        params: Validated world generation parameters (same object used
            for SDF and map generation).
        zones: The seed's forbidden zones (world-frame AABBs).
        output_dir: Directory to write the mask files into.
        name_prefix: Filename stem prefix (matches the map's).
        resolution: Meters per pixel (default 0.05, matching the map).

    Returns:
        A :class:`MapResult` describing the mask artifacts.

    Raises:
        ValueError: If *zones* is empty or the archetype has no rasterizer.
    """
    if not zones:
        raise ValueError("generate_keepout_mask requires at least one forbidden zone")

    grid, origin_x, origin_y = _rasterize(params, resolution)

    mask = np.full_like(grid, _FREE)
    for zone in zones:
        _fill_box(
            mask,
            (zone.x_min + zone.x_max) / 2.0,
            (zone.y_min + zone.y_max) / 2.0,
            zone.x_max - zone.x_min,
            zone.y_max - zone.y_min,
            origin_x,
            origin_y,
            resolution,
            inflate=0.0,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pgm_path = output_dir / f"{name_prefix}_keepout_mask.pgm"
    yaml_path = output_dir / f"{name_prefix}_keepout_mask.yaml"

    _write_pgm(pgm_path, mask)
    _write_map_yaml(yaml_path, pgm_path.name, resolution, origin_x, origin_y)

    height_px, width_px = mask.shape

    logger.info(
        "Generated keepout mask: %s (%d zone(s), %d×%d px)",
        pgm_path.name,
        len(zones),
        width_px,
        height_px,
    )

    return MapResult(
        yaml_path=yaml_path,
        pgm_path=pgm_path,
        width_px=width_px,
        height_px=height_px,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
    )


def generate_speed_mask(
    params: WorldGenParams,
    zones: "Sequence[SpeedZone]",
    limits_mps: "Sequence[float]",
    output_dir: Path,
    name_prefix: str = "map",
    resolution: float = DEFAULT_RESOLUTION,
    drawn: "Sequence[bool] | None" = None,
) -> MapResult:
    """Generate a Nav2 speed-filter mask for the seed's speed zones.

    Grid-identical to :func:`generate_map`'s output for the same *params*.
    Every cell is 0 (no limit) except each drawn zone's core and the
    ``approach_m`` band around it, which are set to
    :func:`speed_mask_level` of the zone's limit. Where zones overlap,
    the lower limit wins. The YAML declares ``mode: raw`` so
    ``nav2_map_server`` serves the levels as cell values.

    Produces ``<name_prefix>_speed_mask.pgm`` / ``.yaml`` in *output_dir*.

    Args:
        params: Validated world generation parameters (same object used
            for SDF and map generation).
        zones: The seed's speed zones (world-frame AABBs with approaches).
        limits_mps: The limit in force per zone, aligned with *zones*.
        output_dir: Directory to write the mask files into.
        name_prefix: Filename stem prefix (matches the map's).
        resolution: Meters per pixel (default 0.05, matching the map).
        drawn: Whether each zone is drawn, aligned with *zones*. A zone
            that is not drawn stays at 0, so the filter never limits the
            robot there. ``None`` draws every zone.

    Returns:
        A :class:`MapResult` describing the mask artifacts.

    Raises:
        ValueError: If *zones* is empty, *limits_mps* or *drawn* is not
            aligned with it, or the archetype has no rasterizer.
    """
    if not zones:
        raise ValueError("generate_speed_mask requires at least one speed zone")
    if len(limits_mps) != len(zones):
        raise ValueError(
            f"generate_speed_mask needs one limit per zone: "
            f"{len(zones)} zone(s), {len(limits_mps)} limit(s)"
        )
    if drawn is None:
        drawn = [True] * len(zones)
    if len(drawn) != len(zones):
        raise ValueError(
            f"generate_speed_mask needs one drawn flag per zone: "
            f"{len(zones)} zone(s), {len(drawn)} flag(s)"
        )

    grid, origin_x, origin_y = _rasterize(params, resolution)

    mask = np.full_like(grid, _SPEED_MASK_NO_LIMIT)
    # Drawing the highest level first lets a later, lower level overwrite
    # every overlap, so the lowest limit wins without a per-cell minimum.
    ordered = sorted(
        (pair for pair in zip(zones, limits_mps, drawn) if pair[2]),
        key=lambda pair: -speed_mask_level(pair[1]),
    )
    for zone, limit, _ in ordered:
        level = speed_mask_level(limit)
        _fill_box(
            mask,
            (zone.x_min + zone.x_max) / 2.0,
            (zone.y_min + zone.y_max) / 2.0,
            zone.x_max - zone.x_min,
            zone.y_max - zone.y_min,
            origin_x,
            origin_y,
            resolution,
            value=level,
            inflate=zone.approach_m,
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pgm_path = output_dir / f"{name_prefix}_speed_mask.pgm"
    yaml_path = output_dir / f"{name_prefix}_speed_mask.yaml"

    _write_pgm(pgm_path, mask)
    _write_map_yaml(yaml_path, pgm_path.name, resolution, origin_x, origin_y, mode="raw")

    height_px, width_px = mask.shape

    logger.info(
        "Generated speed mask: %s (%d of %d zone(s) drawn, %d×%d px)",
        pgm_path.name,
        len(ordered),
        len(zones),
        width_px,
        height_px,
    )

    return MapResult(
        yaml_path=yaml_path,
        pgm_path=pgm_path,
        width_px=width_px,
        height_px=height_px,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
    )
