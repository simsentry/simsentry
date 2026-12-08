# SPDX-License-Identifier: MIT
"""Parametric SDF world generator for SimSentry warehouse scenarios.

Reads layout parameters from a :class:`WorldGenParams` model (or directly
from a :class:`~simsentry.scenarios.loader.ScenarioSeed`) and produces a
complete Gazebo Classic SDF 1.7 file suitable for headless CI execution.

Currently supports the ``tight_aisle``, ``mixed_flow``, and
``wide_industrial`` archetypes.

Example CLI usage::

    python3 -m simsentry.worlds.generator \\
        --archetype tight_aisle \\
        --aisles 6 --width 1.7 --height 5.0 \\
        --surface dry_concrete \\
        --output /tmp/test_world.sdf
"""

from __future__ import annotations

import argparse
import logging
import math
import xml.dom.minidom
import xml.etree.ElementTree as ET
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from simsentry.scenarios.loader import ScenarioSeed

logger = logging.getLogger(__name__)


SHELF_DEPTH: float = 1.1
"""Default single-frame rack depth (y-extent) when the seed omits shelf_depth_m (meters).

A EUR pallet stored 1.2 m side deep on a 1.1 m frame with 50 mm overhang
per face. Interior rows pair two frames back to back (see
:data:`BACK_TO_BACK_FLUE`); perimeter rows stay single-frame.
"""

BACK_TO_BACK_FLUE: float = 0.3
"""Flue gap between the two frames of a back-to-back interior row (meters).

Interior row depth derives as ``2 * shelf_depth + BACK_TO_BACK_FLUE``:
1.1 m frames yield the standard 2.5 m selective-rack row.
"""

ROBOT_RADIUS_DEFAULT: float = 0.28
"""Robot footprint radius for authoring-time clearance checks (meters).

A margin over the TurtleBot3 Waffle's 0.238 m bounding circle and Nav2's
stock 0.22 m ``robot_radius``. It inflates the coarse route grid and is
never passed to Nav2. The envelope check uses the planning radius of the
robot under test instead, and the start and goal clearance checks use that
radius when it is smaller. This value is the authoring default when no
robot is given.
"""

WALL_THICKNESS: float = 0.2
"""Thickness of perimeter walls (meters)."""

WALL_HEIGHT: float = 10.0
"""Height of perimeter walls (meters). Grade-A warehouse eaves floor value."""

TA_DEFAULT_SHELF_LENGTH: float = 5.4
"""Default per-segment shelf length when the seed omits shelf_length_m (meters). Two 2.7 m bay modules."""

TA_MIN_SEGMENT_LENGTH: float = 2.7
"""Minimum permitted shelf segment length along x: one bay module (3 EUR pallets per beam) (meters)."""

TA_CROSS_AISLE_WIDTH: float = 4.0
"""Transfer/cross-aisle width for tight_aisle (meters). VNA turret-truck transfer-aisle class."""

TA_END_MARGIN: float = 4.0
"""Free space beyond the outermost shelf rows along y (meters). Perimeter routes sized as transfer aisles."""

GROUND_THICKNESS: float = 0.05
"""Thickness of the ground-plane box (meters)."""

PHYSICS_STEP_S: float = 0.001
"""Simulated seconds of one physics step in every generated world."""

PHYSICS_UPDATE_RATE_HZ: int = 1000
"""Physics steps per wall-clock second that every generated world asks for."""

GROUND_AMBIENT: str = "0.7 0.7 0.7 1"
"""Ambient color of the floor (RGBA)."""

GROUND_DIFFUSE: str = "0.75 0.75 0.75 1"
"""Diffuse color of the floor (RGBA)."""


MF_SHELF_LENGTH: float = 5.4
"""Default length of a single shelf segment for mixed_flow (meters). Two 2.7 m bay modules."""

MF_CROSSING_GAP: float = 3.6
"""Width of the perpendicular crossing corridor between shelf banks (meters). Two-way vehicle route."""

MF_INNER_CROSS_AISLE: float = 1.25
"""Width of the pedestrian walkway between outer and inner shelves on each side of the central corridor (meters)."""

MF_STAGING_DEPTH: float = 9.0
"""Depth of the open staging area at the +y end (meters). Low end of the staging band, bounding world size for CI."""

MF_END_MARGIN: float = 2.7
"""Perimeter transit corridor between the outermost shelves and the walls, both axes (meters)."""

MF_STAGING_AMBIENT: str = "0.75 0.72 0.62 1"
"""Warm off-white tint of the staging-area floor band (ambient and diffuse)."""


WI_WIDTH_X: float = 40.0
"""Fixed warehouse extent along x for the wide_industrial archetype (meters)."""

WI_ISLAND_LENGTH: float = 5.4
"""Length of a shelf island along x (meters). Two 2.7 m bay modules."""

WI_ISLAND_DEPTH: float = 2.5
"""Depth of a shelf island along y (meters). Back-to-back selective-rack row."""

WI_DOCK_DEPTH: float = 9.0
"""Depth of the loading-dock zone along the +y wall (meters). Older-building staging band."""

WI_DOCK_WALL_LENGTH: float = 2.5
"""How far each dock divider wall projects from the north wall (meters)."""

WI_NUM_DOCK_BAYS: int = 10
"""Number of loading-dock bays (creates NUM - 1 divider walls). 4.0 m centers over the 40 m extent."""

WI_NUM_ISLAND_COLS: int = 4
"""Shelf-island columns per row, independent of dock-bay count."""

WI_END_MARGIN: float = 4.0
"""Counterbalance perimeter route: free space along y beyond the island grid and along x beside it (meters)."""


SURFACE_FRICTION: dict[str, tuple[float, float]] = {
    "dry_concrete": (0.85, 0.85),
    "dusty_concrete": (0.7, 0.7),
    "wet_concrete": (0.5, 0.5),
    "tiles": (0.8, 0.8),
    "ramp_transition": (0.6, 0.6),
    "metal_grate": (0.6, 0.6),
}
"""Per-surface friction; both values must stay equal. SDF reads them as ODE
``(mu, mu2)``, USD as Coulomb ``(static, dynamic)``: splitting a pair would
silently diverge Gazebo from Isaac Sim."""

VALID_SURFACES: frozenset[str] = frozenset(SURFACE_FRICTION.keys())
"""Set of recognized surface type strings."""


class Archetype(str, Enum):
    """Supported warehouse layout archetypes."""

    TIGHT_AISLE = "tight_aisle"
    MIXED_FLOW = "mixed_flow"
    WIDE_INDUSTRIAL = "wide_industrial"


class WorldGenParams(BaseModel):
    """Parameters controlling procedural SDF generation.

    The layout fields map directly to the ``layout`` block of a SimSentry
    scenario seed YAML; the route and camera fields carry what the GUI
    camera needs to frame the drive.

    Attributes:
        archetype: Warehouse layout pattern.
        aisle_width_m: Clear width between shelf faces (meters).
        shelf_height_m: Height of racking units (meters).
        num_aisles: Number of parallel aisles.
        surface: Floor material identifier.
        lighting_lux: Scene-wide ambient illumination (lux).
        forbidden_zones: Optional list of keep-out bounding boxes.
        obstacles: Optional list of static unmapped obstructions.
        shelf_length_m: Per-segment shelf length along x (meters).
        shelf_depth_m: Single-frame rack depth (meters).
        outer_rows_against_walls: Whether the outermost tight_aisle rows
            stand against the north and south walls.
        route_start: Robot start the GUI camera frames.
        route_yaw: Robot start heading giving the GUI camera its aim.
        gui_camera_pose: Optional explicit GUI camera pose for attached
            viewers, overriding the route-derived framing.
    """

    model_config = ConfigDict(extra="forbid")

    archetype: str = Field(
        default="tight_aisle",
        description="Layout archetype: tight_aisle, mixed_flow, or wide_industrial.",
    )
    aisle_width_m: float = Field(
        default=1.7,
        ge=1.5,
        le=6.0,
        description=(
            "Clear aisle width between shelf faces (meters), drawn from the "
            "real MHE aisle classes: vna 1.6/1.7/1.8, reach 2.5/2.7/3.0, "
            "counterbalance 3.6/4.0."
        ),
    )
    shelf_height_m: float = Field(
        default=5.0,
        ge=1.0,
        le=8.0,
        description="Height of shelf/racking units (meters).",
    )
    num_aisles: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Number of parallel aisles.",
    )
    surface: str = Field(
        default="dry_concrete",
        description="Floor surface material.",
    )
    lighting_lux: float = Field(
        default=300.0,
        ge=50.0,
        le=500.0,
        description="Scene-wide ambient illumination (lux).",
    )
    forbidden_zones: list = Field(
        default_factory=list,
        description="Axis-aligned bounding-box keep-out regions.",
    )
    obstacles: list = Field(
        default_factory=list,
        description=(
            "Static obstacle primitives rendered into the world but "
            "deliberately absent from the occupancy map and keepout mask."
        ),
    )
    shelf_length_m: Optional[float] = Field(
        default=None,
        ge=2.7,
        le=12.0,
        description=(
            "Per-segment shelf length along x (meters). "
            "Ignored by wide_industrial (islands use WI_ISLAND_LENGTH)."
        ),
    )
    shelf_depth_m: Optional[float] = Field(
        default=None,
        ge=0.9,
        le=1.3,
        description=(
            "Single-frame rack depth (meters). Interior rows derive as "
            "2 * depth + BACK_TO_BACK_FLUE. Ignored by wide_industrial."
        ),
    )
    outer_rows_against_walls: bool = Field(
        default=False,
        description=(
            "Put the outermost shelf rows against the north and south walls, "
            "so no corridor runs along the north or south side of the rack block. "
            "tight_aisle only."
        ),
    )
    route_start: Optional[tuple[float, float]] = Field(
        default=None,
        description="World-frame (x, y) the robot starts from, framed by the GUI camera.",
    )
    route_yaw: Optional[float] = Field(
        default=None,
        description="Robot start heading (radians), giving the GUI camera its aim.",
    )
    gui_camera_pose: Optional[tuple[float, float, float, float, float, float]] = Field(
        default=None,
        description=(
            "Default GUI camera pose (x y z roll pitch yaw) written as a "
            "<gui><camera> block, overriding the framing derived from the "
            "route. Presentation-only: headless gzserver ignores <gui>; an "
            "attached gzclient starts on this view."
        ),
    )


def _set_text(parent: ET.Element, tag: str, text: str) -> ET.Element:
    """Create a sub-element with the given text content.

    Args:
        parent: Parent XML element.
        tag: Tag name for the new child element.
        text: Text content to assign.

    Returns:
        The newly created sub-element.
    """
    elem = ET.SubElement(parent, tag)
    elem.text = text
    return elem


def _add_box_geometry(parent: ET.Element, sx: float, sy: float, sz: float) -> None:
    """Append a ``<geometry><box><size>`` subtree.

    Args:
        parent: The ``<collision>`` or ``<visual>`` element to append to.
        sx: Box x-extent.
        sy: Box y-extent.
        sz: Box z-extent.
    """
    geom = ET.SubElement(parent, "geometry")
    box = ET.SubElement(geom, "box")
    _set_text(box, "size", f"{sx} {sy} {sz}")


def _add_friction(parent: ET.Element, mu: float, mu2: float) -> None:
    """Append ``<surface><friction><ode>`` with mu/mu2 values.

    Args:
        parent: The ``<collision>`` element to append to.
        mu: Primary friction coefficient.
        mu2: Secondary friction coefficient.
    """
    surface = ET.SubElement(parent, "surface")
    friction = ET.SubElement(surface, "friction")
    ode = ET.SubElement(friction, "ode")
    _set_text(ode, "mu", str(mu))
    _set_text(ode, "mu2", str(mu2))


def _add_material(parent: ET.Element, ambient: str, diffuse: str) -> None:
    """Append ``<material>`` with ambient and diffuse color values.

    Args:
        parent: The ``<visual>`` element to append to.
        ambient: RGBA ambient color string (e.g. ``"0.7 0.7 0.7 1"``).
        diffuse: RGBA diffuse color string.
    """
    mat = ET.SubElement(parent, "material")
    _set_text(mat, "ambient", ambient)
    _set_text(mat, "diffuse", diffuse)


def _add_scene_lighting(world: ET.Element) -> None:
    """Append the scene settings and the two directional lights.

    A single light leaves every surface facing away from it unlit, and an
    unlit rack face renders the same near-black as the empty background, so
    a viewer of a running simulation sees a robot in a void. The fill light
    opposes the key light and the raised scene ambient keeps shaded faces
    distinct from the background.

    Args:
        world: The ``<world>`` element to append to.
    """
    scene = ET.SubElement(world, "scene")
    _set_text(scene, "ambient", "0.6 0.6 0.6 1")
    _set_text(scene, "background", "0.75 0.78 0.82 1")
    _set_text(scene, "shadows", "false")

    for name, direction, diffuse in (
        ("sun", "-0.5 0.1 -0.9", "0.8 0.8 0.8 1"),
        ("fill", "0.6 -0.2 -0.75", "0.45 0.45 0.45 1"),
    ):
        light = ET.SubElement(world, "light", type="directional", name=name)
        _set_text(light, "cast_shadows", "false")
        _set_text(light, "pose", "0 0 10 0 0 0")
        _set_text(light, "diffuse", diffuse)
        _set_text(light, "specular", "0.2 0.2 0.2 1")
        _set_text(light, "direction", direction)


def _pose_str(x: float, y: float, z: float, yaw: float = 0.0) -> str:
    """Format a 6-DOF pose string with optional yaw.

    Args:
        x: X position.
        y: Y position.
        z: Z position.
        yaw: Rotation about z in radians.

    Returns:
        A string like ``"1.0000 2.0000 3.0000 0 0 0"``.
    """
    if yaw == 0.0:
        return f"{x:.4f} {y:.4f} {z:.4f} 0 0 0"
    return f"{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}"


def row_depths_for(num_rows: int, shelf_depth: float) -> list[float]:
    """Return per-row rack depths for a parallel-row layout.

    Perimeter rows serve one aisle and stay single-frame; interior rows
    serve the aisles on both sides and pair two frames back to back with
    a flue gap, the standard selective-rack composition.

    Args:
        num_rows: Number of shelf rows (``num_aisles + 1``).
        shelf_depth: Single-frame rack depth (meters).

    Returns:
        One depth per row, outer rows first and last.
    """
    interior = 2.0 * shelf_depth + BACK_TO_BACK_FLUE
    if num_rows <= 1:
        return [round(shelf_depth, 4)] * num_rows
    return [round(shelf_depth, 4)] + [round(interior, 4)] * (num_rows - 2) + [round(shelf_depth, 4)]


def _row_y_centers(row_depths: list[float], aisle_width_m: float, start_y: float) -> list[float]:
    """Walk rows from *start_y* upward, returning each row's y-center.

    Args:
        row_depths: Per-row depths (see :func:`row_depths_for`).
        aisle_width_m: Clear aisle width between consecutive row faces.
        start_y: World y of the first row's south face.

    Returns:
        One y-center per row, ascending.
    """
    centers: list[float] = []
    y = start_y
    for i, depth in enumerate(row_depths):
        centers.append(round(y + depth / 2.0, 4))
        y += depth
        if i < len(row_depths) - 1:
            y += aisle_width_m
    return centers


def _build_static_box_model(
    world: ET.Element,
    name: str,
    pose: str,
    sx: float,
    sy: float,
    sz: float,
    mu: float,
    mu2: float,
    ambient: str,
    diffuse: str,
    bounce_restitution: Optional[float] = None,
) -> ET.Element:
    """Create a complete static box model and append it to the world.

    Args:
        world: The ``<world>`` XML element.
        name: Model name attribute.
        pose: 6-DOF pose string.
        sx: Box x-extent.
        sy: Box y-extent.
        sz: Box z-extent.
        mu: Primary friction coefficient.
        mu2: Secondary friction coefficient.
        ambient: Ambient color RGBA string.
        diffuse: Diffuse color RGBA string.
        bounce_restitution: If not None, add a bounce restitution element.

    Returns:
        The newly created ``<model>`` element.
    """
    model = ET.SubElement(world, "model", name=name)
    _set_text(model, "static", "true")
    _set_text(model, "pose", pose)

    link = ET.SubElement(model, "link", name="link")
    _add_box_collision(link, sx, sy, sz, mu, mu2, bounce_restitution)
    _add_box_visual(link, sx, sy, sz, ambient, diffuse)

    return model


def _add_box_collision(
    link: ET.Element,
    sx: float,
    sy: float,
    sz: float,
    mu: float,
    mu2: float,
    bounce_restitution: Optional[float] = None,
) -> ET.Element:
    """Append a box ``<collision>`` with friction to *link*.

    Args:
        link: The ``<link>`` XML element to append to.
        sx: Box x-extent.
        sy: Box y-extent.
        sz: Box z-extent.
        mu: Primary friction coefficient.
        mu2: Secondary friction coefficient.
        bounce_restitution: If not None, add a bounce restitution element.

    Returns:
        The newly created ``<collision>`` element.
    """
    collision = ET.SubElement(link, "collision", name="collision")
    _add_box_geometry(collision, sx, sy, sz)
    _add_friction(collision, mu, mu2)
    if bounce_restitution is not None:
        surface_el = collision.find("surface")
        if surface_el is None:
            surface_el = ET.SubElement(collision, "surface")
        bounce = ET.SubElement(surface_el, "bounce")
        _set_text(bounce, "restitution_coefficient", str(int(bounce_restitution)))
    return collision


def _add_box_visual(
    link: ET.Element,
    sx: float,
    sy: float,
    sz: float,
    ambient: str,
    diffuse: str,
    name: str = "visual",
    pose: Optional[str] = None,
) -> ET.Element:
    """Append a box ``<visual>`` with a material to *link*.

    Args:
        link: The ``<link>`` XML element to append to.
        sx: Box x-extent.
        sy: Box y-extent.
        sz: Box z-extent.
        ambient: Ambient color RGBA string.
        diffuse: Diffuse color RGBA string.
        name: Visual name attribute, unique within the link.
        pose: 6-DOF pose string in the link frame, or None for the link origin.

    Returns:
        The newly created ``<visual>`` element.
    """
    visual = ET.SubElement(link, "visual", name=name)
    if pose is not None:
        _set_text(visual, "pose", pose)
    _add_box_geometry(visual, sx, sy, sz)
    _add_material(visual, ambient, diffuse)
    return visual


OBSTACLE_AMBIENT: str = "0.55 0.36 0.18 1"
"""Ambient color for static obstacle models (distinct from racking gray)."""

OBSTACLE_DIFFUSE: str = "0.66 0.44 0.22 1"
"""Diffuse color for static obstacle models."""


def _build_static_cylinder_model(
    world: ET.Element,
    name: str,
    pose: str,
    radius: float,
    length: float,
    mu: float,
    mu2: float,
    ambient: str,
    diffuse: str,
) -> ET.Element:
    """Create a static vertical-cylinder model and append it to the world.

    Args:
        world: The ``<world>`` XML element.
        name: Model name attribute.
        pose: 6-DOF pose string.
        radius: Cylinder radius (meters).
        length: Cylinder z-extent (meters).
        mu: Primary friction coefficient.
        mu2: Secondary friction coefficient.
        ambient: Ambient color RGBA string.
        diffuse: Diffuse color RGBA string.

    Returns:
        The newly created ``<model>`` element.
    """
    model = ET.SubElement(world, "model", name=name)
    _set_text(model, "static", "true")
    _set_text(model, "pose", pose)

    link = ET.SubElement(model, "link", name="link")

    collision = ET.SubElement(link, "collision", name="collision")
    geom = ET.SubElement(collision, "geometry")
    cylinder = ET.SubElement(geom, "cylinder")
    _set_text(cylinder, "radius", str(radius))
    _set_text(cylinder, "length", str(length))
    _add_friction(collision, mu, mu2)

    visual = ET.SubElement(link, "visual", name="visual")
    geom = ET.SubElement(visual, "geometry")
    cylinder = ET.SubElement(geom, "cylinder")
    _set_text(cylinder, "radius", str(radius))
    _set_text(cylinder, "length", str(length))
    _add_material(visual, ambient, diffuse)

    return model


def _append_obstacles(world: ET.Element, params: WorldGenParams) -> None:
    """Append the seed's static obstacle models to the world.

    Obstacles are floor-resting primitives named ``obstacle_<idx>_<label>``.
    They are rendered and collidable but never rasterized into the
    occupancy map or keepout mask: the robot must perceive them.

    Args:
        world: The ``<world>`` XML element.
        params: Validated world generation parameters.
    """
    if not params.obstacles:
        return
    world.append(ET.Comment(f" Static obstacles: {len(params.obstacles)} unmapped models "))
    for idx, obstacle in enumerate(params.obstacles):
        name = f"obstacle_{idx}_{obstacle.label}"
        if obstacle.shape == "box":
            yaw = obstacle.yaw if obstacle.yaw is not None else 0.0
            _build_static_box_model(
                world,
                name=name,
                pose=_pose_str(obstacle.x, obstacle.y, obstacle.size_z / 2.0, yaw),
                sx=obstacle.size_x,
                sy=obstacle.size_y,
                sz=obstacle.size_z,
                mu=1.0,
                mu2=1.0,
                ambient=OBSTACLE_AMBIENT,
                diffuse=OBSTACLE_DIFFUSE,
            )
        else:
            _build_static_cylinder_model(
                world,
                name=name,
                pose=_pose_str(obstacle.x, obstacle.y, obstacle.height / 2.0),
                radius=obstacle.radius,
                length=obstacle.height,
                mu=1.0,
                mu2=1.0,
                ambient=OBSTACLE_AMBIENT,
                diffuse=OBSTACLE_DIFFUSE,
            )


def _compute_tight_aisle_segments(
    shelf_length_m: Optional[float] = None,
) -> dict:
    """Compute the cross-aisle and shelf segment layout along x.

    Cross-aisles are fixed at the VNA transfer-aisle class width and end
    margins match them: real warehouses size perimeter aisles for truck
    turnaround, not as dead space.

    The warehouse x-extent is *derived*, not fixed::

        width_x = 3 * seg_len + 4 * TA_CROSS_AISLE_WIDTH

    Args:
        shelf_length_m: Per-segment shelf length (meters). When None,
            ``TA_DEFAULT_SHELF_LENGTH`` is used.

    Returns:
        A dict with keys: ``segment_x_centers``, ``segment_labels``,
        ``segment_length``, ``cross_aisle_width``, ``end_margin``,
        ``width_x``, ``num_segments``.

    Raises:
        ValueError: If ``shelf_length_m`` is below ``TA_MIN_SEGMENT_LENGTH``.
    """
    seg_len: float = shelf_length_m if shelf_length_m is not None else TA_DEFAULT_SHELF_LENGTH
    if seg_len < TA_MIN_SEGMENT_LENGTH:
        raise ValueError(
            f"shelf_length_m={seg_len} is below TA_MIN_SEGMENT_LENGTH={TA_MIN_SEGMENT_LENGTH}"
        )

    cross_aisle_width: float = TA_CROSS_AISLE_WIDTH
    width_x: float = 3.0 * seg_len + 4.0 * cross_aisle_width

    offset: float = seg_len + cross_aisle_width
    return {
        "segment_x_centers": [round(-offset, 4), 0.0, round(offset, 4)],
        "segment_labels": ["a", "b", "c"],
        "segment_length": round(seg_len, 4),
        "cross_aisle_width": round(cross_aisle_width, 4),
        "end_margin": round(cross_aisle_width, 4),
        "width_x": round(width_x, 4),
        "num_segments": 3,
    }


def compute_tight_aisle_geometry(
    params: WorldGenParams,
) -> dict:
    """Derive warehouse dimensions for the tight_aisle archetype.

    Args:
        params: World generation parameters.

    Returns:
        A dict with keys: ``num_rows``, ``row_depths``, ``total_span``,
        ``depth_y``, ``width_x``, ``row_y_centers``,
        ``segment_x_centers``, ``segment_labels``, ``segment_length``,
        ``shelf_depth``, ``cross_aisle_width``, ``end_margin``,
        ``num_segments``.
    """
    shelf_depth: float = params.shelf_depth_m if params.shelf_depth_m is not None else SHELF_DEPTH

    num_rows: int = params.num_aisles + 1
    row_depths: list[float] = row_depths_for(num_rows, shelf_depth)
    total_span: float = sum(row_depths) + params.num_aisles * params.aisle_width_m
    perimeter_margin: float = 0.0 if params.outer_rows_against_walls else TA_END_MARGIN
    depth_y: float = total_span + 2 * perimeter_margin

    row_y_centers = _row_y_centers(row_depths, params.aisle_width_m, -total_span / 2.0)

    segments = _compute_tight_aisle_segments(params.shelf_length_m)

    return {
        "num_rows": num_rows,
        "row_depths": row_depths,
        "total_span": round(total_span, 4),
        "depth_y": round(depth_y, 4),
        "row_y_centers": row_y_centers,
        "shelf_depth": shelf_depth,
        **segments,
    }


def _build_tight_aisle_world(params: WorldGenParams) -> ET.Element:
    """Build a complete ``<sdf>`` element tree for the tight_aisle archetype.

    Args:
        params: Validated world generation parameters.

    Returns:
        The root ``<sdf>`` :class:`~xml.etree.ElementTree.Element`.
    """
    geo = compute_tight_aisle_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    num_rows: int = geo["num_rows"]
    row_y_centers: list[float] = geo["row_y_centers"]
    row_depths: list[float] = geo["row_depths"]
    segment_x_centers: list[float] = geo["segment_x_centers"]
    segment_labels: list[str] = geo["segment_labels"]
    segment_length: float = geo["segment_length"]
    shelf_depth: float = geo["shelf_depth"]
    cross_aisle_width: float = geo["cross_aisle_width"]

    mu, mu2 = SURFACE_FRICTION[params.surface]

    # Root
    sdf = ET.Element("sdf", version="1.7")

    # Header comment
    sdf.append(
        ET.Comment(
            f"\n  SimSentry: tight_aisle_warehouse.sdf\n"
            f"  Archetype : tight_aisle\n"
            f"  Warehouse : {width_x} m (x) x {depth_y} m (y), origin at floor center\n"
            f"  Aisles    : {params.num_aisles} aisles, each {params.aisle_width_m} m wide\n"
            f"  Shelf rows: {num_rows} rows ({shelf_depth} m single-frame perimeter,"
            f" {2 * shelf_depth + BACK_TO_BACK_FLUE:.1f} m back-to-back interior)\n"
            f"  Shelf unit: {segment_length:.2f} m long x {params.shelf_height_m} m tall\n"
            f"  Cross-aisle width: {cross_aisle_width:.2f} m"
            f" ({len(segment_x_centers)} segments per row)\n"
            f"  Surface   : {params.surface} (mu={mu}, mu2={mu2})\n"
            f"  Lighting  : {params.lighting_lux} lux\n"
            f"  Generated for headless CI, no textures.\n"
        )
    )

    world = ET.SubElement(sdf, "world", name="tight_aisle_warehouse")

    physics = ET.SubElement(world, "physics", type="ode")
    _set_text(physics, "max_step_size", f"{PHYSICS_STEP_S:g}")
    _set_text(physics, "real_time_update_rate", str(PHYSICS_UPDATE_RATE_HZ))
    ode_el = ET.SubElement(physics, "ode")
    solver = ET.SubElement(ode_el, "solver")
    _set_text(solver, "type", "quick")
    _set_text(solver, "iters", "50")

    _set_text(world, "gravity", "0 0 -9.81")

    _add_scene_lighting(world)

    world.append(ET.Comment(f" Ground plane: {width_x}x{depth_y}m, surface={params.surface} "))
    _build_static_box_model(
        world,
        name="ground_plane",
        pose=_pose_str(0, 0, -GROUND_THICKNESS / 2),
        sx=width_x,
        sy=depth_y,
        sz=GROUND_THICKNESS,
        mu=mu,
        mu2=mu2,
        ambient=GROUND_AMBIENT,
        diffuse=GROUND_DIFFUSE,
        bounce_restitution=0,
    )

    wall_z = WALL_HEIGHT / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS
    ew_y_size = depth_y

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0

    world.append(ET.Comment(f" Walls: {WALL_THICKNESS}m thick, {WALL_HEIGHT}m tall "))

    _build_static_box_model(
        world,
        name="wall_north",
        pose=_pose_str(0, north_y, wall_z),
        sx=ns_x_size,
        sy=WALL_THICKNESS,
        sz=WALL_HEIGHT,
        mu=1.0,
        mu2=1.0,
        ambient="0.5 0.5 0.5 1",
        diffuse="0.6 0.6 0.6 1",
    )
    _build_static_box_model(
        world,
        name="wall_south",
        pose=_pose_str(0, -north_y, wall_z),
        sx=ns_x_size,
        sy=WALL_THICKNESS,
        sz=WALL_HEIGHT,
        mu=1.0,
        mu2=1.0,
        ambient="0.5 0.5 0.5 1",
        diffuse="0.6 0.6 0.6 1",
    )
    _build_static_box_model(
        world,
        name="wall_east",
        pose=_pose_str(east_x, 0, wall_z),
        sx=WALL_THICKNESS,
        sy=ew_y_size,
        sz=WALL_HEIGHT,
        mu=1.0,
        mu2=1.0,
        ambient="0.5 0.5 0.5 1",
        diffuse="0.6 0.6 0.6 1",
    )
    _build_static_box_model(
        world,
        name="wall_west",
        pose=_pose_str(-east_x, 0, wall_z),
        sx=WALL_THICKNESS,
        sy=ew_y_size,
        sz=WALL_HEIGHT,
        mu=1.0,
        mu2=1.0,
        ambient="0.5 0.5 0.5 1",
        diffuse="0.6 0.6 0.6 1",
    )

    shelf_z = params.shelf_height_m / 2.0
    world.append(
        ET.Comment(
            f" Shelves: {num_rows} rows x {len(segment_labels)} segments "
            f"= {num_rows * len(segment_labels)} models "
        )
    )

    for row_idx, (y_center, row_depth) in enumerate(zip(row_y_centers, row_depths), start=1):
        for seg_x, seg_label in zip(segment_x_centers, segment_labels):
            model_name = f"shelf_row_{row_idx}_seg_{seg_label}"
            _build_static_box_model(
                world,
                name=model_name,
                pose=_pose_str(seg_x, y_center, shelf_z),
                sx=segment_length,
                sy=row_depth,
                sz=params.shelf_height_m,
                mu=1.0,
                mu2=1.0,
                ambient="0.5 0.5 0.5 1",
                diffuse="0.6 0.6 0.6 1",
            )

    _append_obstacles(world, params)

    return sdf


def compute_mixed_flow_geometry(
    params: WorldGenParams,
) -> dict:
    """Derive warehouse dimensions for the mixed_flow archetype.

    Each bank has ``num_aisles`` aisles and ``num_aisles + 1`` shelf
    rows (single-frame perimeter rows, back-to-back interior rows).
    Four shelf segments per row sit on either side of the
    perpendicular crossing corridor along ``x = 0``; outer and inner
    shelves on each side are separated by a pedestrian walkway of width
    ``MF_INNER_CROSS_AISLE``, yielding three vertical transit
    corridors per bank plus the two perimeter ends.

    Args:
        params: World generation parameters.

    Returns:
        A dict with keys: ``num_rows``, ``row_depths``, ``bank_span``,
        ``depth_y``, ``width_x``, ``south_bank_y_centers``,
        ``north_bank_y_centers``, ``segment_x_centers``,
        ``shelf_length``, ``shelf_depth``, ``banks_mid_y``,
        ``banks_top_y``, ``staging_y_min``, ``staging_y_max``.
    """
    shelf_len: float = (
        params.shelf_length_m if params.shelf_length_m is not None else MF_SHELF_LENGTH
    )
    shelf_depth: float = params.shelf_depth_m if params.shelf_depth_m is not None else SHELF_DEPTH

    num_rows: int = params.num_aisles + 1
    row_depths: list[float] = row_depths_for(num_rows, shelf_depth)
    bank_span: float = sum(row_depths) + params.num_aisles * params.aisle_width_m

    depth_y: float = 2 * bank_span + MF_CROSSING_GAP + MF_STAGING_DEPTH + 2 * MF_END_MARGIN
    width_x: float = 4 * shelf_len + 2 * MF_INNER_CROSS_AISLE + MF_CROSSING_GAP + 2 * MF_END_MARGIN

    combined_banks = 2 * bank_span + MF_CROSSING_GAP
    banks_mid_y: float = -MF_STAGING_DEPTH / 2.0

    south_bank_bottom: float = banks_mid_y - combined_banks / 2.0
    south_bank_y_centers = _row_y_centers(row_depths, params.aisle_width_m, south_bank_bottom)

    north_bank_bottom: float = banks_mid_y + MF_CROSSING_GAP / 2.0
    north_bank_y_centers = _row_y_centers(row_depths, params.aisle_width_m, north_bank_bottom)

    half_gap: float = MF_CROSSING_GAP / 2.0
    inner_right_cx: float = half_gap + shelf_len / 2.0
    outer_right_cx: float = inner_right_cx + shelf_len + MF_INNER_CROSS_AISLE
    inner_left_cx: float = -inner_right_cx
    outer_left_cx: float = -outer_right_cx
    segment_x_centers: list[float] = [
        round(outer_left_cx, 4),
        round(inner_left_cx, 4),
        round(inner_right_cx, 4),
        round(outer_right_cx, 4),
    ]

    banks_top_y: float = round(banks_mid_y + combined_banks / 2.0, 4)
    staging_y_min: float = banks_top_y
    staging_y_max: float = round(banks_top_y + MF_STAGING_DEPTH, 4)

    return {
        "num_rows": num_rows,
        "row_depths": row_depths,
        "bank_span": round(bank_span, 4),
        "depth_y": round(depth_y, 4),
        "width_x": round(width_x, 4),
        "south_bank_y_centers": south_bank_y_centers,
        "north_bank_y_centers": north_bank_y_centers,
        "segment_x_centers": segment_x_centers,
        "shelf_length": round(shelf_len, 4),
        "shelf_depth": round(shelf_depth, 4),
        "banks_mid_y": banks_mid_y,
        "banks_top_y": banks_top_y,
        "staging_y_min": staging_y_min,
        "staging_y_max": staging_y_max,
    }


def _build_mixed_flow_world(params: WorldGenParams) -> ET.Element:
    """Build a complete ``<sdf>`` element tree for the mixed_flow archetype.

    Args:
        params: Validated world generation parameters.

    Returns:
        The root ``<sdf>`` :class:`~xml.etree.ElementTree.Element`.
    """
    geo = compute_mixed_flow_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    num_rows: int = geo["num_rows"]
    south_bank_y_centers: list[float] = geo["south_bank_y_centers"]
    north_bank_y_centers: list[float] = geo["north_bank_y_centers"]
    row_depths: list[float] = geo["row_depths"]
    segment_x_centers: list[float] = geo["segment_x_centers"]
    shelf_length: float = geo["shelf_length"]
    shelf_depth: float = geo["shelf_depth"]
    banks_top_y: float = geo["banks_top_y"]

    mu, mu2 = SURFACE_FRICTION[params.surface]

    # Root
    sdf = ET.Element("sdf", version="1.7")

    sdf.append(
        ET.Comment(
            f"\n  SimSentry: mixed_flow_warehouse.sdf\n"
            f"  Archetype : mixed_flow\n"
            f"  Warehouse : {width_x} m (x) x {depth_y:.1f} m (y), origin at floor center\n"
            f"  Aisles    : {params.num_aisles} aisles per bank, each {params.aisle_width_m} m wide\n"
            f"  Shelf rows: {num_rows} rows per bank (2 banks; {shelf_depth} m single-frame"
            f" perimeter, {2 * shelf_depth + BACK_TO_BACK_FLUE:.1f} m back-to-back interior)\n"
            f"  Shelf unit: {shelf_length} m long x {params.shelf_height_m} m tall\n"
            f"  Staging   : depth {MF_STAGING_DEPTH} m at +y (tinted ground plane)\n"
            f"  Surface   : {params.surface} (mu={mu}, mu2={mu2})\n"
            f"  Lighting  : {params.lighting_lux} lux\n"
            f"  Generated for headless CI, no textures.\n"
        )
    )

    world = ET.SubElement(sdf, "world", name="mixed_flow_warehouse")

    physics = ET.SubElement(world, "physics", type="ode")
    _set_text(physics, "max_step_size", f"{PHYSICS_STEP_S:g}")
    _set_text(physics, "real_time_update_rate", str(PHYSICS_UPDATE_RATE_HZ))
    ode_el = ET.SubElement(physics, "ode")
    solver = ET.SubElement(ode_el, "solver")
    _set_text(solver, "type", "quick")
    _set_text(solver, "iters", "50")

    _set_text(world, "gravity", "0 0 -9.81")

    _add_scene_lighting(world)

    # One collider: a seam between floor boxes jolts the robot and gives the lidar a false return.
    main_sy: float = banks_top_y + depth_y / 2.0
    main_cy: float = (banks_top_y + (-depth_y / 2.0)) / 2.0
    staging_sy: float = depth_y / 2.0 - banks_top_y
    staging_cy: float = (banks_top_y + depth_y / 2.0) / 2.0

    world.append(
        ET.Comment(
            f" Ground plane: {width_x}x{depth_y:.2f}m, surface={params.surface}, "
            f"staging tinted from y={banks_top_y} "
        )
    )
    ground = ET.SubElement(world, "model", name="ground_plane")
    _set_text(ground, "static", "true")
    _set_text(ground, "pose", _pose_str(0, 0, -GROUND_THICKNESS / 2))
    ground_link = ET.SubElement(ground, "link", name="link")
    _add_box_collision(
        ground_link, width_x, depth_y, GROUND_THICKNESS, mu, mu2, bounce_restitution=0
    )
    _add_box_visual(
        ground_link,
        width_x,
        main_sy,
        GROUND_THICKNESS,
        GROUND_AMBIENT,
        GROUND_DIFFUSE,
        name="main",
        pose=_pose_str(0, main_cy, 0),
    )
    _add_box_visual(
        ground_link,
        width_x,
        staging_sy,
        GROUND_THICKNESS,
        MF_STAGING_AMBIENT,
        MF_STAGING_AMBIENT,
        name="staging",
        pose=_pose_str(0, staging_cy, 0),
    )

    wall_z = WALL_HEIGHT / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS
    ew_y_size = depth_y

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0

    world.append(ET.Comment(f" Walls: {WALL_THICKNESS}m thick, {WALL_HEIGHT}m tall "))

    for wall_name, wx, wy, sx, sy in [
        ("wall_north", 0, north_y, ns_x_size, WALL_THICKNESS),
        ("wall_south", 0, -north_y, ns_x_size, WALL_THICKNESS),
        ("wall_east", east_x, 0, WALL_THICKNESS, ew_y_size),
        ("wall_west", -east_x, 0, WALL_THICKNESS, ew_y_size),
    ]:
        _build_static_box_model(
            world,
            name=wall_name,
            pose=_pose_str(wx, wy, wall_z),
            sx=sx,
            sy=sy,
            sz=WALL_HEIGHT,
            mu=1.0,
            mu2=1.0,
            ambient="0.5 0.5 0.5 1",
            diffuse="0.6 0.6 0.6 1",
        )

    shelf_z = params.shelf_height_m / 2.0
    seg_labels = ["a", "b", "c", "d"]
    total_shelf_models = 2 * num_rows * len(segment_x_centers)
    world.append(
        ET.Comment(
            f" Shelves: 2 banks x {num_rows} rows x {len(segment_x_centers)} segments"
            f" = {total_shelf_models} models "
        )
    )

    for bank_tag, y_centers in [("south", south_bank_y_centers), ("north", north_bank_y_centers)]:
        for row_idx, (y_center, row_depth) in enumerate(zip(y_centers, row_depths), start=1):
            for seg_x, seg_label in zip(segment_x_centers, seg_labels):
                model_name = f"shelf_{bank_tag}_row_{row_idx}_seg_{seg_label}"
                _build_static_box_model(
                    world,
                    name=model_name,
                    pose=_pose_str(seg_x, y_center, shelf_z),
                    sx=shelf_length,
                    sy=row_depth,
                    sz=params.shelf_height_m,
                    mu=1.0,
                    mu2=1.0,
                    ambient="0.5 0.5 0.5 1",
                    diffuse="0.6 0.6 0.6 1",
                )

    _append_obstacles(world, params)

    return sdf


def _compute_island_col_x_centers(width_x: float) -> list[float]:
    """Island column x-centers: evenly spaced, independent of dock bays.

    ``WI_NUM_ISLAND_COLS`` islands spread between ``WI_END_MARGIN``-wide
    perimeter corridors on the east and west sides, so the island grid
    survives any dock-bay count.

    Args:
        width_x: Warehouse x-extent (meters).

    Returns:
        Sorted list of x-coordinates (meters).
    """
    span: float = width_x - 2.0 * WI_END_MARGIN
    gap: float = (span - WI_NUM_ISLAND_COLS * WI_ISLAND_LENGTH) / (WI_NUM_ISLAND_COLS - 1)
    first: float = -span / 2.0 + WI_ISLAND_LENGTH / 2.0
    return [round(first + i * (WI_ISLAND_LENGTH + gap), 4) for i in range(WI_NUM_ISLAND_COLS)]


def compute_wide_industrial_geometry(
    params: WorldGenParams,
) -> dict:
    """Derive warehouse dimensions for the wide_industrial archetype.

    ``num_aisles`` wide corridors separate ``num_aisles + 1`` rows of
    sparse shelf islands. A loading-dock zone with divider walls
    occupies the +y end of the warehouse.

    Args:
        params: World generation parameters.

    Returns:
        A dict with keys: ``num_island_rows``, ``row_pitch``,
        ``island_span``, ``depth_y``, ``width_x``,
        ``island_row_y_centers``, ``island_col_x_centers``,
        ``dock_divider_x_centers``, ``dock_divider_cy``.
    """
    num_island_rows: int = params.num_aisles + 1
    row_pitch: float = WI_ISLAND_DEPTH + params.aisle_width_m
    island_span: float = (
        num_island_rows * WI_ISLAND_DEPTH + params.num_aisles * params.aisle_width_m
    )

    depth_y: float = island_span + WI_DOCK_DEPTH + 2 * WI_END_MARGIN
    width_x: float = WI_WIDTH_X

    # The dock zone occupies the top (near +y wall).
    # Inner face of north wall sits at y = depth_y / 2.
    dock_zone_top: float = depth_y / 2.0 - WI_END_MARGIN
    island_zone_top: float = dock_zone_top - WI_DOCK_DEPTH

    # Island row y-centers (top row first, descending).
    island_row_y_centers: list[float] = []
    for i in range(num_island_rows):
        y = island_zone_top - WI_ISLAND_DEPTH / 2.0 - i * row_pitch
        island_row_y_centers.append(round(y, 4))

    # Dock divider x-centers: WI_NUM_DOCK_BAYS - 1 dividers.
    num_dividers: int = WI_NUM_DOCK_BAYS - 1
    bay_spacing: float = width_x / WI_NUM_DOCK_BAYS
    dock_divider_x_centers: list[float] = [
        round(-width_x / 2.0 + (d + 1) * bay_spacing, 4) for d in range(num_dividers)
    ]

    # Island columns sit at bay midpoints (every other bay) so each island
    # fits cleanly inside one bay's x-range and no island straddles a
    # divider.
    island_col_x_centers: list[float] = _compute_island_col_x_centers(width_x)

    # Divider north face sits flush with the inner face of the north wall
    # at y = depth_y/2, so each divider reads as a bay wall rather than a
    # free-standing column.
    dock_divider_cy: float = round(depth_y / 2.0 - WI_DOCK_WALL_LENGTH / 2.0, 4)

    return {
        "num_island_rows": num_island_rows,
        "row_pitch": row_pitch,
        "island_span": island_span,
        "depth_y": depth_y,
        "width_x": width_x,
        "island_row_y_centers": island_row_y_centers,
        "island_col_x_centers": island_col_x_centers,
        "dock_divider_x_centers": dock_divider_x_centers,
        "dock_divider_cy": dock_divider_cy,
    }


def _build_wide_industrial_world(params: WorldGenParams) -> ET.Element:
    """Build a complete ``<sdf>`` element tree for the wide_industrial archetype.

    Args:
        params: Validated world generation parameters.

    Returns:
        The root ``<sdf>`` :class:`~xml.etree.ElementTree.Element`.
    """
    geo = compute_wide_industrial_geometry(params)
    depth_y: float = geo["depth_y"]
    width_x: float = geo["width_x"]
    num_island_rows: int = geo["num_island_rows"]
    island_row_y_centers: list[float] = geo["island_row_y_centers"]
    island_col_x_centers: list[float] = geo["island_col_x_centers"]
    dock_divider_x_centers: list[float] = geo["dock_divider_x_centers"]
    dock_divider_cy: float = geo["dock_divider_cy"]

    mu, mu2 = SURFACE_FRICTION[params.surface]

    # Root
    sdf = ET.Element("sdf", version="1.7")

    num_islands = num_island_rows * WI_NUM_ISLAND_COLS
    num_dividers = len(dock_divider_x_centers)
    sdf.append(
        ET.Comment(
            f"\n  SimSentry: wide_industrial_warehouse.sdf\n"
            f"  Archetype : wide_industrial\n"
            f"  Warehouse : {width_x} m (x) x {depth_y:.1f} m (y), origin at floor center\n"
            f"  Aisles    : {params.num_aisles} wide corridors, each {params.aisle_width_m} m wide\n"
            f"  Islands   : {num_island_rows} rows x {WI_NUM_ISLAND_COLS} cols"
            f" = {num_islands} shelf islands\n"
            f"  Dock bays : {WI_NUM_DOCK_BAYS} bays ({num_dividers} divider walls)\n"
            f"  Surface   : {params.surface} (mu={mu}, mu2={mu2})\n"
            f"  Lighting  : {params.lighting_lux} lux\n"
            f"  Generated for headless CI, no textures.\n"
        )
    )

    world = ET.SubElement(sdf, "world", name="wide_industrial_warehouse")

    physics = ET.SubElement(world, "physics", type="ode")
    _set_text(physics, "max_step_size", f"{PHYSICS_STEP_S:g}")
    _set_text(physics, "real_time_update_rate", str(PHYSICS_UPDATE_RATE_HZ))
    ode_el = ET.SubElement(physics, "ode")
    solver = ET.SubElement(ode_el, "solver")
    _set_text(solver, "type", "quick")
    _set_text(solver, "iters", "50")

    _set_text(world, "gravity", "0 0 -9.81")

    _add_scene_lighting(world)

    world.append(ET.Comment(f" Ground plane: {width_x}x{depth_y:.1f}m, surface={params.surface} "))
    _build_static_box_model(
        world,
        name="ground_plane",
        pose=_pose_str(0, 0, -GROUND_THICKNESS / 2),
        sx=width_x,
        sy=depth_y,
        sz=GROUND_THICKNESS,
        mu=mu,
        mu2=mu2,
        ambient=GROUND_AMBIENT,
        diffuse=GROUND_DIFFUSE,
        bounce_restitution=0,
    )

    wall_z = WALL_HEIGHT / 2.0
    ns_x_size = width_x + 2 * WALL_THICKNESS
    ew_y_size = depth_y

    north_y = depth_y / 2.0 + WALL_THICKNESS / 2.0
    east_x = width_x / 2.0 + WALL_THICKNESS / 2.0

    world.append(ET.Comment(f" Walls: {WALL_THICKNESS}m thick, {WALL_HEIGHT}m tall "))

    for wall_name, wx, wy, sx, sy in [
        ("wall_north", 0, north_y, ns_x_size, WALL_THICKNESS),
        ("wall_south", 0, -north_y, ns_x_size, WALL_THICKNESS),
        ("wall_east", east_x, 0, WALL_THICKNESS, ew_y_size),
        ("wall_west", -east_x, 0, WALL_THICKNESS, ew_y_size),
    ]:
        _build_static_box_model(
            world,
            name=wall_name,
            pose=_pose_str(wx, wy, wall_z),
            sx=sx,
            sy=sy,
            sz=WALL_HEIGHT,
            mu=1.0,
            mu2=1.0,
            ambient="0.5 0.5 0.5 1",
            diffuse="0.6 0.6 0.6 1",
        )

    island_z = params.shelf_height_m / 2.0
    world.append(
        ET.Comment(
            f" Shelf islands: {num_island_rows} rows x {WI_NUM_ISLAND_COLS} cols"
            f" = {num_islands} models "
        )
    )

    col_labels = [chr(ord("a") + c) for c in range(WI_NUM_ISLAND_COLS)]
    for row_idx, y_center in enumerate(island_row_y_centers, start=1):
        for col_x, col_label in zip(island_col_x_centers, col_labels):
            model_name = f"island_row_{row_idx}_col_{col_label}"
            _build_static_box_model(
                world,
                name=model_name,
                pose=_pose_str(col_x, y_center, island_z),
                sx=WI_ISLAND_LENGTH,
                sy=WI_ISLAND_DEPTH,
                sz=params.shelf_height_m,
                mu=1.0,
                mu2=1.0,
                ambient="0.5 0.5 0.5 1",
                diffuse="0.6 0.6 0.6 1",
            )

    world.append(
        ET.Comment(
            f" Dock dividers: {num_dividers} walls projecting {WI_DOCK_WALL_LENGTH}m"
            f" from north wall "
        )
    )

    for div_idx, div_x in enumerate(dock_divider_x_centers, start=1):
        model_name = f"dock_divider_{div_idx}"
        _build_static_box_model(
            world,
            name=model_name,
            pose=_pose_str(div_x, dock_divider_cy, wall_z),
            sx=WALL_THICKNESS,
            sy=WI_DOCK_WALL_LENGTH,
            sz=WALL_HEIGHT,
            mu=1.0,
            mu2=1.0,
            ambient="0.4 0.4 0.4 1",
            diffuse="0.5 0.5 0.5 1",
        )

    _append_obstacles(world, params)

    return sdf


def _build_archetype_world(params: "WorldGenParams") -> ET.Element:
    """Build the ``<sdf>`` element tree for the params' archetype.

    Args:
        params: Validated world generation parameters.

    Returns:
        The ``<sdf>`` root element.

    Raises:
        ValueError: If ``params.archetype`` is not supported.
    """
    if params.archetype == Archetype.TIGHT_AISLE.value:
        return _build_tight_aisle_world(params)
    if params.archetype == Archetype.MIXED_FLOW.value:
        return _build_mixed_flow_world(params)
    if params.archetype == Archetype.WIDE_INDUSTRIAL.value:
        return _build_wide_industrial_world(params)
    raise ValueError(f"Unknown archetype '{params.archetype}'.")


GUI_CAMERA_AIM_AHEAD_M: float = 1.5
"""How far past the start the camera aims, so the robot sits low in frame.

Kept short: a start hard against a wall takes a vantage almost above itself,
where a distant aim point swings the robot out to the frame edge."""

GUI_CAMERA_WALL_MARGIN_M: float = 0.5
"""Clearance kept between the camera and the perimeter walls.

Only enough to keep the near plane out of the wall: seeds legitimately
start within a meter of one, and a wider margin leaves their camera no
placement at all."""

GUI_CAMERA_OCCLUDER_MIN_HEIGHT_M: float = 1.0
"""Structures shorter than this cannot hide a robot from an elevated eye."""

GUI_CAMERA_ROBOT_SIGHT_Z: float = 0.2
"""Height on the robot the sightline test must reach."""

GUI_CAMERA_MIN_STANDOFF_M: float = 4.0
"""Ground distance from eye to robot, below which the drive loses its depth.

Measured on the floor plane, not eye to robot: a camera hanging directly
above the robot is meters away and still frames nothing but floor."""

GUI_CAMERA_SWING_ANGLES_RAD: tuple[float, ...] = (
    0.0,
    math.pi / 6,
    math.pi / 3,
    math.pi / 2,
)
"""How far the setback may swing off directly-behind to clear a wall."""

GUI_CAMERA_VANTAGES: tuple[tuple[float, float], ...] = (
    (6.0, 2.4),
    (8.5, 2.4),
    (4.5, 2.0),
    (11.0, 3.2),
)
"""Aisle-level vantages tried first: (setback behind start, eye height)."""

GUI_CAMERA_OVERHEAD_VANTAGES: tuple[tuple[float, float], ...] = (
    (6.0, 2.5),
    (4.0, 3.5),
    (2.5, 5.0),
    (1.0, 6.0),
)
"""Vantages tried when racking blocks every aisle-level one: (setback behind
start, clearance above the racking). Each looks down more steeply than the
last, ending almost overhead."""

ARCHETYPE_GEOMETRY: dict[str, Callable[["WorldGenParams"], dict]] = {
    Archetype.TIGHT_AISLE.value: compute_tight_aisle_geometry,
    Archetype.MIXED_FLOW.value: compute_mixed_flow_geometry,
    Archetype.WIDE_INDUSTRIAL.value: compute_wide_industrial_geometry,
}
"""Dimension helper per archetype."""

Occluder = tuple[float, float, float, float, float]
"""Plan-view footprint of a sight-blocking structure: (x_min, x_max, y_min, y_max, top_z)."""


def _model_occluder(model: ET.Element, min_height: float) -> Optional[Occluder]:
    """Return a model's plan-view occluder footprint, or None if it cannot block sight."""
    pose = model.findtext("pose")
    geometry = model.find("link/collision/geometry")
    if pose is None or geometry is None:
        return None
    values = [float(v) for v in pose.split()]
    x, y, z, yaw = values[0], values[1], values[2], values[5]
    box = geometry.find("box/size")
    cylinder = geometry.find("cylinder")
    if box is not None:
        size_x, size_y, size_z = (float(v) for v in box.text.split())
    elif cylinder is not None:
        radius = float(cylinder.findtext("radius"))
        size_x = size_y = 2.0 * radius
        size_z = float(cylinder.findtext("length"))
    else:
        return None
    top_z = z + size_z / 2.0
    if top_z < min_height:
        return None
    # A rotated rectangle blocks at least its own footprint, so the enclosing
    # axis-aligned extent keeps the test conservative.
    half_x = (abs(size_x * math.cos(yaw)) + abs(size_y * math.sin(yaw))) / 2.0
    half_y = (abs(size_x * math.sin(yaw)) + abs(size_y * math.cos(yaw))) / 2.0
    return (x - half_x, x + half_x, y - half_y, y + half_y, top_z)


def _world_occluders(world: ET.Element) -> list[Occluder]:
    """Return the plan-view footprints of every structure tall enough to hide the robot."""
    occluders = []
    for model in world.findall("model"):
        occluder = _model_occluder(model, GUI_CAMERA_OCCLUDER_MIN_HEIGHT_M)
        if occluder is not None:
            occluders.append(occluder)
    return occluders


def _segment_footprint_overlap(
    start: tuple[float, float], end: tuple[float, float], occluder: Occluder
) -> Optional[tuple[float, float]]:
    """Return the segment parameters bounding where it crosses the footprint, or None."""
    enter, exit_ = 0.0, 1.0
    axes = (
        (start[0], end[0], occluder[0], occluder[1]),
        (start[1], end[1], occluder[2], occluder[3]),
    )
    for origin, finish, low, high in axes:
        delta = finish - origin
        if abs(delta) < 1e-9:
            if origin < low or origin > high:
                return None
            continue
        near, far = (low - origin) / delta, (high - origin) / delta
        if near > far:
            near, far = far, near
        enter, exit_ = max(enter, near), min(exit_, far)
        if enter > exit_:
            return None
    return (enter, exit_)


def _sightline_clear(
    eye: tuple[float, float, float], point: tuple[float, float, float], occluders: list[Occluder]
) -> bool:
    """Report whether the eye has an unobstructed view of the point."""
    for occluder in occluders:
        overlap = _segment_footprint_overlap((eye[0], eye[1]), (point[0], point[1]), occluder)
        if overlap is None:
            continue
        # The sightline descends from eye to point, so it passes lowest where
        # it leaves the footprint.
        lowest = eye[2] + overlap[1] * (point[2] - eye[2])
        if lowest < occluder[4]:
            return False
    return True


def _interior_bounds(params: "WorldGenParams") -> tuple[float, float, float, float]:
    """Return the (x_min, x_max, y_min, y_max) a camera must stay inside."""
    geometry = ARCHETYPE_GEOMETRY[params.archetype](params)
    half_x = geometry["width_x"] / 2.0 - GUI_CAMERA_WALL_MARGIN_M
    half_y = geometry["depth_y"] / 2.0 - GUI_CAMERA_WALL_MARGIN_M
    return (-half_x, half_x, -half_y, half_y)


def _heading_direction(yaw: float) -> tuple[float, float]:
    """Return the unit vector the robot faces at its start pose."""
    return (math.cos(yaw), math.sin(yaw))


def _candidate_eyes(
    start: tuple[float, float],
    direction: tuple[float, float],
    vantages: list[tuple[float, float]],
    bounds: tuple[float, float, float, float],
) -> list[tuple[float, float, float]]:
    """Return eye candidates inside the building, best framing first.

    Swing is the outer key: the robot recedes toward the vanishing point
    only while the camera looks along its heading, and one swung off it
    loses the robot out of frame a few meters into the drive. A start hard
    against a perimeter wall has no room directly behind it, so there the
    setback swings around the robot rather than shortening; shortening it
    leaves the eye hanging overhead, framing bare floor.
    """
    x_min, x_max, y_min, y_max = bounds
    candidates = []
    for swing in GUI_CAMERA_SWING_ANGLES_RAD:
        for sign in (1.0, -1.0) if swing else (1.0,):
            angle = sign * swing
            back_x = -(direction[0] * math.cos(angle) - direction[1] * math.sin(angle))
            back_y = -(direction[0] * math.sin(angle) + direction[1] * math.cos(angle))
            for setback, height in vantages:
                eye = (start[0] + back_x * setback, start[1] + back_y * setback, height)
                if x_min <= eye[0] <= x_max and y_min <= eye[1] <= y_max:
                    candidates.append(eye)
    return candidates


def gui_camera_framing(
    params: "WorldGenParams", world: Optional[ET.Element] = None
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute the (eye, target) framing the robot's drive through a generated world.

    Prefers an aisle-level vantage behind the start looking along the robot's
    heading: the robot sits low in frame and recedes toward the vanishing
    point as it drives. Aiming down the start-to-goal line instead would
    swing the camera off the aisle whenever the route turns, since the chord
    of an L-shaped route points into racking. Vantages whose eye lands inside
    racking, or whose sightline to the robot crosses it, are rejected in
    turn; if none survives, the camera rises above the racking, where only
    the perimeter walls could block it and the eye is held clear of those.

    Args:
        params: Parameters carrying the archetype, racking height, and route.
        world: The generated ``<world>`` element. Built from ``params`` when
            omitted.

    Returns:
        ``(eye, target)`` world-frame points for a look-at camera.

    Raises:
        ValueError: If ``params`` carries no route.
    """
    if params.route_start is None or params.route_yaw is None:
        raise ValueError("gui_camera_framing needs params.route_start and params.route_yaw")
    if world is None:
        world = _build_archetype_world(params).find("world")
    start = params.route_start
    direction = _heading_direction(params.route_yaw)
    bounds = _interior_bounds(params)
    occluders = _world_occluders(world)
    target = (
        start[0] + direction[0] * GUI_CAMERA_AIM_AHEAD_M,
        start[1] + direction[1] * GUI_CAMERA_AIM_AHEAD_M,
        0.3,
    )
    robot = (start[0], start[1], GUI_CAMERA_ROBOT_SIGHT_Z)
    vantages = list(GUI_CAMERA_VANTAGES) + [
        (setback, params.shelf_height_m + clearance)
        for setback, clearance in GUI_CAMERA_OVERHEAD_VANTAGES
    ]
    eyes = _candidate_eyes(start, direction, vantages, bounds)
    if not eyes:
        # A start boxed into a corner has no room for a setback in any
        # direction; looking down at it is the only view left.
        setback, height = vantages[0]
        x_min, x_max, y_min, y_max = bounds
        eyes = [
            (
                min(max(start[0] - direction[0] * setback, x_min), x_max),
                min(max(start[1] - direction[1] * setback, y_min), y_max),
                height,
            )
        ]
    visible = [eye for eye in eyes if _sightline_clear(eye, robot, occluders)]
    for eye in visible:
        if math.dist(eye[:2], start) >= GUI_CAMERA_MIN_STANDOFF_M:
            return eye, target
    return (visible or eyes)[0], target


def gui_camera_pose(
    eye: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float, float, float, float]:
    """Convert a look-at framing into an SDF ``<camera><pose>``.

    Args:
        eye: World-frame camera position.
        target: World-frame point the camera looks at.

    Returns:
        ``(x, y, z, roll, pitch, yaw)``.
    """
    reach = math.hypot(target[0] - eye[0], target[1] - eye[1])
    yaw = math.atan2(target[1] - eye[1], target[0] - eye[0])
    pitch = math.atan2(eye[2] - target[2], reach)
    return (eye[0], eye[1], eye[2], 0.0, pitch, yaw)


def _append_gui_camera(sdf_root: ET.Element, pose: tuple[float, ...]) -> None:
    """Append a ``<gui><camera>`` default-view block to the world element."""
    world = sdf_root.find("world")
    if world is None:
        return
    gui = ET.SubElement(world, "gui", fullscreen="0")
    camera = ET.SubElement(gui, "camera", name="user_camera")
    _set_text(camera, "pose", " ".join(f"{v:.4f}" for v in pose))


def generate_sdf(params: WorldGenParams) -> str:
    """Generate a complete Gazebo SDF 1.7 world from the given parameters.

    Args:
        params: Validated world generation parameters.

    Returns:
        A pretty-printed XML string including the ``<?xml …?>`` declaration.

    Raises:
        NotImplementedError: If ``params.archetype`` is not supported.
        ValueError: If ``params.surface`` is not a recognized surface type.
    """
    archetype = params.archetype
    logger.info(
        "Generating SDF: archetype=%s, aisles=%d, width=%.1f, height=%.1f, surface=%s",
        archetype,
        params.num_aisles,
        params.aisle_width_m,
        params.shelf_height_m,
        params.surface,
    )

    if params.surface not in VALID_SURFACES:
        raise ValueError(
            f"Unknown surface '{params.surface}'. Valid options: {sorted(VALID_SURFACES)}"
        )

    sdf_root = _build_archetype_world(params)

    if params.gui_camera_pose is not None:
        _append_gui_camera(sdf_root, params.gui_camera_pose)
    elif params.route_start is not None and params.route_yaw is not None:
        world = sdf_root.find("world")
        _append_gui_camera(sdf_root, gui_camera_pose(*gui_camera_framing(params, world)))

    # Pretty-print via minidom
    rough = ET.tostring(sdf_root, encoding="unicode")
    dom = xml.dom.minidom.parseString(rough)
    pretty = dom.toprettyxml(indent="  ", encoding=None)

    # minidom inserts its own declaration; ensure it reads <?xml version="1.0" ?>
    # and strip excess blank lines that minidom tends to produce.
    lines = [line for line in pretty.splitlines() if line.strip()]
    # Replace the minidom declaration with the canonical one
    if lines and lines[0].startswith("<?xml"):
        lines[0] = '<?xml version="1.0" ?>'

    result = "\n".join(lines) + "\n"
    logger.debug("Generated SDF: %d bytes, %d lines", len(result), len(lines))
    return result


def generate_sdf_file(params: WorldGenParams, output_path: Path) -> Path:
    """Generate an SDF file and write it to disk.

    Args:
        params: Validated world generation parameters.
        output_path: Destination file path.

    Returns:
        The resolved output path.
    """
    output_path = Path(output_path)
    sdf_str = generate_sdf(params)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(sdf_str, encoding="utf-8")
    logger.info("Wrote SDF to %s", output_path)
    return output_path


def params_from_seed(seed: "ScenarioSeed") -> WorldGenParams:
    """Extract :class:`WorldGenParams` from a loaded scenario seed.

    Args:
        seed: A validated :class:`~simsentry.scenarios.loader.ScenarioSeed`.

    Returns:
        A :class:`WorldGenParams` populated from ``seed.layout``.
    """
    layout = seed.layout
    robot = seed.actors_robot
    return WorldGenParams(
        archetype=layout.archetype,
        aisle_width_m=layout.aisle_width_m,
        shelf_height_m=layout.shelf_height_m,
        num_aisles=layout.num_aisles,
        surface=layout.surface,
        lighting_lux=layout.lighting_lux if layout.lighting_lux is not None else 300.0,
        forbidden_zones=layout.forbidden_zones if layout.forbidden_zones is not None else [],
        obstacles=layout.obstacles if layout.obstacles is not None else [],
        shelf_length_m=layout.shelf_length_m,
        shelf_depth_m=layout.shelf_depth_m,
        outer_rows_against_walls=layout.outer_rows_against_walls,
        route_start=(robot.start.x, robot.start.y),
        route_yaw=robot.start.yaw,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        A configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Generate a Gazebo SDF world file for SimSentry.",
    )
    parser.add_argument(
        "--archetype",
        type=str,
        default="tight_aisle",
        choices=[a.value for a in Archetype],
        help="Warehouse layout archetype (default: tight_aisle).",
    )
    parser.add_argument(
        "--aisles",
        type=int,
        default=6,
        help="Number of parallel aisles (default: 6).",
    )
    parser.add_argument(
        "--width",
        type=float,
        default=1.7,
        help="Aisle width in meters (default: 1.7).",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=5.0,
        help="Shelf height in meters (default: 5.0).",
    )
    parser.add_argument(
        "--surface",
        type=str,
        default="dry_concrete",
        choices=sorted(VALID_SURFACES),
        help="Floor surface material (default: dry_concrete).",
    )
    parser.add_argument(
        "--lux",
        type=float,
        default=300.0,
        help="Ambient lighting in lux (default: 300).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output SDF file path.",
    )
    return parser


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = _build_arg_parser()
    args = parser.parse_args()

    gen_params = WorldGenParams(
        archetype=args.archetype,
        aisle_width_m=args.width,
        shelf_height_m=args.height,
        num_aisles=args.aisles,
        surface=args.surface,
        lighting_lux=args.lux,
    )

    out = generate_sdf_file(gen_params, Path(args.output))
    logger.info("Done → %s", out)
