# SPDX-License-Identifier: MIT
"""Plan-view robot outline: the body polygon and the lidar origin in ``base_link``.

The outline is what the clearance verdict and the route liveness checks
measure against: a convex polygon around every collision shape the robot
carries, and the position of the ``/scan`` origin inside it. Both are
expressed in the ``base_link`` frame (the URDF root link when the robot
defines no ``base_link``), x forward, y left, meters.

Both are derived from a URDF, whose STL and OBJ collision meshes are read
from their files. A built-in profile ships them as constants, and
``simsentry.yaml`` can replace either one. The same URDF geometry also
names the casters a robot rests on beside its drive wheels.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Optional

import defusedxml.ElementTree as DET
import numpy as np
from defusedxml import DefusedXmlException
from pydantic import BaseModel, field_validator, model_validator

from simsentry.collision_mesh import (
    MeshReadError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    gazebo_mesh_reference,
    is_download_url,
    mesh_triangles,
    mesh_vertices,
    read_mesh_vertices,
    resolve_mesh_path,
)

logger = logging.getLogger(__name__)

OUTLINE_SOURCE_CONFIG: str = "config"
OUTLINE_SOURCE_URDF: str = "urdf"
OUTLINE_SOURCE_USD: str = "usd"
OUTLINE_SOURCE_PROFILE: str = "profile"

BASE_LINK_NAME: str = "base_link"
SCAN_LINK_NAME_HINTS: tuple[str, ...] = ("scan", "lidar", "laser")

_RAY_SENSOR_TYPES: tuple[str, ...] = ("ray", "gpu_ray")
# Vertices per sampled circle. A circumscribed 16-gon overstates a circle
# by 2 % of its radius, so a sampled cylinder is never smaller than the body.
_CIRCLE_VERTICES: int = 16
_VERTEX_DECIMALS: int = 4
_ENCLOSURE_TOLERANCE_M: float = 1e-3
# Casters reach within 0.5 mm of the drive wheels' contact plane in every URDF
# measured, and the nearest other collision shape is 8.5 mm above it.
_CASTER_FLOOR_TOLERANCE_M: float = 0.002

SCAN_PLANE_MARGIN_M: float = 0.02
"""How far under the scan plane a shape still reaches the lidar's rays.

A robot pitches forward as it brakes and back as it accelerates, which lifts
the scan plane over the body ahead of it. The TurtleBot3 waffle's camera
housing tops out 11 mm under the plane and is returned in 5 % of runs, so a
shape within this margin is treated as one the lidar sees.
"""

Point = tuple[float, float]


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the rotation matrix for fixed-axis roll, pitch, yaw (URDF and SDF convention)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def polygon_area_m2(polygon: list[Point]) -> float:
    """Return the unsigned shoelace area of *polygon*."""
    area = 0.0
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        area += x0 * y1 - x1 * y0
    return abs(area) / 2.0


def validate_footprint(vertices: list[Point]) -> list[Point]:
    """Return *vertices* as float pairs after checking they form a polygon.

    Raises:
        ValueError: On fewer than three vertices, a non-finite coordinate,
            or a polygon with no area.
    """
    cleaned = [(float(x), float(y)) for x, y in vertices]
    if len(cleaned) < 3:
        raise ValueError(f"footprint needs at least 3 vertices (got {len(cleaned)})")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in cleaned):
        raise ValueError("footprint vertices must be finite")
    if polygon_area_m2(cleaned) <= 0.0:
        raise ValueError("footprint vertices enclose no area")
    return cleaned


def convex_hull(points: list[Point]) -> list[Point]:
    """Return the convex hull of *points* counter-clockwise, collinear points dropped."""
    unique = sorted(set(points))
    if len(unique) < 3:
        return unique

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_contains_point(
    polygon: list[Point], point: Point, tolerance_m: float = _ENCLOSURE_TOLERANCE_M
) -> bool:
    """Return whether *point* lies inside *polygon* or within *tolerance_m* of its edge."""
    px, py = point
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if _point_segment_distance(point, (x0, y0), (x1, y1)) <= tolerance_m:
            return True
        if (y0 > py) != (y1 > py):
            x_cross = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            if px < x_cross:
                inside = not inside
    return inside


def _point_segment_distance(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length_sq))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


class ScanOffset(BaseModel):
    """The lidar origin in ``base_link``.

    Attributes:
        x: Forward offset in meters.
        y: Left offset in meters.
        yaw: Heading of the lidar's zero ray relative to ``base_link``,
            in radians.
        frame: The ``frame_id`` the ``/scan`` messages are expected to
            carry, or ``None`` when unknown.
    """

    x: float
    y: float
    yaw: float = 0.0
    frame: Optional[str] = None

    model_config = {"extra": "forbid"}

    @field_validator("x", "y", "yaw")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("scan_offset values must be finite")
        return value


class LowScan(BaseModel):
    """A second planar lidar's ``LaserScan``, mounted low, recorded beside ``/scan``.

    Attributes:
        topic: The topic the scan is published on.
        origin: The lidar origin in ``base_link``, with the scan's frame.
    """

    topic: str
    origin: ScanOffset

    model_config = {"extra": "forbid"}


class ScanPlaneShape(BaseModel):
    """A collision shape of the robot that the lidar's own rays reach.

    Attributes:
        link: The link that carries the shape.
        distance_m: How far the shape stands from the lidar origin in
            plan view, 0.0 when the origin is inside it.
        below_plane_m: How far the shape's top sits under the scan
            plane, 0.0 when the shape crosses the plane.
    """

    link: str
    distance_m: float
    below_plane_m: float

    model_config = {"extra": "forbid"}


class RobotOutline(BaseModel):
    """The robot's plan-view body polygon and lidar origin.

    Attributes:
        footprint: Polygon vertices in ``base_link``, meters.
        footprint_source: Where the polygon came from: one of
            :data:`OUTLINE_SOURCE_CONFIG`, :data:`OUTLINE_SOURCE_URDF`,
            :data:`OUTLINE_SOURCE_USD`, :data:`OUTLINE_SOURCE_PROFILE`.
        scan_offset: The lidar origin, or ``None`` when unknown.
        scan_offset_source: Where the lidar origin came from; ``None``
            when ``scan_offset`` is ``None``.
    """

    footprint: list[Point]
    footprint_source: str
    scan_offset: Optional[ScanOffset] = None
    scan_offset_source: Optional[str] = None

    model_config = {"extra": "forbid"}

    @field_validator("footprint")
    @classmethod
    def _polygon(cls, vertices: list[Point]) -> list[Point]:
        return validate_footprint(vertices)

    @model_validator(mode="after")
    def _scan_source_matches_offset(self) -> "RobotOutline":
        if (self.scan_offset is None) != (self.scan_offset_source is None):
            raise ValueError("scan_offset and scan_offset_source must be set together")
        return self

    def bounding_radius_m(self) -> float:
        """Return the radius of the smallest circle about ``base_link`` enclosing the polygon."""
        return max(math.hypot(x, y) for x, y in self.footprint)

    def extent_m(self) -> tuple[float, float]:
        """Return the polygon's (length along x, width along y)."""
        xs = [x for x, _ in self.footprint]
        ys = [y for _, y in self.footprint]
        return (max(xs) - min(xs), max(ys) - min(ys))

    def vertices_outside(self, polygon: list[Point]) -> list[Point]:
        """Return the outline vertices that *polygon* does not enclose."""
        return [v for v in self.footprint if not polygon_contains_point(polygon, v)]

    def describe(self) -> str:
        """Return a one-line summary for logs and reports."""
        length, width = self.extent_m()
        text = (
            f"{length:.2f} x {width:.2f} m, bounding radius {self.bounding_radius_m():.2f} m "
            f"(footprint from {self.footprint_source})"
        )
        if self.scan_offset is None:
            return text + ", lidar origin unknown"
        frame = f" frame '{self.scan_offset.frame}'" if self.scan_offset.frame else ""
        return text + (
            f", lidar at ({self.scan_offset.x:.3f}, {self.scan_offset.y:.3f}) m "
            f"yaw {self.scan_offset.yaw:.2f} rad{frame} (from {self.scan_offset_source})"
        )


def merge_outline(
    config_footprint: Optional[list[Point]],
    config_scan_offset: Optional[ScanOffset],
    derived: Optional[RobotOutline],
    profile: Optional[RobotOutline],
) -> Optional[RobotOutline]:
    """Combine the outline sources, each component taking the first one set.

    Precedence per component: the ``simsentry.yaml`` value, then the
    outline derived from the robot's own description, then the profile's
    constants.

    Returns:
        The merged outline, or ``None`` when no source supplies a footprint.
    """
    footprint: Optional[list[Point]] = None
    footprint_source: Optional[str] = None
    if config_footprint is not None:
        footprint, footprint_source = config_footprint, OUTLINE_SOURCE_CONFIG
    elif derived is not None:
        footprint, footprint_source = derived.footprint, derived.footprint_source
    elif profile is not None:
        footprint, footprint_source = profile.footprint, profile.footprint_source
    if footprint is None or footprint_source is None:
        return None

    scan_offset: Optional[ScanOffset] = None
    scan_source: Optional[str] = None
    if config_scan_offset is not None:
        scan_offset, scan_source = config_scan_offset, OUTLINE_SOURCE_CONFIG
    elif derived is not None and derived.scan_offset is not None:
        scan_offset, scan_source = derived.scan_offset, derived.scan_offset_source
    elif profile is not None and profile.scan_offset is not None:
        scan_offset, scan_source = profile.scan_offset, profile.scan_offset_source
    return RobotOutline(
        footprint=footprint,
        footprint_source=footprint_source,
        scan_offset=scan_offset,
        scan_offset_source=scan_source,
    )


Transform = tuple[np.ndarray, np.ndarray]

_IDENTITY: Transform = (np.eye(3), np.zeros(3))


def _compose(outer: Transform, inner: Transform) -> Transform:
    rot_o, t_o = outer
    rot_i, t_i = inner
    return rot_o @ rot_i, t_o + rot_o @ t_i


def _invert(transform: Transform) -> Transform:
    rot, t = transform
    return rot.T, -(rot.T @ t)


def _floats(text: Optional[str], count: int, default: float = 0.0) -> list[float]:
    values = [float(v) for v in (text or "").split()]
    if not values:
        return [default] * count
    if len(values) != count:
        raise ValueError(f"expected {count} values, got {len(values)}: {text!r}")
    return values


def _urdf_origin(elem: Optional[ET.Element]) -> Transform:
    """Return the transform of a URDF ``<origin xyz rpy>`` child, identity when absent."""
    origin = elem.find("origin") if elem is not None else None
    if origin is None:
        return _IDENTITY
    xyz = _floats(origin.get("xyz"), 3)
    rpy = _floats(origin.get("rpy"), 3)
    return rpy_to_matrix(*rpy), np.array(xyz)


Pose = tuple[float, float, float, float, float, float]

_ZERO_POSE: Pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _sdf_pose(elem: Optional[ET.Element]) -> Pose:
    """Return an SDF ``<pose>`` child's ``x y z roll pitch yaw``, zero when absent."""
    pose = elem.find("pose") if elem is not None else None
    text = (pose.text or "") if pose is not None else ""
    if not text.strip():
        return _ZERO_POSE
    x, y, z, roll, pitch, yaw = _floats(text, 6)
    return x, y, z, roll, pitch, yaw


def _pose_transform(pose: Pose) -> Transform:
    return rpy_to_matrix(*pose[3:]), np.array(pose[:3])


def _circle_points(radius: float) -> list[tuple[float, float]]:
    circumscribed = radius / math.cos(math.pi / _CIRCLE_VERTICES)
    return [
        (circumscribed * math.cos(a), circumscribed * math.sin(a))
        for a in (2.0 * math.pi * k / _CIRCLE_VERTICES for k in range(_CIRCLE_VERTICES))
    ]


def _primitive_plan_points(geometry: ET.Element, transform: Transform) -> Optional[list[Point]]:
    """Return plan-view points that enclose a primitive collision shape.

    Boxes contribute their corners and cylinders both cap circles, each
    transformed by *transform* and projected onto the plane. A sphere
    projects to a circle about its center whatever its rotation. Returns
    ``None`` for any other shape.
    """
    rot, t = transform
    box = geometry.find("box")
    if box is not None:
        sx, sy, sz = (v / 2.0 for v in _floats(box.get("size"), 3))
        corners = [np.array([x, y, z]) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
        return [tuple((rot @ c + t)[:2]) for c in corners]
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        radius = float(cylinder.get("radius", ""))
        half_length = float(cylinder.get("length", "")) / 2.0
        points: list[Point] = []
        for z in (-half_length, half_length):
            for cx, cy in _circle_points(radius):
                points.append(tuple((rot @ np.array([cx, cy, z]) + t)[:2]))
        return points
    sphere = geometry.find("sphere")
    if sphere is not None:
        radius = float(sphere.get("radius", ""))
        return [(t[0] + cx, t[1] + cy) for cx, cy in _circle_points(radius)]
    return None


def _plan_hull(plan: np.ndarray) -> list[Point]:
    """Return the convex hull of ``(N, 2)`` plan-view points rounded to 0.1 mm."""
    if len(plan) == 0:
        return []
    plan = np.round(plan, _VERTEX_DECIMALS)
    # Only the lowest and highest point at each x can be a hull corner, so a
    # dense mesh leaves a few thousand points for the hull.
    order = np.argsort(plan[:, 0], kind="stable")
    xs, ys = plan[order, 0], plan[order, 1]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    x = xs[starts]
    corners = np.concatenate(
        [
            np.column_stack([x, np.minimum.reduceat(ys, starts)]),
            np.column_stack([x, np.maximum.reduceat(ys, starts)]),
        ]
    )
    return convex_hull([(float(px), float(py)) for px, py in corners])


def _mesh_plan_points(vertices: np.ndarray, transform: Transform) -> list[Point]:
    """Return the plan-view hull of mesh vertices placed by *transform*."""
    rot, t = transform
    return _plan_hull((vertices @ rot.T + t)[:, :2])


_TRIANGLE_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 0))


def _edge_points_at(start: np.ndarray, end: np.ndarray, z: float) -> np.ndarray:
    """Return where each edge from *start* to *end* reaches height *z*, *start* for a flat edge."""
    rise = end[:, 2] - start[:, 2]
    fraction = np.divide(z - start[:, 2], rise, out=np.zeros(len(rise)), where=rise != 0.0)
    return start + fraction[:, None] * (end - start)


def _mesh_scan_plane_reach(
    triangles: np.ndarray, origin: Point, plane_z: float, margin_m: float
) -> Optional[tuple[float, float]]:
    """Return how far a mesh's part near the scan plane stands from the lidar, and its top.

    Each triangle is cut to the heights within *margin_m* of *plane_z*. The
    distance is the plan-view distance to the nearest cut piece. It is 0 when
    the lidar origin is inside the mesh at the plane, or a piece lies over or
    under the origin, as for a primitive shape around or under the sensor.

    Args:
        triangles: A ``(T, 3, 3)`` array of placed triangles.
        origin: The lidar origin in plan view.
        plane_z: The height of the scan plane.
        margin_m: How far above or below the plane a piece still counts.

    Returns:
        The distance and the highest point of the pieces, or ``None`` when no
        triangle reaches within the margin.
    """
    low, high = plane_z - margin_m, plane_z + margin_m
    heights = triangles[..., 2]
    triangles = triangles[(heights.min(axis=1) <= high) & (heights.max(axis=1) >= low)]
    if len(triangles) == 0:
        return None
    heights = triangles[..., 2]
    corners = [triangles]
    kept = [(heights >= low) & (heights <= high)]
    for a, b in _TRIANGLE_EDGES:
        start, end = triangles[:, a], triangles[:, b]
        for level in (low, high):
            corners.append(_edge_points_at(start, end, level)[:, None])
            kept.append(((start[:, 2] - level) * (end[:, 2] - level) < 0.0)[:, None])
    pieces, in_piece = np.concatenate(corners, axis=1), np.concatenate(kept, axis=1)
    kept_first = np.argsort(~in_piece, axis=1, kind="stable")[:, : int(in_piece.sum(axis=1).max())]
    pieces = np.take_along_axis(pieces, kept_first[..., None], axis=1)
    in_piece = np.take_along_axis(in_piece, kept_first, axis=1)
    highest = float(pieces[..., 2][in_piece].max())
    if _encloses_at_height(triangles, origin, plane_z) or _covers_between(
        triangles, origin, low, high
    ):
        return 0.0, highest
    return _nearest_piece_m(pieces[..., :2], in_piece, origin), highest


def _encloses_at_height(triangles: np.ndarray, origin: Point, z: float) -> bool:
    """Return whether *origin* is inside the outline the triangles draw at height *z*."""
    above = triangles[..., 2] >= z
    ends = np.stack(
        [_edge_points_at(triangles[:, a], triangles[:, b], z)[:, :2] for a, b in _TRIANGLE_EDGES],
        axis=1,
    )
    crossed = np.stack([above[:, a] != above[:, b] for a, b in _TRIANGLE_EDGES], axis=1)
    cut = crossed.sum(axis=1) == 2
    first_two = np.argsort(~crossed[cut], axis=1, kind="stable")[:, :2]
    segments = np.take_along_axis(ends[cut], first_two[..., None], axis=1)
    (x1, x2), (y1, y2) = segments[..., 0].T, segments[..., 1].T
    ox, oy = origin
    straddles = (y1 > oy) != (y2 > oy)
    x_at = x1 + (oy - y1) * (x2 - x1) / np.where(straddles, y2 - y1, 1.0)
    # A ray from inside a closed outline crosses it an odd number of times.
    return int((straddles & (x_at > ox)).sum()) % 2 == 1


def _covers_between(triangles: np.ndarray, origin: Point, low: float, high: float) -> bool:
    """Return whether a triangle lies over or under *origin* at a height from *low* to *high*."""
    p0 = triangles[:, 0]
    e1, e2 = triangles[:, 1] - p0, triangles[:, 2] - p0
    dx, dy = origin[0] - p0[:, 0], origin[1] - p0[:, 1]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    safe = np.where(det != 0.0, det, 1.0)
    u = (dx * e2[:, 1] - e2[:, 0] * dy) / safe
    v = (e1[:, 0] * dy - dx * e1[:, 1]) / safe
    z = p0[:, 2] + u * e1[:, 2] + v * e2[:, 2]
    over = (det != 0.0) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (z >= low) & (z <= high)
    return bool(over.any())


def _nearest_piece_m(pieces: np.ndarray, in_piece: np.ndarray, origin: Point) -> float:
    """Return the plan-view distance from *origin* to the nearest of the cut pieces."""
    # Each side of a convex piece joins two of its corners, and every other such
    # segment lies inside the piece, so the nearest segment is on the nearest side.
    first, second = np.triu_indices(pieces.shape[1])
    a, ab = pieces[:, first], pieces[:, second] - pieces[:, first]
    length2 = (ab * ab).sum(axis=-1)
    along = np.divide(
        ((np.asarray(origin) - a) * ab).sum(axis=-1),
        length2,
        out=np.zeros_like(length2),
        where=length2 > 0.0,
    )
    offset = a + np.clip(along, 0.0, 1.0)[..., None] * ab - np.asarray(origin)
    distance = np.hypot(offset[..., 0], offset[..., 1])
    return float(np.where(in_piece[:, first] & in_piece[:, second], distance, np.inf).min())


def _link_transforms(root: ET.Element) -> dict[str, Transform]:
    """Return each link's transform in the root link's frame, walking the joint tree."""
    link_names = [name for link in root.findall("link") if (name := link.get("name"))]
    joints: dict[str, list[tuple[str, Transform]]] = {}
    child_links: set[str] = set()
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            continue
        parent_name, child_name = parent.get("link"), child.get("link")
        if not parent_name or not child_name:
            continue
        child_links.add(child_name)
        joints.setdefault(parent_name, []).append((child_name, _urdf_origin(joint)))

    roots = [name for name in link_names if name not in child_links]
    if not roots:
        return {}

    def walk(root_name: str) -> dict[str, Transform]:
        found: dict[str, Transform] = {root_name: _IDENTITY}
        pending = [root_name]
        while pending:
            parent_name = pending.pop()
            for child_name, joint_transform in joints.get(parent_name, []):
                if child_name in found:
                    continue
                found[child_name] = _compose(found[parent_name], joint_transform)
                pending.append(child_name)
        return found

    trees = [walk(name) for name in roots]
    if len(trees) > 1:
        # The tree that reaches base_link is the robot; the others are stray links.
        trees.sort(key=lambda tree: (BASE_LINK_NAME not in tree, -len(tree)))
        logger.warning(
            "Robot outline: URDF has %d root links (%s); measuring from '%s'",
            len(roots),
            ", ".join(roots),
            next(iter(trees[0])),
        )
    return trees[0]


def _ray_sensor_link(root: ET.Element) -> Optional[tuple[str, Pose, Optional[str]]]:
    """Return the ray sensor's ``(link name, sensor pose in the link, expected frame_id)``.

    The link a ``<gazebo reference>`` ray sensor is attached to, the one
    whose plugin remaps its output to ``scan`` first. ``None`` when the
    URDF has no ray sensor.
    """
    candidates: list[tuple[bool, str, Pose, Optional[str]]] = []
    for gazebo in root.findall("gazebo"):
        link_name = gazebo.get("reference")
        if not link_name:
            continue
        for sensor in gazebo.findall("sensor"):
            if sensor.get("type") not in _RAY_SENSOR_TYPES:
                continue
            frame = link_name
            publishes_scan = False
            for plugin in sensor.findall("plugin"):
                frame_name = plugin.findtext("frame_name")
                if frame_name and frame_name.strip():
                    frame = frame_name.strip()
                ros = plugin.find("ros")
                if ros is not None:
                    for remap in (*ros.findall("remapping"), *ros.findall("argument")):
                        left, sep, right = (remap.text or "").partition(":=")
                        if sep and left.strip() == "~/out" and right.strip().lstrip("/") == "scan":
                            publishes_scan = True
            candidates.append((publishes_scan, link_name, _sdf_pose(sensor), frame))
    if not candidates:
        return None
    candidates.sort(key=lambda c: not c[0])
    _, link_name, pose, frame = candidates[0]
    return link_name, pose, frame


def _scan_link(
    root: ET.Element, link_names: list[str]
) -> tuple[Optional[str], Pose, Optional[str]]:
    """Locate the lidar: ``(link name, sensor pose in the link, expected frame_id)``.

    The ray sensor's link wins (:func:`_ray_sensor_link`). Without a ray
    sensor, a link named after the lidar (``scan``, ``lidar``, ``laser``)
    is assumed.
    """
    sensor = _ray_sensor_link(root)
    if sensor is not None:
        return sensor
    for name in link_names:
        lowered = name.lower()
        if any(hint in lowered for hint in SCAN_LINK_NAME_HINTS):
            return name, _ZERO_POSE, name
    return None, _ZERO_POSE, None


def _collision_plan_points(
    root: ET.Element, transforms: dict[str, Transform], urdf_path: Path
) -> list[Point]:
    """Return plan-view points enclosing every collision shape of a URDF.

    Raises:
        UnreadableMeshError: If a collision mesh cannot be read.
        ValueError: If a collision shape is malformed.
    """
    points: list[Point] = []
    unreadable: list[UnreadableMesh] = []
    for link in root.findall("link"):
        name = link.get("name")
        if not name or name not in transforms:
            continue
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            if geometry is None:
                continue
            placed = _compose(transforms[name], _urdf_origin(collision))
            shape_points = _primitive_plan_points(geometry, placed)
            mesh = geometry.find("mesh")
            if shape_points is None and mesh is not None:
                reference = mesh.get("filename", "")
                scale = _floats(mesh.get("scale"), 3, default=1.0)
                try:
                    vertices = mesh_vertices(reference, scale, [urdf_path.parent])
                except MeshReadError as exc:
                    unreadable.append(UnreadableMesh(name, reference, str(exc)))
                    continue
                shape_points = _mesh_plan_points(vertices, placed)
            if shape_points is None:
                logger.warning(
                    "Robot outline: skipping collision '%s' in link '%s', which is not "
                    "a box, cylinder, sphere or mesh",
                    collision.get("name"),
                    name,
                )
                continue
            points.extend(shape_points)
    if unreadable:
        raise UnreadableMeshError(unreadable, ["robot.footprint"])
    return points


def derive_urdf_outline(
    urdf_path: Path, *, footprint: Optional[list[Point]] = None
) -> Optional[RobotOutline]:
    """Derive the robot outline from a plain URDF.

    The footprint is the convex hull of every collision shape, placed
    through the joint tree and expressed in ``base_link`` (the root link
    when there is none). Each box, cylinder and sphere counts, and so do
    the vertices of each STL or OBJ mesh. A relative mesh path is read
    from the URDF's folder. The lidar origin comes from the link that
    carries the ray sensor.

    Args:
        urdf_path: Path to a plain (non-xacro) URDF file.
        footprint: A footprint the caller already has, from
            ``robot.footprint``. When given, no collision shape is
            measured, and the outline holds this footprint beside the
            lidar origin derived from the URDF.

    Returns:
        The outline, or ``None`` when the file cannot be parsed or has no
        collision shape to measure.

    Raises:
        UnreadableMeshError: If the footprint is measured and a collision
            mesh cannot be read. It names ``robot.footprint``.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        logger.warning("Robot outline: could not parse %s (%s)", urdf_path, exc)
        return None
    if root.tag != "robot":
        logger.warning("Robot outline: %s has root <%s>, expected <robot>", urdf_path, root.tag)
        return None

    try:
        transforms = _link_transforms(root)
        if not transforms:
            logger.warning("Robot outline: %s defines no root link", urdf_path)
            return None
        if BASE_LINK_NAME in transforms:
            to_base = _invert(transforms[BASE_LINK_NAME])
            transforms = {name: _compose(to_base, tf) for name, tf in transforms.items()}
        points = _collision_plan_points(root, transforms, urdf_path) if footprint is None else []
    except UnreadableMeshError:
        raise  # A ValueError, but a refusal rather than malformed geometry.
    except (ValueError, TypeError) as exc:
        logger.warning("Robot outline: malformed geometry in %s (%s)", urdf_path, exc)
        return None

    if footprint is not None:
        hull, source = footprint, OUTLINE_SOURCE_CONFIG
    else:
        if not points:
            logger.warning(
                "Robot outline: %s has no collision shape; set robot.footprint", urdf_path
            )
            return None
        rounded = [(round(x, _VERTEX_DECIMALS), round(y, _VERTEX_DECIMALS)) for x, y in points]
        hull, source = convex_hull(rounded), OUTLINE_SOURCE_URDF
        if len(hull) < 3:
            logger.warning("Robot outline: collision shapes in %s enclose no area", urdf_path)
            return None

    link_names = [name for link in root.findall("link") if (name := link.get("name"))]
    scan_link, sensor_pose, frame = _scan_link(root, link_names)
    if scan_link is not None and _ray_sensor_link(root) is None:
        logger.warning(
            "Robot outline: no ray sensor in the URDF; assuming link '%s' is the lidar", scan_link
        )
    scan_offset: Optional[ScanOffset] = None
    if scan_link is not None and scan_link in transforms:
        rot, t = _compose(transforms[scan_link], _pose_transform(sensor_pose))
        scan_offset = ScanOffset(
            x=round(float(t[0]), _VERTEX_DECIMALS),
            y=round(float(t[1]), _VERTEX_DECIMALS),
            yaw=round(float(math.atan2(rot[1, 0], rot[0, 0])), _VERTEX_DECIMALS),
            frame=frame,
        )
    else:
        logger.warning("Robot outline: no lidar link found in %s; set robot.scan_offset", urdf_path)
    return RobotOutline(
        footprint=hull,
        footprint_source=source,
        scan_offset=scan_offset,
        scan_offset_source=OUTLINE_SOURCE_URDF if scan_offset is not None else None,
    )


def unreadable_collision_meshes(
    urdf_path: Path, *, as_converted_sdf: bool = False
) -> list[UnreadableMesh]:
    """Return the collision meshes of a URDF that cannot be read, in document order.

    A relative mesh path is read from the URDF's folder.

    Args:
        urdf_path: Path to a plain (non-xacro) URDF file.
        as_converted_sdf: Read each mesh the way the SDF that ``gz sdf -p``
            writes from the URDF names it, so a ``package://`` mesh is looked
            up and reported as ``model://``.

    Returns:
        One entry per unreadable mesh. Empty when every mesh reads or the
        file cannot be parsed.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError):
        return []
    unreadable: list[UnreadableMesh] = []
    for link in root.findall("link"):
        for mesh in link.findall("collision/geometry/mesh"):
            reference = mesh.get("filename", "")
            if as_converted_sdf:
                reference = gazebo_mesh_reference(reference)
            try:
                read_mesh_vertices(resolve_mesh_path(reference, [urdf_path.parent]))
            except MeshReadError as exc:
                unreadable.append(UnreadableMesh(link.get("name") or "?", reference, str(exc)))
    return unreadable


def urdf_url_references(urdf_path: Path) -> list[UrlReference]:
    """Return every file a URDF names by an ``http`` or ``https`` URL, in document order.

    A mesh ``filename`` of a link counts, and so does a ``<uri>`` inside a
    ``<gazebo>`` block.

    Args:
        urdf_path: Path to a plain (non-xacro) URDF file.

    Returns:
        One entry per URL. Empty when the URDF holds none or cannot be parsed.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError):
        return []
    references = [
        UrlReference(link.get("name") or "?", False, mesh.get("filename", "").strip())
        for link in root.findall("link")
        for mesh in link.iter("mesh")
    ]
    references += [UrlReference(None, False, (uri.text or "").strip()) for uri in root.iter("uri")]
    return list(
        dict.fromkeys(reference for reference in references if is_download_url(reference.url))
    )


def _lowest_z(geometry: ET.Element, transform: Transform) -> Optional[float]:
    """Return the lowest z a primitive collision shape reaches, ``None`` for any other shape."""
    rot, t = transform
    box = geometry.find("box")
    if box is not None:
        half = np.array(_floats(box.get("size"), 3)) / 2.0
        return float(t[2] - np.abs(rot[2]) @ half)
    sphere = geometry.find("sphere")
    if sphere is not None:
        return float(t[2] - float(sphere.get("radius", "")))
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        # Isaac Sim's URDF importer turns a cylinder into a capsule, whose cap reaches lower.
        radius = float(cylinder.get("radius", ""))
        half_length = float(cylinder.get("length", "")) / 2.0
        return float(t[2] - abs(rot[2, 2]) * half_length - radius)
    return None


def _z_span(geometry: ET.Element, transform: Transform) -> Optional[tuple[float, float]]:
    """Return the lowest and highest z a primitive collision shape reaches, ``None`` for a mesh."""
    rot, t = transform
    box = geometry.find("box")
    if box is not None:
        half = np.array(_floats(box.get("size"), 3)) / 2.0
        reach = float(np.abs(rot[2]) @ half)
        return float(t[2]) - reach, float(t[2]) + reach
    sphere = geometry.find("sphere")
    if sphere is not None:
        radius = float(sphere.get("radius", ""))
        return float(t[2]) - radius, float(t[2]) + radius
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        radius = float(cylinder.get("radius", ""))
        half_length = float(cylinder.get("length", "")) / 2.0
        tilt = float(rot[2, 2])
        reach = abs(tilt) * half_length + radius * math.sqrt(max(0.0, 1.0 - tilt * tilt))
        return float(t[2]) - reach, float(t[2]) + reach
    return None


def _distance_to_shape_m(points: list[Point], origin: Point) -> float:
    """Return how far *origin* is from the plan-view outline of one collision shape."""
    hull = convex_hull(
        [(round(x, _VERTEX_DECIMALS), round(y, _VERTEX_DECIMALS)) for x, y in points]
    )
    if len(hull) == 2:
        return _point_segment_distance(origin, hull[0], hull[1])
    if len(hull) < 3:
        return min(math.hypot(x - origin[0], y - origin[1]) for x, y in points)
    if polygon_contains_point(hull, origin, tolerance_m=0.0):
        return 0.0
    return min(_point_segment_distance(origin, a, b) for a, b in zip(hull, hull[1:] + hull[:1]))


def _scan_plane_reach(
    geometry: ET.Element,
    placed: Transform,
    urdf_path: Path,
    origin: Point,
    plane_z: float,
    margin_m: float,
) -> Optional[tuple[float, float]]:
    """Return how far a shape near the scan plane stands from the lidar, and its top height.

    A box, cylinder or sphere counts whole, and an STL or OBJ mesh counts by
    its part within *margin_m* of *plane_z*. ``None`` when the shape does not
    reach that far, or is a mesh that cannot be read.
    """
    span = _z_span(geometry, placed)
    points = _primitive_plan_points(geometry, placed)
    if span is not None and points is not None:
        lowest, highest = span
        if highest < plane_z - margin_m or lowest > plane_z + margin_m:
            return None
        return _distance_to_shape_m(points, origin), highest
    mesh = geometry.find("mesh")
    if mesh is None:
        return None
    scale = _floats(mesh.get("scale"), 3, default=1.0)
    try:
        triangles = mesh_triangles(mesh.get("filename", ""), scale, [urdf_path.parent])
    except MeshReadError:
        return None
    rot, t = placed
    return _mesh_scan_plane_reach(triangles @ rot.T + t, origin, plane_z, margin_m)


def shapes_in_scan_plane(
    urdf_path: Path, margin_m: float = SCAN_PLANE_MARGIN_M
) -> list[ScanPlaneShape]:
    """Return the robot's own collision shapes the lidar's rays reach.

    A box, cylinder or sphere is measured whole once its height reaches
    the scan plane. An STL or OBJ mesh is measured by its part within
    *margin_m* of the plane, and a mesh that cannot be read is left out.

    Args:
        urdf_path: Path to a plain (non-xacro) URDF file.
        margin_m: How far above or below the scan plane a shape still
            counts, because the robot pitches as it accelerates.

    Returns:
        One entry per collision shape whose height reaches the scan
        plane, nearest first. Empty when the URDF cannot be parsed, no
        lidar link was found, or no shape reaches the plane.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError):
        return []
    if root.tag != "robot":
        return []

    try:
        transforms = _link_transforms(root)
        if not transforms:
            return []
        if BASE_LINK_NAME in transforms:
            to_base = _invert(transforms[BASE_LINK_NAME])
            transforms = {name: _compose(to_base, tf) for name, tf in transforms.items()}

        link_names = [name for link in root.findall("link") if (name := link.get("name"))]
        scan_link, sensor_pose, _ = _scan_link(root, link_names)
        if scan_link is None or scan_link not in transforms:
            return []
        _, sensor_t = _compose(transforms[scan_link], _pose_transform(sensor_pose))
        origin = (float(sensor_t[0]), float(sensor_t[1]))
        plane_z = float(sensor_t[2])

        found: list[ScanPlaneShape] = []
        for link in root.findall("link"):
            name = link.get("name")
            if not name or name not in transforms:
                continue
            for collision in link.findall("collision"):
                geometry = collision.find("geometry")
                if geometry is None:
                    continue
                placed = _compose(transforms[name], _urdf_origin(collision))
                reach = _scan_plane_reach(geometry, placed, urdf_path, origin, plane_z, margin_m)
                if reach is None:
                    continue
                distance_m, highest = reach
                found.append(
                    ScanPlaneShape(
                        link=name,
                        distance_m=round(distance_m, 4),
                        below_plane_m=round(max(0.0, plane_z - highest), 4),
                    )
                )
    except (ValueError, TypeError) as exc:
        logger.warning("Robot outline: malformed geometry in %s (%s)", urdf_path, exc)
        return []
    return sorted(found, key=lambda shape: shape.distance_m)


class LidarMount(NamedTuple):
    """Where a URDF's lidar is: its link, and the sensor's pose in that link.

    Attributes:
        link: The link the lidar is on.
        xyz_m: The sensor's position in the link.
        rpy_rad: The sensor's roll, pitch and yaw in the link.
    """

    link: str
    xyz_m: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]


def urdf_lidar_mount(urdf_path: Path) -> Optional[LidarMount]:
    """Return where a URDF's lidar is, the mount the outline's lidar origin is read from.

    Args:
        urdf_path: Path to a plain URDF.

    Returns:
        The link a ray sensor is attached to, the one whose plugin publishes
        on ``scan`` first, with the sensor's ``<pose>``. Without a ray
        sensor, a link named after the lidar, at the link's origin.
        ``None`` when the URDF has neither or cannot be parsed.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError):
        return None
    if root.tag != "robot":
        return None
    link_names = [name for link in root.findall("link") if (name := link.get("name"))]
    link, pose, _ = _scan_link(root, link_names)
    if link is None:
        return None
    return LidarMount(link=link, xyz_m=pose[:3], rpy_rad=pose[3:])


class CasterSearch(NamedTuple):
    """The casters a URDF robot rests on, and the collision meshes the search could not read.

    Attributes:
        links: The caster link names in document order.
        unreadable_meshes: The collision meshes of the drive wheels and of
            the links that could be casters, left out of the search because
            they could not be read.
    """

    links: list[str]
    unreadable_meshes: list[UnreadableMesh]


def urdf_caster_links(
    urdf_path: Path, wheel_joints: Sequence[str], *, exclude_links: Sequence[str] = ()
) -> CasterSearch:
    """Return the links a URDF robot rests on beside its drive wheels.

    A caster is a link joined to the root link through fixed joints only,
    whose box, sphere, cylinder or STL or OBJ mesh collision reaches within
    2 mm of the lowest point of the drive wheels' collisions. The root link
    is never a caster. A relative mesh path is read from the URDF's folder.

    Args:
        urdf_path: Path to a plain URDF.
        wheel_joints: The drive-wheel joint names.
        exclude_links: Links never counted as casters, such as the chassis.

    Returns:
        The caster links, empty when the drive wheels have no collision the
        search can measure, and the meshes of drive wheels and possible
        casters it could not read.

    Raises:
        ValueError: If the file cannot be parsed, its root element is not
            ``<robot>``, a wheel joint is not in it, or a collision shape
            is malformed.
    """
    try:
        root = DET.parse(urdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise ValueError(f"could not parse {urdf_path} ({exc})") from exc
    if root.tag != "robot":
        raise ValueError(f"{urdf_path} has root <{root.tag}>, expected <robot>")

    parents: dict[str, tuple[str, str]] = {}
    wheel_links: set[str] = set()
    for joint in root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None or not child.get("link"):
            continue
        parents[child.get("link")] = (parent.get("link") or "", joint.get("type") or "")
        if joint.get("name") in wheel_joints:
            wheel_links.add(child.get("link"))
    joint_names = {joint.get("name") for joint in root.findall("joint")}
    missing = [name for name in wheel_joints if name not in joint_names]
    if missing:
        raise ValueError(f"{urdf_path.name} has no joint named {', '.join(missing)}")

    transforms = _link_transforms(root)
    if not transforms:
        return CasterSearch([], [])
    root_link = next(iter(transforms))

    def fixed_to_root(name: str) -> bool:
        while name != root_link:
            if name not in parents or parents[name][1] != "fixed":
                return False
            name = parents[name][0]
        return True

    lowest: dict[str, float] = {}
    unreadable: list[UnreadableMesh] = []
    try:
        for link in root.findall("link"):
            name = link.get("name")
            if not name or name not in transforms:
                continue
            for collision in link.findall("collision"):
                geometry = collision.find("geometry")
                if geometry is None:
                    continue
                placed = _compose(transforms[name], _urdf_origin(collision))
                z = _lowest_z(geometry, placed)
                mesh = geometry.find("mesh")
                if z is None and mesh is not None:
                    reference = mesh.get("filename", "")
                    scale = _floats(mesh.get("scale"), 3, default=1.0)
                    try:
                        vertices = mesh_vertices(reference, scale, [urdf_path.parent])
                    except MeshReadError as exc:
                        unreadable.append(UnreadableMesh(name, reference, str(exc)))
                        continue
                    rot, t = placed
                    z = float((vertices @ rot[2]).min() + t[2])
                if z is not None:
                    lowest[name] = min(z, lowest.get(name, z))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{urdf_path.name} has a malformed collision shape ({exc})") from exc

    def could_be_caster(name: str) -> bool:
        return (
            name != root_link
            and name not in wheel_links
            and name not in exclude_links
            and fixed_to_root(name)
        )

    unreadable = [
        mesh for mesh in unreadable if mesh.link in wheel_links or could_be_caster(mesh.link)
    ]
    wheel_z = [lowest[name] for name in wheel_links if name in lowest]
    if not wheel_z:
        return CasterSearch([], unreadable)
    contact_z = min(wheel_z)
    links = [
        name
        for name in lowest
        if could_be_caster(name) and lowest[name] <= contact_z + _CASTER_FLOOR_TOLERANCE_M
    ]
    return CasterSearch(links, unreadable)
