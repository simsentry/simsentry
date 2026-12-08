# SPDX-License-Identifier: MIT
"""Tests for simsentry.robot_outline: geometry helpers, URDF derivation, source merge."""

from __future__ import annotations

import logging
import math
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from simsentry.collision_mesh import (
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    read_mesh_vertices,
)
from simsentry.robot_outline import (
    OUTLINE_SOURCE_CONFIG,
    OUTLINE_SOURCE_PROFILE,
    OUTLINE_SOURCE_URDF,
    RobotOutline,
    ScanOffset,
    convex_hull,
    derive_urdf_outline,
    merge_outline,
    polygon_area_m2,
    polygon_contains_point,
    rpy_to_matrix,
    shapes_in_scan_plane,
    unreadable_collision_meshes,
    urdf_caster_links,
    urdf_lidar_mount,
    urdf_url_references,
    validate_footprint,
)

_SQUARE = [(0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)]


def _urdf(body: str) -> str:
    return f'<?xml version="1.0"?>\n<robot name="t">\n{body}\n</robot>\n'


def _link(name: str, collision: str = "") -> str:
    return f'<link name="{name}">{collision}</link>'


def _box(size: str, origin: str = "") -> str:
    return f'<collision>{origin}<geometry><box size="{size}"/></geometry></collision>'


def _cylinder(radius: float, length: float, origin: str = "") -> str:
    return (
        f'<collision>{origin}<geometry><cylinder radius="{radius}" '
        f'length="{length}"/></geometry></collision>'
    )


def _joint(
    parent: str, child: str, xyz: str = "0 0 0", rpy: str = "0 0 0", joint_type: str = "fixed"
) -> str:
    return (
        f'<joint name="{parent}_to_{child}" type="{joint_type}"><parent link="{parent}"/>'
        f'<child link="{child}"/><origin xyz="{xyz}" rpy="{rpy}"/></joint>'
    )


def _sphere(radius: float) -> str:
    return f'<collision><geometry><sphere radius="{radius}"/></geometry></collision>'


def _mesh(filename: str, attributes: str = "", origin: str = "") -> str:
    return f'<collision>{origin}<geometry><mesh filename="{filename}" {attributes}/></geometry></collision>'


_WHEEL_JOINTS = ("base_link_to_wheel_l", "base_link_to_wheel_r")


def _diff_drive(*extra: str) -> str:
    """A chassis whose 0.05 m wheels touch the floor at z = -0.05, plus *extra* links and joints."""
    return _urdf(
        _link("base_link", _box("0.4 0.3 0.1", '<origin xyz="0 0 0.05"/>'))
        + _link("wheel_l", _cylinder(0.05, 0.02))
        + _link("wheel_r", _cylinder(0.05, 0.02))
        + _joint("base_link", "wheel_l", xyz="0 0.17 0", rpy="1.5708 0 0", joint_type="continuous")
        + _joint("base_link", "wheel_r", xyz="0 -0.17 0", rpy="1.5708 0 0", joint_type="continuous")
        + "".join(extra)
    )


def _ray_sensor(
    reference: str, frame_name: str | None = None, remap: bool = True, pose: str | None = None
) -> str:
    frame = f"<frame_name>{frame_name}</frame_name>" if frame_name else ""
    ros = "<ros><remapping>~/out:=scan</remapping></ros>" if remap else "<ros/>"
    pose_element = f"<pose>{pose}</pose>" if pose else ""
    return (
        f'<gazebo reference="{reference}"><sensor type="ray" name="s">{pose_element}'
        f'<plugin name="p" filename="libgazebo_ros_ray_sensor.so">{ros}{frame}</plugin>'
        "</sensor></gazebo>"
    )


# base_footprint (massless root) -> base_link with a 0.4 x 0.3 box shifted
# 0.05 m forward -> lidar_link 0.1 m ahead, turned to face backwards.
_BOX_BOT = _urdf(
    _link("base_footprint")
    + _link("base_link", _box("0.4 0.3 0.2", '<origin xyz="0.05 0 0.1"/>'))
    + _link("lidar_link")
    + _joint("base_footprint", "base_link", xyz="0 0 0.05")
    + _joint("base_link", "lidar_link", xyz="0.1 0 0.2", rpy="0 0 3.14159")
    + _ray_sensor("lidar_link", frame_name="laser")
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "robot.urdf"
    path.write_text(text, encoding="utf-8")
    return path


def _write_stl(path: Path, triangles: np.ndarray) -> Path:
    """Write ``(T, 3, 3)`` triangles as a binary STL file."""
    records = np.zeros(
        len(triangles), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")]
    )
    records["v"] = triangles
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(triangles)) + records.tobytes())
    return path


def _box_triangles(low: tuple[float, float, float], high: tuple[float, float, float]) -> np.ndarray:
    corners = np.array(
        [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
    )
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]  # fmt: skip
    return corners[np.array(faces)]


class TestGeometryHelpers:
    def test_hull_drops_interior_and_collinear_points(self) -> None:
        points = _SQUARE + [(0.0, 0.0), (0.5, 0.0), (0.1, 0.2)]
        hull = convex_hull(points)
        assert sorted(hull) == sorted(_SQUARE)

    def test_hull_is_counter_clockwise(self) -> None:
        hull = convex_hull(_SQUARE)
        signed = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(hull, hull[1:] + hull[:1]))
        assert signed > 0

    def test_area(self) -> None:
        assert polygon_area_m2(_SQUARE) == pytest.approx(1.0)

    @pytest.mark.parametrize("shape", ["blob", "ring", "grid", "box"])
    def test_a_mesh_outline_is_the_hull_of_every_vertex(self, tmp_path: Path, shape: str) -> None:
        rng = np.random.default_rng(len(shape))
        count = 30_000
        if shape == "blob":
            points = rng.normal(size=(count, 3)) * 0.1
        elif shape == "ring":
            angle = rng.uniform(0.0, 2.0 * math.pi, count)
            points = np.column_stack(
                [0.1 * np.cos(angle), 0.1 * np.sin(angle), rng.uniform(0.0, 0.1, count)]
            )
        elif shape == "grid":
            points = rng.integers(-5, 6, size=(count, 3)) * 0.01
        else:
            points = rng.uniform(-0.2, 0.2, size=(count, 3))
        mesh = _write_stl(tmp_path / "part.stl", points.reshape(-1, 3, 3))
        origin = '<origin xyz="0.1 -0.2 0.3" rpy="0.3 -0.2 1.1"/>'
        outline = derive_urdf_outline(
            _write(tmp_path, _urdf(_link("base_link", _mesh(mesh.name, origin=origin))))
        )
        assert outline is not None
        rot = rpy_to_matrix(0.3, -0.2, 1.1)
        placed = read_mesh_vertices(mesh) @ rot.T + np.array([0.1, -0.2, 0.3])
        every_vertex = [
            (round(float(x), 4), round(float(y), 4)) for x, y in np.round(placed[:, :2], 4)
        ]
        assert outline.footprint == convex_hull(every_vertex)

    @pytest.mark.parametrize(
        ("vertices", "reason"),
        [
            ([(0.0, 0.0), (1.0, 0.0)], "at least 3"),
            ([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], "no area"),
            ([(0.0, 0.0), (1.0, 0.0), (float("nan"), 1.0)], "finite"),
        ],
    )
    def test_validate_footprint_rejects(self, vertices: list, reason: str) -> None:
        with pytest.raises(ValueError, match=reason):
            validate_footprint(vertices)

    def test_contains_point(self) -> None:
        assert polygon_contains_point(_SQUARE, (0.0, 0.0))
        assert polygon_contains_point(_SQUARE, (0.5, 0.0))
        assert polygon_contains_point(_SQUARE, (0.5005, 0.0))
        assert not polygon_contains_point(_SQUARE, (0.6, 0.0))
        assert not polygon_contains_point(_SQUARE, (0.0, -0.51))

    def test_rpy_yaw_quarter_turn_maps_x_to_y(self) -> None:
        rot = rpy_to_matrix(0.0, 0.0, math.pi / 2)
        assert np.allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])


class TestRobotOutlineModel:
    def test_measures(self) -> None:
        outline = RobotOutline(
            footprint=[(0.3, 0.2), (0.3, -0.2), (-0.1, -0.2), (-0.1, 0.2)],
            footprint_source=OUTLINE_SOURCE_PROFILE,
        )
        assert outline.extent_m() == pytest.approx((0.4, 0.4))
        assert outline.bounding_radius_m() == pytest.approx(math.hypot(0.3, 0.2))
        assert outline.vertices_outside(_SQUARE) == []
        assert outline.vertices_outside([(0.2, 0.2), (0.2, -0.2), (-0.2, -0.2), (-0.2, 0.2)]) == [
            (0.3, 0.2),
            (0.3, -0.2),
        ]

    def test_describe_names_sources(self) -> None:
        outline = RobotOutline(
            footprint=_SQUARE,
            footprint_source=OUTLINE_SOURCE_URDF,
            scan_offset=ScanOffset(x=0.1, y=0.0, yaw=0.0, frame="laser"),
            scan_offset_source=OUTLINE_SOURCE_CONFIG,
        )
        text = outline.describe()
        assert text.startswith("1.00 x 1.00 m, bounding radius 0.71 m (footprint from urdf)")
        assert "lidar at (0.100, 0.000) m yaw 0.00 rad frame 'laser' (from config)" in text
        bare = RobotOutline(footprint=_SQUARE, footprint_source=OUTLINE_SOURCE_URDF)
        assert bare.describe().endswith("lidar origin unknown")

    def test_scan_offset_and_source_travel_together(self) -> None:
        with pytest.raises(ValidationError):
            RobotOutline(
                footprint=_SQUARE,
                footprint_source=OUTLINE_SOURCE_URDF,
                scan_offset=ScanOffset(x=0.0, y=0.0),
            )
        with pytest.raises(ValidationError):
            RobotOutline(
                footprint=_SQUARE,
                footprint_source=OUTLINE_SOURCE_URDF,
                scan_offset_source=OUTLINE_SOURCE_URDF,
            )

    def test_polygon_validation_and_extra_forbid(self) -> None:
        with pytest.raises(ValidationError):
            RobotOutline(footprint=[(0.0, 0.0), (1.0, 0.0)], footprint_source="urdf")
        with pytest.raises(ValidationError):
            RobotOutline(footprint=_SQUARE, footprint_source="urdf", rogue=1)
        with pytest.raises(ValidationError):
            ScanOffset(x=float("inf"), y=0.0)


class TestDeriveUrdfOutline:
    def test_box_bot_footprint_in_base_link(self, tmp_path: Path) -> None:
        outline = derive_urdf_outline(_write(tmp_path, _BOX_BOT))
        assert outline is not None
        assert outline.footprint_source == OUTLINE_SOURCE_URDF
        assert sorted(outline.footprint) == sorted(
            [(-0.15, -0.15), (0.25, -0.15), (0.25, 0.15), (-0.15, 0.15)]
        )

    def test_box_bot_lidar_from_ray_sensor(self, tmp_path: Path) -> None:
        outline = derive_urdf_outline(_write(tmp_path, _BOX_BOT))
        assert outline is not None
        assert outline.scan_offset_source == OUTLINE_SOURCE_URDF
        assert outline.scan_offset is not None
        assert outline.scan_offset.x == pytest.approx(0.1)
        assert outline.scan_offset.y == pytest.approx(0.0)
        assert abs(outline.scan_offset.yaw) == pytest.approx(math.pi, abs=1e-4)
        assert outline.scan_offset.frame == "laser"

    def test_wheels_widen_the_hull(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.2 0.2 0.1"))
            + _link("wheel_l", _cylinder(0.05, 0.02))
            + _link("wheel_r", _cylinder(0.05, 0.02))
            + _joint("base_link", "wheel_l", xyz="0 0.15 0", rpy="-1.5707963 0 0")
            + _joint("base_link", "wheel_r", xyz="0 -0.15 0", rpy="-1.5707963 0 0")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        length, width = outline.extent_m()
        assert width == pytest.approx(0.32, abs=1e-3)
        assert length == pytest.approx(0.2, abs=1e-3)

    def test_sampled_circles_never_under_read(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.1 0.1 0.1"))
            + _link("caster", '<collision><geometry><sphere radius="0.05"/></geometry></collision>')
            + _joint("base_link", "caster", xyz="0.3 0 -0.05")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert max(x for x, _ in outline.footprint) >= 0.35
        assert max(y for _, y in outline.footprint) >= 0.05

    def test_rotated_box_projects_rotated(self, tmp_path: Path) -> None:
        urdf = _urdf(_link("base_link", _box("0.4 0.2 0.1", '<origin rpy="0 0 1.5707963"/>')))
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.extent_m() == pytest.approx((0.2, 0.4), abs=1e-3)

    def test_expressed_in_base_link_not_the_root(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_footprint")
            + _link("base_link", _box("0.2 0.2 0.1"))
            + _joint("base_footprint", "base_link", xyz="1.0 2.0 0.1", rpy="0 0 1.5707963")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.bounding_radius_m() == pytest.approx(math.hypot(0.1, 0.1), abs=1e-3)

    def test_no_base_link_uses_the_root(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("chassis", _box("0.2 0.2 0.1"))
            + _link("lidar_top")
            + _joint("chassis", "lidar_top", xyz="0.05 0 0.3")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.extent_m() == pytest.approx((0.2, 0.2))
        assert outline.scan_offset is not None
        assert outline.scan_offset.x == pytest.approx(0.05)

    def test_lidar_name_fallback_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.2 0.2 0.1"))
            + _link("front_laser")
            + _joint("base_link", "front_laser", xyz="0.08 0.01 0.2")
        )
        with caplog.at_level(logging.WARNING):
            outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.scan_offset == ScanOffset(x=0.08, y=0.01, yaw=0.0, frame="front_laser")
        assert "assuming link 'front_laser' is the lidar" in caplog.text

    def test_ray_sensor_that_publishes_scan_wins(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.2 0.2 0.1"))
            + _link("rear_ray")
            + _link("front_ray")
            + _joint("base_link", "rear_ray", xyz="-0.1 0 0.2")
            + _joint("base_link", "front_ray", xyz="0.1 0 0.2")
            + _ray_sensor("rear_ray", remap=False)
            + _ray_sensor("front_ray")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.scan_offset is not None
        assert outline.scan_offset.x == pytest.approx(0.1)
        assert outline.scan_offset.frame == "front_ray"

    def test_sensor_pose_adds_to_the_link(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.2 0.2 0.1"))
            + _link("mast")
            + _joint("base_link", "mast", xyz="0.1 0 0.2")
            + '<gazebo reference="mast"><sensor type="gpu_ray" name="s">'
            "<pose>0.02 0 0.05 0 0 0</pose></sensor></gazebo>"
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.scan_offset is not None
        assert outline.scan_offset.x == pytest.approx(0.12)
        assert outline.scan_offset.frame == "mast"

    def test_no_lidar_leaves_scan_offset_unknown(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            outline = derive_urdf_outline(
                _write(tmp_path, _urdf(_link("base_link", _box("0.2 0.2 0.1"))))
            )
        assert outline is not None
        assert outline.scan_offset is None
        assert outline.scan_offset_source is None
        assert "set robot.scan_offset" in caplog.text

    def test_mesh_collisions_are_measured_from_their_vertices(
        self, tmp_path: Path, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "meshes" / "chassis.stl", (0.4, 0.3, 0.15))
        write_box_stl(tmp_path / "meshes" / "wheel.stl", (200.0, 200.0, 40.0))
        wheel = _mesh("meshes/wheel.stl", 'scale="0.001 0.001 0.001"', '<origin rpy="1.5708 0 0"/>')
        urdf = _urdf(
            _link("base_link", _mesh("meshes/chassis.stl", origin='<origin xyz="0 0 0.025"/>'))
            + _link("wheel_l", wheel)
            + _link("wheel_r", wheel)
            + _joint("base_link", "wheel_l", xyz="0 0.15 0", joint_type="continuous")
            + _joint("base_link", "wheel_r", xyz="0 -0.15 0", joint_type="continuous")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert outline.extent_m() == pytest.approx((0.4, 0.34), abs=1e-3)
        assert outline.bounding_radius_m() == pytest.approx(0.25, abs=1e-3)

    def test_an_unreadable_mesh_is_refused_naming_the_footprint(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _mesh("meshes/body.dae")) + _link("lidar", _cylinder(0.04, 0.02))
        )
        with pytest.raises(UnreadableMeshError) as caught:
            derive_urdf_outline(_write(tmp_path, urdf))
        assert caught.value.fields == ("robot.footprint",)
        assert caught.value.meshes == (
            UnreadableMesh(
                "base_link", "meshes/body.dae", "SimSentry reads STL and OBJ meshes only"
            ),
        )

    def test_a_missing_mesh_file_is_refused(self, tmp_path: Path) -> None:
        urdf = _urdf(_link("base_link", _mesh("body.stl")))
        with pytest.raises(UnreadableMeshError, match=f"no file at {tmp_path}/body.stl"):
            derive_urdf_outline(_write(tmp_path, urdf))

    def test_a_given_footprint_reads_no_mesh_and_keeps_the_lidar(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _mesh("meshes/body.dae"))
            + _link("lidar_link")
            + _joint("base_link", "lidar_link", xyz="0.1 0 0.2")
            + _ray_sensor("lidar_link")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf), footprint=_SQUARE)
        assert outline is not None
        assert outline.footprint == _SQUARE
        assert outline.footprint_source == OUTLINE_SOURCE_CONFIG
        assert outline.scan_offset is not None
        assert outline.scan_offset.x == pytest.approx(0.1)
        assert outline.scan_offset_source == OUTLINE_SOURCE_URDF

    def test_no_collision_returns_none(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            assert derive_urdf_outline(_write(tmp_path, _urdf(_link("base_link")))) is None
        assert "has no collision shape; set robot.footprint" in caplog.text

    def test_multi_root_measures_the_base_link_tree(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("stray", _box("9 9 9"))
            + _link("base_link", _box("0.2 0.2 0.1"))
            + _link("wheel", _cylinder(0.05, 0.02))
            + _joint("base_link", "wheel", xyz="0 0.15 0", rpy="-1.5707963 0 0")
        )
        outline = derive_urdf_outline(_write(tmp_path, urdf))
        assert outline is not None
        assert max(y for _, y in outline.footprint) == pytest.approx(0.16, abs=1e-3)
        assert max(x for x, _ in outline.footprint) < 1.0

    @pytest.mark.parametrize("text", ["<robot><link", "<sdf></sdf>"])
    def test_unparseable_or_foreign_root_returns_none(self, tmp_path: Path, text: str) -> None:
        assert derive_urdf_outline(_write(tmp_path, text)) is None

    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        assert derive_urdf_outline(tmp_path / "ghost.urdf") is None

    def test_malformed_geometry_returns_none(self, tmp_path: Path) -> None:
        urdf = _urdf(_link("base_link", _box("0.2 0.2")))
        assert derive_urdf_outline(_write(tmp_path, urdf)) is None


class TestUnreadableCollisionMeshes:
    def test_lists_each_unreadable_mesh_in_document_order(
        self, tmp_path: Path, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "meshes" / "chassis.stl", (0.4, 0.3, 0.15))
        urdf = _urdf(
            _link("base_link", _mesh("meshes/chassis.stl") + _mesh("meshes/bumper.dae"))
            + _link("wheel_l", _mesh("meshes/wheel.stl") + _cylinder(0.1, 0.04))
        )
        assert unreadable_collision_meshes(_write(tmp_path, urdf)) == [
            UnreadableMesh(
                "base_link", "meshes/bumper.dae", "SimSentry reads STL and OBJ meshes only"
            ),
            UnreadableMesh(
                "wheel_l", "meshes/wheel.stl", f"no file at {tmp_path}/meshes/wheel.stl"
            ),
        ]

    def test_readable_meshes_list_nothing(
        self, tmp_path: Path, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "body.stl", (0.4, 0.3, 0.15))
        urdf = _urdf(_link("base_link", _mesh("body.stl")))
        assert unreadable_collision_meshes(_write(tmp_path, urdf)) == []

    def test_an_unparsable_file_lists_nothing(self, tmp_path: Path) -> None:
        assert unreadable_collision_meshes(_write(tmp_path, "<robot")) == []

    def test_a_url_mesh_and_a_url_in_a_gazebo_block_are_named_once_each(
        self, tmp_path: Path
    ) -> None:
        url = "https://fuel.example.com/1.0/a/models/part/1/files/meshes/body.stl"
        mesh = f'<geometry><mesh filename="{url}"/></geometry>'
        urdf = _urdf(
            f'<link name="base_link"><visual>{mesh}</visual><collision>{mesh}</collision></link>'
            + _link("wheel", _mesh("meshes/wheel.stl"))
            + '<gazebo reference="base_link"><visual><material><script>'
            "<uri>http://fuel.example.com/skin.material</uri></script></material></visual></gazebo>"
        )
        assert urdf_url_references(_write(tmp_path, urdf)) == [
            UrlReference("base_link", False, url),
            UrlReference(None, False, "http://fuel.example.com/skin.material"),
        ]

    def test_a_urdf_of_local_files_names_no_url(self, tmp_path: Path) -> None:
        urdf = _urdf(_link("base_link", _mesh("package://robot/body.stl")))
        assert urdf_url_references(_write(tmp_path, urdf)) == []
        assert urdf_url_references(_write(tmp_path, "<robot")) == []

    def test_as_the_converted_sdf_a_package_mesh_is_looked_up_as_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "install" / "share" / "robot" / "wheel.stl", (0.1, 0.02, 0.1))
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        path = _write(tmp_path, _urdf(_link("wheel", _mesh("package://robot/wheel.stl"))))
        assert unreadable_collision_meshes(path) == []
        assert unreadable_collision_meshes(path, as_converted_sdf=True) == [
            UnreadableMesh(
                "wheel",
                "model://robot/wheel.stl",
                "not found in ~/.gazebo/models or on GAZEBO_MODEL_PATH",
            )
        ]


class TestShapesInScanPlane:
    """A lidar link at (0.12, 0, 0.24) in base_link, whose own cylinder encloses it."""

    def _robot(self, tmp_path: Path, body: str) -> Path:
        return _write(
            tmp_path,
            _urdf(
                _link("base_link", body)
                + _link("base_scan", _cylinder(0.03, 0.03))
                + _joint("base_link", "base_scan", xyz="0.12 0 0.24")
            ),
        )

    def test_a_mesh_counts_by_its_part_at_scan_height(self, tmp_path: Path) -> None:
        # A slab that reaches under the lidar, and a mast at its rear that crosses the plane.
        body = np.concatenate(
            [
                _box_triangles((-0.2, -0.15, 0.0), (0.2, 0.15, 0.07)),
                _box_triangles((-0.2, -0.03, 0.07), (-0.14, 0.03, 0.3)),
            ]
        )
        _write_stl(tmp_path / "body.stl", body)
        shapes = shapes_in_scan_plane(self._robot(tmp_path, _mesh("body.stl")))
        assert [(s.link, s.distance_m, s.below_plane_m) for s in shapes] == [
            ("base_scan", 0.0, 0.0),
            ("base_link", 0.26, 0.0),
        ]

    @pytest.mark.parametrize(("top_m", "below_m"), [(0.225, 0.015), (0.21, None)])
    def test_a_mesh_under_the_plane(
        self, tmp_path: Path, top_m: float, below_m: float | None
    ) -> None:
        _write_stl(tmp_path / "block.stl", _box_triangles((-0.2, -0.05, 0.0), (-0.1, 0.05, top_m)))
        shapes = shapes_in_scan_plane(self._robot(tmp_path, _mesh("block.stl")))
        found = {s.link: s.below_plane_m for s in shapes}
        assert found.get("base_link") == below_m

    @pytest.mark.parametrize(
        ("parts", "distance_m", "below_m"),
        [
            # A mast behind the lidar and a camera block ahead of it, both crossing the plane.
            (
                [
                    ((-0.2, -0.03, 0.07), (-0.14, 0.03, 0.3)),
                    ((0.18, -0.03, 0.07), (0.2, 0.03, 0.3)),
                ],
                0.06,
                0.0,
            ),
            # Four walls around the lidar, 0.09 m from it on every side.
            (
                [
                    ((0.21, -0.1, 0.1), (0.22, 0.1, 0.3)),
                    ((0.02, -0.1, 0.1), (0.03, 0.1, 0.3)),
                    ((0.02, 0.09, 0.1), (0.22, 0.1, 0.3)),
                    ((0.02, -0.1, 0.1), (0.22, -0.09, 0.3)),
                ],
                0.09,
                0.0,
            ),
            # A closed housing around the lidar, whose top and bottom are outside the margin.
            ([((0.07, -0.05, 0.2), (0.17, 0.05, 0.28))], 0.0, 0.0),
            # A deck under the lidar, whose top is inside the margin.
            ([((0.0, -0.1, 0.0), (0.3, 0.1, 0.23))], 0.0, 0.01),
        ],
        ids=["both_sides", "walls_around", "housing", "deck_under"],
    )
    def test_a_mesh_is_measured_to_its_nearest_piece(
        self,
        tmp_path: Path,
        parts: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
        distance_m: float,
        below_m: float,
    ) -> None:
        _write_stl(
            tmp_path / "body.stl",
            np.concatenate([_box_triangles(low, high) for low, high in parts]),
        )
        shapes = shapes_in_scan_plane(self._robot(tmp_path, _mesh("body.stl")))
        found = {s.link: (s.distance_m, s.below_plane_m) for s in shapes}
        assert found["base_link"] == pytest.approx((distance_m, below_m))

    def test_a_thin_plate_is_measured_to_its_nearest_point(self, tmp_path: Path) -> None:
        _write_stl(tmp_path / "plate.stl", _box_triangles((-0.1, -0.2, 0.0), (-0.1, 0.2, 0.3)))
        shapes = shapes_in_scan_plane(self._robot(tmp_path, _mesh("plate.stl")))
        assert {s.link: s.distance_m for s in shapes}["base_link"] == pytest.approx(0.22)

    def test_a_mesh_it_cannot_read_is_left_out(self, tmp_path: Path) -> None:
        shapes = shapes_in_scan_plane(self._robot(tmp_path, _mesh("body.dae")))
        assert [s.link for s in shapes] == ["base_scan"]


class TestMergeOutline:
    _derived = RobotOutline(
        footprint=[(0.2, 0.1), (0.2, -0.1), (-0.2, -0.1), (-0.2, 0.1)],
        footprint_source=OUTLINE_SOURCE_URDF,
        scan_offset=ScanOffset(x=0.1, y=0.0, frame="lidar_link"),
        scan_offset_source=OUTLINE_SOURCE_URDF,
    )
    _profile = RobotOutline(
        footprint=_SQUARE,
        footprint_source=OUTLINE_SOURCE_PROFILE,
        scan_offset=ScanOffset(x=-0.05, y=0.0, frame="base_scan"),
        scan_offset_source=OUTLINE_SOURCE_PROFILE,
    )

    def test_config_wins_per_component(self) -> None:
        merged = merge_outline(_SQUARE, None, self._derived, self._profile)
        assert merged is not None
        assert merged.footprint == _SQUARE
        assert merged.footprint_source == OUTLINE_SOURCE_CONFIG
        assert merged.scan_offset == self._derived.scan_offset
        assert merged.scan_offset_source == OUTLINE_SOURCE_URDF

    def test_derived_wins_over_profile(self) -> None:
        merged = merge_outline(None, None, self._derived, self._profile)
        assert merged == self._derived

    def test_profile_fills_what_derivation_lacks(self) -> None:
        derived = RobotOutline(
            footprint=self._derived.footprint, footprint_source=OUTLINE_SOURCE_URDF
        )
        merged = merge_outline(None, None, derived, self._profile)
        assert merged is not None
        assert merged.footprint_source == OUTLINE_SOURCE_URDF
        assert merged.scan_offset == self._profile.scan_offset
        assert merged.scan_offset_source == OUTLINE_SOURCE_PROFILE

    def test_config_scan_offset_alone(self) -> None:
        scan = ScanOffset(x=0.3, y=0.0, yaw=1.0)
        merged = merge_outline(None, scan, None, self._profile)
        assert merged is not None
        assert merged.footprint_source == OUTLINE_SOURCE_PROFILE
        assert merged.scan_offset == scan
        assert merged.scan_offset_source == OUTLINE_SOURCE_CONFIG

    def test_nothing_supplies_a_footprint(self) -> None:
        assert merge_outline(None, ScanOffset(x=0.0, y=0.0), None, None) is None


class TestUrdfLidarMount:
    def test_the_ray_sensors_link(self, tmp_path: Path) -> None:
        mount = urdf_lidar_mount(_write(tmp_path, _BOX_BOT))
        assert mount is not None
        assert mount.link == "lidar_link"
        assert mount.xyz_m == (0.0, 0.0, 0.0)
        assert mount.rpy_rad == (0.0, 0.0, 0.0)

    def test_the_sensors_pose_in_its_link(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link")
            + _link("lidar_link")
            + _joint("base_link", "lidar_link", xyz="0.1 0 0.2")
            + _ray_sensor("lidar_link", pose="0.1 -0.02 0.03 0 0.1 1.5708")
        )
        mount = urdf_lidar_mount(_write(tmp_path, urdf))
        assert mount is not None
        assert mount.link == "lidar_link"
        assert mount.xyz_m == (0.1, -0.02, 0.03)
        assert mount.rpy_rad == (0.0, 0.1, 1.5708)

    def test_the_sensor_publishing_on_scan_wins(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link")
            + _link("rear")
            + _link("front")
            + _joint("base_link", "rear")
            + _joint("base_link", "front")
            + _ray_sensor("rear", remap=False, pose="0.5 0 0 0 0 0")
            + _ray_sensor("front", pose="0.2 0 0 0 0 0")
        )
        mount = urdf_lidar_mount(_write(tmp_path, urdf))
        assert mount is not None
        assert (mount.link, mount.xyz_m) == ("front", (0.2, 0.0, 0.0))

    def test_a_link_named_after_the_lidar_without_a_sensor(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        urdf = _urdf(_link("base_link") + _link("laser_frame") + _joint("base_link", "laser_frame"))
        with caplog.at_level(logging.WARNING):
            mount = urdf_lidar_mount(_write(tmp_path, urdf))
        assert mount is not None
        assert (mount.link, mount.xyz_m, mount.rpy_rad) == (
            "laser_frame",
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        assert caplog.records == []

    def test_no_lidar(self, tmp_path: Path) -> None:
        assert urdf_lidar_mount(_write(tmp_path, _urdf(_link("base_link")))) is None

    def test_an_unparseable_file(self, tmp_path: Path) -> None:
        assert urdf_lidar_mount(_write(tmp_path, "<robot name='x'><link")) is None


class TestUrdfCasterLinks:
    def test_a_ball_on_the_floor_is_a_caster(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("ball", _sphere(0.02)), _joint("base_link", "ball", xyz="-0.15 0 -0.03")
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == ["ball"]

    def test_a_rotated_box_is_measured_at_its_lowest_corner(self, tmp_path: Path) -> None:
        # Turned a quarter about x, the 0.02 m side stands vertical and the bottom is
        # 0.5 mm up. Unturned, the bottom would be 15 mm up.
        box = _box("0.03 0.02 0.009", '<origin xyz="0 0 0" rpy="-1.5708 0 0"/>')
        urdf = _diff_drive(
            _link("caster", box), _joint("base_link", "caster", xyz="-0.15 0 -0.0395")
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == ["caster"]

    @pytest.mark.parametrize(("height_m", "found"), [(0.0019, True), (0.0025, False)])
    def test_tolerance_above_the_wheel_contact(
        self, tmp_path: Path, height_m: float, found: bool
    ) -> None:
        urdf = _diff_drive(
            _link("ball", _sphere(0.02)),
            _joint("base_link", "ball", xyz=f"-0.15 0 {-0.03 + height_m}"),
        )
        expected = ["ball"] if found else []
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == expected

    def test_a_cylinder_reaches_as_low_as_its_capsule(self, tmp_path: Path) -> None:
        # Upright, the flat end stands 10 mm up and the capsule cap reaches the floor.
        urdf = _diff_drive(
            _link("puck", _cylinder(0.01, 0.02)),
            _joint("base_link", "puck", xyz="-0.15 0 -0.03"),
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == ["puck"]

    def test_the_root_link_is_never_a_caster(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.4 0.3 0.1"))
            + _link("wheel_l", _cylinder(0.05, 0.02))
            + _link("wheel_r", _cylinder(0.05, 0.02))
            + _joint(
                "base_link", "wheel_l", xyz="0 0.17 0", rpy="1.5708 0 0", joint_type="continuous"
            )
            + _joint(
                "base_link", "wheel_r", xyz="0 -0.17 0", rpy="1.5708 0 0", joint_type="continuous"
            )
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == []

    def test_excluded_links_are_never_casters(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("chassis", _box("0.3 0.3 0.1")),
            _joint("base_link", "chassis", xyz="0 0 0"),
        )
        path = _write(tmp_path, urdf)
        assert urdf_caster_links(path, _WHEEL_JOINTS).links == ["chassis"]
        assert urdf_caster_links(path, _WHEEL_JOINTS, exclude_links=["chassis"]).links == []

    def test_a_link_on_a_moving_joint_is_not_a_caster(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("swivel"),
            _link("caster_wheel", _sphere(0.02)),
            _joint("base_link", "swivel", xyz="-0.15 0 0", joint_type="continuous"),
            _joint("swivel", "caster_wheel", xyz="0 0 -0.03"),
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == []

    def test_a_mesh_caster_is_measured_at_its_lowest_vertex(
        self, tmp_path: Path, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "meshes" / "caster.stl", (0.02, 0.02, 0.02))
        urdf = _diff_drive(
            _link("caster", _mesh("meshes/caster.stl")),
            _joint("base_link", "caster", xyz="-0.15 0 -0.04"),
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS) == (["caster"], [])

    def test_mesh_wheels_set_the_contact_plane(
        self, tmp_path: Path, write_box_stl: Callable[..., Path]
    ) -> None:
        write_box_stl(tmp_path / "wheel.stl", (0.1, 0.02, 0.1))
        urdf = _urdf(
            _link("base_link", _box("0.4 0.3 0.1", '<origin xyz="0 0 0.05"/>'))
            + _link("wheel_l", _mesh("wheel.stl"))
            + _link("wheel_r", _mesh("wheel.stl"))
            + _link("ball", _sphere(0.02))
            + _joint("base_link", "wheel_l", xyz="0 0.17 0", joint_type="continuous")
            + _joint("base_link", "wheel_r", xyz="0 -0.17 0", joint_type="continuous")
            + _joint("base_link", "ball", xyz="-0.15 0 -0.03")
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == ["ball"]

    def test_a_mesh_it_cannot_read_is_left_out_and_named(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("caster", _mesh("caster.dae")), _joint("base_link", "caster", xyz="-0.15 0 -0.04")
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS) == (
            [],
            [UnreadableMesh("caster", "caster.dae", "SimSentry reads STL and OBJ meshes only")],
        )

    def test_only_wheel_and_possible_caster_meshes_are_named(self, tmp_path: Path) -> None:
        # The root, an excluded link and a link on a moving joint are never casters.
        urdf = _urdf(
            _link("base_link", _mesh("body.dae"))
            + _link("wheel_l", _mesh("wheel.dae"))
            + _link("wheel_r", _cylinder(0.05, 0.02))
            + _link("arm", _mesh("arm.dae"))
            + _link("bumper", _mesh("bumper.dae"))
            + _link("ball", _mesh("ball.dae"))
            + _joint("base_link", "wheel_l", rpy="1.5708 0 0", joint_type="continuous")
            + _joint("base_link", "wheel_r", rpy="1.5708 0 0", joint_type="continuous")
            + _joint("base_link", "arm", joint_type="revolute")
            + _joint("base_link", "bumper")
            + _joint("base_link", "ball", xyz="-0.15 0 -0.03")
        )
        search = urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS, exclude_links=["bumper"])
        assert [mesh.link for mesh in search.unreadable_meshes] == ["wheel_l", "ball"]

    def test_wheels_without_collisions_give_no_casters(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _link("base_link", _box("0.4 0.3 0.1"))
            + _link("wheel_l")
            + _link("wheel_r")
            + _link("ball", _sphere(0.02))
            + _joint("base_link", "wheel_l", joint_type="continuous")
            + _joint("base_link", "wheel_r", joint_type="continuous")
            + _joint("base_link", "ball", xyz="-0.15 0 -0.03")
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == []

    def test_casters_come_back_in_document_order(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("rear", _sphere(0.02)),
            _link("front", _sphere(0.02)),
            _joint("base_link", "front", xyz="0.15 0 -0.03"),
            _joint("base_link", "rear", xyz="-0.15 0 -0.03"),
        )
        assert urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS).links == ["rear", "front"]

    def test_an_unknown_wheel_joint_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no joint named left"):
            urdf_caster_links(_write(tmp_path, _diff_drive()), ("left", _WHEEL_JOINTS[1]))

    @pytest.mark.parametrize("text", ["<robot><link", "<model/>"])
    def test_unparseable_or_foreign_root_raises(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(ValueError):
            urdf_caster_links(_write(tmp_path, text), _WHEEL_JOINTS)

    def test_malformed_geometry_raises(self, tmp_path: Path) -> None:
        urdf = _diff_drive(
            _link("ball", '<collision><geometry><sphere radius="big"/></geometry></collision>'),
            _joint("base_link", "ball", xyz="-0.15 0 -0.03"),
        )
        with pytest.raises(ValueError, match="malformed collision shape"):
            urdf_caster_links(_write(tmp_path, urdf), _WHEEL_JOINTS)
