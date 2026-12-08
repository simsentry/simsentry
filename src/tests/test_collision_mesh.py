# SPDX-License-Identifier: MIT
"""Tests for simsentry.collision_mesh: mesh references, STL and OBJ geometry, the refusal text."""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from simsentry.collision_mesh import (
    ConversionDownloadError,
    MeshReadError,
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    UrlReferenceError,
    gazebo_mesh_reference,
    is_download_url,
    mesh_triangles,
    mesh_vertices,
    meshes_gazebo_cannot_find,
    read_mesh_triangles,
    read_mesh_vertices,
    resolve_mesh_path,
)

BoxWriter = Callable[..., Path]


class TestReadMeshVertices:
    def test_binary_stl_with_a_solid_header(self, tmp_path: Path, write_box_stl: BoxWriter) -> None:
        path = write_box_stl(tmp_path / "box.stl", (0.4, 0.3, 0.15), (0.1, 0.0, 0.0))
        vertices = read_mesh_vertices(path)
        assert vertices.shape == (36, 3)
        assert vertices.min(axis=0) == pytest.approx([-0.1, -0.15, -0.075])
        assert vertices.max(axis=0) == pytest.approx([0.3, 0.15, 0.075])

    def test_ascii_stl(self, tmp_path: Path) -> None:
        path = tmp_path / "tri.stl"
        path.write_text(
            "solid tri\n facet normal 0 0 1\n  outer loop\n"
            "   vertex 0 0 0\n   vertex 1.5 0 0\n   vertex 0 2 -0.5e-1\n"
            "  endloop\n endfacet\nendsolid tri\n",
            encoding="utf-8",
        )
        assert read_mesh_vertices(path).tolist() == [[0, 0, 0], [1.5, 0, 0], [0, 2, -0.05]]

    def test_ascii_stl_keywords_in_capitals(self, tmp_path: Path) -> None:
        path = tmp_path / "tri.stl"
        path.write_text(
            "SOLID TRI\n FACET NORMAL 0 0 1\n  OUTER LOOP\n"
            "   VERTEX 0 0 0\n   VERTEX 1 0 0\n   VERTEX 0 1 0\n"
            "  ENDLOOP\n ENDFACET\nENDSOLID TRI\n",
            encoding="utf-8",
        )
        assert read_mesh_vertices(path).tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]

    def test_binary_stl_with_bytes_past_its_triangles(
        self, tmp_path: Path, write_box_stl: BoxWriter
    ) -> None:
        path = write_box_stl(tmp_path / "box.stl", (0.4, 0.3, 0.15))
        exact = read_mesh_vertices(path)
        path.write_bytes(path.read_bytes() + b"\0\0")
        assert np.array_equal(read_mesh_vertices(path), exact)

    def test_truncated_binary_stl(self, tmp_path: Path, write_box_stl: BoxWriter) -> None:
        path = write_box_stl(tmp_path / "box.stl", (0.4, 0.3, 0.15))
        path.write_bytes(b"\0" * 80 + path.read_bytes()[80:-1])
        with pytest.raises(MeshReadError, match="neither a binary nor an ASCII STL"):
            read_mesh_vertices(path)

    def test_malformed_ascii_stl(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.stl"
        path.write_text("solid bad\n vertex a b c\nendsolid bad\n", encoding="utf-8")
        with pytest.raises(MeshReadError, match="not a valid ASCII STL"):
            read_mesh_vertices(path)

    def test_neither_stl_format(self, tmp_path: Path) -> None:
        path = tmp_path / "junk.stl"
        path.write_bytes(b"not a mesh")
        with pytest.raises(MeshReadError, match="neither a binary nor an ASCII STL"):
            read_mesh_vertices(path)

    def test_binary_stl_with_no_triangles(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.stl"
        path.write_bytes(b"\0" * 80 + struct.pack("<I", 0))
        with pytest.raises(MeshReadError, match="no vertices in the file"):
            read_mesh_vertices(path)

    def test_a_vertex_that_is_not_finite(self, tmp_path: Path) -> None:
        path = tmp_path / "nan.obj"
        path.write_text("v 0 0 nan\n", encoding="utf-8")
        with pytest.raises(MeshReadError, match="not a finite number"):
            read_mesh_vertices(path)

    def test_obj_reads_vertex_lines_only(self, tmp_path: Path) -> None:
        path = tmp_path / "part.obj"
        path.write_text(
            "# part\nv 0 0 0\nv 1 2 3 1.0\nvn 0 0 1\nvt 0.5 0.5\nf 1 2 1\n", encoding="utf-8"
        )
        assert read_mesh_vertices(path).tolist() == [[0, 0, 0], [1, 2, 3]]

    @pytest.mark.parametrize("line", ["v 1 2", "v", "  v 1 x 3"])
    def test_obj_vertex_that_is_not_three_numbers(self, tmp_path: Path, line: str) -> None:
        path = tmp_path / "short.obj"
        path.write_text(f"v 0 0 0\n{line}\n", encoding="utf-8")
        with pytest.raises(MeshReadError, match="not a valid OBJ"):
            read_mesh_vertices(path)

    def test_mesh_vertices_applies_the_scale(
        self, tmp_path: Path, write_box_stl: BoxWriter
    ) -> None:
        write_box_stl(tmp_path / "box.stl", (400.0, 300.0, 150.0))
        vertices = mesh_vertices("box.stl", (0.001, 0.001, 0.002), [tmp_path])
        assert np.abs(vertices).max(axis=0) == pytest.approx([0.2, 0.15, 0.15])


class TestReadMeshTriangles:
    def test_binary_stl(self, tmp_path: Path, write_box_stl: BoxWriter) -> None:
        path = write_box_stl(tmp_path / "box.stl", (0.4, 0.3, 0.15))
        triangles = read_mesh_triangles(path)
        assert triangles.shape == (12, 3, 3)
        assert np.array_equal(triangles.reshape(-1, 3), read_mesh_vertices(path))

    def test_ascii_stl_whose_vertices_are_not_whole_triangles(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.stl"
        path.write_text("solid bad\n vertex 0 0 0\n vertex 1 0 0\nendsolid bad\n", "utf-8")
        with pytest.raises(MeshReadError, match="not a valid ASCII STL"):
            read_mesh_triangles(path)

    def test_obj_face_forms(self, tmp_path: Path) -> None:
        path = tmp_path / "quad.obj"
        path.write_text(
            "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\nf 1/1/1 2/1/1 3//1 4\n",
            encoding="utf-8",
        )
        assert read_mesh_triangles(path).tolist() == [
            [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
            [[0, 0, 0], [1, 1, 0], [0, 1, 0]],
        ]

    def test_obj_negative_index_counts_back_from_the_face(self, tmp_path: Path) -> None:
        path = tmp_path / "two.obj"
        path.write_text(
            "o a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n"
            "o b\nv 0 0 5\nv 1 0 5\nv 0 1 5\nf -3 -2 -1\n",
            encoding="utf-8",
        )
        assert read_mesh_triangles(path)[:, 0, 2].tolist() == [0, 5]

    @pytest.mark.parametrize("face", ["f 1 2", "f 1 2 9", "f 0 1 2", "f 1 a 2"])
    def test_obj_face_that_is_not_a_triangle_of_known_vertices(
        self, tmp_path: Path, face: str
    ) -> None:
        path = tmp_path / "bad.obj"
        # The vertex after the face means index 0 fails on its own, not as out of range.
        path.write_text(f"v 0 0 0\nv 1 0 0\nv 0 1 0\n{face}\nv 5 5 5\n", encoding="utf-8")
        with pytest.raises(MeshReadError, match="not a valid OBJ"):
            read_mesh_triangles(path)

    def test_obj_without_faces(self, tmp_path: Path) -> None:
        path = tmp_path / "points.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
        with pytest.raises(MeshReadError, match="no triangles in the file"):
            read_mesh_triangles(path)

    def test_mesh_triangles_applies_the_scale(
        self, tmp_path: Path, write_box_stl: BoxWriter
    ) -> None:
        write_box_stl(tmp_path / "box.stl", (400.0, 300.0, 150.0))
        triangles = mesh_triangles("box.stl", (0.001, 0.001, 0.002), [tmp_path])
        assert np.abs(triangles).max(axis=(0, 1)) == pytest.approx([0.2, 0.15, 0.15])


class TestGazeboMeshReference:
    @pytest.mark.parametrize(
        ("reference", "expected"),
        [
            ("package://robot/meshes/a.stl", "model://robot/meshes/a.stl"),
            ("model://robot/a.stl", "model://robot/a.stl"),
            ("meshes/a.stl", "meshes/a.stl"),
            ("file:///x/package://a.stl", "file:///x/package://a.stl"),
        ],
    )
    def test_package_reads_model(self, reference: str, expected: str) -> None:
        assert gazebo_mesh_reference(reference) == expected


class TestResolveMeshPath:
    def test_a_format_other_than_stl_or_obj_is_refused_before_lookup(self) -> None:
        with pytest.raises(MeshReadError, match="reads STL and OBJ meshes only"):
            resolve_mesh_path("package://robot/meshes/body.dae", [])

    def test_suffix_case_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "BODY.STL").write_bytes(b"")
        assert resolve_mesh_path("BODY.STL", [tmp_path]) == tmp_path / "BODY.STL"

    def test_file_reference(self, tmp_path: Path) -> None:
        path = tmp_path / "my part.stl"
        path.write_bytes(b"")
        assert resolve_mesh_path(f"file://{tmp_path}/my%20part.stl", []) == path

    def test_absolute_path(self, tmp_path: Path) -> None:
        path = tmp_path / "part.obj"
        path.write_bytes(b"")
        assert resolve_mesh_path(str(path), []) == path

    def test_relative_path_takes_the_first_folder_that_has_it(self, tmp_path: Path) -> None:
        first, second = tmp_path / "first", tmp_path / "second"
        (second / "meshes").mkdir(parents=True)
        (second / "meshes" / "part.stl").write_bytes(b"")
        first.mkdir()
        assert resolve_mesh_path("meshes/part.stl", [first, second]) == second / "meshes/part.stl"

    def test_missing_relative_path_names_the_first_folder(self, tmp_path: Path) -> None:
        with pytest.raises(MeshReadError, match=f"no file at {tmp_path}/part.stl"):
            resolve_mesh_path("part.stl", [tmp_path, tmp_path / "other"])

    def test_package_on_gazebo_model_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "share" / "robot" / "meshes" / "part.stl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        monkeypatch.setenv("GAZEBO_MODEL_PATH", f"/nowhere:{tmp_path / 'share'}")
        monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
        assert resolve_mesh_path("package://robot/meshes/part.stl", []) == path

    def test_package_under_an_ament_prefix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "install" / "share" / "robot" / "meshes" / "part.stl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        monkeypatch.delenv("GAZEBO_MODEL_PATH", raising=False)
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        assert resolve_mesh_path("package://robot/meshes/part.stl", []) == path

    def test_model_is_not_looked_up_under_ament(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "install" / "share" / "robot" / "part.stl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        monkeypatch.delenv("GAZEBO_MODEL_PATH", raising=False)
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        with pytest.raises(
            MeshReadError, match="not found in ~/.gazebo/models or on GAZEBO_MODEL_PATH$"
        ):
            resolve_mesh_path("model://robot/part.stl", [])

    @pytest.mark.parametrize("scheme", ["model", "package"])
    def test_home_gazebo_models_comes_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
    ) -> None:
        home_copy = tmp_path / "home" / ".gazebo" / "models" / "robot" / "part.stl"
        path_copy = tmp_path / "models" / "robot" / "part.stl"
        for path in (home_copy, path_copy):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        assert resolve_mesh_path(f"{scheme}://robot/part.stl", []) == home_copy
        monkeypatch.delenv("HOME")
        assert resolve_mesh_path(f"{scheme}://robot/part.stl", []) == path_copy

    def test_missing_package_names_both_lookups(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GAZEBO_MODEL_PATH", raising=False)
        monkeypatch.delenv("AMENT_PREFIX_PATH", raising=False)
        with pytest.raises(MeshReadError, match="on GAZEBO_MODEL_PATH or on AMENT_PREFIX_PATH"):
            resolve_mesh_path("package://robot/part.stl", [])

    def test_another_scheme_is_refused(self) -> None:
        with pytest.raises(MeshReadError, match="plain paths and file://"):
            resolve_mesh_path("https://example.com/part.stl", [])

    @pytest.mark.parametrize("model_path", [None, ""])
    def test_gazebos_built_in_folder_is_read_without_a_model_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: str | None
    ) -> None:
        path = _built_in_model_file(tmp_path, monkeypatch)
        if model_path is None:
            monkeypatch.delenv("GAZEBO_MODEL_PATH", raising=False)
        else:
            monkeypatch.setenv("GAZEBO_MODEL_PATH", model_path)
        assert resolve_mesh_path("model://robot/part.stl", []) == path

    def test_gazebos_built_in_folder_is_not_read_with_a_model_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _built_in_model_file(tmp_path, monkeypatch)
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        with pytest.raises(MeshReadError, match="not found in"):
            resolve_mesh_path("model://robot/part.stl", [])


def _gazebo_share(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make ``shutil.which`` find a gzserver under *tmp_path*, and return its ``share/gazebo-11`` folder."""
    gzserver = tmp_path / "prefix" / "bin" / "gzserver"
    gzserver.parent.mkdir(parents=True)
    gzserver.write_bytes(b"")
    monkeypatch.setattr("simsentry.collision_mesh.shutil.which", lambda _name: str(gzserver))
    return tmp_path / "prefix" / "share" / "gazebo-11"


def _built_in_model_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write ``robot/part.stl`` into the built-in model folder of a gzserver under *tmp_path*."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return _empty_file(_gazebo_share(tmp_path, monkeypatch) / "models" / "robot" / "part.stl")


def _empty_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


class TestMeshesGazeboCannotFind:
    @pytest.fixture(autouse=True)
    def _gazebo_folders(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", str(tmp_path / "resources"))
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        (tmp_path / "start").mkdir()
        monkeypatch.chdir(tmp_path / "start")

    def test_a_model_mesh_in_no_model_folder_is_returned(self) -> None:
        mesh = UnreadableMesh("chassis", "model://robot/body.stl", "not found")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    def test_a_package_mesh_counts_as_model(self, tmp_path: Path) -> None:
        _empty_file(tmp_path / "install" / "share" / "robot" / "body.stl")
        mesh = UnreadableMesh("chassis", "package://robot/body.stl", "not found")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    def test_a_mesh_gazebo_finds_is_left_out_whatever_its_format(self, tmp_path: Path) -> None:
        _empty_file(tmp_path / "models" / "robot" / "body.dae")
        mesh = UnreadableMesh("chassis", "model://robot/body.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], []) == []

    @pytest.mark.parametrize(
        "reference",
        [
            "meshes/body.stl",
            "/nowhere/body.stl",
            "file:///nowhere/body.stl",
            "file://meshes/body.stl",
        ],
    )
    def test_a_path_gazebo_finds_nowhere_is_returned(self, tmp_path: Path, reference: str) -> None:
        mesh = UnreadableMesh("chassis", reference, "no file")
        assert meshes_gazebo_cannot_find([mesh], [tmp_path / "robot"]) == [mesh]

    def test_a_relative_path_the_run_finds_in_a_mesh_folder_is_left_out(
        self, tmp_path: Path
    ) -> None:
        _empty_file(tmp_path / "robot" / "meshes" / "body.dae")
        mesh = UnreadableMesh("chassis", "meshes/body.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], [tmp_path / "sdf", tmp_path / "robot"]) == []

    @pytest.mark.parametrize(
        "where",
        [
            "start/meshes/body.stl",
            "resources/meshes/body.stl",
            "resources/models/meshes/body.stl",
            "resources/media/models/meshes/body.stl",
            "resources/Media/models/meshes/body.stl",
        ],
    )
    def test_a_relative_path_gazebo_finds_is_left_out(self, tmp_path: Path, where: str) -> None:
        _empty_file(tmp_path / where)
        mesh = UnreadableMesh("chassis", "meshes/body.stl", "no file")
        assert meshes_gazebo_cannot_find([mesh], [tmp_path / "robot"]) == []

    @pytest.mark.parametrize("resource_path", [None, ""])
    def test_gazebos_built_in_resource_folder_is_read_without_a_resource_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resource_path: str | None
    ) -> None:
        _empty_file(_gazebo_share(tmp_path, monkeypatch) / "media" / "models" / "parts" / "b.stl")
        if resource_path is None:
            monkeypatch.delenv("GAZEBO_RESOURCE_PATH")
        else:
            monkeypatch.setenv("GAZEBO_RESOURCE_PATH", resource_path)
        mesh = UnreadableMesh("chassis", "parts/b.stl", "no file")
        assert meshes_gazebo_cannot_find([mesh], []) == []

    def test_gazebos_built_in_resource_folder_is_not_read_with_a_resource_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _empty_file(_gazebo_share(tmp_path, monkeypatch) / "media" / "models" / "parts" / "b.stl")
        mesh = UnreadableMesh("chassis", "parts/b.stl", "no file")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    @pytest.mark.parametrize("reference", ["/parts/body.stl", "file:///parts/body.stl"])
    def test_an_absolute_path_gazebo_finds_under_a_model_folder_is_left_out(
        self, tmp_path: Path, reference: str
    ) -> None:
        _empty_file(tmp_path / "models" / "parts" / "body.stl")
        mesh = UnreadableMesh("chassis", reference, "no file")
        assert meshes_gazebo_cannot_find([mesh], []) == []

    def test_a_relative_file_path_is_not_looked_up_in_the_mesh_folders(
        self, tmp_path: Path
    ) -> None:
        _empty_file(tmp_path / "robot" / "meshes" / "body.dae")
        mesh = UnreadableMesh("chassis", "file://meshes/body.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], [tmp_path / "robot"]) == [mesh]

    def test_an_escaped_file_path_is_found_at_the_decoded_path_the_run_gives(
        self, tmp_path: Path
    ) -> None:
        _empty_file(tmp_path / "parts" / "my part.dae")
        mesh = UnreadableMesh("chassis", f"file://{tmp_path}/parts/my%20part.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], []) == []

    def test_an_escaped_file_path_that_names_no_file_is_returned(self, tmp_path: Path) -> None:
        mesh = UnreadableMesh("chassis", f"file://{tmp_path}/parts/my%20part.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    def test_a_folder_gazebo_meets_first_is_no_file(self, tmp_path: Path) -> None:
        (tmp_path / "start" / "meshes" / "body.stl").mkdir(parents=True)
        _empty_file(tmp_path / "resources" / "meshes" / "body.stl")
        mesh = UnreadableMesh("chassis", "meshes/body.stl", "no file")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    def test_a_model_folder_gazebo_meets_first_is_no_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GAZEBO_MODEL_PATH", f"{tmp_path / 'models'}:{tmp_path / 'more'}")
        (tmp_path / "models" / "robot" / "body.dae").mkdir(parents=True)
        _empty_file(tmp_path / "more" / "robot" / "body.dae")
        mesh = UnreadableMesh("chassis", "model://robot/body.dae", "another format")
        assert meshes_gazebo_cannot_find([mesh], []) == [mesh]

    def test_a_fuel_url_is_left_out(self) -> None:
        url = "https://fuel.gazebosim.org/1.0/owner/models/robot/1/files/meshes/body.dae"
        mesh = UnreadableMesh("chassis", url, "another scheme")
        assert meshes_gazebo_cannot_find([mesh], []) == []


class TestMissingMeshError:
    def test_names_each_model_mesh_and_each_folder_once_and_no_setting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", "/home/ci")
        monkeypatch.setenv("GAZEBO_MODEL_PATH", "/opt/models:/srv/models:/opt/models")
        error = MissingMeshError(
            [
                UnreadableMesh("chassis", "model://robot/body.stl", "not found"),
                UnreadableMesh("wheel", "model://robot/wheel.dae", "another format"),
            ]
        )
        assert isinstance(error, ValueError)
        assert str(error) == (
            "Gazebo cannot find the robot's collision meshes: link 'chassis' uses "
            "model://robot/body.stl; link 'wheel' uses model://robot/wheel.dae. Gazebo would load "
            "the robot without those collisions. It looks for a model:// mesh in these "
            "directories: /home/ci/.gazebo/models, /opt/models, /srv/models. A package:// mesh "
            "reaches Gazebo as model://. SimSentry starts Gazebo with its online model database "
            "off, so Gazebo downloads no model from a database. Put the directory that contains "
            "each model or package on GAZEBO_MODEL_PATH, or correct the mesh path."
        )

    def test_names_where_gazebo_looks_for_a_relative_and_an_absolute_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", "/home/ci")
        monkeypatch.setenv("GAZEBO_MODEL_PATH", "/opt/models")
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", "/opt/gazebo:/srv/gazebo")
        monkeypatch.chdir(tmp_path)
        error = MissingMeshError(
            [
                UnreadableMesh("chassis", "meshes/body.stl", "no file"),
                UnreadableMesh("wheel", "file:///parts/wheel.stl", "no file"),
            ]
        )
        assert str(error) == (
            "Gazebo cannot find the robot's collision meshes: link 'chassis' uses "
            "meshes/body.stl; link 'wheel' uses file:///parts/wheel.stl. Gazebo would load the "
            "robot without those collisions. SimSentry gives Gazebo the absolute path of a "
            "relative mesh path it finds in the directory of the robot's SDF or URDF. Gazebo looks "
            f"for any other relative path in the directory simsentry run starts in ({Path.cwd()}), "
            "then in these directories and their models, media/models and Media/models "
            "directories: "
            "/opt/gazebo, /srv/gazebo. Gazebo looks for an absolute path as written, then with "
            "the path appended to each of these directories: /home/ci/.gazebo/models, /opt/models. "
            "Correct the mesh path."
        )

    def test_a_relative_file_path_is_not_said_to_be_rewritten(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", "/opt/gazebo")
        monkeypatch.chdir(tmp_path)
        message = str(MissingMeshError([UnreadableMesh("chassis", "file://meshes/b.dae", "")]))
        assert "SimSentry gives Gazebo" not in message
        assert f"starts in ({tmp_path.resolve()}), then in these directories" in message

    def test_one_mesh_is_named_as_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", "/home/ci")
        monkeypatch.setenv("GAZEBO_MODEL_PATH", "/opt/models")
        error = MissingMeshError([UnreadableMesh("chassis", "/parts/body.stl", "no file")])
        assert str(error).startswith(
            "Gazebo cannot find the robot's collision mesh: link 'chassis' uses /parts/body.stl. "
            "Gazebo would load the robot without that collision. Gazebo looks for an absolute "
            "path as written"
        )


class TestUnreadableMeshError:
    def test_one_link_one_field(self) -> None:
        error = UnreadableMeshError(
            [
                UnreadableMesh(
                    "base_link", "meshes/body.dae", "SimSentry reads STL and OBJ meshes only"
                )
            ],
            ["robot.footprint"],
        )
        assert isinstance(error, ValueError)
        assert str(error) == (
            "SimSentry cannot measure the robot's outline from its collision meshes: link "
            "'base_link' uses meshes/body.dae (SimSentry reads STL and OBJ meshes only). Set "
            "robot.footprint in simsentry.yaml, or give the link an STL or OBJ mesh SimSentry "
            "can find, or a box, cylinder or sphere collision."
        )

    def test_two_links_two_fields(self) -> None:
        error = UnreadableMeshError(
            [
                UnreadableMesh("base_link", "a.dae", "reason a"),
                UnreadableMesh("lidar", "b.dae", "reason b"),
            ],
            ["robot.footprint", "robot.spawn_z_offset"],
        )
        text = str(error)
        assert text.startswith(
            "SimSentry cannot measure the robot's outline and Gazebo spawn height"
        )
        assert "link 'base_link' uses a.dae (reason a); link 'lidar' uses b.dae (reason b)." in text
        assert "Set robot.footprint and robot.spawn_z_offset in simsentry.yaml" in text
        assert "give each of these links" in text
        assert error.fields == ("robot.footprint", "robot.spawn_z_offset")


class TestUrlReferenceError:
    """The refusal names each URL, the link or include that names it, and what to do."""

    def test_one_mesh(self) -> None:
        error = UrlReferenceError(
            [UrlReference("base_link", False, "https://fuel.example.com/body.stl")]
        )
        assert isinstance(error, ValueError)
        assert str(error) == (
            "The robot references a file by URL: link 'base_link' uses "
            "https://fuel.example.com/body.stl. Gazebo downloads a file named by URL when it loads "
            "the file, so what a run loads would depend on the download server and the network. "
            "Download the model's files, save them next to the robot's URDF or SDF, and reference "
            "each mesh by its local path."
        )

    def test_an_include_gets_its_own_advice(self) -> None:
        text = str(
            UrlReferenceError(
                [
                    UrlReference(None, True, "https://fuel.example.com/1.0/a/models/part"),
                    UrlReference(None, False, "http://fuel.example.com/skin.material"),
                ]
            )
        )
        assert text.startswith(
            "The robot references files by URL: an include uses "
            "https://fuel.example.com/1.0/a/models/part; the model uses "
            "http://fuel.example.com/skin.material. Gazebo downloads a file named by URL when"
        )
        assert text.endswith(
            "Write an included model's links into the robot's SDF itself, not as an include of "
            "a local copy."
        )


class TestConversionDownloadError:
    """The refusal names each model the URDF conversion downloaded or could not download."""

    def test_a_downloaded_model(self) -> None:
        error = ConversionDownloadError(["fuel.example.com/a/models/part/1"], [])
        assert isinstance(error, ValueError)
        assert str(error) == (
            "The URDF conversion downloaded a model from a Fuel server: "
            "fuel.example.com/a/models/part/1. A model the URDF includes references it by URL. "
            "Gazebo downloads a file named by URL when it loads the file, so what a run loads "
            "would depend on the download server and the network. Download the model's files, save "
            "them next to the robot's URDF or SDF, and reference each one by its local path."
        )

    def test_urls_it_could_not_download(self) -> None:
        text = str(
            ConversionDownloadError(
                [], ["https://fuel.example.com/1.0/a/models/part", "http://fuel.example.com/b"]
            )
        )
        assert text.startswith(
            "The URDF conversion could not download models named by URL: "
            "https://fuel.example.com/1.0/a/models/part, http://fuel.example.com/b. The conversion "
            "leaves out an include it cannot download. A model the URDF includes references them "
            "by URL."
        )


class TestIsDownloadUrl:
    @pytest.mark.parametrize(
        "reference", ["http://fuel.example.com/a.stl", "https://fuel.example.com/a.stl"]
    )
    def test_an_http_or_https_reference_is_downloaded(self, reference: str) -> None:
        assert is_download_url(reference)

    @pytest.mark.parametrize(
        "reference", ["model://robot/a.stl", "file:///a.stl", "meshes/https.stl", ""]
    )
    def test_any_other_reference_is_not(self, reference: str) -> None:
        assert not is_download_url(reference)
