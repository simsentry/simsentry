# SPDX-License-Identifier: MIT
"""Collision mesh geometry: the file a mesh reference names, and its vertices and triangles.

Binary and ASCII STL files and OBJ files are read. A mesh SimSentry cannot
read raises :class:`MeshReadError`, and :class:`UnreadableMeshError` names
the ``simsentry.yaml`` setting that replaces a measurement that needs it.
:class:`MissingMeshError` names a mesh Gazebo cannot find, which no setting
replaces. :class:`UrlReferenceError` names a file the robot names by URL,
and :class:`ConversionDownloadError` names a model the URDF conversion
downloaded or could not download.
"""

from __future__ import annotations

import bisect
import os
import re
import shutil
import struct
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

import numpy as np

READABLE_MESH_SUFFIXES: tuple[str, ...] = (".stl", ".obj")

_STL_HEADER_BYTES: int = 80
_STL_TRIANGLE = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)
_ASCII_STL_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", re.IGNORECASE)
_OBJ_VERTEX_LINE = re.compile(rb"^[ \t]*v(?:[ \t]|\r?$)", re.MULTILINE)
_OBJ_VERTEX = re.compile(rb"^[ \t]*v[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)", re.MULTILINE)
_OBJ_FACE = re.compile(rb"^[ \t]*f[ \t]+([^\r\n]*)", re.MULTILINE)

# Gazebo's compiled-in model and resource folders, under the install prefix that holds gzserver.
_GAZEBO_SHARE = Path("share") / "gazebo-11"

# Gazebo looks for a relative path in each resource folder and in these folders inside it.
_GAZEBO_RESOURCE_SUBFOLDERS: tuple[str, ...] = ("", "models", "media/models", "Media/models")

_MEASURED_BY_FIELD: dict[str, str] = {
    "robot.footprint": "outline",
    "robot.spawn_z_offset": "Gazebo spawn height",
}


class MeshReadError(ValueError):
    """A mesh reference that does not lead to readable vertices; the message is the reason."""


class UnreadableMesh(NamedTuple):
    """A collision mesh that could not be measured.

    Attributes:
        link: The link whose collision names the mesh.
        reference: The mesh reference as written (a URDF ``filename`` or an SDF ``uri``).
        reason: Why it could not be read.
    """

    link: str
    reference: str
    reason: str


class UnreadableMeshError(ValueError):
    """The robot's size depends on a collision mesh SimSentry cannot read.

    Attributes:
        meshes: The meshes that could not be read.
        fields: The ``simsentry.yaml`` settings that replace the measurement,
            each a key of ``robot`` written as ``robot.<key>``.
    """

    def __init__(self, meshes: Sequence[UnreadableMesh], fields: Sequence[str]) -> None:
        self.meshes = tuple(meshes)
        self.fields = tuple(fields)
        measured = " and ".join(_MEASURED_BY_FIELD.get(f, f) for f in self.fields)
        listed = "; ".join(f"link '{m.link}' uses {m.reference} ({m.reason})" for m in self.meshes)
        links = "the link" if len({m.link for m in self.meshes}) == 1 else "each of these links"
        super().__init__(
            f"SimSentry cannot measure the robot's {measured} from its collision meshes: "
            f"{listed}. Set {' and '.join(self.fields)} in simsentry.yaml, or give {links} "
            "an STL or OBJ mesh SimSentry can find, or a box, cylinder or sphere collision."
        )


class MissingMeshError(ValueError):
    """A collision mesh of the robot names a file Gazebo Classic does not find.

    Attributes:
        meshes: The meshes Gazebo cannot find.
    """

    def __init__(self, meshes: Sequence[UnreadableMesh]) -> None:
        self.meshes = tuple(meshes)
        one = len(self.meshes) == 1
        listed = "; ".join(f"link '{m.link}' uses {m.reference}" for m in self.meshes)
        kinds = {_path_kind(m.reference) for m in self.meshes}
        model_folders = _folder_text(_gazebo_model_folders())
        sentences = [
            f"Gazebo cannot find the robot's collision {'mesh' if one else 'meshes'}: {listed}.",
            f"Gazebo would load the robot without {'that collision' if one else 'those collisions'}.",
        ]
        if "model" in kinds:
            sentences += [
                f"It looks for a model:// mesh in these directories: {model_folders}.",
                "A package:// mesh reaches Gazebo as model://.",
                "SimSentry starts Gazebo with its online model database off, so Gazebo "
                "downloads no model from a database.",
            ]
        if "relative" in kinds:
            sentences.append(
                "SimSentry gives Gazebo the absolute path of a relative mesh path it finds in "
                "the directory of the robot's SDF or URDF."
            )
        if kinds & {"relative", "relative file"}:
            sentences.append(
                "Gazebo looks for any other relative path in the directory simsentry run starts in "
                f"({Path.cwd()}), then in these directories and their models, media/models and "
                f"Media/models directories: {_folder_text(_gazebo_resource_folders())}."
            )
        if "absolute" in kinds:
            sentences.append(
                "Gazebo looks for an absolute path as written, then with the path appended to "
                f"each of these directories: {model_folders}."
            )
        sentences.append(
            "Put the directory that contains each model or package on GAZEBO_MODEL_PATH, or correct "
            "the mesh path."
            if "model" in kinds
            else "Correct the mesh path."
        )
        super().__init__(" ".join(sentences))


DOWNLOAD_REASON: str = (
    "Gazebo downloads a file named by URL when it loads the file, so what a run loads would "
    "depend on the download server and the network."
)


class UrlReference(NamedTuple):
    """A file the robot's SDF or URDF names by URL.

    Attributes:
        link: The link whose shape names the file, or ``None`` outside a link.
        included: Whether an ``<include>`` names it.
        url: The URL as written.
    """

    link: str | None
    included: bool
    url: str


class UrlReferenceError(ValueError):
    """The robot names a file by an ``http`` or ``https`` URL.

    Attributes:
        references: The URLs, each with the link or include that names it.
    """

    def __init__(self, references: Sequence[UrlReference]) -> None:
        self.references = tuple(references)
        one = len(self.references) == 1
        listed = "; ".join(f"{_url_owner(r)} uses {r.url}" for r in self.references)
        sentences = [
            f"The robot references {'a file' if one else 'files'} by URL: {listed}.",
            DOWNLOAD_REASON,
            "Download the model's files, save them next to the robot's URDF or SDF, and reference "
            "each mesh by its local path.",
        ]
        if any(r.included for r in self.references):
            sentences.append(
                "Write an included model's links into the robot's SDF itself, not as an include "
                "of a local copy."
            )
        super().__init__(" ".join(sentences))


class ConversionDownloadError(ValueError):
    """The URDF conversion downloaded a model, or could not download one, that the robot names by URL.

    Attributes:
        models: The folders the conversion downloaded models into, relative to its Fuel cache folder.
        urls: The URLs the conversion could not download.
    """

    def __init__(self, models: Sequence[str], urls: Sequence[str]) -> None:
        self.models = tuple(models)
        self.urls = tuple(urls)
        sentences = []
        if self.models:
            sentences.append(
                f"The URDF conversion downloaded {'a model' if len(self.models) == 1 else 'models'}"
                f" from a Fuel server: {', '.join(self.models)}."
            )
        if self.urls:
            sentences.append(
                f"The URDF conversion could not download {'a model' if len(self.urls) == 1 else 'models'}"
                f" named by URL: {', '.join(self.urls)}."
            )
            sentences.append("The conversion leaves out an include it cannot download.")
        one = len(self.models) + len(self.urls) == 1
        sentences += [
            f"A model the URDF includes references {'it' if one else 'them'} by URL.",
            DOWNLOAD_REASON,
            "Download the model's files, save them next to the robot's URDF or SDF, and reference "
            "each one by its local path.",
        ]
        super().__init__(" ".join(sentences))


def _url_owner(reference: UrlReference) -> str:
    if reference.included:
        return "an include"
    return "the model" if reference.link is None else f"link '{reference.link}'"


def is_download_url(reference: str) -> bool:
    """Return whether Gazebo Classic 11 asks its Fuel client to download *reference*."""
    return reference.startswith(("http://", "https://"))


def meshes_gazebo_cannot_find(
    meshes: Sequence[UnreadableMesh], mesh_folders: Sequence[Path]
) -> list[UnreadableMesh]:
    """Return those of *meshes* whose file Gazebo Classic 11 does not find when the run spawns the robot.

    Args:
        meshes: Collision meshes as the robot's SDF names them. A reference
            with a scheme other than ``model://``, ``package://`` and
            ``file://``, such as a Fuel URL, is never returned.
        mesh_folders: The folders the run looks a relative mesh path up in
            before it gives Gazebo the absolute path of the file, in order.

    Returns:
        The meshes Gazebo would load the robot without.
    """
    missing: list[UnreadableMesh] = []
    for mesh in meshes:
        scheme, separator, rest = gazebo_mesh_reference(mesh.reference).partition("://")
        if separator and scheme == "model":
            found = _first_is_file(folder / rest for folder in _gazebo_model_folders())
        elif separator and scheme == "file":
            # Gazebo decodes nothing, and the run gives it the decoded path only when that is a file.
            decoded = unquote(rest)
            found = (decoded != rest and Path(decoded).is_file()) or _gazebo_finds_path(rest)
        elif separator:
            continue
        else:
            path = mesh.reference
            in_folders = not Path(path).is_absolute() and any(
                (Path(folder) / path).is_file() for folder in mesh_folders
            )
            found = in_folders or _gazebo_finds_path(path)
        if not found:
            missing.append(mesh)
    return missing


def _gazebo_finds_path(name: str) -> bool:
    """Return whether Gazebo Classic 11's ``SystemPaths::FindFile`` finds a file at a plain path."""
    if not name:
        return False
    if Path(name).is_absolute():
        # Gazebo appends an absolute path that names no file to each model folder.
        candidates = [Path(name)] + [
            folder / name.lstrip("/") for folder in _gazebo_model_folders()
        ]
    else:
        candidates = [Path.cwd() / name] + [
            folder / subfolder / name
            for folder in _gazebo_resource_folders()
            for subfolder in _GAZEBO_RESOURCE_SUBFOLDERS
        ]
    return _first_is_file(candidates)


def _first_is_file(candidates: Iterable[Path]) -> bool:
    # Gazebo stops at the first path that exists, a folder included, and then loads no mesh.
    first = next((path for path in candidates if path.exists()), None)
    return first is not None and first.is_file()


def _path_kind(reference: str) -> str:
    scheme, separator, rest = gazebo_mesh_reference(reference).partition("://")
    if separator and scheme == "model":
        return "model"
    if Path(rest if separator else reference).is_absolute():
        return "absolute"
    return "relative file" if separator else "relative"


def _folder_text(folders: Sequence[Path]) -> str:
    return ", ".join(str(folder) for folder in folders) or "none"


def gazebo_mesh_reference(reference: str) -> str:
    """Return a mesh reference as Gazebo looks it up, with ``package://`` written as ``model://``.

    ``gz sdf -p`` writes a URDF's ``package://`` mesh as ``model://``, and
    Gazebo Classic has no lookup of its own for ``package://``.
    """
    return (
        "model://" + reference[len("package://") :]
        if reference.startswith("package://")
        else reference
    )


def resolve_mesh_path(reference: str, folders: Sequence[Path]) -> Path:
    """Return the file a mesh reference names.

    Args:
        reference: A URDF ``filename`` or an SDF ``uri``. A plain path, or a
            ``file://``, ``package://`` or ``model://`` reference.
            ``model://`` is looked up where Gazebo Classic looks: in
            ``~/.gazebo/models``, then in each ``GAZEBO_MODEL_PATH`` entry in
            order, or in Gazebo's built-in model folder when
            ``GAZEBO_MODEL_PATH`` is unset or empty.
            ``package://`` is looked up in the same folders, then in the
            ``share`` folder of each ``AMENT_PREFIX_PATH`` entry.
        folders: The folders a relative path is looked for in, in order.

    Returns:
        The path of an existing file.

    Raises:
        MeshReadError: If the reference uses another scheme, names a format
            other than STL or OBJ, or leads to no file.
    """
    scheme, separator, rest = reference.partition("://")
    target = rest if separator else reference
    if Path(target).suffix.lower() not in READABLE_MESH_SUFFIXES:
        raise MeshReadError("SimSentry reads STL and OBJ meshes only")
    if separator and scheme == "file":
        candidates = [Path(unquote(rest))]
    elif separator and scheme in ("package", "model"):
        found = _model_file(rest)
        if found is None and scheme == "package":
            candidates = [Path(entry) / "share" / rest for entry in _path_list("AMENT_PREFIX_PATH")]
            found = next((path for path in candidates if path.is_file()), None)
        if found is None:
            searched = (
                "~/.gazebo/models, on GAZEBO_MODEL_PATH or on AMENT_PREFIX_PATH"
                if scheme == "package"
                else "~/.gazebo/models or on GAZEBO_MODEL_PATH"
            )
            raise MeshReadError(f"not found in {searched}")
        return found
    elif separator:
        raise MeshReadError("SimSentry reads plain paths and file://, package:// and model:// only")
    elif Path(reference).is_absolute():
        candidates = [Path(reference)]
    else:
        candidates = [Path(folder) / reference for folder in folders]
    found = next((path for path in candidates if path.is_file()), None)
    if found is None:
        raise MeshReadError(f"no file at {candidates[0] if candidates else reference}")
    return found


def _model_file(rest: str) -> Path | None:
    """Return the file a ``model://`` reference's path names in Gazebo's model folders, or None."""
    candidates = (folder / rest for folder in _gazebo_model_folders())
    return next((path for path in candidates if path.is_file()), None)


def _gazebo_model_folders() -> list[Path]:
    home = os.environ.get("HOME")
    folders = [Path(home) / ".gazebo" / "models"] if home else []
    # Gazebo reads its built-in folder only when the variable is unset or empty.
    if os.environ.get("GAZEBO_MODEL_PATH"):
        folders += [Path(entry) for entry in _path_list("GAZEBO_MODEL_PATH")]
    elif (share := _gazebo_share()) is not None:
        folders.append(share / "models")
    return list(dict.fromkeys(folders))


def _gazebo_resource_folders() -> list[Path]:
    # Gazebo reads its built-in folder only when the variable is unset or empty.
    if os.environ.get("GAZEBO_RESOURCE_PATH"):
        return list(dict.fromkeys(Path(entry) for entry in _path_list("GAZEBO_RESOURCE_PATH")))
    share = _gazebo_share()
    return [share] if share is not None else []


def _gazebo_share() -> Path | None:
    gzserver = shutil.which("gzserver")
    return Path(gzserver).resolve().parents[1] / _GAZEBO_SHARE if gzserver is not None else None


def _path_list(variable: str) -> list[str]:
    return [entry for entry in os.environ.get(variable, "").split(os.pathsep) if entry]


def read_mesh_vertices(path: Path) -> np.ndarray:
    """Return every vertex of a binary or ASCII STL file or an OBJ file.

    Args:
        path: The mesh file; its suffix picks the format.

    Returns:
        An ``(N, 3)`` float array in the file's own units, N at least 1.

    Raises:
        MeshReadError: If the file cannot be read or parsed, or holds no
            finite vertex.
    """
    data = _read_bytes(path)
    vertices = _obj_vertices(data) if _is_obj(path) else _stl_vertices(data)
    return _checked(vertices, "vertices")


def read_mesh_triangles(path: Path) -> np.ndarray:
    """Return every triangle of a binary or ASCII STL file or an OBJ file.

    An OBJ face with more than three corners is split into triangles that
    share its first corner.

    Args:
        path: The mesh file; its suffix picks the format.

    Returns:
        A ``(T, 3, 3)`` float array, one row of three corners per triangle,
        in the file's own units, T at least 1.

    Raises:
        MeshReadError: If the file cannot be read or parsed, or holds no
            triangle, or a corner that is not a finite number.
    """
    data = _read_bytes(path)
    if _is_obj(path):
        triangles = _obj_triangles(data, _obj_vertices(data))
    else:
        vertices = _stl_vertices(data)
        if len(vertices) % 3:
            raise MeshReadError("not a valid ASCII STL file")
        triangles = vertices.reshape(-1, 3, 3)
    return _checked(triangles, "triangles")


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise MeshReadError(f"cannot be read: {exc.strerror or exc}") from exc


def _is_obj(path: Path) -> bool:
    return path.suffix.lower() == ".obj"


def _checked(values: np.ndarray, what: str) -> np.ndarray:
    if values.size == 0:
        raise MeshReadError(f"no {what} in the file")
    if not np.isfinite(values).all():
        raise MeshReadError("a vertex that is not a finite number")
    return values


def _stl_vertices(data: bytes) -> np.ndarray:
    # A binary STL may also begin with "solid", so its size decides the format first.
    # Text bytes at offsets 80 to 83 read as over 150 million triangles, more than an
    # ASCII file holds. So a file with bytes past its triangles is still binary.
    if len(data) >= _STL_HEADER_BYTES + 4:
        (count,) = struct.unpack_from("<I", data, _STL_HEADER_BYTES)
        if len(data) >= _STL_HEADER_BYTES + 4 + count * _STL_TRIANGLE.itemsize:
            triangles = np.frombuffer(
                data, dtype=_STL_TRIANGLE, count=count, offset=_STL_HEADER_BYTES + 4
            )
            return triangles["vertices"].reshape(-1, 3).astype(float)
    if data.lstrip()[:5].lower() == b"solid":
        try:
            return _numbers(_ASCII_STL_VERTEX.findall(data))
        except ValueError as exc:
            raise MeshReadError("not a valid ASCII STL file") from exc
    raise MeshReadError("neither a binary nor an ASCII STL file")


def _obj_vertices(data: bytes) -> np.ndarray:
    matches = _OBJ_VERTEX.findall(data)
    if len(matches) != len(_OBJ_VERTEX_LINE.findall(data)):
        raise MeshReadError("not a valid OBJ file")
    try:
        return _numbers(matches)
    except ValueError as exc:
        raise MeshReadError("not a valid OBJ file") from exc


def _numbers(matches: list[tuple[bytes, bytes, bytes]]) -> np.ndarray:
    return np.array(matches, dtype=np.bytes_).astype(float).reshape(-1, 3)


def _obj_triangles(data: bytes, vertices: np.ndarray) -> np.ndarray:
    vertex_starts = [match.start() for match in _OBJ_VERTEX_LINE.finditer(data)]
    corners: list[int] = []
    try:
        for face in _OBJ_FACE.finditer(data):
            # A corner is "v", "v/vt", "v//vn" or "v/vt/vn". A negative index counts
            # back from the last vertex defined before the face.
            defined = bisect.bisect_left(vertex_starts, face.start())
            indices = [int(token.split(b"/")[0]) for token in face.group(1).split()]
            if len(indices) < 3 or 0 in indices:
                raise ValueError(face.group(0))
            indices = [i - 1 if i > 0 else defined + i for i in indices]
            for k in range(1, len(indices) - 1):
                corners += (indices[0], indices[k], indices[k + 1])
    except ValueError as exc:
        raise MeshReadError("not a valid OBJ file") from exc
    index = np.array(corners, dtype=int)
    if index.size and (index.min() < 0 or index.max() >= len(vertices)):
        raise MeshReadError("not a valid OBJ file")
    return vertices[index].reshape(-1, 3, 3)


def mesh_vertices(reference: str, scale: Sequence[float], folders: Sequence[Path]) -> np.ndarray:
    """Return a mesh collision's vertices in its collision frame, scaled.

    Args:
        reference: The mesh reference (see :func:`resolve_mesh_path`).
        scale: The per-axis scale the description gives the mesh.
        folders: The folders a relative path is looked for in, in order.

    Returns:
        An ``(N, 3)`` float array in meters.

    Raises:
        MeshReadError: If the reference cannot be resolved or the file read.
    """
    return read_mesh_vertices(resolve_mesh_path(reference, folders)) * np.asarray(
        scale, dtype=float
    )


def mesh_triangles(reference: str, scale: Sequence[float], folders: Sequence[Path]) -> np.ndarray:
    """Return a mesh collision's triangles in its collision frame, scaled.

    Args:
        reference: The mesh reference (see :func:`resolve_mesh_path`).
        scale: The per-axis scale the description gives the mesh.
        folders: The folders a relative path is looked for in, in order.

    Returns:
        A ``(T, 3, 3)`` float array in meters.

    Raises:
        MeshReadError: If the reference cannot be resolved or the file read.
    """
    return read_mesh_triangles(resolve_mesh_path(reference, folders)) * np.asarray(
        scale, dtype=float
    )
