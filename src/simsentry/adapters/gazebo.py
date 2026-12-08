# SPDX-License-Identifier: MIT
"""Gazebo adapter for SimSentry: headless launch and robot spawning.

Provides subprocess-based helpers to start ``gzserver`` in headless CI
mode and spawn the robot model at the seed's start pose. Deliberately
avoids ``rclpy`` to keep the dependency footprint minimal and match the
subprocess-driven approach used by Nav2's own test infrastructure.

Typical usage::

    proc = launch_gazebo_headless(world_path)
    try:
        start_paused_world(proc, gzserver_log_path(world_path))
        spawn_from_seed(seed, profile)
    finally:
        kill_gazebo(proc)

:func:`inject_contact_sensors` patches the robot SDF before spawn to
add a ``libgazebo_ros_bumper.so`` plugin to every collision-bearing
link, all publishing to :data:`CONTACT_TOPIC` as
``gazebo_msgs/ContactsState``. A robot that ends up with no contact
sensor cannot measure the ``collisions`` gate, so the spawn fails
before the robot moves when the seed defines that gate.

:func:`inject_ground_truth_publisher` adds a ``libgazebo_ros_p3d.so``
plugin that publishes the robot's world pose on
:data:`GROUND_TRUTH_TOPIC`, for a robot whose ``/odom`` is not its world
pose.

:func:`set_friction_directions` sets the first friction direction on the
collisions a robot profile names, in the copy that is spawned.

:func:`set_link_inertials` writes an ``<inertial>`` on the links a robot
profile names, in the copy that is spawned.

:data:`CONTACT_TOPIC` carrying ``gazebo_msgs/ContactsState`` is the
sole coupling between this module and gate evaluation: the eval modules
never import from here, so any engine adapter publishing the same topic
replaces this one wholesale.
"""

from __future__ import annotations

import errno
import logging
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import unquote

import defusedxml.ElementTree as DET
import numpy as np
from defusedxml import DefusedXmlException

from simsentry.adapters.clock import check_no_clock_publisher
from simsentry.adapters.drive_preflight import DriveState
from simsentry.adapters.identifiers import ROBOT_POSE_KEY
from simsentry.adapters.physics_thread import (
    PhysicsThreadPriority,
    measure_running_share,
    pick_physics_thread,
)
from simsentry.adapters.process_group import (
    exit_status_text,
    interrupt_process_group,
    last_output_line,
    popen_session_leader,
    read_log_tail,
    release_exited_session_leader,
    run_command,
    strip_color_codes,
)
from simsentry.adapters.ros2_graph import stop_ros2_call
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
    mesh_vertices,
    meshes_gazebo_cannot_find,
)
from simsentry.dds_profile import apply_gzserver_dds_profile_env
from simsentry.robot_outline import rpy_to_matrix
from simsentry.worlds.generator import PHYSICS_UPDATE_RATE_HZ

if TYPE_CHECKING:
    from simsentry.adapters.sim_wait import SimWaitRecord
    from simsentry.robot_profile import GazeboAssetConfig, LinkInertial, RobotProfile
    from simsentry.scenarios.loader import ScenarioSeed

logger = logging.getLogger(__name__)

CONTACT_TOPIC: str = "/simsentry/contacts"

GROUND_TRUTH_TOPIC: str = "/simsentry/ground_truth"

_GROUND_TRUTH_PLUGIN_NAME: str = "simsentry_ground_truth"
_GROUND_TRUTH_RATE_HZ: float = 50.0  # Ten samples inside the speed gates' 0.20 s dwell.

GZSERVER_LOG_NAME: str = "gzserver.log"

GAZEBO_DEFAULT_MASTER_PORT: int = 11345


class GazeboMasterPortInUseError(RuntimeError):
    """Raised when another process holds the Gazebo master port, so ``gzserver`` cannot start."""


def sample_model_pose_via_gz_cli(
    model_name: str,
) -> tuple[float, float, float] | None:
    """Sample a Gazebo model's world pose via ``gz model -m <name> -p``.

    Communicates directly with ``gzserver`` over Gazebo transport; no
    ROS 2 middleware is needed. Output format is six space-separated
    floats: ``x y z roll pitch yaw``.

    Args:
        model_name: Gazebo entity name (e.g. ``"robot_under_test"`` or
            ``"dynamic_actor_0"``).

    Returns:
        ``(x, y, yaw)`` in world frame, or ``None`` on any failure
        (timeout, missing binary, non-zero exit, malformed stdout).
    """
    try:
        result = subprocess.run(
            run_command(["gz", "model", "-m", model_name, "-p"]),
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
        logger.debug("Ground truth sample for %s failed: %s", model_name, exc)
        return None

    if result.returncode != 0:
        logger.debug("gz model -m %s returned %d", model_name, result.returncode)
        return None

    parts = result.stdout.strip().split()
    if len(parts) < 6:
        logger.debug("gz model output for %s unexpected: %r", model_name, result.stdout)
        return None

    try:
        x = float(parts[0])
        y = float(parts[1])
        yaw = float(parts[5])
        return (x, y, yaw)
    except (ValueError, IndexError):
        return None


# The gazebo_ros world plugin behind /get_joint_properties. It is a world
# plugin, so gzserver's -s flag loads it without creating its services.
PROPERTIES_PLUGIN: str = "libgazebo_ros_properties.so"

_JOINT_PROPERTIES_SERVICE: str = "/get_joint_properties"
_JOINT_PROPERTIES_TYPE: str = "gazebo_msgs/srv/GetJointProperties"
_JOINT_SERVICE_TIMEOUT_S: float = 10.0
_RE_JOINT_RATE = re.compile(r"\brate=\[([^\]]*)\]")


def sample_joint_rate(joint_name: str) -> float | None:
    """Return a Gazebo joint's current rate via ``/get_joint_properties``, or ``None``.

    Needs :data:`PROPERTIES_PLUGIN` in the world (:func:`add_properties_plugin`).

    Args:
        joint_name: The joint's name as the URDF declares it.

    Returns:
        The first axis rate in rad/s, or ``None`` when the call fails, the
        service is absent or reports no such joint.
    """
    cmd = [
        "ros2",
        "service",
        "call",
        _JOINT_PROPERTIES_SERVICE,
        _JOINT_PROPERTIES_TYPE,
        f"{{joint_name: '{joint_name}'}}",
    ]
    try:
        result = subprocess.run(
            run_command(cmd), capture_output=True, text=True, timeout=_JOINT_SERVICE_TIMEOUT_S
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError) as exc:
        logger.debug("Joint rate sample for %s failed: %s", joint_name, exc)
        return None
    if result.returncode != 0 or "success=True" not in result.stdout:
        logger.debug("get_joint_properties for %s answered: %r", joint_name, result.stdout)
        return None
    match = _RE_JOINT_RATE.search(result.stdout)
    if match is None or not match.group(1).strip():
        return None
    try:
        return float(match.group(1).split(",")[0])
    except ValueError:
        return None


def add_properties_plugin(world_sdf_path: Path) -> None:
    """Add :data:`PROPERTIES_PLUGIN` to a world SDF's ``<world>``, unless it is already there.

    Args:
        world_sdf_path: The world file to edit in place.

    Raises:
        ValueError: If the file does not parse or has no ``<world>`` element.
    """
    try:
        tree = DET.parse(world_sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise ValueError(f"could not parse world SDF {world_sdf_path}: {exc}") from exc
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError(f"world SDF {world_sdf_path} has no <world> element")
    if any(p.get("filename") == PROPERTIES_PLUGIN for p in world.findall("plugin")):
        return
    ET.SubElement(world, "plugin", {"name": "gazebo_ros_properties", "filename": PROPERTIES_PLUGIN})
    tree.write(world_sdf_path, encoding="utf-8", xml_declaration=True)


class GazeboDriveState:
    """Chassis and wheel readings of the robot under test, for the drive probe.

    Args:
        wheel_joints: The drive wheel joints the diff-drive plugin names.
            Empty leaves the wheel reading out.
        model_name: The robot's Gazebo entity name.
    """

    def __init__(self, wheel_joints: Sequence[str], model_name: str = ROBOT_POSE_KEY) -> None:
        self._wheel_joints = tuple(wheel_joints)
        self._model_name = model_name

    def chassis_pose(self) -> tuple[float, float, float] | None:
        """Return the robot's ground-truth ``(x, y, yaw)``, or ``None``."""
        return sample_model_pose_via_gz_cli(self._model_name)

    def drive_response(self) -> DriveState:
        """Return the fastest drive wheel rate, with no drive target reading."""
        rates = [
            abs(rate)
            for joint in self._wheel_joints
            if (rate := sample_joint_rate(joint)) is not None
        ]
        return DriveState(wheel_speed_radps=round(max(rates), 4) if rates else None)

    def drive_target(self) -> None:
        """Return ``None``, because Gazebo's diff-drive plugin exposes no drive target."""
        return None

    def sim_waits(self) -> list[SimWaitRecord]:
        """Return no records, because these readings ask gzserver over its own CLI and wait on no step."""
        return []


def rewrite_mesh_uris(sdf_path: Path, work_dir: Path, mesh_folders: Sequence[Path]) -> Path:
    """Return a copy of a robot SDF whose mesh paths Gazebo finds where SimSentry reads them.

    A relative mesh path becomes the absolute path of the file in the first
    of *mesh_folders* that holds it, a ``package://`` mesh reads
    ``model://``, as ``gz sdf -p`` writes it, and a ``file://`` mesh whose
    decoded path names a file becomes that file's absolute path. Collision
    and visual meshes both change. Writes ``work_dir / "robot_meshes.sdf"``.

    Args:
        sdf_path: The robot SDF.
        work_dir: Directory in which to write the copy.
        mesh_folders: The folders a relative mesh path is looked for in, in
            order.

    Returns:
        The copy's path, or *sdf_path* when it cannot be parsed or no mesh
        path changes.

    Raises:
        OSError: If the copy cannot be written.
    """
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError):
        return sdf_path
    # spawn_entity sends the SDF as a string, so Gazebo reads a relative mesh
    # path from its own working directory, and it has no lookup for package://.
    rewritten = 0
    for mesh in tree.getroot().iter("mesh"):
        uri = mesh.find("uri")
        reference = (uri.text or "").strip() if uri is not None else ""
        if not reference:
            continue
        scheme, _, rest = reference.partition("://")
        if scheme == "file" and unquote(rest) != rest and Path(unquote(rest)).is_file():
            # SimSentry reads a file:// path decoded, and Gazebo looks it up as written.
            found = str(Path(unquote(rest)).resolve())
        elif "://" in reference:
            found = gazebo_mesh_reference(reference)
        elif Path(reference).is_absolute():
            found = reference
        else:
            found = next(
                (
                    str((Path(folder) / reference).resolve())
                    for folder in mesh_folders
                    if (Path(folder) / reference).is_file()
                ),
                reference,
            )
        if found != reference:
            uri.text = found
            rewritten += 1
    if rewritten == 0:
        return sdf_path
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    copy_path = work_dir / "robot_meshes.sdf"
    # No XML declaration; spawn_entity.py's lxml parse rejects it.
    tree.write(copy_path, encoding="unicode")
    logger.info("Mesh paths: %d rewritten for Gazebo in %s", rewritten, copy_path)
    return copy_path


class FrictionDirectionError(RuntimeError):
    """The robot SDF could not be given a collision's friction direction."""


def set_friction_directions(
    sdf_path: Path, work_dir: Path, directions: Mapping[str, tuple[float, float, float]]
) -> Path:
    """Return a copy of a robot SDF whose named collisions state their first friction direction.

    Each named collision's ``surface/friction/ode/fdir1`` is set to its
    vector, given in that collision's own frame. Writes
    ``work_dir / "robot_friction.sdf"``.

    Args:
        sdf_path: The robot SDF.
        work_dir: Directory in which to write the copy.
        directions: The ``fdir1`` vector per collision name.

    Returns:
        The copy's path, or *sdf_path* when *directions* is empty.

    Raises:
        FrictionDirectionError: If the SDF cannot be parsed, a named
            collision is missing or appears more than once, or the copy
            cannot be written.
    """
    if not directions:
        return sdf_path
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise FrictionDirectionError(
            f"friction direction: could not parse {sdf_path} ({exc})"
        ) from exc
    collisions: dict[str, list[ET.Element]] = {name: [] for name in directions}
    for collision in tree.getroot().iter("collision"):
        if collision.get("name") in collisions:
            collisions[collision.get("name")].append(collision)
    for name, vector in directions.items():
        if len(collisions[name]) != 1:
            raise FrictionDirectionError(
                f"friction direction: {sdf_path} has {len(collisions[name])} collisions named "
                f"{name!r}, where the robot profile sets fdir1 on exactly one; check that the "
                "installed model is the one the profile names"
            )
        node = collisions[name][0]
        for tag in ("surface", "friction", "ode", "fdir1"):
            child = node.find(tag)
            node = child if child is not None else ET.SubElement(node, tag)
        node.text = " ".join(f"{value:g}" for value in vector)
    try:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        copy_path = work_dir / "robot_friction.sdf"
        # No XML declaration; spawn_entity.py's lxml parse rejects it.
        tree.write(copy_path, encoding="unicode")
    except OSError as exc:
        raise FrictionDirectionError(
            f"friction direction: could not write the copy to {work_dir} ({exc})"
        ) from exc
    logger.info("Friction direction: fdir1 set on %s in %s", ", ".join(directions), copy_path)
    return copy_path


class LinkInertialError(RuntimeError):
    """The robot SDF could not be given a link's inertial."""


def set_link_inertials(
    sdf_path: Path, work_dir: Path, inertials: Mapping[str, "LinkInertial"]
) -> Path:
    """Return a copy of a robot SDF whose named links state the given inertials.

    Each named link must state no ``<inertial>`` of its own. It gets one with
    the mass and a diagonal inertia matrix. Writes
    ``work_dir / "robot_inertials.sdf"``.

    Args:
        sdf_path: The robot SDF.
        work_dir: Directory in which to write the copy.
        inertials: The inertial per link name.

    Returns:
        The copy's path, or *sdf_path* when *inertials* is empty.

    Raises:
        LinkInertialError: If the SDF cannot be parsed, a named link is
            missing, appears more than once or already states an inertial,
            or the copy cannot be written.
    """
    if not inertials:
        return sdf_path
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise LinkInertialError(f"link inertial: could not parse {sdf_path} ({exc})") from exc
    links: dict[str, list[ET.Element]] = {name: [] for name in inertials}
    for link in tree.getroot().iter("link"):
        if link.get("name") in links:
            links[link.get("name")].append(link)
    for name, inertial in inertials.items():
        if len(links[name]) != 1:
            raise LinkInertialError(
                f"link inertial: {sdf_path} has {len(links[name])} links named {name!r}, where the "
                "robot profile writes an inertial on exactly one; check that the installed model is "
                "the one the profile names"
            )
        link = links[name][0]
        if link.find("inertial") is not None:
            raise LinkInertialError(
                f"link inertial: {sdf_path} link {name!r} already has an <inertial>, and the robot "
                "profile adds one only to a link without one; check that the installed model is "
                "the one the profile names"
            )
        node = ET.Element("inertial")
        ET.SubElement(node, "mass").text = f"{inertial.mass_kg:g}"
        matrix = ET.SubElement(node, "inertia")
        ixx, iyy, izz = inertial.inertia_kg_m2
        for tag, value in (
            ("ixx", ixx),
            ("ixy", 0.0),
            ("ixz", 0.0),
            ("iyy", iyy),
            ("iyz", 0.0),
            ("izz", izz),
        ):
            ET.SubElement(matrix, tag).text = f"{value:g}"
        link.insert(0, node)
    try:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        copy_path = work_dir / "robot_inertials.sdf"
        # No XML declaration; spawn_entity.py's lxml parse rejects it.
        tree.write(copy_path, encoding="unicode")
    except OSError as exc:
        raise LinkInertialError(
            f"link inertial: could not write the copy to {work_dir} ({exc})"
        ) from exc
    logger.info("Link inertial: written on %s in %s", ", ".join(inertials), copy_path)
    return copy_path


class SensorRemovalError(RuntimeError):
    """A sensor could not be left out of the robot SDF."""


def remove_sensors(sdf_path: Path, work_dir: Path, names: Sequence[str]) -> Path:
    """Return a copy of a robot SDF without its named sensors.

    Each named ``<sensor>`` element is removed, with the plugins inside it. Its
    link stays. Writes ``work_dir / "robot_sensors.sdf"``.

    Args:
        sdf_path: The robot SDF.
        work_dir: Directory in which to write the copy.
        names: The names of the sensors to leave out.

    Returns:
        The copy's path, or *sdf_path* when *names* is empty.

    Raises:
        SensorRemovalError: If the SDF cannot be parsed, a named sensor is
            missing or appears more than once, or the copy cannot be written.
    """
    if not names:
        return sdf_path
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise SensorRemovalError(f"sensor removal: could not parse {sdf_path} ({exc})") from exc
    found: dict[str, list[tuple[ET.Element, ET.Element]]] = {name: [] for name in names}
    for parent in tree.getroot().iter():
        for sensor in parent.findall("sensor"):
            if sensor.get("name") in found:
                found[sensor.get("name")].append((parent, sensor))
    for name in names:
        if len(found[name]) != 1:
            raise SensorRemovalError(
                f"sensor removal: {sdf_path} has {len(found[name])} sensors named {name!r}, but "
                "the robot profile expects exactly one; check that the installed model is the "
                "one the profile names"
            )
        parent, sensor = found[name][0]
        parent.remove(sensor)
    try:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        copy_path = work_dir / "robot_sensors.sdf"
        # No XML declaration; spawn_entity.py's lxml parse rejects it.
        tree.write(copy_path, encoding="unicode")
    except OSError as exc:
        raise SensorRemovalError(
            f"sensor removal: could not write the copy to {work_dir} ({exc})"
        ) from exc
    logger.info("Sensor removal: %s left out in %s", ", ".join(names), copy_path)
    return copy_path


class ContactSensorInjectionError(RuntimeError):
    """The robot SDF could not be given a contact sensor."""


class NoContactSensorLinkError(ContactSensorInjectionError):
    """No link of the robot can carry a contact sensor."""


def inject_contact_sensors(
    sdf_path: Path,
    work_dir: Path,
    *,
    exclude_links: list[str] | None = None,
    robot_urdf: Path | None = None,
    source_sdf: Path | None = None,
) -> Path:
    """Patch a robot SDF to add a contact sensor on every collision-bearing link.

    Writes ``work_dir / "robot_contact.sdf"`` and returns its path.
    Idempotent: links that already have a contact sensor are left
    alone and still count as sensor-bearing.

    Args:
        sdf_path: Path to the robot SDF to patch.
        work_dir: Directory in which to write the patched SDF.
        exclude_links: Optional list of link names to skip (matched
            against each ``<link name="...">`` attribute). Useful for
            links that are expected to contact the environment during
            normal operation, such as sacrificial skids or a gripper
            that rests on shelves.
        robot_urdf: The robot's URDF, named with the SDF when no link has
            a collision.
        source_sdf: The SDF that *sdf_path* was copied from, named in its
            place when no link can carry a contact sensor.

    Raises:
        NoContactSensorLinkError: If no link has a collision, or
            *exclude_links* names every link that has one.
        ContactSensorInjectionError: If the SDF cannot be parsed, has no
            ``<model>``, or the patched file cannot be written.
    """
    # The SDF may be operator-supplied (BYOS robot.sdf_path); DTDs (entity
    # expansion) are forbidden outright.
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, FileNotFoundError, OSError) as exc:
        raise ContactSensorInjectionError(
            f"contact sensor injection: could not parse {sdf_path} ({exc})"
        ) from exc

    root = tree.getroot()
    model = root.find("model") if root.tag != "model" else root
    if model is None:
        raise ContactSensorInjectionError(
            f"contact sensor injection: no <model> element in {sdf_path}"
        )

    exclude_set: set[str] = set(exclude_links or ())
    excluded_hits: set[str] = set()

    patched_link_count = 0
    sensor_link_count = 0
    for link in model.findall("link"):
        collisions = link.findall("collision")
        if not collisions:
            continue

        link_name = link.get("name", "unnamed_link")

        if link_name in exclude_set:
            excluded_hits.add(link_name)
            logger.info(
                "Contact sensor injection: skipping link '%s' (robot.contact_exclude_links)",
                link_name,
            )
            continue

        # Idempotent: skip links that already have a contact sensor.
        already_patched = any(s.get("type") == "contact" for s in link.findall("sensor"))
        if already_patched:
            logger.debug(
                "Contact sensor injection: link %s already patched, skipping",
                link_name,
            )
            sensor_link_count += 1
            continue

        sensor = ET.SubElement(
            link,
            "sensor",
            {"name": f"{link_name}_contact", "type": "contact"},
        )
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "50"
        contact = ET.SubElement(sensor, "contact")
        for col in collisions:
            col_name = col.get("name")
            if col_name is None:
                continue
            ET.SubElement(contact, "collision").text = col_name

        plugin = ET.SubElement(
            sensor,
            "plugin",
            {
                "name": f"{link_name}_bumper",
                "filename": "libgazebo_ros_bumper.so",
            },
        )
        ros = ET.SubElement(plugin, "ros")
        # Remap key must be ``bumper_states`` exactly; ``~/bumper_states``
        # silently misses and every link falls through to /bumper_states.
        ET.SubElement(ros, "remapping").text = f"bumper_states:={CONTACT_TOPIC}"
        ET.SubElement(plugin, "frame_name").text = link_name

        patched_link_count += 1
        sensor_link_count += 1

    unmatched = exclude_set - excluded_hits
    if unmatched:
        logger.warning(
            "Contact sensor injection: exclude_links entries did not match any "
            "collision-bearing link in %s: %s. One cause is gz sdf -p merging a fixed "
            "joint's child into its parent, which moves the child's contacts onto the "
            "parent's sensor; simsentry doctor reports that case as urdf-exclude-links",
            sdf_path,
            sorted(unmatched),
        )

    if sensor_link_count == 0:
        named_sdf = sdf_path if source_sdf is None else source_sdf
        if excluded_hits:
            raise NoContactSensorLinkError(
                f"contact sensor injection: every collision-bearing link in {named_sdf} is "
                "listed in robot.contact_exclude_links, so no link carries a contact sensor; "
                "leave at least one link unexcluded"
            )
        raise NoContactSensorLinkError(
            f"contact sensor injection: no link in {named_sdf} has a <collision> element, "
            "so no link can carry a contact sensor"
            + ("" if robot_urdf is None else f" (robot URDF {robot_urdf})")
        )
    if patched_link_count == 0:
        logger.info("Contact sensor injection: %s already carries contact sensors", sdf_path)
        return sdf_path

    try:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        patched_path = work_dir / "robot_contact.sdf"
        # No XML declaration; spawn_entity.py's lxml parse rejects it.
        tree.write(patched_path, encoding="unicode")
    except OSError as exc:
        raise ContactSensorInjectionError(
            f"contact sensor injection: could not write the patched SDF to {work_dir} ({exc})"
        ) from exc

    logger.info(
        "Contact sensor injection: patched %d link(s) in %s → %s",
        patched_link_count,
        sdf_path,
        patched_path,
    )
    return patched_path


class GroundTruthInjectionError(RuntimeError):
    """The robot SDF could not be given a ground-truth pose publisher."""


def inject_ground_truth_publisher(sdf_path: Path, work_dir: Path) -> Path:
    """Patch a robot SDF to publish its world pose on :data:`GROUND_TRUTH_TOPIC`.

    The pose is the model's canonical link: the ``canonical_link`` the
    model names, else its first link. Writes
    ``work_dir / "robot_ground_truth.sdf"`` and returns its path. A model
    that already has the publisher is returned unchanged.

    Args:
        sdf_path: Path to the robot SDF to patch.
        work_dir: Directory in which to write the patched SDF.

    Raises:
        GroundTruthInjectionError: If the SDF cannot be parsed, has no
            ``<model>`` or no ``<link>``, or the patched file cannot be
            written.
    """
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise GroundTruthInjectionError(
            f"ground-truth publisher: could not parse {sdf_path} ({exc})"
        ) from exc
    root = tree.getroot()
    model = root if root.tag == "model" else root.find("model")
    if model is None:
        raise GroundTruthInjectionError(f"ground-truth publisher: no <model> element in {sdf_path}")
    if any(p.get("name") == _GROUND_TRUTH_PLUGIN_NAME for p in model.findall("plugin")):
        return sdf_path
    body = model.get("canonical_link")
    if body is None:
        first_link = model.find("link")
        if first_link is None or not first_link.get("name"):
            raise GroundTruthInjectionError(
                f"ground-truth publisher: no named <link> in {sdf_path}"
            )
        body = first_link.get("name")

    plugin = ET.SubElement(
        model, "plugin", {"name": _GROUND_TRUTH_PLUGIN_NAME, "filename": "libgazebo_ros_p3d.so"}
    )
    ros = ET.SubElement(plugin, "ros")
    # The plugin's default topic is odom: the namespace keeps a missed remap
    # off the robot's own /odom.
    namespace, _, name = GROUND_TRUTH_TOPIC.rpartition("/")
    ET.SubElement(ros, "namespace").text = namespace
    ET.SubElement(ros, "remapping").text = f"odom:={name}"
    ET.SubElement(plugin, "body_name").text = body
    ET.SubElement(plugin, "frame_name").text = "world"
    ET.SubElement(plugin, "update_rate").text = f"{_GROUND_TRUTH_RATE_HZ:g}"

    try:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        patched_path = work_dir / "robot_ground_truth.sdf"
        # No XML declaration; spawn_entity.py's lxml parse rejects it.
        tree.write(patched_path, encoding="unicode")
    except OSError as exc:
        raise GroundTruthInjectionError(
            f"ground-truth publisher: could not write the patched SDF to {work_dir} ({exc})"
        ) from exc
    logger.info(
        "Ground-truth publisher: link %s of %s publishes on %s",
        body,
        patched_path,
        GROUND_TRUTH_TOPIC,
    )
    return patched_path


# Ground clearance left under the robot's lowest collision point at spawn.
_SPAWN_CLEARANCE_M: float = 0.01
# Penetration below this is float/authoring noise (rpy written as 1.57
# instead of π/2); this is not a submerged robot, never worth shifting spawn.
_SPAWN_PENETRATION_EPSILON_M: float = 1e-4


@dataclass
class SpawnRequest:
    """All parameters needed to insert a robot into a running Gazebo world.

    Attributes:
        entity_name: Gazebo entity name for the spawned model.
        model_sdf_path: Absolute path to the robot's SDF file.
        x: Spawn X coordinate (meters).
        y: Spawn Y coordinate (meters).
        z: Spawn Z coordinate (meters). Slightly above ground to
            avoid clipping.
        yaw: Spawn heading in radians.
    """

    entity_name: str = ROBOT_POSE_KEY
    model_sdf_path: Path = field(default_factory=lambda: Path("."))
    x: float = 0.0
    y: float = 0.0
    z: float = _SPAWN_CLEARANCE_M
    yaw: float = 0.0


def _parse_pose(elem) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(translation, rotation matrix)`` from *elem*'s ``<pose>`` child.

    A missing or empty ``<pose>`` is the identity.

    Raises:
        ValueError: If the pose text is not six floats.
    """
    pose_el = elem.find("pose")
    text = (pose_el.text or "") if pose_el is not None else ""
    if not text.strip():
        return np.zeros(3), np.eye(3)
    vals = [float(v) for v in text.split()]
    if len(vals) != 6:
        raise ValueError(f"Expected 6 pose values, got {len(vals)}: {text!r}")
    return np.array(vals[:3]), rpy_to_matrix(vals[3], vals[4], vals[5])


def _geometry_support_below_m(
    geom_el, rotation: np.ndarray, mesh_folders: Sequence[Path]
) -> float | None:
    """Distance from a collision's origin to its lowest point along model -z.

    Exact support functions for the SDF primitive shapes and for the
    vertices of an STL or OBJ mesh under *rotation* (the composed
    model←collision rotation). Returns ``None`` for shapes with no extent
    to read (plane, polyline).

    Raises:
        MeshReadError: If the geometry is a mesh that cannot be read.
    """
    mesh = geom_el.find("mesh")
    if mesh is not None:
        if mesh.find("submesh") is not None:
            raise MeshReadError("names a submesh, which SimSentry does not read")
        scale = [float(v) for v in (mesh.findtext("scale") or "1 1 1").split()]
        reference = gazebo_mesh_reference((mesh.findtext("uri") or "").strip())
        vertices = mesh_vertices(reference, scale, mesh_folders)
        return float(-(vertices @ rotation[2]).min())

    box_size = geom_el.find("box/size")
    if box_size is not None:
        sx, sy, sz = (float(v) for v in (box_size.text or "").split())
        half = np.array([sx, sy, sz]) / 2.0
        return float(np.abs(rotation[2, :]) @ half)

    cyl = geom_el.find("cylinder")
    if cyl is not None:
        radius = float(cyl.findtext("radius", default=""))
        length = float(cyl.findtext("length", default=""))
        axis_z = abs(float(rotation[2, 2]))
        radial = math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
        return (length / 2.0) * axis_z + radius * radial

    sphere_radius = geom_el.find("sphere/radius")
    if sphere_radius is not None:
        return float(sphere_radius.text or "")

    return None


class CollisionExtents(NamedTuple):
    """What the SDF's collision shapes say about how low the robot reaches.

    Attributes:
        lowest_m: The minimum z any box, cylinder, sphere or readable mesh
            collision reaches in the model frame, or ``None`` when the SDF
            is unreadable or carries no such collision.
        unreadable_meshes: The mesh collisions whose files could not be
            read, so ``lowest_m`` leaves them out.
    """

    lowest_m: float | None
    unreadable_meshes: list[UnreadableMesh]


def collision_extents(sdf_path: Path, mesh_folders: Sequence[Path] = ()) -> CollisionExtents:
    """Return the lowest collision extent of a robot SDF and the meshes it could not read.

    Composes each link's pose with each of its collisions' poses and takes
    the minimum z reached by any collision geometry, reading STL and OBJ
    meshes from their files. A ``package://`` mesh is looked up and named
    as ``model://``, where Gazebo looks for it.

    Args:
        sdf_path: The robot SDF.
        mesh_folders: The folders a relative mesh path is looked for in, in
            order.

    Returns:
        The lowest extent and the meshes left out of it.
    """
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, FileNotFoundError, OSError) as exc:
        logger.warning("Spawn-z derivation: could not parse %s (%s)", sdf_path, exc)
        return CollisionExtents(None, [])

    lowest: float | None = None
    unreadable: list[UnreadableMesh] = []
    try:
        root = tree.getroot()
        model = root.find("model") if root.tag != "model" else root
        if model is None:
            return CollisionExtents(None, [])
        for link in model.findall("link"):
            link_t, link_rot = _parse_pose(link)
            for col in link.findall("collision"):
                geom = col.find("geometry")
                if geom is None:
                    continue
                col_t, col_rot = _parse_pose(col)
                center = link_t + link_rot @ col_t
                try:
                    below = _geometry_support_below_m(geom, link_rot @ col_rot, mesh_folders)
                except MeshReadError as exc:
                    reference = gazebo_mesh_reference((geom.findtext("mesh/uri") or "").strip())
                    unreadable.append(UnreadableMesh(link.get("name") or "?", reference, str(exc)))
                    continue
                if below is None:
                    logger.debug(
                        "Spawn-z derivation: skipping collision '%s' in link '%s', which has "
                        "no extent to read",
                        col.get("name"),
                        link.get("name"),
                    )
                    continue
                extent = float(center[2]) - below
                lowest = extent if lowest is None else min(lowest, extent)
    except (ValueError, TypeError) as exc:
        logger.warning("Spawn-z derivation: malformed geometry in %s (%s)", sdf_path, exc)
        return CollisionExtents(None, [])
    return CollisionExtents(lowest, unreadable)


def sdf_url_references(sdf_path: Path) -> list[UrlReference]:
    """Return every ``http`` or ``https`` URL a ``<uri>`` of a robot SDF holds, in document order.

    Args:
        sdf_path: The robot SDF.

    Returns:
        One entry per URL. Empty when the SDF holds none or cannot be parsed.
    """
    try:
        root = DET.parse(sdf_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError):
        return []
    references: list[UrlReference] = []

    def collect(element: ET.Element, link: str | None, included: bool) -> None:
        if element.tag == "link":
            link = element.get("name") or "?"
        included = included or element.tag == "include"
        text = (element.text or "").strip()
        if element.tag == "uri" and is_download_url(text):
            references.append(UrlReference(link, included, text))
        for child in element:
            collect(child, link, included)

    collect(root, None, False)
    return list(dict.fromkeys(references))


def spawn_mesh_folders(asset: "GazeboAssetConfig | None") -> list[Path]:
    """Return where a relative mesh path in the robot's SDF is looked for, in order.

    The SDF's own folder comes first, then the URDF's, because ``gz sdf -p``
    keeps the URDF's relative paths in an SDF it writes elsewhere.
    """
    folders: list[Path] = []
    for path in (asset.sdf_path, asset.urdf_path) if asset is not None else ():
        if path is not None and Path(path).parent not in folders:
            folders.append(Path(path).parent)
    return folders


def _derive_spawn_z(profile: "RobotProfile", sdf_path: Path) -> float:
    """Spawn height leaving ground clearance under the lowest collision point.

    When the SDF's lowest collision extent would penetrate the floor at the
    default spawn height (a URDF rooted at axle height), the spawn is lifted
    so that extent clears the floor instead of spawning submerged and
    relying on the engine's penetration resolution. Robots that sit flush or
    above the floor at the default height keep it unchanged. An explicit
    ``profile.spawn_z_offset`` is added on top.

    Raises:
        MissingMeshError: If Gazebo would not find the file of a collision
            mesh.
        UnreadableMeshError: If a collision mesh cannot be read and
            ``profile.spawn_z_offset`` is unset. It names
            ``robot.spawn_z_offset``.
    """
    offset = profile.spawn_z_offset or 0.0
    mesh_folders = spawn_mesh_folders(profile.gazebo_asset)
    min_z, unreadable = collision_extents(sdf_path, mesh_folders)
    missing = meshes_gazebo_cannot_find(unreadable, mesh_folders)
    if missing:
        raise MissingMeshError(missing)
    if unreadable:
        if profile.spawn_z_offset is None:
            raise UnreadableMeshError(unreadable, ["robot.spawn_z_offset"])
        logger.info(
            "Spawn z leaves out the collision meshes it cannot read (%s); "
            "robot.spawn_z_offset adds %.3f m",
            ", ".join(f"{mesh.reference} on link '{mesh.link}'" for mesh in unreadable),
            offset,
        )
    # Lift only on actual floor penetration at the default height; robots
    # authored to sit flush at the default (lowest extent == -clearance,
    # the stock TB3s) must keep their spawn byte-unchanged.
    if min_z is not None and min_z + _SPAWN_CLEARANCE_M < -_SPAWN_PENETRATION_EPSILON_M:
        z = _SPAWN_CLEARANCE_M - min_z + offset
        logger.info(
            "Spawn z lifted to %.3f m (lowest collision extent %.3f m below model origin)",
            z,
            -min_z,
        )
        return z
    return _SPAWN_CLEARANCE_M + offset


def _one_line(output: str | bytes | None) -> str:
    """Return a tool's output on one line, without terminal color codes."""
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    return " ".join(strip_color_codes(output or "").split())


def urdf_to_sdf(
    urdf_path: Path,
    output_dir: Path | None = None,
) -> Path:
    """Convert a URDF file to SDF using Gazebo Classic's built-in converter.

    Runs ``gz sdf -p <urdf_path>`` and writes the resulting SDF XML to
    ``<output_dir>/<stem>.sdf``.

    .. note::

        This function handles plain URDF files only. Xacro files
        (``.xacro``, ``.urdf.xacro``) must be pre-processed to URDF
        via ``xacro <file>`` before being passed here. Xacro
        processing is **not** implemented; pass the expanded URDF instead.

    Args:
        urdf_path: Absolute or relative path to a plain URDF file.
        output_dir: Directory in which to write the generated SDF.
            Created automatically if it does not exist. When ``None``,
            a fresh private temp directory is created.

    Returns:
        Absolute :class:`~pathlib.Path` to the generated ``.sdf`` file.

    Raises:
        FileNotFoundError: If *urdf_path* does not exist on disk or
            the ``gz`` binary is not found on ``PATH``.
        ValueError: If *urdf_path* is a xacro file by suffix or content.
        ConversionDownloadError: If the conversion downloaded a model into
            its Fuel cache folder, or names a URL it could not download.
        RuntimeError: If the ``gz sdf -p`` command exits with a
            non-zero status or produces empty output.
    """
    from simsentry.robot_profile import ensure_plain_urdf

    urdf_path = Path(urdf_path).resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")
    ensure_plain_urdf(urdf_path)

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="simsentry_")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    sdf_output_path = out / f"{urdf_path.stem}.sdf"

    cmd = ["gz", "sdf", "-p", str(urdf_path)]
    logger.debug("URDF→SDF command: %s", " ".join(cmd))

    # gz sdf -p downloads a model that an include names by URL.
    fuel_folder = _empty_fuel_folder(sdf_output_path, URDF_CONVERSION_FUEL_FOLDER_NAME)
    env = {**os.environ, FUEL_FOLDER_ENV: str(fuel_folder)}
    try:
        try:
            result = subprocess.run(
                run_command(cmd, env),
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                "Could not find 'gz' on PATH. Is Gazebo Classic installed and sourced?"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            _refuse_conversion_downloads(fuel_folder, exc.stderr)
            raise RuntimeError("URDF→SDF conversion timed out after 30s") from exc
        _refuse_conversion_downloads(fuel_folder, result.stderr)
    finally:
        shutil.rmtree(fuel_folder, ignore_errors=True)

    if result.returncode != 0:
        said = _one_line(result.stderr) or _one_line(result.stdout)
        raise RuntimeError(f"URDF→SDF conversion failed (exit {result.returncode}): {said}")

    sdf_xml = result.stdout
    if not sdf_xml or not sdf_xml.strip():
        # gz sdf exits 0 on a URDF it cannot convert and names the defect on stderr.
        said = _one_line(result.stderr)
        raise RuntimeError(
            "URDF→SDF conversion produced no SDF. "
            + (f"gz sdf said: {said.removesuffix('.')}. " if said else "")
            + "Check that the URDF is valid and not a xacro file."
        )

    sdf_output_path.write_text(sdf_xml, encoding="utf-8")
    logger.info("Converted URDF → SDF: %s → %s", urdf_path, sdf_output_path)
    return sdf_output_path


_UNFOUND_URL_RE = re.compile(r"Unable to find uri\[(https?://[^\]\s]+)\]")


def _refuse_conversion_downloads(fuel_folder: Path, stderr: str | bytes | None) -> None:
    """Raise when the URDF conversion downloaded a model or names a URL it could not download.

    Args:
        fuel_folder: The Fuel cache folder the conversion ran with.
        stderr: What the conversion wrote to stderr, or ``None``.

    Raises:
        ConversionDownloadError: If *fuel_folder* holds a file or *stderr*
            names an ``http(s)`` URI the conversion could not find.
    """
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    models = _downloaded_models(fuel_folder)
    urls = list(dict.fromkeys(_UNFOUND_URL_RE.findall(stderr or "")))
    if models or urls:
        raise ConversionDownloadError(models, urls)


def _downloaded_models(fuel_folder: Path) -> list[str]:
    """Return each model folder under *fuel_folder*, or each file when none holds a model."""
    models = sorted(
        str(p.parent.relative_to(fuel_folder)) for p in fuel_folder.rglob("model.config")
    )
    if models:
        return models
    return sorted(str(p.relative_to(fuel_folder)) for p in fuel_folder.rglob("*") if p.is_file())


def resolve_model_path(profile: "RobotProfile") -> Path:
    """Return the Gazebo SDF path from a :class:`RobotProfile`.

    Args:
        profile: Built-in or BYOS-materialized profile carrying a
            populated :attr:`gazebo_asset.sdf_path`.

    Returns:
        Absolute :class:`~pathlib.Path` to a valid, non-empty SDF file.

    Raises:
        ValueError: If ``profile.gazebo_asset`` is ``None`` or its
            ``sdf_path`` is unset.
        FileNotFoundError: If the SDF file does not exist on disk.
        RuntimeError: If the SDF file is empty.
    """
    if profile.gazebo_asset is None or profile.gazebo_asset.sdf_path is None:
        raise ValueError(
            f"RobotProfile {profile.model_name!r} has no Gazebo SDF; cannot spawn on Gazebo."
        )
    path = Path(profile.gazebo_asset.sdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Robot SDF not found at {path} (profile: {profile.model_name!r}).")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Robot SDF at {path} is empty (profile: {profile.model_name!r}).")
    logger.debug("Resolved profile %r → %s", profile.model_name, path)
    return path


def _build_spawn_command(request: SpawnRequest) -> list[str]:
    """Build the ``ros2 run gazebo_ros spawn_entity.py`` argument list.

    Args:
        request: A populated :class:`SpawnRequest`.

    Returns:
        A list of strings suitable for :func:`subprocess.run`.
    """
    return [
        "ros2",
        "run",
        "gazebo_ros",
        "spawn_entity.py",
        "-entity",
        request.entity_name,
        "-file",
        str(request.model_sdf_path),
        "-x",
        str(request.x),
        "-y",
        str(request.y),
        "-z",
        str(request.z),
        "-Y",
        str(request.yaw),
    ]


# spawn_entity.py ends every failed spawn with this line and prints the reason
# on the line before it.
_SPAWN_FAILED_CLOSING: str = "Spawn service failed. Exiting."


def _spawn_output_reason(output: str | bytes | None) -> str | None:
    """Return the last line of ``spawn_entity``'s output that says why it failed."""
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    lines = [line.strip() for line in strip_color_codes(output or "").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) > 1 and lines[-1].endswith(_SPAWN_FAILED_CLOSING):
        lines.pop()
    return lines[-1] if lines else None


def spawn_robot_subprocess(request: SpawnRequest, timeout_s: int = 30) -> None:
    """Spawn a robot into Gazebo via the ``spawn_entity`` CLI tool.

    Args:
        request: Parameters describing the entity to spawn.
        timeout_s: Maximum wall-clock seconds to wait for the process
            to complete.

    Raises:
        RuntimeError: If the process exits with a non-zero status. The
            message quotes the line of its output that names the reason.
        TimeoutError: If the spawn process does not finish within
            *timeout_s* seconds.
        FileNotFoundError: If the ``ros2`` binary is not found on
            ``PATH``.
    """
    cmd = _build_spawn_command(request)
    logger.debug("Spawn command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            run_command(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        reason = _spawn_output_reason(exc.stderr) or _spawn_output_reason(exc.stdout)
        message = f"spawn_entity did not complete within {timeout_s}s"
        raise TimeoutError(
            message if reason is None else f'{message}. It last printed "{reason}"'
        ) from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError("Could not find 'ros2' on PATH. Is ROS 2 sourced?") from exc

    if result.returncode == 0:
        logger.info(
            "Spawned '%s' at (%.2f, %.2f, yaw=%.2f)",
            request.entity_name,
            request.x,
            request.y,
            request.yaw,
        )
        return

    status = exit_status_text(result.returncode)
    reason = _spawn_output_reason(result.stderr) or _spawn_output_reason(result.stdout)
    raise RuntimeError(
        f"spawn_entity exited with {status} and printed nothing"
        if reason is None
        else f'spawn_entity exited with {status} after printing "{reason}"'
    )


def spawn_from_seed(
    seed: "ScenarioSeed",
    profile: "RobotProfile",
    *,
    timeout_s: int = 30,
    work_dir: Path | None = None,
    publish_ground_truth: bool = False,
) -> None:
    """Spawn the robot described by ``profile`` into Gazebo at ``seed.actors_robot.start``.

    The resolved SDF is passed through :func:`rewrite_mesh_uris`,
    :func:`set_friction_directions`, :func:`set_link_inertials` and
    :func:`inject_contact_sensors` before spawn.
    ``profile.collision.exclude_links`` is forwarded to the injector so
    listed links never get a contact sensor. A robot that cannot carry one
    spawns unpatched only when the seed defines no ``collisions`` gate.

    Args:
        seed: A loaded and validated scenario seed.
        profile: Resolved :class:`RobotProfile` for the robot under test.
        timeout_s: Timeout forwarded to :func:`spawn_robot_subprocess`.
        work_dir: Directory in which to write the patched SDFs.
            When ``None``, a fresh private temp directory is created.
        publish_ground_truth: Pass the SDF through
            :func:`inject_ground_truth_publisher` as well. A robot that
            cannot be given the publisher spawns without it, and the zone
            gates then have no track to read.

    Raises:
        ValueError: If the profile carries no Gazebo SDF.
        FileNotFoundError: If the resolved SDF file does not exist.
        RuntimeError: If the SDF file is empty, or ``spawn_entity`` fails.
        FrictionDirectionError: If a collision the profile names a friction
            direction for is not in the SDF.
        LinkInertialError: If a link the profile names an inertial for is
            not in the SDF or states one of its own.
        SensorRemovalError: If a sensor the profile leaves out is not in the
            SDF or appears more than once.
        ContactSensorInjectionError: If the seed defines a ``collisions``
            gate and the robot cannot carry a contact sensor.
        UrlReferenceError: If the SDF names a file by URL.
        MissingMeshError: If Gazebo would not find the file of a collision
            mesh.
        UnreadableMeshError: If the spawn height needs a collision mesh
            that cannot be read and ``robot.spawn_z_offset`` is unset.
        OSError: If the SDF with rewritten mesh paths cannot be written.
        TimeoutError: If spawning times out.
    """
    robot = seed.actors_robot
    source_path = resolve_model_path(profile)
    url_references = sdf_url_references(source_path)
    if url_references:
        raise UrlReferenceError(url_references)
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="simsentry_"))

    logger.info("Resolved profile %r → %s", profile.model_name, source_path)
    model_path = rewrite_mesh_uris(source_path, work_dir, spawn_mesh_folders(profile.gazebo_asset))
    model_path = set_friction_directions(
        model_path, work_dir, profile.gazebo_asset.friction_directions
    )
    model_path = set_link_inertials(model_path, work_dir, profile.gazebo_asset.link_inertials)
    model_path = remove_sensors(model_path, work_dir, profile.gazebo_asset.removed_sensors)

    try:
        patched_path = inject_contact_sensors(
            model_path,
            work_dir,
            exclude_links=list(profile.collision.exclude_links),
            robot_urdf=profile.gazebo_asset.urdf_path,
            source_sdf=source_path,
        )
    except ContactSensorInjectionError as exc:
        if seed.gates.collisions is not None:
            raise
        logger.warning(
            "%s; the seed defines no collisions gate, spawning without contact sensors", exc
        )
        patched_path = model_path

    if publish_ground_truth:
        try:
            patched_path = inject_ground_truth_publisher(patched_path, work_dir)
        except GroundTruthInjectionError as exc:
            logger.warning("%s; the zone gates will have no track and SKIP", exc)

    request = SpawnRequest(
        entity_name=ROBOT_POSE_KEY,
        model_sdf_path=patched_path,
        x=robot.start.x,
        y=robot.start.y,
        z=_derive_spawn_z(profile, patched_path),
        yaw=robot.start.yaw,
    )

    logger.info(
        "Spawning %r from seed '%s' at (%.2f, %.2f, yaw=%.2f)",
        profile.model_name,
        seed.id,
        request.x,
        request.y,
        request.yaw,
    )
    spawn_robot_subprocess(request, timeout_s=timeout_s)


# Mesa's software rasterizer reads its thread count from this variable.
RASTERIZER_THREADS_ENV: str = "LP_NUM_THREADS"

# Under Xvfb gzserver renders a robot's camera with Mesa's llvmpipe, which
# starts one thread per CPU. No gate reads a camera, and four unbounded
# gzservers on a 24-thread host held the load average at 48. A gpu_ray lidar
# is rendered the same way, and its scan rate did not change at one thread.
GZSERVER_RASTERIZER_THREADS: int = 1

# Empty turns off the online model database, whose downloads, whole or cut short, stay for later runs.
MODEL_DATABASE_ENV: str = "GAZEBO_MODEL_DATABASE_URI"

# Gazebo loads a file an earlier download left in its Fuel cache folder without checking the file.
FUEL_FOLDER_ENV: str = "IGN_FUEL_CACHE_PATH"
GZSERVER_FUEL_FOLDER_NAME: str = "gzserver_fuel"
GZCLIENT_FUEL_FOLDER_NAME: str = "gzclient_fuel"
URDF_CONVERSION_FUEL_FOLDER_NAME: str = "gz_sdf_fuel"

_MODEL_DOWNLOAD_RE = re.compile(
    r"Downloaded model URL:\s*(\S+)|Unable to download model\[([^\]\s]+)\]"
)


def gzserver_log_path(world_sdf_path: Path) -> Path:
    """Return the path gzserver's output is written to for *world_sdf_path*."""
    return Path(world_sdf_path).with_name(GZSERVER_LOG_NAME)


def _empty_fuel_folder(path: Path, name: str) -> Path:
    """Return an empty folder beside *path* for one Gazebo process's Fuel downloads.

    Raises:
        OSError: If a folder left there cannot be removed.
    """
    folder = Path(path).with_name(name)
    shutil.rmtree(folder, ignore_errors=True)
    # Gazebo's Fuel client downloads into the home folder unless the variable names a folder that exists.
    folder.mkdir()
    return folder


def remove_fuel_folders(world_sdf_path: Path) -> None:
    """Remove the Fuel cache folders of the Gazebo processes that ran on *world_sdf_path*."""
    for name in (GZSERVER_FUEL_FOLDER_NAME, GZCLIENT_FUEL_FOLDER_NAME):
        shutil.rmtree(Path(world_sdf_path).with_name(name), ignore_errors=True)


def model_downloads(log_path: Path) -> list[str]:
    """Return the URLs gzserver's log says Gazebo downloaded or could not download, each once.

    Args:
        log_path: The log of a gzserver started with ``--verbose``.

    Returns:
        The URLs in the log's order. Empty when the log names none or cannot
        be read.
    """
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found = _MODEL_DOWNLOAD_RE.findall(strip_color_codes(text))
    return list(dict.fromkeys(downloaded or failed for downloaded, failed in found))


def gazebo_master_port(env: Mapping[str, str]) -> int | None:
    """Return the master port ``gzserver`` binds under *env*.

    Args:
        env: Process environment; ``GAZEBO_MASTER_URI`` names the port.

    Returns:
        The URI's port, Gazebo's default port when the variable is unset,
        empty or has no port, or ``None`` when the port is not a number.
    """
    uri = env.get("GAZEBO_MASTER_URI", "").removeprefix("http://")
    if ":" not in uri:
        return GAZEBO_DEFAULT_MASTER_PORT
    try:
        return int(uri.rsplit(":", 1)[1])
    except ValueError:
        return None


def check_gazebo_master_port(env: Mapping[str, str]) -> None:
    """Raise when another process already listens on the Gazebo master port.

    Args:
        env: Environment ``gzserver`` starts with.

    Raises:
        GazeboMasterPortInUseError: If binding the master port fails
            because the address is in use.
    """
    port = gazebo_master_port(env)
    if port is None:
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        # The Gazebo master binds every IPv4 address with SO_REUSEADDR, so
        # this bind fails exactly when the master's would. A port left in
        # TIME_WAIT by the previous gzserver stays usable.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("", port))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                return
            raise GazeboMasterPortInUseError(
                f"gzserver cannot start: binding its master port {port} "
                f'(GAZEBO_MASTER_URI) failed with "{exc.strerror}". Another '
                "process is listening on that port, most often a gzserver left "
                "running by an earlier run that was killed. Stop that process "
                "and rerun."
            ) from exc


def _raise_if_gzserver_exited(proc: subprocess.Popen, log_path: Path) -> None:
    if proc.poll() is not None:
        tail = read_log_tail(log_path)
        raise RuntimeError(
            f"gzserver exited prematurely with code {proc.returncode}.\n"
            f"Log tail:\n{tail or '(empty)'}"
        )


# gazebo_ros's factory plugin creates this service in the same step as
# /spawn_entity, and a call to it only reads the world's model names.
_FACTORY_CALL: tuple[str, ...] = (
    "ros2",
    "service",
    "call",
    "/get_model_list",
    "gazebo_msgs/srv/GetModelList",
)
_FACTORY_CALL_REQUEST: bytes = b"making request"
_FACTORY_CALL_ANSWER: str = "response:"
_FACTORY_CALL_POLL_S: float = 0.5
# The call waits for its reply without limit, and the plugin's handler only reads the world's model names.
_FACTORY_REPLY_LIMIT_S: float = 10.0


def _start_factory_call() -> subprocess.Popen:
    """Start one call to gzserver's factory plugin, which waits until the plugin serves it.

    Returns:
        The call, whose combined output is a text pipe.

    Raises:
        FileNotFoundError: If ``ros2`` is not on ``PATH``.
    """
    env = os.environ.copy()
    # Unbuffered, so the request line is in the pipe while the call waits for its reply.
    env["PYTHONUNBUFFERED"] = "1"
    # The call stays in this session, because outside a CPU cgroup a new session is a new
    # scheduling group.
    return subprocess.Popen(
        run_command(_FACTORY_CALL),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )


def launch_gazebo_headless(
    world_sdf_path: Path,
    timeout_s: int = 30,
) -> subprocess.Popen:
    """Start ``gzserver`` as a background process with ROS plugins, its world paused.

    The function blocks until gzserver's factory plugin, which serves
    ``/spawn_entity``, answers a service call, or until *timeout_s*
    elapses. :func:`start_paused_world` then unpauses the world.
    gzserver's full console output goes to :data:`GZSERVER_LOG_NAME`
    beside the world file, so the world must sit in the scenario work
    directory for the log to be rotated per seed and copied into the
    replay bundle.

    Args:
        world_sdf_path: Path to the generated SDF world file.
        timeout_s: Maximum seconds to wait for Gazebo readiness.

    Returns:
        The :class:`subprocess.Popen` handle for the ``gzserver``
        process.

    Raises:
        FileNotFoundError: If *world_sdf_path* does not exist, or
            ``gzserver`` or ``ros2`` is not found.
        GazeboMasterPortInUseError: If another process already listens
            on the Gazebo master port.
        ClockPublisherPresentError: If another process already publishes
            a clock on this ROS domain.
        DdsProfileError: If the run's Fast DDS profile cannot be read.
        OSError: If gzserver's Fuel cache folder cannot be emptied.
        RuntimeError: If gzserver exits before becoming ready, or does
            not become ready within *timeout_s* seconds; the message
            ends with the tail of its log.
    """
    world_sdf_path = Path(world_sdf_path)
    if not world_sdf_path.is_file():
        raise FileNotFoundError(f"World SDF not found: {world_sdf_path}")

    # Without --verbose gzserver keeps its console quiet, and its own errors
    # reach only ~/.gazebo, which no bundle keeps.
    # Paused, the physics thread is the one thread besides the main thread
    # that still sleeps once per step, so it can be found before the world runs.
    cmd = [
        "gzserver",
        "--verbose",
        "-u",
        str(world_sdf_path),
        "-s",
        "libgazebo_ros_init.so",
        "-s",
        "libgazebo_ros_factory.so",
    ]

    env = os.environ.copy()
    # Inherit the process DISPLAY (a worker sets its own private one);
    # fall back to :99 for the single-run path that _ensure_xvfb serves.
    env.setdefault("DISPLAY", ":99")
    if RASTERIZER_THREADS_ENV in env:
        logger.info(
            "gzserver keeps %s=%s from the environment",
            RASTERIZER_THREADS_ENV,
            env[RASTERIZER_THREADS_ENV],
        )
    else:
        env[RASTERIZER_THREADS_ENV] = str(GZSERVER_RASTERIZER_THREADS)
    env[MODEL_DATABASE_ENV] = ""

    check_gazebo_master_port(env)
    check_no_clock_publisher(env)
    apply_gzserver_dds_profile_env(env)
    env[FUEL_FOLDER_ENV] = str(_empty_fuel_folder(world_sdf_path, GZSERVER_FUEL_FOLDER_NAME))

    log_path = gzserver_log_path(world_sdf_path)
    logger.info("Launching gzserver: %s (log: %s)", " ".join(cmd), log_path)

    proc = popen_session_leader(cmd, env=env, log_path=log_path, world_process=True)

    deadline = time.monotonic() + timeout_s
    service_ready = False
    call: subprocess.Popen | None = None
    requested_at: float | None = None
    call_failure: str | None = None
    try:
        while time.monotonic() < deadline:
            _raise_if_gzserver_exited(proc, log_path)
            if call is None:
                call = _start_factory_call()
                requested_at = None
            # A poll's timeout leaves the call running, since it waits for the service in its own node.
            try:
                output, _ = call.communicate(timeout=_FACTORY_CALL_POLL_S)
            except subprocess.TimeoutExpired as waiting:
                if requested_at is None and _FACTORY_CALL_REQUEST in (waiting.output or b""):
                    requested_at = time.monotonic()
                if (
                    requested_at is not None
                    and time.monotonic() - requested_at >= _FACTORY_REPLY_LIMIT_S
                ):
                    logger.warning(
                        "gzserver's factory plugin did not answer within %.0f s, retrying",
                        _FACTORY_REPLY_LIMIT_S,
                    )
                    stop_ros2_call(call)
                    call = None
                continue
            answered = call.returncode == 0 and _FACTORY_CALL_ANSWER in output
            if not answered:
                reason = last_output_line(output)
                call_failure = f"exited with {exit_status_text(call.returncode)}" + (
                    " and printed nothing" if reason is None else f' after printing "{reason}"'
                )
                logger.warning("The call to gzserver's factory plugin %s", call_failure)
            call = None
            if answered:
                # Another gzserver on this ROS domain can answer the call
                # while this one is exiting.
                _raise_if_gzserver_exited(proc, log_path)
                service_ready = True
                break
            time.sleep(1.0)
    except BaseException:
        if proc.poll() is None:
            logger.warning(
                "Interrupted during Gazebo readiness check, killing PID %d",
                proc.pid,
            )
            kill_gazebo(proc)
        else:
            release_exited_session_leader(proc)
        raise
    finally:
        if call is not None:
            stop_ros2_call(call)

    if not service_ready:
        kill_gazebo(proc)
        tail = read_log_tail(log_path)
        failed_call = (
            ""
            if call_failure is None
            else f" The last ros2 service call that requested it {call_failure}."
        )
        raise RuntimeError(
            f"Gazebo did not expose /spawn_entity within {timeout_s}s.{failed_call}\n"
            f"Log tail:\n{tail or '(empty)'}"
        )

    logger.info("gzserver ready (PID %d)", proc.pid)
    return proc


_UNPAUSE_SERVICE: str = "/unpause_physics"
_UNPAUSE_TRIES: int = 3
_UNPAUSE_CALL_TIMEOUT_S: float = 10.0


def _unpause_physics(proc: subprocess.Popen, log_path: Path) -> None:
    """Call gzserver's unpause service until one call is answered.

    Raises:
        RuntimeError: If gzserver exits, or answers none of the calls.
    """
    cmd = run_command(["ros2", "service", "call", _UNPAUSE_SERVICE, "std_srvs/srv/Empty"])
    last = "(no output)"
    for _ in range(_UNPAUSE_TRIES):
        _raise_if_gzserver_exited(proc, log_path)
        try:
            # The call waits without limit for a service it does not see.
            call = subprocess.run(
                cmd, capture_output=True, text=True, timeout=_UNPAUSE_CALL_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            last = f"no answer within {_UNPAUSE_CALL_TIMEOUT_S:g}s"
            continue
        if call.returncode == 0 and "response" in call.stdout:
            return
        last = _one_line(call.stderr or call.stdout) or f"exit code {call.returncode}"
    _raise_if_gzserver_exited(proc, log_path)
    tail = read_log_tail(log_path)
    raise RuntimeError(
        f"Gazebo did not answer {_UNPAUSE_SERVICE} in {_UNPAUSE_TRIES} calls, "
        f"so its world stays paused. Last call: {last}.\n"
        f"Log tail:\n{tail or '(empty)'}"
    )


def start_paused_world(proc: subprocess.Popen, log_path: Path) -> PhysicsThreadPriority:
    """Find the paused world's physics thread, then unpause the world.

    Args:
        proc: The handle :func:`launch_gazebo_headless` returned.
        log_path: gzserver's log, quoted when the world does not start.

    Returns:
        What was recorded about the physics thread. The thread's priority is not
        changed here.

    Raises:
        RuntimeError: If gzserver exits, or does not answer the unpause call.
    """
    pick = pick_physics_thread(proc.pid, PHYSICS_UPDATE_RATE_HZ)
    _unpause_physics(proc, log_path)
    # Recorded only: under a CPU quota a test on this share rejected the right thread and passed the second.
    pick = measure_running_share(proc.pid, pick)
    if pick.outcome == "no_thread":
        logger.warning(
            "gzserver's physics thread was not found (the thread that sleeps most "
            "slept %s times a second while paused, the second most %s), so the world keeps "
            "its priority over the run processes",
            pick.paused_sleeps_per_s,
            pick.next_sleeps_per_s,
        )
    return pick


GZCLIENT_MISSING_MESSAGE: str = (
    "gzclient binary not found. The Gazebo GUI needs the client package "
    "(apt install gazebo11); server-only images ship gzserver without it."
)


def launch_gzclient(world_sdf_path: Path) -> subprocess.Popen:
    """Start the Gazebo GUI client attached to the running ``gzserver``.

    The client inherits this process's environment, so ``DISPLAY`` and,
    when set, ``GAZEBO_MASTER_URI`` point it at the same X display and
    Gazebo master the server uses. Its online model database is turned off,
    like the server's, and it gets an empty Fuel cache folder of its own. Output
    is discarded: nothing drains a pipe over a long GUI session.

    Args:
        world_sdf_path: The world file the server runs, beside which the
            client's Fuel cache folder is made.

    Returns:
        The :class:`subprocess.Popen` handle for the ``gzclient``
        process.

    Raises:
        RuntimeError: If the ``gzclient`` binary is not on ``PATH``.
        OSError: If the client's Fuel cache folder cannot be emptied.
    """
    logger.info("Launching gzclient")
    env = os.environ.copy()
    env[MODEL_DATABASE_ENV] = ""
    env[FUEL_FOLDER_ENV] = str(_empty_fuel_folder(world_sdf_path, GZCLIENT_FUEL_FOLDER_NAME))
    try:
        proc = popen_session_leader(
            ["gzclient"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(GZCLIENT_MISSING_MESSAGE) from exc
    logger.info("gzclient running (PID %d)", proc.pid)
    return proc


def kill_gazebo(proc: subprocess.Popen) -> None:
    """Stop a ``gzserver`` process and the plugin children it forked.

    Sends ``SIGINT`` to ``gzserver``'s process group, waits up to 5
    seconds, then sends ``SIGKILL``. Group-scoped so it never touches a
    concurrent worker's ``gzserver``.

    Args:
        proc: The :class:`subprocess.Popen` handle returned by
            :func:`launch_gazebo_headless`.
    """
    # gzserver shuts down only on SIGINT: its own handler hooks nothing
    # else, and the rclcpp handler the gazebo_ros plugins install swallows
    # SIGTERM (it shuts down the ROS context and returns, leaving the
    # simulation loop running), so a SIGTERM step could only end in SIGKILL.
    interrupt_process_group(proc, name="gzserver", term_timeout=None)
    logger.info("Gazebo cleanup complete")
