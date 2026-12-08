# SPDX-License-Identifier: MIT
"""Static lint for BYOS robot configuration: backs ``simsentry doctor``.

Cross-checks the files a ``robot.model: custom`` project points at (the
robot URDF and the optional ``navigation.nav2_params`` YAML) for
integration problems that otherwise surface only mid-run: a drive plugin
publishing odometry off ``/odom``, a controller tuned past the
drivetrain's own plugin caps, a Nav2 config naming plugins a stock Nav2
install cannot load. A custom Isaac robot's USD (``robot.isaac_usd_path``)
is checked against the contract the Isaac path reads, in a ``pxr``
subprocess the Pro package runs. Otherwise static: no ROS.

Findings are advisory and never gate a run. Each check reports only
what is certain from the files and phrases everything else as
"check X". A false-positive lint erodes the trust the gates trade on.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Optional

import defusedxml.ElementTree as DET
import yaml
from defusedxml import DefusedXmlException
from pydantic import BaseModel, Field

from simsentry.adapters.gazebo import collision_extents, sdf_url_references, spawn_mesh_folders
from simsentry.adapters.nav2 import (
    Nav2ParamsNameError,
    check_nav2_node_names,
    launched_param,
)
from simsentry.collision_mesh import (
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    UrlReferenceError,
)
from simsentry.config import ProjectConfig
from simsentry.robot_outline import (
    Point,
    RobotOutline,
    derive_urdf_outline,
    merge_outline,
    shapes_in_scan_plane,
    unreadable_collision_meshes,
    urdf_caster_links,
    urdf_lidar_mount,
    urdf_url_references,
)
from simsentry.robot_profile import (
    GazeboAssetConfig,
    combine_mesh_refusals,
    ensure_plain_urdf,
    resolve_isaac_usd_ref,
    resolve_robot_profile,
)

logger = logging.getLogger(__name__)

USD_LINT_UNAVAILABLE_CHECK: str = "usd-lint-unavailable"

_DIFF_DRIVE_PLUGIN = "libgazebo_ros_diff_drive"
_WORLD_ODOMETRY_SOURCE = 1
_ENCODER_ODOMETRY_SOURCE = 0
_RAY_SENSOR_PLUGIN = "libgazebo_ros_ray_sensor"
_RAY_SENSOR_TYPES = ("ray", "gpu_ray")
_LASERSCAN_OUTPUT_TYPE = "sensor_msgs/LaserScan"

# gz sdf -p merges a fixed joint's child into its parent unless a
# <gazebo reference="<joint>"> block sets either key to one of these values.
_LUMPING_OFF_KEYS = ("preserveFixedJoint", "disableFixedJointLumping")
_LUMPING_OFF_VALUES = ("true", "yes", "1")
_STOCK_NAV2_PLUGIN_PREFIXES = ("nav2_", "dwb_")
_RADIUS_TOLERANCE_M = 1e-3

# Nav2 keys naming the robot's base frame, across AMCL, the costmaps, the
# controller and the collision monitor.
_NAV2_BASE_FRAME_KEYS = ("base_frame_id", "robot_base_frame")

_BAKE_WHEEL_VALUES = "wheel_diameter and wheel_separation"
_BAKE_WHEEL_FIX = (
    "You can also bake the USD yourself with simsentry isaac-usd build --wheel-joints, "
    "--wheel-radius and --wheel-separation, then set robot.isaac_usd_path."
)

# What each Jazzy Nav2 node does when its base frame has no transform, read at
# the node's source: only AMCL and the costmaps wait on it while Nav2 activates.
_NAV2_BASE_FRAME_EFFECTS = {
    "amcl": (
        "AMCL then never publishes map to odom, the global costmap never finishes "
        "activating, and Nav2 aborts its bringup. Under --parallel N above 1 the run's "
        "setup budget can run out first."
    ),
    "global_costmap": (
        "The costmap waits for that transform while it activates, and Nav2 aborts its "
        "bringup once the costmap's initial_transform_timeout has passed. The run sets "
        "that key to at least the sim time at Nav2's launch plus 20 s. Under --parallel N "
        "above 1 the run's setup budget can run out first."
    ),
    "local_costmap": (
        "The costmap waits for that transform while it activates, and Nav2 aborts its "
        "bringup once the costmap's initial_transform_timeout has passed. The run sets "
        "that key to at least the sim time at Nav2's launch plus 20 s. Under --parallel N "
        "above 1 the run's setup budget can run out first."
    ),
    "bt_navigator": "Nav2 starts, then aborts every goal as it arrives.",
    "behavior_server": (
        "Nav2 starts, and a recovery behavior such as spin or backup fails when it runs."
    ),
    "collision_monitor": (
        "Nav2 starts, and the collision monitor stops the robot on every cycle, because it "
        "cannot place a scan in that frame."
    ),
}

FindingLevel = Literal["error", "warning", "info"]


class DoctorFinding(BaseModel):
    """One lint finding.

    Attributes:
        check: Stable identifier of the check that fired
            (e.g. ``"nav2-foreign-plugin"``).
        level: ``"error"`` (the run cannot succeed as configured),
            ``"warning"`` (certain inconsistency between the files), or
            ``"info"`` (a fact surfaced for the user to verify).
        message: Human-readable, actionable description.
    """

    check: str
    level: FindingLevel
    message: str

    model_config = {"extra": "forbid"}


class DoctorReport(BaseModel):
    """Result of a full lint pass over the project configuration.

    Attributes:
        findings: All findings, in analysis order (URDF first, then
            Nav2 params).
        urdf_path: The custom-robot URDF that was analyzed, or ``None``
            when the robot is not ``custom``.
        nav2_params_path: The Nav2 params file that was analyzed, or
            ``None`` when ``navigation.nav2_params`` is unset.
        usd_path: The custom robot's Isaac USD reference that was
            checked, or ``None`` when ``robot.isaac_usd_path`` is unset.
    """

    findings: list[DoctorFinding] = Field(default_factory=list)
    urdf_path: Optional[Path] = None
    nav2_params_path: Optional[Path] = None
    usd_path: Optional[str] = None

    model_config = {"extra": "forbid"}

    def count_level(self, level: FindingLevel) -> int:
        """Return the number of findings at *level*."""
        return sum(1 for f in self.findings if f.level == level)


class UsdContractReport(BaseModel):
    """What the USD contract check read from a custom Isaac robot's asset.

    Attributes:
        usd_ref: The resolved ``robot.isaac_usd_path`` value that was checked.
        findings: One finding per check, in check order.
        outline: The outline measured from the asset, or ``None`` when
            the asset could not be measured.
    """

    usd_ref: str
    findings: list[DoctorFinding] = Field(default_factory=list)
    outline: Optional[RobotOutline] = None

    model_config = {"extra": "forbid"}

    def count_level(self, level: FindingLevel) -> int:
        """Return the number of findings at *level*."""
        return sum(1 for f in self.findings if f.level == level)


class Nav2FrameReport(BaseModel):
    """What the Nav2 base frame check read from a project's params file.

    Attributes:
        params_path: The ``navigation.nav2_params`` file that was read.
        findings: One finding per key naming a base frame, in file order.
    """

    params_path: Path
    findings: list[DoctorFinding] = Field(default_factory=list)

    model_config = {"extra": "forbid"}

    def count_level(self, level: FindingLevel) -> int:
        """Return the number of findings at *level*."""
        return sum(1 for f in self.findings if f.level == level)


def _get_isaac_usd_contract_inspector():
    """Return the Pro USD contract inspector, or ``None`` when Pro is absent.

    Returns:
        The ``inspect_usd_contract`` callable, or ``None`` if
        ``simsentry-pro`` is not installed.
    """
    try:
        from simsentry_pro.byos.usd_outline import inspect_usd_contract
    except ModuleNotFoundError:
        return None
    return inspect_usd_contract


def inspect_usd_contract(config: ProjectConfig) -> Optional[UsdContractReport]:
    """Check a custom Isaac robot's USD against the contract the Isaac path reads.

    The asset is opened in a ``pxr`` subprocess and never in this
    process. Findings are advisory and never gate a run.

    Args:
        config: Loaded project configuration.

    Returns:
        The report, or ``None`` when the config names no Isaac USD
        (``robot.model`` is not ``custom`` or ``robot.isaac_usd_path`` is
        unset). Without ``simsentry-pro`` the report holds one info
        finding saying the check did not run.
    """
    robot_cfg = config.robot
    if robot_cfg.model != "custom" or robot_cfg.isaac_usd_path is None:
        return None
    usd_ref = resolve_isaac_usd_ref(robot_cfg.isaac_usd_path, config._config_dir)
    return inspect_usd_contract_at(
        usd_ref,
        robot_cfg.base_frame,
        exclude_links=list(robot_cfg.contact_exclude_links),
    )


def inspect_usd_contract_at(
    usd_ref: str,
    base_frame: str,
    *,
    exclude_links: list[str],
) -> UsdContractReport:
    """Check one USD asset against the contract the Isaac path reads.

    Args:
        usd_ref: The asset reference, a resolved ``robot.isaac_usd_path``.
        base_frame: The chassis prim's leaf name (``robot.base_frame``).
        exclude_links: ``robot.contact_exclude_links``.

    Returns:
        The report. Without ``simsentry-pro`` it holds one info finding
        saying the check did not run.
    """
    inspector = _get_isaac_usd_contract_inspector()
    if inspector is None:
        return UsdContractReport(
            usd_ref=usd_ref,
            findings=[
                DoctorFinding(
                    check=USD_LINT_UNAVAILABLE_CHECK,
                    level="info",
                    message=(
                        "The USD contract check ships in simsentry-pro, which is not "
                        "installed, so the asset was not read."
                    ),
                )
            ],
        )
    return inspector(usd_ref, base_frame, exclude_links=exclude_links)


class DiffDriveFacts(BaseModel):
    """Values read from a ``libgazebo_ros_diff_drive`` plugin block.

    Every field is ``None`` when the corresponding element is absent.
    Checks never substitute the plugin's own runtime defaults.
    """

    namespace: Optional[str] = None
    remappings: list[str] = Field(default_factory=list)
    left_joints: list[str] = Field(default_factory=list)
    right_joints: list[str] = Field(default_factory=list)
    wheel_diameter_m: Optional[float] = None
    wheel_separation_m: Optional[float] = None
    max_wheel_acceleration: Optional[float] = None
    max_wheel_torque: Optional[float] = None
    publish_odom: Optional[bool] = None
    publish_odom_tf: Optional[bool] = None
    command_topic: Optional[str] = None
    odometry_topic: Optional[str] = None
    robot_base_frame: Optional[str] = None
    odometry_source: Optional[str] = None

    model_config = {"extra": "forbid"}

    @property
    def publishes_world_odometry(self) -> bool:
        """Whether ``/odom`` is the robot's world pose rather than wheel odometry.

        The plugin publishes the model's world pose for ``odometry_source``
        1, which it also reads when the element is absent. Any other value
        is not a world pose.
        """
        if self.odometry_source is None:
            return True
        try:
            return int(self.odometry_source) == _WORLD_ODOMETRY_SOURCE
        except ValueError:
            return False

    @property
    def linear_accel_cap_mps2(self) -> Optional[float]:
        """Linear acceleration cap the plugin sets, in m/s^2.

        Returns:
            ``max_wheel_acceleration``, which the plugin applies to each
            wheel's rim speed, or ``None`` unless it is above 0 (0 means no
            limit).
        """
        if self.max_wheel_acceleration is None or self.max_wheel_acceleration <= 0.0:
            return None
        return self.max_wheel_acceleration


class RaySensorFacts(BaseModel):
    """Values read from a ``ray``/``gpu_ray`` sensor block."""

    sensor_name: str
    has_ros_plugin: bool = False
    remappings: list[str] = Field(default_factory=list)
    output_type: Optional[str] = None
    min_range_m: Optional[float] = None

    model_config = {"extra": "forbid"}

    def lands_on_scan(self) -> bool:
        """Return ``True`` when the plugin remaps ``~/out`` to ``scan``."""
        for remap in self.remappings:
            left, sep, right = remap.partition(":=")
            if sep and left.strip() == "~/out" and right.strip().lstrip("/") == "scan":
                return True
        return False


class JointFacts(BaseModel):
    """The frame a URDF joint defines, and the axis it rotates about.

    ``axis_xyz`` is expressed in the joint's own frame, as URDF defines it,
    so placing it in the robot's base frame means composing every
    ``origin`` rotation from the root down to this joint. A joint that
    declares no ``<axis>`` rotates about URDF's default ``(1, 0, 0)``.
    """

    name: str
    joint_type: Optional[str] = None
    parent: Optional[str] = None
    child: Optional[str] = None
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)

    model_config = {"extra": "forbid"}


class UrdfFacts(BaseModel):
    """Everything the lint checks read from the robot URDF."""

    link_names: list[str] = Field(default_factory=list)
    links_without_inertial: list[str] = Field(default_factory=list)
    joint_names: list[str] = Field(default_factory=list)
    joints: list[JointFacts] = Field(default_factory=list)
    unmerged_fixed_joints: list[str] = Field(default_factory=list)
    diff_drive: Optional[DiffDriveFacts] = None
    ray_sensors: list[RaySensorFacts] = Field(default_factory=list)

    model_config = {"extra": "forbid"}


def _text(elem: Optional[ET.Element], tag: str) -> Optional[str]:
    """Return the stripped text of *elem*'s first *tag* child, or ``None``."""
    if elem is None:
        return None
    child = elem.find(tag)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def _text_float(elem: Optional[ET.Element], tag: str) -> Optional[float]:
    """Return the float value of *elem*'s first *tag* child, or ``None``."""
    raw = _text(elem, tag)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _text_bool(elem: Optional[ET.Element], tag: str) -> Optional[bool]:
    """Return the boolean value of *elem*'s first *tag* child, or ``None``."""
    raw = _text(elem, tag)
    if raw is None:
        return None
    lowered = raw.lower()
    if lowered in ("true", "1"):
        return True
    if lowered in ("false", "0"):
        return False
    return None


def _ros_remappings(ros: Optional[ET.Element]) -> list[str]:
    """Return all remap strings in a plugin ``<ros>`` block.

    Args:
        ros: The plugin's ``<ros>`` element, or ``None``.

    Returns:
        The text of every ``<remapping>`` and ``<argument>`` child.
        gazebo_ros applies ``from:=to`` remaps under either spelling.
    """
    if ros is None:
        return []
    return [r.text.strip() for tag in ("remapping", "argument") for r in ros.findall(tag) if r.text]


def _parse_diff_drive(plugin: ET.Element) -> DiffDriveFacts:
    """Extract :class:`DiffDriveFacts` from a diff-drive ``<plugin>`` element."""
    ros = plugin.find("ros")
    remappings = _ros_remappings(ros)
    return DiffDriveFacts(
        namespace=_text(ros, "namespace"),
        remappings=remappings,
        left_joints=[j.text.strip() for j in plugin.findall("left_joint") if j.text],
        right_joints=[j.text.strip() for j in plugin.findall("right_joint") if j.text],
        wheel_diameter_m=_text_float(plugin, "wheel_diameter"),
        wheel_separation_m=_text_float(plugin, "wheel_separation"),
        max_wheel_acceleration=_text_float(plugin, "max_wheel_acceleration"),
        max_wheel_torque=_text_float(plugin, "max_wheel_torque"),
        publish_odom=_text_bool(plugin, "publish_odom"),
        publish_odom_tf=_text_bool(plugin, "publish_odom_tf"),
        command_topic=_text(plugin, "command_topic"),
        odometry_topic=_text(plugin, "odometry_topic"),
        robot_base_frame=_text(plugin, "robot_base_frame"),
        odometry_source=_text(plugin, "odometry_source"),
    )


def _parse_ray_sensor(sensor: ET.Element) -> RaySensorFacts:
    """Extract :class:`RaySensorFacts` from a ``<sensor type="ray">`` element."""
    min_range = _text_float(sensor.find("ray/range"), "min")
    plugin = next(
        (p for p in sensor.findall("plugin") if _RAY_SENSOR_PLUGIN in p.get("filename", "")),
        None,
    )
    remappings: list[str] = []
    output_type: Optional[str] = None
    if plugin is not None:
        remappings = _ros_remappings(plugin.find("ros"))
        output_type = _text(plugin, "output_type")
    return RaySensorFacts(
        sensor_name=sensor.get("name", "unnamed"),
        has_ros_plugin=plugin is not None,
        remappings=remappings,
        output_type=output_type,
        min_range_m=min_range,
    )


def _parse_vec3(elem: Optional[ET.Element], attr: str) -> Optional[tuple[float, float, float]]:
    """Return a three-float attribute of *elem*, or ``None`` when unusable."""
    if elem is None:
        return None
    raw = elem.get(attr)
    if raw is None:
        return None
    parts = raw.split()
    if len(parts) != 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return None


def _parse_joint(joint: ET.Element) -> Optional[JointFacts]:
    """Return the frame and axis *joint* defines, or ``None`` when unnamed."""
    name = joint.get("name")
    if not name:
        return None
    origin = joint.find("origin")
    parent = joint.find("parent")
    child = joint.find("child")
    return JointFacts(
        name=name,
        joint_type=joint.get("type"),
        parent=parent.get("link") if parent is not None else None,
        child=child.get("link") if child is not None else None,
        origin_xyz=_parse_vec3(origin, "xyz") or (0.0, 0.0, 0.0),
        origin_rpy=_parse_vec3(origin, "rpy") or (0.0, 0.0, 0.0),
        axis_xyz=_parse_vec3(joint.find("axis"), "xyz") or (1.0, 0.0, 0.0),
    )


def parse_urdf_facts(urdf_path: Path) -> UrdfFacts:
    """Parse a plain URDF into the facts the lint checks consume.

    Args:
        urdf_path: Path to a plain (non-xacro) URDF file.

    Returns:
        The extracted :class:`UrdfFacts`.

    Raises:
        ValueError: If the file is not parseable XML or its root
            element is not ``<robot>``.
    """
    # The URDF is operator-supplied; DTDs (entity expansion) are
    # forbidden outright, mirroring the robot-SDF parse in the adapter.
    try:
        tree = DET.parse(urdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise ValueError(f"could not parse URDF as XML: {exc}") from exc

    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"root element is <{root.tag}>, expected <robot>")

    diff_drive: Optional[DiffDriveFacts] = None
    ray_sensors: list[RaySensorFacts] = []
    unmerged_fixed_joints: list[str] = []
    for gazebo in root.findall("gazebo"):
        for plugin in gazebo.findall("plugin"):
            if _DIFF_DRIVE_PLUGIN in plugin.get("filename", "") and diff_drive is None:
                diff_drive = _parse_diff_drive(plugin)
        for sensor in gazebo.findall("sensor"):
            if sensor.get("type") in _RAY_SENSOR_TYPES:
                ray_sensors.append(_parse_ray_sensor(sensor))
        reference = gazebo.get("reference")
        if reference is not None and any(
            (_text(gazebo, key) or "").lower() in _LUMPING_OFF_VALUES for key in _LUMPING_OFF_KEYS
        ):
            unmerged_fixed_joints.append(reference)

    return UrdfFacts(
        link_names=[name for link in root.findall("link") if (name := link.get("name"))],
        links_without_inertial=[
            name
            for link in root.findall("link")
            if (name := link.get("name")) and link.find("inertial") is None
        ],
        joint_names=[name for joint in root.findall("joint") if (name := joint.get("name"))],
        joints=[facts for joint in root.findall("joint") if (facts := _parse_joint(joint))],
        unmerged_fixed_joints=unmerged_fixed_joints,
        diff_drive=diff_drive,
        ray_sensors=ray_sensors,
    )


def parse_sdf_diff_drive(sdf_path: Path) -> Optional[DiffDriveFacts]:
    """Read the diff-drive plugin a robot SDF's model runs.

    Args:
        sdf_path: Path to the robot SDF Gazebo spawns.

    Returns:
        The plugin's :class:`DiffDriveFacts`, or ``None`` when the model
        has no ``libgazebo_ros_diff_drive`` plugin.

    Raises:
        ValueError: If the file is not parseable XML or holds no ``<model>``.
    """
    try:
        tree = DET.parse(sdf_path, forbid_dtd=True)
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        raise ValueError(f"could not parse SDF as XML: {exc}") from exc
    root = tree.getroot()
    model = root if root.tag == "model" else root.find("model")
    if model is None:
        raise ValueError("no <model> element in the SDF")
    for plugin in model.findall("plugin"):
        if _DIFF_DRIVE_PLUGIN in plugin.get("filename", ""):
            return _parse_diff_drive(plugin)
    return None


Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

# How far a drive axis may tilt from the travel-perpendicular direction before
# it is not a rolling wheel axis. cos(30 deg): a wheel canted further than that
# does not roll the robot along its own x.
_DRIVE_AXIS_ALIGNMENT_MIN: float = 0.866
# Lateral separation below which left and right cannot be told apart, so the
# swap check stays silent rather than guessing.
_DRIVE_SIDE_MIN_SEPARATION_M: float = 0.02


def _rpy_matrix(rpy: Vec3) -> Mat3:
    """Return the URDF rotation matrix for *rpy*, applied as Rz @ Ry @ Rx."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _mat_mul(a: Mat3, b: Mat3) -> Mat3:
    """Return the matrix product ``a @ b``."""
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )


def _mat_vec(a: Mat3, v: Vec3) -> Vec3:
    """Return the matrix-vector product ``a @ v``."""
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))  # type: ignore[return-value]


def _joint_frame_in_base(name: str, facts: UrdfFacts) -> Optional[tuple[Mat3, Vec3]]:
    """Return a joint's rotation and origin in the robot's base frame.

    Walks parent links up to the root, so a wheel mounted through a rotated
    intermediate link is placed correctly rather than read in its own frame.

    Args:
        name: The joint's name.
        facts: The parsed URDF facts.

    Returns:
        ``(rotation, origin)`` in the root link's frame, or ``None`` when the
        joint is unknown or its parent chain does not terminate (a cycle).
    """
    by_name = {joint.name: joint for joint in facts.joints}
    by_child = {joint.child: joint for joint in facts.joints if joint.child}
    joint = by_name.get(name)
    if joint is None:
        return None
    chain = [joint]
    seen = {joint.name}
    link = joint.parent
    while link is not None and (parent_joint := by_child.get(link)) is not None:
        if parent_joint.name in seen:
            return None
        chain.append(parent_joint)
        seen.add(parent_joint.name)
        link = parent_joint.parent
    rotation: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    origin: Vec3 = (0.0, 0.0, 0.0)
    for link_joint in reversed(chain):
        offset = _mat_vec(rotation, link_joint.origin_xyz)
        origin = (origin[0] + offset[0], origin[1] + offset[1], origin[2] + offset[2])
        rotation = _mat_mul(rotation, _rpy_matrix(link_joint.origin_rpy))
    return rotation, origin


def _drive_axis_in_base(name: str, facts: UrdfFacts) -> Optional[tuple[Vec3, Vec3]]:
    """Return a drive joint's unit axis and origin in the base frame."""
    joint = next((j for j in facts.joints if j.name == name), None)
    if joint is None:
        return None
    frame = _joint_frame_in_base(name, facts)
    if frame is None:
        return None
    rotation, origin = frame
    axis = _mat_vec(rotation, joint.axis_xyz)
    norm = math.sqrt(sum(component * component for component in axis))
    if norm == 0.0:
        return None
    return ((axis[0] / norm, axis[1] / norm, axis[2] / norm), origin)


def _check_drive_axes(facts: UrdfFacts) -> list[DoctorFinding]:
    """Check the drive wheels rotate the way the diff-drive plugin commands them.

    The plugin sends one sign of wheel speed to both sides, and ROS places
    ``+x`` forward with ``+y`` to the robot's left, so a positive command turns
    a wheel about ``+y`` and drives the robot forward. Three ways a URDF
    breaks that are visible in the geometry alone: axes that oppose each other,
    so the robot spins where it should drive; axes that both point right, so
    the robot drives backwards away from every goal while its odometry agrees;
    and left and right named the wrong way round, so every correction steers
    the wrong way.

    Args:
        facts: The parsed URDF facts.

    Returns:
        Findings for the drive geometry, empty when it is consistent or when
        the URDF declares no drive joints to read.
    """
    dd = facts.diff_drive
    if dd is None:
        return []
    findings: list[DoctorFinding] = []
    sides: dict[str, list[tuple[str, Vec3, Vec3]]] = {"left": [], "right": []}
    for side, names in (("left", dd.left_joints), ("right", dd.right_joints)):
        for name in names:
            measured = _drive_axis_in_base(name, facts)
            if measured is not None:
                sides[side].append((name, measured[0], measured[1]))

    measured_all = sides["left"] + sides["right"]
    if not measured_all:
        return []

    canted = [
        (name, axis) for name, axis, _ in measured_all if abs(axis[1]) < _DRIVE_AXIS_ALIGNMENT_MIN
    ]
    if canted:
        findings.append(
            DoctorFinding(
                check="diff-drive-axis-cant",
                level="error",
                message=(
                    "Drive joint(s) "
                    + ", ".join(
                        f"'{name}' axis ({axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f})"
                        for name, axis in canted
                    )
                    + " do not rotate about the robot's y axis in the base frame, so a "
                    "wheel command does not roll the robot along x. Set the joint "
                    "<axis> to the wheel's rolling axis."
                ),
            )
        )

    aligned = [
        (name, axis, origin) for name, axis, origin in measured_all if (name, axis) not in canted
    ]
    if len(aligned) >= 2:
        first = aligned[0][1]
        opposed = [name for name, axis, _ in aligned if axis[1] * first[1] < 0.0]
        if opposed:
            findings.append(
                DoctorFinding(
                    check="diff-drive-axis-opposed",
                    level="error",
                    message=(
                        f"Drive joint(s) {sorted(opposed)} rotate about the opposite y "
                        "direction from the others in the base frame. The plugin sends "
                        "both sides one sign of wheel speed, so the robot turns in place "
                        "instead of driving forward. Point every drive joint's <axis> the "
                        "same way."
                    ),
                )
            )
        elif first[1] < 0.0:
            findings.append(
                DoctorFinding(
                    check="diff-drive-axis-inverted",
                    level="error",
                    message=(
                        "Every drive joint rotates about -y in the base frame, so a "
                        "forward command drives the robot backwards and its odometry "
                        "integrates the same inverted sign: the run reads as a "
                        "dead-straight drive away from the goal. Flip the drive joints' "
                        "<axis> to +y, or swap the wheel links' parent frames."
                    ),
                )
            )

    left_ys = [origin[1] for _, _, origin in sides["left"]]
    right_ys = [origin[1] for _, _, origin in sides["right"]]
    if left_ys and right_ys:
        left_mean = sum(left_ys) / len(left_ys)
        right_mean = sum(right_ys) / len(right_ys)
        separation = left_mean - right_mean
        if separation < -_DRIVE_SIDE_MIN_SEPARATION_M:
            findings.append(
                DoctorFinding(
                    check="diff-drive-side-swapped",
                    level="error",
                    message=(
                        f"The plugin's left_joint sits at y={left_mean:.3f} m and its "
                        f"right_joint at y={right_mean:.3f} m, so the two are named the "
                        "wrong way round for a robot whose +y is its left. Every angular "
                        "command will steer the opposite way. Swap <left_joint> and "
                        "<right_joint>."
                    ),
                )
            )
    return findings


def _check_frame_links(facts: UrdfFacts) -> list[DoctorFinding]:
    """Warn when the stock-Nav2 frame links are missing from the URDF."""
    stock_frame_usage = {
        "base_link": "stock Nav2 costmaps and bt_navigator use robot_base_frame: base_link",
        "base_footprint": "stock Nav2 AMCL uses base_frame_id: base_footprint",
    }
    findings = []
    for name, usage in stock_frame_usage.items():
        if name not in facts.link_names:
            findings.append(
                DoctorFinding(
                    check="urdf-frame-links",
                    level="warning",
                    message=(
                        f"The URDF defines no '{name}' link, and {usage}. "
                        "robot_state_publisher only publishes frames for URDF links, "
                        "so TF lookups on the missing frame fail. Provide a "
                        "navigation.nav2_params file whose frame keys name links "
                        "that exist in this URDF."
                    ),
                )
            )
    return findings


def _check_exclude_links(facts: UrdfFacts, exclude_links: list[str]) -> list[DoctorFinding]:
    """Warn when the URDF to SDF conversion merges an excluded link into its parent."""
    merged = {
        joint.child: joint
        for joint in facts.joints
        if joint.joint_type == "fixed"
        and joint.child is not None
        and joint.parent is not None
        and joint.name not in facts.unmerged_fixed_joints
    }
    hits = [(name, merged[name]) for name in exclude_links if name in merged]
    if not hits:
        return []
    pairs = ", ".join(f"{name} (joint {joint.name}, into {joint.parent})" for name, joint in hits)
    parents = sorted({joint.parent for _, joint in hits if joint.parent is not None})
    return [
        DoctorFinding(
            check="urdf-exclude-links",
            level="warning",
            message=(
                f"robot.contact_exclude_links names {pairs}. gz sdf -p merges a fixed "
                "joint's child into its parent, so the link name is not in the SDF and "
                "the exclusion skips nothing. The child's contacts count on the parent's "
                "contact sensor. Keep the link under its own name by adding "
                "<preserveFixedJoint>true</preserveFixedJoint> to a "
                '<gazebo reference="<joint name>"> block. Excluding '
                f"{', '.join(parents)} instead also stops the parent's own contacts "
                "from counting."
            ),
        )
    ]


def _check_exclude_links_isaac_bake(
    urdf_path: Path, facts: UrdfFacts, exclude_links: list[str], chassis_link: str
) -> list[DoctorFinding]:
    """Warn when the Isaac bake folds an excluded link into its parent.

    The URDF importer folds a link on a fixed joint that has no ``<inertial>``
    into its parent, unless the bake gives it one: the chassis, the lidar link
    and each caster.
    """
    fixed_parents = {
        joint.child: joint.parent
        for joint in facts.joints
        if joint.joint_type == "fixed" and joint.child is not None and joint.parent is not None
    }
    candidates = [
        name
        for name in exclude_links
        if name in fixed_parents and name in facts.links_without_inertial
    ]
    if not candidates:
        return []
    kept = {chassis_link}
    mount = urdf_lidar_mount(urdf_path)
    if mount is not None:
        kept.add(mount.link)
    dd = facts.diff_drive
    if dd is not None and len(dd.left_joints) == 1 and len(dd.right_joints) == 1:
        children = {joint.child for joint in facts.joints}
        roots = [name for name in facts.link_names if name not in children]
        try:
            search = urdf_caster_links(
                urdf_path,
                (dd.left_joints[0], dd.right_joints[0]),
                exclude_links=(*roots[:1], chassis_link),
            )
        except ValueError:
            search = None
        if search is not None:
            kept.update(search.links)
    folded = [name for name in candidates if name not in kept]
    if not folded:
        return []
    pairs = ", ".join(f"{name} (into {fixed_parents[name]})" for name in folded)
    return [
        DoctorFinding(
            check="urdf-exclude-links",
            level="warning",
            message=(
                f"robot.contact_exclude_links names {pairs}. On Isaac the run bakes "
                "robot.urdf_path into a USD, and the URDF importer folds a link on a fixed "
                "joint that has no <inertial> into its parent. The link then has no rigid body "
                "of its own, so the exclusion skips nothing and its contacts count on the "
                "parent. Give the link an <inertial> to keep it."
            ),
        )
    ]


def _check_map_yaml_filename(params: dict) -> list[DoctorFinding]:
    """Flag a Humble params file in which no block reaching map_server holds ``yaml_filename``."""
    unset = object()
    if launched_param(params, "/map_server", "yaml_filename", unset) is not unset:
        return []
    return [
        DoctorFinding(
            check="nav2-map-yaml",
            level="error",
            message=(
                "No block for map_server sets yaml_filename. On Humble, nav2_bringup writes "
                "the run's map only into a yaml_filename key the file already contains, so "
                "map_server starts with no map and Nav2 aborts its bringup. Add yaml_filename "
                "with any value to map_server's ros__parameters. The run replaces the value "
                "with the seed's map."
            ),
        )
    ]


def _check_diff_drive(facts: UrdfFacts, *, isaac_bake: bool = False) -> list[DoctorFinding]:
    """Lint the diff-drive plugin block against what the run reads from it.

    Args:
        facts: The URDF's facts.
        isaac_bake: Whether the run bakes this URDF into an Isaac USD, which
            reads the wheel values from the block and none of the Gazebo
            plugin's topic and TF settings.
    """
    if facts.diff_drive is None:
        if isaac_bake:
            return [
                DoctorFinding(
                    check="diff-drive-missing",
                    level="error",
                    message=(
                        "No libgazebo_ros_diff_drive plugin found in the URDF. On Isaac the "
                        "run bakes robot.urdf_path into a USD and reads the drive wheels' "
                        f"joints, {_BAKE_WHEEL_VALUES} from that block, so it refuses the "
                        f"robot. Add the block with those values. {_BAKE_WHEEL_FIX}"
                    ),
                )
            ]
        return [
            DoctorFinding(
                check="diff-drive-missing",
                level="warning",
                message=(
                    "No libgazebo_ros_diff_drive plugin found in the URDF. "
                    "SimSentry launches no controller stack of its own: check "
                    "that the URDF carries a Gazebo plugin that subscribes to "
                    "/cmd_vel and publishes /odom plus the odom->base TF. A "
                    "ros2_control setup needs a controller manager SimSentry "
                    "does not provide; select a classic Gazebo drive plugin "
                    "variant instead."
                ),
            )
        ]

    dd = facts.diff_drive
    findings: list[DoctorFinding] = []
    if isaac_bake:
        findings.extend(_check_bake_wheel_values(dd))
        findings.extend(_check_diff_drive_joints(facts, dd, isaac_bake=True))
        findings.extend(_check_diff_drive_accel_cap(dd))
        return findings

    if dd.namespace not in (None, "", "/"):
        ns = dd.namespace.rstrip("/")
        findings.append(
            DoctorFinding(
                check="diff-drive-namespace",
                level="warning",
                message=(
                    f"The diff-drive plugin sets ROS namespace '{dd.namespace}': "
                    f"odometry will publish on '{ns}/odom', not '/odom', where "
                    "Nav2 and the metrics collector read it. Drop the <namespace> "
                    "element (vendor setups often pair it with an EKF relay "
                    "SimSentry does not run)."
                ),
            )
        )

    for remap in dd.remappings:
        left, sep, right = remap.partition(":=")
        if not sep:
            continue
        left_topic = left.strip().lstrip("/")
        right_topic = right.strip().lstrip("/")
        if left_topic in ("cmd_vel", "odom") and right_topic != left_topic:
            findings.append(
                DoctorFinding(
                    check="diff-drive-remapping",
                    level="warning",
                    message=(
                        f"The diff-drive plugin remaps '{remap}': the plugin will "
                        f"use '{right.strip()}' instead of '/{left_topic}'. SimSentry "
                        "publishes '/cmd_vel' and reads '/odom'; remove the remap or "
                        "point it back at the standard topic."
                    ),
                )
            )

    for tag, value, expected in (
        ("command_topic", dd.command_topic, "cmd_vel"),
        ("odometry_topic", dd.odometry_topic, "odom"),
    ):
        if value is not None and value.lstrip("/") != expected:
            findings.append(
                DoctorFinding(
                    check="diff-drive-topics",
                    level="warning",
                    message=(
                        f"The diff-drive plugin sets {tag}: '{value}', SimSentry "
                        f"expects '/{expected}'. Remove the element or set it back "
                        "to the default."
                    ),
                )
            )

    if dd.publish_odom is False:
        findings.append(
            DoctorFinding(
                check="diff-drive-publish-odom",
                level="warning",
                message=(
                    "The diff-drive plugin sets publish_odom: false, no /odom "
                    "is published, which Nav2 and the metrics collector both need. "
                    "Set it to true."
                ),
            )
        )

    if dd.publish_odom_tf is False:
        findings.append(
            DoctorFinding(
                check="diff-drive-odom-tf",
                level="warning",
                message=(
                    "The diff-drive plugin sets publish_odom_tf: false, SimSentry "
                    "launches no robot_localization or other TF source, so the "
                    "odom->base transform Nav2's costmaps require will be missing. "
                    "Set it to true (vendor setups often pair false with an EKF "
                    "SimSentry does not run)."
                ),
            )
        )

    findings.extend(_check_diff_drive_joints(facts, dd))

    if dd.robot_base_frame is not None and dd.robot_base_frame not in facts.link_names:
        findings.append(
            DoctorFinding(
                check="diff-drive-base-frame",
                level="warning",
                message=(
                    f"The diff-drive plugin's robot_base_frame '{dd.robot_base_frame}' "
                    "is not a link in the URDF: the odom->base TF will target a "
                    "frame robot_state_publisher never publishes."
                ),
            )
        )

    findings.extend(_check_diff_drive_accel_cap(dd))
    return findings


def _check_diff_drive_joints(
    facts: UrdfFacts, dd: DiffDriveFacts, *, isaac_bake: bool = False
) -> list[DoctorFinding]:
    """Flag a wheel joint the diff-drive plugin names that the URDF does not define.

    Args:
        facts: The URDF's facts.
        dd: The URDF's diff-drive block.
        isaac_bake: Whether the run bakes this URDF into an Isaac USD. The
            bake refuses a robot whose block names such a joint.
    """
    missing_joints = [j for j in (*dd.left_joints, *dd.right_joints) if j not in facts.joint_names]
    if not missing_joints:
        return []
    if isaac_bake:
        return [
            DoctorFinding(
                check="diff-drive-joints",
                level="error",
                message=(
                    f"The diff-drive plugin names wheel joint(s) the URDF does not "
                    f"define: {sorted(missing_joints)}. On Isaac the run bakes "
                    "robot.urdf_path into a USD with the wheel joints the block names, "
                    "so it refuses the robot. Check the <left_joint>/<right_joint> "
                    "values against the URDF's joint names."
                ),
            )
        ]
    return [
        DoctorFinding(
            check="diff-drive-joints",
            level="warning",
            message=(
                f"The diff-drive plugin names wheel joint(s) the URDF does not "
                f"define: {sorted(missing_joints)}. The plugin cannot drive "
                "missing joints: check the <left_joint>/<right_joint> values "
                "against the URDF's joint names."
            ),
        )
    ]


def _check_diff_drive_accel_cap(dd: DiffDriveFacts) -> list[DoctorFinding]:
    """Report the rim acceleration limit the diff-drive plugin sets."""
    cap = dd.linear_accel_cap_mps2
    if cap is None:
        return []
    torque_part = (
        f" and its torque to {dd.max_wheel_torque:g} Nm (max_wheel_torque)"
        if dd.max_wheel_torque is not None
        else ""
    )
    return [
        DoctorFinding(
            check="diff-drive-accel-cap",
            level="info",
            message=(
                f"The diff-drive plugin limits each wheel's rim acceleration to "
                f"{cap:g} m/s^2 (max_wheel_acceleration){torque_part}. Check that "
                "your Nav2 controller's acceleration limits stay at or below that acceleration."
            ),
        )
    ]


def _check_bake_wheel_values(dd: DiffDriveFacts) -> list[DoctorFinding]:
    """Name the wheel values the Isaac bake needs that the diff-drive block leaves unset."""
    missing = []
    if len(dd.left_joints) != 1 or len(dd.right_joints) != 1:
        missing.append(
            f"one joint per side (it names {len(dd.left_joints)} left and "
            f"{len(dd.right_joints)} right)"
        )
    if dd.wheel_diameter_m is None or dd.wheel_diameter_m <= 0.0:
        missing.append("a wheel_diameter above 0")
    if dd.wheel_separation_m is None or dd.wheel_separation_m <= 0.0:
        missing.append("a wheel_separation above 0")
    if not missing:
        return []
    lacks = f"{', '.join(missing[:-1])} and {missing[-1]}" if len(missing) > 1 else missing[0]
    return [
        DoctorFinding(
            check="diff-drive-missing",
            level="error",
            message=(
                "On Isaac the run bakes robot.urdf_path into a USD and reads the drive "
                f"wheels' joints, {_BAKE_WHEEL_VALUES} from the libgazebo_ros_diff_drive "
                f"block. The block lacks {lacks}, so the run refuses the "
                f"robot. Add them to the block. {_BAKE_WHEEL_FIX}"
            ),
        )
    ]


def _check_wheel_torque(facts: UrdfFacts) -> list[DoctorFinding]:
    """Warn when the diff drive's ``max_wheel_torque`` gives the wheels no torque."""
    dd = facts.diff_drive
    if dd is None or dd.max_wheel_torque is None or dd.max_wheel_torque > 0:
        return []
    return [
        DoctorFinding(
            check="diff-drive-wheel-torque",
            level="warning",
            message=(
                f"The diff-drive plugin sets max_wheel_torque {dd.max_wheel_torque:g}: "
                "the wheels get no torque, so the robot cannot drive. Set it above 0."
            ),
        )
    ]


def _check_odometry_source(facts: UrdfFacts) -> list[DoctorFinding]:
    """Say what the diff drive's ``odometry_source`` means for the zone gates."""
    dd = facts.diff_drive
    if dd is None or dd.publishes_world_odometry:
        return []
    try:
        encoder = int(dd.odometry_source or "") == _ENCODER_ODOMETRY_SOURCE
    except ValueError:
        encoder = False
    if not encoder:
        return [
            DoctorFinding(
                check="diff-drive-odometry-source",
                level="warning",
                message=(
                    f"The diff-drive plugin sets odometry_source '{dd.odometry_source}'. "
                    "The plugin reads 0 (wheel odometry) or 1 (the robot's world pose, its "
                    "default), and with any other value /odom never moves. Set 0 or 1."
                ),
            )
        ]
    return [
        DoctorFinding(
            check="diff-drive-odometry-source",
            level="info",
            message=(
                "The diff-drive plugin sets odometry_source 0: /odom is wheel odometry "
                "that starts at zero where the robot spawns, not its world position. "
                "SimSentry adds a ground-truth pose publisher to the robot for the run, so "
                "both zone gates read the robot's true position and report it as "
                "[ground-truth]."
            ),
        )
    ]


def _check_ray_sensors(facts: UrdfFacts) -> list[DoctorFinding]:
    """Lint the lidar blocks against the /scan contract the gates depend on."""
    if not facts.ray_sensors:
        return [
            DoctorFinding(
                check="lidar-missing",
                level="warning",
                message=(
                    "No ray/gpu_ray sensor found in the URDF: Nav2's costmaps "
                    "consume /scan. Check the robot carries a 2-D lidar with the "
                    "libgazebo_ros_ray_sensor plugin."
                ),
            )
        ]

    with_plugin = [s for s in facts.ray_sensors if s.has_ros_plugin]
    if not with_plugin:
        return [
            DoctorFinding(
                check="lidar-plugin-missing",
                level="warning",
                message=(
                    "The URDF's ray sensor(s) carry no libgazebo_ros_ray_sensor "
                    "plugin: nothing publishes /scan, which Nav2's costmaps consume."
                ),
            )
        ]

    findings: list[DoctorFinding] = []
    if not any(s.lands_on_scan() for s in with_plugin):
        names = sorted(s.sensor_name for s in with_plugin)
        findings.append(
            DoctorFinding(
                check="lidar-scan-remap",
                level="warning",
                message=(
                    f"No ray sensor plugin remaps '~/out' to 'scan' (sensors: "
                    f"{names}): the scan publishes on the plugin's private topic "
                    "and never reaches '/scan', where Nav2 reads it. Add "
                    "<remapping>~/out:=scan</remapping> inside the plugin's <ros> block."
                ),
            )
        )

    for sensor in with_plugin:
        if sensor.output_type is None:
            findings.append(
                DoctorFinding(
                    check="lidar-output-type",
                    level="warning",
                    message=(
                        f"The ray sensor plugin on '{sensor.sensor_name}' does not "
                        "set <output_type>: check it publishes "
                        f"{_LASERSCAN_OUTPUT_TYPE} (gazebo_ros_ray_sensor defaults "
                        "to PointCloud2, which Nav2's scan source cannot consume)."
                    ),
                )
            )
        elif sensor.output_type != _LASERSCAN_OUTPUT_TYPE:
            findings.append(
                DoctorFinding(
                    check="lidar-output-type",
                    level="warning",
                    message=(
                        f"The ray sensor plugin on '{sensor.sensor_name}' sets "
                        f"output_type: '{sensor.output_type}', Nav2's scan source "
                        f"consumes {_LASERSCAN_OUTPUT_TYPE}."
                    ),
                )
            )
        if sensor.min_range_m is not None:
            findings.append(
                DoctorFinding(
                    check="lidar-min-range",
                    level="info",
                    message=(
                        f"Lidar '{sensor.sensor_name}' sets min_range "
                        f"{sensor.min_range_m:g} m: a return nearer than that falls outside "
                        "the scan's valid range."
                    ),
                )
            )

    return findings


def _scan_min_range_m(facts: UrdfFacts) -> tuple[str, "float | None"]:
    """Return the name and declared minimum range of the sensor that publishes ``/scan``."""
    ranked = sorted(facts.ray_sensors, key=lambda s: (not s.lands_on_scan(), not s.has_ros_plugin))
    sensor = ranked[0]
    return sensor.sensor_name, sensor.min_range_m


def _check_lidar_own_body(urdf_path: Path, facts: UrdfFacts) -> list[DoctorFinding]:
    """Warn for each of the robot's own shapes the lidar's rays reach."""
    if not facts.ray_sensors:
        return []
    sensor_name, min_range_m = _scan_min_range_m(facts)
    floor_m = 0.0 if min_range_m is None else min_range_m
    range_text = (
        "and the sensor declares no min_range"
        if min_range_m is None
        else f"past its min_range of {min_range_m:g} m"
    )
    findings: list[DoctorFinding] = []
    for shape in shapes_in_scan_plane(urdf_path):
        if shape.distance_m <= 0.0 or shape.distance_m < floor_m:
            continue
        position = (
            "crosses the scan plane"
            if shape.below_plane_m <= 0.0
            else f"tops out {shape.below_plane_m * 1000:.0f} mm under the scan plane"
        )
        findings.append(
            DoctorFinding(
                check="lidar-sees-own-body",
                level="warning",
                message=(
                    f"Lidar '{sensor_name}' sees the robot's own '{shape.link}': its "
                    f"collision shape {position} and is {shape.distance_m:.3f} m from "
                    f"the sensor, {range_text}. Nav2's costmap marks an obstacle "
                    "on the robot itself. Raise the sensor's min_range past the shape, or "
                    "move the shape out of the scan plane."
                ),
            )
        )
    return findings


def _iter_param_entries(data: object, path: str = "") -> Iterator[tuple[str, str, object]]:
    """Yield ``(dotted_path, key, value)`` for every mapping entry in a YAML tree."""
    if isinstance(data, dict):
        for key, value in data.items():
            entry_path = f"{path}.{key}" if path else str(key)
            yield (entry_path, str(key), value)
            yield from _iter_param_entries(value, entry_path)
    elif isinstance(data, list):
        for index, value in enumerate(data):
            yield from _iter_param_entries(value, f"{path}[{index}]")


def _check_nav2_params(params: dict, facts: Optional[UrdfFacts]) -> list[DoctorFinding]:
    """Sweep a Nav2 params tree and cross-check it against the URDF facts.

    Args:
        params: Parsed ``navigation.nav2_params`` YAML mapping.
        facts: URDF facts for cross-checks, or ``None`` when no custom
            URDF was analyzed (cross-checks are skipped).

    Returns:
        Findings from the plugin-namespace sweep, the acceleration
        cross-check, the frame cross-check, and the surfaced
        geometry/velocity values.
    """
    accel_cap = None
    if facts is not None and facts.diff_drive is not None:
        accel_cap = facts.diff_drive.linear_accel_cap_mps2

    findings: list[DoctorFinding] = []
    for entry_path, key, value in _iter_param_entries(params):
        if key == "plugin" and isinstance(value, str):
            if not value.startswith(_STOCK_NAV2_PLUGIN_PREFIXES):
                findings.append(
                    DoctorFinding(
                        check="nav2-foreign-plugin",
                        level="warning",
                        message=(
                            f"{entry_path}: plugin '{value}' is outside the stock "
                            "nav2_*/dwb_* namespaces: a stock Nav2 install (and "
                            "SimSentry's reference images) cannot load it. Reuse "
                            "the file's tuned values inside a stock-plugin config "
                            "instead of pointing navigation.nav2_params at it "
                            "verbatim."
                        ),
                    )
                )
        elif (
            key == "acc_lim_x"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and accel_cap is not None
            and value > accel_cap
        ):
            findings.append(
                DoctorFinding(
                    check="nav2-accel-cap",
                    level="warning",
                    message=(
                        f"{entry_path}: acc_lim_x {value:g} m/s^2 exceeds the "
                        f"{accel_cap:g} m/s^2 linear cap the URDF diff-drive plugin "
                        "sets (max_wheel_acceleration, the wheels' rim acceleration). "
                        "The controller plans trajectories the base cannot track and "
                        "progress toward the goal crawls: lower acc_lim_x or raise the "
                        "plugin's max_wheel_acceleration."
                    ),
                )
            )
        elif (
            key in ("robot_base_frame", "base_frame_id")
            and isinstance(value, str)
            and facts is not None
            and value not in facts.link_names
        ):
            findings.append(
                DoctorFinding(
                    check="nav2-frame-link",
                    level="warning",
                    message=(
                        f"{entry_path}: frame '{value}' is not a link in the URDF, "
                        "robot_state_publisher only publishes frames for URDF "
                        "links, so TF lookups on it will fail."
                    ),
                )
            )
        elif key == "max_vel_x":
            findings.append(
                DoctorFinding(
                    check="nav2-max-vel",
                    level="info",
                    message=(
                        f"{entry_path}: max_vel_x = {value}, check it against "
                        "your drivetrain's real top speed."
                    ),
                )
            )

    return findings


def _param_entry_node(entry_path: str) -> str:
    """Return the last name of the node before ``ros__parameters`` in *entry_path*, or ``""``."""
    names = entry_path.split(".")
    index = names.index("ros__parameters") if "ros__parameters" in names else 0
    return names[index - 1].rsplit("/", 1)[-1] if index > 0 else ""


def check_nav2_base_frame(params: dict, base_frame: str) -> list[DoctorFinding]:
    """Compare a Nav2 params tree's robot base frames against ``robot.base_frame``.

    Args:
        params: Parsed ``navigation.nav2_params`` YAML mapping.
        base_frame: ``robot.base_frame``: the chassis prim's leaf name and
            the frame the robot publishes its odometry to.

    Returns:
        One warning per key naming a different frame, one info finding when
        every key agrees, and nothing when the tree names no base frame.
    """
    findings: list[DoctorFinding] = []
    agreed: list[str] = []
    for entry_path, key, value in _iter_param_entries(params):
        if key not in _NAV2_BASE_FRAME_KEYS or not isinstance(value, str):
            continue
        if value == base_frame:
            agreed.append(entry_path)
            continue
        effect = _NAV2_BASE_FRAME_EFFECTS.get(_param_entry_node(entry_path))
        findings.append(
            DoctorFinding(
                check="nav2-base-frame",
                level="warning",
                message=(
                    f"{entry_path}: frame '{value}' is not robot.base_frame "
                    f"'{base_frame}'. The robot publishes its odometry to "
                    f"'{base_frame}', so this node looks up a transform nothing "
                    f"publishes. {effect + ' ' if effect else ''}Set this key and "
                    "robot.base_frame to the same frame."
                ),
            )
        )
    if findings or not agreed:
        return findings
    return [
        DoctorFinding(
            check="nav2-base-frame",
            level="info",
            message=(
                f"Every Nav2 base frame setting matches robot.base_frame '{base_frame}' "
                f"({len(agreed)} entries)."
            ),
        )
    ]


def inspect_nav2_frames(config: ProjectConfig) -> Optional[Nav2FrameReport]:
    """Check the project's Nav2 params against ``robot.base_frame`` on the Isaac path.

    The Gazebo path derives its frames from the URDF, which
    ``nav2-frame-link`` already cross-checks, so the check runs on the
    Isaac engine only. Findings are advisory and never gate a run.

    Args:
        config: Loaded project configuration.

    Returns:
        The report, or ``None`` when the engine is not Isaac, no
        ``navigation.nav2_params`` is set, or the file cannot be read.
        ``doctor`` reports a missing or unreadable file itself.
    """
    if config.engine != "isaac":
        return None
    nav2_path = config.resolve_path(config.navigation.nav2_params)
    if nav2_path is None:
        return None
    resolved = Path(nav2_path).resolve()
    if not resolved.is_file():
        return None
    try:
        loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return None
        check_nav2_node_names(loaded)
    except (yaml.YAMLError, OSError):
        return None
    return Nav2FrameReport(
        params_path=resolved,
        findings=check_nav2_base_frame(loaded, config.robot.base_frame),
    )


def _iter_param_mappings(data: object, path: str = "") -> Iterator[tuple[str, dict]]:
    """Yield ``(dotted_path, mapping)`` for every mapping in a YAML tree."""
    if isinstance(data, dict):
        yield (path, data)
        for key, value in data.items():
            yield from _iter_param_mappings(value, f"{path}.{key}" if path else str(key))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            yield from _iter_param_mappings(value, f"{path}[{index}]")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_nav2_footprint(text: str) -> Optional[list[Point]]:
    """Parse a Nav2 ``footprint`` string into vertices, or ``None`` when malformed."""
    try:
        raw = json.loads(text)
    except ValueError:
        try:
            raw = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(raw, (list, tuple)) or len(raw) < 3:
        return None
    vertices: list[Point] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        if not (_is_number(item[0]) and _is_number(item[1])):
            return None
        vertices.append((float(item[0]), float(item[1])))
    return vertices


def _check_costmap_outline(params: dict, outline: Optional[RobotOutline]) -> list[DoctorFinding]:
    """Cross-check every ``robot_radius`` / ``footprint`` block against the robot outline.

    Args:
        params: Parsed ``navigation.nav2_params`` YAML mapping.
        outline: The robot outline, or ``None`` when unknown (the values
            are surfaced for the user to check instead).

    Returns:
        A warning for a radius smaller than the outline's bounding circle
        or a polygon that leaves an outline vertex outside, an info nudge
        otherwise. A block that sets both keys is checked on ``footprint``
        only, which is the one Nav2 uses.
    """
    findings: list[DoctorFinding] = []
    for path, mapping in _iter_param_mappings(params):
        radius = mapping.get("robot_radius")
        footprint_text = mapping.get("footprint")
        has_radius = _is_number(radius)
        has_footprint = isinstance(footprint_text, str)
        prefix = f"{path}." if path else ""
        if has_footprint:
            polygon = _parse_nav2_footprint(footprint_text)
            outside = outline.vertices_outside(polygon) if polygon and outline else []
            if outside:
                vertex = outside[0]
                findings.append(
                    DoctorFinding(
                        check="nav2-footprint-small",
                        level="warning",
                        message=(
                            f"{prefix}footprint = {footprint_text} does not enclose the "
                            f"robot outline: its vertex ({vertex[0]:.3f}, {vertex[1]:.3f}) m "
                            "lies outside the polygon, so Nav2 treats space the body "
                            "occupies as free and plans through gaps it cannot fit."
                        ),
                    )
                )
            elif polygon and outline:
                length, width = outline.extent_m()
                findings.append(
                    DoctorFinding(
                        check="nav2-footprint",
                        level="info",
                        message=(
                            f"{prefix}footprint = {footprint_text}, encloses the robot "
                            f"outline ({length:.2f} x {width:.2f} m)."
                        ),
                    )
                )
            else:
                findings.append(
                    DoctorFinding(
                        check="nav2-footprint",
                        level="info",
                        message=(
                            f"{prefix}footprint = {footprint_text}, check the polygon "
                            "matches your robot's real outline."
                        ),
                    )
                )
            if has_radius:
                findings.append(
                    DoctorFinding(
                        check="nav2-footprint-wins",
                        level="info",
                        message=(
                            f"{prefix}robot_radius = {radius} is set together with footprint; "
                            "Nav2 uses footprint and ignores robot_radius."
                        ),
                    )
                )
            continue
        if not has_radius:
            continue
        if outline is None:
            findings.append(
                DoctorFinding(
                    check="nav2-robot-radius",
                    level="info",
                    message=(
                        f"{prefix}robot_radius = {radius}, check it encloses "
                        "your robot's whole outline including overhangs, corner to "
                        "corner and not only its half-width; a too-small radius "
                        "plans paths through clearances the body cannot fit."
                    ),
                )
            )
            continue
        bounding = outline.bounding_radius_m()
        if radius < bounding - _RADIUS_TOLERANCE_M:
            findings.append(
                DoctorFinding(
                    check="nav2-robot-radius-small",
                    level="warning",
                    message=(
                        f"{prefix}robot_radius = {radius} is smaller than the robot "
                        f"outline's bounding circle ({bounding:.3f} m, corner to corner): "
                        "Nav2 plans paths through gaps the body cannot fit. Raise it to "
                        f"at least {bounding:.3f}, or set a footprint polygon."
                    ),
                )
            )
        else:
            findings.append(
                DoctorFinding(
                    check="nav2-robot-radius",
                    level="info",
                    message=(
                        f"{prefix}robot_radius = {radius}, at or above the robot "
                        f"outline's bounding circle ({bounding:.3f} m)."
                    ),
                )
            )
    return findings


def _outline_findings(
    outline: Optional[RobotOutline],
    *,
    urdf_analyzed: bool,
    usd_analyzed: bool = False,
) -> list[DoctorFinding]:
    """Report the resolved robot outline, or what is missing from it.

    Args:
        outline: The merged outline, or ``None`` when unknown.
        urdf_analyzed: Whether a URDF supplied the derived outline.
        usd_analyzed: Whether the USD contract check ran; it names a
            missing outline or lidar prim itself, so the URDF-worded
            findings are skipped.
    """
    if outline is None:
        if not urdf_analyzed or usd_analyzed:
            return []
        return [
            DoctorFinding(
                check="robot-outline-unknown",
                level="warning",
                message=(
                    "The URDF has no collision shape, so the robot outline is unknown. "
                    "Set robot.footprint in simsentry.yaml to the body polygon in "
                    "base_link (x forward, y left, meters)."
                ),
            )
        ]
    findings = [
        DoctorFinding(
            check="robot-outline",
            level="info",
            message=f"Robot outline: {outline.describe()}.",
        )
    ]
    if outline.scan_offset is None and not usd_analyzed:
        findings.append(
            DoctorFinding(
                check="robot-scan-offset-unknown",
                level="warning",
                message=(
                    "No lidar link found in the URDF (no ray sensor, no link named "
                    "scan, lidar or laser), so the /scan origin is unknown. Set "
                    "robot.scan_offset in simsentry.yaml (x, y in meters and yaw in "
                    "radians, in base_link)."
                ),
            )
        )
    return findings


def _url_references(config: ProjectConfig, urdf_path: Path) -> list[UrlReference]:
    """Return the files a Gazebo run would refuse the robot for naming by URL.

    Args:
        config: Loaded project configuration.
        urdf_path: The robot's resolved URDF.
    """
    if config.engine != "gazebo":
        return []
    sdf_path = config.resolve_path(config.robot.sdf_path)
    if sdf_path is None:
        return urdf_url_references(urdf_path)
    return sdf_url_references(Path(sdf_path))


def _mesh_refusal(
    config: ProjectConfig, urdf_path: Path, outline_refusal: Optional[UnreadableMeshError]
) -> MissingMeshError | UnreadableMeshError | None:
    """Return the refusal a run raises for the robot's collision meshes, or None.

    Args:
        config: Loaded project configuration.
        urdf_path: The robot's resolved URDF.
        outline_refusal: The outline's refusal, or ``None`` when the run's
            outline needs no mesh that cannot be read.
    """
    spawn_meshes: list[UnreadableMesh] = []
    mesh_folders = [urdf_path.parent]
    sdf_path = config.resolve_path(config.robot.sdf_path)
    if config.engine == "gazebo":
        if sdf_path is None:
            # The run converts the URDF with gz sdf -p, which keeps its meshes.
            spawn_meshes = unreadable_collision_meshes(urdf_path, as_converted_sdf=True)
        elif Path(sdf_path).is_file():
            asset = GazeboAssetConfig(sdf_path=Path(sdf_path).resolve(), urdf_path=urdf_path)
            mesh_folders = spawn_mesh_folders(asset)
            spawn_meshes = collision_extents(asset.sdf_path, mesh_folders).unreadable_meshes
    return combine_mesh_refusals(
        outline_refusal,
        spawn_meshes,
        spawn_height_measured=config.robot.spawn_z_offset is None,
        mesh_folders=mesh_folders,
    )


def run_doctor(config: ProjectConfig) -> DoctorReport:
    """Run every static lint check the project configuration enables.

    Args:
        config: Loaded project configuration.

    Returns:
        A :class:`DoctorReport`; findings are advisory and never gate
        a run.
    """
    findings: list[DoctorFinding] = []
    urdf_facts: Optional[UrdfFacts] = None
    report_urdf_path: Optional[Path] = None
    report_nav2_path: Optional[Path] = None
    derived_outline: Optional[RobotOutline] = None
    profile_outline: Optional[RobotOutline] = None
    usd_report: Optional[UsdContractReport] = None
    outline_refusal: Optional[UnreadableMeshError] = None

    if config.robot.model != "custom":
        findings.append(
            DoctorFinding(
                check="config-robot-builtin",
                level="info",
                message=(
                    f"robot.model '{config.robot.model}' is not 'custom'. The URDF "
                    "checks apply only to your own robot (model: custom), and "
                    "doctor skipped them."
                ),
            )
        )
        try:
            profile_outline = resolve_robot_profile(config.robot.model).outline
        except ValueError:
            profile_outline = None
    else:
        usd_report = inspect_usd_contract(config)
        urdf_path = config.resolve_path(config.robot.urdf_path)
        if urdf_path is None:
            # An Isaac robot described by its USD alone needs no URDF.
            if usd_report is None:
                findings.append(
                    DoctorFinding(
                        check="urdf-missing",
                        level="error",
                        message=(
                            "robot.model is 'custom' but robot.urdf_path is not set: "
                            "robot_state_publisher derives the TF tree Nav2's costmaps "
                            "need from the URDF, so robot.sdf_path alone cannot run "
                            "(it is a spawn override only)."
                        ),
                    )
                )
        else:
            resolved = Path(urdf_path).resolve()
            report_urdf_path = resolved
            if not resolved.is_file():
                findings.append(
                    DoctorFinding(
                        check="urdf-missing",
                        level="error",
                        message=(
                            f"Custom robot URDF not found at {resolved}. Check the "
                            "'robot.urdf_path' value in simsentry.yaml."
                        ),
                    )
                )
            else:
                try:
                    ensure_plain_urdf(resolved)
                except ValueError as exc:
                    findings.append(
                        DoctorFinding(check="urdf-xacro", level="error", message=str(exc))
                    )
                else:
                    try:
                        urdf_facts = parse_urdf_facts(resolved)
                    except ValueError as exc:
                        findings.append(
                            DoctorFinding(
                                check="urdf-parse",
                                level="error",
                                message=f"Could not analyze {resolved}: {exc}",
                            )
                        )
                    else:
                        try:
                            derived_outline = derive_urdf_outline(
                                resolved, footprint=config.robot.footprint
                            )
                        except UnreadableMeshError as exc:
                            # A run on Isaac measures the USD when it has one, not the URDF.
                            if config.engine == "gazebo" or config.robot.isaac_usd_path is None:
                                outline_refusal = exc
                        url_references = _url_references(config, resolved)
                        # A run raises the URL refusal first, so it never reaches the mesh refusals.
                        mesh_refusal = (
                            None
                            if url_references
                            else _mesh_refusal(config, resolved, outline_refusal)
                        )
                        if url_references:
                            findings.append(
                                DoctorFinding(
                                    check="robot-url-reference",
                                    level="error",
                                    message=str(UrlReferenceError(url_references)),
                                )
                            )
                        if mesh_refusal is not None:
                            findings.append(
                                DoctorFinding(
                                    check=(
                                        "robot-mesh-missing"
                                        if isinstance(mesh_refusal, MissingMeshError)
                                        else "robot-mesh-unreadable"
                                    ),
                                    level="error",
                                    message=str(mesh_refusal),
                                )
                            )

    nav2_path = config.resolve_path(config.navigation.nav2_params)
    nav2_data: Optional[dict] = None
    if nav2_path is not None:
        resolved_nav2 = Path(nav2_path).resolve()
        report_nav2_path = resolved_nav2
        if not resolved_nav2.is_file():
            findings.append(
                DoctorFinding(
                    check="nav2-params-missing",
                    level="error",
                    message=(f"navigation.nav2_params points to a missing file: {resolved_nav2}."),
                )
            )
        else:
            try:
                loaded = yaml.safe_load(resolved_nav2.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    check_nav2_node_names(loaded)
            except Nav2ParamsNameError as exc:
                findings.append(
                    DoctorFinding(
                        check="nav2-params-parse",
                        level="error",
                        message=f"{resolved_nav2}: {exc}",
                    )
                )
            except (yaml.YAMLError, OSError) as exc:
                findings.append(
                    DoctorFinding(
                        check="nav2-params-parse",
                        level="error",
                        message=f"Could not parse {resolved_nav2}: {exc}",
                    )
                )
            else:
                if isinstance(loaded, dict):
                    nav2_data = loaded
                else:
                    findings.append(
                        DoctorFinding(
                            check="nav2-params-parse",
                            level="error",
                            message=(
                                f"{resolved_nav2} does not contain a YAML mapping at the top level."
                            ),
                        )
                    )

    if urdf_facts is not None:
        # Only lint the frame-link inventory against stock-Nav2 expectations
        # when no nav2_params file is supplied: a user file's frame keys are
        # authoritative and the cross-check below covers them, so warning on
        # a missing base_footprint the user's config never references would
        # be a false positive.
        if nav2_path is None:
            findings.extend(_check_frame_links(urdf_facts))
        isaac_bake = config.engine == "isaac" and config.robot.isaac_usd_path is None
        # gz sdf -p does the merging; on Isaac the USD check reads the same list.
        if config.engine == "gazebo":
            findings.extend(
                _check_exclude_links(urdf_facts, list(config.robot.contact_exclude_links))
            )
            findings.extend(_check_odometry_source(urdf_facts))
            findings.extend(_check_wheel_torque(urdf_facts))
        elif isaac_bake and report_urdf_path is not None:
            findings.extend(
                _check_exclude_links_isaac_bake(
                    report_urdf_path,
                    urdf_facts,
                    list(config.robot.contact_exclude_links),
                    config.robot.base_frame,
                )
            )
        findings.extend(_check_diff_drive(urdf_facts, isaac_bake=isaac_bake))
        findings.extend(_check_drive_axes(urdf_facts))
        findings.extend(_check_ray_sensors(urdf_facts))
        if report_urdf_path is not None:
            findings.extend(_check_lidar_own_body(report_urdf_path, urdf_facts))

    outline_from_usd = False
    if usd_report is not None:
        findings.extend(usd_report.findings)
        # A run reads the USD on the Isaac engine and the URDF on Gazebo.
        if config.engine == "isaac" or derived_outline is None:
            derived_outline = usd_report.outline
            # On Isaac the USD check names a missing outline itself; on Gazebo
            # only an outline the USD supplied silences the URDF wording.
            outline_from_usd = config.engine == "isaac" or derived_outline is not None

    outline = merge_outline(
        config.robot.footprint, config.robot.scan_offset, derived_outline, profile_outline
    )
    findings.extend(
        _outline_findings(
            outline,
            urdf_analyzed=urdf_facts is not None and outline_refusal is None,
            usd_analyzed=outline_from_usd,
        )
    )

    if nav2_data is not None:
        findings.extend(_check_nav2_params(nav2_data, urdf_facts))
        if config.engine == "isaac":
            findings.extend(check_nav2_base_frame(nav2_data, config.robot.base_frame))
        else:
            findings.extend(_check_map_yaml_filename(nav2_data))
        findings.extend(_check_costmap_outline(nav2_data, outline))
    elif nav2_path is None and config.robot.model == "custom":
        findings.append(
            DoctorFinding(
                check="nav2-params-defaults",
                level="info",
                message=(
                    "navigation.nav2_params is not set: the run uses "
                    "nav2_bringup's stock defaults, which are tuned for a "
                    "TurtleBot3-sized robot. Check robot_radius/footprint and "
                    "the velocity/acceleration limits fit your robot, and set "
                    "navigation.nav2_params to override them."
                ),
            )
        )

    return DoctorReport(
        findings=findings,
        urdf_path=report_urdf_path,
        nav2_params_path=report_nav2_path,
        usd_path=usd_report.usd_ref if usd_report is not None else None,
    )
