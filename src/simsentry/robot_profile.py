# SPDX-License-Identifier: MIT
"""Robot profile: typed descriptor for everything per-robot in SimSentry.

Adapters take a :class:`RobotProfile` instead of a bare model-name string,
so kinematics, asset paths, and engine-specific OmniGraph constants are
read from one place rather than scattered as inlined module constants.

Lookup order for a given model name:

1. :data:`BUILTIN_ROBOT_PROFILES`: TurtleBot3 waffle + burger.
2. Extension profiles contributed by ``simsentry-pro`` via
   :func:`_get_extension_profiles` (lazy import, returns ``{}`` when the
   Pro package is not installed).

The robot under test is named in ``simsentry.yaml`` (``robot.model``) or
via the ``--robot`` flag; the runner calls :func:`resolve_robot_profile`
to convert that name into a profile the adapters can read.

The free package's TurtleBot3 entries point ``--engine isaac`` at the
hand-verified ``turtlebot3_<variant>_ros.usd`` shipped as
``simsentry-pro`` package data, resolved from the Pro install location.
``simsentry-pro`` also adds an explicit ``"carter"`` profile for callers
who want Carter directly.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import yaml
from pydantic import BaseModel, Field, model_validator

from simsentry.adapters.nav2 import (
    ament_share,
    launched_params,
    load_effective_nav2_params,
    load_nav2_params,
)
from simsentry.collision_mesh import (
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReferenceError,
    gazebo_mesh_reference,
    meshes_gazebo_cannot_find,
)
from simsentry.top_speed import (
    TOP_SPEED_SOURCE_CONFIG,
    TOP_SPEED_SOURCE_ISAAC_BAKE,
    TOP_SPEED_SOURCE_NAV2_PARAMS,
    TOP_SPEED_SOURCE_PROFILE,
)
from simsentry.robot_outline import (
    OUTLINE_SOURCE_PROFILE,
    LowScan,
    RobotOutline,
    ScanOffset,
    derive_urdf_outline,
    merge_outline,
    urdf_url_references,
)

if TYPE_CHECKING:
    from simsentry.config import ProjectConfig

logger = logging.getLogger(__name__)


_XACRO_SUFFIXES: tuple[str, ...] = (".xacro",)
# Substrings that mark un-expanded xacro in a file with a .urdf extension:
# ${...} substitution vars, $(...) command syntax, and <xacro:...> elements.
# (xmlns:xacro is excluded, since xacro leaves the namespace declaration on the
# root even after fully expanding a file, so it is not a reliable signal.)
_XACRO_CONTENT_MARKERS: tuple[str, ...] = ("${", "$(", "<xacro:")
_XML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def ensure_plain_urdf(urdf_path: Path) -> None:
    """Raise ``ValueError`` if the file is xacro by suffix or content.

    A ``.urdf``-extensioned file can still carry un-expanded xacro markup
    (many public robot descriptions ship exactly this), which would
    otherwise surface as an opaque converter or parser failure. Both the
    suffix and the file content are checked.

    Args:
        urdf_path: Caller-supplied URDF path.

    Raises:
        ValueError: If the path ends in ``.xacro`` or the file contains
            ``${...}`` / ``$(...)`` / ``<xacro:`` markup.
    """
    suffixes = [s.lower() for s in urdf_path.suffixes]
    if any(s in _XACRO_SUFFIXES for s in suffixes):
        raise ValueError(
            f"URDF at {urdf_path} is a xacro file. SimSentry does not run "
            "xacro: pre-flatten it to plain URDF first:\n"
            f"    xacro {urdf_path.name} -o my_robot.urdf\n"
            "then point robot.urdf_path at the flattened file."
        )
    # Strip XML comments first: a flattened URDF often keeps the original
    # xacro include as an inert comment (e.g. <!-- <xacro:include .../> -->),
    # which must not trip the check.
    text = _XML_COMMENT_RE.sub("", urdf_path.read_text(encoding="utf-8", errors="replace"))
    if any(marker in text for marker in _XACRO_CONTENT_MARKERS):
        raise ValueError(
            f"URDF at {urdf_path} contains un-expanded xacro markup "
            "(${...} / $(...) / <xacro:...>). SimSentry does not run "
            "xacro: pre-flatten it to plain URDF first:\n"
            f"    xacro {urdf_path.name} -o my_robot.urdf\n"
            "then point robot.urdf_path at the flattened file."
        )


# URL prefixes that mark ``IsaacAssetConfig.usd_url_or_path`` as an
# Isaac Sim asset URL rather than a local filesystem path. Matched by
# both the BYOS profile materializer (to skip path resolution) and the
# Pro Isaac adapter (to skip the assets-root prefix when resolving).
USD_URL_SCHEMES: tuple[str, ...] = (
    "omniverse://",
    "omni://",
    "http://",
    "https://",
    "file://",
)


class IsaacLowLidar(BaseModel):
    """The planar RTX lidar an Isaac run adds to the robot to publish its low scan.

    The lidar is placed under the robot's chassis link at the low scan's
    origin in plan view, level with the chassis.

    Attributes:
        usd_path: The lidar's USD, either the assets-root suffix of a
            pinned asset, which a run replaces with the file of this
            host's pinned copy, or an absolute local path.
        height_m: Height of the lidar's origin above the floor with the
            robot at rest.
        min_echo_distance_m: The ``minDistBetweenEchosM`` authored on the
            lidar. The RTX lidar returns nothing nearer than this.
    """

    usd_path: str
    height_m: float = Field(gt=0.0)
    min_echo_distance_m: float = Field(gt=0.0)

    model_config = {"extra": "forbid"}


class IsaacAssetConfig(BaseModel):
    """Isaac Sim USD asset locator + per-robot OmniGraph cleanup paths.

    Attributes:
        usd_url_or_path: USD asset reference. One of three forms: an
            absolute URL with a scheme in :data:`USD_URL_SCHEMES`, an
            absolute local filesystem path used verbatim when the file
            exists, or an asset-root suffix beginning with ``/`` (e.g.
            ``"/Isaac/Samples/ROS2/Robots/Carter_ROS.usd"``) joined at
            runtime to the Isaac Sim assets root that the setting
            ``/persistent/isaac/asset_root/default`` names.
        camera_helper_paths: Pre-baked OmniGraph camera publisher node
            names disabled at bridge-configuration time to cut
            renderer/GPU load. Paths are relative to
            ``<robot_prim>/ROS_Cameras``.
        action_graph_path: Pre-baked top-level ActionGraph that wires
            up the asset's default ROS publishers. Set to ``None``
            when the asset ships no such graph.
        chassis_link_name: Name of the articulation link the Isaac
            adapter wraps in a PhysX-tensor ``RigidPrim`` to read robot
            ground truth. The articulation's USD wrapper transform stays
            frozen at the spawn pose under physics, so ground truth must
            read the chassis body's tensor pose instead. Defaults to the
            ROS convention ``"base_link"`` (the frame Nav2 odometry
            publishes to); set it only when the asset's chassis prim has
            a different leaf name.
        base_frame: The child frame of the ``/odom`` the asset's graph
            publishes, which AMCL and the collision monitor localize
            against. Equal to :attr:`chassis_link_name` on an asset whose
            chassis rigid body is that frame (the shipped TurtleBot3
            USDs, a custom robot); Carter's ``base_link`` is a child
            xform of its ``chassis_link``, so the two differ there.
        drive_speed_cap_mps: The linear speed in m/s the asset's drive
            controller clips every command to, or ``None`` when it applies
            no cap.
        low_lidar: The lidar the run adds to publish the profile's
            :attr:`RobotProfile.low_scan`, or ``None`` when it adds none.
    """

    usd_url_or_path: str
    camera_helper_paths: tuple[str, ...] = ()
    action_graph_path: Optional[str] = None
    chassis_link_name: str = "base_link"
    base_frame: str = "base_link"
    drive_speed_cap_mps: Optional[float] = Field(default=None, gt=0.0)
    low_lidar: Optional[IsaacLowLidar] = None

    model_config = {"extra": "forbid"}


class LinkInertial(BaseModel):
    """An inertial written on a spawned link that states none.

    Attributes:
        mass_kg: The link's mass.
        inertia_kg_m2: The diagonal of the link's inertia matrix, ``ixx``,
            ``iyy`` and ``izz`` in the link's frame. The other terms are zero.
    """

    mass_kg: float = Field(gt=0.0)
    inertia_kg_m2: tuple[float, float, float]

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _require_positive_inertia(self) -> "LinkInertial":
        if any(value <= 0.0 for value in self.inertia_kg_m2):
            raise ValueError("LinkInertial.inertia_kg_m2 entries must be positive")
        return self


class GazeboAssetConfig(BaseModel):
    """Gazebo Classic asset locator.

    At least one of ``sdf_path`` / ``urdf_path`` must be set. Built-in
    TB3 profiles populate both. BYOS profiles materialized from
    ``simsentry.yaml`` may set just the URDF. The materializer invokes
    ``urdf_to_sdf`` once at materialization time so the resulting
    profile always carries a populated ``sdf_path``.

    Attributes:
        sdf_path: Filesystem path to the robot SDF passed to
            ``spawn_entity``.
        urdf_path: Filesystem path to the robot URDF passed to
            ``robot_state_publisher``.
        friction_directions: The first friction direction (``fdir1``) set
            on the spawned copy's collisions, per collision name, in that
            collision's own frame. Empty for a robot whose SDF is spawned
            with the friction directions it states.
        link_inertials: The inertial written on each named link of the
            spawned copy, for links that state none. Empty for a robot whose
            SDF is spawned with the inertials it states.
        removed_sensors: The sensors left out of the spawned copy, by name.
            Empty for a robot whose SDF is spawned with every sensor it defines.
    """

    sdf_path: Optional[Path] = None
    urdf_path: Optional[Path] = None
    friction_directions: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    link_inertials: dict[str, LinkInertial] = Field(default_factory=dict)
    removed_sensors: list[str] = Field(default_factory=list)

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _require_at_least_one(self) -> "GazeboAssetConfig":
        if self.sdf_path is None and self.urdf_path is None:
            raise ValueError("GazeboAssetConfig requires at least one of sdf_path / urdf_path")
        return self


class CollisionConfig(BaseModel):
    """Collision-detection policy, shared by the Gazebo and Isaac paths.

    Attributes:
        exclude_links: Links to skip during collision detection. The
            Gazebo path skips them when injecting contact sensors; the
            Isaac PhysX recorder skips them when sampling net contact
            forces. Useful for links that contact the environment in
            normal operation, such as sacrificial skids.
            Mirrors :attr:`simsentry.config.RobotConfig.contact_exclude_links`.
        contact_force_threshold_n: Contact-force magnitude, in newtons,
            apart from the link's force against the floor, above which a
            link counts as colliding. Read by the Isaac PhysX contact
            recorder; the Gazebo bumper path is a binary contact signal
            and ignores it.
    """

    exclude_links: list[str] = Field(default_factory=list)
    contact_force_threshold_n: float = Field(default=1.0, gt=0.0)

    model_config = {"extra": "forbid"}


class RobotProfile(BaseModel):
    """Everything per-robot that SimSentry's adapters need.

    Attributes:
        model_name: Stable identifier matching the configured robot
            model (``simsentry.yaml`` ``robot.model`` / ``--robot``).
        isaac_asset: Isaac Sim asset locator + OmniGraph cleanup
            paths. ``None`` when the robot has no Isaac fixture.
        gazebo_asset: Gazebo Classic SDF + URDF paths. ``None`` when
            the robot has no Gazebo fixture.
        collision: Contact-sensor injection policy.
        nav2_params_overlay: Optional path to a YAML file deep-merged
            onto ``nav2_bringup``'s stock defaults. Used to ship
            robot-specific Nav2 tuning (footprint, MPPI critic weights,
            goal-checker tolerances) without forcing the user to
            replace the full Nav2 config. A user-supplied
            ``simsentry.yaml`` ``navigation.nav2_params`` wins over
            this overlay (when set, the user's file is used as-is and
            the overlay is ignored). ``None`` when the profile has no
            recommended Nav2 tune.
        isaac_nav2_params_overlay: Optional overlay applied only on the
            Isaac engine, in place of :attr:`nav2_params_overlay`. Isaac's
            RTX-lidar-derived ``/scan`` marks costmap obstacles differently
            from Gazebo's 2-D ray-cast, so a robot can need engine-specific
            costmap tuning that must not change the Gazebo verdict. The
            runner selects this overlay when the engine is Isaac and it is
            set; otherwise it falls back to :attr:`nav2_params_overlay`.
            ``None`` when the profile has no Isaac-specific tune.
        spawn_z_offset: Extra meters added to the Gazebo spawn height on
            top of the lift from the lowest collision extent. Mirrors
            :attr:`simsentry.config.RobotConfig.spawn_z_offset`. ``None``
            (the default) derives the spawn height from the robot
            description alone. Not read on Isaac.
        top_speed_mps: Commanded top speed of the robot under the Nav2
            tune the profile ships (stock parameters plus overlay).
            Advisory only: a speed gate at or above this value can never
            fire on this robot. ``None`` when unknown (e.g. custom BYOS
            robots).
        outline: The robot's plan-view body polygon and lidar origin in
            ``base_link``. Built-in profiles ship theirs; a custom robot's
            is derived from its URDF (or USD) and ``simsentry.yaml`` can
            replace either part. ``None`` when nothing supplies a
            footprint.
        low_scan: A second, low planar lidar's scan, recorded beside
            ``/scan``, or ``None`` when the robot has none.
    """

    model_name: str
    isaac_asset: Optional[IsaacAssetConfig] = None
    gazebo_asset: Optional[GazeboAssetConfig] = None
    collision: CollisionConfig = Field(default_factory=CollisionConfig)
    nav2_params_overlay: Optional[Path] = None
    isaac_nav2_params_overlay: Optional[Path] = None
    spawn_z_offset: Optional[float] = None
    top_speed_mps: Optional[float] = Field(default=None, gt=0.0)
    outline: Optional[RobotOutline] = None
    low_scan: Optional[LowScan] = None

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def _low_lidar_publishes_the_low_scan(self) -> "RobotProfile":
        if (
            self.isaac_asset is not None
            and self.isaac_asset.low_lidar is not None
            and self.low_scan is None
        ):
            raise ValueError("isaac_asset.low_lidar needs low_scan, the scan it publishes")
        return self

    def nav2_overlay_for(self, engine: str) -> Optional[Path]:
        """Return the Nav2 overlay a run on *engine* applies, or ``None``.

        Args:
            engine: Engine name; ``"isaac"`` selects the Isaac-specific
                overlay when the profile ships one.

        Returns:
            The overlay path, or ``None`` when the profile has no tune.
        """
        if engine == "isaac" and self.isaac_nav2_params_overlay is not None:
            return self.isaac_nav2_params_overlay
        return self.nav2_params_overlay


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def derive_top_speed_mps(params: dict) -> Optional[float]:
    """Derive the commanded top speed from a Nav2 parameter tree.

    Reads the first ``controller_plugins`` entry of ``controller_server``
    (``FollowPath`` when the list is absent), then the velocity limit that
    plugin exposes: DWB ``min(max_vel_x, max_speed_xy)``, MPPI ``vx_max``,
    Regulated Pure Pursuit ``desired_linear_vel``. For the Rotation Shim
    controller it reads the limit of its ``primary_controller`` from the
    same block.

    Args:
        params: A parsed ``nav2_params.yaml`` tree.

    Returns:
        The limit in m/s, or ``None`` when the tree names no recognized
        controller or its limit parameter is absent.
    """
    if not isinstance(params, dict):
        return None
    ros_params = launched_params(params, "/controller_server")
    if not ros_params:
        return None
    names = ros_params.get("controller_plugins") or ["FollowPath"]
    block = ros_params.get(names[0]) if isinstance(names, list) and names else None
    if not isinstance(block, dict):
        return None
    plugin = str(block.get("plugin", ""))
    if "RotationShimController" in plugin:
        plugin = str(block.get("primary_controller", ""))
    if "DWBLocalPlanner" in plugin:
        caps = [float(block[k]) for k in ("max_vel_x", "max_speed_xy") if _is_number(block.get(k))]
        return min(caps) if caps else None
    if "MPPIController" in plugin:
        key = "vx_max"
    elif "RegulatedPurePursuitController" in plugin:
        key = "desired_linear_vel"
    else:
        return None
    value = block.get(key)
    return float(value) if _is_number(value) else None


def resolve_robot_top_speed(
    project_config: "ProjectConfig | None",
    profile: Optional[RobotProfile],
    engine: str,
) -> tuple[Optional[float], Optional[str]]:
    """Resolve the robot's commanded top speed and where it came from.

    Precedence: ``robot.top_speed_mps`` in the project config, then the
    limit derived from the effective Nav2 parameters (the user's
    ``navigation.nav2_params`` file, else the stock defaults of the ROS 2
    release *engine* runs on, Humble for Gazebo and Jazzy for Isaac, under
    the profile's overlay for *engine*), then the profile's own
    ``top_speed_mps``. When that release is not installed, the profile's
    value counts. On Isaac a robot cannot go faster than its drive's
    speed cap: the cap of the bake a custom robot's ``robot.urdf_path``
    gets, or the cap of a built-in robot's shipped asset. So without
    ``robot.top_speed_mps`` the lower of that cap and the value found
    counts.

    Args:
        project_config: The project config, or ``None`` for defaults.
        profile: The resolved robot profile, or ``None`` when none is
            available (a custom robot resolved outside a run).
        engine: Engine name selecting the profile's overlay.

    Returns:
        ``(top_speed_mps, source)`` with *source* one of
        :data:`TOP_SPEED_SOURCE_CONFIG`, :data:`TOP_SPEED_SOURCE_NAV2_PARAMS`,
        :data:`TOP_SPEED_SOURCE_PROFILE`, :data:`TOP_SPEED_SOURCE_ISAAC_BAKE`;
        ``(None, None)`` when unknown.
    """
    if project_config is not None and project_config.robot.top_speed_mps is not None:
        return project_config.robot.top_speed_mps, TOP_SPEED_SOURCE_CONFIG
    top_speed, source = _unconfigured_top_speed(project_config, profile, engine)
    cap = _isaac_drive_speed_cap(project_config, profile, engine)
    if cap is not None and (top_speed is None or cap < top_speed):
        return cap, TOP_SPEED_SOURCE_ISAAC_BAKE
    return top_speed, source


def _isaac_drive_speed_cap(
    project_config: "ProjectConfig | None",
    profile: Optional[RobotProfile],
    engine: str,
) -> Optional[float]:
    """Return the speed cap of the robot's drive on the Isaac run, or ``None``."""
    if engine != "isaac":
        return None
    bake_cap = _isaac_bake_speed_cap(project_config, engine)
    if bake_cap is not None:
        return bake_cap
    if profile is not None and profile.isaac_asset is not None:
        return profile.isaac_asset.drive_speed_cap_mps
    return None


def _isaac_bake_speed_cap(project_config: "ProjectConfig | None", engine: str) -> Optional[float]:
    """Return the speed cap the Isaac run's bake of ``robot.urdf_path`` gives the robot, or ``None``."""
    if project_config is None or engine != "isaac":
        return None
    robot_cfg = project_config.robot
    if robot_cfg.model != "custom" or robot_cfg.isaac_usd_path is not None:
        return None
    if robot_cfg.urdf_path is None:
        return None
    cap = _get_isaac_bake_speed_cap()
    return cap(robot_cfg.top_speed_mps) if cap is not None else None


# Gazebo Classic runs on Humble, and Isaac Sim's ROS 2 bridge on Jazzy.
_ENGINE_ROS_DISTROS: dict[str, str] = {"gazebo": "humble", "isaac": "jazzy"}


def _unconfigured_top_speed(
    project_config: "ProjectConfig | None",
    profile: Optional[RobotProfile],
    engine: str,
) -> tuple[Optional[float], Optional[str]]:
    """Return the top speed from the Nav2 parameters, else the profile, and its source."""
    params_path: Optional[Path] = None
    if project_config is not None:
        params_path = project_config.resolve_path(project_config.navigation.nav2_params)
    overlay = profile.nav2_overlay_for(engine) if profile is not None else None
    try:
        params = load_effective_nav2_params(params_path, overlay, _ENGINE_ROS_DISTROS.get(engine))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Nav2 params unreadable for top-speed derivation: %s", exc)
        params = None
    if params is not None:
        derived = derive_top_speed_mps(params)
        if derived is not None:
            return derived, TOP_SPEED_SOURCE_NAV2_PARAMS

    if profile is not None and profile.top_speed_mps is not None:
        return profile.top_speed_mps, TOP_SPEED_SOURCE_PROFILE
    return None, None


def resolve_costmap_robot_radius(
    project_config: "ProjectConfig | None",
    profile: Optional[RobotProfile],
    engine: str,
) -> Optional[float]:
    """Resolve the ``robot_radius`` the profile's Nav2 tune gives the global costmap.

    Args:
        project_config: The project config, or ``None`` for defaults.
        profile: The resolved robot profile, or ``None`` when none is
            available (a custom robot resolved outside a run).
        engine: Engine name selecting the profile's overlay.

    Returns:
        The radius in meters. ``None`` when the user's
        ``navigation.nav2_params`` replaces the tune, when the profile has
        no overlay for *engine*, or when the overlay sets no radius.
    """
    if profile is None:
        return None
    if project_config is not None and project_config.navigation.nav2_params is not None:
        return None
    overlay = profile.nav2_overlay_for(engine)
    if overlay is None:
        return None
    try:
        params = load_nav2_params(overlay)
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Nav2 overlay unreadable for the costmap radius: %s", exc)
        return None
    radius = launched_params(params, "/global_costmap/global_costmap").get("robot_radius")
    return float(radius) if _is_number(radius) else None


_HUMBLE_GAZEBO_MODELS: Path = Path("/opt/ros/humble/share/turtlebot3_gazebo/models")
_HUMBLE_DESCRIPTION_URDF: Path = Path("/opt/ros/humble/share/turtlebot3_description/urdf")


def _tb3_gazebo_sdf_path(model_name: str) -> Path:
    """Resolve a TB3 variant's Gazebo ``model.sdf``, ament index first.

    Args:
        model_name: ``turtlebot3_waffle`` or ``turtlebot3_burger``.

    Returns:
        The resolved SDF path, falling back to the Humble share path
        when ament cannot resolve ``turtlebot3_gazebo``.
    """
    share = ament_share("turtlebot3_gazebo")
    if share is None:
        return _HUMBLE_GAZEBO_MODELS / model_name / "model.sdf"
    return share / "models" / model_name / "model.sdf"


def _tb3_gazebo_urdf_path(model_name: str) -> Path:
    """Resolve a TB3 variant's description URDF, ament index first.

    Args:
        model_name: ``turtlebot3_waffle`` or ``turtlebot3_burger``.

    Returns:
        The resolved URDF path, falling back to the Humble share path
        when ament cannot resolve ``turtlebot3_description``.
    """
    share = ament_share("turtlebot3_description")
    if share is None:
        return _HUMBLE_DESCRIPTION_URDF / f"{model_name}.urdf"
    return share / "urdf" / f"{model_name}.urdf"


# Each TurtleBot3 variant has a hand-verified ROS USD shipped as
# simsentry-pro package data (built once, confirmed to drive forward +
# report odometry, then committed, the Carter pattern). The free
# package resolves them from simsentry-pro's install location; without
# the Pro package TB3 has no Isaac fixture.
_TB3_ISAAC_ACTION_GRAPH: str = "ActionGraph"

# Both variants' Gazebo overlays hold one shared tune, and the burger's adds
# its own velocity caps. Each variant's overlays on both engines set its own
# robot_radius and an inflation_radius above it. Each variant's Isaac overlay holds
# the same costmap and acceptance values as its Gazebo overlay, so the
# engines share one routing preference and one acceptance contract.
_TB3_NAV2_OVERLAYS: dict[str, Path] = {
    "turtlebot3_waffle": Path(__file__).parent / "nav2_params" / "turtlebot3.yaml",
    "turtlebot3_burger": Path(__file__).parent / "nav2_params" / "turtlebot3_burger.yaml",
}
_TB3_ISAAC_NAV2_OVERLAY_NAMES: dict[str, str] = {
    "turtlebot3_waffle": "turtlebot3_isaac.yaml",
    "turtlebot3_burger": "turtlebot3_burger_isaac.yaml",
}
# Each variant's rated top speed, which its shipped Isaac USD's drive clips
# commands to. The effective Nav2 params carry the same limit: each Isaac
# overlay and the burger's Gazebo overlay set it, and the waffle's Gazebo
# limit is stock's.
_TB3_TOP_SPEED_MPS: dict[str, float] = {
    "turtlebot3_waffle": 0.26,
    "turtlebot3_burger": 0.22,
}
# Without fdir1 Gazebo limits a wheel's friction along the world's axes; z is the wheel's axle.
_TB3_FRICTION_DIRECTIONS: dict[str, dict[str, tuple[float, float, float]]] = {
    "turtlebot3_waffle": {
        "wheel_left_collision": (0.0, 0.0, 1.0),
        "wheel_right_collision": (0.0, 0.0, 1.0),
    },
    "turtlebot3_burger": {},
}
# Nothing in a run reads the waffle's camera, and its software rendering takes about one CPU.
_TB3_REMOVED_SENSORS: dict[str, list[str]] = {
    "turtlebot3_waffle": ["camera"],
    "turtlebot3_burger": [],
}
# SDF's 1 kg m^2 default izz caps the turn at wheel friction; with low ixx or iyy the robot creeps.
_TB3_LINK_INERTIALS: dict[str, dict[str, LinkInertial]] = {
    "turtlebot3_waffle": {
        name: LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 0.001))
        for name in ("base_footprint", "imu_link", "camera_link")
    },
    "turtlebot3_burger": {},
}
# Each variant's outline as derive_urdf_outline reads it from the shipped
# URDF: the convex hull of the chassis box, wheels, casters, lidar and
# camera collisions in base_link, and the lidar at the base_scan joint.
# Constants because the URDF is only on disk where ROS is installed.
_TB3_OUTLINES: dict[str, RobotOutline] = {
    "turtlebot3_waffle": RobotOutline(
        footprint=[
            (-0.197, -0.133),
            (-0.0336, -0.153),
            (0.0336, -0.153),
            (0.069, -0.133),
            (0.073, -0.066),
            (0.073, 0.066),
            (0.069, 0.133),
            (0.0336, 0.153),
            (-0.0336, 0.153),
            (-0.197, 0.133),
        ],
        footprint_source=OUTLINE_SOURCE_PROFILE,
        scan_offset=ScanOffset(x=-0.064, y=0.0, yaw=0.0, frame="base_scan"),
        scan_offset_source=OUTLINE_SOURCE_PROFILE,
    ),
    "turtlebot3_burger": RobotOutline(
        footprint=[
            (-0.102, -0.07),
            (-0.0336, -0.089),
            (0.0336, -0.089),
            (0.038, -0.07),
            (0.0391, 0.0),
            (0.038, 0.07),
            (0.0336, 0.089),
            (-0.0336, 0.089),
            (-0.102, 0.07),
        ],
        footprint_source=OUTLINE_SOURCE_PROFILE,
        scan_offset=ScanOffset(x=-0.032, y=0.0, yaw=0.0, frame="base_scan"),
        scan_offset_source=OUTLINE_SOURCE_PROFILE,
    ),
}


def _tb3_isaac_asset(model_name: str) -> Optional[IsaacAssetConfig]:
    """Build the Isaac asset config for a TB3 variant from its Pro-shipped USD.

    Args:
        model_name: ``turtlebot3_waffle`` or ``turtlebot3_burger``.

    Returns:
        The asset config pointing at the Pro-shipped
        ``robot_assets/<model_name>_ros.usd``, or ``None`` when
        ``simsentry-pro`` (which ships the USD) is not installed or the
        USD is absent.
    """
    try:
        import importlib.util

        spec = importlib.util.find_spec("simsentry_pro")
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None:
        return None
    usd_path = Path(spec.origin).parent / "robot_assets" / f"{model_name}_ros.usd"
    # An importable simsentry_pro is not proof the USD is on disk: the public-PyPI
    # placeholder imports and ships no assets.
    if not usd_path.is_file():
        return None
    return IsaacAssetConfig(
        usd_url_or_path=str(usd_path),
        camera_helper_paths=(),
        action_graph_path=_TB3_ISAAC_ACTION_GRAPH,
        drive_speed_cap_mps=_TB3_TOP_SPEED_MPS[model_name],
    )


def _tb3_isaac_nav2_overlay(model_name: str) -> Optional[Path]:
    """Resolve a TB3 variant's Isaac Nav2 overlay shipped as ``simsentry-pro`` package data.

    Args:
        model_name: The TB3 variant's profile name.

    Returns:
        Path to the variant's overlay under ``simsentry_pro/nav2_params/``,
        or ``None`` when ``simsentry-pro`` is not installed (no Isaac path
        without it) or the file is absent.
    """
    try:
        import importlib.util

        spec = importlib.util.find_spec("simsentry_pro")
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None:
        return None
    overlay = Path(spec.origin).parent / "nav2_params" / _TB3_ISAAC_NAV2_OVERLAY_NAMES[model_name]
    return overlay if overlay.is_file() else None


def _build_builtin_profiles() -> dict[str, RobotProfile]:
    """Construct the built-in profile registry.

    Wrapped in a function so that pydantic validation runs at module
    import time but the dict is built once and cached in
    :data:`BUILTIN_ROBOT_PROFILES`.
    """
    profiles: dict[str, RobotProfile] = {}
    for variant in ("waffle", "burger"):
        model_name = f"turtlebot3_{variant}"
        profiles[model_name] = RobotProfile(
            model_name=model_name,
            isaac_asset=_tb3_isaac_asset(model_name),
            gazebo_asset=GazeboAssetConfig(
                sdf_path=_tb3_gazebo_sdf_path(model_name),
                urdf_path=_tb3_gazebo_urdf_path(model_name),
                friction_directions=_TB3_FRICTION_DIRECTIONS[model_name],
                link_inertials=_TB3_LINK_INERTIALS[model_name],
                removed_sensors=_TB3_REMOVED_SENSORS[model_name],
            ),
            # Both engines share the TB3 costmap tune (0.40 m inflation)
            # so narrow-aisle routes match across engines; the Isaac
            # overlay adds MPPI keys on top of the same inflation
            # and obstacle range. Keep-out zone seeds do not depend on the tune.
            # Their zones feed the planner via the keepout filter.
            nav2_params_overlay=_TB3_NAV2_OVERLAYS[model_name],
            isaac_nav2_params_overlay=_tb3_isaac_nav2_overlay(model_name),
            top_speed_mps=_TB3_TOP_SPEED_MPS[model_name],
            outline=_TB3_OUTLINES[model_name],
        )
    return profiles


BUILTIN_ROBOT_PROFILES: dict[str, RobotProfile] = _build_builtin_profiles()


def _get_extension_profiles() -> dict[str, RobotProfile]:
    """Return extension robot profiles contributed by ``simsentry-pro``.

    Returns an empty dict when the Pro package is not installed.
    Mirrors the discovery shape used elsewhere in the free package
    (``_get_isaac_adapter``, ``_get_actor_injector``, ...).
    """
    try:
        from simsentry_pro.robots import get_extension_profiles
    except ImportError:
        return {}
    return get_extension_profiles()


def _get_isaac_urdf_to_usd_converter():
    """Return the Pro URDF→USD converter, or ``None`` when Pro is absent.

    Lazy import so the free package never references ``simsentry_pro``
    at module load.

    Returns:
        The ``convert_urdf_to_usd`` callable, or ``None`` if
        ``simsentry-pro`` is not installed.
    """
    try:
        from simsentry_pro.byos.urdf_to_usd import convert_urdf_to_usd
    except ModuleNotFoundError:
        return None
    return convert_urdf_to_usd


def _get_isaac_bake_speed_cap():
    """Return the Pro rule for the Isaac bake's speed cap, or ``None`` when Pro is absent.

    Returns:
        The ``bake_speed_cap_mps`` callable, or ``None`` if
        ``simsentry-pro`` is not installed.
    """
    try:
        from simsentry_pro.byos.urdf_to_usd import bake_speed_cap_mps
    except ModuleNotFoundError:
        return None
    return bake_speed_cap_mps


def _get_isaac_usd_outline_deriver():
    """Return the Pro USD outline reader, or ``None`` when Pro is absent.

    Returns:
        The ``derive_usd_outline`` callable, or ``None`` if
        ``simsentry-pro`` is not installed.
    """
    try:
        from simsentry_pro.byos.usd_outline import derive_usd_outline
    except ModuleNotFoundError:
        return None
    return derive_usd_outline


def resolve_robot_profile(model_name: str) -> RobotProfile:
    """Resolve a configured robot model name to its :class:`RobotProfile`.

    Lookup order: built-in registry, then Pro extension profiles.

    Args:
        model_name: The robot model from ``simsentry.yaml``
            (``robot.model``) or the ``--robot`` flag.

    Returns:
        The matching :class:`RobotProfile`.

    Raises:
        ValueError: If no built-in or extension profile matches.
    """
    if model_name in BUILTIN_ROBOT_PROFILES:
        return BUILTIN_ROBOT_PROFILES[model_name]
    extension = _get_extension_profiles()
    if model_name in extension:
        return extension[model_name]
    available = sorted(BUILTIN_ROBOT_PROFILES) + sorted(extension)
    raise ValueError(f"Unknown robot model {model_name!r}. Available profiles: {available}")


def robot_engines(project_config: "ProjectConfig") -> tuple[str, ...]:
    """Return the engines the robot under test can run on.

    A built-in or Pro robot runs where its profile has an asset. A custom
    robot runs on Gazebo with ``robot.urdf_path``, and on Isaac with
    ``robot.isaac_usd_path`` or ``robot.urdf_path``.

    Args:
        project_config: The loaded project config (``--robot`` already applied).

    Returns:
        The engine names in ``("gazebo", "isaac")`` order. Empty for a
        custom robot with neither path set.

    Raises:
        ValueError: If the robot model is not a known profile.
    """
    robot_cfg = project_config.robot
    if robot_cfg.model == "custom":
        on_gazebo = robot_cfg.urdf_path is not None
        on_isaac = robot_cfg.isaac_usd_path is not None or robot_cfg.urdf_path is not None
    else:
        profile = resolve_robot_profile(robot_cfg.model)
        on_gazebo = profile.gazebo_asset is not None
        on_isaac = profile.isaac_asset is not None
    return tuple(engine for engine, runs in (("gazebo", on_gazebo), ("isaac", on_isaac)) if runs)


def resolve_robot_outline(
    project_config: "ProjectConfig",
    usd_outline: Optional[RobotOutline] = None,
) -> Optional[RobotOutline]:
    """Return the robot under test's outline without preparing its simulator assets.

    The same precedence a run applies: the ``simsentry.yaml`` override, then
    the robot's own description, then the built-in profile's constants. The
    description is the URDF, read here, or on the Isaac engine the USD named
    by ``robot.isaac_usd_path``, whose measurement the caller passes in.

    Args:
        project_config: The loaded project config (``--robot`` already applied).
        usd_outline: The outline measured from the custom robot's USD, or
            ``None`` when the asset was not measured.

    Returns:
        The outline, or ``None`` when no source supplies one.

    Raises:
        ValueError: On a robot model that is neither ``custom`` nor a known profile.
        UnreadableMeshError: If the outline needs a URDF collision mesh that
            cannot be read.
    """
    robot_cfg = project_config.robot
    derived: Optional[RobotOutline] = None
    profile_outline: Optional[RobotOutline] = None

    if robot_cfg.model != "custom":
        profile_outline = resolve_robot_profile(robot_cfg.model).outline
    elif project_config.engine == "isaac" and robot_cfg.isaac_usd_path is not None:
        derived = usd_outline
    else:
        urdf_path = project_config.resolve_path(robot_cfg.urdf_path)
        if urdf_path is not None and Path(urdf_path).is_file():
            derived = derive_urdf_outline(Path(urdf_path).resolve(), footprint=robot_cfg.footprint)

    return merge_outline(robot_cfg.footprint, robot_cfg.scan_offset, derived, profile_outline)


def resolve_isaac_usd_ref(raw: str, config_dir: Path) -> str:
    """Normalize a BYOS ``isaac_usd_path`` value (URL / absolute path / relative path) for the runtime adapter.

    Args:
        raw: The value the user wrote in ``simsentry.yaml``.
        config_dir: The config file's parent directory.

    Returns:
        The normalized asset reference string.
    """
    if raw.startswith(USD_URL_SCHEMES):
        return raw
    p = Path(raw)
    if p.is_absolute():
        return raw
    return str((config_dir / p).resolve())


def combine_mesh_refusals(
    outline_refusal: Optional[UnreadableMeshError],
    spawn_meshes: Sequence[UnreadableMesh],
    *,
    spawn_height_measured: bool,
    mesh_folders: Sequence[Path],
) -> MissingMeshError | UnreadableMeshError | None:
    """Return the one refusal a Gazebo run raises for the robot's collision meshes.

    Args:
        outline_refusal: The outline's refusal, or ``None`` when the outline
            needs no mesh that cannot be read.
        spawn_meshes: The collision meshes of the robot's SDF that cannot be
            read. Empty on another engine.
        spawn_height_measured: Whether the spawn height is measured from the
            SDF's collisions, which it is when ``robot.spawn_z_offset`` is
            unset.
        mesh_folders: The folders a relative mesh path of the SDF is looked
            up in, in order.

    Returns:
        A :class:`MissingMeshError` when Gazebo cannot find one of
        *spawn_meshes*, whatever ``simsentry.yaml`` sets. Otherwise the
        refusal naming every mesh and every field that replaces a
        measurement, or ``None`` when nothing is refused. A spawn-height mesh
        the outline's refusal already names is named once, and a
        ``package://`` and a ``model://`` reference to one file count as one.
    """
    missing = meshes_gazebo_cannot_find(spawn_meshes, mesh_folders)
    if missing:
        return MissingMeshError(missing)
    meshes = list(outline_refusal.meshes) if outline_refusal is not None else []
    fields = list(outline_refusal.fields) if outline_refusal is not None else []
    if spawn_meshes and spawn_height_measured:
        fields.append("robot.spawn_z_offset")
        named = {gazebo_mesh_reference(mesh.reference) for mesh in meshes}
        meshes.extend(
            mesh for mesh in spawn_meshes if gazebo_mesh_reference(mesh.reference) not in named
        )
    return UnreadableMeshError(meshes, fields) if fields else None


def materialize_custom_profile(
    project_config: "ProjectConfig",
    *,
    engine: str,
    sdf_output_dir: Path | None = None,
) -> RobotProfile:
    """Build a :class:`RobotProfile` from a ``robot.model == 'custom'`` project config for the given engine.

    Args:
        project_config: A loaded project config whose ``robot.model``
            is ``"custom"``.
        engine: Simulation engine the profile will run on
            (``"gazebo"`` or ``"isaac"``).
        sdf_output_dir: Directory for the generated SDF on the gazebo
            URDF→SDF path. ``None`` writes to the shared default; a
            per-worker work dir keeps a concurrent pool's conversions
            from racing on one shared path.

    Returns:
        A :class:`RobotProfile` named ``"custom"`` with engine-relevant
        sub-configs populated.

    Raises:
        ValueError: If ``robot.model != "custom"``, ``engine`` is not
            recognized, a required field for the chosen engine is
            missing, or the Isaac bake of ``robot.urdf_path`` finds a value
            it needs missing from the URDF.
        UrlReferenceError: If the URDF the run converts, or the SDF a
            Gazebo run spawns, names a file by URL.
        ConversionDownloadError: If the URDF conversion downloads a model,
            or cannot download one, that a model the URDF includes names by
            URL.
        MissingMeshError: If Gazebo would not find the file of a collision
            mesh.
        UnreadableMeshError: If the outline or the Gazebo spawn height
            needs a collision mesh that cannot be read, and
            ``simsentry.yaml`` does not replace it. It names every field
            that does.
        FileNotFoundError: If a referenced URDF cannot be found on disk
            during the URDF→SDF (gazebo) or URDF→USD (isaac) conversion.
        RuntimeError: If the URDF→SDF or URDF→USD conversion fails, or
            if ``simsentry-pro`` is required for an Isaac URDF
            conversion but is not installed.
    """
    robot_cfg = project_config.robot
    if robot_cfg.model != "custom":
        raise ValueError(
            f"materialize_custom_profile requires robot.model == 'custom' (got {robot_cfg.model!r})"
        )

    collision = CollisionConfig(exclude_links=list(robot_cfg.contact_exclude_links))
    # A config that sets both outline parts never needs the description read.
    derive_outline = robot_cfg.footprint is None or robot_cfg.scan_offset is None
    derived_outline: Optional[RobotOutline] = None

    if engine == "isaac":
        if robot_cfg.isaac_usd_path is not None:
            usd_ref = resolve_isaac_usd_ref(robot_cfg.isaac_usd_path, project_config._config_dir)
            usd_outline_deriver = _get_isaac_usd_outline_deriver() if derive_outline else None
            if usd_outline_deriver is not None:
                derived_outline = usd_outline_deriver(usd_ref, robot_cfg.base_frame)
        elif robot_cfg.urdf_path is not None:
            urdf_path = project_config.resolve_path(robot_cfg.urdf_path)
            assert urdf_path is not None
            resolved_urdf = Path(urdf_path).resolve()
            if not resolved_urdf.is_file():
                raise FileNotFoundError(
                    f"Custom robot URDF not found at {resolved_urdf}. "
                    "Check the 'robot.urdf_path' value in simsentry.yaml."
                )
            if derive_outline:
                derived_outline = derive_urdf_outline(resolved_urdf, footprint=robot_cfg.footprint)
            converter = _get_isaac_urdf_to_usd_converter()
            if converter is None:
                raise RuntimeError(
                    "robot.urdf_path on engine='isaac' requires "
                    "simsentry-pro to be installed (URDF→USD conversion "
                    "ships in the Pro package)."
                )
            converted_usd = converter(
                resolved_urdf,
                base_frame=robot_cfg.base_frame,
                top_speed_mps=robot_cfg.top_speed_mps,
            )
            usd_ref = str(Path(converted_usd).resolve())
        else:
            raise ValueError(
                "robot.model == 'custom' on engine='isaac' requires "
                "robot.isaac_usd_path or robot.urdf_path."
            )
        isaac_asset = IsaacAssetConfig(
            usd_url_or_path=usd_ref,
            chassis_link_name=robot_cfg.base_frame,
            base_frame=robot_cfg.base_frame,
        )
        return RobotProfile(
            model_name="custom",
            isaac_asset=isaac_asset,
            gazebo_asset=None,
            collision=collision,
            outline=merge_outline(
                robot_cfg.footprint, robot_cfg.scan_offset, derived_outline, None
            ),
        )

    if engine == "gazebo":
        # robot_state_publisher needs the URDF to publish the static TF
        # tree Nav2's costmaps depend on; an SDF alone cannot satisfy it.
        urdf_path = project_config.resolve_path(robot_cfg.urdf_path)
        if urdf_path is None:
            raise ValueError(
                "robot.model == 'custom' on engine='gazebo' requires "
                "robot.urdf_path in simsentry.yaml. robot.sdf_path is an "
                "optional spawn override, not a replacement: Nav2's "
                "costmaps need the static TF tree robot_state_publisher "
                "derives from the URDF."
            )
        resolved_urdf = Path(urdf_path).resolve()
        if not resolved_urdf.is_file():
            raise FileNotFoundError(
                f"Custom robot URDF not found at {resolved_urdf}. "
                "Check the 'robot.urdf_path' value in simsentry.yaml."
            )
        # Checked here, not just in urdf_to_sdf: with sdf_path set the
        # conversion is skipped, but robot_state_publisher still consumes
        # the URDF and would fail much later with an opaque parser error.
        ensure_plain_urdf(resolved_urdf)
        from simsentry.adapters.gazebo import (
            collision_extents,
            sdf_url_references,
            spawn_mesh_folders,
            urdf_to_sdf,
        )

        sdf_path = project_config.resolve_path(robot_cfg.sdf_path)
        if sdf_path is None:
            urdf_urls = urdf_url_references(resolved_urdf)
            if urdf_urls:
                raise UrlReferenceError(urdf_urls)
            sdf_path = urdf_to_sdf(resolved_urdf, output_dir=sdf_output_dir)
        gazebo_asset = GazeboAssetConfig(
            sdf_path=Path(sdf_path).resolve(),
            urdf_path=resolved_urdf,
        )
        url_references = sdf_url_references(gazebo_asset.sdf_path)
        if url_references:
            raise UrlReferenceError(url_references)
        outline_refusal: Optional[UnreadableMeshError] = None
        if derive_outline:
            try:
                derived_outline = derive_urdf_outline(resolved_urdf, footprint=robot_cfg.footprint)
            except UnreadableMeshError as exc:
                outline_refusal = exc
        mesh_folders = spawn_mesh_folders(gazebo_asset)
        spawn_meshes = collision_extents(gazebo_asset.sdf_path, mesh_folders).unreadable_meshes
        refusal = combine_mesh_refusals(
            outline_refusal,
            spawn_meshes,
            spawn_height_measured=robot_cfg.spawn_z_offset is None,
            mesh_folders=mesh_folders,
        )
        if refusal is not None:
            raise refusal
        return RobotProfile(
            model_name="custom",
            isaac_asset=None,
            gazebo_asset=gazebo_asset,
            collision=collision,
            spawn_z_offset=robot_cfg.spawn_z_offset,
            outline=merge_outline(
                robot_cfg.footprint, robot_cfg.scan_offset, derived_outline, None
            ),
        )

    raise ValueError(f"Unknown engine {engine!r}. Supported: 'gazebo', 'isaac'.")
