# SPDX-License-Identifier: MIT
"""Nav2 adapter for SimSentry: navigation stack launch and goal management.

Provides subprocess-based helpers to launch the Nav2 navigation stack,
wait for AMCL to localize, send navigation goals, and tear down the
stack cleanly. Mirrors the subprocess-driven
approach used in the Gazebo adapter to keep the dependency footprint
minimal and avoid ``rclpy`` in CI.

Nav2 runs on a pre-built map (``map_yaml``) served by ``map_server``, with
AMCL localizing against it.

Typical usage from the runner::

    proc = launch_nav2(map_yaml=map_result.yaml_path)
    try:
        wait_for_localization(x=-2.0, y=-0.5, yaw=0.0)
        result = send_nav_goal(x=1.0, y=0.0, yaw=0.0)
    finally:
        kill_nav2(proc)
"""

from __future__ import annotations

import copy
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeGuard

import defusedxml.ElementTree as DET
import yaml
from defusedxml import DefusedXmlException
from pydantic import BaseModel

from simsentry.adapters.process_group import (
    exit_status_text,
    last_output_line,
    popen_session_leader,
    read_log_tail,
    release_exited_session_leader,
    ros2_run_exit_text,
    run_command,
    strip_color_codes,
    subprocess_environment,
    terminate_process_group,
)
from simsentry.adapters.ros2_graph import CALL_INTERRUPT_GRACE_S, NO_DAEMON_FLAG
from simsentry.eval.localization import AmclPose
from simsentry.eval.nav2_log import (
    BRINGUP_ABORT_MARKER,
    GOAL_START_MARKER,
    HeartbeatLoss,
    describe_launch_end,
    find_heartbeat_loss,
    first_error_line,
    resource_failure_line,
)
from simsentry.eval.gates import SPEED_MASK_STEP_MPS

if TYPE_CHECKING:
    from collections.abc import Callable

    from simsentry.robot_profile import RobotProfile

logger = logging.getLogger(__name__)


class _LiteralStr(str):
    """String subclass that forces PyYAML to use literal block scalar (|).

    Without this, ``yaml.dump`` encodes multi-line strings (like URDFs)
    as double-quoted scalars with ``\\n`` escapes, which
    ``rcl_yaml_param_parser`` fails to decode for large XML payloads.
    """


def _literal_representer(dumper: yaml.Dumper, data: _LiteralStr) -> yaml.Node:
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")


yaml.add_representer(_LiteralStr, _literal_representer)

# Includes nav2_bringup's bringup_launch.py with LaunchContext's cache of its locals behind a lock.
NAV2_LAUNCH_FILE: Path = Path(__file__).parent.parent / "nav2_launch" / "bringup_launch.py"

# The launch file logs a line with this text when it sets no lock around that cache.
NAV2_LAUNCH_LOCK_NOT_SET_MARKER: str = "set no lock around LaunchContext's cache of its locals"

# The tree bt_navigator declares for navigate_to_pose when its params name none.
NAV2_DEFAULT_BEHAVIOR_TREE: str = "navigate_to_pose_w_replanning_and_recovery.xml"


def ament_share(package: str) -> Path | None:
    """Return a ROS 2 package's share folder from the ament index.

    Args:
        package: ROS 2 package name.

    Returns:
        The package's share folder, or ``None`` when ament is not
        importable or the package is not indexed.
    """
    # Later runs import the same ROS modules, so this import writes no bytecode beside them.
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    except ImportError:
        return None
    finally:
        sys.dont_write_bytecode = saved
    try:
        return Path(get_package_share_directory(package))
    except PackageNotFoundError:
        return None


def _resolve_nav2_default_params() -> Path:
    """Locate ``nav2_bringup/params/nav2_params.yaml``.

    Returns:
        Absolute path to the stock Nav2 params file.

    Raises:
        FileNotFoundError: If neither ``ament_index_python`` nor the
            stock Jazzy install path resolves to a real file.
    """
    share = ament_share("nav2_bringup")
    if share is not None and (share / "params" / "nav2_params.yaml").is_file():
        return share / "params" / "nav2_params.yaml"

    fallback = Path("/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml")
    if fallback.is_file():
        return fallback

    raise FileNotFoundError(
        "Could not locate nav2_bringup's default nav2_params.yaml. "
        "Tried ament_index_python and /opt/ros/jazzy/share/nav2_bringup/params/."
    )


_ROS_INSTALL_ROOT: Path = Path("/opt/ros")


def _release_nav2_default_params(distro: str) -> Path | None:
    """Locate the stock ``nav2_params.yaml`` of one ROS 2 release.

    Args:
        distro: The ROS 2 release name, such as ``"humble"``.

    Returns:
        The sourced release's file when *distro* is the release sourced,
        else the file under ``/opt/ros/<distro>``. ``None`` when that
        release's ``nav2_bringup`` is not installed.
    """
    if os.environ.get("ROS_DISTRO") == distro:
        share = ament_share("nav2_bringup")
        if share is not None and (share / "params" / "nav2_params.yaml").is_file():
            return share / "params" / "nav2_params.yaml"
    candidate = (
        _ROS_INSTALL_ROOT / distro / "share" / "nav2_bringup" / "params" / "nav2_params.yaml"
    )
    return candidate if candidate.is_file() else None


def _resolve_nav2_default_behavior_tree() -> Path | None:
    """Return ``bt_navigator``'s own ``navigate_to_pose`` tree, or ``None`` when not installed."""
    share = ament_share("nav2_bt_navigator")
    if share is not None and (share / "behavior_trees" / NAV2_DEFAULT_BEHAVIOR_TREE).is_file():
        return share / "behavior_trees" / NAV2_DEFAULT_BEHAVIOR_TREE
    fallback = Path("/opt/ros/jazzy/share/nav2_bt_navigator/behavior_trees") / (
        NAV2_DEFAULT_BEHAVIOR_TREE
    )
    return fallback if fallback.is_file() else None


def launched_behavior_tree(params_path: Path) -> Path | None:
    """Return the ``navigate_to_pose`` behavior tree a launched Nav2 params file drives.

    Args:
        params_path: The params file the Nav2 launch received.

    Returns:
        The tree ``bt_navigator.default_nav_to_pose_bt_xml`` names, else
        ``bt_navigator``'s own default tree. ``None`` when the params file
        cannot be read or the tree is not a file on this host.
    """
    try:
        data = load_nav2_params(Path(params_path))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s for its behavior tree: %s", params_path, exc)
        return None
    named = launched_param(data, "/bt_navigator", "default_nav_to_pose_bt_xml", None)
    if not named:
        return _resolve_nav2_default_behavior_tree()
    tree = Path(str(named))
    if not tree.is_file():
        logger.warning(
            "bt_navigator's default_nav_to_pose_bt_xml in the Nav2 params is %s, which is not a "
            "file on this host",
            tree,
        )
        return None
    return tree


def _deep_merge(base: dict, overlay: dict) -> dict:
    """Recursively merge *overlay* onto *base*.

    Both inputs must be plain ``dict``s. When both sides hold a dict
    at the same key, recurse; otherwise the overlay value replaces the
    base value. *base* is not mutated.
    """
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_effective_nav2_params(
    params_path: Path | None,
    overlay_path: Path | None,
    distro: str | None,
) -> dict | None:
    """Return the Nav2 parameter tree a run starts from, or ``None``.

    Args:
        params_path: The user's complete ``nav2_params.yaml``. When set,
            this file is the whole tree, and no overlay is merged onto
            it. The keys a run writes over it at launch are not applied
            here.
        overlay_path: The robot profile's overlay, deep-merged onto the
            stock defaults of *distro* when *params_path* is unset.
        distro: The ROS 2 release the run launches Nav2 from, or ``None``
            when it is not known.

    Returns:
        The parsed tree, or ``None`` when no user file is given and the
        stock defaults of *distro* are not installed.

    Raises:
        OSError: If a named file cannot be read.
        yaml.YAMLError: If a file is not valid YAML.
    """
    if params_path is not None:
        return load_nav2_params(Path(params_path))
    base_path = _release_nav2_default_params(distro) if distro is not None else None
    if base_path is None:
        return None
    base = load_nav2_params(base_path)
    if overlay_path is None:
        return base
    return _deep_merge(base, load_nav2_params(Path(overlay_path)))


def _build_profile_overlay_params(
    overlay_path: Path,
    output_path: Path,
) -> Path:
    """Deep-merge a robot-profile overlay onto nav2_bringup's stock defaults.

    Args:
        overlay_path: YAML file with the robot-specific overlay.
        output_path: Destination for the merged YAML.

    Returns:
        *output_path*, after writing.

    Raises:
        FileNotFoundError: If *overlay_path* does not exist.
    """
    overlay_path = Path(overlay_path)
    if not overlay_path.is_file():
        raise FileNotFoundError(f"Nav2 params overlay not found: {overlay_path}")
    base_path = _resolve_nav2_default_params()
    merged = _deep_merge(load_nav2_params(base_path), load_nav2_params(overlay_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.dump(merged, default_flow_style=False),
        encoding="utf-8",
    )
    return output_path


_BASE_FRAME_NODES: tuple[str, ...] = ("amcl", "collision_monitor")
_COSTMAPS: tuple[str, ...] = ("global_costmap", "local_costmap")
_COSTMAP_FQNS: frozenset[str] = frozenset(f"/{name}/{name}" for name in _COSTMAPS)
# The nodes bringup_launch.py starts with slam:=False on Nav2 1.1.20 (Humble) and 1.3.13 (Jazzy).
NAV2_BRINGUP_NODES: frozenset[str] = frozenset(
    {
        "/amcl",
        "/behavior_server",
        "/bt_navigator",
        "/bt_navigator_navigate_through_poses_rclcpp_node",
        "/bt_navigator_navigate_to_pose_rclcpp_node",
        "/collision_monitor",
        "/controller_server",
        "/docking_server",
        "/global_costmap/global_costmap",
        "/lifecycle_manager_localization",
        "/lifecycle_manager_navigation",
        "/local_costmap/local_costmap",
        "/map_server",
        "/nav2_container",
        "/planner_server",
        "/route_server",
        "/smoother_server",
        "/velocity_smoother",
        "/waypoint_follower",
    }
)
COSTMAP_TRANSFORM_TOLERANCE_S = 10.0
NAV2_INITIAL_TRANSFORM_TIMEOUT_S = 60.0  # Nav2's own default on each costmap.
# A costmap that activates before its first /clock sample counts its timeout from sim time 0.
COSTMAP_GRACE_AFTER_LAUNCH_S = 20.0  # 1.6 times the longest measured time to a first transform.
# Humble's costmap waits for its first transform with no deadline.
_NO_ACTIVATION_DEADLINE_DISTROS: frozenset[str] = frozenset({"humble"})

# The behavior tree reads a server's acknowledgment window on the sim clock, which
# moves in steps of 33 to 100 ms, so Nav2's stock 20 ms can run out after one step.
BT_SERVER_TIMEOUT_MIN_MS = 1000  # About eight times the slowest reply seen under load (124 ms).


class Nav2ParamsNameError(yaml.YAMLError):
    """A Nav2 params file names its nodes in a way the run cannot launch."""


def _join_node_name(joined: str, name: str) -> str:
    """Return *joined* extended by *name* the way rcl joins the names above a block."""
    if not joined or joined.endswith("/"):
        return joined + name
    return f"{joined}/{name}"


def _nested(tree: dict, names: list[str]) -> dict:
    """Return the mapping at *names* under *tree*, creating each level that is missing."""
    for name in names:
        if not isinstance(tree.get(name), dict):
            tree[name] = {}
        tree = tree[name]
    return tree


class _ParamsBlock(BaseModel):
    """One ``ros__parameters`` block of a Nav2 params tree.

    Attributes:
        path: The keys from the top of the tree to the mapping that holds the block.
        rcl_name: The node name rcl joins from *path*.
        launch_ros_name: The node name launch_ros joins from *path*, with no leading slash.
        launch_ros_reads: Whether launch_ros reads the block. It stops reading a
            mapping at that mapping's own ``ros__parameters``.
        params: The block's parameters.
    """

    model_config = {"extra": "forbid"}

    path: tuple[str, ...]
    rcl_name: str
    launch_ros_name: str
    launch_ros_reads: bool
    params: dict


def _rclcpp_name(rcl_name: str) -> str:
    """Return *rcl_name* with the one leading slash rclcpp gives a name before matching it."""
    return rcl_name if rcl_name.startswith("/") else f"/{rcl_name}"


def _name_matches(pattern: str, node_fqn: str) -> bool:
    """Return whether the block name *pattern* names *node_fqn*, as rclcpp and launch_ros match."""
    return re.fullmatch(pattern.replace("/*", r"(/\w+)"), node_fqn) is not None


def _params_blocks(params: dict) -> list[_ParamsBlock]:
    """Return every ``ros__parameters`` block of *params* in the order rcl reads them."""
    blocks: list[_ParamsBlock] = []

    def walk(tree: dict, path: tuple[str, ...], launch_ros_reads: bool) -> None:
        # nav2_bringup launches a copy written with sorted keys, which the loaders read in order.
        for key in sorted(tree, key=str):
            value = tree[key]
            if not isinstance(value, dict):
                continue
            if key != "ros__parameters":
                walk(value, (*path, str(key)), launch_ros_reads)
                continue
            rcl_name = ""
            for name in path:
                rcl_name = _join_node_name(rcl_name, name)
            blocks.append(
                _ParamsBlock(
                    path=path,
                    rcl_name=rcl_name,
                    launch_ros_name="/".join(name.lstrip("/") for name in path),
                    launch_ros_reads=launch_ros_reads,
                    params=value,
                )
            )
            launch_ros_reads = False

    walk(params, (), True)
    return blocks


def _namespaced_node(block: _ParamsBlock) -> str | None:
    """Return the node of the run *block* names under a namespace, or ``None``."""
    name = _rclcpp_name(block.rcl_name)
    if any(_name_matches(name, node) for node in NAV2_BRINGUP_NODES):
        return None
    names = [part for part in name.split("/") if part]
    for start in range(1, len(names)):
        unprefixed = "/" + "/".join(names[start:])
        if any(_name_matches(unprefixed, node) for node in NAV2_BRINGUP_NODES):
            return unprefixed
    return None


def check_nav2_node_names(params: dict) -> None:
    """Refuse a Nav2 params tree whose node names the run cannot launch.

    Args:
        params: A parsed Nav2 params tree.

    Raises:
        Nav2ParamsNameError: If a node name has a repeated or trailing slash,
            which ROS 2 refuses, or a block names a node of the run, or a
            wildcard, under a namespace, so it reaches no node.
    """
    namespaced: list[tuple[str, str]] = []
    for block in _params_blocks(params):
        if "//" in block.rcl_name or block.rcl_name.endswith("/"):
            raise Nav2ParamsNameError(
                f"node name {block.rcl_name!r} has a repeated or trailing slash, and ROS 2 "
                "rejects a params file that contains one. Write the node name the way "
                "`ros2 node list` prints it."
            )
        node = _namespaced_node(block)
        if node is not None:
            namespaced.append((block.rcl_name, node))
    if namespaced:
        name, node = namespaced[0]
        more = len(namespaced) - 1
        raise Nav2ParamsNameError(
            f"block {name!r} names {node!r} under a namespace. The run starts every Nav2 node "
            "with no namespace, so the block applies to no node. `ros2 param dump` writes the "
            f"nodes of a robot under a namespace this way. Rename the block to {node!r}."
            + (f" {more} more blocks name nodes under a namespace." if more else "")
        )


def load_nav2_params(path: Path) -> dict:
    """Return a Nav2 params file as a tree, with every block as the file names it.

    Args:
        path: The params file.

    Returns:
        The parsed tree, empty when the file holds no mapping.

    Raises:
        OSError: If the file cannot be read.
        yaml.YAMLError: If the file is not valid YAML, or names its nodes in
            a way the run cannot launch (:class:`Nav2ParamsNameError`).
    """
    tree = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tree, dict):
        return {}
    check_nav2_node_names(tree)
    return tree


def nav2_params_name_error(path: Path | None) -> str | None:
    """Return why the run cannot launch the node names in the params file at *path*, or ``None``."""
    if path is None:
        return None
    try:
        load_nav2_params(path)
    except Nav2ParamsNameError as exc:
        return f"Nav2 params file {path}: {exc}"
    except (OSError, yaml.YAMLError):
        return None
    return None


def launched_params(params: dict, node_fqn: str) -> dict:
    """Return the parameters a Nav2 node loads from a params tree.

    The tree is read the way the loaders read the copy nav2_bringup launches,
    whose keys are sorted. In a block's name ``*`` stands for one name and
    ``**`` for any number of them. A costmap takes nested parameters from every
    block that names it, key by key. Any other node takes a top-level key whole
    from the last block launch_ros applies, and launch_ros applies the node's
    own block last.

    Args:
        params: A tree from :func:`load_nav2_params`.
        node_fqn: The node's full name, such as ``/local_costmap/local_costmap``.

    Returns:
        The node's parameters, empty when no block names the node.
    """
    blocks = _params_blocks(params)
    loaded: dict = {}
    if node_fqn in _COSTMAP_FQNS:
        # rcl keeps one entry per name as spelled, in the order each name first appears.
        entries: dict[str, dict] = {}
        for block in blocks:
            entries[block.rcl_name] = _deep_merge(entries.get(block.rcl_name, {}), block.params)
        for rcl_name, entry in entries.items():
            if _name_matches(_rclcpp_name(rcl_name), node_fqn):
                loaded = _deep_merge(loaded, entry)
        return loaded
    # launch_ros keeps the last block of each name, at the place the name first appears.
    named: dict[str, dict] = {}
    for block in blocks:
        if block.launch_ros_reads:
            named[block.launch_ros_name] = block.params
    for name, block_params in named.items():
        if _name_matches(f"/{name}", node_fqn):
            loaded.update(block_params)
    loaded.update(named.get(node_fqn.lstrip("/"), {}))
    return loaded


def launched_param(params: dict, node_fqn: str, key: str, default: object) -> object:
    """Return the value *node_fqn* loads for *key* from *params*, or *default* when unset."""
    return launched_params(params, node_fqn).get(key, default)


# SimpleGoalChecker declares xy_goal_tolerance at 0.25 m on Humble and on Jazzy.
NAV2_DEFAULT_XY_GOAL_TOLERANCE_M: float = 0.25
_NAV2_DEFAULT_GOAL_CHECKERS: tuple[str, ...] = ("goal_checker",)


class GoalTolerance(BaseModel):
    """The distance from the goal at which Nav2's goal checker accepts an arrival.

    Attributes:
        tolerance_m: The tolerance in meters.
        source: What the value is, worded to stand before it in a verdict,
            such as ``general_goal_checker's xy_goal_tolerance``.
    """

    model_config = {"extra": "forbid"}

    tolerance_m: float
    source: str


def _xy_goal_tolerance(checker: object) -> float | None:
    """Return the ``xy_goal_tolerance`` a goal checker's block sets, or ``None`` when it sets none."""
    value = checker.get("xy_goal_tolerance") if isinstance(checker, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value >= 0.0 else None


def _tree_goal_checker(params_path: Path) -> str | None:
    """Return the goal checker the launched tree's ``FollowPath`` nodes name, or ``None``.

    ``None`` covers a tree that names none, names one through the
    blackboard, names more than one, or cannot be read.
    """
    tree_path = launched_behavior_tree(params_path)
    if tree_path is None:
        return None
    try:
        root = DET.parse(tree_path, forbid_dtd=True).getroot()
    except (ET.ParseError, DefusedXmlException, OSError) as exc:
        logger.warning("Could not read %s for its goal checker: %s", tree_path, exc)
        return None
    named = {
        node.get("goal_checker_id", "")
        for node in root.iter()
        if node.tag == "FollowPath" or node.get("ID") == "FollowPath"
    }
    named.discard("")
    if len(named) != 1:
        return None
    checker = named.pop()
    return None if checker.startswith("{") else checker


def launched_goal_tolerance(params_path: Path) -> GoalTolerance:
    """Return the position tolerance the launched controller server's goal checker applies.

    The controller server uses the goal checker a ``FollowPath`` goal names.
    With one checker loaded it uses that one when the goal names none. With
    several loaded and no single one named by the launched tree, the
    largest of their tolerances is returned.

    Args:
        params_path: The params file the Nav2 launch received.

    Returns:
        The tolerance and where it was read. A checker that sets no
        ``xy_goal_tolerance``, or a file that cannot be read, gives
        :data:`NAV2_DEFAULT_XY_GOAL_TOLERANCE_M` with a source that says so.
    """
    try:
        params = load_nav2_params(Path(params_path))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("Could not read %s for its goal checker: %s", params_path, exc)
        return GoalTolerance(
            tolerance_m=NAV2_DEFAULT_XY_GOAL_TOLERANCE_M,
            source=(
                "Nav2's default xy_goal_tolerance (the launched Nav2 parameters could not be read)"
            ),
        )
    controller = launched_params(params, "/controller_server")
    listed = controller.get("goal_checker_plugins", list(_NAV2_DEFAULT_GOAL_CHECKERS))
    checkers = [str(name) for name in ([listed] if isinstance(listed, str) else listed or [])]
    if not checkers:
        checkers = list(_NAV2_DEFAULT_GOAL_CHECKERS)
    named = _tree_goal_checker(params_path) if len(checkers) > 1 else None
    if named in checkers:
        checkers = [named]
    if len(checkers) == 1:
        checker = checkers[0]
        tolerance = _xy_goal_tolerance(controller.get(checker))
        if tolerance is None:
            return GoalTolerance(
                tolerance_m=NAV2_DEFAULT_XY_GOAL_TOLERANCE_M,
                source=f"Nav2's default xy_goal_tolerance ({checker} sets none)",
            )
        return GoalTolerance(tolerance_m=tolerance, source=f"{checker}'s xy_goal_tolerance")
    set_values = [_xy_goal_tolerance(controller.get(checker)) for checker in checkers]
    return GoalTolerance(
        tolerance_m=max(
            NAV2_DEFAULT_XY_GOAL_TOLERANCE_M if value is None else value for value in set_values
        ),
        source=(
            f"the largest xy_goal_tolerance of the goal checkers {', '.join(checkers)} "
            "(the run could not tell which of them the behavior tree uses)"
        ),
    )


def _is_whole_number(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _node_block(params: dict, node_path: tuple[str, ...]) -> dict:
    """Return the block of *params* that the node applies last, for the run's own keys.

    Args:
        params: A tree from :func:`load_nav2_params`, written in place.
        node_path: The node's names, such as ``("local_costmap", "local_costmap")``.

    Returns:
        The block's ``ros__parameters`` mapping. A new one is named
        *node_path* with no leading slash.
    """
    node_fqn = "/" + "/".join(node_path)
    blocks = _params_blocks(params)
    path: tuple[str, ...] = node_path
    if node_fqn in _COSTMAP_FQNS:
        first_seen = list(dict.fromkeys(block.rcl_name for block in blocks))
        matching = [name for name in first_seen if _name_matches(_rclcpp_name(name), node_fqn)]
        # rcl applies the costmap's names one after another, so the run's keys go in the last.
        # One in the costmap's namespace reaches no other node. Plain names sort after `/` and `*`.
        if matching and _rclcpp_name(matching[-1]).split("/")[1] == node_path[0]:
            path = [block for block in blocks if block.rcl_name == matching[-1]][-1].path
    else:
        own = [
            block
            for block in blocks
            if block.launch_ros_reads and block.launch_ros_name == node_fqn.lstrip("/")
        ]
        if own:
            path = own[-1].path
    return _nested(params, [*path, "ros__parameters"])


def _build_run_nav2_params(
    base_path: Path,
    output_path: Path,
    *,
    initial_pose: tuple[float, float, float] | None = None,
    bt_xml_file: Path | None = None,
    base_frame_id: str | None = None,
    user_params: bool = False,
    launch_sim_time_s: float | None = None,
) -> Path:
    """Deep-merge the run's own Nav2 keys onto a base params file.

    Every block of the base file is written as the file names it. Each
    node's keys go into the block the node applies last, or into a new block
    named after the node. The ``bt_navigator`` block always gets
    ``default_server_timeout`` of at least :data:`BT_SERVER_TIMEOUT_MIN_MS`.
    A larger whole number the base file sets is kept.

    Args:
        base_path: Existing Nav2 params YAML to merge onto.
        output_path: Destination path for the merged YAML.
        initial_pose: ``(x, y, yaw)`` in the map frame for AMCL
            pre-localization. ``None`` leaves the base file's AMCL pose
            keys alone.
        bt_xml_file: Behavior tree XML for ``navigate_to_pose``, written
            as an absolute path to
            ``bt_navigator.ros__parameters.default_nav_to_pose_bt_xml``.
            ``None`` leaves Nav2's own tree in place.
        base_frame_id: The robot base frame for ``amcl`` and
            ``collision_monitor`` (both default to ``base_footprint``;
            a robot whose TF tree leaves at ``base_link`` needs it).
            ``None`` leaves the base file's values alone.
        user_params: Whether *base_path* is the user's own Nav2 params
            file. A ``base_frame_id`` that file sets on either node is
            kept, and so is a ``transform_tolerance`` it sets on either
            costmap. Either key counts as set in the node's own block or
            in a wildcard block such as ``/**``. The kept value is written
            into the node's own block. The run's own
            values fill only what the file leaves unset. ``False`` (stock
            defaults, or a profile overlay merged onto them) lets both
            keys be replaced.
        launch_sim_time_s: The sim time when Nav2 launches. Each costmap's
            ``initial_transform_timeout`` is written as the larger of the
            value the costmap loads from the base file and this time,
            rounded up, plus :data:`COSTMAP_GRACE_AFTER_LAUNCH_S`. An unset
            key counts as :data:`NAV2_INITIAL_TRANSFORM_TIMEOUT_S`, and a
            loaded value that is not a float is left as written. ``None``
            leaves the key alone.

    Returns:
        *output_path*, after writing.
    """
    base_data = load_nav2_params(base_path)
    run_keys: dict[tuple[str, ...], dict] = {}
    for costmap in _COSTMAPS:
        costmap_fqn = f"/{costmap}/{costmap}"
        tolerance: object = COSTMAP_TRANSFORM_TOLERANCE_S
        if user_params:
            tolerance = launched_param(base_data, costmap_fqn, "transform_tolerance", tolerance)
        costmap_keys: dict[str, object] = {"transform_tolerance": tolerance}
        if launch_sim_time_s is not None:
            timeout = launched_param(
                base_data,
                costmap_fqn,
                "initial_transform_timeout",
                NAV2_INITIAL_TRANSFORM_TIMEOUT_S,
            )
            # Nav2 refuses a value that is not a double, as it would on the robot.
            if isinstance(timeout, float):
                written = max(timeout, math.ceil(launch_sim_time_s) + COSTMAP_GRACE_AFTER_LAUNCH_S)
                costmap_keys["initial_transform_timeout"] = written
                logger.info(
                    "%s waits for its first transform until sim %g s or later "
                    "(the sim time at Nav2's launch, %.1f s) → %s",
                    costmap,
                    written,
                    launch_sim_time_s,
                    output_path,
                )
        run_keys[(costmap, costmap)] = costmap_keys
    if initial_pose is not None:
        x, y, yaw = initial_pose
        run_keys[("amcl",)] = {
            "set_initial_pose": True,
            "initial_pose": {"x": float(x), "y": float(y), "z": 0.0, "yaw": float(yaw)},
        }
    server_timeout = launched_param(base_data, "/bt_navigator", "default_server_timeout", None)
    if not _is_whole_number(server_timeout) or server_timeout < BT_SERVER_TIMEOUT_MIN_MS:
        server_timeout = BT_SERVER_TIMEOUT_MIN_MS
    run_keys[("bt_navigator",)] = {"default_server_timeout": server_timeout}
    if bt_xml_file is not None:
        run_keys[("bt_navigator",)]["default_nav_to_pose_bt_xml"] = str(Path(bt_xml_file).resolve())
    if base_frame_id is not None:
        for node in _BASE_FRAME_NODES:
            frame: object = base_frame_id
            if user_params:
                frame = launched_param(base_data, f"/{node}", "base_frame_id", frame)
            run_keys.setdefault((node,), {})["base_frame_id"] = frame
    merged = copy.deepcopy(base_data)
    for node_path, keys in run_keys.items():
        block = _node_block(merged, node_path)
        block.update(_deep_merge(block, keys))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.dump(merged, default_flow_style=False),
        encoding="utf-8",
    )
    return output_path


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """Convert a yaw angle (radians) to a quaternion.

    For 2-D navigation the pitch and roll components are zero, so only
    ``qz`` and ``qw`` are non-trivial.

    Args:
        yaw: Heading angle in radians (counter-clockwise from +x).

    Returns:
        A ``(qx, qy, qz, qw)`` tuple suitable for ROS geometry
        messages.
    """
    qx = 0.0
    qy = 0.0
    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)
    return (qx, qy, qz, qw)


def _build_initial_pose_msg(x: float, y: float, yaw: float) -> str:
    """Build a YAML-encoded ``PoseWithCovarianceStamped`` for /initialpose.

    The covariance matrix uses Nav2's default initial-pose uncertainty
    (0.25 m² in x/y, 0.068 rad² in yaw).

    Args:
        x: Robot x position in the map frame (meters).
        y: Robot y position in the map frame (meters).
        yaw: Robot heading in radians.

    Returns:
        A YAML string suitable for ``ros2 topic pub``.
    """
    _, _, qz, qw = yaw_to_quaternion(yaw)

    # fmt: off
    covariance = (
        "[0.25, 0.0, 0.0, 0.0, 0.0, 0.0, "
        "0.0, 0.25, 0.0, 0.0, 0.0, 0.0, "
        "0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "
        "0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "
        "0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "
        "0.0, 0.0, 0.0, 0.0, 0.0, 0.068]"
    )
    # fmt: on

    msg = (
        "{"
        "header: {frame_id: map}, "
        "pose: {"
        "pose: {"
        f"position: {{x: {x}, y: {y}, z: 0.0}}, "
        f"orientation: {{x: 0.0, y: 0.0, z: {qz}, w: {qw}}}"
        "}, "
        f"covariance: {covariance}"
        "}"
        "}"
    )
    return msg


def _build_nav_goal_msg(x: float, y: float, yaw: float) -> str:
    """Build a YAML-encoded ``NavigateToPose`` action goal.

    Args:
        x: Target x position in the map frame (meters).
        y: Target y position in the map frame (meters).
        yaw: Target heading in radians.

    Returns:
        A YAML string suitable for ``ros2 action send_goal``.
    """
    _, _, qz, qw = yaw_to_quaternion(yaw)

    msg = (
        "{"
        "pose: {"
        "header: {frame_id: 'map'}, "
        "pose: {"
        f"position: {{x: {x}, y: {y}, z: 0.0}}, "
        f"orientation: {{x: 0.0, y: 0.0, z: {qz}, w: {qw}}}"
        "}"
        "}"
        "}"
    )
    return msg


def reset_ros2_daemon(env: Mapping[str, str] | None = None) -> None:
    """Stop and restart the ``ros2`` daemon of *env*'s ROS domain.

    The daemon caches lifecycle / topic / service / node state and
    serves graph queries (``ros2 lifecycle get``, ``ros2 service list``)
    from that cache. A previous process that crashed or was hard-killed
    mid-flight can leave stale entries or wedge the daemon's view
    entirely, so fresh queries report state that doesn't reflect the
    live graph. Fire-and-forget: both ``daemon stop`` and
    ``daemon start`` are best-effort.

    There is one daemon per ``ROS_DOMAIN_ID``, so a bounce on one domain
    never disturbs a worker or a packed env on another.

    Args:
        env: The environment the daemon commands run in. ``None`` inherits
            this process's.
    """
    run_env = subprocess_environment(env)
    for action in ("stop", "start"):
        try:
            subprocess.run(
                run_command(["ros2", "daemon", action], run_env),
                capture_output=True,
                timeout=10,
                env=run_env,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass


NAV2_CONTAINER_LOG_NAME: str = "nav2_container.log"
NAV_GOAL_CLIENT_LOG_NAME: str = "nav_goal_client.log"
RSP_LOG_NAME: str = "robot_state_publisher.log"

# /tf_static is latched, so one message proves the tree was published. Both QoS
# flags are needed: the echo verb matches a publisher's profile only once that
# publisher exists, and a best-effort reader is served no latched message at all.
_TF_STATIC_ECHO_CMD: tuple[str, ...] = (
    "ros2",
    "topic",
    "echo",
    "--once",
    NO_DAEMON_FLAG,
    "--qos-durability",
    "transient_local",
    "--qos-reliability",
    "reliable",
    "/tf_static",
    "tf2_msgs/msg/TFMessage",
)
_TF_STATIC_POLL_S: float = 0.5

# The tree is latched, so it outlives a publisher that dies right after sending
# it, and Nav2 then fails on a frame the tree named. The phase holds this window
# open and re-reads the process before it returns.
_RSP_CRASH_WINDOW_S: float = 1.5
NAV2_PARAMS_NAME: str = "nav2_params.yaml"
"""Filename of the copy of the Nav2 parameters a launch received, inside ``work_dir``."""


# bt_navigator logs this when its goal-response to the action client is lost
# in DDS discovery: the client then waits forever on a goal Nav2 already
# answered.
_GOAL_HANDSHAKE_FAILURE_MARKER: str = "will not receive response"


def find_goal_handshake_failure(log_path: Path) -> str | None:
    """Return the Nav2 lost-goal-response log line, if the log contains one.

    Args:
        log_path: Path to the Nav2 container log.

    Returns:
        The last matching line stripped of whitespace, or ``None`` when the
        log is missing, unreadable, or has no handshake-failure line.
    """
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return None
    for line in reversed(text.splitlines()):
        if _GOAL_HANDSHAKE_FAILURE_MARKER in line:
            return line.strip()
    return None


def find_goal_start(log_path: Path) -> str | None:
    """Return the line where Nav2 started a navigation goal, if the log has one.

    Args:
        log_path: Path to the Nav2 container log.

    Returns:
        The first matching line stripped of whitespace, or ``None`` when the
        log is missing, unreadable, or shows no goal started.
    """
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                if GOAL_START_MARKER in line:
                    return line.strip()
    except OSError:
        return None
    return None


# Each Nav2 lifecycle manager logs this once every node it manages is active,
# on Humble and Jazzy.
_MANAGERS_ACTIVE_MARKER: str = "Managed nodes are active"

# The nodes a goal needs, by the lifecycle manager that activates them.
# bt_navigator serves the navigation action, so a goal sent before it is
# active is rejected at once, and AMCL localizes the robot on the map.
_NAV2_REQUIRED_NODES: dict[str, tuple[str, ...]] = {
    "lifecycle_manager_navigation": ("/controller_server", "/bt_navigator"),
    "lifecycle_manager_localization": ("/amcl",),
}

_NAV2_LOG_READ_INTERVAL_S: float = 0.2
_NAV2_LIFECYCLE_POLL_S: float = 1.0

# Longer than any silence a healthy activation leaves in the log before its last manager reports.
_NAV2_LOG_QUIET_S: float = 10.0


class _ManagerLines:
    """Follow a Nav2 launch log and collect the lifecycle managers that report active or abort."""

    def __init__(self, log_path: Path, managers: tuple[str, ...]) -> None:
        self._tags = {manager: f"[{manager}]:" for manager in managers}
        self._log_path = log_path
        self._offset = 0
        self._partial = b""
        self.reported: set[str] = set()
        self.aborted: set[str] = set()
        self.last_growth_s = time.monotonic()

    def read(self) -> None:
        """Read the lines the log gained since the last call."""
        try:
            with self._log_path.open("rb") as log:
                log.seek(self._offset)
                chunk = log.read()
        except OSError:
            return
        if not chunk:
            return
        self._offset += len(chunk)
        self.last_growth_s = time.monotonic()
        *lines, self._partial = (self._partial + chunk).split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", errors="replace")
            if _MANAGERS_ACTIVE_MARKER in line:
                self.reported.update(m for m, tag in self._tags.items() if tag in line)
            elif BRINGUP_ABORT_MARKER in line:
                self.aborted.update(m for m, tag in self._tags.items() if tag in line)


class Nav2BringupAbortedError(RuntimeError):
    """A Nav2 lifecycle manager aborted its bringup, so the stack can never become ready.

    Args:
        message: The error text.
        resource_failure: The error line in which Nav2 reported a thread,
            memory or file limit of the host before the abort, or ``None``.
        heartbeat_loss: The bond heartbeat a lifecycle manager missed before
            the abort, or ``None``.
    """

    def __init__(
        self,
        message: str,
        resource_failure: str | None = None,
        heartbeat_loss: HeartbeatLoss | None = None,
    ) -> None:
        super().__init__(message)
        self.resource_failure = resource_failure
        self.heartbeat_loss = heartbeat_loss

    @property
    def error_kind(self) -> Literal["config", "infrastructure"]:
        """Return who owns the abort: the run's inputs, or the host when it hit a limit or missed a heartbeat."""
        if self.resource_failure is None and self.heartbeat_loss is None:
            return "config"
        return "infrastructure"


class CostmapFilterServerExitedError(RuntimeError):
    """A costmap filter server ended before both of its filter's servers were active."""


class CostmapFilterActivationTimeoutError(RuntimeError):
    """A costmap filter's servers did not both reach active within the budget."""


def _bringup_failure_text(summary: str, log_path: Path) -> str:
    """Return a failed Nav2 bringup's error text: *summary*, the log's name and its tail."""
    output_tail = read_log_tail(log_path)
    if output_tail:
        logger.error("Nav2 output tail (last 20 lines):\n%s", output_tail)
    return (
        f"{summary}\n"
        f"Nav2's log is {NAV2_CONTAINER_LOG_NAME} in the replay bundle.\n"
        f"Nav2 output tail:\n{output_tail or '(empty)'}"
    )


def _with_first_error(summary: str, log_path: Path) -> str:
    """Return *summary* followed by the first error line Nav2 logged, when it logged one."""
    first_error = first_error_line(log_path)
    if first_error is None:
        return summary
    return f"{summary}. First error in {NAV2_CONTAINER_LOG_NAME}: {first_error}"


def _warn_of_unlocked_launch(log_path: Path) -> None:
    """Log the Nav2 launch's line that says it set no lock, when its log holds one."""
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return
    for line in text.splitlines():
        if NAV2_LAUNCH_LOCK_NOT_SET_MARKER in line:
            logger.warning(
                "The Nav2 launch logged in %s: %s", NAV2_CONTAINER_LOG_NAME, line.strip()
            )
            return


def _lifecycle_active_nodes(
    nodes: list[str], env: dict[str, str], use_daemon: bool = True
) -> set[str]:
    """Return the nodes among *nodes* that report the active lifecycle state in *env*.

    Args:
        nodes: Lifecycle node names.
        env: The environment the queries run in.
        use_daemon: ``True`` runs ``ros2 lifecycle get``, which reads its node
            list from the ros2 daemon. ``False`` calls each node's
            ``get_state`` service from the call's own node.
    """
    if not use_daemon:
        clock_start = time.monotonic()
        return {
            node
            for node in nodes
            if _call_lifecycle_service(
                node,
                f"/{node.lstrip('/')}",
                "get_state",
                LIFECYCLE_CALL_TIMEOUT_S,
                clock_start,
                env,
            ).state
            == "active"
        }
    active: set[str] = set()
    for node in nodes:
        try:
            check = subprocess.run(
                run_command(["ros2", "lifecycle", "get", node], env),
                capture_output=True,
                text=True,
                timeout=10,
                env=env,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            continue
        if re.search(r"\bactive\b", check.stdout, re.IGNORECASE):
            active.add(node)
            logger.debug("Node %s is active", node)
    return active


def _wait_for_nav2_active(
    proc: subprocess.Popen,
    log_path: Path,
    managers: tuple[str, ...],
    timeout_s: float,
    env: dict[str, str],
    check: Callable[[], None] | None = None,
    use_daemon: bool = True,
) -> list[str]:
    """Wait until every node the listed lifecycle managers bring up is active.

    The wait reads each manager's active line from the launch log. When the
    log goes quiet with a manager unreported, and once more at the deadline,
    it queries the lifecycle state of the nodes the log has not confirmed.
    A manager that logs its abort line ends the wait at once.

    Args:
        proc: The Nav2 launch process.
        log_path: The log the launch writes.
        managers: The lifecycle managers the launch starts, keys of
            :data:`_NAV2_REQUIRED_NODES`.
        timeout_s: Seconds to wait.
        env: The environment the lifecycle queries run in, the launch's own.
        check: Called once per poll; whatever it raises ends the wait.
        use_daemon: Whether the lifecycle queries may use the ros2 daemon.

    Returns:
        The required nodes still not active when the time ran out, in order.
        Empty when Nav2 is ready.

    Raises:
        RuntimeError: If the launch process exits during the wait, or a
            manager aborts its bringup (:class:`Nav2BringupAbortedError`).
            The text quotes the first error Nav2 logged, and a resource
            failure it logged after that, and ends with the log's tail.
    """
    required = {manager: list(_NAV2_REQUIRED_NODES[manager]) for manager in managers}
    lines = _ManagerLines(log_path, managers)
    queried_active: set[str] = set()

    def unconfirmed() -> list[str]:
        logged = {node for manager in lines.reported for node in required[manager]}
        return [
            node
            for manager in managers
            for node in required[manager]
            if node not in logged and node not in queried_active
        ]

    querying = False
    deadline = time.monotonic() + timeout_s
    while True:
        if proc.poll() is not None:
            status = exit_status_text(proc.returncode)
            ending = describe_launch_end(log_path, f"exited with {status}", "during the bringup")
            if ending is None:
                summary = f"Nav2 launch exited prematurely with {status}"
            else:
                summary = ending[0].upper() + ending[1:]
            raise RuntimeError(
                _bringup_failure_text(_with_first_error(summary, log_path), log_path)
            )
        if check is not None:
            check()
        lines.read()
        if lines.aborted:
            summary = _with_first_error("Nav2 aborted its bringup", log_path)
            resource_failure = resource_failure_line(log_path)
            if resource_failure is not None and resource_failure != first_error_line(log_path):
                summary = f"{summary}. Nav2 also logged a resource failure: {resource_failure}"
            raise Nav2BringupAbortedError(
                _bringup_failure_text(summary, log_path),
                resource_failure=resource_failure,
                heartbeat_loss=find_heartbeat_loss(log_path),
            )
        if len(lines.reported) == len(managers):
            return []
        now = time.monotonic()
        if not querying and now - lines.last_growth_s >= _NAV2_LOG_QUIET_S:
            querying = True
            logger.info(
                "Nav2 log quiet for %.0f s with no '%s' line from %s, querying lifecycle states",
                now - lines.last_growth_s,
                _MANAGERS_ACTIVE_MARKER,
                sorted(set(managers) - lines.reported),
            )
        out_of_time = now >= deadline
        if querying or out_of_time:
            queried_active |= _lifecycle_active_nodes(unconfirmed(), env, use_daemon)
            lines.read()
            if not unconfirmed():
                unreported = sorted(set(managers) - lines.reported)
                if unreported:
                    logger.warning(
                        "Nav2 nodes report active, but %s logged no '%s' line, "
                        "so readiness was read from their lifecycle states",
                        unreported,
                        _MANAGERS_ACTIVE_MARKER,
                    )
                return []
            if out_of_time:
                return unconfirmed()
        time.sleep(_NAV2_LIFECYCLE_POLL_S if querying else _NAV2_LOG_READ_INTERVAL_S)


def launch_nav2(
    map_yaml: Path,
    use_sim_time: bool = True,
    timeout_s: int = 90,
    params_file: Path | None = None,
    bt_xml_file: Path | None = None,
    initial_pose: tuple[float, float, float] | None = None,
    amcl_base_frame_id: str | None = None,
    user_params_file: bool = False,
    work_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    reset_daemon: bool = True,
    check: Callable[[], None] | None = None,
    launch_sim_time_s: float | None = None,
    use_daemon: bool = True,
) -> subprocess.Popen:
    """Launch the Nav2 navigation stack as a background process.

    Starts :data:`NAV2_LAUNCH_FILE`, which includes nav2_bringup's
    ``bringup_launch.py``, with ``slam:=False``. That launches the
    full stack: ``map_server``, ``amcl`` and all navigation nodes, so the
    robot has a complete map and localization from the start.

    The function blocks until Nav2's two lifecycle managers (navigation
    and localization) report their nodes active, until either one aborts
    its bringup, or until *timeout_s* elapses. Each manager's report is
    read from the launch log, with the nodes' lifecycle states queried
    instead when the log goes quiet without it.

    With *initial_pose*, *bt_xml_file* or the sim time at launch
    (*launch_sim_time_s*) set, the launch runs on a merged params file at
    ``work_dir / 'nav2_params_merged.yaml'``. It
    holds the run's own keys deep-merged onto *params_file*, or onto
    nav2_bringup's stock defaults when there is none.

    The parameters the launch receives, whether the merged file, the
    caller's own file or nav2_bringup's stock defaults, are copied to
    ``work_dir / 'nav2_params.yaml'`` so the run's Nav2 configuration can
    be read back. Stock defaults the host cannot locate are launched
    without a copy, with a warning.

    Args:
        map_yaml: Path to the pre-built map YAML ``map_server`` serves.
        use_sim_time: Whether Nav2 nodes should use simulation time.
        timeout_s: Maximum seconds to wait for Nav2 readiness.
        params_file: Optional path to a custom ``nav2_params.yaml``.
            When provided, the file is passed to the Nav2 launch command
            via the ``params_file`` launch argument. This **replaces
            all** default Nav2 parameters for every node in the stack:
            it is a complete override, not a merge with them. The only
            keys written over it are the run's own, listed under
            *bt_xml_file*, *initial_pose* and *user_params_file*, and
            ``bt_navigator.default_server_timeout``, raised to at least
            :data:`BT_SERVER_TIMEOUT_MIN_MS`, and each costmap's
            ``initial_transform_timeout`` under *launch_sim_time_s*. They
            are merged in when *initial_pose*, *bt_xml_file* or a costmap
            deadline is given, and otherwise the file launches as it is.
        bt_xml_file: Optional path to a custom behavior tree XML for
            ``navigate_to_pose``. When provided, its absolute path is
            written into the merged params as
            ``bt_navigator.ros__parameters.default_nav_to_pose_bt_xml``.
        initial_pose: Optional ``(x, y, yaw)`` for AMCL pre-localization.
            When provided, ``amcl.ros__parameters.{set_initial_pose:
            True, initial_pose: …}`` is written into the merged params.
            Bypasses the ``planner_server → AMCL`` chicken-and-egg where
            global_costmap blocks on ``map → odom`` before AMCL has
            received a pose.
        amcl_base_frame_id: The robot base frame for ``amcl`` and
            ``collision_monitor``. Only takes effect when the launch runs
            on the merged params file. Set it where the bridge
            publishes ``odom → base_link`` and the robot has no
            ``base_footprint`` frame.
        user_params_file: Whether *params_file* is the user's own Nav2
            params (``navigation.nav2_params``) rather than a profile
            overlay merged onto stock defaults. A ``base_frame_id`` the
            user's file sets wins over *amcl_base_frame_id* on that node,
            and a costmap ``transform_tolerance`` it sets wins over the
            run's own :data:`COSTMAP_TRANSFORM_TOLERANCE_S`, which fills
            only a costmap that leaves the key unset. A value set in a
            wildcard block such as ``/**`` counts as set.
        work_dir: Directory for the merged params YAML. Created if it
            does not exist; a fresh private temp directory when ``None``.
        env: The environment the launch, its daemon bounce and its
            lifecycle queries run in, which sets the ROS domain. ``None``
            inherits this process's.
        reset_daemon: Whether to bounce the ``ros2`` daemon of *env*'s
            domain after the launch starts (only when *initial_pose* is
            set and *use_daemon* is true). Pass ``False`` when the caller
            bounced it before any process of the run joined the domain.
        check: Called once per poll of the readiness wait; whatever it
            raises ends the wait and kills the launch.
        launch_sim_time_s: The published sim time when the launch starts.
            On every distro but Humble, whose costmaps wait with no
            deadline, each costmap's ``initial_transform_timeout`` is set
            above it as :func:`_build_run_nav2_params` describes. ``None``
            there leaves the key as the file sets it, with a warning.
        use_daemon: Whether the lifecycle queries may use the ros2 daemon.
            ``False`` leaves the daemon alone: no bounce, and each query
            calls its node's ``get_state`` service from its own node.

    Returns:
        The :class:`subprocess.Popen` handle for the launch process.

    Raises:
        FileNotFoundError: If *map_yaml* does not exist, or *params_file*
            or *bt_xml_file* is given but does not exist.
        RuntimeError: If Nav2 does not become active within *timeout_s*,
            a lifecycle manager aborts its bringup
            (:class:`Nav2BringupAbortedError`), or the launch exits.
    """
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="simsentry_"))

    if params_file is not None:
        params_file = Path(params_file)
        if not params_file.is_file():
            raise FileNotFoundError(f"Custom Nav2 params file not found: {params_file}")

    if bt_xml_file is not None:
        bt_xml_file = Path(bt_xml_file)
        if not bt_xml_file.is_file():
            raise FileNotFoundError(f"Custom behavior tree XML not found: {bt_xml_file}")

    map_yaml = Path(map_yaml)
    if not map_yaml.is_file():
        raise FileNotFoundError(f"Map YAML not found: {map_yaml}")

    distro = (env if env is not None else os.environ).get("ROS_DISTRO")
    deadline_sim_time_s = None
    if distro not in _NO_ACTIVATION_DEADLINE_DISTROS:
        deadline_sim_time_s = launch_sim_time_s
        if launch_sim_time_s is None:
            logger.warning(
                "No sim time is known at Nav2's launch, so a costmap that activates before "
                "its first /clock sample counts initial_transform_timeout from sim time 0"
            )
    if initial_pose is not None or bt_xml_file is not None or deadline_sim_time_s is not None:
        base_path = params_file if params_file is not None else _resolve_nav2_default_params()
        merged_path = Path(work_dir) / "nav2_params_merged.yaml"
        _build_run_nav2_params(
            base_path,
            merged_path,
            initial_pose=initial_pose,
            bt_xml_file=bt_xml_file,
            base_frame_id=amcl_base_frame_id,
            user_params=user_params_file,
            launch_sim_time_s=deadline_sim_time_s,
        )
        if initial_pose is not None:
            x, y, yaw = initial_pose
            logger.info(
                "Pre-localizing AMCL via merged params (%.2f, %.2f, %.2f rad, base_frame_id=%s) → %s",
                x,
                y,
                yaw,
                amcl_base_frame_id,
                merged_path,
            )
        if bt_xml_file is not None:
            logger.info("Custom behavior tree %s merged into %s", bt_xml_file, merged_path)
        params_file = merged_path

    cmd: list[str] = [
        "ros2",
        "launch",
        str(NAV2_LAUNCH_FILE),
        f"use_sim_time:={str(use_sim_time).lower()}",
        f"map:={map_yaml}",
        "slam:=False",
    ]

    if params_file is not None:
        logger.info("Using custom Nav2 params: %s", params_file)
        cmd.append(f"params_file:={params_file.resolve()}")

    # Route launch + component-container stdout/stderr to a single
    # on-disk log so controller-level abort reasons survive past the
    # readiness loop. `ros2 launch` multiplexes the `nav2_container`
    # component-container output through this stream, so the file
    # captures both launch diagnostics and the hosted lifecycle nodes.
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / NAV2_CONTAINER_LOG_NAME
    launched_params = params_file
    if launched_params is None:
        # nav2_bringup launches on its own defaults; only the kept copy needs the file.
        try:
            launched_params = _resolve_nav2_default_params()
        except FileNotFoundError as exc:
            logger.warning("Nav2 stock params not located (%s): no %s kept", exc, NAV2_PARAMS_NAME)
    if launched_params is not None:
        shutil.copy2(launched_params, work_dir / NAV2_PARAMS_NAME)

    logger.info("Launching Nav2: %s (log: %s)", " ".join(cmd), log_path)

    run_env = subprocess_environment(env)
    proc = popen_session_leader(cmd, env=run_env, log_path=log_path)

    # The readiness wait below can query `ros2 lifecycle get`, which goes
    # through the local ros2 daemon's cache. A daemon left over from a
    # killed run can return a stale `active` for a node that hasn't
    # actually come up, masking real activation failures. Bouncing the
    # daemon forces fresh queries against the new Nav2 nodes.
    if initial_pose is not None and reset_daemon and use_daemon:
        reset_ros2_daemon(env=run_env)

    managers = ("lifecycle_manager_navigation", "lifecycle_manager_localization")

    try:
        missing = _wait_for_nav2_active(
            proc, log_path, managers, timeout_s, run_env, check, use_daemon
        )
        if missing:
            kill_nav2(proc)
            summary = (
                f"Nav2 nodes did not reach 'active' within {timeout_s}s. "
                f"Still waiting on: {', '.join(missing)}."
            )
            raise RuntimeError(_bringup_failure_text(summary, log_path))
    except Nav2BringupAbortedError:
        kill_nav2(proc)
        raise
    except BaseException:
        # If *anything* interrupts the readiness loop (including
        # KeyboardInterrupt), kill the subprocess we started so it
        # doesn't become an orphan. Then re-raise.
        if proc.poll() is None:
            logger.warning(
                "Interrupted during Nav2 readiness check, killing PID %d",
                proc.pid,
            )
            kill_nav2(proc)
        raise
    finally:
        _warn_of_unlocked_launch(log_path)

    logger.info("Nav2 is active (launch PID %d)", proc.pid)
    return proc


class LocalizationWait(BaseModel):
    """What the localization wait read before the navigation goal was sent.

    Attributes:
        confirmed: Whether AMCL published a pose within the budget.
        timeout_s: The budget the wait ran under.
        budget_note: The sentence that says the scenario's budget cut the
            wait short, or ``None``.
    """

    model_config = {"extra": "forbid"}

    confirmed: bool
    timeout_s: float
    budget_note: str | None = None

    def describe(self) -> str:
        """Return the report line for a wait that ended without a pose."""
        line = (
            f"AMCL published no pose within {self.timeout_s:.0f}s, so the goal was sent "
            "without a confirmed localization"
        )
        return line if self.budget_note is None else f"{line}. {self.budget_note}"


def wait_for_localization(
    x: float,
    y: float,
    yaw: float,
    timeout_s: int = 30,
    env: Mapping[str, str] | None = None,
    check: Callable[[], None] | None = None,
    use_daemon: bool = True,
) -> LocalizationWait:
    """Block until AMCL publishes a pose estimate, or the budget ends.

    AMCL publishes its first ``/amcl_pose`` message on its first scan,
    before any filter update that scan could fail. The message therefore
    proves that a scan arrived and that AMCL held an initial pose, not
    that the belief is right. The costmaps cannot plan until AMCL is
    broadcasting ``map → odom``, which that same first scan produces.

    If no pose appears within the first 10 seconds, the initial pose
    is published once (AMCL sometimes needs a nudge if it came up
    before the particle filter was fully initialized).

    ``/amcl_pose`` is polled via ``ros2 topic echo --once`` rather
    than using ``tf2_echo`` because ``tf2_echo`` starts its own
    ROS 2 node on wall-clock time by default. When the engine
    runs in sim-time mode, the TF buffer inside ``tf2_echo``
    rejects all transforms as stale, causing it to report "no
    transform available" even though AMCL is publishing.

    Args:
        x: Robot x position for re-publishing initial pose.
        y: Robot y position for re-publishing initial pose.
        yaw: Robot heading for re-publishing initial pose.
        timeout_s: Maximum seconds to wait.
        env: The environment the echo and the re-publish run in, which sets
            the ROS domain. ``None`` inherits this process's.
        check: Called once per poll; whatever it raises ends the wait.
        use_daemon: Whether the echo may start the ros2 daemon and query it.
            ``False`` gives it a node of its own and the QoS of a latched
            topic's reader, so AMCL's last message reaches it whatever its
            node discovered first.

    Returns:
        What the wait read, and the budget it read it under.
    """
    logger.info("Waiting for AMCL localization (up to %ds)", timeout_s)
    run_env = subprocess_environment(env)
    deadline = time.monotonic() + timeout_s
    retried_initial_pose = False
    echo_flags = [] if use_daemon else [NO_DAEMON_FLAG, *_LATCHED_READER_QOS_FLAGS]

    while time.monotonic() < deadline:
        if check is not None:
            check()
        try:
            # ros2 topic echo --once blocks until one message arrives,
            # then exits. The 5s subprocess timeout prevents hanging
            # if no message comes.
            echo = subprocess.run(
                run_command(
                    [
                        "ros2",
                        "topic",
                        "echo",
                        "--once",
                        *echo_flags,
                        "/amcl_pose",
                        "geometry_msgs/msg/PoseWithCovarianceStamped",
                    ],
                    run_env,
                ),
                capture_output=True,
                text=True,
                timeout=5,
                env=run_env,
            )
            if echo.returncode == 0 and "position" in echo.stdout:
                logger.info("AMCL localization is active")
                # Give the costmaps a moment to update with the new
                # transform before sending a goal.
                time.sleep(2.0)
                return LocalizationWait(confirmed=True, timeout_s=float(timeout_s))
        except subprocess.TimeoutExpired:
            pass
        except FileNotFoundError:
            logger.error("'ros2' not found on PATH")
            return LocalizationWait(confirmed=False, timeout_s=float(timeout_s))

        # If we've waited 10s with no response, re-publish the initial
        # pose. AMCL sometimes misses the first publish if it arrived
        # during particle filter init.
        elapsed = timeout_s - (deadline - time.monotonic())
        if elapsed > 10.0 and not retried_initial_pose:
            logger.info(
                "No AMCL pose after %.0fs, re-publishing initial pose",
                elapsed,
            )
            _republish_initial_pose(x, y, yaw, env=run_env)
            retried_initial_pose = True

        time.sleep(1.0)

    logger.warning("AMCL did not publish a pose within %ds", timeout_s)
    return LocalizationWait(confirmed=False, timeout_s=float(timeout_s))


def _republish_initial_pose(
    x: float, y: float, yaw: float, env: Mapping[str, str] | None = None
) -> None:
    """Re-send the initial pose to AMCL (fire-and-forget).

    Args:
        x: Robot x position in the map frame.
        y: Robot y position in the map frame.
        yaw: Robot heading in radians.
        env: The environment the publisher runs in. ``None`` inherits this
            process's.
    """
    msg = _build_initial_pose_msg(x, y, yaw)
    cmd = [
        "ros2",
        "topic",
        "pub",
        "--once",
        "/initialpose",
        "geometry_msgs/msg/PoseWithCovarianceStamped",
        msg,
    ]
    try:
        run_env = subprocess_environment(env)
        subprocess.run(
            run_command(cmd, run_env), capture_output=True, text=True, timeout=10, env=run_env
        )
        logger.debug("Re-published initial pose")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.warning("Failed to re-publish initial pose")


# The same time the localization wait gives one echo of this topic.
AMCL_POSE_READ_TIMEOUT_S: float = 5.0

# A latched message reaches only a reader that asks for transient-local
# durability and reliable delivery.
_LATCHED_READER_QOS_FLAGS: tuple[str, ...] = (
    "--qos-durability",
    "transient_local",
    "--qos-reliability",
    "reliable",
)


def _parse_amcl_pose(stdout: str) -> AmclPose | None:
    """Return the pose one echoed ``PoseWithCovarianceStamped`` message holds, or ``None``."""
    try:
        message = yaml.safe_load(stdout.split("\n---", 1)[0])
        stamp = message["header"]["stamp"]
        pose = message["pose"]["pose"]
        position = pose["position"]
        orientation = pose["orientation"]
        qx, qy, qz, qw = (float(orientation[k]) for k in ("x", "y", "z", "w"))
        return AmclPose(
            stamp_s=int(stamp["sec"]) + int(stamp["nanosec"]) * 1e-9,
            x=float(position["x"]),
            y=float(position["y"]),
            yaw=math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)),
        )
    except (yaml.YAMLError, TypeError, KeyError, ValueError):
        return None


def read_amcl_pose(
    env: Mapping[str, str] | None = None, use_daemon: bool = True
) -> AmclPose | None:
    """Read the last pose AMCL published, once.

    ``/amcl_pose`` is latched, so a reader that joins after the drive is
    served AMCL's last message at once.

    Args:
        env: The environment the echo runs in, which sets the ROS domain.
            ``None`` inherits this process's.
        use_daemon: Whether the echo may start the ros2 daemon. ``False``
            gives it a node of its own.

    Returns:
        The pose, or ``None`` when no message arrived within
        :data:`AMCL_POSE_READ_TIMEOUT_S` or the output held no pose.
    """
    cmd = [
        "ros2",
        "topic",
        "echo",
        "--once",
        *([] if use_daemon else [NO_DAEMON_FLAG]),
        *_LATCHED_READER_QOS_FLAGS,
        "/amcl_pose",
        "geometry_msgs/msg/PoseWithCovarianceStamped",
    ]
    try:
        run_env = subprocess_environment(env)
        check = subprocess.run(
            run_command(cmd, run_env),
            capture_output=True,
            text=True,
            timeout=AMCL_POSE_READ_TIMEOUT_S,
            env=run_env,
        )
    except subprocess.TimeoutExpired:
        logger.warning("No /amcl_pose message arrived within %.0fs", AMCL_POSE_READ_TIMEOUT_S)
        return None
    except FileNotFoundError:
        logger.error("'ros2' not found on PATH")
        return None
    except OSError as exc:
        logger.warning("Could not start the /amcl_pose read: %s", exc)
        return None
    if check.returncode != 0:
        logger.warning(
            "Reading /amcl_pose exited with code %d: %s",
            check.returncode,
            last_output_line(check.stderr, check.stdout) or "it printed nothing",
        )
        return None
    pose = _parse_amcl_pose(check.stdout)
    if pose is None:
        logger.warning("The /amcl_pose read printed no pose")
    return pose


# Nav2 action status codes (from action_msgs/msg/GoalStatus).
_STATUS_SUCCEEDED = 4
_STATUS_CANCELED = 5
_STATUS_ABORTED = 6

# The client ended without a terminal status and without an acceptance, so it
# never handed the goal to Nav2. A host that cannot start one more process (a
# container at its pid limit) ends it this way.
NAV_GOAL_CLIENT_EXITED_STATUS: str = "nav_goal_client_exited"

# Nav2 answered and rejected the goal, which its action server does while it
# is not active. The client prints the rejection and exits with code 0.
NAV_GOAL_REJECTED_STATUS: str = "nav_goal_rejected"
_GOAL_REJECTED_MARKER: str = "goal was rejected"

# Poll cadence for the sim-time-bounded goal action client: how often the
# calling thread re-checks whether the goal finished, the sim-time budget is
# spent, or the wall-clock backstop tripped. Sub-second so a finished goal is
# noticed promptly without busy-spinning.
_NAV_GOAL_POLL_INTERVAL_S: float = 0.25


def _parse_nav_result(stdout: str) -> str:
    """Determine the navigation outcome from ``ros2 action send_goal`` output.

    The action client prints lines like::

        Goal accepted with ID: …
        Result:
          …
        Goal finished with status: SUCCEEDED

    Args:
        stdout: Raw stdout from the ``ros2 action send_goal`` process.

    Returns:
        One of ``"succeeded"``, ``"aborted"``, ``"canceled"``, ``"failed"``
        (accepted, then ended with no terminal status),
        :data:`NAV_GOAL_REJECTED_STATUS` (Nav2 rejected the goal) or
        :data:`NAV_GOAL_CLIENT_EXITED_STATUS` (neither a terminal status nor
        an acceptance, so the goal never reached Nav2).
    """
    lower = stdout.lower()

    if "goal finished with status: succeeded" in lower:
        return "succeeded"
    if "goal finished with status: aborted" in lower:
        return "aborted"
    if "goal finished with status: canceled" in lower:
        return "canceled"

    # Fallback: check for the numeric status code.
    status_match = re.search(r"status:\s*(\d+)", stdout)
    if status_match:
        code = int(status_match.group(1))
        if code == _STATUS_SUCCEEDED:
            return "succeeded"
        if code == _STATUS_ABORTED:
            return "aborted"
        if code == _STATUS_CANCELED:
            return "canceled"

    # If "Goal accepted" appears but no final status, the action likely
    # hung or was killed without a clean result.
    if "goal accepted" in lower:
        return "failed"

    if _GOAL_REJECTED_MARKER in lower:
        return NAV_GOAL_REJECTED_STATUS

    return NAV_GOAL_CLIENT_EXITED_STATUS


def _send_nav_goal_polled(
    cmd: list[str],
    *,
    wall_backstop_s: int,
    should_timeout: "Callable[[], bool]",
    t0: float,
    early_abort: "Callable[[str], str | None] | None" = None,
    output_path: "Path | None" = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Run the goal action client with *should_timeout* as the deadline.

    The default :func:`send_nav_goal` path bounds the action client with a
    single wall-clock ``subprocess.run(timeout=…)``. That starves a healthy
    drive when the simulator runs slower than wall-clock (the N-env Isaac
    path). This variant cancels the client as soon as *should_timeout*
    returns ``True``, typically once ``/clock`` elapsed reaches the seed
    budget, and keeps *wall_backstop_s* only as a stall guard for a sim
    clock that has stopped advancing. Output goes to a temp file so a full
    pipe buffer cannot wedge the polled child.

    Args:
        cmd: The ``ros2 action send_goal`` argv.
        wall_backstop_s: Generous wall-clock cap; must not bind before
            *should_timeout* for a healthy run.
        should_timeout: Returns ``True`` when the (sim-time) budget is spent.
        t0: ``time.monotonic()`` captured before launch, for ``duration_s``.
        early_abort: Optional policy called each poll with the client's
            output captured so far; a non-``None`` reason cancels the client
            immediately and the result status is ``"handshake_lost"`` with
            the reason under ``"abort_reason"``.
        output_path: Where to keep the client's output, so a run with no
            status to report still has what the client printed. A temporary
            file when ``None``.
        env: The environment the client runs in. ``None`` inherits this
            process's.

    Returns:
        The same dict shape as :func:`send_nav_goal`.
    """
    out_file = (
        tempfile.TemporaryFile(mode="w+")
        if output_path is None
        else open(output_path, "w+", encoding="utf-8")
    )
    run_env = subprocess_environment(env)
    # The early-abort peek (pread below) only sees flushed bytes, and the
    # client CLI is block-buffered when stdout is a file: unbuffered keeps
    # "Goal accepted" visible to the peek before process exit.
    run_env["PYTHONUNBUFFERED"] = "1"
    try:
        proc = popen_session_leader(
            cmd,
            stdout=out_file,
            stderr=subprocess.STDOUT,
            env=run_env,
        )
    except FileNotFoundError:
        out_file.close()
        logger.error("'ros2' not found on PATH. Is ROS 2 sourced?")
        return {
            "status": "failed",
            "duration_s": time.monotonic() - t0,
            "raw_output": "",
        }
    except BaseException:
        out_file.close()
        raise

    wall_deadline = t0 + wall_backstop_s
    timed_out = False
    timeout_reason = ""
    abort_reason: str | None = None
    partial_output = ""
    try:
        while True:
            if proc.poll() is not None:
                break
            if early_abort is not None:
                # pread peeks at offset 0 without touching the file offset.
                # the child shares the file description, so a seek here would
                # race its writes.
                partial_output = os.pread(out_file.fileno(), 65536, 0).decode(
                    "utf-8", errors="replace"
                )
                abort_reason = early_abort(partial_output)
                if abort_reason is not None:
                    break
            if should_timeout():
                timed_out, timeout_reason = True, "deadline check"
                break
            if time.monotonic() >= wall_deadline:
                timed_out = True
                timeout_reason = f"wall-clock backstop ({wall_backstop_s}s)"
                break
            time.sleep(_NAV_GOAL_POLL_INTERVAL_S)
    except BaseException:
        # Interruption (incl. KeyboardInterrupt) must not orphan the client.
        terminate_process_group(proc, name="nav goal")
        out_file.close()
        raise

    if abort_reason is not None:
        duration = time.monotonic() - t0
        logger.warning("Nav goal aborted early after %.1f s: %s", duration, abort_reason)
        terminate_process_group(proc, name="nav goal")
        out_file.close()
        return {
            "status": "handshake_lost",
            "duration_s": duration,
            "raw_output": partial_output,
            "abort_reason": abort_reason,
        }

    duration = time.monotonic() - t0
    if timed_out:
        logger.warning(
            "Nav goal stopped by its %s after %.1f s, canceling",
            timeout_reason,
            duration,
        )
        terminate_process_group(proc, name="nav goal")
        out_file.close()
        return {"status": "timeout", "duration_s": duration, "raw_output": ""}

    # The client exited with the action result. Release it so the registry
    # sweep never mistakes the finished group for a teardown leak.
    release_exited_session_leader(proc)

    try:
        out_file.seek(0)
        raw_output = out_file.read()
    finally:
        out_file.close()
    status = _parse_nav_result(raw_output)
    logger.info(
        "Nav goal finished: status=%s, duration=%.1f s, client exited with %s",
        status,
        duration,
        exit_status_text(proc.returncode),
    )
    return {
        "status": status,
        "duration_s": duration,
        "raw_output": raw_output,
        "exit_code": proc.returncode,
    }


def send_nav_goal(
    x: float,
    y: float,
    yaw: float,
    timeout_s: int = 120,
    should_timeout: "Callable[[], bool] | None" = None,
    early_abort: "Callable[[str], str | None] | None" = None,
    work_dir: "Path | None" = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Send a ``NavigateToPose`` action goal and wait for the result.

    Uses ``ros2 action send_goal`` to dispatch the goal and block until
    Nav2 reports a terminal status. The subprocess is bounded by
    *timeout_s*: if the action does not complete in time the process
    is killed and the result status is ``"timeout"``.

    Args:
        x: Target x position in the map frame (meters).
        y: Target y position in the map frame (meters).
        yaw: Target heading in radians.
        timeout_s: Maximum wall-clock seconds to wait for navigation.
            When *should_timeout* is set this is only the generous backstop
            (see below), not the binding deadline.
        should_timeout: Optional zero-arg predicate making the *binding*
            deadline something other than wall-clock. When set, the action
            client is polled and canceled (status ``"timeout"``) as soon as
            it returns ``True``: e.g. a sim-time (``/clock``-elapsed) deadline
            when the sim runs slower than wall-clock, where a wall-clock
            deadline would starve a healthy drive. *timeout_s* stays only as a
            stall guard for a sim clock that stops advancing. ``None`` (the
            default) takes the plain single wall-clock ``subprocess.run`` path.
        early_abort: Optional policy polled with the client's output so far;
            a non-``None`` reason cancels the client and yields status
            ``"handshake_lost"`` plus an ``"abort_reason"`` key. Applies only
            on the polled path (requires *should_timeout*).
        work_dir: Scenario work directory. The polled path keeps the client's
            output in it as :data:`NAV_GOAL_CLIENT_LOG_NAME`, under every
            outcome, so a run with no status to report still has what the
            client printed. ``None`` keeps the output in a temporary file.
        env: The environment the action client runs in, which sets the ROS
            domain. ``None`` inherits this process's.

    Returns:
        A dict with keys:

        - ``"status"``: ``"succeeded"`` | ``"failed"`` | ``"timeout"``
          | ``"aborted"`` | ``"handshake_lost"``
          | :data:`NAV_GOAL_REJECTED_STATUS`
          | :data:`NAV_GOAL_CLIENT_EXITED_STATUS`
        - ``"duration_s"``: wall-clock seconds from goal sent to
          result.
        - ``"raw_output"``: full stdout from the action client.
        - ``"exit_code"``: how the client ended. The polled path sets it
          when the client ended on its own.
    """
    msg = _build_nav_goal_msg(x, y, yaw)
    cmd = [
        "ros2",
        "action",
        "send_goal",
        "/navigate_to_pose",
        "nav2_msgs/action/NavigateToPose",
        msg,
    ]

    logger.info("Sending nav goal: x=%.2f, y=%.2f, yaw=%.2f", x, y, yaw)
    logger.debug("Nav goal command: %s", " ".join(cmd))

    t0 = time.monotonic()

    if should_timeout is not None:
        return _send_nav_goal_polled(
            cmd,
            wall_backstop_s=timeout_s,
            should_timeout=should_timeout,
            t0=t0,
            early_abort=early_abort,
            output_path=None if work_dir is None else Path(work_dir) / NAV_GOAL_CLIENT_LOG_NAME,
            env=env,
        )

    try:
        run_env = subprocess_environment(env)
        result = subprocess.run(
            run_command(cmd, run_env),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=run_env,
        )
        duration = time.monotonic() - t0
        raw_output = result.stdout

        status = _parse_nav_result(raw_output)

        # Log raw output at DEBUG level: invaluable for diagnosing
        # immediate goal rejections vs planning failures.
        logger.debug(
            "Nav goal raw stdout:\n%s",
            raw_output.strip() or "(empty)",
        )
        if result.stderr.strip():
            logger.debug(
                "Nav goal raw stderr:\n%s",
                result.stderr.strip(),
            )

        if result.returncode != 0 and status not in ("succeeded",):
            logger.warning(
                "Nav goal process exited %d (stderr: %s)",
                result.returncode,
                result.stderr.strip(),
            )

    except subprocess.TimeoutExpired:
        duration = time.monotonic() - t0
        logger.warning("Nav goal timed out after %.1f s", duration)
        return {
            "status": "timeout",
            "duration_s": duration,
            "raw_output": "",
        }
    except FileNotFoundError:
        duration = time.monotonic() - t0
        logger.error("'ros2' not found on PATH. Is ROS 2 sourced?")
        return {
            "status": "failed",
            "duration_s": duration,
            "raw_output": "",
        }

    logger.info("Nav goal finished: status=%s, duration=%.1f s", status, duration)
    return {
        "status": status,
        "duration_s": duration,
        "raw_output": raw_output,
    }


def kill_nav2(proc: subprocess.Popen) -> None:
    """Terminate the Nav2 launch process and the lifecycle nodes it hosts.

    Sends ``SIGTERM`` to the launch's process group, waits up to 10
    seconds, then escalates to ``SIGKILL``. Group-scoped so the whole
    node tree dies together and a concurrent worker's Nav2 stack is left
    untouched.

    Args:
        proc: The :class:`subprocess.Popen` handle returned by
            :func:`launch_nav2`.
    """
    terminate_process_group(proc, name="Nav2", term_timeout=10.0)
    logger.info("Nav2 cleanup complete")


# Costmap filters: a seed's zones are rendered to mask grids
# (worlds.map_generator.generate_keepout_mask / generate_speed_mask) and
# served to Nav2 through two nav2_map_server executables per filter. The
# keepout filter marks forbidden zones lethal, so the planner routes
# around them. An inflation layer after it inflates each zone the way the
# costmap inflates a wall. The speed filter publishes the zone's limit to
# the controller, so the stack slows itself.
KEEPOUT_MASK_TOPIC: str = "/filter_mask"
KEEPOUT_FILTER_INFO_TOPIC: str = "/costmap_filter_info"
SPEED_MASK_TOPIC: str = "/speed_filter_mask"
SPEED_FILTER_INFO_TOPIC: str = "/speed_costmap_filter_info"
# Absolute on purpose: the filter runs inside the /global_costmap node, so a
# relative "speed_limit" name would resolve to /global_costmap/speed_limit
# and controller_server would never receive it.
SPEED_LIMIT_TOPIC: str = "/speed_limit"
_KEEPOUT_FILTER_NAME: str = "keepout_filter"
_KEEPOUT_INFLATION_NAME: str = "keepout_inflation"
_INFLATION_LAYER_PLUGIN: str = "nav2_costmap_2d::InflationLayer"
_OBSTACLE_LAYER_PLUGIN: str = "nav2_costmap_2d::ObstacleLayer"
_DEFAULT_COSTMAP_PLUGIN_TYPES: dict[str, str] = {
    "static_layer": "nav2_costmap_2d::StaticLayer",
    "obstacle_layer": _OBSTACLE_LAYER_PLUGIN,
    "inflation_layer": _INFLATION_LAYER_PLUGIN,
}
_SPEED_FILTER_NAME: str = "speed_filter"
_SPEED_UPDATE_WINDOW_NAME: str = "speed_update_window"
_COSTMAP_SCOPES: tuple[str, ...] = ("local_costmap", "global_costmap")
_GLOBAL_COSTMAP_SCOPE: str = "global_costmap"


class CostmapFilterKind(str, Enum):
    """A Nav2 costmap filter that SimSentry runs servers for."""

    KEEPOUT = "keepout"
    SPEED = "speed"


@dataclass(frozen=True)
class _CostmapFilterSpec:
    """One costmap filter's costmap entry and the launch parameters of its two servers."""

    entry_name: str
    plugin: str
    mask_topic: str
    info_topic: str
    mask_node: str
    info_node: str
    info_type: int
    base: float
    multiplier: float
    mask_log_name: str
    info_log_name: str


# CostmapFilterInfo.type: 0 keepout, 2 speed limit in absolute m/s.
_COSTMAP_FILTER_SPECS: dict[CostmapFilterKind, _CostmapFilterSpec] = {
    CostmapFilterKind.KEEPOUT: _CostmapFilterSpec(
        entry_name=_KEEPOUT_FILTER_NAME,
        plugin="nav2_costmap_2d::KeepoutFilter",
        mask_topic=KEEPOUT_MASK_TOPIC,
        info_topic=KEEPOUT_FILTER_INFO_TOPIC,
        mask_node="/filter_mask_server",
        info_node="/costmap_filter_info_server",
        info_type=0,
        base=0.0,
        multiplier=1.0,
        mask_log_name="keepout_mask_server.log",
        info_log_name="keepout_info_server.log",
    ),
    CostmapFilterKind.SPEED: _CostmapFilterSpec(
        entry_name=_SPEED_FILTER_NAME,
        plugin="nav2_costmap_2d::SpeedFilter",
        mask_topic=SPEED_MASK_TOPIC,
        info_topic=SPEED_FILTER_INFO_TOPIC,
        mask_node="/speed_filter_mask_server",
        info_node="/speed_costmap_filter_info_server",
        info_type=2,
        base=0.0,
        multiplier=SPEED_MASK_STEP_MPS,
        mask_log_name="speed_mask_server.log",
        info_log_name="speed_info_server.log",
    ),
}

COSTMAP_FILTER_LOG_NAMES: tuple[str, ...] = tuple(
    name
    for spec in _COSTMAP_FILTER_SPECS.values()
    for name in (spec.mask_log_name, spec.info_log_name)
)


def configured_costmap_filter(params_path: Path | None, kind: CostmapFilterKind) -> str | None:
    """Return the costmap entry in *params_path* that already loads *kind*.

    A user who ships their own filter owns the mask, the servers and the
    topics, so nothing may be injected on top. A costmap loads only the
    entries its ``filters`` list names, under whatever name the user gave
    them. An entry is theirs when that list names it and it uses SimSentry's
    own parameter key or names the filter's plugin class. A block the list
    does not name is never loaded, and the run writes its own filter over it.

    Args:
        params_path: The effective Nav2 params file, or ``None`` (stock
            defaults, never pre-configured).
        kind: The filter to look for.

    Returns:
        ``"<costmap>.<entry>"`` for the first entry found, or ``None`` when
        neither costmap loads this kind.
    """
    if params_path is None:
        return None
    try:
        data = load_nav2_params(Path(params_path))
    except (OSError, yaml.YAMLError):
        return None
    spec = _COSTMAP_FILTER_SPECS[kind]
    for scope in _COSTMAP_SCOPES:
        rp = launched_params(data, f"/{scope}/{scope}")
        filters = rp.get("filters")
        entries = (
            [name for name in filters if isinstance(name, str)] if isinstance(filters, list) else []
        )
        if spec.entry_name in entries:
            return f"{scope}.{spec.entry_name}"
        for name in entries:
            entry = rp.get(name)
            if isinstance(entry, dict) and entry.get("plugin") == spec.plugin:
                return f"{scope}.{name}"
    return None


def _costmap_inflation_params(costmap_params: dict) -> dict | None:
    """Return the settings of the inflation layer a costmap loads, or ``None``.

    The ``plugins`` list and its layer types default the way Nav2 defaults
    them.

    Args:
        costmap_params: The costmap's parameters from :func:`launched_params`.

    Returns:
        The parameters of the first entry in the costmap's ``plugins`` list
        that loads ``nav2_costmap_2d::InflationLayer``, its ``plugin`` key
        included, or ``None`` when the costmap loads none.
    """
    default_plugins = list(_DEFAULT_COSTMAP_PLUGIN_TYPES)
    plugins = costmap_params.get("plugins", default_plugins)
    if not isinstance(plugins, list):
        return None
    # Nav2 gives a layer a default type only when the list is exactly its default list.
    default_types = _DEFAULT_COSTMAP_PLUGIN_TYPES if plugins == default_plugins else {}
    for name in plugins:
        entry = costmap_params.get(str(name))
        if not isinstance(entry, dict):
            entry = {}
        if entry.get("plugin", default_types.get(str(name))) == _INFLATION_LAYER_PLUGIN:
            return {**copy.deepcopy(entry), "plugin": _INFLATION_LAYER_PLUGIN}
    return None


def inject_keepout_filter_params(base_path: Path | None, output_path: Path) -> Path:
    """Write a Nav2 params file with the keepout filter added to both costmaps.

    Appends ``keepout_filter`` to each costmap's ``filters`` list (creating
    the list, preserving any user-configured filters) and adds the plugin
    block pointing at :data:`KEEPOUT_FILTER_INFO_TOPIC`. A costmap that
    loads an inflation layer also gets ``keepout_inflation`` right after
    the keepout filter, with that inflation layer's own settings. A
    costmap that loads none gets a warning, because its zones stay
    uninflated.

    Args:
        base_path: Params file to extend, or ``None`` to start from
            nav2_bringup's stock defaults.
        output_path: Destination for the extended YAML.

    Returns:
        *output_path*, after writing.
    """
    if base_path is None:
        base_path = _resolve_nav2_default_params()
    data = load_nav2_params(Path(base_path))
    for scope in _COSTMAP_SCOPES:
        loaded = launched_params(data, f"/{scope}/{scope}")
        inflation = _costmap_inflation_params(loaded)
        rp = _node_block(data, (scope, scope))
        filters = loaded.get("filters")
        filters = list(filters) if isinstance(filters, list) else []
        if _KEEPOUT_FILTER_NAME not in filters:
            filters = [*filters, _KEEPOUT_FILTER_NAME]
        rp[_KEEPOUT_FILTER_NAME] = {
            "plugin": _COSTMAP_FILTER_SPECS[CostmapFilterKind.KEEPOUT].plugin,
            "enabled": True,
            "filter_info_topic": KEEPOUT_FILTER_INFO_TOPIC,
        }
        # Nav2 applies filters after the costmap plugins, so the costmap's own
        # inflation layer never inflates a keepout cell. Without this copy the
        # controller lets the robot's center reach the zone's edge, where Spin
        # and BackUp refuse to move it.
        if inflation is not None:
            filters = [name for name in filters if name != _KEEPOUT_INFLATION_NAME]
            filters.insert(filters.index(_KEEPOUT_FILTER_NAME) + 1, _KEEPOUT_INFLATION_NAME)
            rp[_KEEPOUT_INFLATION_NAME] = inflation
        else:
            logger.warning(
                "%s loads no %s, so its keepout zones are not inflated",
                scope,
                _INFLATION_LAYER_PLUGIN,
            )
        rp["filters"] = filters
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.dump(data, default_flow_style=False),
        encoding="utf-8",
    )
    return output_path


def inject_speed_filter_params(base_path: Path | None, output_path: Path) -> Path:
    """Write a Nav2 params file with the speed filter on the global costmap.

    Appends ``speed_filter`` to the global costmap's ``filters`` list
    (creating the list, preserving any user-configured filters), adds the
    plugin block pointing at :data:`SPEED_FILTER_INFO_TOPIC` and
    :data:`SPEED_LIMIT_TOPIC`, and sets ``controller_server``'s
    ``speed_limit_topic`` to the same topic. The list also gets
    ``speed_update_window``, an obstacle layer with no observation source,
    right before the speed filter. The local costmap is left alone, because
    Nav2's documentation says never to enable the speed filter on both
    costmaps.

    Args:
        base_path: Params file to extend, or ``None`` to start from
            nav2_bringup's stock defaults.
        output_path: Destination for the extended YAML.

    Returns:
        *output_path*, after writing.
    """
    if base_path is None:
        base_path = _resolve_nav2_default_params()
    data = load_nav2_params(Path(base_path))
    global_costmap = (_GLOBAL_COSTMAP_SCOPE, _GLOBAL_COSTMAP_SCOPE)
    filters = launched_params(data, "/" + "/".join(global_costmap)).get("filters")
    filters = list(filters) if isinstance(filters, list) else []
    rp = _node_block(data, global_costmap)
    filters = [name for name in filters if name != _SPEED_UPDATE_WINDOW_NAME]
    if _SPEED_FILTER_NAME not in filters:
        filters = [*filters, _SPEED_FILTER_NAME]
    filters.insert(filters.index(_SPEED_FILTER_NAME), _SPEED_UPDATE_WINDOW_NAME)
    rp["filters"] = filters
    # SpeedFilter never expands the update bounds, and Nav2 skips filters when no layer does.
    rp[_SPEED_UPDATE_WINDOW_NAME] = {
        "plugin": _OBSTACLE_LAYER_PLUGIN,
        "enabled": True,
        "observation_sources": "",
        "footprint_clearing_enabled": True,
        "combination_method": 2,
    }
    rp[_SPEED_FILTER_NAME] = {
        "plugin": _COSTMAP_FILTER_SPECS[CostmapFilterKind.SPEED].plugin,
        "enabled": True,
        "filter_info_topic": SPEED_FILTER_INFO_TOPIC,
        "speed_limit_topic": SPEED_LIMIT_TOPIC,
    }
    _node_block(data, ("controller_server",))["speed_limit_topic"] = SPEED_LIMIT_TOPIC
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.dump(data, default_flow_style=False),
        encoding="utf-8",
    )
    return output_path


LIFECYCLE_CALL_TIMEOUT_S: float = 10.0

_LIFECYCLE_SUCCESS_PATTERN = re.compile(r"ChangeState_Response\(success=(True|False)\)")
_LIFECYCLE_STATE_PATTERN = re.compile(
    r"GetState_Response\(current_state=lifecycle_msgs\.msg\.State\(id=\d+, label='([^']*)'\)\)"
)
_TRANSITION_FROM_STATE: dict[str, str] = {"unconfigured": "configure", "inactive": "activate"}
_STATE_AFTER_TRANSITION: dict[str, str] = {"configure": "inactive", "activate": "active"}


@dataclass(frozen=True)
class _LifecycleCall:
    """One ``ros2 service call`` to a filter server's lifecycle services and what it answered."""

    server: str
    call: str
    started_s: float
    duration_s: float
    answer: str
    success: bool | None = None
    state: str | None = None


def _run_lifecycle_cli(
    cmd: list[str], timeout_s: float, env: Mapping[str, str] | None = None
) -> tuple[str, int | None, str]:
    """Run one ``ros2 service call``, stopping it with SIGINT and then SIGKILL past *timeout_s*.

    Args:
        cmd: The command.
        timeout_s: Seconds the call may take before it is stopped.
        env: The environment the call runs in, which sets its ROS domain.
            ``None`` inherits this process's.

    Returns:
        The call's combined output, its exit status, and the signal that ended
        it (``"SIGINT"`` or ``"SIGKILL"``), or ``""`` when it ended by itself.
    """
    proc = subprocess.Popen(
        run_command(cmd, env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    try:
        try:
            output, _ = proc.communicate(timeout=timeout_s)
            return output, proc.returncode, ""
        except subprocess.TimeoutExpired:
            pass
        proc.send_signal(signal.SIGINT)
        try:
            output, _ = proc.communicate(timeout=CALL_INTERRUPT_GRACE_S)
            return output, proc.returncode, "SIGINT"
        except subprocess.TimeoutExpired:
            proc.kill()
            output, _ = proc.communicate()
            return output, proc.returncode, "SIGKILL"
    except BaseException:
        proc.kill()
        raise


def _call_lifecycle_service(
    server: str,
    node: str,
    call: str,
    timeout_s: float,
    clock_start: float,
    env: Mapping[str, str] | None = None,
) -> _LifecycleCall:
    """Call *node*'s ``change_state`` with the transition label *call*, or its ``get_state``.

    Args:
        server: The server's name in messages.
        node: Fully qualified lifecycle node name.
        call: ``"configure"``, ``"activate"`` or ``"get_state"``.
        timeout_s: Seconds the call may take.
        clock_start: The monotonic time the record counts from.
        env: The environment the call runs in, the servers' own. ``None``
            inherits this process's.

    Returns:
        The call's record. A transition the node's state does not allow answers
        ``success=False``, and a request that got no answer in time has neither
        a success nor a state.
    """
    if call == "get_state":
        cmd = ["ros2", "service", "call", f"{node}/get_state", "lifecycle_msgs/srv/GetState"]
        pattern = _LIFECYCLE_STATE_PATTERN
    else:
        cmd = [
            "ros2",
            "service",
            "call",
            f"{node}/change_state",
            "lifecycle_msgs/srv/ChangeState",
            f"{{transition: {{label: {call}}}}}",
        ]
        pattern = _LIFECYCLE_SUCCESS_PATTERN
    call_start = time.monotonic()
    output, returncode, ended_by = _run_lifecycle_cli(cmd, timeout_s, env)
    duration_s = time.monotonic() - call_start
    match = pattern.search(output) if not ended_by else None
    value = match.group(1) if match else None
    if ended_by == "SIGINT":
        answer = f"no answer in {timeout_s:.1f} s, stopped with SIGINT"
    elif ended_by == "SIGKILL":
        answer = f"no answer in {timeout_s:.1f} s, killed with SIGKILL after SIGINT"
    elif value is not None:
        answer = f"state {value}" if call == "get_state" else f"success={value}"
    else:
        last_line = next((line for line in reversed(output.splitlines()) if line.strip()), "")
        answer = (
            f"exit {returncode}: {last_line}" if returncode else f"unreadable answer: {last_line}"
        )
    return _LifecycleCall(
        server=server,
        call=call,
        started_s=call_start - clock_start,
        duration_s=duration_s,
        answer=answer,
        success=(value == "True") if value is not None and call != "get_state" else None,
        state=value if call == "get_state" else None,
    )


def _drive_to_active(
    server: str,
    node: str,
    states: dict[str, str],
    calls: list[_LifecycleCall],
    deadline: float,
    clock_start: float,
    env: Mapping[str, str] | None = None,
) -> None:
    """Drive *node* to active, stopping at a state read that shows no progress or gets no answer.

    Args:
        server: The server's name in messages.
        node: Fully qualified lifecycle node name.
        states: The last known state per node, updated in place.
        calls: Every call's record, appended in place.
        deadline: The monotonic time the budget ends.
        clock_start: The monotonic time the records count from.
        env: The environment the calls run in, the servers' own. ``None``
            inherits this process's.
    """
    while states[node] != "active":
        timeout_s = min(LIFECYCLE_CALL_TIMEOUT_S, deadline - time.monotonic())
        if timeout_s <= 0:
            return
        transition = _TRANSITION_FROM_STATE.get(states[node])
        if transition is not None:
            sent = _call_lifecycle_service(server, node, transition, timeout_s, clock_start, env)
            calls.append(sent)
            if sent.success:
                states[node] = _STATE_AFTER_TRANSITION[transition]
                logger.debug(
                    "%s %s: %s in %.1f s", server, transition, sent.answer, sent.duration_s
                )
                continue
            logger.warning("%s %s: %s", server, transition, sent.answer)
            timeout_s = min(LIFECYCLE_CALL_TIMEOUT_S, deadline - time.monotonic())
            if timeout_s <= 0:
                return
        read = _call_lifecycle_service(server, node, "get_state", timeout_s, clock_start, env)
        calls.append(read)
        if read.state is None:
            logger.warning("%s get_state: %s", server, read.answer)
            return
        progressed = read.state != states[node]
        states[node] = read.state
        if not progressed:
            return


def _host_load_text() -> str:
    """Return the sentence that names the host's load average and CPU count."""
    try:
        load = os.getloadavg()[0]
    except OSError:
        return "The host's load average could not be read."
    return f"Load average {load:.1f} on {os.cpu_count() or 1} CPUs when the wait ended."


def _lifecycle_call_lines(calls: list[_LifecycleCall]) -> list[str]:
    """Return one line per server, call and answer, in the order each was first seen."""
    groups: dict[tuple[str, str, str], list[_LifecycleCall]] = {}
    for call in calls:
        groups.setdefault((call.server, call.call, call.answer), []).append(call)
    lines: list[str] = []
    for (server, name, answer), group in groups.items():
        durations = [call.duration_s for call in group]
        if len(group) == 1:
            lines.append(
                f"  {server} {name} at +{group[0].started_s:.1f} s: {answer} ({durations[0]:.1f} s)"
            )
            continue
        shortest, longest = f"{min(durations):.1f}", f"{max(durations):.1f}"
        each = f"{shortest} s each" if shortest == longest else f"{shortest} to {longest} s each"
        lines.append(
            f"  {server} {name}, {len(group)} times from +{group[0].started_s:.1f} s to "
            f"+{group[-1].started_s:.1f} s: {answer} ({each})"
        )
    return lines


def _raise_if_server_exited(
    server: tuple[str, str, list[str], Path], proc: subprocess.Popen, states: dict[str, str]
) -> None:
    """Raise :class:`CostmapFilterServerExitedError` when the filter server *proc* has ended."""
    if proc.poll() is None:
        return
    name, node, cmd, log_path = server
    tail = read_log_tail(log_path)
    stage = "after" if states[node] == "active" else "before"
    raise CostmapFilterServerExitedError(
        f"{name} ({' '.join(cmd[:4])}) "
        f"{ros2_run_exit_text(proc.returncode, tail)} {stage} it was "
        f"activated. Its log is {log_path.name} in the replay bundle.\n"
        f"Log tail:\n{tail or '(empty)'}"
    )


def _activation_timeout_text(
    kind: CostmapFilterKind,
    timeout_s: float,
    servers: list[tuple[str, str, list[str], Path]],
    states: dict[str, str],
    calls: list[_LifecycleCall],
) -> str:
    """Return the error text for a filter whose servers did not both reach active in *timeout_s*."""
    pending = []
    for name, node, _, _ in servers:
        if states[node] == "active":
            continue
        answered = [
            call
            for call in calls
            if call.server == name and (call.success is not None or call.state is not None)
        ]
        if not answered:
            pending.append(f"{name} (no call answered)")
            continue
        last = answered[-1]
        what = f"state {last.state}" if last.state is not None else f"{last.call} {last.answer}"
        pending.append(f"{name} ({what} at +{last.started_s:.1f} s)")
    logs = " and ".join(log_path.name for _, _, _, log_path in servers)
    lines = [
        f"{kind.value.capitalize()} filter servers did not reach 'active' within "
        f"{timeout_s:.0f} s. Still waiting on: {', '.join(pending)}.",
        f"{_host_load_text()} The servers' logs are {logs} in the replay bundle.",
    ]
    if calls:
        lines.append("Lifecycle calls, timed from the servers' launch:")
        lines.extend(_lifecycle_call_lines(calls))
    else:
        lines.append("No lifecycle call was made.")
    return "\n".join(lines)


def launch_costmap_filter_servers(
    kind: CostmapFilterKind,
    mask_yaml: Path,
    work_dir: Path,
    timeout_s: int = 60,
    env: Mapping[str, str] | None = None,
) -> list[subprocess.Popen]:
    """Launch and activate the mask and info servers of one costmap filter.

    Starts ``nav2_map_server``'s ``map_server`` (serving the mask on the
    filter's mask topic) and ``costmap_filter_info_server`` (publishing
    the filter's info topic), each as its own session leader, then drives
    both through lifecycle ``configure`` → ``activate``. Must complete
    before Nav2's costmaps configure so the latched mask and filter info
    are available when the filter plugin subscribes.

    Args:
        kind: Which filter the servers feed. Selects the topics, the
            node names, the info server's
            ``type``/``base``/``multiplier``, and the log file names.
        mask_yaml: Mask metadata YAML from the matching mask generator.
        work_dir: Directory for the servers' log files.
        timeout_s: Maximum seconds for both servers to reach ``active``.
        env: The environment the servers and their lifecycle transitions
            run in, which sets the ROS domain. ``None`` inherits this
            process's.

    Returns:
        The two :class:`subprocess.Popen` handles (mask server first).

    Raises:
        FileNotFoundError: If *mask_yaml* does not exist.
        CostmapFilterServerExitedError: If either server ends before both
            are active. The text names the process, how it ended, whether it
            was activated first, and its log.
        CostmapFilterActivationTimeoutError: If a server is not active within
            *timeout_s*. The text names each server still pending with the last
            answer it gave and when, the host's load average, the logs, and
            every lifecycle call with what it answered.
    """
    spec = _COSTMAP_FILTER_SPECS[kind]
    mask_yaml = Path(mask_yaml)
    if not mask_yaml.is_file():
        raise FileNotFoundError(f"{kind.value.capitalize()} mask YAML not found: {mask_yaml}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    run_env = subprocess_environment(env)

    # The topics are absolute on purpose: the info server publishes the mask
    # topic as a string that the filter plugin resolves in the costmap node's
    # own namespace, a level below the one these topics belong to.
    servers: list[tuple[str, str, list[str], Path]] = [
        (
            f"{kind.value} mask server",
            spec.mask_node,
            [
                "ros2",
                "run",
                "nav2_map_server",
                "map_server",
                "--ros-args",
                "-r",
                f"__node:={spec.mask_node.lstrip('/')}",
                "-p",
                f"yaml_filename:={mask_yaml.resolve()}",
                "-p",
                f"topic_name:={spec.mask_topic}",
                "-p",
                "frame_id:=map",
            ],
            work_dir / spec.mask_log_name,
        ),
        (
            f"{kind.value} filter info server",
            spec.info_node,
            [
                "ros2",
                "run",
                "nav2_map_server",
                "costmap_filter_info_server",
                "--ros-args",
                "-r",
                f"__node:={spec.info_node.lstrip('/')}",
                "-p",
                f"filter_info_topic:={spec.info_topic}",
                "-p",
                f"mask_topic:={spec.mask_topic}",
                "-p",
                f"type:={spec.info_type}",
                "-p",
                f"base:={spec.base}",
                "-p",
                f"multiplier:={spec.multiplier}",
            ],
            work_dir / spec.info_log_name,
        ),
    ]

    procs: list[subprocess.Popen] = []
    try:
        for name, _node, cmd, log_path in servers:
            logger.info("Launching %s: %s (log: %s)", name, " ".join(cmd), log_path)
            procs.append(popen_session_leader(cmd, env=run_env, log_path=log_path))

        # No call goes through the ros2 daemon, whose node list can miss a server that answers.
        clock_start = time.monotonic()
        deadline = clock_start + timeout_s
        states: dict[str, str] = {node: "unconfigured" for _, node, _, _ in servers}
        calls: list[_LifecycleCall] = []
        while True:
            for server, proc in zip(servers, procs):
                _raise_if_server_exited(server, proc, states)
                name, node, _, _ = server
                _drive_to_active(name, node, states, calls, deadline, clock_start, run_env)
            if all(state == "active" for state in states.values()):
                break
            if time.monotonic() >= deadline:
                for server, proc in zip(servers, procs):
                    _raise_if_server_exited(server, proc, states)
                raise CostmapFilterActivationTimeoutError(
                    _activation_timeout_text(kind, timeout_s, servers, states, calls)
                )
            time.sleep(1.0)
    except BaseException:
        kill_costmap_filter_servers(procs)
        raise

    logger.info("%s filter servers active (mask: %s)", kind.value.capitalize(), mask_yaml.name)
    return procs


def kill_costmap_filter_servers(procs: list[subprocess.Popen]) -> None:
    """Terminate costmap filter server groups.

    Args:
        procs: Handles returned by :func:`launch_costmap_filter_servers`
            (tolerates a partial list from an aborted launch).
    """
    for proc in procs:
        try:
            terminate_process_group(proc, name="costmap filter server")
        except Exception:
            logger.exception("Error killing costmap filter server (PID %d)", proc.pid)


def _publisher_exit_error(proc: subprocess.Popen, log_path: Path, when: str) -> RuntimeError:
    """Return the error for a ``robot_state_publisher`` that is already gone."""
    tail = read_log_tail(log_path)
    return RuntimeError(
        f"robot_state_publisher exited with code {proc.returncode} {when}.\n"
        f"Log tail:\n{tail or '(empty)'}"
    )


def _start_tf_static_reader() -> subprocess.Popen:
    """Start one ``/tf_static`` reader that prints the first message it receives.

    Returns:
        The reader, whose standard output is a text pipe.

    Raises:
        RuntimeError: If ``ros2`` is not on ``PATH``.
    """
    # The reader stays in this session, because outside a CPU cgroup a new session is a new
    # scheduling group.
    try:
        return subprocess.Popen(
            run_command(_TF_STATIC_ECHO_CMD),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except FileNotFoundError:
        raise RuntimeError("'ros2' not found on PATH. Is ROS 2 sourced?") from None


def _wait_for_static_transforms(proc: subprocess.Popen, log_path: Path, timeout_s: float) -> None:
    """Block until a reader has received ``robot_state_publisher``'s transform tree.

    Args:
        proc: The running publisher, which the caller tears down on failure.
        log_path: The publisher's log, read into the failure message.
        timeout_s: Seconds to wait for the tree.

    Raises:
        RuntimeError: If the publisher exits, or its tree is not read in time.
    """
    started = time.monotonic()
    deadline = started + timeout_s
    reader: subprocess.Popen | None = None
    try:
        while True:
            if proc.poll() is not None:
                raise _publisher_exit_error(proc, log_path, "before its /tf_static was read")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = read_log_tail(log_path)
                raise RuntimeError(
                    f"robot_state_publisher's transform tree was not read from /tf_static "
                    f"within {timeout_s:.0f}s while the publisher kept running, so Nav2's "
                    f"costmaps cannot resolve the robot's frames.\nLog tail:\n{tail or '(empty)'}"
                )
            if reader is None:
                reader = _start_tf_static_reader()
            # A poll's timeout leaves the reader running, since a new one goes through its startup again.
            try:
                output, _ = reader.communicate(timeout=min(remaining, _TF_STATIC_POLL_S))
            except subprocess.TimeoutExpired:
                continue
            returncode = reader.returncode
            reader = None
            if returncode == 0 and "transforms" in output:
                logger.debug("Static transform tree read")
                break
            time.sleep(_TF_STATIC_POLL_S)
    finally:
        if reader is not None:
            reader.kill()
            reader.communicate()

    held_open = _RSP_CRASH_WINDOW_S - (time.monotonic() - started)
    if held_open > 0:
        time.sleep(held_open)
    if proc.poll() is not None:
        raise _publisher_exit_error(proc, log_path, "just after publishing /tf_static")


def launch_robot_state_publisher(
    profile: "RobotProfile",
    *,
    use_sim_time: bool = True,
    timeout_s: float,
    work_dir: Path | None = None,
) -> subprocess.Popen:
    """Launch ``robot_state_publisher`` for ``profile``'s robot.

    Reads the URDF from ``profile.gazebo_asset.urdf_path`` and passes
    it as the ``robot_description`` parameter via a temporary params
    YAML file (``--params-file``). This avoids the ``rcl`` argument
    parser's length limit that the ``-p robot_description:=…``
    approach would hit on URDFs longer than ~2 KB. Returns once the
    static TF transforms Nav2's costmaps require
    (``base_footprint → base_link``, sensor frames) have been read from
    ``/tf_static``.

    Args:
        profile: Resolved :class:`RobotProfile` carrying the URDF
            path under :attr:`gazebo_asset.urdf_path`.
        use_sim_time: Whether to use simulated time from ``/clock``.
        timeout_s: Seconds to wait for the transform tree to be read.
        work_dir: Directory for the params YAML and :data:`RSP_LOG_NAME`.
            Created automatically if it does not exist; a fresh
            private temp directory when ``None``.

    Returns:
        The :class:`subprocess.Popen` handle.

    Raises:
        ValueError: If ``profile.gazebo_asset`` is ``None`` or its
            ``urdf_path`` is unset.
        FileNotFoundError: If the URDF file does not exist.
        RuntimeError: If the process exits, or its ``/tf_static`` is not
            read within ``timeout_s``.
    """
    if profile.gazebo_asset is None or profile.gazebo_asset.urdf_path is None:
        raise ValueError(
            f"RobotProfile {profile.model_name!r} has no Gazebo URDF; "
            "cannot launch robot_state_publisher."
        )
    resolved = Path(profile.gazebo_asset.urdf_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Robot URDF not found at {resolved} (profile: {profile.model_name!r})."
        )

    urdf_content = resolved.read_text(encoding="utf-8")
    urdf_content = urdf_content.replace("${namespace}", "")

    # Write a params YAML file so we can pass robot_description via
    # --params-file instead of -p. This sidesteps the rcl argument
    # parser's ~2 KB command-line length limit.
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="simsentry_")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    params_file = work_dir / "rsp_params.yaml"

    params_data = {
        "robot_state_publisher": {
            "ros__parameters": {
                "robot_description": _LiteralStr(urdf_content),
                "use_sim_time": use_sim_time,
            },
        },
    }
    params_file.write_text(
        yaml.dump(params_data, default_flow_style=False),
        encoding="utf-8",
    )

    cmd = [
        "ros2",
        "run",
        "robot_state_publisher",
        "robot_state_publisher",
        "--ros-args",
        "--params-file",
        str(params_file),
    ]

    logger.info(
        "Launching robot_state_publisher for %r",
        profile.model_name,
    )
    logger.debug(
        "URDF source: %s (%d bytes), params file: %s",
        resolved,
        len(urdf_content),
        params_file,
    )

    log_path = work_dir / RSP_LOG_NAME
    proc = popen_session_leader(cmd, env=os.environ.copy(), log_path=log_path)

    try:
        _wait_for_static_transforms(proc, log_path, timeout_s)
    except BaseException:
        if proc.poll() is None:
            logger.warning(
                "Interrupted during robot_state_publisher startup, killing PID %d",
                proc.pid,
            )
            kill_robot_state_publisher(proc)
        raise

    logger.info(
        "robot_state_publisher running (PID %d) for profile %r",
        proc.pid,
        profile.model_name,
    )
    return proc


def kill_robot_state_publisher(proc: subprocess.Popen) -> None:
    """Terminate a ``robot_state_publisher`` process and its node.

    Group-scoped so the ``ros2 run`` wrapper and the node it spawns die
    together, a leaked node would keep publishing TF on the worker's
    domain and contaminate the next scenario on that worker.

    Args:
        proc: Handle returned by :func:`launch_robot_state_publisher`.
    """
    terminate_process_group(proc, name="robot_state_publisher")
