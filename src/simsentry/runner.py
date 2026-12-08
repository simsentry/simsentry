# SPDX-License-Identifier: MIT
"""SimSentry scenario runner: orchestrates the full scenario lifecycle.

Implements the 18-phase execution pipeline: load seed → generate world →
inject dynamic actors (Pro) → generate map → launch the simulation
engine → spawn robot → launch robot_state_publisher → launch Nav2 →
wait for localization → start metrics → start rosbag (Pro) → start
actor driver (Pro) → send goal → stop rosbag (Pro) → stop metrics →
evaluate result → evaluate gates → clean up. Designed to be resilient
against simulator crashes and hangs, and to never leave orphan
processes behind.

The runner is engine-agnostic: it drives an
:class:`~simsentry.adapters.isaac.EngineAdapter` (``GazeboAdapter``
for ``--engine gazebo``, the default, or the Pro ``IsaacAdapter`` for
``--engine isaac``), chosen by :func:`_select_adapter`. Every
per-engine decision is a capability read or a method call on that
adapter. Nav2, AMCL, and metrics collection use the canonical
ROS 2 topic names regardless of which engine publishes them.

Nav2 localizes with AMCL against an occupancy grid rasterized from the
scenario's layout.

Typical usage::

    from simsentry.scenarios.loader import load_seed
    from simsentry.runner import run_scenario

    seed = load_seed(Path("scenario.yaml"))
    result = run_scenario(seed, headless=True)
    print(result.status)  # "passed" | "failed" | "error" | "timeout"

"""

from __future__ import annotations

import logging
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from simsentry.adapters.clock import SecondClock, SecondClockError, SimClockMonitor
from simsentry.adapters.drive_preflight import (
    DRIVE_PREFLIGHT_BUDGET_EXHAUSTED,
    DrivePreflightTimeout,
    DriveProbeRecord,
    HeldStop,
    StartPoseReadError,
    fill_start_offset,
    probe_drive,
    read_start_pose,
)
from simsentry.adapters.gazebo import (
    CONTACT_TOPIC,
    NoContactSensorLinkError,
    gzserver_log_path,
    model_downloads,
)
from simsentry.adapters.gazebo_adapter import GazeboAdapter
from simsentry.adapters.sim_wait import (
    SIMULATOR_STOPPED_STATUS,
    TOPIC_READERS_SILENT_STATUS,
    ControlReader,
    SimProgress,
    SimulatorStoppedError,
    SimWaitRecord,
    TopicReadersSilentError,
    past_limit_s,
    simulator_stopped_text,
    topic_readers_silent_text,
)
from simsentry.adapters.isaac import (
    EngineExit,
    RobotRefusedError,
    ScanBand,
    ScanSource,
    _get_isaac_adapter,
)
from simsentry.adapters.nav2 import (
    BT_SERVER_TIMEOUT_MIN_MS,
    NAV2_CONTAINER_LOG_NAME,
    NAV2_PARAMS_NAME,
    NAV_GOAL_CLIENT_EXITED_STATUS,
    NAV_GOAL_CLIENT_LOG_NAME,
    NAV_GOAL_REJECTED_STATUS,
    CostmapFilterKind,
    GoalTolerance,
    LocalizationWait,
    Nav2BringupAbortedError,
    _build_profile_overlay_params,
    find_goal_handshake_failure,
    find_goal_start,
    kill_costmap_filter_servers,
    kill_nav2,
    kill_robot_state_publisher,
    launch_costmap_filter_servers,
    launch_nav2,
    launch_robot_state_publisher,
    launched_goal_tolerance,
    nav2_params_name_error,
    read_amcl_pose,
    send_nav_goal,
    wait_for_localization,
)
from simsentry.adapters.physics_thread import PhysicsThreadPriority
from simsentry.adapters.process_group import (
    deferred_interrupts,
    exit_status_text,
    interrupt_signal_name,
    read_log_tail,
    release_exited_session_leader,
    signal_received,
    terminate_process_group,
)
from simsentry.collision_mesh import MissingMeshError, UnreadableMeshError, UrlReferenceError
from simsentry.config import RobotConfig as _ProjectRobotConfig
from simsentry.costmap_filters import (
    FILTER_ACTIVATION_TIMEOUT_S,
    CostmapFilterActivationError,
    FilterMaskError,
    ZoneFilterRecord,
    inject_filter_params,
    launch_configured_filters,
    render_filter_masks,
    serves_speed_mask,
)
from simsentry.dds_profile import (
    ISAAC_RECEIVE_BUFFER_BYTES,
    DdsProfileError,
    apply_dds_profile_env,
    check_fast_dds_loads,
    find_shm_fallback,
    replaced_rmw_text,
)
from simsentry.drive_limits import check_first_turn_steps
from simsentry.eval.actor_window import (
    before_actor_contact,
    before_instant,
    goal_withhold_reason,
    moving_actor_types,
)
from simsentry.cpu_wait import (
    HOST_CPU_SHORT_STATUS,
    ContactGapWait,
    CpuWaitRead,
    CpuWaitReader,
    ShortRun,
    SuiteCpuWait,
    contact_gap_counts,
    kept_verdict_text,
    no_container_reading_text,
    no_wait_counter_text,
    ran_short,
    retried_run_text,
    retry_cpu_starved_text,
    short_run_text,
    wait_counter_live,
)
from simsentry.host_counters import (
    HostRead,
    all_waiting_share,
    read_host,
    throttled_between,
    write_host_counters,
)
from simsentry.eval.stack_silence import (
    CMD_VEL_SILENT_STATUS,
    MAP_ODOM_SILENT_STATUS,
    StackSilenceRead,
    StackTopicRecord,
    map_odom_age_text,
    map_odom_under_tolerance,
    read_stack_silences,
)
from simsentry.eval.actors import (
    ACTOR_POSITIONS_NAME,
    ActorRelease,
    actor_releases,
    read_cleared_area_holds,
    read_lane_entry_holds,
    read_trigger_records,
)
from simsentry.eval.gates import (
    GOAL_ARRIVAL_ALLOWANCE_M,
    SOURCE_SILENCE_LIMIT_S,
    GateResults,
    NavTimeoutReason,
    SitePolicy,
    count_forbidden_zone_entries,
    describe_nav_outcome,
    effective_speed_track,
    end_pose_instant_text,
    evaluate_gates,
    format_gate_table,
    goal_line_m,
    inconclusive_gates,
    nav_timeout_message,
    scenario_status,
    track_end,
    track_pose_at,
    unreachable_gates,
    withhold_goal_verdict,
)
from simsentry.eval.localization import PAIRING_LIMIT_S, AmclPose, BeliefError, end_belief_error
from simsentry.eval.metrics import (
    CONTACTS_LOG_NAME,
    ROSBAG_DIR_NAME,
    SCAN_TOPIC,
    ContactGap,
    EndPoseInstant,
    MetricsCollector,
    MetricsSnapshot,
    StreamArrival,
    splice_stream_heads,
)
from simsentry.eval.nav2_log import (
    FrozenTransform,
    HeartbeatLoss,
    describe_launch_end,
    find_frozen_transform,
    find_goal_succeeded_wall_s,
    find_heartbeat_loss,
    find_server_timeout_end,
    find_stale_input_lines,
    read_nav2_drive,
)
from simsentry.eval.stack_inputs import (
    STACK_INPUT_SILENT_STATUS,
    amcl_reads_scan,
    find_stale_input_gap,
    read_stack_frames,
    read_stack_input_limits,
    wall_to_sim,
)
from simsentry.eval.world_clearance import (
    ACTOR_RECORD_NAME,
    WorldClearance,
    measure_world_clearance,
    read_actor_tracks,
    static_bodies,
)
from simsentry.isolation import (
    CpuSizing,
    RosDomainError,
    ShmSpaceError,
    WorkerIsolation,
    apply_blas_thread_env,
    apply_isolation_env,
    check_shm_space,
    lowered_workers_text,
    plan_ros_domains,
    read_cpu_budget,
    read_ros_domain_id,
    read_shm_space,
    size_workers,
)
from simsentry.owned_processes import (
    OWNED_PROCESS_EXITED_STATUS,
    OwnedExit,
    OwnedProcess,
    OwnedProcessWatch,
)
from simsentry.reports.replay import (
    HOST_RECORD_NAMES,
    PROCESS_LOG_NAMES,
    RUN_CONFIG_NAMES,
    STREAM_LOG_NAMES,
    copy_logs_after_engine_close,
    read_bundle_behavior_tree,
    save_replay_bundle,
    write_bundle_metadata,
    write_suite_run_sidecar,
)
from simsentry.robot_outline import RobotOutline, merge_outline
from simsentry.robot_profile import (
    materialize_custom_profile,
    resolve_costmap_robot_radius,
    resolve_robot_profile,
)
from simsentry.ros_install import TF2_DEADLOCK_FIX, Tf2Build, deadlocking_tf2_build
from simsentry.scenario_log import RUN_LOG_NAME, ScenarioLog
from simsentry.scenarios.loader import GateConfig, Pose, ScenarioSeed
from simsentry.work_folder import (
    NO_BYTECODE_ENV,
    UNSAVED_RUNS_DIR,
    bundle_not_saved_name,
    child_files_folder,
    record_bundle_not_saved,
    remove_work_folder,
)
from simsentry.worker_pool import RUN_LAST, WORKER_LOG_NAME, WorkerLostError, run_pool
from simsentry.worlds.generator import params_from_seed
from simsentry.worlds.map_generator import generate_map

if TYPE_CHECKING:
    from simsentry.adapters.isaac import EngineAdapter
    from simsentry.aggregation import DeterminismReport
    from simsentry.config import ProjectConfig
    from simsentry.robot_profile import RobotProfile

logger = logging.getLogger(__name__)

# Worst-of-N reps stage each rep's replay bundle here (under the report dir) so
# concurrent reps of one seed never collide on ``replays/<seed_id>/``; the
# representative rep is promoted to the canonical location after aggregation.
_REPS_STAGING_DIR = "_reps"
# Sidecar written into each aggregate bundle recording whether the seed's reps
# agreed on a verdict (and the drift when they did not).
_REPS_DETERMINISM_NAME = "reps_determinism.json"


def _get_actor_driver_starter():
    """Return the actor driver start function from simsentry-pro, or ``None``.

    When the ``simsentry-pro`` package is installed, its
    ``simsentry_pro.actors.start_actor_driver`` function is returned.
    The driver moves dynamic actor models via the ``set_entity_state``
    service at ~10 Hz.
    """
    try:
        from simsentry_pro.actors import start_actor_driver

        return start_actor_driver
    except ImportError:
        return None


def _get_actor_driver_armer():
    """Return the actor driver arm function from simsentry-pro, or ``None``.

    ``simsentry_pro.actors.arm_actor_driver`` sets the running driver's
    t=0 to the dispatch stamp; until then it holds every actor at its
    first waypoint.
    """
    try:
        from simsentry_pro.actors import arm_actor_driver

        return arm_actor_driver
    except ImportError:
        return None


def _get_rosbag_subscription_check():
    """Return simsentry-pro's read of the topics the rosbag has not subscribed to, or ``None``.

    Returns:
        ``simsentry_pro.rosbag.unsubscribed_gate_topics`` when simsentry-pro
        is installed. Given the work folder and the extra gate topics, it names
        each gate topic the recorder's log does not show a subscription to yet.
    """
    try:
        from simsentry_pro.rosbag import unsubscribed_gate_topics

        return unsubscribed_gate_topics
    except ImportError:
        return None


def _get_rosbag_recorder():
    """Return the rosbag recorder functions from simsentry-pro, or ``None``.

    When the ``simsentry-pro`` package is installed, a
    ``(start_rosbag, stop_rosbag)`` tuple from ``simsentry_pro.rosbag``
    is returned. The recorder captures a fixed topic set (``/odom``,
    ``/scan``, ``/tf``, ``/tf_static``, ``/clock``, ``/cmd_vel``) at
    full sensor frequency alongside the
    :class:`~simsentry.eval.metrics.MetricsCollector`. Otherwise
    returns ``None`` and the collector's own topic streams are the sole
    telemetry source.
    """
    try:
        from simsentry_pro.rosbag import start_rosbag, stop_rosbag

        return start_rosbag, stop_rosbag
    except ImportError:
        return None


def _get_rosbag_analyzer():
    """Return the rosbag analysis function from simsentry-pro, or ``None``.

    When ``simsentry-pro`` is installed, its
    ``simsentry_pro.rosbag_analysis.analyze_bag`` function is returned.
    The runner invokes it between metrics collection and gate
    evaluation to fill in
    :attr:`~simsentry.eval.metrics.MetricsSnapshot.rosbag_metrics`,
    which the gate evaluator then prefers over the collector's fields.
    Otherwise returns ``None`` and gates read the collector's snapshot.
    """
    try:
        from simsentry_pro.rosbag_analysis import analyze_bag

        return analyze_bag
    except ImportError:
        return None


def _get_isaac_suite_runner():
    """Return the Isaac suite runner from simsentry-pro, or ``None``.

    When ``simsentry-pro`` is installed, its
    ``simsentry_pro.isaac_runner.run_isaac_suite`` is returned. It runs every
    ``--engine isaac`` seed in a child process, because ``SimulationApp``'s
    shutdown ends the process that booted it. At ``--parallel 1`` that is one
    boot per seed and rep; at ``--parallel N`` it is N distinct seeds packed
    into the envs of one ``SimulationApp``. Reps reduce to worst-of-N per seed
    either way. Otherwise returns ``None``.
    """
    try:
        from simsentry_pro.isaac_runner import run_isaac_suite

        return run_isaac_suite
    except ImportError:
        return None


def _get_isaac_ros_cli_env():
    """Return simsentry-pro's environment for a system ``ros2`` started before the engine, or ``None``.

    Returns:
        ``simsentry_pro.adapters.isaac.launcher_ros_cli_env``, which removes
        the Isaac Sim install's Python and libraries from the paths, when
        simsentry-pro is installed. Otherwise ``None``.
    """
    try:
        from simsentry_pro.adapters.isaac import launcher_ros_cli_env

        return launcher_ros_cli_env
    except ImportError:
        return None


def _get_pro_license_gate():
    """Return simsentry-pro's license gate and the error it raises, or ``None``.

    Returns:
        A ``(require_pro_license, ProLicenseError)`` pair when simsentry-pro
        is installed, otherwise ``None``.
    """
    try:
        from simsentry_pro.license import ProLicenseError, require_pro_license
    except ImportError:
        return None
    return require_pro_license, ProLicenseError


def _get_pinned_asset_resolver():
    """Return the Pro function that points a pinned Isaac USD at this host's copy, or ``None``.

    Returns:
        ``simsentry_pro.robots.pinned_assets.with_pinned_copy`` when
        simsentry-pro is installed, otherwise ``None``.
    """
    try:
        from simsentry_pro.robots.pinned_assets import with_pinned_copy
    except ImportError:
        return None
    return with_pinned_copy


def _pro_license_refusal(feature: str) -> str | None:
    """Return why a Pro *feature* cannot run on this install, or ``None`` when it can.

    Args:
        feature: The feature's name, the subject of the returned sentence.

    Returns:
        ``None`` when a valid simsentry-pro license resolves. Otherwise
        simsentry-pro's own decline text, or a sentence naming the package
        when it is not installed.
    """
    gate = _get_pro_license_gate()
    if gate is None:
        return f"{feature} requires simsentry-pro, which is not installed."
    require_license, license_error = gate
    try:
        require_license(feature)
    except license_error as exc:
        return str(exc)
    return None


def _dynamic_actor_refusal(seed: ScenarioSeed) -> str | None:
    """Return why *seed*'s dynamic actors cannot run on this install, or ``None`` when they can."""
    if not seed.actors_dynamic:
        return None
    refusal = _pro_license_refusal("Driving dynamic actors")
    if refusal is None:
        return None
    count = len(seed.actors_dynamic)
    return (
        f"The seed has {count} dynamic actor{'' if count == 1 else 's'}. {refusal} "
        "To run the seed without its actors, remove actors.dynamic from it."
    )


def _resolve_robot_model(project_config: "ProjectConfig | None") -> str:
    """Return the robot-under-test model token (``robot.model``).

    The CLI has already folded ``--robot`` into the project config, so the
    config token is the fully resolved robot under test; ``None`` falls back
    to the :class:`RobotConfig` default model. The token round-trips through
    ``--robot`` / ``robot.model``, which is what replay provenance needs.
    """
    if project_config is not None:
        return project_config.robot.model
    return _ProjectRobotConfig().model


def _resolve_robot_profile_for_run(
    project_config: "ProjectConfig | None",
    *,
    engine: str,
    sdf_output_dir: Path | None = None,
) -> "RobotProfile":
    """Resolve the robot under test from project config (CLI folds in --robot).

    The robot always comes from the project config: the seed describes only the
    scenario, so one seed library verifies any robot. A direct call with no
    config falls back to the :class:`RobotConfig` default model. On Isaac Sim
    the profile of a built-in robot whose USD files are pinned points at this
    host's verified copy of them.

    Args:
        project_config: The project config, or ``None`` for the default robot.
        engine: Engine name, forwarded to a custom (BYOS) profile materializer.
        sdf_output_dir: Per-worker directory for a custom robot's URDF→SDF
            conversion, so concurrent workers never share one SDF path.

    Returns:
        The resolved :class:`~simsentry.robot_profile.RobotProfile`.

    Raises:
        ValueError, FileNotFoundError, RuntimeError: If the model is unknown,
            a custom profile cannot be materialized, or the verified copy of a
            pinned robot's USD files is missing or fails its check.
    """
    robot_cfg = project_config.robot if project_config is not None else _ProjectRobotConfig()
    if project_config is not None and robot_cfg.model == "custom":
        return materialize_custom_profile(
            project_config, engine=engine, sdf_output_dir=sdf_output_dir
        )
    profile = resolve_robot_profile(robot_cfg.model)
    if engine == "isaac":
        with_pinned_copy = _get_pinned_asset_resolver()
        if with_pinned_copy is not None:
            profile = with_pinned_copy(profile)
    # Fold in robot.contact_exclude_links from simsentry.yaml so a user on a
    # stock TB3 can spare a sacrificial skid from the collisions gate.
    # Merge (not replace) so the profile's own excludes survive; copy so the
    # cached registry profile is never mutated.
    if robot_cfg.contact_exclude_links:
        merged = list(
            dict.fromkeys(
                [
                    *profile.collision.exclude_links,
                    *robot_cfg.contact_exclude_links,
                ]
            )
        )
        profile = profile.model_copy(
            update={"collision": profile.collision.model_copy(update={"exclude_links": merged})}
        )
    # Same fold-in for the spawn-height override, so it works on stock
    # models, not just BYOS.
    if robot_cfg.spawn_z_offset is not None:
        profile = profile.model_copy(update={"spawn_z_offset": robot_cfg.spawn_z_offset})
    if robot_cfg.footprint is not None or robot_cfg.scan_offset is not None:
        outline = merge_outline(robot_cfg.footprint, robot_cfg.scan_offset, None, profile.outline)
        profile = profile.model_copy(update={"outline": outline})
    return profile


def _nav2_config_error(nav2_params_path: Path | None, bt_xml_path: Path | None) -> str | None:
    """Return why the run cannot launch Nav2 with the files the config names, or ``None``.

    Args:
        nav2_params_path: The resolved ``navigation.nav2_params``, or ``None``.
        bt_xml_path: The resolved ``navigation.behavior_tree``, or ``None``.

    Returns:
        The message for a missing params file, a params file whose node names
        the run cannot launch, or a missing behavior tree, in that order.
        ``None`` when the run can launch both.
    """
    # Path.exists raises on a path under a directory the run cannot enter; os.path.exists says False.
    if nav2_params_path is not None and not os.path.exists(nav2_params_path):
        return f"Nav2 params file not found: {nav2_params_path}"
    name_error = nav2_params_name_error(nav2_params_path)
    if name_error is not None:
        return name_error
    if bt_xml_path is not None and not os.path.exists(bt_xml_path):
        return f"Nav2 behavior tree file not found: {bt_xml_path}"
    return None


def _robot_envelope_error(
    seed: ScenarioSeed,
    profile: "RobotProfile",
    project_config: "ProjectConfig | None",
    engine: str,
) -> str | None:
    """Return why the robot cannot drive *seed*, or ``None`` when it fits.

    Args:
        seed: The scenario seed about to run.
        profile: The resolved robot under test.
        project_config: The project config, or ``None`` for defaults.
        engine: The engine the scenario runs on.

    Returns:
        A message naming the robot's planning radius and the widest one the
        layout admits. ``None`` when the robot fits, its outline is unknown,
        or the check could not run. An unchecked scenario still produces real
        verdicts, so it never becomes a false pass.
    """
    if profile.outline is None:
        return None
    try:
        from simsentry.tools.visualize_seed import build_layout_geometry, robot_envelope_warnings

        geometry = build_layout_geometry(seed)
        findings = robot_envelope_warnings(
            seed,
            geometry,
            profile.outline,
            resolve_costmap_robot_radius(project_config, profile, engine),
        )
    except Exception as exc:
        logger.warning("[%s] Robot envelope check unavailable: %s", seed.id, exc)
        return None
    for finding in findings:
        if finding.severity == "FAIL":
            return f"{finding.message}. Run this robot on a seed sized for it"
        logger.warning("[%s] %s", seed.id, finding.message)
    return None


def _seed_check_error(seed: ScenarioSeed, outline: RobotOutline | None) -> str | None:
    """Return why ``simsentry validate`` fails *seed*, or ``None`` when it passes.

    Args:
        seed: The scenario seed about to run.
        outline: The robot under test's outline. A robot smaller than the
            default robot radius has the start and goal clearance checked
            against its own planning radius.

    Returns:
        A one-line message quoting every FAIL finding of the seed checks.
        ``None`` when the seed has none, or when the checks could not run.
        A WARN finding is logged and never stops the run.
    """
    try:
        from simsentry.tools.visualize_seed import validate_seed

        findings = validate_seed(seed, outline=outline)
    except Exception as exc:
        logger.warning("[%s] Seed checks unavailable: %s", seed.id, exc)
        return None
    fails = [finding.message for finding in findings if finding.severity == "FAIL"]
    for finding in findings:
        if finding.severity == "WARN":
            logger.warning("[%s] %s", seed.id, finding.message)
    if not fails:
        return None
    return f"The seed fails simsentry validate: {'; '.join(fails)}. Fix the seed before running it"


def _seed_refusal(
    seed: ScenarioSeed,
    profile: "RobotProfile",
    project_config: "ProjectConfig | None",
    engine: str,
) -> tuple[str, ErrorKind] | None:
    """Return why *seed* cannot run with the robot under test, or ``None`` when it can.

    Args:
        seed: The scenario seed about to run.
        profile: The resolved robot under test.
        project_config: The project config, or ``None`` for defaults.
        engine: The engine the scenario runs on.

    Returns:
        ``(message, error_kind)``: ``"config"`` for a seed that fails
        ``simsentry validate``, else ``"robot_out_of_envelope"`` for a robot
        too wide for the seed's route. ``None`` when neither applies.
    """
    message = _seed_check_error(seed, profile.outline)
    if message is not None:
        return message, "config"
    message = _robot_envelope_error(seed, profile, project_config, engine)
    if message is not None:
        return message, "robot_out_of_envelope"
    return None


_VALID_ENGINES: frozenset[str] = frozenset({"gazebo", "isaac"})


def _select_adapter(engine: str, profile: "RobotProfile", headless: bool) -> "EngineAdapter":
    """Construct the engine adapter for *engine*.

    Construction is cheap and does not start the engine. The runner
    enters the adapter (and, for Isaac Sim, boots ``SimulationApp``) at
    the launch phase.

    Args:
        engine: A validated engine name (see :data:`_VALID_ENGINES`).
        profile: The resolved robot profile for the robot under test.
        headless: Whether to run the engine without a GUI.

    Returns:
        An un-entered :class:`~simsentry.adapters.isaac.EngineAdapter`.

    Raises:
        RuntimeError: If *engine* is ``"isaac"`` but ``simsentry-pro``
            (which provides the Isaac Sim adapter) is not installed.
        ValueError: If the Isaac adapter rejects *profile* (e.g., a
            BYOS profile carrying no Isaac USD asset).
    """
    if engine == "gazebo":
        return GazeboAdapter(profile)
    isaac_cls = _get_isaac_adapter()
    if isaac_cls is None:
        raise RuntimeError(
            "Isaac Sim adapter not available: install simsentry-pro to use --engine isaac."
        )
    return isaac_cls(profile=profile, headless=headless)


ErrorKind = Literal[
    "infrastructure",
    "robot_refused",
    "config",
    "setup_timeout",
    "gates_inconclusive",
    "robot_out_of_envelope",
    "interrupted",
]


MAPS_DIR_NAME: str = "maps"
"""Folder in a scenario's work folder that Phase 4 writes the map into."""


def scenario_map_yaml_path(work_dir: Path, seed_id: str) -> Path:
    """Return where Phase 4 writes the map of *seed_id* in *work_dir*.

    Args:
        work_dir: The scenario's work folder.
        seed_id: The seed's id.

    Returns:
        The map's YAML file, whose ``.pgm`` sits beside it.
    """
    return Path(work_dir) / MAPS_DIR_NAME / f"{seed_id}.yaml"


def interrupted_message(exc: KeyboardInterrupt) -> str:
    """Return the error text for a scenario that an interrupt ended before its verdict."""
    return (
        f"Interrupted by {interrupt_signal_name(exc)} before the scenario finished, "
        "so there is no verdict."
    )


class ScenarioResult(BaseModel):
    """Outcome of a single scenario execution.

    Attributes:
        seed_id: Identifier of the scenario seed that was run.
        status: Overall outcome: ``"passed"``, ``"failed"``,
            ``"error"``, or ``"timeout"``.
        goal_reached: Whether the robot reached the navigation goal:
            Nav2 reported success and, when the run recorded a
            world-frame track, the robot was then within Nav2's own goal
            tolerance plus
            :data:`~simsentry.eval.gates.GOAL_ARRIVAL_ALLOWANCE_M` of
            the goal.
        duration_s: Wall-clock seconds from scenario start through
            ROS-stack teardown, stamped before the replay bundle is
            serialized so bundle and in-memory result agree.
        nav_duration_s: Wall-clock seconds from goal dispatch to
            navigation result, or ``None`` if navigation was never
            attempted.
        nav_dispatch_sim_s: The simulator clock at goal dispatch, in
            absolute seconds: the origin the sim-time navigation budget,
            the actor timeline and the recorded speed tracks share.
            ``None`` when ``/clock`` was never observed or navigation
            was never attempted.
        nav_sim_duration_s: Sim-seconds from goal dispatch to navigation
            result, ``None`` on the same conditions.
        nav_timeout_reason: Which bound ended a navigation that timed out:
            ``"sim_budget_spent"``, ``"sim_clock_stalled"`` (the engine
            stopped advancing its clock), ``"wall_budget_spent"`` (no
            ``/clock`` observed) or ``"wall_backstop"`` (the action
            client's outer wall-clock bound). ``None`` unless
            ``nav_status`` is ``"timeout"``.
        nav_status: Raw status string returned by the Nav2 action
            client (e.g. ``"succeeded"``, ``"aborted"``, ``"handshake_lost"``),
            :data:`GOAL_UNVERIFIED_STATUS` when ground truth contradicted
            a reported success, :data:`ENGINE_EXITED_STATUS` when the
            simulator exited during the drive, :data:`NAV2_EXITED_STATUS`
            when the nav stack did, :data:`SECOND_CLOCK_STATUS` when
            another process published the run's clock,
            :data:`~simsentry.adapters.nav2.NAV_GOAL_REJECTED_STATUS`
            when Nav2 rejected the goal,
            :data:`~simsentry.adapters.nav2.NAV_GOAL_CLIENT_EXITED_STATUS`
            when the goal never reached it, :data:`TF2_DEADLOCK_STATUS` when
            a tf2 build that can deadlock stopped a costmap's transform
            buffer, :data:`~simsentry.cpu_wait.HOST_CPU_SHORT_STATUS` when the
            host left the run short of CPU, or ``None``.
        error_message: Human-readable error description when
            ``status == "error"``, or the setup step a setup timeout
            ran out before.
        error_kind: Who owns a scenario that ended without a verdict, set
            where the error is raised. ``"infrastructure"`` is the engine,
            Nav2, a launched process or the host. ``"robot_refused"`` is a
            robot that failed a check the run makes before it drives.
            ``"config"`` is a file or setting the run was given.
            ``"setup_timeout"`` is the wall-clock setup budget running out
            before the goal was sent. ``"gates_inconclusive"`` is a gate
            the seed defines that was not measured.
            ``"robot_out_of_envelope"`` is a robot too wide for the seed's
            route. ``"interrupted"`` is a run stopped by SIGINT or SIGTERM
            (a Ctrl-C, a canceled CI job) before the scenario finished.
            Every ``error`` has one, a timeout has one only when it is a
            setup timeout, and a pass or a failure has none.
        phases_completed: Ordered list of phase labels that completed
            successfully before the scenario ended.
        gate_evaluation: Per-gate verdicts and aggregate pass/fail
            summary, or ``None`` if gates were not evaluated (e.g.
            early error before navigation).
        metrics: Accumulated telemetry snapshot from the metrics
            collector, or ``None`` if collection was not started.
        engine: Simulation engine backend the scenario ran on:
            ``"gazebo"`` (default) or ``"isaac"``. Threads engine
            provenance through to cross-engine comparison and the
            JUnit report's per-testcase engine attribute.
        robot_model: The robot-under-test ``robot.model`` token the run
            resolved (e.g. ``"turtlebot3_burger"``, ``"custom"``), or
            ``None`` when a deserialized result omits it. Recorded so a
            replay re-verifies the robot that produced the verdict.
        ros_domain_id: The ROS domain the scenario's ROS 2 graph ran on, or
            ``None`` when the scenario never ran on one.
        site_policy: The site policy the gates were judged against,
            or ``None`` when the run used the seed's own limits.
        robot_top_speed_mps: The robot's commanded top speed, or ``None``
            when unknown.
        robot_top_speed_source: Where the top speed came from (``config``,
            ``nav2_params``, ``profile`` or ``isaac_bake_cap``), or ``None``
            when unknown.
        unreachable_gates: Speed gates and zones whose limit, plus the speed
            tolerance, is at or above the robot's commanded top speed. They
            are not expected to trip, so a pass on one did not exercise it.
        scan_source: The form the robot's lidar published: ``"laser_scan"``
            when ``/scan`` came from the robot itself, ``"point_cloud"``
            when the engine derived it from a point cloud, or ``None`` when
            the run ended before the sensor was read. Recorded so what
            Nav2 saw can be traced to its sensor form.
        scan_band: The height band the point-cloud converter kept, measured
            from the settled robot, or ``None`` when ``/scan`` came from the
            robot itself or the run ended before the band was measured.
        physics_thread: What a Gazebo run recorded about gzserver's physics thread
            and the priority SimSentry gave it, or ``None`` on Isaac or when the run
            ended before the world started.
        robot_outline: The plan-view body polygon the clearance gate placed
            on the track, or ``None`` when the robot's outline was unknown
            or the run ended before its profile resolved.
        drive_probe: What the drive probe measured at spawn: idle drift,
            forward response, turn floor and any conflict with Nav2's
            first turn step. ``None`` when no probe ran.
        zone_filters: One record per zone kind the seed carries, saying
            whether its mask reached the nav stack. Empty when the seed
            has no zones, or when the run ended before its filter servers
            came up.
        localization_wait: What the localization wait read before the goal
            was sent, or ``None`` when the run ended before Phase 9.
        actor_releases: One record per dynamic actor saying whether the
            robot's progress released it. Empty when the seed has no
            dynamic actors, or when the actor driver recorded nothing.
        owned_process_exits: Each process the run owns that it saw exit
            during the drive or right after it, with what the exit cost.
        stack_silences: What the Nav2 silence checks read of the drive:
            each check's longest gap and its first silence. ``None`` when the
            run sent no goal or read no clock.
        stall_after_failure: The stall of the stack the drive found on a run
            whose robot failed a gate, by the name a run with no failed gate
            reports it under: ``nav2_heartbeat_lost``, ``nav2_server_timeout``,
            ``nav2_cmd_vel_silent``, ``stack_input_silent``,
            ``nav2_map_odom_silent`` or ``owned_process_exited``. ``None`` on a
            run with no such stall or no failed gate.
        restart_reason: Why the engine was started a second time for this
            run. ``None`` when the first start ran it.
        cpu_wait: What a Gazebo run read of the waits for a CPU of the threads
            it started at a lower priority than the simulator,
            or ``None`` on Isaac, on a host that does not count them, and on
            a result that is not one run's.
        bundle_rep: On the worst-of-N result of more than one rep, the rep
            whose run the replay bundle holds. ``None`` otherwise.
        gate_reps: On such a result, the rep each gate's verdict came
            from, by gate name. Empty otherwise.
        seed_file: The seed file a suite left out because it did not load.
            Set only on that ``config`` error, which never ran and has no
            replay bundle.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    status: Literal["passed", "failed", "error", "timeout"]
    goal_reached: bool = False
    duration_s: float = 0.0
    nav_duration_s: float | None = None
    nav_dispatch_sim_s: float | None = None
    nav_sim_duration_s: float | None = None
    nav_timeout_reason: NavTimeoutReason | None = None
    nav_status: str | None = None
    error_message: str | None = None
    error_kind: ErrorKind | None = None
    phases_completed: list[str] = Field(default_factory=list)
    gate_evaluation: GateResults | None = None
    metrics: MetricsSnapshot | None = None
    suite_started_at: str | None = None
    engine: Literal["gazebo", "isaac"] = "gazebo"
    robot_model: str | None = None
    ros_domain_id: int | None = None
    site_policy: SitePolicy | None = None
    robot_top_speed_mps: float | None = None
    robot_top_speed_source: str | None = None
    unreachable_gates: list[str] = Field(default_factory=list)
    scan_source: ScanSource | None = None
    scan_band: ScanBand | None = None
    physics_thread: PhysicsThreadPriority | None = None
    robot_outline: RobotOutline | None = None
    drive_probe: DriveProbeRecord | None = None
    zone_filters: list[ZoneFilterRecord] = Field(default_factory=list)
    localization_wait: LocalizationWait | None = None
    actor_releases: list[ActorRelease] = Field(default_factory=list)
    owned_process_exits: list[OwnedExit] = Field(default_factory=list)
    stack_silences: StackSilenceRead | None = None
    stall_after_failure: str | None = None
    restart_reason: str | None = None
    cpu_wait: CpuWaitRead | None = None
    bundle_rep: int | None = None
    gate_reps: dict[str, int] = Field(default_factory=dict)
    seed_file: str | None = None

    @model_validator(mode="after")
    def _error_kind_matches_status(self) -> "ScenarioResult":
        if self.status == "error":
            valid = self.error_kind is not None and self.error_kind != "setup_timeout"
        elif self.status == "timeout":
            valid = self.error_kind in (None, "setup_timeout")
        else:
            valid = self.error_kind is None
        if not valid:
            raise ValueError(
                f"error_kind {self.error_kind!r} does not fit a {self.status!r} result"
            )
        return self


# Minimum seconds we're willing to pass as a sub-timeout. Avoids
# handing a zero or negative value to an adapter, which would cause
# an immediate (and confusing) TimeoutError.
_MIN_PHASE_TIMEOUT_S: int = 1

# How a setup budget message names each phase. Both filter kinds launch in one
# call, so they share a label and their times add up.
_SETUP_PHASE_LABELS: dict[str, str] = {
    "load_seed": "seed load",
    "generate_world": "world generation",
    "inject_dynamic_actors": "actor injection",
    "generate_map": "map generation",
    "launch_engine": "engine launch",
    "read_robot_asset": "robot asset read",
    "spawn_robot": "robot spawn",
    "drive_preflight": "drive preflight",
    "bridge_preflight": "bridge preflight",
    "robot_state_publisher": "robot_state_publisher",
    "keepout_filter_servers": "costmap filter servers",
    "speed_filter_servers": "costmap filter servers",
    "launch_nav2": "Nav2 launch",
    "wait_localization": "localization wait",
    "start_metrics": "metrics start",
    "start_rosbag": "rosbag start",
    "wait_gate_streams": "gate stream start",
    "start_actor_driver": "actor driver start",
    "warm_lidar": "lidar warmup",
    "start_scan_converters": "scan converters",
    "build_contact_recorders": "contact recorders",
    "build_actor_drivers": "actor drivers",
    "reset_ros2_daemon": "ros2 daemon restart",
}


def _spawn_error_kind(exc: Exception) -> ErrorKind:
    """Return who owns a failure raised while the robot's model was read or spawned."""
    if isinstance(exc, RobotRefusedError):
        return "robot_refused"
    if isinstance(
        exc,
        (UrlReferenceError, MissingMeshError, UnreadableMeshError, NoContactSensorLinkError),
    ):
        return "config"
    return "infrastructure"


# The nav goal's binding deadline is sim time (from /clock), but the goal
# subprocess still needs a wall-clock cap so a scenario whose sim clock died
# can't wedge forever. The cap is the sim budget stretched by the slowest
# real-time factor we tolerate, plus a fixed margin (deliberately loose, it
# must never bind before the sim-time deadline on a healthy-but-slow host)
# (emulated dev hosts have measured RTF ≈ 0.2; 0.1 leaves 2× headroom).
_MIN_EXPECTED_SIM_RATE: float = 0.1
_NAV_WALL_BACKSTOP_MARGIN_S: int = 60

# Wall-seconds without /clock progress before the deadline predicate treats
# the sim clock as dead and times the scenario out; this keeps a hung engine
# aborting in minutes instead of waiting out the stretched wall backstop.
_CLOCK_STALL_WINDOW_S: float = 120.0

# Lost-goal-handshake detector. A healthy Nav2 accepts a goal in well under a
# second. A client still unacknowledged this long after dispatch, with no goal
# started in Nav2's log, is waiting on a response it will never get.
_HANDSHAKE_WINDOW_S: float = 30.0

GOAL_UNVERIFIED_STATUS: str = "goal_unverified"
ENGINE_EXITED_STATUS: str = "engine_exited"
SECOND_CLOCK_STATUS: str = "second_clock"
ACTOR_DRIVER_EXITED_STATUS: str = "actor_driver_exited"
GATE_STREAM_NOT_STARTED_STATUS: str = "gate_stream_not_started"
NAV2_EXITED_STATUS: str = "nav2_exited"
TF2_DEADLOCK_STATUS: str = "tf2_deadlock"
NAV2_SERVER_TIMEOUT_STATUS: str = "nav2_server_timeout"
NAV2_HEARTBEAT_LOST_STATUS: str = "nav2_heartbeat_lost"

# The file the actor driver writes once the engine has accepted its first
# actor pose, which is what Phase 12 waits for.
ACTOR_DRIVER_READY_NAME: str = "actor_driver.ready"
ACTOR_DRIVER_LOG_NAME: str = "actor_driver.log"
# The driver allows 10 s for each of the two Gazebo services it needs, so
# the wait covers both plus its first pose write.
_ACTOR_DRIVER_READY_TIMEOUT_S: float = 30.0
_ACTOR_DRIVER_READY_POLL_S: float = 0.05
# The driver ends its tick, then reads, stops and reads each actor before its closing write, up to 2 s each.
ACTOR_DRIVER_STOP_S: float = 10.0
ACTOR_RECORD_STALLED_STATUS: str = "actor_record_stalled"
# A kinematic actor keeps moving while no update reaches it, and 1,970 Gazebo runs had gaps up to 1.0 s.
ACTOR_RECORD_GAP_LIMIT_S: float = 2.0
# The driver rewrites the record once a second, and the drive reads it every 0.25 s.
_ACTOR_RECORD_AGE_LIMIT_S: float = ACTOR_RECORD_GAP_LIMIT_S + 1.0 + 0.25


class GoalCrossCheck(NamedTuple):
    """The navigation outcome after the goal cross-check.

    Attributes:
        goal_reached: Whether the robot reached the goal: Nav2 reported
            success and, when the run recorded a world-frame track, the
            robot was within the distance limit of the seed goal.
        nav_status: Nav2's status, or :data:`GOAL_UNVERIFIED_STATUS` when
            the recorded position contradicted a reported success.
        end_distance_m: World-frame distance from *end_pose* to the seed
            goal, or ``None`` when the run recorded no world-frame track.
        end_pose: The world-frame ``(x, y, yaw)`` the distance was read
            at, or ``None`` when the run recorded no world-frame track.
        instant: The instant *end_pose* is the track's sample of.
    """

    goal_reached: bool
    nav_status: str
    end_distance_m: float | None
    end_pose: tuple[float, float, float] | None
    instant: EndPoseInstant = "last_sample"


class ResultInstant(NamedTuple):
    """When a navigation that reported success ended, on the simulator clock.

    Attributes:
        sim_s: The simulator-clock time.
        source: ``"nav2_result"`` when Nav2's log gave the instant, and
            ``"goal_client_return"`` when the goal client's return stands
            in for it.
    """

    sim_s: float
    source: EndPoseInstant


def nav_result_instant(drive: "DriveOutcome", nav2_log: Path) -> ResultInstant | None:
    """Return the instant a reported success is checked at.

    The instant is the stamp of the line bt_navigator logs when it sends
    the success, converted to simulation time. The goal client returns later,
    so its return stands in when the log holds no such line, the clock
    pairs do not span the stamp, or the stamp falls outside the drive.

    Args:
        drive: What the drive left.
        nav2_log: Nav2's container log.

    Returns:
        The instant and where it comes from, or ``None`` when no clock
        sample marks the drive's end.
    """
    if drive.dispatch_sim_s is None or drive.sim_duration_s is None:
        return None
    returned_s = drive.dispatch_sim_s + drive.sim_duration_s
    wall_s = find_goal_succeeded_wall_s(nav2_log)
    logged_s = wall_to_sim(drive.wall_sim_pairs)(wall_s) if wall_s is not None else None
    if logged_s is None or not drive.dispatch_sim_s <= logged_s <= returned_s:
        return ResultInstant(returned_s, "goal_client_return")
    return ResultInstant(logged_s, "nav2_result")


def cross_check_goal(
    nav_status: str,
    goal: Pose,
    snapshot: MetricsSnapshot,
    *,
    seed_id: str,
    tolerance: GoalTolerance,
    result: ResultInstant | None = None,
) -> GoalCrossCheck:
    """Read where the robot was when the navigation ended, and check a Nav2 success against it.

    Nav2 judges the goal on the localizer's believed pose. The position
    comes from the world-frame track the zone gates read. Every outcome
    records it, so a timeout or an abort says how far short the robot
    stopped, at the track's last sample
    (:func:`~simsentry.eval.gates.track_end`). A reported success is read
    at *result*, so what moves the robot after it is not judged. It
    fails as :data:`GOAL_UNVERIFIED_STATUS` when the robot was then
    further from the goal than Nav2's own goal tolerance plus
    :data:`~simsentry.eval.gates.GOAL_ARRIVAL_ALLOWANCE_M`. Only a
    reported success is ever flipped: a stack that never claimed the goal
    is not given one. A run whose track is empty, lost its subscriber, or
    stopped too long before the run did, keeps Nav2's verdict and logs
    that it stands alone, so a recorder that failed never fails the robot.

    Args:
        nav_status: The status string the Nav2 action client returned.
        goal: The seed's world-frame goal pose.
        snapshot: The run's finalized metrics, holding the track.
        seed_id: Seed identifier for log lines.
        tolerance: The position tolerance of the launched goal checker.
        result: The instant a reported success is checked at, or ``None``
            when no clock sample marks it. A success is then checked at the
            track's last sample.

    Returns:
        The cross-checked outcome.
    """
    end = track_end(snapshot)
    succeeded = nav_status == "succeeded"
    if end.pose is None:
        if end.tail_silence_s is not None:
            logger.warning(
                "[%s] The world-frame track [%s] ended %.0f s before the run did, so where "
                "the robot ended is unknown and goal_reached is based on Nav2's report alone",
                seed_id,
                end.source,
                end.tail_silence_s,
            )
        elif succeeded:
            logger.warning(
                "[%s] No world-frame track was recorded; goal_reached is based on Nav2's "
                "report alone",
                seed_id,
            )
        return GoalCrossCheck(succeeded, nav_status, None, None)

    pose = end.pose
    instant: EndPoseInstant = "last_sample"
    if succeeded and result is not None:
        pose_at_result = track_pose_at(snapshot, result.sim_s)
        if pose_at_result is not None:
            pose, instant = pose_at_result, result.source
    x, y, _ = pose
    distance = math.hypot(x - goal.x, y - goal.y)
    if not succeeded:
        logger.info(
            "[%s] Navigation ended as %s with the robot %.2f m from the goal",
            seed_id,
            nav_status,
            distance,
        )
        return GoalCrossCheck(False, nav_status, distance, pose)
    where = end_pose_instant_text(instant)
    line_m = goal_line_m(tolerance.tolerance_m)
    if distance > line_m:
        logger.error(
            "[%s] Nav2 reported success with the robot %.2f m from the goal %s, more than "
            "%.2f m: %s %.2f m, plus %.2f m for Nav2's localization error. The robot was at "
            "(%.2f, %.2f) and the goal is at (%.2f, %.2f)",
            seed_id,
            distance,
            where,
            line_m,
            tolerance.source,
            tolerance.tolerance_m,
            GOAL_ARRIVAL_ALLOWANCE_M,
            x,
            y,
            goal.x,
            goal.y,
        )
        return GoalCrossCheck(False, GOAL_UNVERIFIED_STATUS, distance, pose, instant)
    logger.info(
        "[%s] The robot was %.2f m from the goal %s, within %.2f m, which confirms Nav2's result",
        seed_id,
        distance,
        where,
        line_m,
    )
    return GoalCrossCheck(True, nav_status, distance, pose, instant)


def measure_end_belief(
    pose: AmclPose | None,
    snapshot: MetricsSnapshot,
    *,
    seed_id: str,
) -> BeliefError | None:
    """Pair AMCL's last pose with the run's world-frame track, and log the error.

    Args:
        pose: AMCL's last pose, read after the drive, or ``None`` when the
            read returned none.
        snapshot: The run's finalized metrics, holding the track.
        seed_id: Seed identifier for log lines.

    Returns:
        The error, or ``None`` when there is no pose or the track holds no
        sample near its stamp.
    """
    if pose is None:
        return None
    track, source, _ = effective_speed_track(snapshot)
    error = end_belief_error(track, source, pose)
    if error is None:
        logger.info(
            "[%s] The world-frame track [%s] contains no sample within %.1f s of AMCL's last "
            "pose (sim %.1f s), so no localization error is recorded",
            seed_id,
            source,
            PAIRING_LIMIT_S,
            pose.stamp_s,
        )
    else:
        logger.info("[%s] Localization at the end of the run: %s", seed_id, error.describe())
    return error


class DriveOutcome(BaseModel):
    """What a drive left for :func:`judge_drive`.

    Attributes:
        nav_result: The goal client's result as
            :func:`~simsentry.adapters.nav2.send_nav_goal` returns it.
        dispatch_sim_s: The simulation time the goal was sent at, or
            ``None`` when no clock was read.
        sim_duration_s: The drive's simulation seconds, or ``None`` when no
            clock was read.
        timeout_reason: The bound the drive's budget predicate tripped on,
            or ``None`` when it tripped on none.
        engine_exit: How the engine exited during the drive, or ``None``.
        second_clock: The second clock the run's clock monitor saw
            during the drive, or ``None``.
        nav2_exit: The Nav2 launch's exit status once it ended, or ``None``.
        actor_driver_exit: The exit status of an actor driver that failed,
            or ``None``.
        actor_record_stall: The actor whose record stopped gaining entries
            during the drive, or ``None``.
        amcl_pose: AMCL's last pose, read after the drive, or ``None``.
        owned_exit: The owned process whose exit ended the drive, or ``None``.
        owned_exits: Every owned process the run saw exit during the drive
            or right after it.
        wall_sim_pairs: The clock monitor's ``(wall, sim)`` pairs from the
            drive, which place Nav2's log lines in simulation time.
        stack_input_arrivals: The ``/scan`` and ``/odom`` messages in the
            order they arrived, keyed by topic, which the stack-input check
            reads.
        stack_topics: The recorder's bag the Nav2 silence checks read, or
            ``None`` when nothing was recorded.
        stack_topics_unread: Why that record covers less than the run, or
            ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    nav_result: dict[str, Any]
    dispatch_sim_s: float | None = None
    sim_duration_s: float | None = None
    timeout_reason: NavTimeoutReason | None = None
    engine_exit: EngineExit | None = None
    second_clock: SecondClock | None = None
    nav2_exit: int | None = None
    actor_driver_exit: int | None = None
    actor_record_stall: ActorRecordStall | None = None
    amcl_pose: AmclPose | None = None
    owned_exit: OwnedExit | None = None
    owned_exits: list[OwnedExit] = Field(default_factory=list)
    wall_sim_pairs: list[tuple[float, float]] = Field(default_factory=list)
    stack_input_arrivals: dict[str, list[StreamArrival]] = Field(default_factory=dict)
    stack_topics: StackTopicRecord | None = None
    stack_topics_unread: str | None = None


class _DriveCut(NamedTuple):
    """Something the run owns that ended the drive's verdict at an instant.

    Attributes:
        instant_s: The simulation time the gates are judged up to, or
            ``None`` when no clock was read.
        message: The error text, opening with *nav_status*.
        nav_status: The run's nav status when no gate failed before it.
    """

    instant_s: float | None
    message: str
    nav_status: str


def second_clock_text(second_clock: SecondClock, when: str, ending: str | None = None) -> str:
    """Return the error text of a run that saw *second_clock*.

    Args:
        second_clock: What the clock monitor saw.
        when: When the fall was read, e.g. ``"before Nav2 launch"``.
        ending: The first line of the error the run was ending with when
            the second clock was read, or ``None``.
    """
    text = f"{SECOND_CLOCK_STATUS}: {second_clock.describe(when)}"
    return text if not ending else f"{text} This run was ending with: {ending}"


def model_download_text(urls: Sequence[str], ending: str | None = None) -> str:
    """Return the error text of a run whose gzserver log names a model download.

    Args:
        urls: The URLs the log names.
        ending: The first line of the error the run was ending with, or
            ``None``.
    """
    one = len(urls) == 1
    text = (
        f"Gazebo downloaded, or tried to download, {'a file' if one else 'files'} during this "
        f"run: {', '.join(urls)}. The run has no verdict, because the robot Gazebo loaded "
        f"depends on the download server and the network. The robot's files reference "
        f"{'that URL' if one else 'those URLs'}, for example the SDF of an included model. "
        "Download the model's files, save them next to the robot's URDF or SDF, and reference "
        "each one by its local path. Write an included model's links into the robot's SDF itself, not as "
        "an include of a local copy."
    )
    return text if not ending else f"{text} This run was ending with: {ending}"


def drive_records(
    seed: ScenarioSeed,
    work_dir: Path,
    metrics: MetricsSnapshot,
    drive_probe: DriveProbeRecord | None,
    *,
    label: str,
    outline: RobotOutline | None = None,
) -> tuple[DriveProbeRecord | None, list[ActorRelease]]:
    """Return the drive probe record with its start offset, and the seed's actor releases.

    Args:
        seed: The scenario seed.
        work_dir: The directory holding the actor driver's position log.
        metrics: The run's metrics, holding the world-frame track.
        drive_probe: The drive probe's record, or ``None`` when no probe ran.
        label: Names the run in log lines.
        outline: The robot under test's outline, for each actor's speed
            range, or ``None`` for the default robot radius.

    Returns:
        The record with the robot's offset from the seed start when
        measurement began, and one release per dynamic actor. An actor that
        was never released, was released with the robot outside its speed
        range, waited short of the robot's lane or at its cleared area, or had
        its stop held short of the robot's line is logged as a warning.
    """
    start = seed.actors_robot.start
    record = fill_start_offset(
        drive_probe,
        metrics.ground_truth_speed_track,
        (start.x, start.y, start.yaw),
        label=label,
    )
    releases: list[ActorRelease] = []
    if seed.actors_dynamic:
        track, _, _ = effective_speed_track(metrics)
        releases = actor_releases(
            seed.actors_dynamic,
            read_trigger_records(work_dir),
            track,
            _actor_speed_ranges(seed, outline),
            read_lane_entry_holds(work_dir),
            read_cleared_area_holds(work_dir),
        )
        for release in releases:
            if not release.released:
                logger.warning("[%s] %s", label, release.describe())
            for note in (
                release.describe_speed_range(),
                release.describe_entry_hold(),
                release.describe_cleared_area_hold(),
                release.describe_stop_clamp(),
            ):
                if note is not None:
                    logger.warning("[%s] %s", label, note)
    return record, releases


def _actor_speed_ranges(
    seed: ScenarioSeed, outline: RobotOutline | None
) -> dict[int, tuple[tuple[float, float], ...]]:
    """Return each crossing or stopping actor's speed range for the robot, keyed by actor index.

    Args:
        seed: The scenario seed.
        outline: The robot under test's outline, or ``None`` for the default robot radius.

    Returns:
        The ranges, or ``{}`` when the seed has no plausible route or the
        measurement could not run.
    """
    try:
        from simsentry.tools.visualize_seed import build_layout_geometry, measure_actor_speed_ranges

        ranges = measure_actor_speed_ranges(seed, build_layout_geometry(seed), outline)
    except Exception as exc:
        logger.warning("[%s] Actor speed ranges unavailable: %s", seed.id, exc)
        return {}
    return {r.index: r.speeds_mps for r in ranges or [] if r.kind is not None}


def _record_world_clearance(
    judged: MetricsSnapshot,
    seed: ScenarioSeed,
    outline: RobotOutline | None,
    work_dir: Path,
) -> None:
    """Write the run's world clearance into *judged*, or why the run gives none.

    Args:
        judged: The part of the run the gates judge.
        seed: The scenario seed, whose world is measured.
        outline: The robot's plan-view outline, or ``None`` when unknown.
        work_dir: The directory holding the actors' record.
    """
    track, source, _ = effective_speed_track(judged)
    if outline is None:
        reading = WorldClearance(
            source=source, skip_reason="the robot's outline is unknown (set robot.footprint)"
        )
    else:
        actors, reason = read_actor_tracks(work_dir, len(seed.actors_dynamic))
        reading = (
            WorldClearance(source=source, skip_reason=reason)
            if reason is not None
            else measure_world_clearance(
                track,
                source,
                outline.footprint,
                (judged.start_stamp_s, judged.stop_stamp_s),
                static_bodies(seed),
                actors,
            )
        )
    judged.min_clearance_m = reading.min_clearance_m
    judged.min_clearance_stamp_s = reading.stamp_s
    judged.clearance_body = reading.body
    judged.clearance_source = reading.source
    judged.clearance_skip_reason = reading.skip_reason
    judged.clearance_samples = reading.samples
    judged.clearance_gap = reading.gap


def judge_drive(
    seed: ScenarioSeed,
    drive: DriveOutcome,
    snapshot: MetricsSnapshot,
    *,
    work_dir: Path,
    budget: SetupBudget,
    site_policy: SitePolicy | None,
    make_result: Callable[..., ScenarioResult],
    label: str,
    error_prefix: str = "",
    analyze_rosbag: Callable[[MetricsSnapshot], None] | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    speed_mask_served: bool = False,
    robot_outline: RobotOutline | None = None,
) -> ScenarioResult:
    """Judge a finished drive: name the failure that ended it, or judge the goal and the gates.

    An engine, a Nav2 launch or an actor driver that exited is an
    infrastructure error with a nav status of its own, and so is a second
    clock the run's monitor saw. So are a lost goal
    handshake, a goal Nav2 rejected, a goal client that ended with the goal
    never at Nav2, and a goal Nav2 did not reach because a tf2 build that can
    deadlock stopped a costmap's transform buffer. Any other drive is
    judged: the goal is checked against where the robot ended, AMCL's end
    belief and Nav2's drive lines are recorded, and the seed's gates decide
    the status. When a moving actor came into contact with the robot, the
    gates judge the run up to that contact
    (:func:`~simsentry.eval.actor_window.before_actor_contact`), a goal that
    failed has no verdict, and the result holds that part of the snapshot.

    Args:
        seed: The scenario seed.
        drive: What the drive left.
        snapshot: The run's finalized metrics. The goal outcome is written into it.
        work_dir: The directory holding the run's Nav2, goal client and actor
            driver logs.
        budget: The setup budget, which records the judging phases.
        site_policy: The site policy the gates are judged against, or
            ``None`` for the seed's own limits.
        make_result: Builds the runner's result from a status and the
            :class:`ScenarioResult` fields this function sets.
        label: Names the run in log lines.
        error_prefix: Starts the text of every drive error, e.g. ``"env 1: "``.
        analyze_rosbag: Fills the snapshot's rosbag metrics before the goal
            and gates are judged, or ``None`` when the run recorded no bag.
        robot_top_speed_mps: The robot's commanded top speed, or ``None``
            when unknown, for the speed-zone verdict's zone lines.
        robot_top_speed_source: Where the top speed came from, or ``None``
            when unknown.
        speed_mask_served: Whether the run served SimSentry's speed mask
            to Nav2, so the zone lines say how the mask drew each zone.
        robot_outline: The robot's plan-view outline the clearance gate
            places on the world-frame track, or ``None`` when unknown.

    Returns:
        The result *make_result* built.
    """
    nav_result = drive.nav_result
    nav_duration = float(nav_result.get("duration_s") or 0.0)
    drive_fields: dict[str, Any] = {
        "nav_duration_s": nav_result.get("duration_s"),
        "nav_dispatch_sim_s": drive.dispatch_sim_s,
        "nav_sim_duration_s": drive.sim_duration_s,
        "owned_process_exits": drive.owned_exits,
    }

    def _drive_error(message: str, nav_status: str) -> ScenarioResult:
        logger.error("[%s] %s", label, message)
        return make_result(
            "error",
            nav_status=nav_status,
            error_message=f"{error_prefix}{message}",
            error_kind="infrastructure",
            metrics=snapshot,
            **drive_fields,
        )

    after_dispatch = f"{nav_duration:.0f} s after goal dispatch"
    if drive.engine_exit is not None:
        return _drive_error(
            f"{ENGINE_EXITED_STATUS}: "
            + drive.engine_exit.describe(
                after_dispatch,
                consequence="A run whose simulator exited has no navigation verdict.",
            ),
            ENGINE_EXITED_STATUS,
        )
    if drive.second_clock is not None:
        return _drive_error(
            second_clock_text(drive.second_clock, after_dispatch), SECOND_CLOCK_STATUS
        )
    if drive.nav2_exit is not None:
        lapse = find_heartbeat_loss(work_dir / NAV2_CONTAINER_LOG_NAME)
        if lapse is not None:
            exited, log_sentence = _nav2_exit_parts(drive.nav2_exit, work_dir, None)
            return _drive_error(
                f"{_nav2_heartbeat_lost_message(lapse, after_dispatch)}\nAfter the reset, "
                f"{exited}. {log_sentence}",
                NAV2_HEARTBEAT_LOST_STATUS,
            )
        return _drive_error(
            _nav2_exit_message(drive.nav2_exit, work_dir, after_dispatch), NAV2_EXITED_STATUS
        )
    if drive.actor_driver_exit is not None:
        return _drive_error(
            _actor_driver_exit_message(drive.actor_driver_exit, work_dir, after_dispatch),
            ACTOR_DRIVER_EXITED_STATUS,
        )
    if drive.actor_record_stall is not None:
        return _drive_error(
            drive.actor_record_stall.describe(after_dispatch), ACTOR_RECORD_STALLED_STATUS
        )

    for owned in drive.owned_exits:
        if owned.role == "named":
            logger.warning("[%s] %s", label, owned.describe())

    cut: _DriveCut | None = None
    if drive.owned_exit is not None:
        cut = _DriveCut(
            drive.owned_exit.seen_sim_s,
            f"{OWNED_PROCESS_EXITED_STATUS}: {drive.owned_exit.describe()} The gates judge the "
            "run up to that poll, and the navigation has no goal verdict.",
            OWNED_PROCESS_EXITED_STATUS,
        )

    nav_client_status = str(nav_result.get("status") or "failed")
    heartbeat_loss = (
        find_heartbeat_loss(work_dir / NAV2_CONTAINER_LOG_NAME)
        if nav_client_status != "succeeded" and cut is None
        else None
    )
    if heartbeat_loss is not None and nav_client_status in (
        "handshake_lost",
        NAV_GOAL_REJECTED_STATUS,
    ):
        return _drive_error(
            _nav2_heartbeat_lost_message(heartbeat_loss, after_dispatch),
            NAV2_HEARTBEAT_LOST_STATUS,
        )

    if nav_client_status == "handshake_lost" and cut is None:
        message = (
            f"nav_goal_handshake_lost: {nav_result.get('abort_reason', '')}. The goal handshake "
            "never completed, so there is no navigation verdict. Nav2 stopped answering "
            "new processes before the goal reached it, or the goal's reply was lost."
        )
        nav2_line = find_goal_handshake_failure(work_dir / NAV2_CONTAINER_LOG_NAME)
        if nav2_line:
            message += f"\nNav2: {nav2_line}"
        return _drive_error(message, "handshake_lost")

    if nav_client_status == NAV_GOAL_REJECTED_STATUS and cut is None:
        return _drive_error(
            _nav_goal_rejected_message(work_dir, f"{nav_duration:.1f} s after goal dispatch"),
            NAV_GOAL_REJECTED_STATUS,
        )
    if nav_client_status == NAV_GOAL_CLIENT_EXITED_STATUS and cut is None:
        client_failure = _nav_goal_client_failure(
            work_dir,
            nav_result.get("exit_code"),
            f"{nav_duration:.1f} s after goal dispatch",
        )
        if client_failure is not None:
            return _drive_error(client_failure, NAV_GOAL_CLIENT_EXITED_STATUS)
        logger.warning(
            "[%s] The goal action client ended without a status after %.1f s, and %s shows "
            "Nav2 started the goal, so the run is judged as a navigation failure",
            label,
            nav_duration,
            NAV2_CONTAINER_LOG_NAME,
        )
        nav_client_status = "failed"

    if cut is None and heartbeat_loss is None and drive.dispatch_sim_s is not None:
        stale_gap = find_stale_input_gap(
            snapshot,
            drive.stack_input_arrivals,
            find_stale_input_lines(work_dir / NAV2_CONTAINER_LOG_NAME),
            drive.wall_sim_pairs,
            drive.dispatch_sim_s,
            (
                drive.dispatch_sim_s + drive.sim_duration_s
                if drive.sim_duration_s is not None
                else None
            ),
        )
        if stale_gap is not None:
            cut = _DriveCut(stale_gap.start_s, stale_gap.describe(), STACK_INPUT_SILENT_STATUS)

    silences: StackSilenceRead | None = None
    if drive.dispatch_sim_s is not None:
        silences = (
            StackSilenceRead(unread=drive.stack_topics_unread)
            if drive.stack_topics is None
            else read_stack_silences(
                drive.stack_topics,
                drive.dispatch_sim_s,
                (
                    drive.dispatch_sim_s + drive.sim_duration_s
                    if drive.sim_duration_s is not None
                    else None
                ),
            )
        )
        if drive.stack_topics is not None and drive.stack_topics_unread is not None:
            silences.unread = drive.stack_topics_unread
        drive_fields["stack_silences"] = silences
    command = None if silences is None else silences.cmd_vel
    if command is not None and (
        cut is None or cut.instant_s is None or command.start_s < cut.instant_s
    ):
        message = command.describe()
        if heartbeat_loss is not None:
            message += f" Nav2 then logged a lost heartbeat: {heartbeat_loss.line}"
        cut = _DriveCut(command.start_s, message, CMD_VEL_SILENT_STATUS)

    tf2_build = (
        deadlocking_tf2_build() if nav_client_status != "succeeded" and cut is None else None
    )
    if tf2_build is not None:
        frozen = find_frozen_transform(work_dir / NAV2_CONTAINER_LOG_NAME)
        if frozen is not None:
            return _drive_error(
                _tf2_deadlock_message(tf2_build, frozen, nav_client_status, after_dispatch),
                TF2_DEADLOCK_STATUS,
            )

    nav_timeout_reason: NavTimeoutReason | None = None
    if nav_client_status == "timeout" and cut is None:
        # A timeout the predicate never tripped is the action client's own wall backstop.
        nav_timeout_reason = drive.timeout_reason or "wall_backstop"
        logger.warning("[%s] Navigation timed out: %s", label, nav_timeout_reason.replace("_", " "))

    if analyze_rosbag is not None:
        analyze_rosbag(snapshot)
    if snapshot.rosbag_metrics is not None and drive.dispatch_sim_s is not None:
        # The recorded dispatch is the newest /clock sample read, which trails sim time by up to a
        # /clock period, and the goal went out only after every stream had recorded a message.
        streams_first_s = [
            c.first_stamp_s
            for c in (snapshot.odom_coverage, snapshot.scan_coverage)
            if c.first_stamp_s is not None
        ]
        snapshot.rosbag_metrics, late_topics = splice_stream_heads(
            snapshot.rosbag_metrics, snapshot, max([drive.dispatch_sim_s, *streams_first_s])
        )
        if late_topics:
            logger.warning(
                "[%s] The rosbag's first %s message came after goal dispatch, so the topic "
                "stream's samples before it are put ahead of the bag's",
                label,
                " and ".join(late_topics),
            )

    logger.info("[%s] Phase 16: Evaluating navigation result", label)
    goal_tolerance = launched_goal_tolerance(work_dir / NAV2_PARAMS_NAME)
    goal_check = cross_check_goal(
        nav_client_status,
        seed.actors_robot.goal,
        snapshot,
        seed_id=label,
        tolerance=goal_tolerance,
        result=nav_result_instant(drive, work_dir / NAV2_CONTAINER_LOG_NAME),
    )
    snapshot.goal_reached = goal_check.goal_reached
    snapshot.nav_reported_status = nav_client_status
    snapshot.end_distance_to_goal_m = goal_check.end_distance_m
    snapshot.end_pose = goal_check.end_pose
    snapshot.end_pose_instant = goal_check.instant
    snapshot.goal_tolerance_m = goal_tolerance.tolerance_m
    snapshot.goal_tolerance_source = goal_tolerance.source
    snapshot.nav2_drive = read_nav2_drive(
        work_dir / NAV2_CONTAINER_LOG_NAME, str(nav_result.get("raw_output") or "")
    )
    snapshot.end_belief_error = measure_end_belief(drive.amcl_pose, snapshot, seed_id=label)
    budget.phase_done("wait_result")

    logger.info("[%s] Phase 17: Evaluating pass/fail gates", label)

    def _judge_window(window: MetricsSnapshot) -> tuple[MetricsSnapshot, GateResults]:
        judged = before_actor_contact(window)
        judged.forbidden_zone_entries = count_forbidden_zone_entries(
            judged, seed.layout.forbidden_zones
        )
        _record_world_clearance(judged, seed, robot_outline, work_dir)
        verdicts = evaluate_gates(
            judged,
            seed.gates,
            speed_zones=seed.layout.speed_zones,
            forbidden_zones=seed.layout.forbidden_zones,
            site_policy=site_policy,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
            speed_mask_served=speed_mask_served,
        )
        return judged, verdicts

    cut_window = snapshot
    if cut is not None and cut.instant_s is not None:
        cut_window = before_instant(snapshot, cut.instant_s)
    judged, gate_eval = _judge_window(cut_window)
    contact = judged.actor_contact
    if contact is not None:
        logger.warning("[%s] %s", label, contact.describe())
    server_timeout_line = (
        find_server_timeout_end(work_dir / NAV2_CONTAINER_LOG_NAME)
        if nav_client_status == "aborted" and heartbeat_loss is None
        else None
    )
    if heartbeat_loss is not None:
        gate_eval = withhold_goal_verdict(
            gate_eval, "Nav2's lifecycle manager shut its nodes down after it missed a heartbeat"
        )
    elif server_timeout_line is not None:
        gate_eval = withhold_goal_verdict(
            gate_eval, "Nav2 ended the navigation when a server missed its acknowledgment window"
        )
    if contact is not None:
        gate_eval = withhold_goal_verdict(gate_eval, goal_withhold_reason(contact))
    if cut is not None:
        gate_eval = withhold_goal_verdict(
            gate_eval, f"{cut.nav_status} ended the drive", passed_too=True
        )
    logger.info("[%s] Gate evaluation: %s", label, gate_eval.summary)
    logger.debug("[%s]\n%s", label, format_gate_table(gate_eval))
    budget.phase_done("evaluate_gates")

    status, status_error = scenario_status(
        gate_eval, goal_check.nav_status, moving_actor_contact=contact is not None
    )
    error_kind: ErrorKind | None = "gates_inconclusive" if status_error is not None else None
    nav_status = goal_check.nav_status
    stall_after_failure: str | None = None
    if heartbeat_loss is not None:
        # The stack was reset under the goal, so only a gate the robot failed is its own.
        robot_failed = gate_eval.failed > 0
        stall_after_failure = NAV2_HEARTBEAT_LOST_STATUS if robot_failed else None
        status = "failed" if robot_failed else "error"
        status_error = (
            None
            if robot_failed
            else f"{error_prefix}{_nav2_heartbeat_lost_message(heartbeat_loss, after_dispatch)}"
        )
        error_kind = None if robot_failed else "infrastructure"
        nav_status = goal_check.nav_status if robot_failed else NAV2_HEARTBEAT_LOST_STATUS
        nav_timeout_reason = None
    elif server_timeout_line is not None and status == "error":
        status_error = (
            f"{error_prefix}{_nav2_server_timeout_message(server_timeout_line, after_dispatch)}"
        )
        error_kind = "infrastructure"
    elif server_timeout_line is not None and status == "failed":
        stall_after_failure = NAV2_SERVER_TIMEOUT_STATUS
    if cut is not None:
        # Only a gate the robot failed before the cut is its own.
        robot_failed = gate_eval.failed > 0
        stall_after_failure = cut.nav_status if robot_failed else None
        status = "failed" if robot_failed else "error"
        status_error = None if robot_failed else f"{error_prefix}{cut.message}"
        error_kind = None if robot_failed else "infrastructure"
        nav_status = goal_check.nav_status if robot_failed else cut.nav_status
        nav_timeout_reason = None
    localization = None if silences is None else silences.map_odom
    if (
        localization is not None
        and status in ("failed", "timeout")
        and (cut is None or cut.instant_s is None or localization.start_s < cut.instant_s)
    ):
        # Only a gate the robot failed before the localizer fell silent is its own.
        judged, gate_eval = _judge_window(before_instant(snapshot, localization.start_s))
        if judged.actor_contact is not None:
            gate_eval = withhold_goal_verdict(gate_eval, goal_withhold_reason(judged.actor_contact))
        gate_eval = withhold_goal_verdict(
            gate_eval, f"{MAP_ODOM_SILENT_STATUS} came before the result", passed_too=True
        )
        robot_failed = gate_eval.failed > 0
        stall_after_failure = MAP_ODOM_SILENT_STATUS if robot_failed else None
        status = "failed" if robot_failed else "error"
        status_error = None if robot_failed else f"{error_prefix}{localization.describe()}"
        error_kind = None if robot_failed else "infrastructure"
        nav_status = goal_check.nav_status if robot_failed else MAP_ODOM_SILENT_STATUS
        nav_timeout_reason = None
    elif localization is not None and status == "passed":
        logger.warning("[%s] %s", label, localization.describe_pass())
    if status_error is not None:
        logger.error("[%s] %s", label, status_error)
    budget.phase_done("collect_result")
    logger.info(
        "[%s] Scenario complete: status=%s, nav_status=%s, gates=%s, duration=%.1fs",
        label,
        status,
        nav_status,
        gate_eval.summary,
        time.monotonic() - budget.started_s,
    )
    return make_result(
        status,
        goal_reached=goal_check.goal_reached,
        nav_timeout_reason=nav_timeout_reason,
        nav_status=nav_status,
        error_message=status_error,
        error_kind=error_kind,
        gate_evaluation=gate_eval,
        metrics=judged,
        stall_after_failure=stall_after_failure,
        **drive_fields,
    )


def _nav_wall_backstop_s(sim_budget_s: int) -> int:
    """Wall-clock backstop for a *sim_budget_s* sim-time nav budget."""
    return int(sim_budget_s / _MIN_EXPECTED_SIM_RATE) + _NAV_WALL_BACKSTOP_MARGIN_S


def _make_nav_budget_check(
    clock_monitor: SimClockMonitor,
    nav_timeout: int,
    engine_exit: Callable[[], EngineExit | None],
    actor_driver_exit: "Callable[[], int | None] | None" = None,
    nav2_exit: "Callable[[], int | None] | None" = None,
    owned: OwnedProcessWatch | None = None,
    actor_record_stall: "Callable[[], ActorRecordStall | None] | None" = None,
) -> Callable[[], bool]:
    """Build the navigation goal's binding deadline predicate.

    Spends *nav_timeout* in sim time as the monitor reports it, or in wall
    time from call time (goal dispatch) while ``/clock`` is unobserved. A
    sim clock that stops advancing for :data:`_CLOCK_STALL_WINDOW_S` also
    spends the budget. An engine process that exited ends the drive at
    the next poll, ahead of every budget, and so do a second clock the
    monitor saw, a nav stack that exited, an actor driver that failed and
    an actor record that stopped gaining entries.

    Args:
        clock_monitor: The scenario's ``/clock`` monitor.
        nav_timeout: The navigation budget in seconds.
        engine_exit: The engine adapter's ``engine_exit``.
        actor_driver_exit: Returns the actor driver's exit status once it
            has failed, and ``None`` while it is healthy or has finished
            its timeline. ``None`` for a run that drives no actors.
        nav2_exit: Returns the Nav2 launch's exit status once it has
            ended, and ``None`` while it runs. The action client waits on
            a server that no longer answers, so without this read the run
            spends its whole budget.
        owned: The watch of the run's other owned processes, or ``None``.
        actor_record_stall: Returns the actor whose record stopped gaining
            entries, and ``None`` while every actor's does. ``None`` for a
            run whose actors no driver subprocess moves.

    Returns:
        A predicate for :func:`~simsentry.adapters.nav2.send_nav_goal`'s
        *should_timeout*: ``True`` once the budget is spent, the engine
        exited, a second clock was seen, Nav2 exited, the actor driver
        failed, an actor's record stopped or an owned process whose exit
        ends the drive exited.
    """
    return _NavBudgetCheck(
        clock_monitor,
        nav_timeout,
        engine_exit,
        actor_driver_exit,
        nav2_exit,
        owned,
        actor_record_stall,
    )


class _NavBudgetCheck:
    """The navigation budget predicate, remembering why it tripped.

    Attributes:
        reason: ``None`` until the budget is spent, then which bound
            spent it: ``"sim_budget_spent"``, ``"sim_clock_stalled"`` or
            ``"wall_budget_spent"`` (no ``/clock`` observed).
        engine_exit: ``None`` until the predicate trips on an engine
            process that exited, then how that process exited.
        second_clock: ``None`` until the predicate trips on a second clock
            the monitor saw, then that record.
        actor_driver_exit: ``None`` until the predicate trips on an actor
            driver that failed, then that driver's exit status.
        actor_record_stall: ``None`` until the predicate trips on an actor
            whose record stopped gaining entries, then that actor's stall.
        nav2_exit: ``None`` until the predicate trips on a Nav2 launch
            that exited, then that launch's exit status.
        owned_exit: ``None`` until the predicate trips on an owned process
            whose exit ends the drive, then that exit.
    """

    def __init__(
        self,
        clock_monitor: SimClockMonitor,
        nav_timeout: int,
        engine_exit: Callable[[], EngineExit | None],
        actor_driver_exit: "Callable[[], int | None] | None" = None,
        nav2_exit: "Callable[[], int | None] | None" = None,
        owned: OwnedProcessWatch | None = None,
        actor_record_stall: "Callable[[], ActorRecordStall | None] | None" = None,
    ) -> None:
        self._clock_monitor = clock_monitor
        self._nav_timeout = nav_timeout
        self._engine_exit = engine_exit
        self._actor_driver_exit = actor_driver_exit
        self._nav2_exit = nav2_exit
        self._owned = owned
        self._actor_record_stall = actor_record_stall
        self._wall_deadline = time.monotonic() + nav_timeout
        self.reason: NavTimeoutReason | None = None
        self.engine_exit: EngineExit | None = None
        self.second_clock: SecondClock | None = None
        self.actor_driver_exit: int | None = None
        self.actor_record_stall: ActorRecordStall | None = None
        self.nav2_exit: int | None = None
        self.owned_exit: OwnedExit | None = None

    def __call__(self) -> bool:
        # A dead engine also freezes /clock, which would read as a stall
        # only after the whole stall window.
        engine_exit = self._engine_exit()
        if engine_exit is not None:
            self.engine_exit = engine_exit
            return True
        second_clock = self._clock_monitor.second_clock()
        if second_clock is not None:
            self.second_clock = second_clock
            return True
        # Read after the engine: when both are gone, its exit is the cause to report.
        if self._nav2_exit is not None:
            nav2_exit = self._nav2_exit()
            if nav2_exit is not None:
                self.nav2_exit = nav2_exit
                return True
        if self._actor_driver_exit is not None:
            driver_exit = self._actor_driver_exit()
            if driver_exit is not None:
                self.actor_driver_exit = driver_exit
                return True
        if self._actor_record_stall is not None:
            stall = self._actor_record_stall()
            if stall is not None:
                self.actor_record_stall = stall
                return True
        if self._owned is not None:
            owned_exit = self._owned.poll()
            if owned_exit is not None:
                self.owned_exit = owned_exit
                return True
        elapsed = self._clock_monitor.sim_elapsed_s()
        if elapsed is None:
            if time.monotonic() >= self._wall_deadline:
                self.reason = "wall_budget_spent"
        elif elapsed >= self._nav_timeout:
            self.reason = "sim_budget_spent"
        elif self._clock_monitor.stalled(_CLOCK_STALL_WINDOW_S):
            self.reason = "sim_clock_stalled"
        return self.reason is not None


def drive_owned_processes(
    adapter_processes: "list[OwnedProcess]",
    clock_subscriber: "subprocess.Popen | None",
    filter_procs: "Mapping[CostmapFilterKind, list[subprocess.Popen]]",
    rsp_proc: "subprocess.Popen | None" = None,
    rosbag_proc: "subprocess.Popen | None" = None,
) -> list[OwnedProcess]:
    """Return every process the run owns during the drive that the drive does not already watch.

    Args:
        adapter_processes: The engine adapter's own helpers.
        clock_subscriber: The clock monitor's subscriber, or ``None``.
        filter_procs: The costmap filter servers by kind.
        rsp_proc: ``robot_state_publisher``, or ``None``.
        rosbag_proc: The rosbag recorder, or ``None``.

    Returns:
        Each process with what its exit costs the run.
    """
    processes = list(adapter_processes)
    if clock_subscriber is not None:
        processes.append(
            OwnedProcess(
                "the /clock subscriber",
                clock_subscriber,
                "ends_drive",
                "The drive's sim-time budget reads it, so without it a stopped clock is not seen.",
            )
        )
    for kind, procs in filter_procs.items():
        for proc in procs:
            processes.append(
                OwnedProcess(
                    f"a {kind.value} filter server",
                    proc,
                    "ends_drive",
                    f"Nav2's {kind.value} filter reads what it serves again after a costmap clear.",
                )
            )
    if rsp_proc is not None:
        processes.append(
            OwnedProcess(
                "robot_state_publisher",
                rsp_proc,
                "named",
                "Nav2 keeps the static transforms it published, which do not expire.",
            )
        )
    if rosbag_proc is not None:
        processes.append(
            OwnedProcess(
                "the rosbag recorder", rosbag_proc, "named", "Its gates read the topic streams."
            )
        )
    return processes


def streams_the_run_reads(
    waiting: Sequence[str], gates: GateConfig, nav2_params_path: Path, label: str
) -> list[str]:
    """Return the streams in *waiting* that Nav2 or a gate reads, and warn about the others.

    Args:
        waiting: The topics that recorded no message in the wait.
        gates: The seed's gate thresholds.
        nav2_params_path: The Nav2 params file the run launched.
        label: Scenario label for log lines.

    Returns:
        *waiting* without ``/scan`` when AMCL reads another topic, because
        no gate reads ``/scan``.
    """
    read = _streams_read(waiting, nav2_params_path)
    if len(read) == len(waiting):
        return read
    logger.warning(
        "[%s] %s recorded no message before the goal. No gate reads it and AMCL reads another "
        "topic, so the run sends the goal",
        label,
        SCAN_TOPIC,
    )
    return read


def _streams_read(waiting: Sequence[str], nav2_params_path: Path) -> list[str]:
    if SCAN_TOPIC not in waiting or amcl_reads_scan(nav2_params_path):
        return list(waiting)
    return [topic for topic in waiting if topic != SCAN_TOPIC]


def stream_wait_control(
    collector: MetricsCollector, nav2_params_path: Path
) -> Callable[[], ControlReader | None]:
    """Return what starts the second reader of the wait for the gate streams' first messages.

    Args:
        collector: The run's metrics collector.
        nav2_params_path: The Nav2 params file the run launched.

    Returns:
        A callable that starts a second reader of the clock when a stream
        Nav2 or a gate reads has no message yet, and returns ``None`` when
        only a stream the run does not read is missing.
    """

    def start() -> ControlReader | None:
        if not _streams_read(collector.streams_without_sample(), nav2_params_path):
            return None
        return collector.start_clock_control()

    return start


def gate_streams_not_started_text(
    waiting: Sequence[str], wait: SimWaitRecord, reader_exits: Sequence[str]
) -> str:
    """Return the error text of a run whose gate streams were not all recording before the goal.

    Args:
        waiting: What still had no message, e.g. ``["/scan"]``.
        wait: The wait that ended.
        reader_exits: How each reader of *waiting* that exited ended, e.g.
            ``['the /scan reader exited with code 1 after printing "..."']``.
    """
    exits = "".join(f" {text[:1].upper()}{text[1:]}." for text in reader_exits)
    return (
        f"{GATE_STREAM_NOT_STARTED_STATUS}: {', '.join(waiting)} recorded no message within "
        f"{wait.took()} of starting, so the goal was not sent. Nav2 or a gate reads it."
        f"{exits}{wait.control_heard_text()}"
    )


def _bag_topics_waiting(
    rosbag_proc: subprocess.Popen | None, work_dir: Path
) -> Callable[[], list[str]] | None:
    """Return the check of what a running rosbag recorder has not subscribed to.

    Args:
        rosbag_proc: The recorder, or ``None`` when the run records no bag.
        work_dir: Scenario work directory holding the recorder's log.

    Returns:
        The check, or ``None`` with no recorder. The check names nothing once
        the recorder has exited, because the topic streams then hold its gates.
    """
    bag_check = _get_rosbag_subscription_check() if rosbag_proc is not None else None
    if bag_check is None:
        return None
    return lambda: [] if rosbag_proc.poll() is not None else bag_check(work_dir)


def _recorder_waiting(
    collector: MetricsCollector, clock_monitor: SimClockMonitor
) -> Callable[[], list[str]]:
    """Return a check that names what the silence checks' recorder does not hold yet for a goal
    sent at the newest clock sample."""
    return lambda: collector.stack_recorder_missing(clock_monitor.latest_s())


def _all_waiting(*checks: Callable[[], list[str]] | None) -> Callable[[], list[str]] | None:
    """Return one check that names what each of *checks* names, or ``None`` when all are ``None``."""
    given = [check for check in checks if check is not None]
    if not given:
        return None
    return lambda: [name for check in given for name in check()]


def _wait_for_actor_driver(
    proc: subprocess.Popen,
    work_dir: Path,
    timeout_s: float,
) -> int | None:
    """Wait for the actor driver's first accepted actor pose.

    Args:
        proc: The running driver process.
        work_dir: The directory the driver writes its ready file into.
        timeout_s: Wall-clock seconds to wait.

    Returns:
        ``None`` once the engine has accepted a pose for one of the
        driver's actors, or the exit status of a driver that ended
        before it did.

    Raises:
        TimeoutError: The driver neither wrote a pose nor exited in time.
    """
    ready = Path(work_dir) / ACTOR_DRIVER_READY_NAME
    deadline = time.monotonic() + timeout_s
    while True:
        if ready.exists():
            return None
        returncode = proc.poll()
        if returncode is not None:
            return returncode
        if time.monotonic() >= deadline:
            raise TimeoutError(f"the actor driver wrote no actor pose within {timeout_s:.0f} s")
        time.sleep(_ACTOR_DRIVER_READY_POLL_S)


def _make_actor_driver_exit_check(
    proc: "subprocess.Popen | None",
) -> "Callable[[], int | None] | None":
    """Build the drive-time read of the actor driver's exit.

    Args:
        proc: The running driver, or ``None`` when the run drives no
            actors by subprocess.

    Returns:
        A callable returning the driver's exit status once it has failed.
        A driver that exits ``0`` has run its actors to their last
        waypoint, which is not a failure, so that reads as ``None``.
    """
    if proc is None:
        return None

    def _check() -> int | None:
        returncode = proc.poll()
        if returncode is None or returncode == 0:
            return None
        return returncode

    return _check


class ActorRecordStall(BaseModel):
    """An actor whose record gained no entry for longer than the limit while the drive ran.

    Attributes:
        actor: The actor's name in the record.
        last_entry_s: The sim time of its last entry before the silence.
        silent_s: How many sim seconds the silence had lasted when it was seen.
        failed_call: The last call on the actor that failed in the silence,
            as the driver names it, or ``None`` when none did.
        failed_count: How many calls on the actor failed in the silence.
    """

    model_config = ConfigDict(extra="forbid")

    actor: str
    last_entry_s: float
    silent_s: float
    failed_call: str | None = None
    failed_count: int = 0

    def describe(self, when: str) -> str:
        """Return the error text, *when* saying when the drive saw it (e.g. ``"12 s after goal dispatch"``)."""
        cause = (
            f"{self.failed_count} calls on it failed in that time, the last: {self.failed_call}"
            if self.failed_call is not None
            else "No failed call on it was recorded, so the driver itself stopped writing the record"
        )
        return (
            f"{ACTOR_RECORD_STALLED_STATUS}: the actors' record held no new pose for {self.actor} "
            f"for {self.silent_s:.1f} s of sim time from t={self.last_entry_s:.1f} s, seen {when}. "
            f"{cause}. The engine keeps an actor moving at its last velocity until an update "
            "reaches it, so the run cannot show the encounter the seed sets up."
        )


def _record_stall(
    name: str, start_s: float, silent_s: float, calls: list, end_s: float
) -> ActorRecordStall:
    """Return *name*'s stall from *start_s*, with the calls on it that failed before *end_s*."""
    failed = [c for c in calls if isinstance(c, list) and len(c) == 2 and start_s < c[0] <= end_s]
    return ActorRecordStall(
        actor=name,
        last_entry_s=start_s,
        silent_s=silent_s,
        failed_call=str(failed[-1][1]) if failed else None,
        failed_count=len(failed),
    )


class _ActorRecordWatch:
    """The drive-time read of the actors' record, per actor.

    It judges the gap between each two of an actor's entries, each stamped
    with its own sim time, against :data:`ACTOR_RECORD_GAP_LIMIT_S`, and the
    newest entry's age against the drive's sim clock with the record's
    write and read intervals added. It stops once the driver has exited or
    closed the record.

    Args:
        proc: The running driver.
        work_dir: The directory the driver records into.
        latest_s: Returns the drive's latest sim time, or ``None``.
    """

    def __init__(
        self, proc: subprocess.Popen, work_dir: Path, latest_s: Callable[[], float | None]
    ) -> None:
        self._proc = proc
        self._path = Path(work_dir) / ACTOR_RECORD_NAME
        self._latest_s = latest_s
        self._seen: tuple[int, int] | None = None
        self._entries: dict[str, list[float]] = {}
        self._calls: dict[str, list] = {}
        self._gap: ActorRecordStall | None = None
        self._done = False

    def _reread(self) -> None:
        """Read the record again when the driver has rewritten it since the last read."""
        try:
            stat = self._path.stat()
            if (stat.st_mtime_ns, stat.st_size) == self._seen:
                return
            log = json.loads(self._path.read_text(encoding="utf-8"))
            self._seen = (stat.st_mtime_ns, stat.st_size)
        except (OSError, ValueError):
            return
        if not isinstance(log, dict):
            return
        if log.get("closed") is True:
            self._done = True
            return
        calls = log.get("failed_calls") or {}
        for name in log.get("bodies") or {}:
            stamps = [float(e[0]) for e in log.get(name) or [] if isinstance(e, list) and e]
            self._entries[name] = stamps
            self._calls[name] = calls.get(name) or []
            if self._gap is not None:
                continue
            for start_s, end_s in zip(stamps, stamps[1:]):
                if end_s - start_s > ACTOR_RECORD_GAP_LIMIT_S:
                    self._gap = _record_stall(
                        name, start_s, end_s - start_s, self._calls[name], end_s
                    )
                    break

    def __call__(self) -> ActorRecordStall | None:
        """Return the first actor whose record stalled, or ``None``."""
        if self._done or self._proc.poll() is not None:
            self._done = True
            return None
        self._reread()
        if self._done:
            return None
        if self._gap is not None:
            return self._gap
        now_s = self._latest_s()
        if now_s is None:
            return None
        for name, stamps in self._entries.items():
            if stamps and now_s - stamps[-1] > _ACTOR_RECORD_AGE_LIMIT_S:
                return _record_stall(
                    name, stamps[-1], now_s - stamps[-1], self._calls[name], math.inf
                )
        return None


def _make_actor_record_watch(
    proc: "subprocess.Popen | None", work_dir: Path, latest_s: Callable[[], float | None]
) -> "Callable[[], ActorRecordStall | None] | None":
    """Build the drive-time read of the actors' record.

    Args:
        proc: The running driver, or ``None`` when the run drives no actors
            by subprocess.
        work_dir: The directory the driver records into.
        latest_s: Returns the drive's latest sim time, or ``None``.

    Returns:
        The watch, or ``None`` without a driver.
    """
    return None if proc is None else _ActorRecordWatch(proc, work_dir, latest_s)


def _actor_driver_exit_message(returncode: int, work_dir: Path, when: str) -> str:
    """Return the error text for an actor driver that ended while the run needed it.

    Args:
        returncode: The driver's exit status.
        work_dir: The directory holding the driver's log.
        when: When the exit was noticed, e.g. ``"12 s after goal dispatch"``.
    """
    last_line = read_log_tail(Path(work_dir) / ACTOR_DRIVER_LOG_NAME, last_n=1)
    log_sentence = (
        f"Last line of {ACTOR_DRIVER_LOG_NAME}: {last_line}"
        if last_line
        else f"{ACTOR_DRIVER_LOG_NAME} is empty or missing."
    )
    return (
        f"{ACTOR_DRIVER_EXITED_STATUS}: the actor driver exited with "
        f"{exit_status_text(returncode)} {when}. The seed's actors do not follow their "
        f"paths, so the run cannot show the encounter the seed sets up. {log_sentence}"
    )


def _nav2_exit_parts(returncode: int, work_dir: Path, when: str | None) -> tuple[str, str]:
    """Return what Nav2's log shows of a launch that ended.

    Args:
        returncode: The launch process's exit status.
        work_dir: The directory holding the Nav2 container log.
        when: When the exit was noticed, e.g. ``"64 s after goal dispatch"``,
            or ``None`` to leave it out.

    Returns:
        The exit as a clause opening in lower case or with a name, and a
        sentence that says where to read more.
    """
    log_path = Path(work_dir) / NAV2_CONTAINER_LOG_NAME
    exited = f"exited with {exit_status_text(returncode)}" + (f" {when}" if when else "")
    ending = describe_launch_end(log_path, exited)
    if ending is not None:
        return ending, f"Nav2's log is {NAV2_CONTAINER_LOG_NAME} in the replay bundle."
    last_line = read_log_tail(log_path, last_n=1)
    log_sentence = (
        f"Last line of {NAV2_CONTAINER_LOG_NAME}: {last_line}"
        if last_line
        else f"{NAV2_CONTAINER_LOG_NAME} is empty or missing."
    )
    return f"the Nav2 launch {exited}", log_sentence


def _nav2_exit_message(returncode: int, work_dir: Path, when: str) -> str:
    """Return the error text for a Nav2 launch that ended while the robot was driving.

    Args:
        returncode: The launch process's exit status.
        work_dir: The directory holding the Nav2 container log.
        when: When the exit was noticed, e.g. ``"64 s after goal dispatch"``.
    """
    exited, log_sentence = _nav2_exit_parts(returncode, work_dir, when)
    return (
        f"{NAV2_EXITED_STATUS}: {exited}. A run whose navigation stack exited has no "
        f"navigation verdict, and the robot held its last command. {log_sentence}"
    )


def _tf2_deadlock_message(
    build: Tf2Build, frozen: FrozenTransform, nav_status: str, when: str
) -> str:
    """Return the error text for a drive that a deadlocked tf2 build stopped.

    Args:
        build: The installed tf2 build.
        frozen: What Nav2's log shows of the transform that stopped updating.
        nav_status: What the goal client reported, e.g. ``"aborted"``.
        when: When the drive ended, e.g. ``"150 s after goal dispatch"``.
    """
    return (
        f"{TF2_DEADLOCK_STATUS}: {frozen.describe()}, and {describe_nav_outcome(nav_status)} "
        f"({when}). {build.describe_risk()}, so this is not a navigation verdict. "
        f"{TF2_DEADLOCK_FIX}"
    )


def _nav_goal_client_failure(work_dir: Path, exit_code: "int | None", when: str) -> str | None:
    """Return the error text for a goal client that ended with the goal never at Nav2.

    Args:
        work_dir: The directory holding the Nav2 container log and the
            client's own output.
        exit_code: How the client ended.
        when: When it ended, e.g. ``"0.5 s after goal dispatch"``.

    Returns:
        The error text, or ``None`` when Nav2's log shows it started the
        goal: the client's exit is then a navigation failure and not an
        infrastructure one.
    """
    if find_goal_start(Path(work_dir) / NAV2_CONTAINER_LOG_NAME) is not None:
        return None
    status = "an unknown status" if exit_code is None else exit_status_text(exit_code)
    last_line = read_log_tail(Path(work_dir) / NAV_GOAL_CLIENT_LOG_NAME, last_n=1)
    log_sentence = (
        f"Last line of {NAV_GOAL_CLIENT_LOG_NAME}: {last_line}"
        if last_line
        else f"{NAV_GOAL_CLIENT_LOG_NAME} is empty or missing."
    )
    return (
        f"{NAV_GOAL_CLIENT_EXITED_STATUS}: the goal action client exited with {status} {when}, "
        f"without printing a goal acceptance, and {NAV2_CONTAINER_LOG_NAME} shows no goal "
        "started. The goal never reached the navigation stack, so the run has no navigation "
        "verdict: an infrastructure failure, not a robot verdict. A host that cannot start one "
        f"more process ends a client this way. {log_sentence}"
    )


def _nav_goal_rejected_message(work_dir: Path, when: str) -> str:
    """Return the error text for a goal Nav2 rejected.

    Args:
        work_dir: The directory holding the Nav2 container log.
        when: When the rejection came back, e.g. ``"0.8 s after goal dispatch"``.
    """
    last_line = read_log_tail(Path(work_dir) / NAV2_CONTAINER_LOG_NAME, last_n=1)
    log_sentence = (
        f"Last line of {NAV2_CONTAINER_LOG_NAME}: {last_line}"
        if last_line
        else f"{NAV2_CONTAINER_LOG_NAME} is empty or missing."
    )
    return (
        f"{NAV_GOAL_REJECTED_STATUS}: Nav2 rejected the goal {when}. The navigation action "
        "server rejects every goal while it is not active, so the run has no navigation "
        f"verdict. {log_sentence}"
    )


def _nav2_server_timeout_message(line: str, when: str) -> str:
    """Return the error text for a navigation Nav2 ended on its own server timeout.

    Args:
        line: The behavior tree's timeout line, as ``<node>: <message>``.
        when: When the navigation ended, e.g. ``"52 s after goal dispatch"``.
    """
    return (
        f"{NAV2_SERVER_TIMEOUT_STATUS}: Nav2 ended the navigation {when} because a server "
        "did not acknowledge a request within the behavior tree's window, so the run has no "
        "goal verdict. The window counts simulation time, and the run raises "
        f"bt_navigator's default_server_timeout to at least {BT_SERVER_TIMEOUT_MIN_MS} ms. A "
        "shorter server_timeout set in the behavior tree, or a host too loaded to answer "
        f"within the window, ends a navigation this way. Nav2: {line}"
    )


def _nav2_heartbeat_lost_message(loss: HeartbeatLoss, when: str) -> str:
    """Return the error text for a run whose Nav2 lifecycle manager missed a heartbeat.

    Args:
        loss: The heartbeat loss Nav2's log holds.
        when: When the run ended, e.g. ``"38 s after goal dispatch"`` or
            ``"before the navigation goal"``.
    """
    host = (
        "This happens when the host pauses Nav2's processes or runs them too slowly for that "
        "long, or when a node blocks in its own callback."
    )
    if loss.goal_result is not None and loss.goal_result_wall_s is not None:
        return (
            f"{NAV2_HEARTBEAT_LOST_STATUS}: Nav2 reported the navigation goal {loss.goal_result}, "
            f"and {loss.wall_s - loss.goal_result_wall_s:.0f} s later {loss.describe()}. The run "
            f"ended {when}. Nav2's lifecycle manager resets every node it manages when one of "
            f"them sends no heartbeat for {loss.timeout_ms} ms. {host} Such a host can also have "
            "slowed the drive before the loss, so the goal's result is not the robot's verdict. "
            f"Nav2: {loss.line}"
        )
    return (
        f"{NAV2_HEARTBEAT_LOST_STATUS}: {loss.describe()}, so the run has no navigation verdict. "
        f"The run ended {when}. Nav2's lifecycle manager resets every node it manages when one "
        f"of them sends no heartbeat for {loss.timeout_ms} ms. The reset aborts the goal under "
        f"way and rejects the next one until the nodes are back up. {host} Nav2: {loss.line}"
    )


def nav2_launch_failure(
    exc: Exception, detail: str, *, prefix: str = ""
) -> tuple[str, ErrorKind, str | None]:
    """Return the error text, its owner and its nav status for a Nav2 launch that failed.

    Args:
        exc: What the launch raised.
        detail: The launch's error text as the run reports it.
        prefix: What starts the heartbeat error's text, e.g. ``"env 1: "``.

    Returns:
        For a bringup Nav2 aborted after a lifecycle manager missed a
        heartbeat: the heartbeat error with *detail* after it, typed
        ``infrastructure`` with nav status ``nav2_heartbeat_lost``. For any
        other abort: *detail*, typed by the abort's owner, with no nav
        status. For any other failure: *detail*, ``infrastructure``, no nav
        status.
    """
    if isinstance(exc, Nav2BringupAbortedError) and exc.heartbeat_loss is not None:
        message = _nav2_heartbeat_lost_message(
            exc.heartbeat_loss, "before Nav2 finished its bringup"
        )
        return f"{prefix}{message}\n{detail}", "infrastructure", NAV2_HEARTBEAT_LOST_STATUS
    kind: ErrorKind = (
        exc.error_kind if isinstance(exc, Nav2BringupAbortedError) else "infrastructure"
    )
    return detail, kind, None


def _make_handshake_lost_check(
    sim_now: Callable[[], float | None],
    nav2_log: Path,
    *,
    label: str,
) -> Callable[[str], str | None]:
    """Build the early-abort policy for a lost Nav2 goal handshake.

    Anchors the detection window at call time (goal dispatch), in sim time
    while *sim_now* reads a clock and wall time otherwise. The goal counts as
    accepted when the action client printed its acceptance or Nav2's log
    shows the goal started.

    Args:
        sim_now: Returns a reading of the simulation clock in seconds, or
            ``None`` while no clock sample is known.
        nav2_log: The Nav2 container log, read once the window has passed.
        label: Names the run in log lines.

    Returns:
        A policy for :func:`~simsentry.adapters.nav2.send_nav_goal`'s
        *early_abort*: given the action client's output so far, returns an
        abort reason, or ``None`` while the goal may still be accepted.
    """
    dispatch_sim_anchor = sim_now()
    dispatch_wall = time.monotonic()
    nav2_started_goal = False

    def _elapsed_since_dispatch() -> float:
        now = sim_now()
        if now is None or dispatch_sim_anchor is None:
            return time.monotonic() - dispatch_wall
        return now - dispatch_sim_anchor

    def _check(client_output: str) -> str | None:
        nonlocal nav2_started_goal
        if nav2_started_goal or "goal accepted" in client_output.lower():
            return None
        if _elapsed_since_dispatch() < _HANDSHAKE_WINDOW_S:
            return None
        if find_goal_start(nav2_log) is not None:
            nav2_started_goal = True
            logger.warning(
                "[%s] The action client printed no goal acceptance within %.0f s, but %s "
                "shows Nav2 started the goal, so the drive continues",
                label,
                _HANDSHAKE_WINDOW_S,
                nav2_log.name,
            )
            return None
        return (
            f"no goal acceptance within {_HANDSHAKE_WINDOW_S:.0f} s of dispatch, "
            f"in the action client's output or in {nav2_log.name}"
        )

    return _check


class SetupBudget:
    """A wall-clock setup budget, and the time each setup phase took.

    Args:
        budget_s: The scenario budget in seconds.
        owner: What the budget belongs to, as its messages name it.
    """

    def __init__(self, budget_s: int, *, owner: str = "scenario") -> None:
        self.budget_s = budget_s
        self.owner = owner
        self.started_s = time.monotonic()
        self.deadline = self.started_s + budget_s
        self._last_mark_s = self.started_s
        self._phase_times: list[tuple[str, float]] = []

    @property
    def phases(self) -> list[str]:
        """Every phase recorded so far, in the order they ended."""
        return [phase for phase, _ in self._phase_times]

    def phase_done(self, phase: str) -> None:
        """Record that *phase* ended now, timed from the end of the phase before it."""
        now = time.monotonic()
        self._phase_times.append((phase, now - self._last_mark_s))
        self._last_mark_s = now

    def exclude_elapsed(self) -> float:
        """Leave the time since the last phase ended out of the budget, and return it.

        The deadline moves out by that time, and the next phase is timed
        from now.
        """
        now = time.monotonic()
        elapsed = now - self._last_mark_s
        self.deadline += elapsed
        self._last_mark_s = now
        return elapsed

    def exclude(self, seconds: float) -> float:
        """Leave *seconds* of the time since the last phase ended out of the budget, and return them.

        The deadline moves out by them, and the next phase is timed without
        them.
        """
        self.deadline += seconds
        self._last_mark_s += seconds
        return seconds

    def remaining_s(self) -> int:
        """Return the whole seconds left, never less than :data:`_MIN_PHASE_TIMEOUT_S`."""
        return max(int(self.deadline - time.monotonic()), _MIN_PHASE_TIMEOUT_S)

    def exhausted(self) -> bool:
        """Return ``True`` once the deadline has passed."""
        return time.monotonic() >= self.deadline

    def wait(self, cap_s: float | None = None) -> SetupWait:
        """Start a wait bounded by what is left of the budget and by *cap_s*.

        Args:
            cap_s: The wait's own limit in seconds, or ``None`` when only the
                budget bounds it.

        Returns:
            The wait, holding the seconds to pass to the call.
        """
        left_s = self.remaining_s()
        if cap_s is not None and cap_s < left_s:
            return SetupWait(self, cap_s, set_by_budget=False)
        return SetupWait(self, left_s, set_by_budget=True)

    def describe(self) -> str:
        """Return the budget and the time each completed phase took, as report text."""
        spent: list[tuple[str, float]] = []
        for phase, seconds in self._phase_times:
            label = _SETUP_PHASE_LABELS.get(phase, phase)
            if spent and spent[-1][0] == label:
                spent[-1] = (label, spent[-1][1] + seconds)
            else:
                spent.append((label, seconds))
        parts = [f"{label} {seconds:.0f} s" for label, seconds in spent if round(seconds) >= 1]
        where = f" ({', '.join(parts)})" if parts else ""
        return f"the {self.owner}'s {self.budget_s} s wall-clock budget{where}"

    def exhausted_text(self, next_step: str) -> str:
        """Return the error text for a budget spent before *next_step* could start."""
        return (
            f"Wall-clock budget exhausted before {next_step}. "
            f"The setup phases used all of {self.describe()}."
        )


class SetupWait:
    """One setup wait's time, and whether the scenario's budget set it.

    Args:
        budget: The budget the wait draws on.
        timeout_s: The seconds the wait is given.
        set_by_budget: Whether what was left of the budget, and not the
            wait's own limit, set *timeout_s*.
    """

    def __init__(self, budget: SetupBudget, timeout_s: float, *, set_by_budget: bool) -> None:
        self.timeout_s = timeout_s
        self._budget = budget
        self._set_by_budget = set_by_budget
        self._started_s = time.monotonic()

    def budget_note(self) -> str | None:
        """Return the sentence that names the budget, or ``None`` unless it cut this wait short.

        The budget cut the wait short when what was left of it set the wait's
        time and the wait used all of that time.
        """
        if not self._set_by_budget or time.monotonic() - self._started_s < self.timeout_s:
            return None
        return (
            f"This wait had {self.timeout_s:.0f} s, all that was left of {self._budget.describe()}."
        )

    def explain(self, message: str) -> str:
        """Return *message* with :meth:`budget_note` added to the end of its first line."""
        note = self.budget_note()
        if note is None:
            return message
        first, newline, rest = message.partition("\n")
        joint = " " if first.endswith(".") else ". "
        return f"{first}{joint}{note}{newline}{rest}"


def _remove_prior_seed_files(work_dir: Path, seed_id: str) -> None:
    """Remove the files a prior seed's run left in *work_dir* that a bundle copies."""
    for stale_name in (
        *PROCESS_LOG_NAMES,
        *RUN_CONFIG_NAMES,
        *HOST_RECORD_NAMES,
        *STREAM_LOG_NAMES,
    ):
        stale_log = work_dir / stale_name
        if stale_log.exists():
            try:
                stale_log.unlink()
            except OSError:
                logger.warning("[%s] Could not remove %s", seed_id, stale_log)
    stale_bag = work_dir / ROSBAG_DIR_NAME
    if stale_bag.is_dir():
        shutil.rmtree(stale_bag, ignore_errors=True)


def _set_aside_unsaved_run(work_dir: Path, seed_id: str) -> Path:
    """Move this run's files out of *work_dir* into a folder of their own, and return it.

    A later seed in the same work folder removes the files a prior seed left,
    before it starts. A run whose bundle was not saved therefore moves its
    files where that removal does not reach.
    """
    unsaved = work_dir / UNSAVED_RUNS_DIR
    dest = unsaved / seed_id
    suffix = 2
    while dest.exists():
        dest = unsaved / f"{seed_id}_{suffix}"
        suffix += 1
    dest.mkdir(parents=True)
    for name in (
        *PROCESS_LOG_NAMES,
        *RUN_CONFIG_NAMES,
        *HOST_RECORD_NAMES,
        *STREAM_LOG_NAMES,
        RUN_LOG_NAME,
        ACTOR_POSITIONS_NAME,
        ACTOR_DRIVER_LOG_NAME,
        ROSBAG_DIR_NAME,
        bundle_not_saved_name(seed_id),
    ):
        run_file = work_dir / name
        if run_file.exists():
            shutil.move(run_file, dest / name)
    return dest


def _receive_buffer_bytes(engine: str) -> int | None:
    """Return the receive buffer a user's Fast DDS profile gets in the run's copy on *engine*."""
    return ISAAC_RECEIVE_BUFFER_BYTES if engine == "isaac" else None


def run_scenario(
    seed: ScenarioSeed,
    headless: bool = True,
    timeout_override_s: int | None = None,
    work_dir: Path | None = None,
    replay_dir: Path | None = None,
    seed_yaml_path: Path | None = None,
    project_config: "ProjectConfig | None" = None,
    suite_started_at: str | None = None,
    engine: str = "gazebo",
    isolation: WorkerIsolation | None = None,
    site_policy: SitePolicy | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    adapter_factory: "Callable[[RobotProfile, bool], EngineAdapter] | None" = None,
    before_cleanup: "Callable[[ScenarioResult], None] | None" = None,
    alone: bool = False,
) -> ScenarioResult:
    """Execute a single scenario through the full 18-phase lifecycle.

    The scenario budget (from *timeout_override_s* or the seed's
    ``constraints.max_runtime_s``) is enforced in two regimes. Setup
    phases share it in wall-clock time: every adapter call receives the
    *remaining* wall time, and exhausting it before the goal is
    dispatched is a timeout result. The navigation goal then gets the
    full budget again in **sim time** streamed from ``/clock``, measured
    from goal dispatch, so neither a host running slower than real time
    nor the sim time setup consumed can starve a healthy drive of the
    sim-seconds the budget intends. A stretched wall-clock backstop
    (:func:`_nav_wall_backstop_s`) from dispatch is the hard outer bound,
    and a sim clock that stops advancing for :data:`_CLOCK_STALL_WINDOW_S`
    times the scenario out early; when ``/clock`` is never observed the
    navigation budget is spent in wall-clock time from dispatch instead.

    Args:
        seed: A validated scenario seed describing the test.
        headless: If ``True``, run Gazebo without a GUI (requires
            Xvfb).
        timeout_override_s: If set, overrides the seed's
            ``constraints.max_runtime_s`` as the scenario budget
            (wall-bounded setup + sim-time-bounded navigation).
        work_dir: Directory for temporary SDF, map, and log files.
            When ``None``, a fresh private temp directory is created:
            a fixed shared path would be predictable (symlink attacks)
            and let concurrent invocations cross-contaminate. That
            directory is removed when the scenario ends, unless its
            bundle was not saved.
        replay_dir: If set, save a replay bundle to this directory
            after the scenario completes (before temp file cleanup).
            When the save fails, the run's files move into
            ``unsaved/<seed_id>/`` in the work directory.
        seed_yaml_path: Path to the original seed YAML on disk.
            Copied into the replay bundle when *replay_dir* is set.
        project_config: Optional :class:`~simsentry.config.ProjectConfig`
            loaded from ``simsentry.yaml``. Threads custom robot
            paths, Nav2 param overrides, and dynamic-actor speed limits
            through the scenario lifecycle.
        engine: Simulation engine backend. ``"gazebo"`` (default) runs
            the SDF + ``gzserver`` path. ``"isaac"`` generates a USD
            world in a subprocess and drives Isaac Sim's
            ``SimulationApp`` via :class:`IsaacAdapter`; sensor data
            still flows through the Nav2 / metrics ROS 2 topic path.
        isolation: Per-worker resource reservation for concurrent
            execution. When set, its ``ROS_DOMAIN_ID`` /
            ``GAZEBO_MASTER_URI`` are applied to the process
            environment and its ``work_dir`` overrides *work_dir*.
            ``None`` (the default) leaves both untouched.
        site_policy: The site policy. Authoritative: the caller
            resolves it from *project_config* once, and its values
            replace the seed's run-wide speed limit and zone limits at
            gate evaluation. ``None`` keeps the seed's own limits.
        robot_top_speed_mps: The robot's commanded top speed, resolved
            by the caller. It decides which speed zones the mask draws,
            and the report names the gates this robot is not expected to
            trip.
        robot_top_speed_source: Where the caller resolved the top speed
            from, named in the zone line of a zone the mask does not draw.
        adapter_factory: Builds the engine adapter from the resolved robot
            profile and *headless*, in place of the adapter the runner would
            pick for *engine*. The runner enters that adapter at the launch
            phase but never tears it down: the caller keeps its reference,
            reads the result, then closes the engine itself. That order is
            how a caller survives an engine whose shutdown ends the process.
        before_cleanup: Called with the result before Phase 18 stops anything,
            when the scenario reached its result without a signal. An error it
            raises is logged and leaves the result as it is. ``None`` calls
            nothing.
        alone: Whether no other run of the suite runs beside this one. A
            Gazebo run short of CPU can keep its verdict only when this is
            ``True``.

    Returns:
        A :class:`ScenarioResult` summarizing the outcome.
    """
    if engine not in _VALID_ENGINES:
        raise ValueError(f"Unknown engine {engine!r}. Valid: {sorted(_VALID_ENGINES)}")

    apply_blas_thread_env()

    # Apply per-worker isolation before any subprocess launch so every
    # adapter's os.environ.copy() inherits this worker's transport. A GUI
    # run keeps the inherited real display: the pool only ever runs GUI
    # workers one at a time, and the viewer must attach where the user is.
    owns_work_dir = False
    if isolation is not None:
        apply_isolation_env(isolation, keep_display=not headless)
        work_dir = isolation.work_dir
    elif work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="simsentry_"))
        owns_work_dir = True
    ros_domain_id = read_ros_domain_id()

    nav_timeout = timeout_override_s or seed.constraints.max_runtime_s
    budget = SetupBudget(nav_timeout)
    t_start = budget.started_s

    # Handles that must be cleaned up regardless of outcome.
    adapter: "EngineAdapter | None" = None
    rsp_proc: subprocess.Popen | None = None
    nav2_proc: subprocess.Popen | None = None
    actor_driver_proc: subprocess.Popen | None = None
    actor_driver_log_fh = None
    held_stop = HeldStop()
    rosbag_proc: subprocess.Popen | None = None
    rosbag_log_fh = None
    rosbag_stop_fn = None  # captured from the recorder extension
    clock_monitor: SimClockMonitor | None = None
    metrics_collector: MetricsCollector | None = None
    world_path: Path | None = None
    map_yaml_path: Path | None = None
    keepout_mask_yaml: Path | None = None
    keepout_procs: list[subprocess.Popen] = []
    speed_mask_yaml: Path | None = None
    speed_procs: list[subprocess.Popen] = []
    zone_filters: list[ZoneFilterRecord] = []
    localization_wait: LocalizationWait | None = None
    nav_dispatch_sim_s: float | None = None
    nav_sim_duration_s: float | None = None
    dispatch_read: HostRead | None = None
    drive_end_read: HostRead | None = None
    cpu_wait_reader = CpuWaitReader() if engine == "gazebo" else None

    # The result is stored here so the finally block can append "cleanup".
    result: ScenarioResult | None = None
    saved_bundle: Path | None = None
    bundle_not_saved = False
    engine_closed = False
    seed_yaml_source: Path | None = seed_yaml_path  # for replay bundle
    robot_model = _resolve_robot_model(project_config)
    profile: RobotProfile | None = None
    drive_probe: DriveProbeRecord | None = None
    seed_unreachable_gates = unreachable_gates(
        seed.gates, seed.layout.speed_zones, robot_top_speed_mps, site_policy
    )

    def _make_result(
        status: str,
        goal_reached: bool = False,
        nav_duration_s: float | None = None,
        nav_dispatch_sim_s: float | None = None,
        nav_sim_duration_s: float | None = None,
        nav_timeout_reason: str | None = None,
        nav_status: str | None = None,
        error_message: str | None = None,
        error_kind: ErrorKind | None = None,
        gate_evaluation: GateResults | None = None,
        metrics: MetricsSnapshot | None = None,
        owned_process_exits: list[OwnedExit] | None = None,
        stack_silences: StackSilenceRead | None = None,
        stall_after_failure: str | None = None,
    ) -> ScenarioResult:
        nonlocal result
        # A run with a second clock has no verdict, whatever else ended it.
        second_clock = (
            clock_monitor.second_clock()
            if clock_monitor is not None
            and nav_status != SECOND_CLOCK_STATUS
            and error_kind != "interrupted"
            else None
        )
        if second_clock is not None:
            ending = (error_message or "").split("\n")[0]
            error_message = second_clock_text(second_clock, "during this run", ending)
            status, error_kind, nav_status = "error", "infrastructure", SECOND_CLOCK_STATUS
            goal_reached, nav_timeout_reason, gate_evaluation = False, None, None
        # A run in which Gazebo downloaded a file is a config error, even with a second clock.
        downloads = _model_downloads() if error_kind != "interrupted" else []
        if downloads:
            ending = (error_message or "").split("\n")[0]
            error_message = model_download_text(downloads, ending)
            logger.error("[%s] %s", seed.id, error_message)
            status, error_kind = "error", "config"
            if nav_status == SECOND_CLOCK_STATUS:
                nav_status = None
            goal_reached, nav_timeout_reason, gate_evaluation = False, None, None
        # Post-dispatch the adapter is the source of truth for engine
        # identity; eager-error calls fire before _select_adapter binds it.
        result_engine = adapter.engine_name if adapter is not None else engine
        record = (
            drive_probe
            if drive_probe is not None or adapter is None
            else adapter.drive_probe_record
        )
        releases: list[ActorRelease] = []
        if metrics is not None:
            record, releases = drive_records(
                seed,
                work_dir,
                metrics,
                record,
                label=seed.id,
                outline=profile.outline if profile is not None else None,
            )
        result = ScenarioResult(
            seed_id=seed.id,
            status=status,  # type: ignore[arg-type]
            goal_reached=goal_reached,
            duration_s=time.monotonic() - t_start,
            nav_duration_s=nav_duration_s,
            nav_dispatch_sim_s=nav_dispatch_sim_s,
            nav_sim_duration_s=nav_sim_duration_s,
            nav_timeout_reason=nav_timeout_reason,
            nav_status=nav_status,
            error_message=error_message,
            error_kind=error_kind,
            phases_completed=budget.phases,
            gate_evaluation=gate_evaluation,
            metrics=metrics,
            suite_started_at=suite_started_at,
            engine=result_engine,  # type: ignore[arg-type]
            robot_model=robot_model,
            ros_domain_id=ros_domain_id,
            site_policy=site_policy,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
            unreachable_gates=list(seed_unreachable_gates),
            scan_source=adapter.scan_source if adapter is not None else None,
            scan_band=adapter.scan_band if adapter is not None else None,
            physics_thread=adapter.physics_thread if adapter is not None else None,
            robot_outline=profile.outline if profile is not None else None,
            drive_probe=record,
            zone_filters=list(zone_filters),
            localization_wait=localization_wait,
            actor_releases=releases,
            owned_process_exits=list(owned_process_exits or []),
            stack_silences=stack_silences,
            stall_after_failure=stall_after_failure,
        )
        return result

    def _model_downloads() -> list[str]:
        """Return the URLs gzserver's log of this run names as downloads."""
        return [] if world_path is None else model_downloads(gzserver_log_path(world_path))

    def _setup_ended(phase_label: str, next_step: str) -> bool:
        """Record the result and return ``True`` when setup cannot go on to *next_step*."""
        # An exited engine is checked first: it also explains a spent budget.
        engine_exit = adapter.engine_exit() if adapter is not None else None
        if engine_exit is not None:
            message = f"{ENGINE_EXITED_STATUS}: {engine_exit.describe(f'before {next_step}')}"
            logger.error("[%s] %s", seed.id, message)
            _make_result("error", error_message=message, error_kind="infrastructure")
            return True
        second_clock = clock_monitor.second_clock() if clock_monitor is not None else None
        if second_clock is not None:
            _second_clock_ended(second_clock_text(second_clock, f"before {next_step}"))
            return True
        if _model_downloads():
            _make_result("error", error_kind="config")
            return True
        if budget.exhausted():
            heartbeat_loss = (
                find_heartbeat_loss(work_dir / NAV2_CONTAINER_LOG_NAME)
                if nav2_proc is not None
                else None
            )
            if heartbeat_loss is not None:
                message = (
                    f"{_nav2_heartbeat_lost_message(heartbeat_loss, f'before the {next_step}')} "
                    f"{budget.exhausted_text(next_step)}"
                )
                logger.error("[%s] %s", seed.id, message)
                _make_result(
                    "error",
                    nav_status=NAV2_HEARTBEAT_LOST_STATUS,
                    error_message=message,
                    error_kind="infrastructure",
                )
                return True
            logger.warning("[%s] Wall-clock budget exhausted before %s", seed.id, phase_label)
            _make_result(
                "timeout",
                error_message=budget.exhausted_text(next_step),
                error_kind="setup_timeout",
            )
            return True
        return False

    def _second_clock_ended(message: str) -> None:
        """Record the result of a run that ended on a second clock, with *message* as its text."""
        logger.error("[%s] %s", seed.id, message)
        _make_result(
            "error",
            nav_status=SECOND_CLOCK_STATUS,
            error_message=message,
            error_kind="infrastructure",
        )

    def _simulator_stopped_ended(message: str, *, metrics: MetricsSnapshot | None = None) -> None:
        """Record the result of a run whose simulator stalled, with *message* as its text."""
        logger.error("[%s] %s", seed.id, message)
        _make_result(
            "error",
            nav_status=SIMULATOR_STOPPED_STATUS,
            error_message=message,
            error_kind="infrastructure",
            metrics=metrics,
        )

    def _readers_silent_ended(message: str, *, metrics: MetricsSnapshot | None = None) -> None:
        """Record the result of a run whose topic readers received nothing, with *message* as its text."""
        logger.error("[%s] %s", seed.id, message)
        _make_result(
            "error",
            nav_status=TOPIC_READERS_SILENT_STATUS,
            error_message=message,
            error_kind="infrastructure",
            metrics=metrics,
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    scenario_log = ScenarioLog(work_dir)
    child_files = ExitStack()
    try:
        # A suite shares one work_dir, and every exit saves a bundle from it,
        # so a prior seed's logs, streams, params and bag must go before this
        # seed can end.
        _remove_prior_seed_files(work_dir, seed.id)
        if engine == "gazebo":
            child_files.enter_context(child_files_folder(work_dir))
        if cpu_wait_reader is not None:
            cpu_wait_reader.start()

        # Phase 1: Validate seed
        logger.info("[%s] Phase 1: Validating seed", seed.id)
        try:
            dds = apply_dds_profile_env(receive_buffer_bytes=_receive_buffer_bytes(engine))
        except DdsProfileError as exc:
            _make_result("error", error_message=str(exc), error_kind="config")
            return result  # type: ignore[return-value]
        if dds.replaced_rmw:
            logger.info("[%s] %s", seed.id, replaced_rmw_text(dds.replaced_rmw))
        logger.debug(
            "[%s] layout=%s, aisles=%d, timeout=%ds",
            seed.id,
            seed.layout.archetype,
            seed.layout.num_aisles,
            nav_timeout,
        )
        if seed_unreachable_gates:
            logger.info(
                "[%s] %s is not expected to trip these gates (top speed %.2f m/s): %s",
                seed.id,
                robot_model,
                robot_top_speed_mps,
                "; ".join(seed_unreachable_gates),
            )
        budget.phase_done("load_seed")

        actor_refusal = _dynamic_actor_refusal(seed)
        if actor_refusal is not None:
            logger.error("[%s] %s", seed.id, actor_refusal)
            _make_result("error", error_message=actor_refusal, error_kind="config")
            return result  # type: ignore[return-value]

        if project_config is not None:
            logger.info(
                "[%s] Project config: robot.model=%s, nav.nav2_params=%s",
                seed.id,
                project_config.robot.model,
                project_config.navigation.nav2_params,
            )

        nav2_params_path: Path | None = None
        bt_xml_path: Path | None = None
        if project_config is not None:
            nav2_params_path = project_config.resolve_path(project_config.navigation.nav2_params)
            bt_xml_path = project_config.resolve_path(project_config.navigation.behavior_tree)
        logger.info(
            "[%s] Nav2 config: params=%s, bt=%s",
            seed.id,
            nav2_params_path,
            bt_xml_path,
        )

        # Before the robot profile, whose first Isaac bake of a URDF boots Kit.
        nav2_config_error = _nav2_config_error(nav2_params_path, bt_xml_path)
        if nav2_config_error is not None:
            _make_result("error", error_message=nav2_config_error, error_kind="config")
            return result  # type: ignore[return-value]

        try:
            profile = _resolve_robot_profile_for_run(
                project_config, engine=engine, sdf_output_dir=work_dir
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            _make_result("error", error_message=str(exc), error_kind="config")
            return result  # type: ignore[return-value]
        # Converting the robot is not the scenario's setup, and a first Isaac bake of
        # robot.urdf_path on a fresh host takes minutes.
        logger.info(
            "[%s] Robot profile resolved in %.1f s, outside the setup budget",
            seed.id,
            budget.exclude_elapsed(),
        )

        logger.info(
            "[%s] Robot profile: model=%s, gazebo_sdf=%s, gazebo_urdf=%s, isaac_usd=%s",
            seed.id,
            profile.model_name,
            (profile.gazebo_asset.sdf_path if profile.gazebo_asset is not None else None),
            (profile.gazebo_asset.urdf_path if profile.gazebo_asset is not None else None),
            (profile.isaac_asset.usd_url_or_path if profile.isaac_asset is not None else None),
        )
        logger.info(
            "[%s] Robot outline: %s",
            seed.id,
            "unknown (set robot.footprint)"
            if profile.outline is None
            else profile.outline.describe(),
        )

        refusal = _seed_refusal(seed, profile, project_config, engine)
        if refusal is not None:
            refusal_message, refusal_kind = refusal
            logger.error("[%s] %s", seed.id, refusal_message)
            _make_result("error", error_message=refusal_message, error_kind=refusal_kind)
            return result  # type: ignore[return-value]

        # Constructed now (cheap); entered at Phase 5. World generation
        # in Phase 2 must run before the engine process starts.
        try:
            if adapter_factory is not None:
                adapter = adapter_factory(profile, headless)
            else:
                adapter = _select_adapter(engine, profile, headless)
        except (RuntimeError, ValueError) as exc:
            logger.error("[%s] Engine adapter unavailable: %s", seed.id, exc)
            _make_result("error", error_message=str(exc), error_kind="config")
            return result  # type: ignore[return-value]

        # Phase 2: Generate the engine's world file
        logger.info("[%s] Phase 2: Generating world", seed.id)
        world_wait = budget.wait()
        try:
            gen_params = params_from_seed(seed)
            world_path = adapter.generate_world(seed, work_dir, timeout_s=world_wait.timeout_s)
            logger.debug("[%s] World written to %s", seed.id, world_path)
            budget.phase_done("generate_world")
        except Exception as exc:
            detail = world_wait.explain(str(exc))
            logger.error("[%s] Phase 2 failed: %s", seed.id, detail)
            _make_result(
                "error",
                error_message=f"World generation failed: {detail}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]

        # Phase 3: Inject dynamic actors into the world
        # When the seed defines dynamic actors, the adapter injects them
        # into the generated world before the engine reads it.
        if seed.actors_dynamic:
            logger.info("[%s] Phase 3: Injecting dynamic actors", seed.id)
            try:
                adapter.inject_dynamic_actors(seed, world_path, work_dir)
                budget.phase_done("inject_dynamic_actors")
            except Exception as exc:
                logger.error("[%s] Phase 3 failed: %s", seed.id, exc)
                _make_result(
                    "error",
                    error_message=f"Dynamic actor injection failed: {exc}",
                    error_kind="infrastructure",
                )
                return result  # type: ignore[return-value]
        else:
            logger.info(
                "[%s] Phase 3: Skipping actor injection (the seed has no dynamic actors)", seed.id
            )

        # Phase 4: Generate the map
        logger.info("[%s] Phase 4: Generating the map", seed.id)
        try:
            map_result = generate_map(
                gen_params,
                output_dir=work_dir / MAPS_DIR_NAME,
                name_prefix=seed.id,
            )
            map_yaml_path = map_result.yaml_path
            logger.info(
                "[%s] Generated map: %s (%d×%d px)",
                seed.id,
                map_yaml_path,
                map_result.width_px,
                map_result.height_px,
            )
            budget.phase_done("generate_map")
        except Exception as exc:
            logger.error("[%s] Phase 4 failed: %s", seed.id, exc)
            _make_result(
                "error",
                error_message=f"Map generation failed: {exc}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]

        # Phase 4 tail: render the forbidden and speed zones to costmap filter
        # masks so Nav2 can apply them (Phase 8 injects the params and
        # launches the servers). A mask works on any engine: it is published
        # in the map frame.
        logger.info("[%s] Phase 4: Rendering costmap filter masks", seed.id)
        try:
            filter_masks = render_filter_masks(
                seed,
                gen_params,
                work_dir / "maps",
                project_config=project_config,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
            )
        except FilterMaskError as exc:
            logger.error("[%s] %s", seed.id, exc)
            _make_result("error", error_message=str(exc), error_kind="config")
            return result  # type: ignore[return-value]
        keepout_mask_yaml = filter_masks.keepout
        speed_mask_yaml = filter_masks.speed

        if _setup_ended("Phase 5", "engine launch"):
            return result  # type: ignore[return-value]

        # Phase 5: Launch the simulation engine
        # The adapter enters its context (Isaac Sim boots ``SimulationApp``
        # here) and starts the engine on the generated world, including
        # any virtual display the engine's renderer needs.
        logger.info("[%s] Phase 5: Launching engine", seed.id)
        # The engine's own start is the host's, not the scenario's setup: a
        # fresh host's first Kit start compiles shaders for minutes.
        started_at = time.monotonic()
        try:
            adapter.__enter__()
        except Exception as exc:
            logger.error("[%s] Phase 5 failed: %s", seed.id, exc)
            _make_result(
                "error",
                error_message=f"Engine launch failed: {exc}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]
        started_s = budget.exclude(time.monotonic() - started_at)
        if round(started_s) >= 1:
            logger.info(
                "[%s] Engine started in %.1f s, outside the setup budget", seed.id, started_s
            )
        engine_wait = budget.wait()
        try:
            adapter.launch_engine(world_path, headless, timeout_s=engine_wait.timeout_s)
            budget.phase_done("launch_engine")
        except DdsProfileError as exc:
            logger.error("[%s] Phase 5 failed: %s", seed.id, exc)
            _make_result("error", error_message=str(exc), error_kind="config")
            return result  # type: ignore[return-value]
        except Exception as exc:
            detail = engine_wait.explain(str(exc))
            logger.error("[%s] Phase 5 failed: %s", seed.id, detail)
            _make_result(
                "error",
                error_message=f"Engine launch failed: {detail}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]

        # The nav deadline is enforced in sim time (Phase 13): stream /clock
        # from engine-up so its origin can be rebased at goal dispatch.
        # Non-fatal: with no /clock the deadline stays wall-clock.
        clock_monitor = SimClockMonitor(
            work_dir,
            repeats_stamps=adapter.clock_repeats_stamps,
            use_daemon=adapter.uses_ros2_daemon,
        )
        clock_monitor.start()
        sim_progress: SimProgress = adapter.sim_progress() or clock_monitor

        # Phase 6: Read the robot's model, then spawn the robot. An Isaac model
        # can be named by a URL; Gazebo's spawn reads its local SDF or URDF.
        if adapter.engine_name == "isaac":
            if _setup_ended("Phase 6", "robot asset read"):
                return result  # type: ignore[return-value]
            logger.info("[%s] Phase 6: Reading the robot asset", seed.id)
            try:
                adapter.read_robot_asset(wall_deadline=budget.deadline)
            except Exception as exc:
                logger.error("[%s] Phase 6 failed: %s", seed.id, exc)
                _make_result(
                    "error",
                    error_message=f"Robot spawn failed: {exc}",
                    error_kind=_spawn_error_kind(exc),
                )
                return result  # type: ignore[return-value]
            budget.phase_done("read_robot_asset")
        if _setup_ended("Phase 6", "robot spawn"):
            return result  # type: ignore[return-value]

        logger.info("[%s] Phase 6: Spawning robot", seed.id)
        spawn_wait = budget.wait()
        try:
            adapter.spawn_robot(seed, work_dir, wall_deadline=budget.deadline, held_stop=held_stop)
            # The renderer's first frames after the robot entered the stage are
            # the host's shader compile, as the engine's own start is.
            compiled_s = budget.exclude(adapter.renderer_first_frames_s)
            if round(compiled_s) >= 1:
                logger.info(
                    "[%s] The renderer's first frames took %.1f s, outside the setup budget",
                    seed.id,
                    compiled_s,
                )
            budget.exclude(adapter.sim_waits_past_limit_s)
            budget.phase_done("spawn_robot")
        except DrivePreflightTimeout as exc:
            logger.warning("[%s] %s", seed.id, DRIVE_PREFLIGHT_BUDGET_EXHAUSTED)
            _make_result(
                "timeout",
                error_message=spawn_wait.explain(f"{DRIVE_PREFLIGHT_BUDGET_EXHAUSTED}: {exc}"),
                error_kind="setup_timeout",
            )
            return result  # type: ignore[return-value]
        except SimulatorStoppedError as exc:
            _simulator_stopped_ended(str(exc))
            return result  # type: ignore[return-value]
        except TopicReadersSilentError as exc:
            _readers_silent_ended(str(exc))
            return result  # type: ignore[return-value]
        except Exception as exc:
            logger.error("[%s] Phase 6 failed: %s", seed.id, exc)
            _make_result(
                "error",
                error_message=f"Robot spawn failed: {exc}",
                error_kind=_spawn_error_kind(exc),
            )
            return result  # type: ignore[return-value]

        # Phase 6 tail: drive preflight for custom (BYOS) robots. It measures
        # idle drift, a forward /cmd_vel response and the slowest in-place
        # turn, which catches drivetrain defects no file reveals statically
        # (inverted wheel <axis> signs, dead plugin wiring, namespaced
        # odometry, a robot held in the floor) before any navigation
        # infrastructure launches. Nothing else publishes /cmd_vel yet. The
        # forward leg stops at 1.5 cm of odometry, but the drive's own command
        # lag carries the robot a decimeter or two further. The turns end at
        # the start heading. Phase 8 reads where the robot stands and gives
        # AMCL that pose, so the offset the probe leaves is not the
        # localizer's start error.
        # Adapters that run their own probe at spawn are skipped.
        if (
            profile.model_name == "custom"
            and not adapter.provides_drive_preflight
            and (project_config is None or project_config.robot.drive_preflight)
        ):
            if _setup_ended("drive preflight", "drive preflight"):
                return result  # type: ignore[return-value]
            logger.info("[%s] Phase 6: Drive preflight", seed.id)
            probe_wait = budget.wait()
            try:
                preflight = adapter.run_blocking(
                    probe_drive,
                    work_dir=work_dir,
                    held_stop=held_stop,
                    drive_state=adapter.drive_state_source(),
                    wall_deadline=budget.deadline,
                    use_daemon=adapter.uses_ros2_daemon,
                    progress=sim_progress,
                )
            except Exception as exc:
                logger.error("[%s] Drive preflight errored: %s", seed.id, exc)
                _make_result(
                    "error",
                    error_message=f"Drive preflight failed: {exc}",
                    error_kind="infrastructure",
                )
                return result  # type: ignore[return-value]
            drive_probe = preflight.record
            for sim_wait in preflight.sim_waits:
                logger.info("[%s] %s", seed.id, sim_wait.describe())
            budget.exclude(past_limit_s(preflight.sim_waits))
            if preflight.simulator_stopped:
                _simulator_stopped_ended(preflight.message)
                return result  # type: ignore[return-value]
            if preflight.readers_silent:
                _readers_silent_ended(preflight.message)
                return result  # type: ignore[return-value]
            if preflight.timed_out:
                logger.warning("[%s] %s", seed.id, DRIVE_PREFLIGHT_BUDGET_EXHAUSTED)
                _make_result(
                    "timeout",
                    error_message=probe_wait.explain(
                        f"{DRIVE_PREFLIGHT_BUDGET_EXHAUSTED}: {preflight.message}"
                    ),
                    error_kind="setup_timeout",
                )
                return result  # type: ignore[return-value]
            if not preflight.ok:
                logger.error("[%s] Drive preflight failed: %s", seed.id, preflight.message)
                _make_result(
                    "error",
                    error_message=f"Drive preflight failed: {preflight.message}",
                    error_kind="robot_refused",
                )
                return result  # type: ignore[return-value]
            budget.phase_done("drive_preflight")
            logger.info("[%s] Drive preflight passed: %s", seed.id, preflight.message)

        # Phase 7: Launch robot_state_publisher
        # Publishes static TF (base_footprint to base_link, sensor frames)
        # that Nav2's costmaps require. Engines whose robot bakes its own
        # TF publisher skip this: a parallel robot_state_publisher would
        # broadcast a conflicting frame tree and break AMCL localization.
        if adapter.needs_robot_state_publisher:
            if _setup_ended("Phase 7", "robot_state_publisher"):
                return result  # type: ignore[return-value]
            logger.info("[%s] Phase 7: Launching robot_state_publisher", seed.id)
            rsp_wait = budget.wait()
            try:
                rsp_proc = launch_robot_state_publisher(
                    profile,
                    use_sim_time=True,
                    timeout_s=rsp_wait.timeout_s,
                    work_dir=work_dir,
                )
                budget.phase_done("robot_state_publisher")
            except Exception as exc:
                detail = rsp_wait.explain(str(exc))
                logger.error("[%s] Phase 7 failed: %s", seed.id, detail)
                _make_result(
                    "error",
                    error_message=f"robot_state_publisher launch failed: {detail}",
                    error_kind="infrastructure",
                )
                return result  # type: ignore[return-value]
        else:
            logger.info(
                "[%s] Phase 7: Skipping robot_state_publisher (engine robot publishes its own /tf)",
                seed.id,
            )

        # Phase 7 tail: start the contact recorder before Nav2's processes
        # join, so it holds a message from before the measurement starts.
        logger.info("[%s] Phase 7: Starting the contact recorder", seed.id)
        try:
            # Engines whose adapter writes its own contacts.log (Isaac's
            # PhysX recorder) have it parsed directly; the Gazebo path has
            # the collector record the contacts topic stream itself.
            if adapter.provides_contact_log:
                contact_kwargs: dict = {"contacts_log_path": work_dir / CONTACTS_LOG_NAME}
            else:
                contact_kwargs = {"contacts_topic": CONTACT_TOPIC}
            metrics_collector = MetricsCollector(
                adapter=adapter,
                work_dir=work_dir,
                world_frame_odom=adapter.odom_is_world_frame,
                sim_clock=clock_monitor.latest_s,
                low_scan=adapter.low_scan,
                ground_truth_topic=adapter.ground_truth_odom_topic,
                moving_actors=moving_actor_types(seed.actors_dynamic),
                **contact_kwargs,
            )
            metrics_collector.start_contact_recording()
            metrics_collector.prepare_streams()
        except Exception as exc:
            logger.error("[%s] Phase 7 failed to start the contact recorder: %s", seed.id, exc)
            _make_result(
                "error",
                error_message=f"Metrics collector start failed: {exc}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]

        if _setup_ended("Phase 8", "Nav2 launch"):
            return result  # type: ignore[return-value]

        # Phase 8: Launch Nav2 with map_server and AMCL on the generated map
        logger.info("[%s] Phase 8: Launching Nav2", seed.id)
        tf2_build = deadlocking_tf2_build()
        if tf2_build is not None:
            logger.warning("[%s] %s", seed.id, tf2_build.warning())

        pose_override = adapter.nav2_initial_pose_override(seed)
        nav2_initial_pose: tuple[float, float, float] | None = (
            (pose_override["x"], pose_override["y"], pose_override["yaw"])
            if pose_override is not None
            else None
        )
        nav2_amcl_base_frame_id: str | None = adapter.nav2_amcl_base_frame_id()

        # User's simsentry.yaml nav2_params wins over the profile overlay;
        # the overlay only fires when the user has not opted into a custom
        # nav2 config.
        profile_overlay = profile.nav2_overlay_for(adapter.engine_name)
        effective_nav2_params_path = nav2_params_path
        if effective_nav2_params_path is None and profile_overlay is not None:
            try:
                effective_nav2_params_path = _build_profile_overlay_params(
                    profile_overlay,
                    work_dir / "nav2_params_profile_merged.yaml",
                )
                logger.info(
                    "[%s] Nav2 profile overlay applied: %s → %s",
                    seed.id,
                    profile_overlay,
                    effective_nav2_params_path,
                )
            except Exception as exc:
                logger.error("[%s] Profile Nav2 overlay merge failed: %s", seed.id, exc)
                _make_result(
                    "error",
                    error_message=f"Nav2 profile overlay merge failed: {exc}",
                    error_kind="config",
                )
                return result  # type: ignore[return-value]

        # Phase 8: costmap filter servers, before the Nav2 launch so the
        # latched mask and filter info are available when the costmaps
        # configure. A zone seed whose filter fails to come up errors out
        # rather than running with the zones silently invisible. That
        # would flip routing verdicts without a trace.
        filter_wait = budget.wait(FILTER_ACTIVATION_TIMEOUT_S)
        try:
            filter_plan = inject_filter_params(
                filter_masks,
                effective_nav2_params_path,
                work_dir,
                seed_id=seed.id,
            )
            if filter_plan.params_path is not None:
                effective_nav2_params_path = filter_plan.params_path
            filter_procs = launch_configured_filters(
                filter_plan.masks,
                work_dir,
                timeout_s=filter_wait.timeout_s,
                launcher=lambda **kwargs: adapter.run_blocking(
                    launch_costmap_filter_servers, **kwargs
                ),
            )
            # Recorded once the servers are up: a mask whose servers never
            # activated did not reach the nav stack either.
            zone_filters = filter_plan.zones
        except CostmapFilterActivationError as exc:
            message = filter_wait.explain(str(exc))
            logger.error("[%s] %s", seed.id, message)
            _make_result("error", error_message=message, error_kind="infrastructure")
            return result  # type: ignore[return-value]
        keepout_procs = filter_procs.get(CostmapFilterKind.KEEPOUT, [])
        speed_procs = filter_procs.get(CostmapFilterKind.SPEED, [])
        if keepout_procs:
            budget.phase_done("keepout_filter_servers")
        if speed_procs:
            budget.phase_done("speed_filter_servers")

        # AMCL holds the pose it is given until the robot moves update_min_d or
        # turns update_min_a, and the probe left the robot off the seed start.
        if drive_probe is not None or adapter.drive_probe_record is not None:
            start = seed.actors_robot.start
            try:
                nav2_initial_pose = read_start_pose(
                    adapter.read_robot_pose, (start.x, start.y, start.yaw), label=seed.id
                )
            except StartPoseReadError as exc:
                _make_result("error", error_message=str(exc), error_kind="infrastructure")
                return result  # type: ignore[return-value]

        nav2_wait = budget.wait()
        try:
            launch_nav2_kwargs = dict(
                use_sim_time=True,
                map_yaml=map_yaml_path,
                timeout_s=nav2_wait.timeout_s,
                params_file=effective_nav2_params_path,
                bt_xml_file=bt_xml_path,
                initial_pose=nav2_initial_pose,
                amcl_base_frame_id=nav2_amcl_base_frame_id,
                user_params_file=nav2_params_path is not None,
                work_dir=work_dir,
                check=lambda: clock_monitor.raise_if_second_clock("during Nav2's bringup"),
                launch_sim_time_s=clock_monitor.latest_s(),
                use_daemon=adapter.uses_ros2_daemon,
            )
            nav2_proc = adapter.run_blocking(launch_nav2, **launch_nav2_kwargs)
            budget.phase_done("launch_nav2")
        except SecondClockError as exc:
            _second_clock_ended(f"{SECOND_CLOCK_STATUS}: {exc}")
            return result  # type: ignore[return-value]
        except Exception as exc:
            detail = nav2_wait.explain(str(exc))
            logger.error("[%s] Phase 8 failed: %s", seed.id, detail)
            message, launch_error_kind, launch_nav_status = nav2_launch_failure(
                exc, f"Nav2 launch failed: {detail}"
            )
            _make_result(
                "error",
                nav_status=launch_nav_status,
                error_message=message,
                error_kind=launch_error_kind,
            )
            return result  # type: ignore[return-value]
        drive_probe = check_first_turn_steps(
            drive_probe if drive_probe is not None else adapter.drive_probe_record,
            work_dir / NAV2_PARAMS_NAME,
            label=seed.id,
        )

        # Phase 9: Wait for localization
        # AMCL needs a laser scan before it publishes a valid map → odom
        # transform. Without this transform the global costmap is empty and
        # the navigator rejects goals immediately. AMCL has its start pose from
        # the parameters Phase 8 launched it with. A second pose would
        # re-initialize the filter and move the belief off that pose, so the
        # run publishes none.
        if _setup_ended("Phase 9", "localization wait"):
            return result  # type: ignore[return-value]
        logger.info("[%s] Phase 9: Waiting for localization", seed.id)
        robot = seed.actors_robot
        amcl_wait = budget.wait(30)
        given_x, given_y, given_yaw = (
            nav2_initial_pose
            if nav2_initial_pose is not None
            else (robot.start.x, robot.start.y, robot.start.yaw)
        )
        wait_loc_kwargs = dict(
            x=given_x,
            y=given_y,
            yaw=given_yaw,
            timeout_s=amcl_wait.timeout_s,
            check=lambda: clock_monitor.raise_if_second_clock("during the localization wait"),
            use_daemon=adapter.uses_ros2_daemon,
        )
        try:
            localization_wait = adapter.run_blocking(wait_for_localization, **wait_loc_kwargs)
        except SecondClockError as exc:
            _second_clock_ended(f"{SECOND_CLOCK_STATUS}: {exc}")
            return result  # type: ignore[return-value]
        if not localization_wait.confirmed:
            localization_wait.budget_note = amcl_wait.budget_note()
            logger.warning("[%s] %s", seed.id, localization_wait.describe())
        budget.phase_done("wait_localization")

        if _setup_ended("Phase 10", "navigation goal"):
            return result  # type: ignore[return-value]

        # Phase 10: Start metrics collector
        logger.info("[%s] Phase 10: Starting metrics collector", seed.id)
        try:
            silence_limits = read_stack_input_limits(
                work_dir / NAV2_PARAMS_NAME, work_dir / NAV2_CONTAINER_LOG_NAME
            )
            logger.info(
                "[%s] Nav2 stops trusting /scan after %.2f s and odometry after %.2f s of silence",
                seed.id,
                silence_limits.scan_s,
                silence_limits.odom_s,
            )
            metrics_collector.start(silence_limits, read_stack_frames(work_dir / NAV2_PARAMS_NAME))
            budget.phase_done("start_metrics")
        except Exception as exc:
            logger.error("[%s] Phase 10 failed: %s", seed.id, exc)
            _make_result(
                "error",
                error_message=f"Metrics collector start failed: {exc}",
                error_kind="infrastructure",
            )
            return result  # type: ignore[return-value]

        # Phase 11: Start rosbag recorder (Pro only). Runs alongside
        # the MetricsCollector and is non-fatal: a failed recorder must
        # never break the run, since the collector's snapshot still drives
        # the gate verdict when the bag is missing.
        # Skipped when the engine adapter does not support rosbag
        # recording. The recorder depends on the subprocess surface.
        _recorder = _get_rosbag_recorder() if adapter.record_rosbag else None
        bag_refusal = _pro_license_refusal("Recording a rosbag") if _recorder is not None else None
        if bag_refusal is not None:
            logger.warning(
                "[%s] Phase 11: no rosbag, so the gates read the topic streams. %s",
                seed.id,
                bag_refusal,
            )
        elif _recorder is not None:
            _start_rosbag, _stop_rosbag = _recorder
            try:
                low_scan = adapter.low_scan
                rosbag_proc, rosbag_log_fh = _start_rosbag(
                    work_dir, extra_topics=() if low_scan is None else (low_scan.topic,)
                )
                rosbag_stop_fn = _stop_rosbag
                budget.phase_done("start_rosbag")
                logger.info(
                    "[%s] Phase 11: Rosbag recorder started (PID %d)",
                    seed.id,
                    rosbag_proc.pid,
                )
            except Exception as exc:
                logger.error("[%s] Phase 11 failed: %s", seed.id, exc)
                logger.warning("[%s] Continuing without rosbag recorder", seed.id)
                rosbag_proc = None
                rosbag_log_fh = None
                rosbag_stop_fn = None
        else:
            logger.info(
                "[%s] Phase 11: Skipping the rosbag recorder (%s)",
                seed.id,
                "simsentry-pro is not installed"
                if adapter.record_rosbag
                else "the rosbag recorder does not support this engine",
            )

        # The goal waits for every gate stream's first message, so the gates see
        # the drive from dispatch. It waits before the actor driver starts, so
        # the actors keep their timing against dispatch.
        stream_wait = budget.wait(SOURCE_SILENCE_LIMIT_S)
        bag_waiting = _bag_topics_waiting(rosbag_proc, work_dir)
        # Only a run that reads its CPU wait uses the age of the map to odom transform. The age needs
        # the bag's first /odom stamp at or before dispatch, the newest clock sample.
        recorder_missing = (
            _recorder_waiting(metrics_collector, clock_monitor)
            if cpu_wait_reader is not None
            else None
        )
        first_samples = adapter.run_blocking(
            metrics_collector.wait_for_first_samples,
            stream_wait.timeout_s,
            _all_waiting(bag_waiting, recorder_missing),
            progress=sim_progress,
            start_control=stream_wait_control(metrics_collector, work_dir / NAV2_PARAMS_NAME),
        )
        logger.info("[%s] %s", seed.id, first_samples.record.describe())
        budget.exclude(first_samples.record.past_limit_s)
        waiting = streams_the_run_reads(
            first_samples.waiting,
            seed.gates,
            work_dir / NAV2_PARAMS_NAME,
            seed.id,
        )
        simulator_stopped = first_samples.record.ended == "simulator_stopped"
        if waiting or simulator_stopped:
            if _setup_ended("Phase 12", "navigation goal"):
                return result  # type: ignore[return-value]
            if simulator_stopped:
                snapshot = metrics_collector.stop()
                metrics_collector = None  # mark as stopped
                _simulator_stopped_ended(
                    simulator_stopped_text(first_samples.record), metrics=snapshot
                )
                return result  # type: ignore[return-value]
            if first_samples.record.ended == "topic_readers_silent":
                snapshot = metrics_collector.stop()
                metrics_collector = None  # mark as stopped
                _readers_silent_ended(
                    topic_readers_silent_text(first_samples.record, waiting), metrics=snapshot
                )
                return result  # type: ignore[return-value]
            message = stream_wait.explain(
                gate_streams_not_started_text(
                    waiting, first_samples.record, metrics_collector.reader_exits(waiting)
                )
            )
            logger.error("[%s] %s", seed.id, message)
            snapshot = metrics_collector.stop()
            metrics_collector = None  # mark as stopped
            _make_result(
                "error",
                nav_status=GATE_STREAM_NOT_STARTED_STATUS,
                error_message=message,
                error_kind="infrastructure",
                metrics=snapshot,
            )
            return result  # type: ignore[return-value]
        unsubscribed = [] if bag_waiting is None else bag_waiting()
        if unsubscribed:
            logger.warning(
                "[%s] %s not subscribed %.0f s after the wait began, so the run sends the goal, "
                "and the topic streams cover what the bag misses",
                seed.id,
                ", ".join(unsubscribed),
                first_samples.record.wall_s,
            )
        unrecorded = [] if recorder_missing is None else recorder_missing()
        if unrecorded:
            logger.warning(
                "[%s] The silence-check recorder had recorded %s %.0f s after the wait began, so "
                "the run sends the goal and may not measure the age of the map to odom transform",
                seed.id,
                " and ".join(unrecorded),
                first_samples.record.wall_s,
            )
        budget.phase_done("wait_gate_streams")

        # Phase 12: Start actor driver (Pro only)
        # The actor driver moves dynamic actor <model> elements via
        # /set_entity_state at ~10 Hz. Must start before the
        # nav goal so actors are moving when the robot encounters them.
        # Skipped when the engine does not drive actors by subprocess.
        if seed.actors_dynamic and adapter.drive_actors_subprocess:
            _start_driver = _get_actor_driver_starter()
            if _start_driver is not None:
                logger.info("[%s] Phase 12: Starting the actor driver", seed.id)
                driver_wait = budget.wait(_ACTOR_DRIVER_READY_TIMEOUT_S)
                try:
                    actor_driver_proc, actor_driver_log_fh = _start_driver(
                        seed,
                        work_dir,
                        robot_outline=profile.outline,
                    )
                    budget.phase_done("start_actor_driver")
                    logger.info(
                        "[%s] Actor driver started (PID %d) for %d actor(s)",
                        seed.id,
                        actor_driver_proc.pid,
                        len(seed.actors_dynamic),
                    )
                    # The drive starts once the engine has accepted the
                    # driver's first actor pose, which is the first proof
                    # that it can move them. A driver that crashes before
                    # that (wrong service name, missing rclpy) reports its
                    # exit here.
                    t_ready = time.monotonic()
                    rc = _wait_for_actor_driver(
                        actor_driver_proc,
                        work_dir,
                        driver_wait.timeout_s,
                    )
                    if rc is not None:
                        message = _actor_driver_exit_message(
                            rc, work_dir, "before it placed its actors"
                        )
                        logger.error("[%s] %s", seed.id, message)
                        # Nulling skips terminate_process_group, which is
                        # what normally drops the driver from the session
                        # registry. Release here or the pool-end sweep
                        # spuriously reaps the dead group.
                        release_exited_session_leader(actor_driver_proc)
                        actor_driver_proc = None
                        snapshot = metrics_collector.stop()
                        metrics_collector = None  # mark as stopped
                        _make_result(
                            "error",
                            nav_status=ACTOR_DRIVER_EXITED_STATUS,
                            error_message=message,
                            error_kind="infrastructure",
                            metrics=snapshot,
                        )
                        return result  # type: ignore[return-value]
                    logger.info(
                        "[%s] Actor driver moved its first actor after %.1f s",
                        seed.id,
                        time.monotonic() - t_ready,
                    )
                except Exception as exc:
                    detail = driver_wait.explain(str(exc))
                    logger.error("[%s] Actor driver start failed: %s", seed.id, detail)
                    snapshot = metrics_collector.stop()
                    metrics_collector = None  # mark as stopped
                    _make_result(
                        "error",
                        error_message=f"Actor driver start failed: {detail}",
                        error_kind="infrastructure",
                        metrics=snapshot,
                    )
                    return result  # type: ignore[return-value]
        else:
            logger.info(
                "[%s] Phase 12: Skipping the actor driver (%s)",
                seed.id,
                "the engine moves the actors itself"
                if seed.actors_dynamic
                else "the seed has no dynamic actors",
            )

        # Phase 13: Send navigation goal (blocks until done)
        logger.info("[%s] Phase 13: Sending navigation goal", seed.id)
        dispatch_read = read_host(None if nav2_proc is None else nav2_proc.pid)
        # Written at each read, so a worker killed before its cleanup keeps what it read.
        write_host_counters(
            work_dir, {"dispatch": dispatch_read, "drive_end": None, "cleanup": None}
        )
        try:
            # Nav2 takes over the drive from here, so the probe's zero never competes with its commands.
            held_stop.release()
            # Binding deadline is SIM time: the full scenario budget in
            # sim-seconds from this dispatch, so neither a slow host nor
            # the sim time setup consumed can starve a healthy drive. The
            # wall-clock timeout below is only the stretched outer bound
            # for a sim clock that stops.
            setup_sim_s = clock_monitor.rebase()
            nav_dispatch_sim_s = clock_monitor.origin_s()
            if setup_sim_s is None:
                logger.warning(
                    "[%s] No /clock samples observed, navigation deadline falls back to wall-clock",
                    seed.id,
                )
            else:
                logger.info(
                    "[%s] Navigation budget: %d sim-seconds from dispatch (setup consumed %.1f)",
                    seed.id,
                    nav_timeout,
                    setup_sim_s,
                )

            # Armed after the release, so no actor starts while the release runs on sim time.
            if seed.actors_dynamic:
                try:
                    if actor_driver_proc is not None:
                        _arm_driver = _get_actor_driver_armer()
                        if _arm_driver is None:
                            raise RuntimeError(
                                "simsentry_pro.actors.arm_actor_driver is not importable, "
                                "the actor driver would hold its actors parked"
                            )
                        _arm_driver(work_dir, nav_dispatch_sim_s)
                        logger.info("[%s] Actor driver armed", seed.id)
                    adapter.arm_dynamic_actors(seed, nav_dispatch_sim_s)
                    budget.phase_done("arm_dynamic_actors")
                except Exception as exc:
                    logger.error("[%s] arm_dynamic_actors failed: %s", seed.id, exc)
                    snapshot = metrics_collector.stop()
                    metrics_collector = None  # mark as stopped
                    _make_result(
                        "error",
                        error_message=f"Arm dynamic actors failed: {exc}",
                        error_kind="infrastructure",
                        metrics=snapshot,
                    )
                    return result  # type: ignore[return-value]

            goal = seed.actors_robot.goal
            owned_watch = OwnedProcessWatch(
                drive_owned_processes(
                    adapter.owned_processes(),
                    clock_monitor.subscriber,
                    {
                        CostmapFilterKind.KEEPOUT: keepout_procs,
                        CostmapFilterKind.SPEED: speed_procs,
                    },
                    rsp_proc=rsp_proc,
                    rosbag_proc=rosbag_proc,
                ),
                clock_monitor.latest_s,
                nav_dispatch_sim_s,
            )
            budget_check = _make_nav_budget_check(
                clock_monitor,
                nav_timeout,
                adapter.engine_exit,
                _make_actor_driver_exit_check(actor_driver_proc),
                None if nav2_proc is None else nav2_proc.poll,
                owned_watch,
                _make_actor_record_watch(actor_driver_proc, work_dir, clock_monitor.latest_s),
            )
            nav_goal_kwargs = dict(
                x=goal.x,
                y=goal.y,
                yaw=goal.yaw,
                timeout_s=_nav_wall_backstop_s(nav_timeout),
                should_timeout=budget_check,
                early_abort=_make_handshake_lost_check(
                    clock_monitor.sim_elapsed_s,
                    work_dir / NAV2_CONTAINER_LOG_NAME,
                    label=seed.id,
                ),
                work_dir=work_dir,
            )
            nav_result = adapter.run_blocking(send_nav_goal, **nav_goal_kwargs)
            drive_end_read = read_host(None if nav2_proc is None else nav2_proc.pid)
            write_host_counters(
                work_dir, {"dispatch": dispatch_read, "drive_end": drive_end_read, "cleanup": None}
            )
            budget.phase_done("send_nav_goal")
            # Read again: the action client can return before the predicate
            # polls an engine that already exited.
            drive_engine_exit = budget_check.engine_exit or adapter.engine_exit()
            drive_second_clock = budget_check.second_clock or clock_monitor.second_clock()
            drive_driver_exit = budget_check.actor_driver_exit
            drive_nav2_exit = budget_check.nav2_exit
            if drive_nav2_exit is None and nav2_proc is not None:
                drive_nav2_exit = nav2_proc.poll()
            # The rebase above made dispatch the elapsed-time origin, so this
            # is the drive's sim-seconds. With no sample at dispatch a later
            # first sample becomes the origin instead, and elapsed sim time
            # would then count from an unknown instant.
            nav_sim_duration_s = (
                clock_monitor.sim_elapsed_s() if nav_dispatch_sim_s is not None else None
            )
            if nav_sim_duration_s is not None:
                logger.info(
                    "[%s] Navigation returned after %.1f sim-seconds (%.1f s wall)",
                    seed.id,
                    nav_sim_duration_s,
                    float(nav_result.get("duration_s") or 0.0),
                )
        except Exception as exc:
            logger.error("[%s] Phase 13 failed: %s", seed.id, exc)
            # Flush the rosbag before the metrics collector is torn down
            # so any close-call sensor readings land on disk.
            if rosbag_proc is not None:
                try:
                    rosbag_stop_fn(rosbag_proc, rosbag_log_fh)
                except Exception:
                    logger.exception("[%s] Error stopping rosbag recorder", seed.id)
                finally:
                    rosbag_proc = None
                    rosbag_log_fh = None
            # Stop the collector before returning. The snapshot may still be
            # useful for post-mortem analysis.
            snapshot = metrics_collector.stop()
            metrics_collector = None  # mark as stopped
            _make_result(
                "error",
                error_message=f"Send nav goal failed: {exc}",
                error_kind="infrastructure",
                metrics=snapshot,
            )
            return result  # type: ignore[return-value]

        # Read before the collector stops: after a drive timeout the robot can
        # still be moving, and a pose AMCL publishes then needs track samples
        # near its stamp.
        amcl_pose: AmclPose | None = None
        if (
            drive_engine_exit is None
            and drive_second_clock is None
            and drive_nav2_exit is None
            and drive_driver_exit is None
        ):
            logger.info("[%s] Reading AMCL's last pose", seed.id)
            try:
                amcl_pose = adapter.run_blocking(
                    read_amcl_pose, use_daemon=adapter.uses_ros2_daemon
                )
            except Exception:
                logger.exception("[%s] Reading AMCL's last pose failed", seed.id)

        # The one read of the owned processes after the drive, before the run stops any.
        owned_watch.poll()
        rosbag_exited = rosbag_proc is not None and any(
            e.pid == rosbag_proc.pid for e in owned_watch.exits
        )

        # Phase 14: Stop rosbag recorder (Pro only). Must run before
        # the nav2 topic publishers are torn down so the bag flush
        # captures a clean tail of /odom and /scan.
        if rosbag_proc is not None:
            logger.info("[%s] Phase 14: Stopping rosbag recorder", seed.id)
            try:
                rosbag_stop_fn(rosbag_proc, rosbag_log_fh)
                budget.phase_done("stop_rosbag")
            except Exception:
                logger.exception("[%s] Error stopping rosbag recorder", seed.id)
            finally:
                rosbag_proc = None
                rosbag_log_fh = None
        else:
            logger.info(
                "[%s] Phase 14: Skipping the rosbag recorder's shutdown (no rosbag recorder is running)",
                seed.id,
            )

        # Phase 15: Stop metrics collector
        logger.info("[%s] Phase 15: Stopping metrics collector", seed.id)
        snapshot = metrics_collector.stop()
        stack_input_arrivals = metrics_collector.stack_input_arrivals()
        stack_topics, stack_topics_unread = metrics_collector.stack_topic_record()
        metrics_collector = None  # mark as stopped so cleanup won't re-stop
        budget.phase_done("stop_metrics")
        logger.info(
            "[%s] Metrics: %d samples in %.1fs",
            seed.id,
            snapshot.sample_count,
            snapshot.duration_s,
        )
        # The gates read the actors' record, which is complete only once its driver has stopped.
        if actor_driver_proc is not None:
            try:
                terminate_process_group(
                    actor_driver_proc, name="actor driver", term_timeout=ACTOR_DRIVER_STOP_S
                )
            except Exception:
                logger.exception("[%s] Error stopping actor driver", seed.id)
            actor_driver_proc = None
        if seed.actors_dynamic:
            adapter.stop_dynamic_actors()

        shm_fallback = find_shm_fallback(
            work_dir, (*PROCESS_LOG_NAMES, *STREAM_LOG_NAMES, ACTOR_DRIVER_LOG_NAME)
        )
        if shm_fallback is not None:
            logger.error("[%s] %s", seed.id, shm_fallback)
            _make_result("error", error_message=shm_fallback, error_kind="config")
            return result  # type: ignore[return-value]

        drive = DriveOutcome(
            nav_result=nav_result,
            dispatch_sim_s=nav_dispatch_sim_s,
            sim_duration_s=nav_sim_duration_s,
            timeout_reason=budget_check.reason,
            engine_exit=drive_engine_exit,
            second_clock=drive_second_clock,
            nav2_exit=drive_nav2_exit,
            actor_driver_exit=drive_driver_exit,
            actor_record_stall=budget_check.actor_record_stall,
            amcl_pose=amcl_pose,
            owned_exit=budget_check.owned_exit,
            owned_exits=owned_watch.exits,
            wall_sim_pairs=clock_monitor.wall_sim_pairs,
            stack_input_arrivals=stack_input_arrivals,
            stack_topics=stack_topics,
            stack_topics_unread=stack_topics_unread,
        )

        def _analyze_rosbag(snapshot: MetricsSnapshot) -> None:
            # Runs after the bag is flushed (Phase 14) and the snapshot is
            # finalized (Phase 15), so the gates read the bag's metrics. Any
            # failure falls back to the collector's snapshot.
            _analyzer = _get_rosbag_analyzer()
            bag_dir = work_dir / ROSBAG_DIR_NAME
            if _analyzer is None or not bag_dir.is_dir():
                return
            logger.info("[%s] Analyzing rosbag at %s", seed.id, bag_dir)
            # An /odom anchored at the spawn point is converted to the world
            # frame using the seed's start pose, so the bag's speed samples
            # can be checked against world-frame speed zones.
            odom_origin = None
            if not adapter.odom_is_world_frame:
                start = seed.actors_robot.start
                odom_origin = (start.x, start.y, start.yaw)
            try:
                rb_metrics = _analyzer(bag_dir, odom_origin=odom_origin)
                if rb_metrics is not None:
                    snapshot.rosbag_metrics = rb_metrics
                    budget.phase_done("rosbag_analysis")
                    max_speed = (
                        f"{rb_metrics.max_speed_mps:.3f}"
                        if rb_metrics.max_speed_mps is not None
                        else "n/a"
                    )
                    logger.info(
                        "[%s] Rosbag metrics: max_speed=%s, msgs=%s",
                        seed.id,
                        max_speed,
                        rb_metrics.message_counts,
                    )
                else:
                    logger.warning(
                        "[%s] Rosbag analyzer returned None, falling back to the topic streams",
                        seed.id,
                    )
            except Exception:
                logger.exception(
                    "[%s] Rosbag analysis failed, falling back to the topic streams",
                    seed.id,
                )

        return judge_drive(
            seed,
            drive,
            snapshot,
            work_dir=work_dir,
            budget=budget,
            site_policy=site_policy,
            make_result=_make_result,
            label=seed.id,
            # A recorder that exited during the drive hands its gates to the topic streams.
            analyze_rosbag=None if rosbag_exited else _analyze_rosbag,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
            speed_mask_served=serves_speed_mask(zone_filters),
            robot_outline=profile.outline,
        )

    except Exception as exc:
        # Catch-all for truly unexpected errors.
        logger.exception("[%s] Unexpected error during scenario execution", seed.id)
        try:
            _make_result(
                "error", error_message=f"Unexpected error: {exc}", error_kind="infrastructure"
            )
        except Exception:
            # Last-resort guard: ensure we always have a result object
            # even if _make_result itself fails (extremely unlikely).
            fallback_engine = adapter.engine_name if adapter is not None else engine
            result = ScenarioResult(
                seed_id=seed.id,
                status="error",
                error_message=f"Unexpected error (result construction also failed): {exc}",
                error_kind="infrastructure",
                phases_completed=budget.phases,
                suite_started_at=suite_started_at,
                engine=fallback_engine,  # type: ignore[arg-type]
                robot_model=robot_model,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
                unreachable_gates=list(seed_unreachable_gates),
            )
        return result  # type: ignore[return-value]

    except KeyboardInterrupt as exc:
        # The interrupt goes on to the caller; the result is what the bundle
        # saved below records for this scenario.
        message = interrupted_message(exc)
        logger.warning("[%s] %s", seed.id, message)
        try:
            _make_result("error", error_message=message, error_kind="interrupted")
        except Exception:
            logger.exception("[%s] Could not record the interrupted result", seed.id)
        raise

    finally:
        # Phase 18: Cleanup (always runs)
        # A signal that arrives here is recorded and raised once the teardown
        # is done, so no step is skipped and the caller still stops.
        try:
            with deferred_interrupts():
                logger.info("[%s] Phase 18: Cleanup", seed.id)

                if (
                    before_cleanup is not None
                    and result is not None
                    and result.error_kind != "interrupted"
                ):
                    try:
                        before_cleanup(result)
                    except Exception:
                        logger.exception("[%s] Error passing on the result before cleanup", seed.id)

                try:
                    held_stop.release()
                except Exception:
                    logger.exception("[%s] Error ending the drive probe's zero publisher", seed.id)

                # Stop the metrics collector if it's still running (e.g. an
                # exception between start() and stop()). Phase 18 never reads its snapshot.
                if metrics_collector is not None:
                    try:
                        if signal_received():
                            metrics_collector.stop_unread()
                        else:
                            metrics_collector.stop()
                    except Exception:
                        logger.exception("[%s] Error stopping MetricsCollector", seed.id)

                if clock_monitor is not None:
                    try:
                        clock_monitor.stop()
                    except Exception:
                        logger.exception("[%s] Error stopping sim-clock monitor", seed.id)

                if actor_driver_proc is not None:
                    try:
                        terminate_process_group(actor_driver_proc, name="actor driver")
                    except Exception:
                        logger.exception("[%s] Error stopping actor driver", seed.id)

                # Close the log handle and dump its tail regardless of whether
                # the proc survived. An early health-check death nulls the proc
                # but the log still holds the crash traceback.
                if actor_driver_log_fh is not None:
                    try:
                        actor_driver_log_fh.close()
                        driver_log = work_dir / ACTOR_DRIVER_LOG_NAME
                        if driver_log.is_file():
                            log_text = driver_log.read_text(errors="replace").strip()
                            if log_text:
                                for line in log_text.splitlines()[-20:]:
                                    logger.info("[%s] actor_driver: %s", seed.id, line)
                            else:
                                logger.warning("[%s] Actor driver log is empty", seed.id)
                    except Exception:
                        logger.exception("[%s] Error finalizing actor driver log", seed.id)

                # Rosbag cleanup catches exception paths that bypass Phase 14.
                if rosbag_proc is not None:
                    try:
                        rosbag_stop_fn(rosbag_proc, rosbag_log_fh)
                    except Exception:
                        logger.exception(
                            "[%s] Error stopping rosbag recorder in cleanup",
                            seed.id,
                        )

                # Read while Nav2's threads still run, so a run that ended in setup holds them too.
                try:
                    write_host_counters(
                        work_dir,
                        {
                            "dispatch": dispatch_read,
                            "drive_end": drive_end_read,
                            "cleanup": read_host(None if nav2_proc is None else nav2_proc.pid),
                        },
                    )
                except Exception:
                    logger.exception("[%s] Error writing the host counters", seed.id)

                if nav2_proc is not None:
                    try:
                        kill_nav2(nav2_proc)
                    except Exception:
                        logger.exception("[%s] Error killing Nav2", seed.id)

                # Torn down after Nav2 (launched before it): the costmaps
                # subscribe to the filter topics, so the subscriber side goes
                # first.
                for filter_kind, filter_procs in (
                    (CostmapFilterKind.KEEPOUT, keepout_procs),
                    (CostmapFilterKind.SPEED, speed_procs),
                ):
                    if filter_procs:
                        try:
                            kill_costmap_filter_servers(filter_procs)
                        except Exception:
                            logger.exception(
                                "[%s] Error killing %s filter servers", seed.id, filter_kind.value
                            )

                if rsp_proc is not None:
                    try:
                        kill_robot_state_publisher(rsp_proc)
                    except Exception:
                        logger.exception("[%s] Error killing robot_state_publisher", seed.id)

                if cpu_wait_reader is not None:
                    try:
                        cpu_wait = cpu_wait_reader.stop()
                        if result is not None and cpu_wait is not None:
                            _record_cpu_wait(
                                result,
                                cpu_wait,
                                alone=alone,
                                dispatch_read=dispatch_read,
                                drive_end_read=drive_end_read,
                            )
                    except Exception:
                        logger.exception("[%s] Error reading the run's waits for a CPU", seed.id)

                # Stamp the cleanup phase before the bundle serializes the
                # result: any later mutation would make the bundle's result.json
                # diverge from the in-memory result the run's report is written
                # from, breaking byte-identical regeneration.
                if result is not None:
                    result.phases_completed.append("cleanup")
                    result.duration_s = time.monotonic() - t_start

                if adapter is not None:
                    try:
                        adapter.close_run_logs()
                    except Exception:
                        logger.exception("[%s] Error closing the engine's run logs", seed.id)

                # Save the replay bundle before tearing down the adapter:
                # ``SimulationApp.close()`` hard-exits the process, so any
                # cleanup after ``adapter.__exit__()`` never runs.
                if replay_dir is not None:
                    bundle_result = result
                    if bundle_result is None:
                        bundle_engine = adapter.engine_name if adapter is not None else engine
                        bundle_result = ScenarioResult(
                            seed_id=seed.id,
                            status="error",
                            error_message="Scenario aborted before result construction",
                            error_kind="infrastructure",
                            phases_completed=budget.phases,
                            suite_started_at=suite_started_at,
                            engine=bundle_engine,  # type: ignore[arg-type]
                            robot_model=robot_model,
                            site_policy=site_policy,
                            robot_top_speed_mps=robot_top_speed_mps,
                            robot_top_speed_source=robot_top_speed_source,
                            unreachable_gates=list(seed_unreachable_gates),
                        )
                    try:
                        saved_bundle = save_replay_bundle(
                            seed=seed,
                            result=bundle_result,
                            output_dir=replay_dir,
                            seed_yaml_path=seed_yaml_source,
                            # The bundle's world.sdf slot only holds an SDF;
                            # a non-SDF world (Isaac's .usda) is not copied in.
                            sdf_path=(
                                world_path
                                if world_path is not None and world_path.suffix == ".sdf"
                                else None
                            ),
                            map_yaml_path=map_yaml_path,
                            work_dir=work_dir,
                        )
                    except Exception:
                        logger.exception("[%s] Failed to save replay bundle", seed.id)
                        record_bundle_not_saved(
                            work_dir, seed.id, Path(replay_dir) / "replays" / seed.id
                        )
                    bundle_not_saved = saved_bundle is None

                # An adapter the caller built is the caller's to close, after it
                # has read the result.
                if adapter is not None and adapter_factory is None:
                    try:
                        adapter.__exit__(None, None, None)
                    except Exception:
                        logger.exception("[%s] Error tearing down engine", seed.id)
                    engine_closed = True

                if world_path is not None and world_path.exists():
                    try:
                        world_path.unlink()
                        logger.debug("[%s] Removed temp world %s", seed.id, world_path)
                    except OSError:
                        logger.warning("[%s] Could not remove %s", seed.id, world_path)

                for grid_yaml in (map_yaml_path, keepout_mask_yaml, speed_mask_yaml):
                    if grid_yaml is None:
                        continue
                    for map_file in (grid_yaml, grid_yaml.with_suffix(".pgm")):
                        if map_file.exists():
                            try:
                                map_file.unlink()
                                logger.debug("[%s] Removed temp map file %s", seed.id, map_file)
                            except OSError:
                                logger.warning("[%s] Could not remove %s", seed.id, map_file)

                # Remove the actor driver's artifacts so a leftover from this
                # scenario cannot bleed into the next scenario's bundle when
                # work_dir is shared across a suite. A run whose bundle was not
                # saved keeps them with its other files.
                for actor_artifact in (
                    ()
                    if bundle_not_saved
                    else (work_dir / ACTOR_POSITIONS_NAME, work_dir / ACTOR_DRIVER_LOG_NAME)
                ):
                    if actor_artifact.exists():
                        try:
                            actor_artifact.unlink()
                            logger.debug(
                                "[%s] Removed temp actor artifact %s", seed.id, actor_artifact
                            )
                        except OSError:
                            logger.warning("[%s] Could not remove %s", seed.id, actor_artifact)

        finally:
            logger.info("[%s] Cleanup complete", seed.id)
            if saved_bundle is not None and engine_closed:
                copy_logs_after_engine_close(saved_bundle, work_dir)
            child_files.close()
            scenario_log.close()
            if bundle_not_saved:
                try:
                    kept = _set_aside_unsaved_run(work_dir, seed.id)
                    logger.warning(
                        "[%s] The replay bundle was not saved. This run's files are in %s.",
                        seed.id,
                        kept,
                    )
                except OSError:
                    logger.exception(
                        "[%s] The replay bundle was not saved. Could not move this run's "
                        "files out of %s",
                        seed.id,
                        work_dir,
                    )
            if owns_work_dir:
                remove_work_folder(work_dir, keep=False)


def _only_missing_verdict_gap(result: ScenarioResult) -> ContactGap | None:
    """Return the gap in the run's contact messages when the collision gate it skipped is the run's only gate without a verdict, else ``None``."""
    gap = None if result.metrics is None else result.metrics.contact_sensor_gap
    if gap is None or result.error_kind != "gates_inconclusive" or result.gate_evaluation is None:
        return None
    unmeasured = [verdict.gate_name for verdict in inconclusive_gates(result.gate_evaluation)]
    return gap if unmeasured == ["collisions"] else None


def _contact_gap_wait(
    result: ScenarioResult, dispatch_read: HostRead | None, drive_end_read: HostRead | None
) -> ContactGapWait | None:
    """Return the gap in a contact sensor's messages that makes a run count as short of CPU, or ``None``.

    The gap counts when it alone leaves the run without a verdict, every task
    of the run's container that could run waited for a CPU in
    :data:`~simsentry.cpu_wait.CONTACT_GAP_WAITING_SHARE` or more of the
    drive, and the container's own quota did not throttle it there. On a host
    that gives no such reading the run's error says so.

    Args:
        result: The run's result.
        dispatch_read: The host's counters when the goal was sent.
        drive_end_read: The host's counters when the drive ended.
    """
    gap = _only_missing_verdict_gap(result)
    if gap is None:
        return None
    share = all_waiting_share(dispatch_read, drive_end_read)
    throttled = throttled_between(dispatch_read, drive_end_read)
    if share is None or throttled is None:
        result.error_message = f"{result.error_message} {no_container_reading_text()}"
        return None
    if not contact_gap_counts(share, throttled):
        return None
    return ContactGapWait(
        bumper=gap.bumper,
        from_stamp_s=gap.from_stamp_s,
        to_stamp_s=gap.to_stamp_s,
        steps=gap.steps,
        kept_steps=gap.kept_steps,
        all_waiting_share=round(share, 4),
    )


def _record_cpu_wait(
    result: ScenarioResult,
    cpu_wait: CpuWaitRead,
    *,
    alone: bool,
    dispatch_read: HostRead | None = None,
    drive_end_read: HostRead | None = None,
) -> None:
    """Record *cpu_wait* on *result*, and end a run the host left short of CPU without a verdict.

    A run short of CPU keeps its verdict when no other run of the suite ran
    beside it, it ended with a verdict of its own, and its record shows the
    age of the localizer's ``map`` to ``odom`` transform under AMCL's
    ``transform_tolerance`` all through the drive. A timeout counts only when
    its sim-time budget ran out, and a failure only when the stack did not
    stall in its drive. An interrupted run keeps its result. A run under the
    count is short of CPU too when a gap in a contact sensor's messages is all that leaves it
    without a verdict and its container waited for its CPUs in the drive.

    Args:
        result: The run's result, with its silence checks read.
        cpu_wait: The run's reading.
        alone: Whether no other run of the suite ran beside this one.
        dispatch_read: The host's counters when the goal was sent.
        drive_end_read: The host's counters when the drive ended.
    """
    result.cpu_wait = cpu_wait
    if result.error_kind == "interrupted":
        return
    if not ran_short(cpu_wait):
        contact_gap = _contact_gap_wait(result, dispatch_read, drive_end_read)
        if contact_gap is None:
            return
        cpu_wait = cpu_wait.model_copy(update={"contact_gap": contact_gap})
        result.cpu_wait = cpu_wait
    map_odom_age = map_odom_age_text(result.stack_silences)
    if (
        alone
        and result.error_kind is None
        and result.nav_timeout_reason in (None, "sim_budget_spent")
        and result.stall_after_failure is None
        and map_odom_under_tolerance(result.stack_silences)
    ):
        logger.warning("[%s] %s", result.seed_id, kept_verdict_text(cpu_wait, map_odom_age))
        return
    own_error = result.error_message if result.status in ("error", "timeout") else None
    result.error_message = short_run_text(
        cpu_wait, own_error, map_odom_age=map_odom_age, own_end=_own_end_text(result)
    )
    logger.error("[%s] %s", result.seed_id, result.error_message)
    result.status = "error"
    result.error_kind = "infrastructure"
    result.nav_status = HOST_CPU_SHORT_STATUS
    result.goal_reached = False
    result.nav_timeout_reason = None
    result.gate_evaluation = None


_STALL_TEXT: dict[str, str] = {
    NAV2_HEARTBEAT_LOST_STATUS: "Nav2 lost a heartbeat",
    NAV2_SERVER_TIMEOUT_STATUS: "a Nav2 server missed its acknowledgment window",
    CMD_VEL_SILENT_STATUS: "Nav2's /cmd_vel fell silent",
    STACK_INPUT_SILENT_STATUS: "a stack input fell silent",
    MAP_ODOM_SILENT_STATUS: "the localizer's map to odom transform fell silent",
    OWNED_PROCESS_EXITED_STATUS: "a process the run owns exited",
}


def _own_end_text(result: ScenarioResult) -> str | None:
    """Return the sentence on a run's own end when a host short of CPU can have caused it.

    Args:
        result: The run's result before it ends as the host's error.

    Returns:
        The sentence on a stall in a drive whose gate the robot failed, or on a
        timeout the sim-time budget did not end, else ``None``.
    """
    if result.stall_after_failure is not None:
        return (
            f"The run itself failed a gate, and in the same drive "
            f"{_STALL_TEXT[result.stall_after_failure]} ({result.stall_after_failure})."
        )
    if result.nav_timeout_reason not in (None, "sim_budget_spent"):
        return f"The run itself timed out: {nav_timeout_message(result.nav_timeout_reason)}."
    return None


def _run_scenario_task(payload: dict, isolation: WorkerIsolation) -> ScenarioResult:
    """Worker entry point: run one seed under *isolation*.

    Module-level (and therefore picklable) so the spawn-based process
    pool can dispatch it. *payload* holds the :func:`run_scenario`
    keyword arguments for one seed; *isolation* is the worker's resource
    reservation, which pins its work dir and transport env.
    """
    return run_scenario(isolation=isolation, **payload)


def _bundle_result(bundle_dir: Path, suite_started_at: str | None) -> ScenarioResult | None:
    """Return *bundle_dir*'s result when this run wrote it, else ``None``.

    A bundle counts only when it holds this run's ``suite_started_at``, so one
    an earlier run left in the same folder is never read as this run's.
    Without a start timestamp no bundle counts.
    """
    if suite_started_at is None:
        return None
    try:
        result = ScenarioResult.model_validate_json(
            (bundle_dir / "result.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    return result if result.suite_started_at == suite_started_at else None


def _lost_worker_result(
    seed: ScenarioSeed,
    lost: object,
    output_dir: Path | None,
    bundle_label: str,
    seed_yaml_path: Path | None,
    *,
    engine: str,
    suite_started_at: str | None,
    project_config: "ProjectConfig | None",
    site_policy: SitePolicy | None,
    robot_top_speed_mps: float | None,
    robot_top_speed_source: str | None,
) -> ScenarioResult:
    """Return the result for a seed whose worker returned none, and save its bundle.

    A worker that finished the seed saved its bundle before the result was
    lost, so the result that bundle holds is the seed's verdict, and the
    bundle gets the worker's log. Otherwise the result is an error naming
    the worker and how it ended.

    Args:
        seed: The seed the worker held.
        lost: What the pool returned in the seed's slot.
        output_dir: The folder the seed's bundle is saved under, or ``None``
            when the run saves no bundles.
        bundle_label: How the error text names that bundle.
        seed_yaml_path: The seed's YAML file, copied into a new bundle.
        engine: Forwarded to the error result.
        suite_started_at: This run's start timestamp.
        project_config: Forwarded to the error result.
        site_policy: Forwarded to the error result.
        robot_top_speed_mps: Forwarded to the error result.
        robot_top_speed_source: Forwarded to the error result.
    """
    bundle_dir = Path(output_dir) / "replays" / seed.id if output_dir is not None else None
    if isinstance(lost, WorkerLostError) and lost.finished and bundle_dir is not None:
        saved = _bundle_result(bundle_dir, suite_started_at)
        if saved is not None:
            logger.warning("[%s] %s The verdict is read from its bundle.", seed.id, lost)
            _copy_worker_log(seed, lost.work_dir, bundle_dir)
            return saved
    bundle_note = ""
    if isinstance(lost, WorkerLostError):
        message = str(lost)
        if bundle_dir is not None and lost.work_dir is not None:
            bundle_note = (
                f" {bundle_label} contains the worker's log ({WORKER_LOG_NAME}) "
                "and the logs its processes left."
            )
    else:
        message = f"Worker did not return a result: {lost}"
    result = _seed_error_result(
        seed,
        message + bundle_note,
        error_kind="infrastructure",
        engine=engine,
        suite_started_at=suite_started_at,
        project_config=project_config,
        site_policy=site_policy,
        robot_top_speed_mps=robot_top_speed_mps,
        robot_top_speed_source=robot_top_speed_source,
    )
    if output_dir is not None and not _save_lost_worker_bundle(
        seed, result, Path(output_dir), seed_yaml_path, lost, suite_started_at
    ):
        result = result.model_copy(update={"error_message": message})
    return result


def _seed_error_result(
    seed: ScenarioSeed,
    message: str,
    *,
    error_kind: ErrorKind,
    engine: str,
    suite_started_at: str | None,
    project_config: "ProjectConfig | None",
    site_policy: SitePolicy | None,
    robot_top_speed_mps: float | None,
    robot_top_speed_source: str | None,
) -> ScenarioResult:
    """Build the error verdict for a seed whose run returned no result of its own."""
    return ScenarioResult(
        seed_id=seed.id,
        status="error",
        error_message=message,
        error_kind=error_kind,
        engine=engine,  # type: ignore[arg-type]
        suite_started_at=suite_started_at,
        robot_model=_resolve_robot_model(project_config),
        site_policy=site_policy,
        robot_top_speed_mps=robot_top_speed_mps,
        robot_top_speed_source=robot_top_speed_source,
        unreachable_gates=unreachable_gates(
            seed.gates, seed.layout.speed_zones, robot_top_speed_mps, site_policy
        ),
    )


def _save_lost_worker_bundle(
    seed: ScenarioSeed,
    result: ScenarioResult,
    output_dir: Path,
    seed_yaml_path: Path | None,
    lost: object,
    suite_started_at: str | None,
) -> bool:
    """Save the bundle of a seed whose worker returned no result.

    A bundle the worker saved in this run keeps its files, and only its
    result and metadata are replaced. Otherwise a stub is saved. When the
    pool knows which worker held the seed, the stub holds whatever that
    worker's processes left in its work folder. Either way the bundle gets
    that worker's log.

    Returns:
        Whether the seed has a bundle, ``False`` when the stub could not be saved.
    """
    work_dir = lost.work_dir if isinstance(lost, WorkerLostError) else None
    bundle_dir = output_dir / "replays" / seed.id
    if _bundle_result(bundle_dir, suite_started_at) is not None:
        try:
            _write_text_atomic(bundle_dir / "result.json", result.model_dump_json(indent=2))
            write_bundle_metadata(
                bundle_dir, seed, result, behavior_tree=read_bundle_behavior_tree(bundle_dir)
            )
        except OSError:
            logger.exception(
                "[%s] Could not write the lost worker's result into its bundle", seed.id
            )
    else:
        saved = save_replay_bundle(
            seed=seed,
            result=result,
            output_dir=output_dir,
            seed_yaml_path=seed_yaml_path,
            work_dir=work_dir,
        )
        if saved is None:
            return False
        bundle_dir = saved
    _copy_worker_log(seed, work_dir, bundle_dir)
    return True


def _copy_worker_log(seed: ScenarioSeed, work_dir: Path | None, bundle_dir: Path) -> None:
    """Copy the pool worker's log from *work_dir* into *bundle_dir*, when both exist.

    A failed copy leaves a record in *work_dir*, so the run keeps the folder.
    """
    if work_dir is None or not bundle_dir.is_dir():
        return
    worker_log = work_dir / WORKER_LOG_NAME
    try:
        if worker_log.is_file():
            shutil.copy2(worker_log, bundle_dir / WORKER_LOG_NAME)
    except OSError:
        logger.exception("[%s] Could not copy %s into the bundle", seed.id, worker_log)
        record_bundle_not_saved(work_dir, seed.id, bundle_dir)


def _pool_progress_timeout_s(seeds: list[ScenarioSeed], timeout_override_s: int | None) -> float:
    """Worker-pool stall watchdog budget (seconds between recorded results).

    The budget is one scenario's wall-clock setup budget, plus the stretched
    nav wall backstop (the sim-time deadline's hard outer bound), plus a
    60 s teardown allowance. A worker that exhausts both budgets still
    reports in time unless its cleanup escalates through every process
    group's kill ladder. The watchdog therefore caps a deadlock from a
    worker that died mid-``put()`` at about one worst-case scenario,
    instead of hanging until the CI job's own timeout.
    """
    per_task = max((timeout_override_s or seed.constraints.max_runtime_s) for seed in seeds)
    return per_task + _nav_wall_backstop_s(per_task) + 60.0


class _ShortRunReview:
    """What a suite does with each run the host left short of CPU.

    A run that ran short beside other runs runs again, and the suite goes on
    with one worker fewer than ran at once during it, unless it already runs
    fewer. A run that ran short with no other run beside it and has no verdict
    waits and runs once more after the suite's other runs. Once such a second
    run has no verdict either, no further run runs a second time, and each
    keeps its error.

    Args:
        cpu_wait: The suite's record, which gains each run that runs again.
        tasks: Each task's seed id and rep, the rep ``None`` on a suite
            without reps.
        on_retry: Called with the task's index, its result and its record
            each time a run is set to run again.
    """

    def __init__(
        self,
        cpu_wait: SuiteCpuWait,
        tasks: Sequence[tuple[str, int | None]],
        on_retry: Callable[[int, ScenarioResult, ShortRun], None] | None,
    ) -> None:
        self._cpu_wait = cpu_wait
        self._tasks = tasks
        self._on_retry = on_retry
        self._waiting: dict[int, ShortRun] = {}
        self._retried_alone: set[int] = set()

    def after_run(self, idx: int, value: object, max_concurrent_runs: int) -> int | None:
        """Return what follows a task's result.

        Args:
            idx: The task's index.
            value: The task's result.
            max_concurrent_runs: The most tasks that ran at once during it, itself
                included.

        Returns:
            ``None`` when the result stands, the worker count the suite goes
            on with when the task runs again at once, and
            :data:`~simsentry.worker_pool.RUN_LAST` when it waits to run once
            more after the other tasks.
        """
        if (
            not isinstance(value, ScenarioResult)
            or value.nav_status != HOST_CPU_SHORT_STATUS
            or value.cpu_wait is None
        ):
            return None
        cpu_wait = self._cpu_wait
        seed_id, rep = self._tasks[idx]
        waited = value.cpu_wait.busiest_window_seconds
        if max_concurrent_runs < 2:
            if idx in self._retried_alone:
                if not cpu_wait.retry_cpu_starved:
                    cpu_wait.retry_cpu_starved = True
                    logger.warning("%s", retry_cpu_starved_text())
                return None
            if cpu_wait.retry_cpu_starved:
                return None
            short = ShortRun(
                seed_id=seed_id,
                rep=rep,
                waited_seconds=waited,
                max_concurrent_runs=1,
                workers=cpu_wait.workers_ended or 1,
                contact_gap=value.cpu_wait.contact_gap,
            )
            self._waiting[idx] = short
            logger.warning("%s", retried_run_text(short))
            if self._on_retry is not None:
                self._on_retry(idx, value, short)
            return RUN_LAST
        short = ShortRun(
            seed_id=seed_id,
            rep=rep,
            waited_seconds=waited,
            max_concurrent_runs=max_concurrent_runs,
            workers=min(cpu_wait.workers_ended or max_concurrent_runs, max_concurrent_runs - 1),
            contact_gap=value.cpu_wait.contact_gap,
        )
        lowers = short.workers < (cpu_wait.workers_ended or max_concurrent_runs)
        cpu_wait.workers_ended = short.workers
        cpu_wait.retried_runs.append(short)
        logger.log(logging.WARNING if lowers else logging.INFO, "%s", retried_run_text(short))
        if self._on_retry is not None:
            self._on_retry(idx, value, short)
        return short.workers

    def runs_last(self, idx: int) -> bool:
        """Return whether a waiting task runs once more now that the other tasks are done."""
        short = self._waiting.pop(idx)
        if self._cpu_wait.retry_cpu_starved:
            return False
        self._retried_alone.add(idx)
        self._cpu_wait.retried_runs.append(short)
        return True


def _short_run_review(
    cpu_wait: SuiteCpuWait | None,
    tasks: Sequence[tuple[str, int | None]],
    on_retry: Callable[[int, ScenarioResult, ShortRun], None] | None,
) -> _ShortRunReview | None:
    """Return the suite's review callback for its runs short of CPU, or ``None`` when the suite reads no waits."""
    if cpu_wait is None or not cpu_wait.counter_live:
        return None
    return _ShortRunReview(cpu_wait, tasks, on_retry)


def _waiting_result(value: ScenarioResult, short: ShortRun) -> ScenarioResult:
    """Return *value* as the reports hold it until the run's next run ends."""
    if value.cpu_wait is None:
        return value
    text = short_run_text(
        value.cpu_wait, again=short, map_odom_age=map_odom_age_text(value.stack_silences)
    )
    return value.model_copy(update={"error_message": text})


def _run_suite_parallel(
    seeds: list[ScenarioSeed],
    parallel: int,
    *,
    base_domain_id: int,
    headless: bool,
    timeout_override_s: int | None,
    replay_dir: Path | None,
    seed_yaml_paths: dict[str, Path] | None,
    project_config: "ProjectConfig | None",
    suite_started_at: str | None,
    engine: str,
    on_result: Callable[[int, ScenarioResult], None] | None,
    site_policy: SitePolicy | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    keep_work_dir: bool = False,
    cpu_wait: SuiteCpuWait | None = None,
    on_cpu_wait: Callable[[SuiteCpuWait], None] | None = None,
    on_rerun: Callable[[int, ScenarioResult], None] | None = None,
) -> list[ScenarioResult]:
    """Execute *seeds* across a process pool, one isolated worker each."""
    yaml_paths = seed_yaml_paths or {}
    payloads = [
        {
            "seed": seed,
            "headless": headless,
            "timeout_override_s": timeout_override_s,
            "replay_dir": replay_dir,
            "seed_yaml_path": yaml_paths.get(seed.id),
            "project_config": project_config,
            "suite_started_at": suite_started_at,
            "engine": engine,
            "site_policy": site_policy,
            "robot_top_speed_mps": robot_top_speed_mps,
            "robot_top_speed_source": robot_top_speed_source,
        }
        for seed in seeds
    ]

    results: list[ScenarioResult] = [None] * len(seeds)  # type: ignore[list-item]

    def _collect(idx: int, value: object) -> None:
        if isinstance(value, ScenarioResult):
            result = value
        else:
            # run_scenario never raises (its catch-all returns an error
            # result), so a non-result only appears if the worker process
            # itself died or its result was lost. The reports are regenerated
            # from bundles, so the seed's verdict must reach one on disk.
            result = _lost_worker_result(
                seeds[idx],
                value,
                replay_dir,
                "The replay bundle",
                yaml_paths.get(seeds[idx].id),
                engine=engine,
                suite_started_at=suite_started_at,
                project_config=project_config,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
            )
        results[idx] = result
        if on_result is not None:
            on_result(idx, result)

    def _queued_again(idx: int, value: ScenarioResult, short: ShortRun) -> None:
        if on_cpu_wait is not None and cpu_wait is not None:
            on_cpu_wait(cpu_wait)
        if on_rerun is not None:
            on_rerun(idx, _waiting_result(value, short))

    logger.info(
        "Running %d %s across %d workers",
        len(seeds),
        "scenario" if len(seeds) == 1 else "scenarios",
        parallel,
    )
    _run_pool_in_work_folder(
        payloads,
        num_workers=parallel,
        base_domain_id=base_domain_id,
        keep_display=not headless,
        on_result=_collect,
        progress_timeout_s=_pool_progress_timeout_s(seeds, timeout_override_s),
        keep_work_dir=keep_work_dir,
        review=_short_run_review(cpu_wait, [(seed.id, None) for seed in seeds], _queued_again),
    )
    return results


def _concurrent_scenario_count(parallel: int, reps: int, seed_count: int, engine: str) -> int:
    """Return how many scenarios run at once, each on its own ROS domain.

    Args:
        parallel: The ``--parallel`` value.
        reps: The ``--reps`` value.
        seed_count: How many seeds the suite holds.
        engine: The engine the suite runs on.

    Returns:
        The Gazebo pool's worker count, the envs a packed Isaac boot holds,
        or 1 where scenarios run one at a time.
    """
    if engine == "isaac":
        return max(1, min(parallel, seed_count))
    if reps > 1:
        return max(1, min(parallel, seed_count * reps))
    if parallel > 1 and seed_count > 1:
        return min(parallel, seed_count)
    return 1


def _refused_suite_results(
    seeds: list[ScenarioSeed],
    message: str,
    *,
    engine: str,
    suite_started_at: str | None,
    project_config: "ProjectConfig | None",
    site_policy: SitePolicy | None,
    robot_top_speed_mps: float | None,
    robot_top_speed_source: str | None,
    replay_dir: Path | None,
    seed_yaml_paths: dict[str, Path] | None,
    on_result: Callable[[int, ScenarioResult], None] | None,
) -> list[ScenarioResult]:
    """Give every seed the ``config`` error that stopped the suite before any simulator started."""
    results = []
    for idx, seed in enumerate(seeds):
        result = _seed_error_result(
            seed,
            message,
            error_kind="config",
            engine=engine,
            suite_started_at=suite_started_at,
            project_config=project_config,
            site_policy=site_policy,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
        )
        if replay_dir is not None:
            save_replay_bundle(
                seed=seed,
                result=result,
                output_dir=replay_dir,
                seed_yaml_path=(seed_yaml_paths or {}).get(seed.id),
            )
        results.append(result)
        if on_result is not None:
            on_result(idx, result)
    return results


def _released_alone(review: _ShortRunReview, payloads: list[dict]) -> Callable[[int], bool]:
    """Return the pool's ``runs_last``, which answers as *review* does and marks each task it releases to run alone.

    Args:
        review: The suite's review callback for its runs short of CPU.
        payloads: The pool's tasks, which it queues again as they are.

    Returns:
        A callable that returns *review*'s answer for a held task's index.
    """

    def runs_last(idx: int) -> bool:
        if not review.runs_last(idx):
            return False
        # The pool queues a held task only once every other task is recorded or held.
        payloads[idx]["alone"] = True
        return True

    return runs_last


def _run_pool_in_work_folder(
    payloads: list[dict],
    *,
    num_workers: int,
    base_domain_id: int,
    keep_display: bool,
    on_result: Callable[[int, object], None],
    progress_timeout_s: float,
    keep_work_dir: bool,
    review: _ShortRunReview | None = None,
) -> None:
    """Run *payloads* through the worker pool in a work folder removed afterwards.

    The folder outlives the pool, because a worker that returned no result has
    its stub bundle saved from its folder after the pool's teardown.
    """
    # A worker logs only to its own files, so its Phase 8 warning never reaches the terminal.
    tf2_build = deadlocking_tf2_build()
    if tf2_build is not None:
        logger.warning("%s", tf2_build.warning())
    pool_dir = Path(tempfile.mkdtemp(prefix="simsentry_pool_"))
    try:
        run_pool(
            payloads,
            _run_scenario_task,
            num_workers=num_workers,
            base_dir=pool_dir,
            base_domain_id=base_domain_id,
            keep_display=keep_display,
            log_level=logging.getLogger().getEffectiveLevel(),
            on_result=on_result,
            progress_timeout_s=progress_timeout_s,
            review=review.after_run if review is not None else None,
            runs_last=_released_alone(review, payloads) if review is not None else None,
        )
    finally:
        remove_work_folder(pool_dir, keep=keep_work_dir)


def _run_suite_reps(
    seeds: list[ScenarioSeed],
    parallel: int,
    reps: int,
    *,
    base_domain_id: int,
    headless: bool,
    timeout_override_s: int | None,
    replay_dir: Path | None,
    seed_yaml_paths: dict[str, Path] | None,
    project_config: "ProjectConfig | None",
    suite_started_at: str | None,
    engine: str,
    on_result: Callable[[int, ScenarioResult], None] | None,
    site_policy: SitePolicy | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    keep_work_dir: bool = False,
    cpu_wait: SuiteCpuWait | None = None,
    on_cpu_wait: Callable[[SuiteCpuWait], None] | None = None,
) -> list[ScenarioResult]:
    """Run each seed *reps* times through the pool, reduce worst-of-N per seed.

    The work-list is *reps* × *seeds*; every rep is its own scenario run, from a
    fresh simulator and Nav2 bringup on the worker that takes it, saving to a
    per-rep staging bundle. As a seed's reps complete they reduce to one strict
    fail-if-any verdict whose bundle is promoted to the canonical replay dir
    with a determinism sidecar, and ``on_result`` fires once per seed aggregate
    so the incremental report refresh stays per-seed. ``parallel`` bounds the
    worker count, so ``--parallel P --reps R`` runs ``R × M`` tasks across P
    workers. On an interrupt every seed with a rep that ran is reduced and
    promoted too (:func:`reduce_interrupted_reps`), and then the interrupt is
    raised again.
    """
    # Imported here, not at module scope: simsentry.aggregation imports this
    # module, so a top-level import would be circular.
    from simsentry.aggregation import (
        aggregate_worst_of_n,
        compare_env_determinism,
    )

    yaml_paths = seed_yaml_paths or {}
    reps_root = Path(replay_dir) / _REPS_STAGING_DIR if replay_dir is not None else None

    payloads: list[dict] = []
    task_meta: list[tuple[int, int]] = []  # (seed_index, rep_index) per task
    for s_idx, seed in enumerate(seeds):
        for rep in range(reps):
            payloads.append(
                {
                    "seed": seed,
                    "headless": headless,
                    "timeout_override_s": timeout_override_s,
                    "replay_dir": (reps_root / f"rep_{rep}" if reps_root is not None else None),
                    "seed_yaml_path": yaml_paths.get(seed.id),
                    "project_config": project_config,
                    "suite_started_at": suite_started_at,
                    "engine": engine,
                    "site_policy": site_policy,
                    "robot_top_speed_mps": robot_top_speed_mps,
                    "robot_top_speed_source": robot_top_speed_source,
                }
            )
            task_meta.append((s_idx, rep))

    rep_results: list[list[ScenarioResult | None]] = [[None] * reps for _ in seeds]
    remaining = [reps for _ in seeds]
    aggregates: list[ScenarioResult] = [None] * len(seeds)  # type: ignore[list-item]

    def _collect(task_idx: int, value: object) -> None:
        s_idx, rep = task_meta[task_idx]
        seed = seeds[s_idx]
        if isinstance(value, ScenarioResult):
            result = value
        else:
            # run_scenario never raises (its catch-all returns an error
            # result), so a non-result only appears if the worker process
            # itself died or its result was lost. Record it as a rep so
            # worst-of-N sees the full N and never silently shrinks the
            # confidence set. Its bundle is staged like a rep's own, so the
            # aggregate promotes it when this rep is the one the verdict
            # comes from.
            result = _lost_worker_result(
                seed,
                value,
                reps_root / f"rep_{rep}" if reps_root is not None else None,
                f"The bundle in {_REPS_STAGING_DIR}/rep_{rep}/",
                yaml_paths.get(seed.id),
                engine=engine,
                suite_started_at=suite_started_at,
                project_config=project_config,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
            )
        rep_results[s_idx][rep] = result
        remaining[s_idx] -= 1
        if remaining[s_idx] > 0:
            return

        per_seed = [r for r in rep_results[s_idx] if r is not None]
        aggregate = aggregate_worst_of_n(
            per_seed,
            seed_id=seed.id,
            engine=engine,
            suite_started_at=suite_started_at,
        )
        determinism = compare_env_determinism(per_seed, seed_id=seed.id)
        if not determinism.unanimous:
            logger.warning(
                "[%s] worst-of-%d verdict drift across reps: %s",
                seed.id,
                reps,
                determinism.drift,
            )
        if reps_root is not None and replay_dir is not None:
            _promote_reps_aggregate_bundle(
                seed,
                aggregate,
                per_seed,
                determinism,
                Path(replay_dir),
                reps_root,
                yaml_paths.get(seed.id),
            )
        aggregates[s_idx] = aggregate
        if on_result is not None:
            on_result(s_idx, aggregate)

    logger.info(
        "Running %d %s × %d reps across %d %s",
        len(seeds),
        "scenario" if len(seeds) == 1 else "scenarios",
        reps,
        parallel,
        "worker" if parallel == 1 else "workers",
    )

    def _queued_again(idx: int, value: ScenarioResult, short: ShortRun) -> None:
        if on_cpu_wait is not None and cpu_wait is not None:
            on_cpu_wait(cpu_wait)

    try:
        _run_pool_in_work_folder(
            payloads,
            num_workers=parallel,
            base_domain_id=base_domain_id,
            keep_display=not headless,
            on_result=_collect,
            progress_timeout_s=_pool_progress_timeout_s(seeds, timeout_override_s),
            keep_work_dir=keep_work_dir,
            review=_short_run_review(
                cpu_wait, [(seeds[s_idx].id, rep) for s_idx, rep in task_meta], _queued_again
            ),
        )
    except KeyboardInterrupt as exc:
        for s_idx, seed in enumerate(seeds):
            if aggregates[s_idx] is not None:
                continue
            aggregate = reduce_interrupted_reps(
                seed,
                rep_results[s_idx],
                exc,
                replay_dir=replay_dir,
                seed_yaml_path=yaml_paths.get(seed.id),
                engine=engine,
                suite_started_at=suite_started_at,
                project_config=project_config,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
            )
            if aggregate is None:
                continue
            aggregates[s_idx] = aggregate
            if on_result is not None:
                on_result(s_idx, aggregate)
        raise
    return aggregates


def _write_text_atomic(path: Path, text: str) -> None:
    """Write *text* so a reader never observes a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _promote_reps_aggregate_bundle(
    seed: ScenarioSeed,
    aggregate: ScenarioResult,
    per_seed: list[ScenarioResult],
    determinism: "DeterminismReport",
    replay_dir: Path,
    reps_root: Path,
    seed_yaml_path: Path | None,
) -> None:
    """Promote the worst-of-N representative rep's bundle and write the sidecar.

    The aggregate takes its headline metrics and nav result from one concrete
    rep: the env that produced the violation (see
    :func:`representative_env_index`). That rep's staged bundle (its world,
    logs, and contact evidence) is copied to the canonical
    ``replays/<seed_id>/``, and its ``result.json`` and ``metadata.json`` are
    overwritten with the aggregate verdict. The bundle then replays the same
    run the report describes while reporting the worst-of-N outcome. The
    determinism sidecar records whether the reps agreed.
    """
    from simsentry.aggregation import representative_env_index

    rep_index = representative_env_index(per_seed)
    src = reps_root / f"rep_{rep_index}" / "replays" / seed.id
    dest = Path(replay_dir) / "replays" / seed.id
    try:
        if src.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
        else:
            # The representative rep saved no bundle (e.g. its worker died
            # before the save). Write a minimal aggregate bundle so the
            # verdict still ships one.
            save_replay_bundle(
                seed=seed,
                result=aggregate,
                output_dir=Path(replay_dir),
                seed_yaml_path=seed_yaml_path,
                work_dir=None,
            )
        # Overwrite the rep's result.json atomically with the aggregate, so a
        # reader (or a failed mid-write) never sees a verdict narrower than the
        # in-memory aggregate the CLI returns.
        _write_text_atomic(dest / "result.json", aggregate.model_dump_json(indent=2))
        write_bundle_metadata(dest, seed, aggregate, behavior_tree=read_bundle_behavior_tree(dest))
        (dest / _REPS_DETERMINISM_NAME).write_text(
            determinism.model_dump_json(indent=2), encoding="utf-8"
        )
    except Exception:
        logger.exception("[%s] Failed to save worst-of-N bundle", seed.id)
        # The persisted verdict must match the aggregate; re-save a clean
        # aggregate bundle so the on-disk result.json is never the narrower rep.
        try:
            save_replay_bundle(
                seed=seed,
                result=aggregate,
                output_dir=Path(replay_dir),
                seed_yaml_path=seed_yaml_path,
                work_dir=None,
            )
            (dest / _REPS_DETERMINISM_NAME).write_text(
                determinism.model_dump_json(indent=2), encoding="utf-8"
            )
        except Exception:
            logger.exception("[%s] Failed to save fallback worst-of-N bundle", seed.id)


def reduce_interrupted_reps(
    seed: ScenarioSeed,
    rep_results: Sequence[ScenarioResult | None],
    exc: KeyboardInterrupt,
    *,
    replay_dir: Path | None,
    seed_yaml_path: Path | None,
    engine: str,
    suite_started_at: str | None,
    project_config: "ProjectConfig | None",
    site_policy: SitePolicy | None,
    robot_top_speed_mps: float | None,
    robot_top_speed_source: str | None,
) -> ScenarioResult | None:
    """Reduce the reps of a seed an interrupt stopped, and promote its bundle.

    A rep with no result is read from the bundle it staged when this run saved
    one. A rep with neither counts as interrupted. So the verdict is never a
    worst-of-N over fewer reps than were asked for, and a finished rep that
    failed a gate still fails the seed.

    Args:
        seed: The seed the reps ran.
        rep_results: One entry per rep, ``None`` for a rep that returned no
            result.
        exc: The interrupt, which names the signal in the interrupted reps' text.
        replay_dir: The run's report folder, which holds the staged reps and
            the promoted bundle, or ``None`` when the run saves no bundles.
        seed_yaml_path: The seed's YAML file, copied into a new bundle.
        engine: Stamped on the aggregate.
        suite_started_at: This run's start timestamp.
        project_config: Forwarded to the interrupted reps' results.
        site_policy: Forwarded to the interrupted reps' results.
        robot_top_speed_mps: Forwarded to the interrupted reps' results.
        robot_top_speed_source: Forwarded to the interrupted reps' results.

    Returns:
        The aggregate, or ``None`` when no rep of *seed* ran.
    """
    # Imported here, not at module scope: simsentry.aggregation imports this
    # module, so a top-level import would be circular.
    from simsentry.aggregation import aggregate_worst_of_n, compare_env_determinism

    reps_root = Path(replay_dir) / _REPS_STAGING_DIR if replay_dir is not None else None
    ran = [
        result
        if result is not None or reps_root is None
        else _bundle_result(reps_root / f"rep_{rep}" / "replays" / seed.id, suite_started_at)
        for rep, result in enumerate(rep_results)
    ]
    if all(result is None for result in ran):
        return None
    interrupted = _seed_error_result(
        seed,
        interrupted_message(exc),
        error_kind="interrupted",
        engine=engine,
        suite_started_at=suite_started_at,
        project_config=project_config,
        site_policy=site_policy,
        robot_top_speed_mps=robot_top_speed_mps,
        robot_top_speed_source=robot_top_speed_source,
    )
    per_seed = [result if result is not None else interrupted for result in ran]
    aggregate = aggregate_worst_of_n(
        per_seed, seed_id=seed.id, engine=engine, suite_started_at=suite_started_at
    )
    if reps_root is not None and replay_dir is not None:
        _promote_reps_aggregate_bundle(
            seed,
            aggregate,
            per_seed,
            compare_env_determinism(per_seed, seed_id=seed.id),
            Path(replay_dir),
            reps_root,
            seed_yaml_path,
        )
    return aggregate


def run_suite(
    seeds: list[ScenarioSeed],
    headless: bool = True,
    parallel: int = 1,
    reps: int = 1,
    timeout_override_s: int | None = None,
    replay_dir: Path | None = None,
    seed_yaml_paths: dict[str, Path] | None = None,
    project_config: "ProjectConfig | None" = None,
    suite_started_at: str | None = None,
    engine: str = "gazebo",
    on_result: Callable[[int, ScenarioResult], None] | None = None,
    suite_names: list[str] | None = None,
    site_policy: SitePolicy | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    keep_work_dir: bool = False,
    on_cpu_sizing: Callable[[CpuSizing], None] | None = None,
    on_cpu_wait: Callable[[SuiteCpuWait], None] | None = None,
    on_rerun: Callable[[int, ScenarioResult], None] | None = None,
) -> list[ScenarioResult]:
    """Run a list of scenario seeds and collect results.

    ``parallel`` packs distinct seeds for concurrent execution: Gazebo across
    a process-per-worker pool (each worker on its own work dir, ROS domain,
    Gazebo master, and X display), Isaac across envs in one ``SimulationApp``.
    Every Isaac run goes through the simsentry-pro suite runner, which boots
    the engine in a child process, because ``SimulationApp``'s shutdown ends
    the process that booted it. Results are returned in *seeds* order either
    way.

    ``reps`` runs each seed that many times and reduces the runs to one strict
    fail-if-any (worst-of-N) verdict. It measures how much the stack under
    test varies, and it composes with ``parallel`` (``R × M`` tasks across
    the workers).

    A Gazebo run whose threads at a lower priority than the simulator waited too long for a CPU ends as a
    :data:`~simsentry.cpu_wait.HOST_CPU_SHORT_STATUS` error. When it ran beside
    other runs, it runs again and the suite goes on with fewer workers. With
    no other run beside it, it runs once more after the suite's other runs,
    until one such second run is short too.

    Args:
        seeds: Scenario seeds to execute.
        headless: Forwarded to :func:`run_scenario`.
        parallel: Number of distinct seeds to run concurrently: Gazebo
            worker processes, or Isaac envs per ``SimulationApp``.
        reps: Worst-of-N confidence reps: each scenario runs this many
            times and the suite gates on its worst result. ``1`` (the
            default) is one verdict per seed. On Gazebo each rep is its own
            scenario run through the worker pool; on Isaac each rep is its
            own engine boot.
        timeout_override_s: Optional global timeout override forwarded
            to each scenario.
        replay_dir: If set, save replay bundles alongside reports.
            Forwarded to :func:`run_scenario`. Also records the suite's
            real elapsed wall-clock to ``replays/suite_run.json`` so
            reporters can state the true span under concurrent execution.
        seed_yaml_paths: Mapping of ``seed.id`` → original YAML path
            on disk. Used to copy the seed file into replay bundles.
        project_config: Optional :class:`~simsentry.config.ProjectConfig`
            forwarded to each :func:`run_scenario` call.
        engine: Simulation engine backend forwarded to each
            :func:`run_scenario` call.
        on_result: Optional callback ``(index, result)`` invoked as each
            scenario completes (completion order under ``parallel > 1``),
            for incremental progress and report refresh.
        suite_names: Suite names the run was invoked with, recorded in
            the ``replays/suite_run.json`` sidecar for the markdown
            summary's metadata line.
        site_policy: The site policy forwarded to every scenario.
            ``None`` keeps each seed's own limits.
        robot_top_speed_mps: The robot's commanded top speed forwarded to
            every scenario, for its speed mask and to report the gates this
            robot is not expected to trip.
        robot_top_speed_source: Where the top speed came from, forwarded
            to every scenario.
        keep_work_dir: Keep the run's work folder. Without it the folder is
            removed when the run ends, unless a bundle could not be saved.
        on_cpu_sizing: Called once with the worker count a Gazebo suite with
            more than one scenario at once was sized to, before the first
            scenario starts.
        on_cpu_wait: Called with a Gazebo suite's record of its runs' waits
            for a CPU before the first scenario starts, and again each time a
            run is queued to run again.
        on_rerun: Called as ``(index, result)`` each time a scenario of a
            suite without reps is queued to run again, with the error that
            stands for it until its next run reports through *on_result*.

    Returns:
        A list of :class:`ScenarioResult` objects in the same order as
        *seeds*.

    Raises:
        ValueError: If ``headless=False`` combines with ``parallel > 1``:
            concurrent Gazebo workers cannot share one real X display, and
            Isaac seeds packed into one ``SimulationApp`` never open a window.
    """
    apply_blas_thread_env()

    if parallel > 1 and not headless and engine != "isaac":
        raise ValueError(
            f"parallel={parallel} with headless=False is not supported: "
            "concurrent Gazebo workers cannot share one real X display "
            "(each worker owns a private virtual display when headless). "
            "Run headless, or set parallel=1 to watch scenarios sequentially."
        )
    if parallel > 1 and not headless and engine == "isaac":
        raise ValueError(
            f"parallel={parallel} with headless=False is not supported on the "
            "Isaac engine: seeds packed into one SimulationApp never open a "
            "window. Run headless, or set parallel=1 to watch scenarios "
            "sequentially, one engine boot each."
        )
    # Every Isaac run goes through simsentry-pro, which boots the engine in a
    # child process. SimulationApp's shutdown ends the process that booted it,
    # so a run in this process would never reach the report.
    isaac_suite = _get_isaac_suite_runner() if engine == "isaac" else None
    suite_t0 = time.monotonic()
    cpu_sizing: CpuSizing | None = None
    cpu_wait: SuiteCpuWait | None = None
    try:
        try:
            asked = _concurrent_scenario_count(parallel, reps, len(seeds), engine)
            if engine != "isaac" and asked > 1:
                budget = read_cpu_budget()
                if budget is not None:
                    cpu_sizing = CpuSizing(
                        requested=asked, actual=size_workers(asked, budget), budget=budget
                    )
                    if cpu_sizing.actual < asked:
                        logger.warning("%s", lowered_workers_text(cpu_sizing))
                        parallel = cpu_sizing.actual
                    if on_cpu_sizing is not None:
                        on_cpu_sizing(cpu_sizing)
            domains = plan_ros_domains(
                _concurrent_scenario_count(parallel, reps, len(seeds), engine)
            )
            if engine != "isaac":
                pool_workers = domains.count if domains.count > 1 else None
                cpu_wait = SuiteCpuWait(
                    counter_live=wait_counter_live(),
                    workers_started=pool_workers,
                    workers_ended=pool_workers,
                )
                if not cpu_wait.counter_live:
                    logger.warning("%s", no_wait_counter_text())
                if on_cpu_wait is not None:
                    on_cpu_wait(cpu_wait)
            dds = apply_dds_profile_env(receive_buffer_bytes=_receive_buffer_bytes(engine))
            if dds.replaced_rmw:
                logger.warning("%s", replaced_rmw_text(dds.replaced_rmw))
            # A system ros2 dies importing the Isaac install's Python 3.11 before rcl loads.
            ros_cli_env = _get_isaac_ros_cli_env() if engine == "isaac" else None
            check_fast_dds_loads(
                ros_cli_env() if ros_cli_env is not None else {**os.environ, **NO_BYTECODE_ENV}
            )
            # Read after the check, so the space counts what a check killed on its timeout left.
            if engine != "isaac":
                check_shm_space(domains.count, read_shm_space())
        except (RosDomainError, DdsProfileError, ShmSpaceError) as exc:
            logger.error("%s", exc)
            return _refused_suite_results(
                seeds,
                str(exc),
                engine=engine,
                suite_started_at=suite_started_at,
                project_config=project_config,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
                replay_dir=replay_dir,
                seed_yaml_paths=seed_yaml_paths,
                on_result=on_result,
            )
        if domains.count > 1:
            logger.info(
                "%s on ROS domains %d to %d",
                "Packed environments" if engine == "isaac" else "Workers",
                domains.base,
                domains.highest,
            )
        else:
            logger.info("ROS domain %d", domains.base)
        if isaac_suite is not None:
            results = isaac_suite(
                seeds,
                n_envs=parallel,
                reps=reps,
                headless=headless,
                timeout_override_s=timeout_override_s,
                replay_dir=replay_dir,
                seed_yaml_paths=seed_yaml_paths,
                project_config=project_config,
                suite_started_at=suite_started_at,
                engine=engine,
                on_result=on_result,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
                keep_work_dir=keep_work_dir,
            )
        elif engine != "isaac" and reps > 1:
            # Worst-of-N on the Gazebo path: run each seed R times and gate on
            # the worst (composes with the pool).
            results = _run_suite_reps(
                seeds,
                parallel,
                reps,
                base_domain_id=domains.base,
                headless=headless,
                timeout_override_s=timeout_override_s,
                replay_dir=replay_dir,
                seed_yaml_paths=seed_yaml_paths,
                project_config=project_config,
                suite_started_at=suite_started_at,
                engine=engine,
                on_result=on_result,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
                keep_work_dir=keep_work_dir,
                cpu_wait=cpu_wait,
                on_cpu_wait=on_cpu_wait,
            )
        elif parallel > 1 and engine != "isaac" and len(seeds) > 1:
            results = _run_suite_parallel(
                seeds,
                parallel,
                base_domain_id=domains.base,
                headless=headless,
                timeout_override_s=timeout_override_s,
                replay_dir=replay_dir,
                seed_yaml_paths=seed_yaml_paths,
                project_config=project_config,
                suite_started_at=suite_started_at,
                engine=engine,
                on_result=on_result,
                site_policy=site_policy,
                robot_top_speed_mps=robot_top_speed_mps,
                robot_top_speed_source=robot_top_speed_source,
                keep_work_dir=keep_work_dir,
                cpu_wait=cpu_wait,
                on_cpu_wait=on_cpu_wait,
                on_rerun=on_rerun,
            )
        else:
            results = []
            # One private dir for the whole suite. Sequential seeds share a
            # work_dir by design (per-seed stale-file rotation handles reuse).
            run_work_dir = Path(tempfile.mkdtemp(prefix="simsentry_run_"))

            def _run(seed: ScenarioSeed) -> ScenarioResult:
                return run_scenario(
                    seed,
                    headless=headless,
                    timeout_override_s=timeout_override_s,
                    work_dir=run_work_dir,
                    replay_dir=replay_dir,
                    seed_yaml_path=(seed_yaml_paths or {}).get(seed.id),
                    project_config=project_config,
                    suite_started_at=suite_started_at,
                    engine=engine,
                    site_policy=site_policy,
                    robot_top_speed_mps=robot_top_speed_mps,
                    robot_top_speed_source=robot_top_speed_source,
                    alone=True,
                )

            def _waits(idx: int, value: ScenarioResult, short: ShortRun) -> None:
                if on_rerun is not None:
                    on_rerun(idx, _waiting_result(value, short))

            review = _short_run_review(cpu_wait, [(seed.id, None) for seed in seeds], _waits)
            waiting: list[int] = []
            try:
                for idx, seed in enumerate(seeds):
                    logger.info(
                        "=== Scenario %d/%d: %s ===",
                        idx + 1,
                        len(seeds),
                        seed.id,
                    )
                    result = _run(seed)
                    results.append(result)
                    if review is not None and review.after_run(idx, result, 1) == RUN_LAST:
                        waiting.append(idx)
                    elif on_result is not None:
                        on_result(idx, result)
                for idx in waiting:
                    if review is not None and review.runs_last(idx):
                        logger.info("=== Scenario %s, retry ===", seeds[idx].id)
                        results[idx] = _run(seeds[idx])
                        review.after_run(idx, results[idx], 1)
                    if on_result is not None:
                        on_result(idx, results[idx])
            finally:
                remove_work_folder(run_work_dir, keep=keep_work_dir)

        # Summary
        passed = sum(1 for r in results if r.status == "passed")
        failed = sum(1 for r in results if r.status == "failed")
        errors = sum(1 for r in results if r.status == "error")
        timeouts = sum(1 for r in results if r.status == "timeout")

        logger.info(
            "Suite complete: %d passed, %d failed, %d errors, %d timeouts (of %d)",
            passed,
            failed,
            errors,
            timeouts,
            len(results),
        )

        return results
    finally:
        # Written even on interruption so a partial run's reports still carry
        # the real span rather than a summed approximation.
        if replay_dir is not None:
            write_suite_run_sidecar(
                replay_dir,
                suite_started_at,
                time.monotonic() - suite_t0,
                suites=suite_names,
                cpu_sizing=cpu_sizing,
                cpu_wait=cpu_wait,
            )
