# SPDX-License-Identifier: MIT
"""Tests for simsentry.runner: all adapters are mocked (no real Gazebo/Nav2).

Covers:
- Successful scenario run through all phases.
- Gazebo launch failure → status="error", cleanup still runs.
- Nav2 navigation timeout → status="timeout".
- Robot spawn failure → status="error".
- robot_state_publisher launch failure → status="error".
- Nav2 launch failure → status="error".
- Suite runner collects results sequentially.
- Xvfb helper behavior.
- Wall-clock deadline enforcement across phases.
- Phase tracking accuracy (headless vs non-headless).
- The run waits for localization (Phase 9).
- MetricsCollector lifecycle (start before nav, stop after).
- Gate evaluation integration (evaluate_gates drives pass/fail).
- Gate failure → status="failed" even when goal is reached.
- Metrics collector start failure → status="error".
- Nav goal failure stops collector and preserves partial metrics.
- Orphan collector cleanup in Phase 18 finally block.
- Custom robot config: valid URDF passed to RSP and project_config to spawn.
- Custom robot config: URDF + SDF both forwarded.
- Custom robot config: missing urdf_path → early error.
- Custom robot config: URDF file not found on disk → early error.
- Built-in model in project_config → seed's model used unchanged.
- No project_config → seed's model used, project_config=None forwarded.
- Nav2 config: custom params and BT paths forwarded to launch_nav2.
- Nav2 config: missing params file → early error.
- Nav2 config: missing BT XML file → early error.
- Nav2 config: no project_config → params_file=None, bt_xml_file=None.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import ANY, DEFAULT, MagicMock, PropertyMock, patch

import pytest
import yaml

from simsentry.adapters import gazebo
from simsentry.adapters.clock import SecondClock, SecondClockError
from simsentry.adapters.drive_preflight import (
    START_POSE_READ_FAILED,
    DrivePreflightOutcome,
    DrivePreflightTimeout,
    DriveProbeReaderExited,
    DriveProbeRecord,
    HeldStop,
    StartOffset,
)
from simsentry.adapters.gazebo import GROUND_TRUTH_TOPIC, GZSERVER_LOG_NAME
from simsentry.adapters.gazebo_adapter import GazeboAdapter
from simsentry.adapters.isaac import EngineExit, RobotRefusedError
from simsentry.adapters.nav2 import (
    NAV2_CONTAINER_LOG_NAME,
    NAV2_PARAMS_NAME,
    NAV_GOAL_CLIENT_EXITED_STATUS,
    NAV_GOAL_CLIENT_LOG_NAME,
    NAV_GOAL_REJECTED_STATUS,
    CostmapFilterActivationTimeoutError,
    CostmapFilterKind,
    GoalTolerance,
    LocalizationWait,
    Nav2BringupAbortedError,
    find_goal_start,
)
from simsentry.adapters.physics_thread import PhysicsThreadPriority
from simsentry.adapters.process_group import install_interrupt_handlers
from simsentry.collision_mesh import (
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    UrlReferenceError,
)
from simsentry.config import NavigationConfig, ProjectConfig
from simsentry.config import RobotConfig as ConfigRobotConfig
from simsentry.dds_profile import (
    DDS_PROFILE_ENV,
    FAST_DDS_RMW,
    ISAAC_RECEIVE_BUFFER_BYTES,
    RMW_ASSERT_ENV,
    RMW_ENV,
    DdsProfileError,
    profile_path,
    replaced_rmw_text,
)
from simsentry.doctor import DiffDriveFacts
from simsentry.eval.actors import ACTOR_POSITIONS_NAME
from simsentry.cpu_wait import (
    HOST_CPU_SHORT_STATUS,
    ContactGapWait,
    CpuWaitRead,
    ShortRun,
    SuiteCpuWait,
)
from simsentry.host_counters import HostRead
from simsentry.eval.gates import (
    GateResults,
    GateStatus,
    GateVerdict,
    SitePolicy,
    evaluate_gates,
)
from simsentry.eval.localization import PAIRING_LIMIT_S, AmclPose
from simsentry.adapters.sim_wait import (
    SIMULATOR_STOPPED_STATUS,
    TOPIC_READERS_SILENT_STATUS,
    SimulatorStoppedError,
    TopicReadersSilentError,
    SimWaitRecord,
)
from simsentry.eval.metrics import (
    ActorContact,
    ContactGap,
    FirstSamplesWait,
    MetricsCollector,
    MetricsSnapshot,
    RosbagMetrics,
    SourceCoverage,
    StreamArrival,
    coverage_from_stamps,
)
from simsentry.eval.nav2_log import HeartbeatLoss
from simsentry.eval.stack_inputs import STACK_INPUT_SILENT_STATUS, StackInputLimits
from simsentry.eval.stack_silence import (
    CMD_VEL_SILENT_STATUS,
    MAP_ODOM_SILENT_STATUS,
    StackFrames,
    StackSilenceRead,
    StackTopicRecord,
)
from simsentry.eval.world_clearance import WorldClearance
from simsentry.isolation import (
    BLAS_THREADS_ENV,
    PRIVATE_DISPLAY_ENV,
    SHM_BYTES_PER_WORKER,
    CpuBudget,
    CpuSizing,
    ShmSpace,
    compute_worker_isolation,
)
from simsentry.owned_processes import (
    OWNED_PROCESS_EXITED_STATUS,
    OwnedExit,
    OwnedProcess,
    OwnedProcessWatch,
)
from simsentry.robot_outline import LowScan, ScanOffset
from simsentry.reports.junit import generate_junit_xml
from simsentry.reports.replay import load_suite_cpu_sizing, load_suite_cpu_wait
from simsentry.robot_profile import (
    BUILTIN_ROBOT_PROFILES,
    CollisionConfig,
    GazeboAssetConfig,
    RobotProfile,
)
from simsentry.ros_install import TF2_DEADLOCK_FIX, Tf2Build
from simsentry.runner import (
    _ACTOR_RECORD_AGE_LIMIT_S,
    _ActorRecordWatch,
    _record_world_clearance,
    _CLOCK_STALL_WINDOW_S,
    _HANDSHAKE_WINDOW_S,
    ACTOR_DRIVER_EXITED_STATUS,
    ACTOR_DRIVER_READY_NAME,
    ACTOR_DRIVER_STOP_S,
    ACTOR_RECORD_GAP_LIMIT_S,
    ACTOR_RECORD_STALLED_STATUS,
    ActorRecordStall,
    ENGINE_EXITED_STATUS,
    GATE_STREAM_NOT_STARTED_STATUS,
    GOAL_ARRIVAL_ALLOWANCE_M,
    GOAL_UNVERIFIED_STATUS,
    NAV2_EXITED_STATUS,
    NAV2_HEARTBEAT_LOST_STATUS,
    NAV2_SERVER_TIMEOUT_STATUS,
    SECOND_CLOCK_STATUS,
    TF2_DEADLOCK_STATUS,
    DriveOutcome,
    GoalCrossCheck,
    ResultInstant,
    ScenarioResult,
    SetupBudget,
    _copy_worker_log,
    _lost_worker_result,
    _make_handshake_lost_check,
    _make_nav_budget_check,
    _nav2_config_error,
    _nav_wall_backstop_s,
    _pro_license_refusal,
    _resolve_robot_profile_for_run,
    _run_scenario_task,
    _save_lost_worker_bundle,
    _set_aside_unsaved_run,
    _wait_for_actor_driver,
    cross_check_goal,
    gate_streams_not_started_text,
    stream_wait_control,
    judge_drive,
    measure_end_belief,
    nav2_launch_failure,
    model_download_text,
    nav_result_instant,
    run_scenario,
    scenario_map_yaml_path,
    run_suite,
    _record_cpu_wait,
    _released_alone,
    _short_run_review,
)
from simsentry.scenario_log import RUN_LOG_NAME
from simsentry.scenarios.loader import (
    ActorTrigger,
    Constraints,
    DynamicActor,
    ForbiddenZone,
    GateConfig,
    GateMaxInt,
    GateMaxNumber,
    GateMinNumber,
    LayoutConfig,
    Pose,
    RobotConfig,
    ScenarioSeed,
    SpeedZone,
)
from simsentry.work_folder import (
    CHILD_FILES_PREFIX,
    NO_BYTECODE_ENV,
    UNSAVED_RUNS_DIR,
    BundleNotSaved,
    bundle_not_saved_name,
)
from simsentry.worker_pool import RUN_LAST, WORKER_LOG_NAME, WorkerLostError
from simsentry.worlds.map_generator import MapResult


@pytest.fixture()
def sample_seed() -> ScenarioSeed:
    """Return a minimal ScenarioSeed for testing."""
    return ScenarioSeed(
        id="wh_nav_bas_001",
        pack="warehouse_nav_v1",
        seed=42,
        layout=LayoutConfig(
            archetype="tight_aisle",
            aisle_width_m=1.7,
            shelf_height_m=2.0,
            num_aisles=4,
            surface="dry_concrete",
        ),
        actors_robot=RobotConfig(
            start=Pose(x=-2.0, y=-2.1, yaw=0.0),
            goal=Pose(x=3.2, y=1.0, yaw=1.57),
        ),
        actors_dynamic=[],
        sensors=None,
        constraints=Constraints(max_runtime_s=60),
        gates=GateConfig(goal_reached=True),
        tags=["unit-test"],
    )


@pytest.fixture()
def zone_seed(sample_seed: ScenarioSeed) -> ScenarioSeed:
    """A seed with a forbidden zone and the matching zone gate."""
    return sample_seed.model_copy(
        update={
            "id": "wh_nav_zone_test",
            "layout": sample_seed.layout.model_copy(
                update={
                    "forbidden_zones": [ForbiddenZone(x_min=-1.0, x_max=1.0, y_min=-0.5, y_max=0.5)]
                }
            ),
            "gates": GateConfig(goal_reached=True, forbidden_zone_entry=GateMaxInt(max=0)),
        }
    )


@pytest.fixture()
def speed_zone_seed(sample_seed: ScenarioSeed) -> ScenarioSeed:
    """A seed with a speed zone and the matching zone gate."""
    return sample_seed.model_copy(
        update={
            "id": "wh_nav_speed_test",
            "layout": sample_seed.layout.model_copy(
                update={
                    "speed_zones": [
                        SpeedZone(
                            x_min=-1.0,
                            x_max=1.0,
                            y_min=-0.5,
                            y_max=0.5,
                            zone_class="pedestrian_crossing",
                            max_speed_mps=0.3,
                        )
                    ]
                }
            ),
            "gates": GateConfig(
                goal_reached=True,
                max_speed_mps=GateMaxNumber(max=1.2),
                speed_zone_violation=GateMaxInt(max=0),
            ),
        }
    )


@pytest.fixture()
def _mock_map_result(tmp_path: Path) -> MapResult:
    """Create a fake MapResult with actual files on disk."""
    pgm = tmp_path / "map.pgm"
    pgm.write_bytes(b"P5\n2 2\n255\n\xfe\xfe\xfe\xfe")
    yaml = tmp_path / "map.yaml"
    yaml.write_text("image: map.pgm\nresolution: 0.05\norigin: [0, 0, 0]\n")
    return MapResult(
        yaml_path=yaml,
        pgm_path=pgm,
        width_px=2,
        height_px=2,
        resolution=0.05,
        origin_x=0.0,
        origin_y=0.0,
    )


# The pose the patched Gazebo adapter reports after a drive probe.
_READ_POSE = (1.5, -2.0, 0.1)


@pytest.fixture()
def _mock_all_adapters(_mock_map_result: MapResult):
    """Patch every external adapter so no real processes are spawned.

    Yields a dict of the mock objects keyed by short name for tests
    that need to inspect or reconfigure them.

    By default, generate_map produces a MapResult and
    wait_for_localization succeeds.
    """
    gz_proc = MagicMock(spec=subprocess.Popen)
    gz_proc.pid = 9999
    gz_proc.poll.return_value = None
    rsp_proc = MagicMock(spec=subprocess.Popen)
    rsp_proc.pid = 7777
    rsp_proc.poll.return_value = None
    nav2_proc = MagicMock(spec=subprocess.Popen)
    nav2_proc.pid = 8888
    nav2_proc.poll.return_value = None

    # Default MetricsSnapshot returned by the mock collector. The
    # ``engine`` field is overwritten per call in ``_make_collector``
    # below: the collector stamps the snapshot from
    # ``adapter.engine_name``, not the runner, so the test fake mirrors
    # that contract.
    # The goal cross-check reads the last sample of the run's world-frame
    # track, so the fake collector ends the robot on ``sample_seed``'s goal.
    mock_snapshot = MetricsSnapshot(
        collision_count=0,
        min_clearance_m=1.0,
        max_speed_mps=0.5,
        sample_count=10,
        duration_s=12.0,
        speed_track=[(0.0, -2.0, -2.1, 0.0, 0.0), (12.0, 3.2, 1.0, 1.57, 0.0)],
    )
    mock_collector = MagicMock(spec=MetricsCollector)
    mock_collector.stop.return_value = mock_snapshot
    mock_collector.wait_for_first_samples.return_value = _first_samples([])
    mock_collector.stack_recorder_missing.return_value = []
    mock_collector.stack_input_arrivals.return_value = {}
    mock_collector.stack_topic_record.return_value = (None, None)

    def _make_collector(*args, **kwargs) -> MagicMock:
        adapter = kwargs.get("adapter")
        if adapter is None and args:
            adapter = args[0]
        if adapter is not None:
            mock_snapshot.engine = adapter.engine_name
        return mock_collector

    # Default GateResults: all gates pass.
    mock_gate_results = GateResults(
        verdicts=[
            GateVerdict(
                gate_name="goal_reached",
                status=GateStatus.PASSED,
                expected="true",
                actual="true",
                message="PASS: goal_reached=True",
            ),
        ],
        all_passed=True,
        evaluated=1,
        passed=1,
        failed=0,
        skipped=0,
        summary="All 1 gate(s) passed",
    )

    with contextlib.ExitStack() as stack:
        m_params = stack.enter_context(patch("simsentry.runner.params_from_seed"))
        m_gen = stack.enter_context(patch("simsentry.adapters.gazebo_adapter.generate_sdf_file"))
        m_gen_map = stack.enter_context(
            patch("simsentry.runner.generate_map", return_value=_mock_map_result)
        )
        m_xvfb = stack.enter_context(
            patch("simsentry.adapters.gazebo_adapter._ensure_xvfb", return_value=None)
        )
        m_gz = stack.enter_context(
            patch("simsentry.adapters.gazebo_adapter.launch_gazebo_headless", return_value=gz_proc)
        )
        stack.enter_context(patch("simsentry.adapters.gazebo_adapter.add_properties_plugin"))
        # The built-in robots' SDFs are not on disk here. Their diff drive
        # publishes the world pose, which a plugin block with no source states.
        stack.enter_context(
            patch(
                "simsentry.adapters.gazebo_adapter.parse_sdf_diff_drive",
                return_value=DiffDriveFacts(),
            )
        )
        m_spawn = stack.enter_context(
            patch("simsentry.adapters.gazebo_adapter.spawn_from_seed", return_value=True)
        )
        m_rsp = stack.enter_context(
            patch("simsentry.runner.launch_robot_state_publisher", return_value=rsp_proc)
        )
        m_nav2 = stack.enter_context(patch("simsentry.runner.launch_nav2", return_value=nav2_proc))
        # Default: no profile overlay merge. TB3 built-ins have a
        # Pro-shipped Nav2 overlay when simsentry-pro is on the path, and
        # merging it against nav2_bringup defaults needs a real ROS
        # install. Tests that care can patch this again.
        m_profile_overlay = stack.enter_context(
            patch("simsentry.runner._build_profile_overlay_params")
        )
        m_profile_overlay.side_effect = lambda overlay, out: overlay if overlay else out
        m_wait_loc = stack.enter_context(
            patch(
                "simsentry.runner.wait_for_localization",
                return_value=LocalizationWait(confirmed=True, timeout_s=30.0),
            )
        )
        # Only reached on custom-robot configs, but the probe spawns real
        # ros2 subprocesses, so it must never leak through the fixture.
        m_drive_preflight = stack.enter_context(
            patch(
                "simsentry.runner.probe_drive",
                return_value=DrivePreflightOutcome(ok=True, message="forward +0.020 m"),
            )
        )
        m_goal = stack.enter_context(patch("simsentry.runner.send_nav_goal"))
        m_read_amcl = stack.enter_context(
            patch("simsentry.runner.read_amcl_pose", return_value=None)
        )
        # A ``gz model`` call is a transport client that can crash gzserver, so
        # one must never leak out of the fixture.
        m_sample_pose = stack.enter_context(
            patch(
                "simsentry.adapters.gazebo.sample_model_pose_via_gz_cli",
                side_effect=AssertionError("no run path samples gz model"),
            )
        )
        # A probed run reads the robot's pose with a ros2 echo before Nav2 launches.
        m_read_pose = stack.enter_context(
            patch.object(GazeboAdapter, "read_robot_pose", return_value=_READ_POSE)
        )
        # No real /clock subscriber; sim_elapsed_s and rebase default to
        # None so the deadline predicate exercises its wall-clock fallback
        # unless a test reconfigures the instance.
        m_clock_cls = stack.enter_context(patch("simsentry.runner.SimClockMonitor"))
        mock_clock_monitor = m_clock_cls.return_value
        mock_clock_monitor.sim_elapsed_s.return_value = None
        mock_clock_monitor.rebase.return_value = None
        mock_clock_monitor.origin_s.return_value = None
        mock_clock_monitor.stalled.return_value = False
        mock_clock_monitor.second_clock.return_value = None
        mock_clock_monitor.subscriber = None
        mock_clock_monitor.wall_sim_pairs = []
        m_limits = stack.enter_context(
            patch(
                "simsentry.runner.read_stack_input_limits",
                return_value=StackInputLimits(scan_s=1.0, odom_s=1.0),
            )
        )
        stack.enter_context(
            patch(
                "simsentry.runner.read_stack_frames",
                return_value=StackFrames(
                    global_frame="map",
                    odom_frame="odom",
                    transform_tolerance_s=1.0,
                    broadcasts=True,
                ),
            )
        )
        m_read_host = stack.enter_context(patch("simsentry.runner.read_host", return_value=None))
        m_write_host = stack.enter_context(patch("simsentry.runner.write_host_counters"))
        m_collector_cls = stack.enter_context(
            patch("simsentry.runner.MetricsCollector", side_effect=_make_collector)
        )
        m_eval_gates = stack.enter_context(
            patch("simsentry.runner.evaluate_gates", return_value=mock_gate_results)
        )
        m_fmt_gates = stack.enter_context(
            patch("simsentry.runner.format_gate_table", return_value="<gate table>")
        )
        m_kill_gz = stack.enter_context(patch("simsentry.adapters.gazebo_adapter.kill_gazebo"))
        m_kill_rsp = stack.enter_context(patch("simsentry.runner.kill_robot_state_publisher"))
        m_kill_nav2 = stack.enter_context(patch("simsentry.runner.kill_nav2"))
        m_kill_xvfb = stack.enter_context(patch("simsentry.adapters.gazebo_adapter._kill_xvfb"))
        # The actor-driver teardown killpgs its group; a mock pid must
        # never reach a real os.killpg.
        m_term_group = stack.enter_context(patch("simsentry.runner.terminate_process_group"))
        m_release_leader = stack.enter_context(
            patch("simsentry.runner.release_exited_session_leader")
        )
        # Costmap filters: only reached on zone seeds, but the servers are
        # real subprocess launches, so they must never leak through the
        # fixture. The injected-params paths mirror the real contract
        # (return their output_path); the launcher hands back a different
        # process list per filter kind.
        keepout_procs = [MagicMock(spec=subprocess.Popen), MagicMock(spec=subprocess.Popen)]
        keepout_procs[0].pid = 5555
        keepout_procs[1].pid = 5556
        speed_procs = [MagicMock(spec=subprocess.Popen), MagicMock(spec=subprocess.Popen)]
        speed_procs[0].pid = 5557
        speed_procs[1].pid = 5558
        for proc in (*keepout_procs, *speed_procs):
            proc.poll.return_value = None
        filter_procs_by_kind = {
            CostmapFilterKind.KEEPOUT: keepout_procs,
            CostmapFilterKind.SPEED: speed_procs,
        }
        m_keepout_mask = stack.enter_context(
            patch("simsentry.costmap_filters.generate_keepout_mask", return_value=_mock_map_result)
        )
        m_speed_mask = stack.enter_context(
            patch("simsentry.costmap_filters.generate_speed_mask", return_value=_mock_map_result)
        )
        m_filter_configured = stack.enter_context(
            patch("simsentry.costmap_filters.configured_costmap_filter", return_value=None)
        )
        m_keepout_inject = stack.enter_context(
            patch(
                "simsentry.costmap_filters.inject_keepout_filter_params",
                side_effect=lambda base, out: out,
            )
        )
        m_speed_inject = stack.enter_context(
            patch(
                "simsentry.costmap_filters.inject_speed_filter_params",
                side_effect=lambda base, out: out,
            )
        )
        m_filter_launch = stack.enter_context(
            patch(
                "simsentry.runner.launch_costmap_filter_servers",
                side_effect=lambda kind, **_kwargs: filter_procs_by_kind[kind],
            )
        )
        m_kill_filters = stack.enter_context(patch("simsentry.runner.kill_costmap_filter_servers"))
        # Default: the Pro rosbag extensions are not installed. Tests that
        # exercise the rosbag phases or the analyzer patch these.
        m_rosbag = stack.enter_context(
            patch("simsentry.runner._get_rosbag_recorder", return_value=None)
        )
        m_rosbag_subscribed = stack.enter_context(
            patch("simsentry.runner._get_rosbag_subscription_check", return_value=None)
        )
        m_rosbag_analyzer = stack.enter_context(
            patch("simsentry.runner._get_rosbag_analyzer", return_value=None)
        )
        # Default: navigation succeeds.
        m_goal.return_value = {
            "status": "succeeded",
            "duration_s": 12.5,
            "raw_output": "Goal finished with status: SUCCEEDED",
        }

        yield {
            "params_from_seed": m_params,
            "generate_sdf_file": m_gen,
            "generate_map": m_gen_map,
            "ensure_xvfb": m_xvfb,
            "launch_gazebo_headless": m_gz,
            "spawn_from_seed": m_spawn,
            "launch_robot_state_publisher": m_rsp,
            "launch_nav2": m_nav2,
            "_build_profile_overlay_params": m_profile_overlay,
            "wait_for_localization": m_wait_loc,
            "probe_drive": m_drive_preflight,
            "send_nav_goal": m_goal,
            "read_amcl_pose": m_read_amcl,
            "sample_model_pose": m_sample_pose,
            "read_robot_pose": m_read_pose,
            "SimClockMonitor": m_clock_cls,
            "mock_clock_monitor": mock_clock_monitor,
            "read_stack_input_limits": m_limits,
            "read_host": m_read_host,
            "write_host_counters": m_write_host,
            "MetricsCollector": m_collector_cls,
            "mock_collector": mock_collector,
            "mock_snapshot": mock_snapshot,
            "evaluate_gates": m_eval_gates,
            "format_gate_table": m_fmt_gates,
            "mock_gate_results": mock_gate_results,
            "generate_keepout_mask": m_keepout_mask,
            "generate_speed_mask": m_speed_mask,
            "configured_costmap_filter": m_filter_configured,
            "inject_keepout_filter_params": m_keepout_inject,
            "inject_speed_filter_params": m_speed_inject,
            "launch_costmap_filter_servers": m_filter_launch,
            "kill_costmap_filter_servers": m_kill_filters,
            "keepout_procs": keepout_procs,
            "speed_procs": speed_procs,
            "kill_gazebo": m_kill_gz,
            "kill_robot_state_publisher": m_kill_rsp,
            "kill_nav2": m_kill_nav2,
            "kill_xvfb": m_kill_xvfb,
            "terminate_process_group": m_term_group,
            "release_exited_session_leader": m_release_leader,
            "_get_rosbag_recorder": m_rosbag,
            "_get_rosbag_subscription_check": m_rosbag_subscribed,
            "_get_rosbag_analyzer": m_rosbag_analyzer,
            "gz_proc": gz_proc,
            "rsp_proc": rsp_proc,
            "nav2_proc": nav2_proc,
            "mock_map_result": _mock_map_result,
        }


class TestScenarioResult:
    """Basic validation of the result Pydantic model."""

    def test_defaults(self) -> None:
        result = ScenarioResult(seed_id="s1", status="passed")
        assert result.goal_reached is False
        assert result.duration_s == 0.0
        assert result.nav_duration_s is None
        assert result.nav_status is None
        assert result.error_message is None
        assert result.phases_completed == []
        assert result.gate_evaluation is None
        assert result.metrics is None
        assert result.engine == "gazebo"
        assert result.scan_source is None
        assert result.scan_band is None

    def test_full_construction(self) -> None:
        gate_eval = GateResults(
            verdicts=[],
            all_passed=True,
            evaluated=1,
            passed=1,
            failed=0,
            skipped=0,
            summary="All 1 gate(s) passed",
        )
        snapshot = MetricsSnapshot(
            collision_count=0,
            min_clearance_m=0.5,
            max_speed_mps=0.8,
            sample_count=20,
            duration_s=10.0,
            engine="isaac",
        )
        result = ScenarioResult(
            seed_id="s1",
            status="error",
            goal_reached=False,
            duration_s=5.3,
            nav_duration_s=None,
            nav_status=None,
            error_message="boom",
            error_kind="infrastructure",
            phases_completed=["load_seed", "generate_world"],
            gate_evaluation=gate_eval,
            metrics=snapshot,
            engine="isaac",
        )
        assert result.status == "error"
        assert result.error_message == "boom"
        assert result.gate_evaluation is gate_eval
        assert result.metrics is snapshot
        assert result.engine == "isaac"
        assert result.metrics.engine == "isaac"

    @pytest.mark.parametrize(
        ("status", "error_kind"),
        [
            ("error", None),
            ("error", "setup_timeout"),
            ("timeout", "infrastructure"),
            ("failed", "infrastructure"),
            ("passed", "gates_inconclusive"),
        ],
    )
    def test_an_error_kind_must_fit_the_status(self, status: str, error_kind: str | None) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="does not fit"):
            ScenarioResult(seed_id="s1", status=status, error_kind=error_kind)

    @pytest.mark.parametrize(
        ("status", "error_kind"),
        [("error", "config"), ("timeout", "setup_timeout"), ("timeout", None), ("failed", None)],
    )
    def test_an_error_kind_that_fits_the_status_is_kept(
        self, status: str, error_kind: str | None
    ) -> None:
        result = ScenarioResult(seed_id="s1", status=status, error_kind=error_kind)
        assert ScenarioResult.model_validate_json(result.model_dump_json()) == result

    def test_rejects_unknown_key(self) -> None:
        from pydantic import ValidationError

        result = ScenarioResult(seed_id="s1", status="passed")
        with pytest.raises(ValidationError):
            ScenarioResult.model_validate({**result.model_dump(), "bogus": 1})

    def test_engine_round_trip(self) -> None:
        """``engine`` survives JSON serialization in both literal values."""
        for engine in ("gazebo", "isaac"):
            result = ScenarioResult(seed_id="s1", status="passed", engine=engine)
            restored = ScenarioResult(**result.model_dump())
            assert restored.engine == engine

    def test_invalid_engine_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ScenarioResult(seed_id="s1", status="passed", engine="bogus")  # type: ignore[arg-type]


# Full phase list for a headless successful run.
_ALL_PHASES = [
    "load_seed",
    "generate_world",
    "generate_map",
    "launch_engine",
    "spawn_robot",
    "robot_state_publisher",
    "launch_nav2",
    "wait_localization",
    "start_metrics",
    "wait_gate_streams",
    "send_nav_goal",
    "stop_metrics",
    "wait_result",
    "evaluate_gates",
    "collect_result",
    "cleanup",
]


class TestKeepoutFilterWiring:
    """Zone seeds feed their forbidden zones to Nav2 via the keepout filter."""

    def test_zone_seed_launches_servers_and_injects_params(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "work"
        result = run_scenario(zone_seed, work_dir=work_dir)

        assert result.status == "passed"
        assert "keepout_filter_servers" in result.phases_completed
        assert [(z.kind.value, z.published, z.reason) for z in result.zone_filters] == [
            ("keepout", True, None)
        ]

        m_mask = _mock_all_adapters["generate_keepout_mask"]
        m_mask.assert_called_once()
        assert m_mask.call_args.args[1] == zone_seed.layout.forbidden_zones

        m_inject = _mock_all_adapters["inject_keepout_filter_params"]
        m_inject.assert_called_once()
        injected_out = m_inject.call_args.args[1]
        assert injected_out == work_dir / "nav2_params_keepout.yaml"

        m_launch = _mock_all_adapters["launch_costmap_filter_servers"]
        m_launch.assert_called_once()
        assert m_launch.call_args.kwargs["kind"] == CostmapFilterKind.KEEPOUT
        assert (
            m_launch.call_args.kwargs["mask_yaml"]
            == _mock_all_adapters["generate_keepout_mask"].return_value.yaml_path
        )

        # Nav2 receives the injected params file, not the pre-injection one.
        _, nav2_kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert nav2_kwargs["params_file"] == injected_out

        # Cleanup tears the server groups down.
        _mock_all_adapters["kill_costmap_filter_servers"].assert_called_once_with(
            _mock_all_adapters["keepout_procs"]
        )

    def test_config_opt_out_skips_mask_and_servers(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        config = ProjectConfig(navigation=NavigationConfig(keepout_filter=False))
        result = run_scenario(zone_seed, work_dir=tmp_path / "work", project_config=config)

        assert result.status == "passed"
        assert "keepout_filter_servers" not in result.phases_completed
        _mock_all_adapters["generate_keepout_mask"].assert_not_called()
        _mock_all_adapters["inject_keepout_filter_params"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()
        assert [(z.kind.value, z.published) for z in result.zone_filters] == [("keepout", False)]
        assert result.zone_filters[0].reason == "navigation.keepout_filter is false"

    def test_zone_free_seed_skips_keepout(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert result.status == "passed"
        assert "keepout_filter_servers" not in result.phases_completed
        assert result.zone_filters == []
        _mock_all_adapters["generate_keepout_mask"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()

    def test_user_configured_keepout_skips_injection_and_servers(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A user params file that already configures a keepout filter is left alone.

        The user owns the mask and the servers in that case.
        """
        _mock_all_adapters["configured_costmap_filter"].return_value = "global_costmap.my_keepout"

        result = run_scenario(zone_seed, work_dir=tmp_path / "work")

        assert result.status == "passed"
        assert "keepout_filter_servers" not in result.phases_completed
        # The mask is still rendered (Phase 4) but nothing is injected or
        # launched on top of the user's own configuration.
        _mock_all_adapters["generate_keepout_mask"].assert_called_once()
        _mock_all_adapters["inject_keepout_filter_params"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()
        assert [(z.kind.value, z.published) for z in result.zone_filters] == [("keepout", False)]
        assert "global_costmap.my_keepout" in result.zone_filters[0].reason

    def test_server_launch_failure_is_a_named_scenario_error(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A zone seed whose filter fails to come up must error, never run
        with the zones silently invisible to the planner."""
        _mock_all_adapters["launch_costmap_filter_servers"].side_effect = RuntimeError(
            "servers did not reach 'active'"
        )

        result = run_scenario(zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert "keepout_filter_activation_failed" in result.error_message
        assert "the run was not started" in result.error_message
        assert result.zone_filters == []
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_mask_generation_failure_is_a_named_scenario_error(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["generate_keepout_mask"].side_effect = ValueError("bad zone")

        result = run_scenario(zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert "Keepout mask generation failed" in result.error_message

    def test_params_injection_failure_is_a_named_scenario_error(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """An unparsable params file must error by the filter's name."""
        _mock_all_adapters["inject_keepout_filter_params"].side_effect = ValueError(
            "could not parse the Nav2 params"
        )

        result = run_scenario(zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert "keepout_filter_activation_failed" in result.error_message
        assert "the run was not started" in result.error_message
        _mock_all_adapters["launch_nav2"].assert_not_called()


class TestSpeedFilterWiring:
    """Speed-zone seeds feed their zone limits to Nav2 via the speed costmap filter."""

    def test_speed_zone_seed_launches_servers_and_injects_params(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "work"
        result = run_scenario(speed_zone_seed, work_dir=work_dir)

        assert result.status == "passed"
        phases = result.phases_completed
        assert "speed_filter_servers" in phases
        assert "keepout_filter_servers" not in phases
        assert phases.index("speed_filter_servers") < phases.index("launch_nav2")

        m_mask = _mock_all_adapters["generate_speed_mask"]
        m_mask.assert_called_once()
        assert m_mask.call_args.args[1] == speed_zone_seed.layout.speed_zones
        assert m_mask.call_args.args[2] == [pytest.approx(0.3)]
        assert m_mask.call_args.kwargs["name_prefix"] == speed_zone_seed.id

        m_inject = _mock_all_adapters["inject_speed_filter_params"]
        m_inject.assert_called_once()
        injected_out = m_inject.call_args.args[1]
        assert injected_out == work_dir / "nav2_params_speed.yaml"

        m_launch = _mock_all_adapters["launch_costmap_filter_servers"]
        m_launch.assert_called_once()
        assert m_launch.call_args.kwargs["kind"] == CostmapFilterKind.SPEED
        assert m_launch.call_args.kwargs["mask_yaml"] == m_mask.return_value.yaml_path

        # Nav2 receives the injected params file, not the pre-injection one.
        _, nav2_kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert nav2_kwargs["params_file"] == injected_out

        _mock_all_adapters["kill_costmap_filter_servers"].assert_called_once_with(
            _mock_all_adapters["speed_procs"]
        )

    def test_site_policy_limits_reach_the_mask(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The mask uses the limit that applies, the same number the gate checks."""
        policy = SitePolicy(
            speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.15}
        )
        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work", site_policy=policy)

        assert result.status == "passed"
        m_mask = _mock_all_adapters["generate_speed_mask"]
        assert m_mask.call_args.args[2] == [pytest.approx(0.15)]

    def test_run_ceiling_below_the_zone_limit_reaches_the_mask(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        policy = SitePolicy(speed_limit_mps=0.2)
        run_scenario(speed_zone_seed, work_dir=tmp_path / "work", site_policy=policy)

        m_mask = _mock_all_adapters["generate_speed_mask"]
        assert m_mask.call_args.args[2] == [pytest.approx(0.2)]

    def test_config_opt_out_skips_mask_and_servers(
        self,
        speed_zone_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = ProjectConfig(navigation=NavigationConfig(speed_filter=False))
        with caplog.at_level(logging.INFO, logger="simsentry.costmap_filters"):
            result = run_scenario(
                speed_zone_seed, work_dir=tmp_path / "work", project_config=config
            )

        assert result.status == "passed"
        assert "speed_filter_servers" not in result.phases_completed
        _mock_all_adapters["generate_speed_mask"].assert_not_called()
        _mock_all_adapters["inject_speed_filter_params"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()
        opt_out_lines = [
            r.message
            for r in caplog.records
            if "Speed filter disabled via navigation.speed_filter" in r.message
        ]
        assert len(opt_out_lines) == 1
        assert [(z.kind.value, z.published) for z in result.zone_filters] == [("speed", False)]
        assert result.zone_filters[0].reason == "navigation.speed_filter is false"

    @staticmethod
    def _gate_kwargs(mocks: dict) -> tuple:
        kwargs = mocks["evaluate_gates"].call_args.kwargs
        return (
            kwargs["robot_top_speed_mps"],
            kwargs["robot_top_speed_source"],
            kwargs["speed_mask_served"],
        )

    def test_the_top_speed_decides_the_drawn_zones_and_reaches_the_gates(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(
            speed_zone_seed,
            work_dir=tmp_path / "work",
            robot_top_speed_mps=0.26,
            robot_top_speed_source="config",
        )

        assert _mock_all_adapters["generate_speed_mask"].call_args.kwargs["drawn"] == [False]
        assert "speed_filter_servers" in result.phases_completed
        assert self._gate_kwargs(_mock_all_adapters) == (0.26, "config", True)
        assert result.robot_top_speed_source == "config"

    def test_a_faster_robot_gets_the_zone_drawn(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        run_scenario(
            speed_zone_seed,
            work_dir=tmp_path / "work",
            robot_top_speed_mps=0.5,
            robot_top_speed_source="nav2_params",
        )

        assert _mock_all_adapters["generate_speed_mask"].call_args.kwargs["drawn"] == [True]
        assert self._gate_kwargs(_mock_all_adapters) == (0.5, "nav2_params", True)

    def test_an_unknown_top_speed_draws_the_zone(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert _mock_all_adapters["generate_speed_mask"].call_args.kwargs["drawn"] == [True]
        assert self._gate_kwargs(_mock_all_adapters) == (None, None, True)

    def test_the_opt_out_tells_the_gates_no_mask_was_served(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        config = ProjectConfig(navigation=NavigationConfig(speed_filter=False))
        run_scenario(
            speed_zone_seed,
            work_dir=tmp_path / "work",
            project_config=config,
            robot_top_speed_mps=0.26,
            robot_top_speed_source="config",
        )

        assert self._gate_kwargs(_mock_all_adapters) == (0.26, "config", False)

    def test_a_user_speed_filter_tells_the_gates_no_mask_was_served(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["configured_costmap_filter"].return_value = "global_costmap.my_limits"

        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert [(z.kind.value, z.published) for z in result.zone_filters] == [("speed", False)]
        assert self._gate_kwargs(_mock_all_adapters) == (None, None, False)

    def test_zone_free_seed_skips_speed_filter(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert result.status == "passed"
        assert "speed_filter_servers" not in result.phases_completed
        _mock_all_adapters["generate_speed_mask"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()

    def test_user_configured_speed_filter_skips_injection_and_servers(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A user params file that already configures a speed filter is left alone.

        The user owns the mask, the servers and the limit topic in that case.
        """
        _mock_all_adapters["configured_costmap_filter"].return_value = "global_costmap.my_limits"

        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert result.status == "passed"
        assert "speed_filter_servers" not in result.phases_completed
        _mock_all_adapters["generate_speed_mask"].assert_called_once()
        _mock_all_adapters["inject_speed_filter_params"].assert_not_called()
        _mock_all_adapters["launch_costmap_filter_servers"].assert_not_called()
        assert [(z.kind.value, z.published) for z in result.zone_filters] == [("speed", False)]
        assert "global_costmap.my_limits" in result.zone_filters[0].reason

    def test_server_launch_failure_is_a_named_scenario_error(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A zone seed whose filter fails to start must error with a named message.

        It must never run with the robot limited only by its stock cap while a
        site limit applies.
        """
        _mock_all_adapters["launch_costmap_filter_servers"].side_effect = RuntimeError(
            "Speed filter servers did not reach 'active'"
        )

        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert result.error_message.startswith("speed_filter_activation_failed: ")
        assert "did not reach 'active'" in result.error_message
        assert result.zone_filters == []
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_mask_generation_failure_is_a_named_scenario_error(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["generate_speed_mask"].side_effect = ValueError("bad zone")

        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert "Speed mask generation failed" in result.error_message
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_params_injection_failure_is_a_named_scenario_error(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """An unparsable params file must error by the filter's name."""
        _mock_all_adapters["inject_speed_filter_params"].side_effect = ValueError(
            "could not parse the Nav2 params"
        )

        result = run_scenario(speed_zone_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert result.error_message.startswith("speed_filter_activation_failed: ")
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_seed_with_both_zone_kinds_chains_params_and_runs_both_filters(
        self, speed_zone_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        both = speed_zone_seed.model_copy(
            update={
                "layout": speed_zone_seed.layout.model_copy(
                    update={
                        "forbidden_zones": [
                            ForbiddenZone(x_min=2.0, x_max=3.0, y_min=-0.5, y_max=0.5)
                        ]
                    }
                ),
                "gates": GateConfig(
                    goal_reached=True,
                    forbidden_zone_entry=GateMaxInt(max=0),
                    speed_zone_violation=GateMaxInt(max=0),
                ),
            }
        )
        work_dir = tmp_path / "work"
        result = run_scenario(both, work_dir=work_dir)

        assert result.status == "passed"
        phases = result.phases_completed
        assert (
            phases.index("keepout_filter_servers")
            < phases.index("speed_filter_servers")
            < phases.index("launch_nav2")
        )
        keepout_out = _mock_all_adapters["inject_keepout_filter_params"].call_args.args[1]
        speed_in, speed_out = _mock_all_adapters["inject_speed_filter_params"].call_args.args
        assert speed_in == keepout_out
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["params_file"] == speed_out
        kinds = [
            c.kwargs["kind"]
            for c in _mock_all_adapters["launch_costmap_filter_servers"].call_args_list
        ]
        assert kinds == [CostmapFilterKind.KEEPOUT, CostmapFilterKind.SPEED]
        killed = [
            c.args[0] for c in _mock_all_adapters["kill_costmap_filter_servers"].call_args_list
        ]
        assert killed == [_mock_all_adapters["keepout_procs"], _mock_all_adapters["speed_procs"]]


class TestRobotModelProvenance:
    """The result records the robot under test for replay provenance."""

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_result_records_config_robot_model(self, sample_seed: ScenarioSeed) -> None:
        config = ProjectConfig(
            robot=ConfigRobotConfig(model="turtlebot3_burger"),
        )
        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )
        assert result.status == "passed"
        assert result.robot_model == "turtlebot3_burger"

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_result_records_default_robot_without_config(self, sample_seed: ScenarioSeed) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.robot_model == "turtlebot3_waffle"

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_error_result_still_records_robot_model(self, sample_seed: ScenarioSeed) -> None:
        """Even an early-error result records the robot model, so an error
        bundle replays on the robot the failed run resolved."""
        config = ProjectConfig(robot=ConfigRobotConfig(model="custom"))
        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )
        assert result.status == "error"
        assert result.robot_model == "custom"
        assert result.robot_outline is None


class TestRunScenarioSucceeds:
    """Navigation succeeds → status='passed', all phases complete."""

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_all_phases_completed(self, sample_seed: ScenarioSeed) -> None:
        result = run_scenario(sample_seed, headless=True, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.nav_duration_s == 12.5
        assert result.error_message is None
        assert result.duration_s > 0.0
        assert result.engine == "gazebo"
        assert result.scan_source == "laser_scan"
        assert result.physics_thread == PhysicsThreadPriority(outcome="no_thread")
        assert result.robot_outline is not None
        assert result.metrics is not None
        assert result.metrics.engine == "gazebo"

        assert result.phases_completed == _ALL_PHASES

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_the_result_says_what_priority_the_physics_thread_got(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        picked = PhysicsThreadPriority(
            outcome="picked",
            thread_id=145,
            paused_sleeps_per_s=994.0,
            next_sleeps_per_s=88.0,
            paused_cpu_share=0.028,
            running_cpu_share=0.25,
        )
        lowered = picked.model_copy(update={"outcome": "lowered", "nice": 10})
        monkeypatch.setattr(
            "simsentry.adapters.gazebo_adapter.start_paused_world", lambda proc, log_path: picked
        )
        monkeypatch.setattr(
            "simsentry.adapters.gazebo_adapter.lower_physics_thread", lambda pid, pick: lowered
        )

        result = run_scenario(sample_seed, headless=True, work_dir=Path("/tmp/ss_test"))

        assert result.physics_thread == lowered
        assert ScenarioResult.model_validate_json(result.model_dump_json()) == result

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_bundle_result_json_matches_returned_result(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """The bundle's result.json and the returned result serialize identically.

        The run writes its report from the in-memory result and ``simsentry
        report`` writes from the bundle. Regeneration is byte-identical only
        if nothing changes the result after the bundle is saved.
        """
        result = run_scenario(
            sample_seed,
            work_dir=tmp_path / "work",
            replay_dir=tmp_path / "out",
        )

        bundle_json = (tmp_path / "out" / "replays" / sample_seed.id / "result.json").read_text(
            encoding="utf-8"
        )
        assert json.loads(bundle_json) == json.loads(result.model_dump_json())
        assert result.phases_completed[-1] == "cleanup"

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_the_run_writes_and_bundles_its_own_log(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        root = logging.getLogger()
        level_before = root.level
        handlers_before = list(root.handlers)

        run_scenario(sample_seed, work_dir=tmp_path / "work", replay_dir=tmp_path / "out")

        run_log = (tmp_path / "work" / RUN_LOG_NAME).read_text(encoding="utf-8")
        assert f"simsentry.runner INFO  [{sample_seed.id}] Phase 1: Validating seed" in run_log
        assert f"[{sample_seed.id}] Cleanup complete" in run_log
        bundled = (tmp_path / "out" / "replays" / sample_seed.id / RUN_LOG_NAME).read_text(
            encoding="utf-8"
        )
        assert f"[{sample_seed.id}] Phase 17: Evaluating pass/fail gates" in bundled
        assert root.level == level_before
        assert root.handlers == handlers_before

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_second_scenario_in_one_work_dir_starts_a_fresh_log(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        (tmp_path / RUN_LOG_NAME).write_text("prior seed's lines\n", encoding="utf-8")

        run_scenario(sample_seed, work_dir=tmp_path)

        assert "prior seed's lines" not in (tmp_path / RUN_LOG_NAME).read_text(encoding="utf-8")

    @pytest.mark.usefixtures("_mock_all_adapters")
    @pytest.mark.parametrize(
        "log_name",
        ["nav2_container.log", "gzserver.log", "robot_state_publisher.log", "rosbag.log"],
    )
    def test_rotates_stale_process_log_at_start(
        self, sample_seed: ScenarioSeed, tmp_path: Path, log_name: str
    ) -> None:
        """A leftover process log from a prior seed in a shared work_dir is
        removed at scenario start so it cannot leak into this seed's bundle."""
        stale = tmp_path / log_name
        stale.write_text("prior seed's output\n", encoding="utf-8")

        run_scenario(sample_seed, work_dir=tmp_path)

        assert not stale.exists()

    @pytest.mark.usefixtures("_mock_all_adapters")
    @pytest.mark.parametrize("log_name", ["contacts.log", "odom.log", "scan.log", "clock.log"])
    def test_rotates_stale_stream_log_at_start(
        self, sample_seed: ScenarioSeed, tmp_path: Path, log_name: str
    ) -> None:
        """A leftover topic stream from a prior seed in a shared work_dir is
        removed at scenario start so it cannot leak into this seed's bundle."""
        stale = tmp_path / log_name
        stale.write_text("prior seed's stream\n", encoding="utf-8")

        run_scenario(sample_seed, work_dir=tmp_path)

        assert not stale.exists()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_rotates_stale_nav2_params_at_start(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A prior seed's launched Nav2 params in a shared work_dir are removed
        at scenario start so they cannot be bundled as this seed's."""
        stale = tmp_path / "nav2_params.yaml"
        stale.write_text("controller_server:\n", encoding="utf-8")

        run_scenario(sample_seed, work_dir=tmp_path)

        assert not stale.exists()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_seed_that_ends_in_phase_1_bundles_nothing_of_the_prior_seed(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A shared work_dir's leftovers are gone before the first exit that saves a bundle."""
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / GZSERVER_LOG_NAME).write_text("prior seed's output\n", encoding="utf-8")
        (work_dir / "odom.log").write_text("prior seed's stream\n", encoding="utf-8")
        (work_dir / "nav2_params.yaml").write_text("controller_server:\n", encoding="utf-8")
        (work_dir / "rosbag").mkdir()
        (work_dir / "rosbag" / "metadata.yaml").write_text("rosbag2_bagfile_information:\n")

        def no_profile(*args: object, **kwargs: object) -> None:
            raise ValueError("robot.urdf_path does not exist")

        monkeypatch.setattr("simsentry.runner._resolve_robot_profile_for_run", no_profile)

        result = run_scenario(sample_seed, work_dir=work_dir, replay_dir=tmp_path / "out")

        assert result.error_kind == "config"
        bundle = tmp_path / "out" / "replays" / sample_seed.id
        assert sorted(p.name for p in bundle.iterdir()) == [
            "metadata.json",
            "result.json",
            RUN_LOG_NAME,
        ]
        assert not (work_dir / "rosbag").exists()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_seed_id_propagated(self, sample_seed: ScenarioSeed) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.seed_id == "wh_nav_bas_001"

    def test_no_initial_pose_is_published_in_map_mode(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """AMCL holds the seed start pose from its parameters, so nothing is sent."""
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert not [p for p in result.phases_completed if "initial_pose" in p]

    def test_wait_for_localization_called_in_map_mode(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Phase 9 waits for AMCL localization."""
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _mock_all_adapters["wait_for_localization"].assert_called_once()
        assert result.localization_wait == LocalizationWait(confirmed=True, timeout_s=30.0)

    def test_unconfirmed_localization_reaches_the_result(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """A goal sent without a confirmed localization is on the record, not the console."""
        _mock_all_adapters["wait_for_localization"].return_value = LocalizationWait(
            confirmed=False, timeout_s=30.0
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.localization_wait.confirmed is False
        assert "wait_localization" in result.phases_completed
        _mock_all_adapters["send_nav_goal"].assert_called_once()

    def test_nav2_receives_the_sim_time_at_its_launch(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The clock monitor's latest sample is the sim time passed to the Nav2 launch."""
        _mock_all_adapters["SimClockMonitor"].return_value.latest_s.return_value = 61.25
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["launch_sim_time_s"] == 61.25

    def test_nav2_receives_map_yaml(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """launch_nav2 receives the map_yaml path."""
        # Force the resolved profile to expose no nav2 overlay so the
        # forwarded params_file reflects "user did not set one and the
        # profile has no recommended tune".
        with patch("simsentry.runner.resolve_robot_profile") as mock_resolve:
            from simsentry.robot_profile import (
                BUILTIN_ROBOT_PROFILES,
                RobotProfile,
            )

            tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
            mock_resolve.return_value = RobotProfile(
                **{**tb3.model_dump(), "nav2_params_overlay": None}
            )
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["map_yaml"] is not None
        # No project_config, no profile overlay → nav2 config paths default to None.
        assert kwargs["params_file"] is None
        assert kwargs["user_params_file"] is False
        assert kwargs["bt_xml_file"] is None

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_gate_evaluation_and_metrics_attached(self, sample_seed: ScenarioSeed) -> None:
        """Successful run attaches gate evaluation and metrics to the result."""
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.gate_evaluation is not None
        assert result.gate_evaluation.all_passed is True
        assert result.metrics is not None

    def test_metrics_collector_lifecycle(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """MetricsCollector.start() is called before nav, stop() after."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        mock_collector = _mock_all_adapters["mock_collector"]
        mock_collector.start.assert_called_once()
        mock_collector.stop.assert_called_once()

    def test_the_contact_recorder_starts_before_nav2(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Nav2's processes joining can hold a new reader's first message past the start."""
        order: list[str] = []
        nav2 = _mock_all_adapters["launch_nav2"]
        launched = nav2.return_value
        nav2.side_effect = lambda *args, **kwargs: order.append("nav2") or launched
        mock_collector = _mock_all_adapters["mock_collector"]
        mock_collector.start_contact_recording.side_effect = lambda: order.append("contacts")
        mock_collector.start.side_effect = lambda *_args: order.append("collector")

        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert order == ["contacts", "nav2", "collector"]

    def test_a_nav2_launch_failure_stops_the_contact_recorder(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("nav2 did not start")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        mock_collector = _mock_all_adapters["mock_collector"]
        mock_collector.start_contact_recording.assert_called_once()
        mock_collector.start.assert_not_called()
        mock_collector.stop.assert_called_once()

    def test_metrics_collector_receives_adapter(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The runner passes the resolved engine adapter to MetricsCollector.

        The engine stamp and the ground-truth speed track then come from
        one place.
        """
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert "adapter" in kwargs
        assert kwargs["adapter"].engine_name == "gazebo"

    def test_collector_receives_the_work_dir_for_its_streams(
        self, sample_seed: ScenarioSeed, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        """The recorded odom and scan streams land beside the run's other logs."""
        run_scenario(sample_seed, work_dir=tmp_path)
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["work_dir"] == tmp_path

    def test_the_clearance_reading_places_the_robots_outline_on_its_track(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The outline reaches the world clearance reading, and no scan is referenced to it."""
        reading = WorldClearance(
            min_clearance_m=0.42,
            stamp_s=12.0,
            body="rack_0",
            source="stream",
            samples=[(12.0, 0.42)],
        )
        with patch("simsentry.runner.measure_world_clearance", return_value=reading) as m_measure:
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        outline = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline
        assert m_measure.call_args.args[2] == outline.footprint
        assert "outline" not in _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert result.metrics.min_clearance_m == 0.42
        assert result.metrics.clearance_body == "rack_0"
        assert result.metrics.clearance_samples == [(12.0, 0.42)]

    def test_collector_streams_the_adapters_low_scan(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        with _a_low_scan():
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        low_scan = _mock_all_adapters["MetricsCollector"].call_args.kwargs["low_scan"]
        assert low_scan is not None and low_scan.topic == "/scan_low"

    def test_collector_receives_the_seeds_moving_actors(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["moving_actors"] == {}

    def test_a_builtin_robot_run_starts_no_gz_model_client(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Each ``gz model`` call is a transport client that can crash gzserver.

        A built-in robot skips the drive probe, and the goal check reads the
        recorded track, so no phase of the run opens one.
        """
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _mock_all_adapters["sample_model_pose"].assert_not_called()

    def test_world_frame_odom_threaded_from_adapter(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The runner passes the adapter's odom-frame flag to the collector.

        The Gazebo adapter reports a world-frame odom.
        """
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["world_frame_odom"] is True
        assert kwargs["ground_truth_topic"] is None

    def test_the_adapter_ground_truth_topic_reaches_the_collector(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        with patch(
            "simsentry.adapters.gazebo_adapter.parse_sdf_diff_drive",
            return_value=DiffDriveFacts(odometry_source="0"),
        ):
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["world_frame_odom"] is False
        assert kwargs["ground_truth_topic"] == GROUND_TRUTH_TOPIC
        assert (
            _mock_all_adapters["spawn_from_seed"].call_args.kwargs["publish_ground_truth"] is True
        )

    def test_evaluate_gates_called_with_snapshot_and_seed_gates(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """evaluate_gates receives the metrics snapshot and the seed's gate config."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        m_eval = _mock_all_adapters["evaluate_gates"]
        m_eval.assert_called_once()
        call_args = m_eval.call_args
        snapshot_arg = call_args[0][0]
        gates_arg = call_args[0][1]

        # The snapshot should have goal_reached stamped to True.
        assert snapshot_arg.goal_reached is True
        assert gates_arg is sample_seed.gates
        assert call_args.kwargs["speed_zones"] is sample_seed.layout.speed_zones
        assert call_args.kwargs["site_policy"] is None


class TestGazeboLaunchFailure:
    """Gazebo dies during Phase 5 → error result, cleanup still runs."""

    def test_status_error_and_cleanup(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_gazebo_headless"].side_effect = RuntimeError("gzserver crashed")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "Engine launch failed" in (result.error_message or "")
        assert result.error_kind == "infrastructure"
        assert result.goal_reached is False
        assert "cleanup" in result.phases_completed
        _mock_all_adapters["kill_nav2"].assert_not_called()
        _mock_all_adapters["kill_robot_state_publisher"].assert_not_called()

    def test_a_profile_value_fast_dds_cannot_read_is_the_users_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """gzserver's profile copy reads values the run's own merge does not, and the file is the user's."""
        message = "FASTRTPS_DEFAULT_PROFILES_FILE points to site.xml, whose <sendSocketBufferSize> contains 'big'"
        _mock_all_adapters["launch_gazebo_headless"].side_effect = DdsProfileError(message)

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == message
        assert "cleanup" in result.phases_completed

    def test_early_phases_recorded(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_gazebo_headless"].side_effect = RuntimeError("boom")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert "load_seed" in result.phases_completed
        assert "generate_world" in result.phases_completed
        assert "generate_map" in result.phases_completed
        assert "launch_engine" not in result.phases_completed


class TestNav2Timeout:
    """Nav2 does not reach the goal within the time budget → status='timeout'."""

    def test_timeout_status(self, sample_seed: ScenarioSeed, _mock_all_adapters: dict) -> None:
        _mock_all_adapters["send_nav_goal"].return_value = {
            "status": "timeout",
            "duration_s": 60.0,
            "raw_output": "",
        }

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "timeout"
        assert result.goal_reached is False
        assert result.nav_status == "timeout"
        assert "cleanup" in result.phases_completed
        # Metrics and gates are still collected even on timeout.
        assert result.metrics is not None
        assert result.gate_evaluation is not None


class TestNavGoalHandshakeLost:
    """A lost goal handshake is a named infrastructure error, not a verdict."""

    _ABORT_REASON = (
        "no goal acceptance within 30 s of dispatch, in the action client's output "
        "or in nav2_container.log"
    )

    def _handshake_result(self) -> dict:
        return {
            "status": "handshake_lost",
            "duration_s": 31.2,
            "raw_output": "",
            "abort_reason": self._ABORT_REASON,
        }

    def test_maps_to_named_error_quoting_nav2_log(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        nav2_line = (
            "[bt_navigator.rclcpp_action]: Failed to send goal response aaa "
            "(timeout): client will not receive response"
        )

        def goal_writes_log(**kwargs):
            # The container log exists by goal time in a real run; written
            # here because the scenario start clears stale logs.
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(f"{nav2_line}\n")
            return self._handshake_result()

        _mock_all_adapters["send_nav_goal"].side_effect = goal_writes_log

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == "handshake_lost"
        assert result.goal_reached is False
        assert "nav_goal_handshake_lost" in (result.error_message or "")
        assert self._ABORT_REASON in (result.error_message or "")
        assert nav2_line in (result.error_message or "")
        # Metrics survive for post-mortem; gates are never evaluated.
        assert result.metrics is not None
        assert result.gate_evaluation is None
        assert "cleanup" in result.phases_completed

    def test_named_error_without_nav2_log_line(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].return_value = self._handshake_result()

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert "nav_goal_handshake_lost" in (result.error_message or "")
        assert "Nav2:" not in (result.error_message or "")

    def test_goal_dispatch_carries_the_detector(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        with patch(
            "simsentry.runner._make_handshake_lost_check", wraps=_make_handshake_lost_check
        ) as make_check:
            run_scenario(sample_seed, work_dir=tmp_path)

        _, kwargs = _mock_all_adapters["send_nav_goal"].call_args
        assert callable(kwargs["early_abort"])
        # The policy reads the log the Nav2 launch writes into its work_dir.
        launch_dir = _mock_all_adapters["launch_nav2"].call_args.kwargs["work_dir"]
        assert make_check.call_args.args[1] == launch_dir / NAV2_CONTAINER_LOG_NAME
        assert make_check.call_args.kwargs["label"] == sample_seed.id
        assert launch_dir == tmp_path


class TestSecondClock:
    """A second clock the monitor sees ends the run without a verdict, naming the publishers."""

    _RECORD = SecondClock(
        topic="/clock",
        domain="0",
        before_s=512.3,
        after_s=0.1,
        publishers=["/gazebo", "/leftover_gazebo"],
    )

    @classmethod
    def _text(cls, when: str) -> str:
        return (
            f"second_clock: Another process published /clock on ROS domain 0 {when}: the clock "
            "went from 512.30 s back to 0.10 s. Nodes listed as publishing /clock: /gazebo, "
            "/leftover_gazebo. It is a simulator left running by an earlier run that was "
            "killed or canceled, another SimSentry run or CI job on this ROS domain, or a "
            "node of your own launch. A run with two clocks has no navigation verdict. The "
            "list can include this run's own simulator, which stops when the run ends. Stop "
            "the process that still publishes /clock on ROS domain 0 after that, or give each "
            "run its own ROS_DOMAIN_ID, and rerun."
        )

    @classmethod
    def _see_second_clock(cls, adapters: dict) -> None:
        monitor = adapters["mock_clock_monitor"]
        monitor.second_clock.return_value = cls._RECORD
        monitor.raise_if_second_clock.side_effect = lambda when: (_ for _ in ()).throw(
            SecondClockError(cls._RECORD.describe(when))
        )

    def test_a_second_clock_during_the_drive_is_an_error_without_gates(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._see_second_clock(_mock_all_adapters)
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 21.3, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.nav_timeout_reason is None
        assert result.goal_reached is False
        assert result.error_message == self._text("21 s after goal dispatch")
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        _mock_all_adapters["read_amcl_pose"].assert_not_called()
        assert result.metrics is not None
        assert result.nav_duration_s == 21.3
        assert "cleanup" in result.phases_completed

    def test_a_client_that_returns_after_the_second_clock_is_still_an_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._see_second_clock(_mock_all_adapters)
            return {"status": "succeeded", "duration_s": 5.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.error_message == self._text("5 s after goal dispatch")
        _mock_all_adapters["evaluate_gates"].assert_not_called()

    def test_a_second_clock_between_phases_stops_before_the_next_phase(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            self._see_second_clock(_mock_all_adapters)
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.error_message == self._text("before robot_state_publisher")
        assert "spawn_robot" in result.phases_completed
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()
        _mock_all_adapters["launch_nav2"].assert_not_called()
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        _mock_all_adapters["kill_gazebo"].assert_called_once()

    def test_a_second_clock_during_nav2s_bringup_ends_the_launch(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def launch(**kwargs: object) -> None:
            self._see_second_clock(_mock_all_adapters)
            kwargs["check"]()  # type: ignore[operator]

        _mock_all_adapters["launch_nav2"].side_effect = launch

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.error_message == self._text("during Nav2's bringup")
        _mock_all_adapters["wait_for_localization"].assert_not_called()
        _mock_all_adapters["send_nav_goal"].assert_not_called()

    def test_a_second_clock_during_the_localization_wait_ends_the_run(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def wait(**kwargs: object) -> None:
            self._see_second_clock(_mock_all_adapters)
            kwargs["check"]()  # type: ignore[operator]

        _mock_all_adapters["wait_for_localization"].side_effect = wait

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.error_message == self._text("during the localization wait")
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        _mock_all_adapters["kill_nav2"].assert_called_once()

    def test_a_setup_failure_beside_a_second_clock_names_the_clock_first(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A leftover clock also breaks the spawn, with a text that blames the spawn."""

        def spawn(*args: object, **kwargs: object) -> bool:
            self._see_second_clock(_mock_all_adapters)
            raise RuntimeError("spawn service timed out after 30 s\nLast line of gzserver.log: x")

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.error_message == (
            self._text("during this run")
            + " This run was ending with: Robot spawn failed: spawn service timed out after 30 s"
        )

    def test_a_second_clock_read_after_the_drive_leaves_no_verdict(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A second clock first seen while the drive's records are read still ends the run."""
        collector = _mock_all_adapters["mock_collector"]
        snapshot = _mock_all_adapters["mock_snapshot"]

        def stop() -> MetricsSnapshot:
            self._see_second_clock(_mock_all_adapters)
            return snapshot

        collector.stop.side_effect = stop

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SECOND_CLOCK_STATUS
        assert result.goal_reached is False
        assert result.gate_evaluation is None
        assert result.error_message == self._text("during this run")

    def test_a_run_with_one_clock_keeps_its_verdict(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert result.nav_status == "succeeded"
        _mock_all_adapters["mock_clock_monitor"].second_clock.assert_called()
        _, nav2_kwargs = _mock_all_adapters["launch_nav2"].call_args
        _, wait_kwargs = _mock_all_adapters["wait_for_localization"].call_args
        assert callable(nav2_kwargs["check"]) and callable(wait_kwargs["check"])


class TestModelDownload:
    """A download gzserver's log names ends the run as a config error, whatever else ended it."""

    _URL = "https://fuel.example.com/1.0/a/models/part"
    _TEXT = (
        f"Gazebo downloaded, or tried to download, a file during this run: {_URL}. The run has "
        "no verdict, because the robot Gazebo loaded depends on the download server and the "
        "network. The robot's files reference that URL, for example the SDF of an included model. "
        "Download the model's files, save them next to the robot's URDF or SDF, and reference "
        "each one by its local path. Write an included model's links into the robot's SDF itself, not as "
        "an include of a local copy."
    )

    @classmethod
    def _log_download(cls, work_dir: Path) -> None:
        (work_dir / "gzserver.log").write_text(
            f"[Msg] Downloaded model URL: \n          {cls._URL}\n      to: \n          /fuel\n",
            encoding="utf-8",
        )

    def test_a_download_at_the_spawn_stops_the_run_before_nav2(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            self._log_download(tmp_path)
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == self._TEXT
        assert "spawn_robot" in result.phases_completed
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()
        _mock_all_adapters["launch_nav2"].assert_not_called()
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        _mock_all_adapters["kill_gazebo"].assert_called_once()

    def test_a_download_named_during_setup_stops_the_run_at_the_next_step(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A mesh is downloaded while the model starts up, which can be after the spawn returns."""

        def launch(*args: object, **kwargs: object) -> MagicMock:
            self._log_download(tmp_path)
            return MagicMock(**{"poll.return_value": None})

        _mock_all_adapters["launch_robot_state_publisher"].side_effect = launch

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == self._TEXT
        _mock_all_adapters["launch_nav2"].assert_not_called()
        _mock_all_adapters["send_nav_goal"].assert_not_called()

    def test_a_failed_spawn_beside_a_download_names_the_download_first(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            self._log_download(tmp_path)
            raise RuntimeError("spawn_entity exited with code 1\nLast line of gzserver.log: x")

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == (
            self._TEXT
            + " This run was ending with: Robot spawn failed: spawn_entity exited with code 1"
        )

    def test_a_download_during_the_drive_leaves_no_verdict(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._log_download(tmp_path)
            return {"status": "succeeded", "duration_s": 5.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.goal_reached is False
        assert result.gate_evaluation is None
        assert result.error_message == self._TEXT
        assert result.metrics is not None

    def test_a_download_beside_a_second_clock_seen_at_the_result_is_named(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The result reads the second clock itself, as when the drive's records are read."""
        snapshot = _mock_all_adapters["mock_snapshot"]

        def stop() -> MetricsSnapshot:
            self._log_download(tmp_path)
            TestSecondClock._see_second_clock(_mock_all_adapters)
            return snapshot

        _mock_all_adapters["mock_collector"].stop.side_effect = stop

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.nav_status is None
        assert result.goal_reached is False
        assert result.gate_evaluation is None
        assert result.error_message == (
            self._TEXT + " This run was ending with: " + TestSecondClock._text("during this run")
        )

    def test_a_download_beside_a_second_clock_seen_before_a_setup_step_is_named(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Setup ends on the second clock, and the result it records names the download."""

        def spawn(*args: object, **kwargs: object) -> bool:
            self._log_download(tmp_path)
            TestSecondClock._see_second_clock(_mock_all_adapters)
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.nav_status is None
        assert result.goal_reached is False
        assert result.gate_evaluation is None
        assert result.error_message == (
            self._TEXT
            + " This run was ending with: "
            + TestSecondClock._text("before robot_state_publisher")
        )
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()

    def test_an_interrupted_run_does_not_read_the_log(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            self._log_download(tmp_path)
            raise KeyboardInterrupt("SIGTERM")

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
                run_scenario(sample_seed, work_dir=tmp_path, replay_dir=tmp_path / "report")

        saved = m_save.call_args.kwargs["result"]
        assert saved.error_kind == "interrupted"
        assert saved.error_message.startswith("Interrupted by SIGTERM before the scenario finished")

    def test_a_log_left_by_an_earlier_seed_is_not_read(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        self._log_download(tmp_path)

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"

    def test_two_downloads_are_both_named(self) -> None:
        text = model_download_text([self._URL, "http://fuel.example.com/body.stl"])
        assert text.startswith(
            "Gazebo downloaded, or tried to download, files during this run: "
            f"{self._URL}, http://fuel.example.com/body.stl. The run has no verdict"
        )
        assert "The robot's files reference those URLs, for example" in text


class TestRos2DaemonUse:
    """A Gazebo run's ``ros2`` calls use their own nodes, and an Isaac run's keep the daemon."""

    def test_a_gazebo_run_asks_no_ros2_daemon(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert _mock_all_adapters["SimClockMonitor"].call_args.kwargs["use_daemon"] is False
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["use_daemon"] is False
        assert _mock_all_adapters["wait_for_localization"].call_args.kwargs["use_daemon"] is False
        assert _mock_all_adapters["read_amcl_pose"].call_args.kwargs["use_daemon"] is False

    def test_the_stream_lookups_start_with_the_contact_recorder(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Nav2's launch and the localization wait give the lookups their time."""
        calls: list[str] = []
        collector = _mock_all_adapters["mock_collector"]
        collector.prepare_streams.side_effect = lambda: calls.append("lookups")
        _mock_all_adapters["launch_nav2"].side_effect = lambda **_kw: (
            calls.append("nav2") or _mock_all_adapters["nav2_proc"]
        )

        run_scenario(sample_seed, work_dir=tmp_path)

        assert calls == ["lookups", "nav2"]

    def test_an_isaac_run_keeps_the_ros2_daemon(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, _inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert _mock_all_adapters["SimClockMonitor"].call_args.kwargs["use_daemon"] is True
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["use_daemon"] is True
        assert _mock_all_adapters["wait_for_localization"].call_args.kwargs["use_daemon"] is True
        assert _mock_all_adapters["read_amcl_pose"].call_args.kwargs["use_daemon"] is True


class TestEngineExit:
    """An engine process that exits mid-run is named, never read as a navigation outcome."""

    _ASSERTION = (
        "gzserver: /usr/include/boost/smart_ptr/shared_ptr.hpp:728: "
        "boost::shared_ptr<T>::operator->() const [with T = gazebo::transport::Connection]: "
        "Assertion `px != 0' failed."
    )

    def _abort_gzserver(self, adapters: dict, work_dir: Path) -> None:
        # The log exists by then in a real run; written here because the
        # scenario start clears stale logs.
        (work_dir / GZSERVER_LOG_NAME).write_text(f"[Msg] Loading world\n{self._ASSERTION}\n")
        adapters["gz_proc"].poll.return_value = -6

    def test_exit_during_the_drive_is_an_error_without_gates(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._abort_gzserver(_mock_all_adapters, tmp_path)
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 21.3, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == ENGINE_EXITED_STATUS
        assert result.nav_timeout_reason is None
        assert result.goal_reached is False
        assert result.error_message == (
            "engine_exited: gzserver exited with signal SIGABRT 21 s after goal dispatch. "
            "A run whose simulator exited has no navigation verdict. "
            f"Last line of gzserver.log: {self._ASSERTION}"
        )
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        assert result.metrics is not None
        assert result.nav_duration_s == 21.3
        assert "cleanup" in result.phases_completed
        _mock_all_adapters["kill_gazebo"].assert_called_once()
        _mock_all_adapters["read_amcl_pose"].assert_not_called()
        assert result.metrics.end_belief_error is None

    def test_client_that_returns_after_the_exit_is_still_an_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._abort_gzserver(_mock_all_adapters, tmp_path)
            return {"status": "aborted", "duration_s": 5.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == ENGINE_EXITED_STATUS
        _mock_all_adapters["evaluate_gates"].assert_not_called()

    def test_exit_explains_a_lost_handshake(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            self._abort_gzserver(_mock_all_adapters, tmp_path)
            return {"status": "handshake_lost", "duration_s": 31.0, "abort_reason": "no ack"}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == ENGINE_EXITED_STATUS
        assert (result.error_message or "").startswith("engine_exited: ")

    def test_exit_the_adapter_reports_once_still_ends_the_drive(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The exit the predicate tripped on is kept, so a later ``None`` cannot hide it."""
        polls = iter([-6])

        def drive(**kwargs: object) -> dict:
            self._abort_gzserver(_mock_all_adapters, tmp_path)
            _mock_all_adapters["gz_proc"].poll.side_effect = lambda: next(polls, None)
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 21.3, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == ENGINE_EXITED_STATUS
        assert result.nav_timeout_reason is None
        assert (result.error_message or "").startswith(
            "engine_exited: gzserver exited with signal SIGABRT 21 s after goal dispatch."
        )

    def test_exit_during_setup_stops_before_the_next_phase(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            _mock_all_adapters["gz_proc"].poll.return_value = 255
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status is None
        assert result.error_message == (
            "engine_exited: gzserver exited with code 255 before robot_state_publisher. "
            "gzserver.log is empty or missing."
        )
        assert "spawn_robot" in result.phases_completed
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()
        _mock_all_adapters["launch_nav2"].assert_not_called()
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        _mock_all_adapters["kill_gazebo"].assert_called_once()

    def test_exit_during_setup_wins_over_a_spent_budget(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def spawn(*args: object, **kwargs: object) -> bool:
            _mock_all_adapters["gz_proc"].poll.return_value = 255
            monkeypatch.setattr(SetupBudget, "exhausted", lambda self: True)
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_message == (
            "engine_exited: gzserver exited with code 255 before robot_state_publisher. "
            "gzserver.log is empty or missing."
        )
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()

    def test_spent_setup_budget_keeps_its_timeout(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        def engine(*_args: object, **_kwargs: object) -> MagicMock:
            fake_clock.advance(212.0)
            return _mock_all_adapters["gz_proc"]

        def slow_spawn(*_args: object, **_kwargs: object) -> None:
            fake_clock.advance(30.0)

        _mock_all_adapters["launch_gazebo_headless"].side_effect = engine
        _mock_all_adapters["spawn_from_seed"].side_effect = slow_spawn

        result = run_scenario(sample_seed, work_dir=tmp_path, timeout_override_s=240)

        assert result.status == "timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted before robot_state_publisher. The setup phases used "
            "all of the scenario's 240 s wall-clock budget (engine launch 212 s, robot spawn "
            "30 s)."
        )
        assert result.error_kind == "setup_timeout"
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()

    def test_a_spent_budget_after_a_missed_heartbeat_names_the_heartbeat(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        def engine(*_args: object, **_kwargs: object) -> MagicMock:
            fake_clock.advance(10.0)
            return _mock_all_adapters["gz_proc"]

        def nav2(**_kwargs: object) -> MagicMock:
            _write_heartbeat_nav2_log(tmp_path)
            fake_clock.advance(231.0)
            return _mock_all_adapters["nav2_proc"]

        _mock_all_adapters["launch_gazebo_headless"].side_effect = engine
        _mock_all_adapters["launch_nav2"].side_effect = nav2

        result = run_scenario(sample_seed, work_dir=tmp_path, timeout_override_s=240)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            f"{NAV2_HEARTBEAT_LOST_STATUS}: Nav2's lifecycle manager received no heartbeat from "
            "map_server for 4000 ms and shut down every node it manages, the first of 2 "
            "heartbeat losses in the log, so the run has no navigation verdict. The run ended "
            "before the localization wait."
        )
        assert "Wall-clock budget exhausted before localization wait." in result.error_message
        _mock_all_adapters["send_nav_goal"].assert_not_called()

    def test_the_robot_profile_is_left_out_of_the_setup_budget(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A profile slower than the whole budget leaves the setup phases the same budget."""

        def slow_profile(*args: object, **kwargs: object):
            fake_clock.advance(600.0)
            return _resolve_robot_profile_for_run(*args, **kwargs)

        def engine(*_args: object, **_kwargs: object) -> MagicMock:
            fake_clock.advance(212.0)
            return _mock_all_adapters["gz_proc"]

        def slow_spawn(*_args: object, **_kwargs: object) -> None:
            fake_clock.advance(30.0)

        monkeypatch.setattr("simsentry.runner._resolve_robot_profile_for_run", slow_profile)
        _mock_all_adapters["launch_gazebo_headless"].side_effect = engine
        _mock_all_adapters["spawn_from_seed"].side_effect = slow_spawn

        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=tmp_path, timeout_override_s=240)

        assert result.error_message == (
            "Wall-clock budget exhausted before robot_state_publisher. The setup phases used "
            "all of the scenario's 240 s wall-clock budget (engine launch 212 s, robot spawn "
            "30 s)."
        )
        assert "Robot profile resolved in 600.0 s, outside the setup budget" in caplog.text

    def test_the_engines_own_start_is_outside_the_budget(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A 188 s start, a 2 s launch, a 37 s spawn and a 20 s Nav2 launch fit 240 s only without the start."""
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.__enter__.side_effect = lambda: fake_clock.advance(188.0) or inst
        inst.launch_engine.side_effect = lambda *_a, **_kw: fake_clock.advance(2.0)
        inst.spawn_robot.side_effect = lambda *_a, **_kw: fake_clock.advance(37.0)
        _mock_all_adapters["launch_nav2"].side_effect = lambda **_kw: (
            fake_clock.advance(20.0) or _mock_all_adapters["nav2_proc"]
        )

        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=cls),
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
        ):
            result = run_scenario(
                sample_seed, engine="isaac", work_dir=tmp_path, timeout_override_s=240
            )

        assert result.status == "passed", result.error_message
        assert "Engine started in 188.0 s, outside the setup budget" in caplog.text
        _mock_all_adapters["launch_nav2"].assert_called_once()

    def test_the_renderers_first_frames_are_outside_the_budget(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A cold shader compile: 16 s to start Kit, 245 s of first frames inside the spawn, then Nav2."""
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.__enter__.side_effect = lambda: fake_clock.advance(16.0) or inst

        def spawn(*_a, **_kw):
            fake_clock.advance(250.0)
            inst.renderer_first_frames_s = 245.0

        inst.spawn_robot.side_effect = spawn
        _mock_all_adapters["launch_nav2"].side_effect = lambda **_kw: (
            fake_clock.advance(6.0) or _mock_all_adapters["nav2_proc"]
        )

        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=cls),
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
        ):
            result = run_scenario(
                sample_seed, engine="isaac", work_dir=tmp_path, timeout_override_s=240
            )

        assert result.status == "passed", result.error_message
        assert "Engine started in 16.0 s, outside the setup budget" in caplog.text
        assert "The renderer's first frames took 245.0 s, outside the setup budget" in caplog.text
        _mock_all_adapters["launch_nav2"].assert_called_once()

    def test_a_quick_engine_start_logs_no_exclusion(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Gazebo's enter starts nothing, so a Gazebo run says nothing about it."""
        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert not any("Engine started in" in r.message for r in caplog.records)

    def test_an_engine_that_cannot_start_is_an_infrastructure_error(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.__enter__.side_effect = RuntimeError(
            "Kit created no GPU device, so no RTX sensor can render"
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == (
            "Engine launch failed: Kit created no GPU device, so no RTX sensor can render"
        )
        inst.launch_engine.assert_not_called()
        assert "launch_engine" not in result.phases_completed

    def test_spent_setup_budget_on_isaac_names_the_nav2_launch(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.launch_engine.side_effect = lambda *_a, **_kw: fake_clock.advance(212.0)
        inst.spawn_robot.side_effect = lambda *_a, **_kw: fake_clock.advance(30.0)

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(
                sample_seed, engine="isaac", work_dir=tmp_path, timeout_override_s=240
            )

        assert result.status == "timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted before Nav2 launch. The setup phases used all of the "
            "scenario's 240 s wall-clock budget (engine launch 212 s, robot spawn 30 s)."
        )
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_running_engine_leaves_the_budget_check_alone(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            assert kwargs["should_timeout"]() is False  # type: ignore[operator]
            return {"status": "succeeded", "duration_s": 12.5, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"


class TestShmFallback:
    """A process whose shared memory segment did not fit makes the run a config error."""

    _FAILURE = (
        "2026-10-25 12:59:01.123 [RTPS_MSG_OUT Error] Failed to create segment "
        "fastrtps_6f48362e6e17d8f6: No such file or directory -> Function init\n"
    )

    def test_a_segment_failure_in_a_process_log_is_the_containers_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            (tmp_path / GZSERVER_LOG_NAME).write_text(f"[Msg] Loading world\n{self._FAILURE}")
            return {"status": "succeeded", "duration_s": 30.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message.startswith(
            f'{GZSERVER_LOG_NAME} contains Fast DDS\'s "Failed to create segment": /dev/shm had no '
            "room for a process's shared memory, so it ran over UDP."
        )
        assert "docker run --shm-size=512m" in result.error_message

    def test_a_segment_failure_in_the_rosbag_recorders_log_is_named(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The Pro rosbag recorder starts after the stack, so its segment is among the last to fit."""

        def drive(**kwargs: object) -> dict:
            (tmp_path / "rosbag.log").write_text(self._FAILURE)
            return {"status": "succeeded", "duration_s": 30.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert (result.status, result.error_kind) == ("error", "config")
        assert result.error_message.startswith(
            'rosbag.log contains Fast DDS\'s "Failed to create segment"'
        )

    def test_a_run_with_no_segment_failure_is_judged(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            (tmp_path / GZSERVER_LOG_NAME).write_text("[Msg] Loading world\n")
            return {"status": "succeeded", "duration_s": 30.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.error_kind != "config"


class TestRunSuiteShmSpace:
    """A Gazebo suite whose workers /dev/shm cannot hold is refused before any seed runs."""

    def test_a_small_shm_types_every_seed_config(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mib = 1024 * 1024
        monkeypatch.setattr(
            "simsentry.runner.read_shm_space", lambda: ShmSpace(free=64 * mib, total=64 * mib)
        )

        with (
            patch("simsentry.runner.run_pool") as mock_pool,
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            results = run_suite([sample_seed] * 8, parallel=8, engine="gazebo")

        mock_pool.assert_not_called()
        mock_scenario.assert_not_called()
        assert {r.error_kind for r in results} == {"config"}
        assert results[0].error_message.startswith(
            "/dev/shm has 64 MiB free of 64 MiB, and 8 workers need about 112 MiB"
        )

    def test_workers_that_fit_start(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        free = 2 * SHM_BYTES_PER_WORKER
        monkeypatch.setattr(
            "simsentry.runner.read_shm_space", lambda: ShmSpace(free=free, total=free)
        )

        captured: dict = {}
        pool = TestRunSuiteRosDomain._capturing_pool(captured)

        with patch("simsentry.runner.run_pool", side_effect=pool):
            results = run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert captured["num_workers"] == 2
        assert all(r.status == "passed" for r in results)

    def test_the_space_is_read_after_the_fast_dds_check(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A check killed on its timeout can leave its segment, which the space must count."""
        calls: list[str] = []
        monkeypatch.setattr(
            "simsentry.runner.check_fast_dds_loads", lambda env=None: calls.append("check")
        )
        monkeypatch.setattr("simsentry.runner.read_shm_space", lambda: calls.append("space"))

        with patch("simsentry.runner._run_suite_parallel", return_value=[]):
            run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert calls == ["check", "space"]

    def test_isaac_is_not_checked(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The per-worker figure is measured on Gazebo workers, and Isaac runs Pro's UDP-only profile unless the user names another."""
        monkeypatch.setattr(
            "simsentry.runner.read_shm_space", lambda: ShmSpace(free=0, total=64 * 1024 * 1024)
        )
        suite = MagicMock(return_value=[])

        with patch("simsentry.runner._get_isaac_suite_runner", return_value=suite):
            run_suite([sample_seed, sample_seed], parallel=2, engine="isaac")

        suite.assert_called_once()


class TestRunSuiteCpuBudget:
    """A Gazebo suite whose workers would get under two CPUs each runs fewer at once."""

    @staticmethod
    def _budget(cpus: float, monkeypatch: pytest.MonkeyPatch) -> CpuBudget:
        budget = CpuBudget(cpus=cpus, limit="its CPU affinity")
        monkeypatch.setattr("simsentry.runner.read_cpu_budget", lambda: budget)
        return budget

    def test_a_short_budget_lowers_the_pool(
        self,
        sample_seed: ScenarioSeed,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        budget = self._budget(4, monkeypatch)
        captured: dict = {}
        sizings: list[CpuSizing] = []

        with (
            caplog.at_level(logging.WARNING, logger="simsentry.runner"),
            patch(
                "simsentry.runner.run_pool",
                side_effect=TestRunSuiteRosDomain._capturing_pool(captured),
            ),
        ):
            results = run_suite(
                [sample_seed] * 4, parallel=4, engine="gazebo", on_cpu_sizing=sizings.append
            )

        assert captured["num_workers"] == 2
        assert all(r.status == "passed" for r in results)
        assert sizings == [CpuSizing(requested=4, actual=2, budget=budget)]
        assert "Running 2 Gazebo workers instead of the requested 4" in caplog.text

    def test_room_for_one_worker_runs_the_seeds_one_at_a_time(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._budget(3.08, monkeypatch)

        with (
            patch("simsentry.runner.run_pool") as mock_pool,
            patch(
                "simsentry.runner.run_scenario",
                return_value=ScenarioResult(
                    seed_id=sample_seed.id, status="passed", engine="gazebo"
                ),
            ) as mock_scenario,
        ):
            results = run_suite([sample_seed] * 3, parallel=4, engine="gazebo")

        mock_pool.assert_not_called()
        assert mock_scenario.call_count == 3
        assert all(r.status == "passed" for r in results)

    def test_reps_count_as_workers(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._budget(4, monkeypatch)
        sizings: list[CpuSizing] = []

        with patch("simsentry.runner._run_suite_reps", return_value=[]) as mock_reps:
            run_suite(
                [sample_seed], parallel=3, reps=3, engine="gazebo", on_cpu_sizing=sizings.append
            )

        assert [(s.requested, s.actual) for s in sizings] == [(3, 2)]
        assert mock_reps.call_args.args[1] == 2

    def test_workers_that_fit_start_and_are_recorded(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        budget = self._budget(4, monkeypatch)
        captured: dict = {}

        with patch(
            "simsentry.runner.run_pool", side_effect=TestRunSuiteRosDomain._capturing_pool(captured)
        ):
            run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo", replay_dir=tmp_path)

        assert captured["num_workers"] == 2
        assert load_suite_cpu_sizing(tmp_path / "replays") == CpuSizing(
            requested=2, actual=2, budget=budget
        )

    def test_one_scenario_at_a_time_reads_no_budget(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        read = MagicMock(return_value=CpuBudget(cpus=1, limit="its CPU affinity"))
        monkeypatch.setattr("simsentry.runner.read_cpu_budget", read)

        with patch(
            "simsentry.runner.run_scenario",
            return_value=ScenarioResult(seed_id=sample_seed.id, status="passed", engine="gazebo"),
        ):
            run_suite([sample_seed, sample_seed], parallel=1, engine="gazebo")

        read.assert_not_called()

    def test_isaac_is_not_sized(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The need is measured on Gazebo workers; a packed Isaac run holds one simulator."""
        self._budget(1, monkeypatch)
        suite = MagicMock(return_value=[])
        sizings: list[CpuSizing] = []

        with patch("simsentry.runner._get_isaac_suite_runner", return_value=suite):
            run_suite(
                [sample_seed, sample_seed], parallel=2, engine="isaac", on_cpu_sizing=sizings.append
            )

        suite.assert_called_once()
        assert suite.call_args.kwargs["n_envs"] == 2
        assert sizings == []


class TestNav2Exit:
    """A nav stack that exits mid-drive is named, never waited out."""

    _DIED = (
        "[ERROR] [component_container_isolated-1]: process has died "
        "[pid 902201, exit code -6, cmd '/opt/ros/humble/lib/rclcpp_components/"
        "component_container_isolated --ros-args --log-level info']."
    )

    def _kill_nav2(self, adapters: dict, work_dir: Path) -> None:
        (work_dir / NAV2_CONTAINER_LOG_NAME).write_text(
            "terminate called after throwing an instance of 'std::system_error'\n"
            f"  what():  Resource temporarily unavailable\n{self._DIED}\n"
        )
        adapters["nav2_proc"].poll.return_value = 0

    def test_exit_during_the_drive_is_an_error_without_gates(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger="simsentry.runner")

        def drive(**kwargs: object) -> dict:
            self._kill_nav2(_mock_all_adapters, tmp_path)
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 64.4, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == NAV2_EXITED_STATUS
        assert result.error_kind == "infrastructure"
        assert result.nav_timeout_reason is None
        assert "Navigation timed out" not in caplog.text
        assert result.goal_reached is False
        assert result.error_message == (
            "nav2_exited: Nav2's container component_container_isolated (pid 902201) died of "
            "signal SIGABRT (exit code -6), and the launch exited with code 0 64 s after goal "
            "dispatch. A run whose navigation stack exited has no navigation verdict, and the "
            "robot held its last command. Nav2's log is nav2_container.log in the replay bundle."
        )
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        assert result.metrics is not None
        assert result.nav_duration_s == 64.4
        _mock_all_adapters["read_amcl_pose"].assert_not_called()
        assert result.metrics.end_belief_error is None

    def test_a_launch_that_raised_is_named_with_its_exception(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
                "[ERROR] [launch]: Caught exception in launch (see debug for traceback): "
                f"argument of type 'NoneType' is not iterable\n{self._DIED}\n"
            )
            _mock_all_adapters["nav2_proc"].poll.return_value = 1
            return {"status": "failed", "duration_s": 64.4, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == NAV2_EXITED_STATUS
        assert result.error_kind == "infrastructure"
        assert result.error_message == (
            "nav2_exited: the ros2 launch process that starts Nav2 raised an exception, shut "
            "down and exited with code 1 64 s after goal dispatch. After the exception, Nav2's "
            "container component_container_isolated (pid 902201) died of signal SIGABRT (exit "
            "code -6). The launch's exception: argument of type 'NoneType' is not "
            "iterable. A run whose navigation stack exited has no navigation verdict, and the "
            "robot held its last command. Nav2's log is nav2_container.log in the replay bundle."
        )

    def test_exit_the_client_outlives_is_still_an_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The client can return before the predicate polls a stack that already exited."""

        def drive(**kwargs: object) -> dict:
            self._kill_nav2(_mock_all_adapters, tmp_path)
            return {"status": "failed", "duration_s": 161.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == NAV2_EXITED_STATUS

    def test_an_engine_that_exited_is_named_first(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """When both are gone, the engine's exit is the cause to report."""

        def drive(**kwargs: object) -> dict:
            self._kill_nav2(_mock_all_adapters, tmp_path)
            _mock_all_adapters["gz_proc"].poll.return_value = -9
            return {"status": "timeout", "duration_s": 12.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == ENGINE_EXITED_STATUS

    def test_a_missing_log_still_names_the_exit(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            _mock_all_adapters["nav2_proc"].poll.return_value = -11
            return {"status": "timeout", "duration_s": 8.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.error_message == (
            "nav2_exited: the Nav2 launch exited with signal SIGSEGV 8 s after goal dispatch. "
            "A run whose navigation stack exited has no navigation verdict, and the robot "
            "held its last command. nav2_container.log is empty or missing."
        )

    def test_a_fault_graphicsmagick_caught_is_named_beside_the_abort(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
                "[component_container_isolated-1] Magick: abort due to signal 11 (SIGSEGV) "
                f'"Segmentation Fault"...\n{self._DIED}\n'
            )
            _mock_all_adapters["nav2_proc"].poll.return_value = 0
            return {"status": "timeout", "duration_s": 30.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == NAV2_EXITED_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            "nav2_exited: Nav2's container component_container_isolated (pid 902201) died of "
            "signal SIGABRT (exit code -6) after GraphicsMagick's process-wide signal handler "
            "caught SIGSEGV in a thread it does not name, and the launch exited with code 0 "
            "30 s after goal dispatch. "
        )


class TestTf2BuildWarning:
    """Phase 8 names an installed tf2 build that can deadlock a costmap's buffer."""

    def test_a_deadlocking_build_is_named_before_nav2_starts(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger="simsentry.runner")
        build = Tf2Build(tf2=(0, 25, 23), tf2_ros=(0, 25, 23))
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=build):
            run_scenario(sample_seed, work_dir=tmp_path)
        assert f"[{sample_seed.id}] {build.warning()}" in caplog.text

    def test_another_build_is_not_named(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.WARNING, logger="simsentry.runner")
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=None):
            run_scenario(sample_seed, work_dir=tmp_path)
        assert "tf2_ros" not in caplog.text


class TestNavGoalClientExited:
    """A goal client that ends by itself, with the goal never at Nav2, is an error."""

    def _client_exited(self, work_dir: Path, nav2_log: str) -> dict:
        (work_dir / NAV2_CONTAINER_LOG_NAME).write_text(nav2_log)
        (work_dir / NAV_GOAL_CLIENT_LOG_NAME).write_text(
            "Traceback (most recent call last):\nBlockingIOError: [Errno 11] "
            "Resource temporarily unavailable\n"
        )
        return {
            "status": NAV_GOAL_CLIENT_EXITED_STATUS,
            "duration_s": 0.5,
            "raw_output": "",
            "exit_code": 1,
        }

    def test_a_goal_that_never_reached_nav2_is_an_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = lambda **kwargs: self._client_exited(
            tmp_path, "[bt_navigator]: Creating bond timer...\n"
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == NAV_GOAL_CLIENT_EXITED_STATUS
        assert result.goal_reached is False
        assert result.error_message == (
            "nav_goal_client_exited: the goal action client exited with code 1 0.5 s after "
            "goal dispatch, without printing a goal acceptance, and nav2_container.log shows "
            "no goal started. The goal never reached the navigation stack, so the run has no "
            "navigation verdict: an infrastructure failure, not a robot verdict. A host that "
            "cannot start one more process ends a client this way. Last line of "
            "nav_goal_client.log: BlockingIOError: [Errno 11] Resource temporarily unavailable"
        )
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        assert result.nav_duration_s == 0.5

    def test_a_goal_nav2_started_stays_a_navigation_failure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = lambda **kwargs: self._client_exited(
            tmp_path, "[bt_navigator]: Begin navigating from current location to (1.00, 2.00)\n"
        )
        _mock_all_adapters["evaluate_gates"].return_value = GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.FAILED,
                    expected="true",
                    actual="false (Nav2 aborted)",
                    message="FAIL: Nav2 aborted the goal; no world-frame track was recorded [nav2]",
                ),
            ],
            all_passed=False,
            evaluated=1,
            passed=0,
            failed=1,
            skipped=0,
            summary="0/1 gates passed",
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "failed"
        assert result.nav_status == "failed"
        assert result.goal_reached is False
        _mock_all_adapters["evaluate_gates"].assert_called_once()

    def test_an_unknown_exit_status_is_still_named(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def drive(**kwargs: object) -> dict:
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text("Creating bond timer...\n")
            return {"status": NAV_GOAL_CLIENT_EXITED_STATUS, "duration_s": 1.9, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert (result.error_message or "").startswith(
            "nav_goal_client_exited: the goal action client exited with an unknown status "
            "1.9 s after goal dispatch,"
        )
        assert "nav_goal_client.log is empty or missing." in (result.error_message or "")

    def test_the_client_output_goes_to_the_work_directory(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        run_scenario(sample_seed, work_dir=tmp_path)

        assert _mock_all_adapters["send_nav_goal"].call_args.kwargs["work_dir"] == tmp_path


class TestNavGoalRejected:
    """A goal Nav2 rejected is an error of its own, not a client that could not start."""

    _LAST_NAV2_LINE = "[lifecycle_manager_navigation]: Creating bond timer..."

    def _rejected(self, work_dir: Path, nav2_log: str | None) -> dict:
        if nav2_log is not None:
            (work_dir / NAV2_CONTAINER_LOG_NAME).write_text(nav2_log)
        (work_dir / NAV_GOAL_CLIENT_LOG_NAME).write_text("Sending goal:\n\nGoal was rejected.\n")
        return {
            "status": NAV_GOAL_REJECTED_STATUS,
            "duration_s": 0.8,
            "raw_output": "Sending goal:\n\nGoal was rejected.\n",
            "exit_code": 0,
        }

    def test_a_rejected_goal_is_an_error_without_gates(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = lambda **kwargs: self._rejected(
            tmp_path, f"[bt_navigator]: Activating\n{self._LAST_NAV2_LINE}\n"
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == NAV_GOAL_REJECTED_STATUS
        assert result.goal_reached is False
        assert result.error_message == (
            "nav_goal_rejected: Nav2 rejected the goal 0.8 s after goal dispatch. The "
            "navigation action server rejects every goal while it is not active, so the run "
            f"has no navigation verdict. Last line of nav2_container.log: {self._LAST_NAV2_LINE}"
        )
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        assert result.metrics is not None
        assert result.nav_duration_s == 0.8

    def test_a_missing_log_still_names_the_rejection(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = lambda **kwargs: self._rejected(
            tmp_path, None
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert (result.error_message or "").endswith(
            "has no navigation verdict. nav2_container.log is empty or missing."
        )


class TestMakeNavBudgetCheck:
    """Unit tests for the predicate that decides when the nav budget is spent."""

    class _Monitor:
        def __init__(
            self,
            elapsed: float | None,
            stalled: bool = False,
            second_clock: SecondClock | None = None,
        ) -> None:
            self.elapsed = elapsed
            self.is_stalled = stalled
            self.record = second_clock

        def sim_elapsed_s(self) -> float | None:
            return self.elapsed

        def stalled(self, window_s: float) -> bool:
            assert window_s == _CLOCK_STALL_WINDOW_S
            return self.is_stalled

        def second_clock(self) -> SecondClock | None:
            return self.record

    def test_a_second_clock_trips_ahead_of_every_budget(self) -> None:
        record = SecondClock(topic="/clock", domain="0", before_s=40.0, after_s=1.5)
        monitor = self._Monitor(10.0, stalled=True, second_clock=record)
        check = _make_nav_budget_check(monitor, 60, lambda: None, nav2_exit=lambda: 1)  # type: ignore[arg-type]
        assert check() is True
        assert check.second_clock == record
        assert check.nav2_exit is None
        assert check.reason is None

    def test_an_owned_exit_that_ends_the_drive_trips_ahead_of_the_budget(self) -> None:
        merger = MagicMock(spec=subprocess.Popen)
        merger.pid = 11
        merger.poll.return_value = -9
        watch = OwnedProcessWatch(
            [OwnedProcess("the scan merger", merger, "ends_drive", "Nav2 reads its /scan.")],
            lambda: 52.0,
            40.0,
        )
        check = _make_nav_budget_check(self._Monitor(10.0), 60, lambda: None, owned=watch)  # type: ignore[arg-type]
        assert check() is True
        assert check.owned_exit is not None
        assert check.owned_exit.name == "the scan merger"
        assert check.reason is None

    def test_binds_on_sim_elapsed(self) -> None:
        monitor = self._Monitor(0.0)
        check = _make_nav_budget_check(monitor, 60, lambda: None)  # type: ignore[arg-type]
        monitor.elapsed = 59.9
        assert check() is False
        assert check.reason is None
        monitor.elapsed = 60.0
        assert check() is True
        assert check.reason == "sim_budget_spent"

    def test_stalled_clock_spends_budget(self) -> None:
        monitor = self._Monitor(10.0, stalled=True)
        check = _make_nav_budget_check(monitor, 60, lambda: None)  # type: ignore[arg-type]
        assert check() is True
        assert check.reason == "sim_clock_stalled"

    def test_exited_engine_trips_ahead_of_every_budget(self) -> None:
        monitor = self._Monitor(10.0, stalled=True)
        engine_exit = EngineExit(process="gzserver", returncode=-6, log_name=GZSERVER_LOG_NAME)
        check = _make_nav_budget_check(monitor, 60, lambda: engine_exit)  # type: ignore[arg-type]
        assert check() is True
        assert check.engine_exit == engine_exit
        assert check.reason is None

    def test_exited_nav2_trips_ahead_of_every_budget(self) -> None:
        monitor = self._Monitor(0.0)
        check = _make_nav_budget_check(
            monitor,  # type: ignore[arg-type]
            60,
            lambda: None,
            None,
            lambda: 0,
        )
        assert check() is True
        assert check.nav2_exit == 0
        assert check.reason is None

    def test_a_running_nav2_leaves_the_budget_alone(self) -> None:
        monitor = self._Monitor(0.0)
        check = _make_nav_budget_check(
            monitor,  # type: ignore[arg-type]
            60,
            lambda: None,
            None,
            lambda: None,
        )
        assert check() is False
        assert check.nav2_exit is None

    def test_wall_fallback_anchored_at_call_time(self) -> None:
        """Without /clock the budget is wall seconds from dispatch, not
        from scenario start."""
        monitor = self._Monitor(None)
        with patch("simsentry.runner.time") as fake_time:
            fake_time.monotonic.return_value = 1000.0
            check = _make_nav_budget_check(monitor, 60, lambda: None)  # type: ignore[arg-type]
            fake_time.monotonic.return_value = 1059.9
            assert check() is False
            fake_time.monotonic.return_value = 1060.0
            assert check() is True
            assert check.reason == "wall_budget_spent"

    def test_late_clock_takes_over_from_wall_fallback(self) -> None:
        """A /clock stream that starts after dispatch makes sim time the
        deadline from then on, however much wall time has passed."""
        monitor = self._Monitor(None)
        with patch("simsentry.runner.time") as fake_time:
            fake_time.monotonic.return_value = 1000.0
            check = _make_nav_budget_check(monitor, 60, lambda: None)  # type: ignore[arg-type]
            fake_time.monotonic.return_value = 5000.0
            monitor.elapsed = 5.0
            assert check() is False


class TestMakeHandshakeLostCheck:
    """Unit tests for the early-abort policy itself."""

    _STARTED = (
        "[component_container_isolated-1] [INFO] [1789647745.123116905] [bt_navigator]: "
        "Begin navigating from current location (-9.40, 10.50) to (4.70, 6.30)\n"
    )

    class _Clock:
        """sim_elapsed_s() pops queued values, holding the last one."""

        def __init__(self, values: list[float | None]) -> None:
            self._values = list(values)

        def sim_elapsed_s(self) -> float | None:
            return self._values.pop(0) if len(self._values) > 1 else self._values[0]

    def _check(self, clock_values, nav2_log: Path):
        return _make_handshake_lost_check(
            self._Clock(clock_values).sim_elapsed_s, nav2_log, label="wh_nav_bas_001 env 2"
        )

    def test_accepted_goal_never_aborts(self, tmp_path: Path) -> None:
        check = self._check([100.0, 500.0], tmp_path / NAV2_CONTAINER_LOG_NAME)
        assert check("Goal accepted with ID: abc") is None

    def test_quiet_inside_window(self, tmp_path: Path) -> None:
        check = self._check(
            [100.0, 100.0 + _HANDSHAKE_WINDOW_S / 2], tmp_path / NAV2_CONTAINER_LOG_NAME
        )
        assert check("") is None

    def test_fires_past_window_when_nav2_never_started_the_goal(self, tmp_path: Path) -> None:
        log = tmp_path / NAV2_CONTAINER_LOG_NAME
        log.write_text(
            "[bt_navigator.rclcpp_action]: Failed to send goal response aaa "
            "(timeout): client will not receive response\n"
        )
        check = self._check([100.0, 100.0 + _HANDSHAKE_WINDOW_S + 5.0], log)
        reason = check("Waiting for an action server to become available...")
        assert reason is not None
        assert "no goal acceptance within 30 s" in reason
        assert NAV2_CONTAINER_LOG_NAME in reason

    def test_fires_past_window_without_a_nav2_log(self, tmp_path: Path) -> None:
        check = self._check(
            [100.0, 100.0 + _HANDSHAKE_WINDOW_S + 5.0], tmp_path / NAV2_CONTAINER_LOG_NAME
        )
        assert check("") is not None

    def test_goal_nav2_started_never_aborts(self, tmp_path: Path) -> None:
        log = tmp_path / NAV2_CONTAINER_LOG_NAME
        log.write_text(self._STARTED)
        check = self._check([100.0, 500.0], log)
        assert check("") is None

    def test_nav2_log_read_once_it_shows_the_start(self, tmp_path: Path) -> None:
        log = tmp_path / NAV2_CONTAINER_LOG_NAME
        log.write_text(self._STARTED)
        check = self._check([100.0, 500.0], log)
        with patch("simsentry.runner.find_goal_start", wraps=find_goal_start) as read:
            assert check("") is None
            log.unlink()
            assert check("") is None
            assert check("") is None
        assert read.call_count == 1

    def test_nav2_log_not_read_inside_window(self, tmp_path: Path) -> None:
        check = self._check(
            [100.0, 100.0 + _HANDSHAKE_WINDOW_S / 2], tmp_path / NAV2_CONTAINER_LOG_NAME
        )
        with patch("simsentry.runner.find_goal_start") as read:
            assert check("") is None
        read.assert_not_called()

    def test_start_found_after_a_missed_client_line_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        log = tmp_path / NAV2_CONTAINER_LOG_NAME
        log.write_text(self._STARTED)
        check = self._check([100.0, 500.0], log)
        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            assert check("") is None
        assert "[wh_nav_bas_001 env 2] The action client printed no goal acceptance" in caplog.text
        assert NAV2_CONTAINER_LOG_NAME in caplog.text

    def test_wall_clock_fallback_without_clock_samples(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ticks = iter([1000.0, 1000.0 + _HANDSHAKE_WINDOW_S + 5.0])
        monkeypatch.setattr("simsentry.runner.time.monotonic", lambda: next(ticks))
        check = self._check([None], tmp_path / NAV2_CONTAINER_LOG_NAME)
        assert check("") is not None

    def test_clock_dying_mid_run_falls_back_to_wall(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        ticks = iter([1000.0, 1000.0 + _HANDSHAKE_WINDOW_S + 5.0])
        monkeypatch.setattr("simsentry.runner.time.monotonic", lambda: next(ticks))
        check = self._check([100.0, None], tmp_path / NAV2_CONTAINER_LOG_NAME)
        assert check("") is not None


class TestSpawnFailure:
    """A failed spawn is an error that keeps spawn_entity's reason."""

    def test_failed_spawn_names_the_reason(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["spawn_from_seed"].side_effect = RuntimeError(
            'spawn_entity exited with code 1 after printing "[INFO] [1.0] [spawn_entity]: '
            'Spawn status: Entity [waffle] already exists."'
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_message == (
            'Robot spawn failed: spawn_entity exited with code 1 after printing "[INFO] [1.0] '
            '[spawn_entity]: Spawn status: Entity [waffle] already exists."'
        )
        assert result.error_kind == "infrastructure"
        assert "spawn_robot" not in result.phases_completed
        assert "cleanup" in result.phases_completed

    def test_a_collision_mesh_the_spawn_height_cannot_read_is_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        refusal = UnreadableMeshError(
            [UnreadableMesh("base_link", "body.dae", "SimSentry reads STL and OBJ meshes only")],
            ["robot.spawn_z_offset"],
        )
        _mock_all_adapters["spawn_from_seed"].side_effect = refusal

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == f"Robot spawn failed: {refusal}"

    def test_a_collision_mesh_gazebo_cannot_find_is_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        refusal = MissingMeshError(
            [UnreadableMesh("base_link", "model://robot/body.stl", "not found")]
        )
        _mock_all_adapters["spawn_from_seed"].side_effect = refusal

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == f"Robot spawn failed: {refusal}"

    def test_a_file_the_robot_names_by_url_is_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        refusal = UrlReferenceError(
            [UrlReference("base_link", False, "https://fuel.example.com/body.stl")]
        )
        _mock_all_adapters["spawn_from_seed"].side_effect = refusal

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == f"Robot spawn failed: {refusal}"

    @staticmethod
    def _custom_robot_spawn(tmp_path: Path, links: str, exclude_links: tuple[str, ...] = ()):
        """Return a spawn that puts contact sensors on a custom robot whose SDF holds *links*."""
        urdf = tmp_path / "bot.urdf"
        urdf.write_text('<robot name="bot"/>', encoding="utf-8")
        sdf = tmp_path / "bot.sdf"
        sdf.write_text(
            f'<sdf version="1.7"><model name="bot">{links}</model></sdf>', encoding="utf-8"
        )
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf, urdf_path=urdf),
            collision=CollisionConfig(exclude_links=list(exclude_links)),
        )

        def spawn(seed: ScenarioSeed, _profile: RobotProfile, *, work_dir: Path, **_kwargs):
            gazebo.spawn_from_seed(seed, profile, work_dir=work_dir)

        return spawn

    @staticmethod
    def _collisions_gated(seed: ScenarioSeed) -> ScenarioSeed:
        return seed.model_copy(
            update={"gates": GateConfig(goal_reached=True, collisions=GateMaxInt(max=0))}
        )

    def test_a_robot_with_no_collision_shape_is_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The robot file the run was given lacks the shape a contact sensor needs."""
        _mock_all_adapters["spawn_from_seed"].side_effect = self._custom_robot_spawn(
            tmp_path, '<link name="base_link"/>'
        )

        result = run_scenario(self._collisions_gated(sample_seed), work_dir=tmp_path / "work")

        assert result.status == "error"
        assert result.error_kind == "config"
        assert 'type="ConfigError"' in generate_junit_xml([result])
        assert str(tmp_path / "bot.urdf") in result.error_message
        assert "<collision>" in result.error_message

    def test_excluding_every_link_with_a_collision_shape_is_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["spawn_from_seed"].side_effect = self._custom_robot_spawn(
            tmp_path,
            '<link name="base_link"><collision name="body"/></link>',
            exclude_links=("base_link",),
        )

        result = run_scenario(self._collisions_gated(sample_seed), work_dir=tmp_path / "work")

        assert result.status == "error"
        assert result.error_kind == "config"
        assert "robot.contact_exclude_links" in result.error_message

    def test_a_patched_robot_file_that_cannot_be_written_is_infrastructure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["spawn_from_seed"].side_effect = gazebo.ContactSensorInjectionError(
            "contact sensor injection: could not write the patched SDF to /tmp/ss_test "
            "([Errno 28] No space left on device)"
        )

        result = run_scenario(self._collisions_gated(sample_seed), work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "infrastructure"


class TestDrivePreflight:
    """Custom (BYOS) robots get a drive preflight after spawn."""

    @staticmethod
    def _custom_config(**robot_kwargs) -> ProjectConfig:
        return ProjectConfig(robot=ConfigRobotConfig(model="custom", **robot_kwargs))

    @staticmethod
    def _custom_profile():
        return BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].model_copy(
            update={"model_name": "custom"}
        )

    def _run_custom(
        self,
        seed: ScenarioSeed,
        work_dir: Path,
        *,
        outcome: DrivePreflightOutcome | None = None,
        side_effect: Exception | None = None,
        config: ProjectConfig | None = None,
    ) -> tuple[ScenarioResult, MagicMock]:
        with (
            patch(
                "simsentry.runner.materialize_custom_profile",
                return_value=self._custom_profile(),
            ),
            patch(
                "simsentry.runner.probe_drive",
                return_value=outcome,
                side_effect=side_effect,
            ) as m_probe,
        ):
            result = run_scenario(
                seed,
                work_dir=work_dir,
                project_config=config if config is not None else self._custom_config(),
            )
        return result, m_probe

    def test_runs_for_custom_robot(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="forward +0.020 m")
        result, m_probe = self._run_custom(sample_seed, tmp_path, outcome=ok)

        assert result.status == "passed"
        phases = result.phases_completed
        assert "drive_preflight" in phases
        assert phases.index("drive_preflight") == phases.index("spawn_robot") + 1
        m_probe.assert_called_once()
        # The probe receives the scenario's wall deadline; truncating the
        # nudge window is the probe's job, not the call site's.
        assert m_probe.call_args.kwargs["wall_deadline"] > time.monotonic()
        assert "max_duration_s" not in m_probe.call_args.kwargs

    def test_skipped_for_builtin_robot(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        holds: list[object] = []

        class _Recording(HeldStop):
            def hold(self, publisher: object, end: object) -> None:
                holds.append(publisher)
                super().hold(publisher, end)  # type: ignore[arg-type]

        with (
            patch("simsentry.runner.probe_drive") as m_probe,
            patch("simsentry.runner.HeldStop", _Recording),
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        m_probe.assert_not_called()
        assert "drive_preflight" not in result.phases_completed
        assert holds == []

    def test_zero_publisher_is_held_until_the_goal_is_sent(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ended: list[str] = []
        ended_by_phase: list[list[str]] = []

        def probe(**kwargs: object) -> DrivePreflightOutcome:
            kwargs["held_stop"].hold("zero", ended.append)  # type: ignore[attr-defined]
            return DrivePreflightOutcome(ok=True, message="forward +0.020 m")

        def goal(*_args: object, **_kwargs: object) -> object:
            ended_by_phase.append(list(ended))
            return DEFAULT

        _mock_all_adapters["send_nav_goal"].side_effect = goal
        _mock_all_adapters["launch_nav2"].side_effect = lambda *_a, **_kw: (
            ended_by_phase.append(list(ended)) or DEFAULT
        )
        result, _m_probe = self._run_custom(sample_seed, tmp_path, side_effect=probe)  # type: ignore[arg-type]

        assert result.status == "passed"
        assert ended_by_phase == [[], ["zero"]]
        assert ended == ["zero"]

    def test_zero_publisher_ends_when_the_run_ends_before_the_goal(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ended: list[str] = []

        def probe(**kwargs: object) -> DrivePreflightOutcome:
            kwargs["held_stop"].hold("zero", ended.append)  # type: ignore[attr-defined]
            return DrivePreflightOutcome(ok=True, message="forward +0.020 m")

        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("bringup failed")
        result, _m_probe = self._run_custom(sample_seed, tmp_path, side_effect=probe)  # type: ignore[arg-type]

        assert result.status == "error"
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        assert ended == ["zero"]

    def test_failure_errors_before_nav_stack(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        bad = DrivePreflightOutcome(
            ok=False,
            message="odom moved -0.050 m against a forward /cmd_vel command",
        )
        result, _m_probe = self._run_custom(sample_seed, tmp_path, outcome=bad)

        assert result.status == "error"
        assert "Drive preflight failed" in (result.error_message or "")
        assert result.error_kind == "robot_refused"
        assert bad.message in (result.error_message or "")
        assert "spawn_robot" in result.phases_completed
        assert "drive_preflight" not in result.phases_completed
        assert "cleanup" in result.phases_completed
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()
        _mock_all_adapters["launch_nav2"].assert_not_called()
        _mock_all_adapters["kill_gazebo"].assert_called_once()

    def test_a_probe_whose_simulator_stood_still_is_not_the_robots_failure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        stopped = DrivePreflightOutcome(
            ok=False,
            simulator_stopped=True,
            message=(
                "simulator_stopped: the simulation clock, read from /clock, did not advance for "
                "121 s while the run waited for the drive probe's first /odom message."
            ),
        )
        result, _m_probe = self._run_custom(sample_seed, tmp_path, outcome=stopped)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SIMULATOR_STOPPED_STATUS
        assert result.error_message == stopped.message
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_probe_whose_readers_received_nothing_is_not_the_robots_failure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        silent = DrivePreflightOutcome(
            ok=False,
            readers_silent=True,
            message=(
                "topic_readers_silent: the run waited 60 s for the drive probe's first /odom "
                "message and received nothing. A second subscriber, started on /clock, received no "
                "message in 120 s."
            ),
        )
        result, _m_probe = self._run_custom(sample_seed, tmp_path, outcome=silent)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == TOPIC_READERS_SILENT_STATUS
        assert result.error_message == silent.message
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_the_probe_reads_the_runs_clock_and_its_time_past_the_limit_leaves_the_budget(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        first_odom = _first_samples([], wall_s=91.0, sim_s=3.0, past_limit_s=31.0).record
        passed = DrivePreflightOutcome(ok=True, message="forward +0.020 m", sim_waits=[first_odom])

        with patch.object(
            SetupBudget, "exclude", autospec=True, side_effect=SetupBudget.exclude
        ) as m_exclude:
            result, m_probe = self._run_custom(sample_seed, tmp_path, outcome=passed)

        assert result.status == "passed"
        assert (
            m_probe.call_args.kwargs["progress"]
            is _mock_all_adapters["SimClockMonitor"].return_value
        )
        assert 31.0 in [call.args[1] for call in m_exclude.call_args_list]

    def test_budget_exhausted_before_preflight_is_timeout(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        # The spawn consumes the whole 1 s wall budget, so the boundary
        # check must report a timeout without ever probing the drivetrain.
        def slow_spawn(*args: object, **kwargs: object) -> bool:
            time.sleep(1.2)
            return True

        _mock_all_adapters["spawn_from_seed"].side_effect = slow_spawn
        with (
            patch(
                "simsentry.runner.materialize_custom_profile",
                return_value=self._custom_profile(),
            ),
            patch("simsentry.runner.probe_drive") as m_probe,
        ):
            result = run_scenario(
                sample_seed,
                work_dir=tmp_path,
                project_config=self._custom_config(),
                timeout_override_s=1,
            )

        assert result.status == "timeout"
        assert "before drive preflight" in (result.error_message or "")
        m_probe.assert_not_called()
        assert "drive_preflight" not in result.phases_completed
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_timed_out_probe_is_timeout_not_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        expired = DrivePreflightOutcome(
            ok=False,
            timed_out=True,
            message="the scenario's wall-clock budget expired before the /cmd_vel nudge",
        )
        result, _m_probe = self._run_custom(sample_seed, tmp_path, outcome=expired)

        assert result.status == "timeout"
        assert result.error_message == (
            f"Wall-clock budget exhausted during drive preflight: {expired.message}"
        )
        assert "drive_preflight" not in result.phases_completed
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_timed_out_probe_names_where_the_budget_went(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        def engine(*_args: object, **_kwargs: object) -> MagicMock:
            fake_clock.advance(212.0)
            return _mock_all_adapters["gz_proc"]

        def probe(**kwargs: object) -> DrivePreflightOutcome:
            fake_clock.advance(float(kwargs["wall_deadline"]) - fake_clock.now)  # type: ignore[arg-type]
            return DrivePreflightOutcome(
                ok=False,
                timed_out=True,
                message="the scenario's wall-clock budget expired while waiting for the first "
                "/odom sample: no drivetrain verdict",
            )

        _mock_all_adapters["launch_gazebo_headless"].side_effect = engine
        with (
            patch(
                "simsentry.runner.materialize_custom_profile",
                return_value=self._custom_profile(),
            ),
            patch("simsentry.runner.probe_drive", side_effect=probe),
        ):
            result = run_scenario(
                sample_seed,
                work_dir=tmp_path,
                timeout_override_s=240,
                project_config=self._custom_config(),
            )

        assert result.status == "timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted during drive preflight: the scenario's wall-clock "
            "budget expired while waiting for the first /odom sample: no drivetrain verdict. "
            "This wait had 28 s, all that was left of the scenario's 240 s wall-clock budget "
            "(engine launch 212 s)."
        )

    def test_probe_exception_is_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result, _m_probe = self._run_custom(
            sample_seed, tmp_path, side_effect=RuntimeError("echo binary missing")
        )

        assert result.status == "error"
        assert "Drive preflight failed: echo binary missing" in (result.error_message or "")
        assert result.error_kind == "infrastructure"
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_probe_reader_that_exited_is_infrastructure_with_its_exit(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        exit_text = 'the /odom subscriber exited with code 1 after printing "xmlrpc.client.Fault"'
        result, _m_probe = self._run_custom(
            sample_seed, tmp_path, side_effect=DriveProbeReaderExited(exit_text)
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == f"Drive preflight failed: {exit_text}"
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_disabled_by_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result, m_probe = self._run_custom(
            sample_seed, tmp_path, config=self._custom_config(drive_preflight=False)
        )

        assert result.status == "passed"
        m_probe.assert_not_called()
        assert "drive_preflight" not in result.phases_completed

    def test_skipped_when_adapter_self_preflights(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        with patch.object(
            GazeboAdapter,
            "provides_drive_preflight",
            new_callable=PropertyMock,
            return_value=True,
        ):
            result, m_probe = self._run_custom(sample_seed, tmp_path)

        assert result.status == "passed"
        m_probe.assert_not_called()
        assert "drive_preflight" not in result.phases_completed


def _probe_record(**updates: object) -> DriveProbeRecord:
    return DriveProbeRecord(
        baseline_window_s=(10.0, 12.0),
        idle_drift_mps=0.03,
        idle_yaw_drift_radps=0.0,
        forward_command_mps=0.1,
        **updates,
    )


class TestDriveProbeRecord:
    """The drive probe's record reaches the result and meets the launched Nav2 parameters."""

    def test_record_is_compared_with_the_launched_params_and_kept(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="m", record=_probe_record())
        with patch(
            "simsentry.runner.check_first_turn_steps",
            side_effect=lambda record, path, label: record.model_copy(
                update={"turn_step_conflict": "floor above step"}
            ),
        ) as m_check:
            result, m_probe = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=ok)

        assert result.status == "passed"
        assert result.drive_probe is not None
        assert result.drive_probe.idle_drift_mps == 0.03
        assert result.drive_probe.turn_step_conflict == "floor above step"
        assert m_check.call_args.args[1] == tmp_path / "nav2_params.yaml"
        assert m_check.call_args.kwargs["label"] == sample_seed.id
        assert m_probe.call_args.kwargs["work_dir"] == tmp_path
        assert m_probe.call_args.kwargs["drive_state"] is not None

    def test_failed_probe_keeps_what_it_measured(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        bad = DrivePreflightOutcome(ok=False, message="held", record=_probe_record())
        result, _ = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=bad)

        assert result.status == "error"
        assert result.drive_probe == _probe_record()

    def test_builtin_robot_records_no_probe(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path)
        assert result.drive_probe is None

    def test_probed_run_gives_amcl_the_measured_pose(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="m", record=_probe_record())
        result, _ = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=ok)

        assert result.status == "passed"
        assert _mock_all_adapters["read_robot_pose"].call_count == 1
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["initial_pose"] == _READ_POSE
        wait = _mock_all_adapters["wait_for_localization"].call_args.kwargs
        assert (wait["x"], wait["y"], wait["yaw"]) == _READ_POSE

    def test_a_failed_pose_read_is_an_infrastructure_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="m", record=_probe_record())
        _mock_all_adapters["read_robot_pose"].return_value = None
        with patch("simsentry.adapters.drive_preflight.time.sleep") as m_sleep:
            result, _ = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=ok)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == START_POSE_READ_FAILED
        assert result.drive_probe == _probe_record()
        assert _mock_all_adapters["read_robot_pose"].call_count == 3
        assert m_sleep.call_count == 2
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_pose_reader_that_exits_is_named_in_the_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="m", record=_probe_record())
        exited = 'the /odom subscriber exited with code 1 after printing "RuntimeError: no domain"'
        _mock_all_adapters["read_robot_pose"].side_effect = RuntimeError(exited)
        with patch("simsentry.adapters.drive_preflight.time.sleep"):
            result, _ = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=ok)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == f"{START_POSE_READ_FAILED}. The last read failed: {exited}"
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_gazebo_runs_probe_streams_ask_no_ros2_daemon(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        ok = DrivePreflightOutcome(ok=True, message="m", record=_probe_record())
        _, m_probe = TestDrivePreflight()._run_custom(sample_seed, tmp_path, outcome=ok)

        assert m_probe.call_args.kwargs["use_daemon"] is False

    def test_builtin_robot_keeps_the_seed_start(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        result = run_scenario(sample_seed, work_dir=tmp_path)
        start = sample_seed.actors_robot.start

        assert result.status == "passed"
        _mock_all_adapters["read_robot_pose"].assert_not_called()
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["initial_pose"] == (
            start.x,
            start.y,
            start.yaw,
        )
        wait = _mock_all_adapters["wait_for_localization"].call_args.kwargs
        assert (wait["x"], wait["y"], wait["yaw"]) == (start.x, start.y, start.yaw)

    def test_a_custom_robot_with_the_probe_off_keeps_the_seed_start(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        probe = TestDrivePreflight()
        result, _ = probe._run_custom(
            sample_seed, tmp_path, config=probe._custom_config(drive_preflight=False)
        )
        start = sample_seed.actors_robot.start

        assert result.status == "passed"
        _mock_all_adapters["read_robot_pose"].assert_not_called()
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["initial_pose"] == (
            start.x,
            start.y,
            start.yaw,
        )

    def test_an_adapter_probe_reads_the_adapter_pose(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()
        inst.read_robot_pose.return_value = (0.4, 0.2, -0.05)

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "passed"
        assert _mock_all_adapters["launch_nav2"].call_args.kwargs["initial_pose"] == (
            0.4,
            0.2,
            -0.05,
        )
        wait = _mock_all_adapters["wait_for_localization"].call_args.kwargs
        assert (wait["x"], wait["y"], wait["yaw"]) == (0.4, 0.2, -0.05)

    def test_adapter_record_reaches_a_spawn_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()
        inst.spawn_robot.side_effect = RuntimeError("Bridge preflight failed: held")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.drive_probe == _probe_record()

    def test_a_spawn_the_adapter_refuses_for_the_robot_is_robot_refused(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.spawn_robot.side_effect = RobotRefusedError(
            "Robot placement failed: base_link tipped 111 degrees while settling"
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "robot_refused"
        assert result.error_message == (
            "Robot spawn failed: Robot placement failed: base_link tipped 111 degrees "
            "while settling"
        )

    def test_a_spawn_whose_simulator_stood_still_is_not_the_robots_failure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.spawn_robot.side_effect = SimulatorStoppedError(
            "simulator_stopped: the simulation clock, read from its step loop, did not advance "
            "for 121 s while the run waited for a message on /odom."
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SIMULATOR_STOPPED_STATUS
        assert result.error_message == str(inst.spawn_robot.side_effect)

    def test_a_spawn_whose_readers_received_nothing_is_not_the_robots_failure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.spawn_robot.side_effect = TopicReadersSilentError(
            "topic_readers_silent: the run waited 10 s for a message on /odom and received "
            "nothing, and a second subscriber, started on /clock, received no message in 120 s."
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == TOPIC_READERS_SILENT_STATUS
        assert result.error_message == str(inst.spawn_robot.side_effect)

    def test_a_spawn_probe_past_the_setup_budget_is_a_timeout(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()
        inst.spawn_robot.side_effect = DrivePreflightTimeout(
            "the scenario's wall-clock budget expired while measuring the robot at rest: "
            "no drivetrain verdict"
        )

        before = time.monotonic()
        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "timeout"
        assert result.error_kind == "setup_timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted during drive preflight: the scenario's wall-clock budget "
            "expired while measuring the robot at rest: no drivetrain verdict"
        )
        assert result.drive_probe == _probe_record()
        assert "spawn_robot" not in result.phases_completed
        deadline = inst.spawn_robot.call_args.kwargs["wall_deadline"]
        budget = sample_seed.constraints.max_runtime_s
        assert before < deadline <= time.monotonic() + budget

    def test_a_spawn_probe_past_the_budget_names_where_it_went(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.launch_engine.side_effect = lambda *_a, **_kw: fake_clock.advance(200.0)

        def spawn(*_args: object, wall_deadline: float, **_kwargs: object) -> None:
            fake_clock.advance(wall_deadline - fake_clock.now)
            raise DrivePreflightTimeout(
                "the scenario's wall-clock budget expired while measuring the robot at rest: "
                "no drivetrain verdict"
            )

        inst.spawn_robot.side_effect = spawn
        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(
                sample_seed, engine="isaac", work_dir=tmp_path, timeout_override_s=240
            )

        assert result.status == "timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted during drive preflight: the scenario's wall-clock budget "
            "expired while measuring the robot at rest: no drivetrain verdict. This wait had "
            "40 s, all that was left of the scenario's 240 s wall-clock budget (engine launch "
            "200 s)."
        )

    def test_adapter_record_meets_the_launched_params(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()

        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=cls),
            patch(
                "simsentry.runner.check_first_turn_steps",
                side_effect=lambda record, path, label: record.model_copy(
                    update={"first_turn_step_notes": ["compared"]}
                ),
            ),
        ):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.drive_probe is not None
        assert result.drive_probe.first_turn_step_notes == ["compared"]

    def test_result_with_metrics_records_the_start_offset(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()
        _mock_all_adapters["mock_snapshot"].ground_truth_speed_track = [
            (40.5, 1.0, 1.9, 0.5, 0.0),
            (40.517, 1.1, 1.9, 0.5, 0.1),
        ]

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.drive_probe is not None
        assert result.drive_probe.start_offset == StartOffset(
            distance_m=5.0, heading_rad=0.5, stamp_s=40.5
        )

    def test_error_before_measurement_records_no_start_offset(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.drive_probe_record = _probe_record()
        inst.spawn_robot.side_effect = RuntimeError("Bridge preflight failed: held")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.drive_probe is not None
        assert result.drive_probe.start_offset is None


class TestRobotAssetRead:
    """On Isaac, Phase 6 reads the robot's model, bounded by the setup budget, before the spawn."""

    def test_the_read_gets_the_setup_deadline_before_the_spawn(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        order: list[str] = []
        inst.read_robot_asset.side_effect = lambda **_kw: order.append("read")
        inst.spawn_robot.side_effect = lambda *_a, **_kw: order.append("spawn")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "passed"
        assert order == ["read", "spawn"]
        read_deadline = inst.read_robot_asset.call_args.kwargs["wall_deadline"]
        assert read_deadline == inst.spawn_robot.call_args.kwargs["wall_deadline"]
        phases = result.phases_completed
        assert phases.index("read_robot_asset") == phases.index("spawn_robot") - 1

    def test_a_read_that_fails_is_the_hosts_error_and_spawns_nothing(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.read_robot_asset.side_effect = RuntimeError(
            "Reading the robot USD https://a/r.usd did not finish in 280 s"
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == (
            "Robot spawn failed: Reading the robot USD https://a/r.usd did not finish in 280 s"
        )
        inst.spawn_robot.assert_not_called()
        assert "read_robot_asset" not in result.phases_completed

    def test_a_model_the_server_does_not_have_is_robot_refused(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.read_robot_asset.side_effect = RobotRefusedError(
            "Robot USD did not load: https://a/r.usd does not exist."
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "robot_refused"
        inst.spawn_robot.assert_not_called()

    def test_a_read_that_uses_the_budget_names_itself_before_the_spawn(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.launch_engine.side_effect = lambda *_a, **_kw: fake_clock.advance(200.0)
        inst.read_robot_asset.side_effect = lambda *, wall_deadline: fake_clock.advance(
            wall_deadline - fake_clock.now
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(
                sample_seed, engine="isaac", work_dir=tmp_path, timeout_override_s=240
            )

        assert result.status == "timeout"
        assert result.error_kind == "setup_timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted before robot spawn. The setup phases used all of the "
            "scenario's 240 s wall-clock budget (engine launch 200 s, robot asset read 40 s)."
        )
        inst.spawn_robot.assert_not_called()

    def test_gazebo_reads_nothing_so_a_spent_budget_names_the_spawn(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        fake_clock: "_FakeClock",
    ) -> None:
        def engine(*_args: object, **_kwargs: object) -> MagicMock:
            fake_clock.advance(240.0)
            return _mock_all_adapters["gz_proc"]

        _mock_all_adapters["launch_gazebo_headless"].side_effect = engine

        with patch.object(GazeboAdapter, "read_robot_asset") as read:
            result = run_scenario(sample_seed, work_dir=tmp_path, timeout_override_s=240)

        read.assert_not_called()
        assert result.status == "timeout"
        assert result.error_kind == "setup_timeout"
        assert result.error_message == (
            "Wall-clock budget exhausted before robot spawn. The setup phases used all of the "
            "scenario's 240 s wall-clock budget (engine launch 240 s)."
        )
        assert "read_robot_asset" not in result.phases_completed
        _mock_all_adapters["spawn_from_seed"].assert_not_called()


class TestRobotStatePublisherFailure:
    """robot_state_publisher dies during Phase 7 → error, earlier procs cleaned up."""

    def test_status_error_and_gazebo_cleaned(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_robot_state_publisher"].side_effect = RuntimeError(
            "robot_state_publisher crashed"
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "robot_state_publisher" in (result.error_message or "")
        assert "spawn_robot" in result.phases_completed
        assert "robot_state_publisher" not in result.phases_completed
        assert "cleanup" in result.phases_completed
        _mock_all_adapters["kill_gazebo"].assert_called_once()
        _mock_all_adapters["kill_nav2"].assert_not_called()


class TestNav2LaunchFailure:
    """Nav2 crashes during Phase 8 → error, earlier procs still cleaned up."""

    def test_all_earlier_procs_cleaned(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The engine and robot_state_publisher are torn down; Nav2 never started."""
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("Nav2 died")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "Nav2 launch failed" in (result.error_message or "")
        _mock_all_adapters["kill_gazebo"].assert_called_once()
        _mock_all_adapters["kill_robot_state_publisher"].assert_called_once()
        _mock_all_adapters["kill_nav2"].assert_not_called()


class _FakeClock:
    """A monotonic clock that moves only when a test advances it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    """Replace the runner's clock, so a phase takes exactly the time a test gives it."""
    clock = _FakeClock()
    monkeypatch.setattr(
        "simsentry.runner.time",
        type(
            "_Time",
            (),
            {"monotonic": staticmethod(lambda: clock.now), "sleep": staticmethod(lambda _s: None)},
        ),
    )
    return clock


class TestSetupBudget:
    """The setup budget hands each wait what is left and says where the rest went."""

    def test_wait_is_given_what_is_left(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(240)
        fake_clock.advance(212.4)
        assert budget.wait().timeout_s == 27
        assert budget.wait(15).timeout_s == 15
        fake_clock.advance(27.3)
        assert budget.wait().timeout_s == 1

    def test_describe_names_each_phase_that_took_a_second(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(240)
        for phase, seconds in (
            ("load_seed", 0.01),
            ("generate_world", 0.3),
            ("launch_engine", 212.2),
            ("spawn_robot", 2.0),
            ("keepout_filter_servers", 3.0),
            ("speed_filter_servers", 2.0),
            ("wait_localization", 4.0),
        ):
            fake_clock.advance(seconds)
            budget.phase_done(phase)
        assert budget.describe() == (
            "the scenario's 240 s wall-clock budget (engine launch 212 s, robot spawn 2 s, "
            "costmap filter servers 5 s, localization wait 4 s)"
        )

    def test_describe_with_no_phase_names_the_budget_alone(self, fake_clock: _FakeClock) -> None:
        assert SetupBudget(90).describe() == "the scenario's 90 s wall-clock budget"

    def test_exclude_moves_the_deadline_and_the_next_phase_is_timed_without_it(
        self, fake_clock: _FakeClock
    ) -> None:
        budget = SetupBudget(240)
        fake_clock.advance(3.0)
        budget.phase_done("generate_world")
        fake_clock.advance(190.0)
        assert budget.exclude(188.0) == 188.0
        fake_clock.advance(2.0)
        budget.phase_done("launch_engine")
        assert budget.wait().timeout_s == 240 - 3 - 2 - 2
        assert budget.describe() == (
            "the scenario's 240 s wall-clock budget (world generation 3 s, engine launch 4 s)"
        )

    def test_excluded_time_moves_the_deadline_and_is_named_nowhere(
        self, fake_clock: _FakeClock
    ) -> None:
        budget = SetupBudget(240)
        fake_clock.advance(0.5)
        budget.phase_done("load_seed")
        fake_clock.advance(158.5)
        assert budget.exclude_elapsed() == pytest.approx(158.5)
        fake_clock.advance(2.0)
        budget.phase_done("generate_world")
        assert budget.wait().timeout_s == 237
        assert budget.phases == ["load_seed", "generate_world"]
        assert budget.describe() == "the scenario's 240 s wall-clock budget (world generation 2 s)"

    def test_phases_lists_every_phase_in_order(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(240)
        for phase in ("load_seed", "launch_engine", "keepout_filter_servers", "launch_nav2"):
            budget.phase_done(phase)
        assert budget.phases == [
            "load_seed",
            "launch_engine",
            "keepout_filter_servers",
            "launch_nav2",
        ]

    def test_a_shared_setup_names_the_batch_and_its_steps(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(300, owner="batch")
        for phase, seconds in (
            ("launch_engine", 12.0),
            ("spawn_robot", 20.0),
            ("warm_lidar", 40.0),
            ("start_scan_converters", 2.0),
            ("build_contact_recorders", 0.2),
            ("build_actor_drivers", 1.0),
        ):
            fake_clock.advance(seconds)
            budget.phase_done(phase)
        assert budget.exhausted_text("the bridge preflight") == (
            "Wall-clock budget exhausted before the bridge preflight. The setup phases used all "
            "of the batch's 300 s wall-clock budget (engine launch 12 s, robot spawn 20 s, "
            "lidar warmup 40 s, scan converters 2 s, actor drivers 1 s)."
        )

    def test_a_wait_the_budget_cut_short_says_so_on_its_first_line(
        self, fake_clock: _FakeClock
    ) -> None:
        budget = SetupBudget(240)
        fake_clock.advance(212.0)
        budget.phase_done("launch_engine")
        wait = budget.wait()
        fake_clock.advance(wait.timeout_s)
        assert wait.explain("Nav2 nodes did not reach 'active'.\nOutput tail:\n(empty)") == (
            "Nav2 nodes did not reach 'active'. This wait had 28 s, all that was left of "
            "the scenario's 240 s wall-clock budget (engine launch 212 s).\nOutput tail:\n(empty)"
        )

    def test_a_first_line_with_no_period_gets_one(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(40)
        fake_clock.advance(15.0)
        wait = budget.wait(30)
        fake_clock.advance(25.0)
        assert wait.explain("the actor driver wrote no actor pose within 25 s") == (
            "the actor driver wrote no actor pose within 25 s. This wait had 25 s, all that "
            "was left of the scenario's 40 s wall-clock budget."
        )

    def test_a_wait_that_ended_early_keeps_its_text(self, fake_clock: _FakeClock) -> None:
        budget = SetupBudget(240)
        wait = budget.wait()
        fake_clock.advance(5.0)
        assert wait.budget_note() is None
        assert wait.explain("Nav2 launch exited prematurely with code 1") == (
            "Nav2 launch exited prematurely with code 1"
        )

    def test_a_wait_its_own_limit_ended_keeps_its_text(self, fake_clock: _FakeClock) -> None:
        wait = SetupBudget(240).wait(15)
        fake_clock.advance(15.0)
        assert wait.budget_note() is None


class TestSetupWaitCutShortInARun:
    """A setup wait the budget cut short names the budget and where it went."""

    def _engine_takes(self, adapters: dict, clock: _FakeClock, seconds: float) -> None:
        def launch(*_args: object, **_kwargs: object) -> MagicMock:
            clock.advance(seconds)
            return adapters["gz_proc"]

        adapters["launch_gazebo_headless"].side_effect = launch

    def test_nav2_wait_names_the_budget_and_the_phase_times(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 212.0)

        def spawn(*_args: object, **_kwargs: object) -> bool:
            fake_clock.advance(2.0)
            return True

        def nav2(**kwargs: object) -> None:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            raise RuntimeError(
                f"Nav2 nodes did not reach 'active' within {kwargs['timeout_s']}s. "
                "Still waiting on: /controller_server, /bt_navigator.\n"
                "Nav2's log is nav2_container.log in the replay bundle.\n"
                "Nav2 output tail:\n(empty)"
            )

        _mock_all_adapters["spawn_from_seed"].side_effect = spawn
        _mock_all_adapters["launch_nav2"].side_effect = nav2

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.status == "error"
        assert result.error_message == (
            "Nav2 launch failed: Nav2 nodes did not reach 'active' within 26s. "
            "Still waiting on: /controller_server, /bt_navigator. This wait had 26 s, all that "
            "was left of the scenario's 240 s wall-clock budget (engine launch 212 s, robot "
            "spawn 2 s).\nNav2's log is nav2_container.log in the replay bundle.\n"
            "Nav2 output tail:\n(empty)"
        )

    def test_nav2_that_exits_early_keeps_its_text(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 212.0)

        def nav2(**_kwargs: object) -> None:
            fake_clock.advance(3.0)
            raise RuntimeError("Nav2 launch exited prematurely with code 1")

        _mock_all_adapters["launch_nav2"].side_effect = nav2

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_message == (
            "Nav2 launch failed: Nav2 launch exited prematurely with code 1"
        )

    @pytest.mark.parametrize(
        ("resource_failure", "kind"),
        [
            (None, "config"),
            ("planner_server: Original error: Resource temporarily unavailable", "infrastructure"),
        ],
    )
    def test_a_bringup_abort_is_typed_by_its_owner(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        fake_clock: _FakeClock,
        resource_failure: str | None,
        kind: str,
    ) -> None:
        _mock_all_adapters["launch_nav2"].side_effect = Nav2BringupAbortedError(
            "Nav2 aborted its bringup", resource_failure=resource_failure
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.status == "error"
        assert result.error_kind == kind
        assert result.error_message == "Nav2 launch failed: Nav2 aborted its bringup"

    def test_a_bringup_abort_after_a_missed_heartbeat_is_the_hosts(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        loss = HeartbeatLoss(
            manager="lifecycle_manager_localization",
            node="amcl",
            timeout_ms=4000,
            count=1,
            line=(
                "lifecycle_manager_localization: CRITICAL FAILURE: SERVER amcl IS DOWN after not "
                "receiving a heartbeat for 4000 ms. Shutting down related nodes."
            ),
            wall_s=1791431755.8,
        )
        _mock_all_adapters["launch_nav2"].side_effect = Nav2BringupAbortedError(
            "Nav2 aborted its bringup", heartbeat_loss=loss
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            f"{NAV2_HEARTBEAT_LOST_STATUS}: Nav2's lifecycle manager received no heartbeat from "
            "amcl for 4000 ms and shut down every node it manages, so the run has no navigation "
            "verdict. The run ended before Nav2 finished its bringup."
        )
        assert result.error_message.endswith(
            f"Nav2: {loss.line}\nNav2 launch failed: Nav2 aborted its bringup"
        )

    def test_a_bringup_abort_with_a_limit_and_a_missed_heartbeat_names_the_heartbeat(
        self,
    ) -> None:
        loss = HeartbeatLoss(
            manager="lifecycle_manager_navigation",
            node="controller_server",
            timeout_ms=4000,
            count=1,
            line="lifecycle_manager_navigation: CRITICAL FAILURE: SERVER controller_server IS DOWN",
            wall_s=1791431755.8,
        )
        exc = Nav2BringupAbortedError(
            "Nav2 aborted its bringup",
            resource_failure="planner_server: Original error: Resource temporarily unavailable",
            heartbeat_loss=loss,
        )

        message, kind, nav_status = nav2_launch_failure(
            exc, "Nav2 launch failed: Nav2 aborted its bringup"
        )

        assert kind == "infrastructure"
        assert nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert message.startswith(f"{NAV2_HEARTBEAT_LOST_STATUS}: ")
        assert message.endswith(f"Nav2: {loss.line}\nNav2 launch failed: Nav2 aborted its bringup")

    def test_a_nav2_that_exits_early_is_infrastructure(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError(
            "Nav2 launch exited prematurely with code 1"
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_kind == "infrastructure"

    def test_rsp_wait_the_budget_set_says_so(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 230.0)

        def rsp(*_args: object, **kwargs: object) -> None:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            raise RuntimeError(
                "robot_state_publisher's transform tree was not read from /tf_static within "
                f"{kwargs['timeout_s']}s while the publisher kept running, so Nav2's costmaps "
                "cannot resolve the robot's frames.\nLog tail:\n(empty)"
            )

        _mock_all_adapters["launch_robot_state_publisher"].side_effect = rsp

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_message == (
            "robot_state_publisher launch failed: robot_state_publisher's transform tree was "
            "not read from /tf_static within 10s while the publisher kept running, so Nav2's "
            "costmaps cannot resolve the robot's frames. This wait had 10 s, all that was left "
            "of the scenario's 240 s wall-clock budget (engine launch 230 s).\nLog tail:\n(empty)"
        )

    def test_rsp_wait_has_the_rest_of_the_budget(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 20.0)

        def rsp(*_args: object, **kwargs: object) -> None:
            assert kwargs["timeout_s"] == 220
            fake_clock.advance(3.0)
            raise RuntimeError(
                "robot_state_publisher exited with code 1 before its /tf_static was read"
            )

        _mock_all_adapters["launch_robot_state_publisher"].side_effect = rsp

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_message == (
            "robot_state_publisher launch failed: robot_state_publisher exited with code 1 "
            "before its /tf_static was read"
        )

    def test_filter_wait_the_budget_set_says_so(
        self, zone_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 235.0)

        def servers(kind: CostmapFilterKind, **kwargs: object) -> None:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            raise CostmapFilterActivationTimeoutError(
                f"Keepout filter servers did not reach 'active' within {kwargs['timeout_s']} s. "
                "Still waiting on: keepout mask server."
            )

        _mock_all_adapters["launch_costmap_filter_servers"].side_effect = servers

        result = run_scenario(zone_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_message == (
            "keepout_filter_activation_failed: Keepout filter servers did not reach 'active' "
            "within 5 s. Still waiting on: keepout mask server. The seed's forbidden zones never "
            "reached Nav2, so the run was not started. This wait had 5 s, all that was left of "
            "the scenario's 240 s wall-clock budget (engine launch 235 s)."
        )

    def test_localization_wait_the_budget_set_records_the_note(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 200.0)

        def nav2(**_kwargs: object) -> MagicMock:
            fake_clock.advance(35.0)
            return _mock_all_adapters["nav2_proc"]

        def localize(**kwargs: object) -> LocalizationWait:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            return LocalizationWait(confirmed=False, timeout_s=float(kwargs["timeout_s"]))  # type: ignore[arg-type]

        _mock_all_adapters["launch_nav2"].side_effect = nav2
        _mock_all_adapters["wait_for_localization"].side_effect = localize

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.localization_wait is not None
        assert result.localization_wait.describe() == (
            "AMCL published no pose within 5s, so the goal was sent without a confirmed "
            "localization. This wait had 5 s, all that was left of the scenario's 240 s "
            "wall-clock budget (engine launch 200 s, Nav2 launch 35 s)."
        )

    def test_world_generation_wait_the_budget_set_says_so(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        fake_clock: _FakeClock,
        tmp_path: Path,
    ) -> None:
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        def generate(*_args: object, **kwargs: object) -> None:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            raise RuntimeError(f"USD world subprocess timed out after {kwargs['timeout_s']}s.")

        inst.generate_world.side_effect = generate

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac", timeout_override_s=240)

        assert result.error_message == (
            "World generation failed: USD world subprocess timed out after 240s. This wait "
            "had 240 s, all that was left of the scenario's 240 s wall-clock budget."
        )

    def test_engine_launch_wait_the_budget_set_says_so_on_its_first_line(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, fake_clock: _FakeClock
    ) -> None:
        def slow_map(*_args: object, **_kwargs: object) -> object:
            fake_clock.advance(100.0)
            return DEFAULT

        def launch(*_args: object, **kwargs: object) -> None:
            fake_clock.advance(float(kwargs["timeout_s"]))  # type: ignore[arg-type]
            raise RuntimeError(
                f"Gazebo did not expose /spawn_entity within {kwargs['timeout_s']}s.\n"
                "Log tail:\n(empty)"
            )

        _mock_all_adapters["generate_map"].side_effect = slow_map
        _mock_all_adapters["launch_gazebo_headless"].side_effect = launch

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), timeout_override_s=240)

        assert result.error_message == (
            "Engine launch failed: Gazebo did not expose /spawn_entity within 140s. This wait "
            "had 140 s, all that was left of the scenario's 240 s wall-clock budget "
            "(map generation 100 s).\nLog tail:\n(empty)"
        )

    def test_actor_driver_wait_the_budget_set_says_so(
        self, _mock_all_adapters: dict, fake_clock: _FakeClock, tmp_path: Path
    ) -> None:
        self._engine_takes(_mock_all_adapters, fake_clock, 215.0)
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242

        def poll() -> None:
            fake_clock.advance(1.0)

        proc.poll.side_effect = poll

        with TestPhase12ActorDriver._patch_driver(proc, MagicMock(), writes_ready_file=False):
            result = run_scenario(_actor_seed(), work_dir=tmp_path, timeout_override_s=240)

        assert result.error_message == (
            "Actor driver start failed: the actor driver wrote no actor pose within 25 s. "
            "This wait had 25 s, all that was left of the scenario's 240 s wall-clock budget "
            "(engine launch 215 s)."
        )


class TestNavAborted:
    """Nav2 reports 'aborted' → status='failed'."""

    def test_aborted_is_failed(self, sample_seed: ScenarioSeed, _mock_all_adapters: dict) -> None:
        _mock_all_adapters["send_nav_goal"].return_value = {
            "status": "aborted",
            "duration_s": 8.0,
            "raw_output": "Goal finished with status: ABORTED",
        }
        _mock_all_adapters["evaluate_gates"].return_value = GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.FAILED,
                    expected="true",
                    actual="false (Nav2 aborted)",
                    message="FAIL: Nav2 aborted the goal; no world-frame track was recorded [nav2]",
                ),
            ],
            all_passed=False,
            evaluated=1,
            passed=0,
            failed=1,
            skipped=0,
            summary="0/1 gates passed",
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "failed"
        assert result.goal_reached is False
        assert result.nav_status == "aborted"
        assert result.gate_evaluation is not None
        assert result.gate_evaluation.all_passed is False


class TestTimeoutOverride:
    """CLI timeout override is forwarded to adapter calls as remaining budget."""

    def test_override_used(self, sample_seed: ScenarioSeed, _mock_all_adapters: dict) -> None:
        """The nav goal's wall cap is the extended backstop for the override
        budget, counted from dispatch.

        The deadline that decides the verdict is the sim-time one.
        """
        run_scenario(
            sample_seed,
            timeout_override_s=999,
            work_dir=Path("/tmp/ss_test"),
        )
        _mock_all_adapters["send_nav_goal"].assert_called_once()
        _, kwargs = _mock_all_adapters["send_nav_goal"].call_args
        assert kwargs["timeout_s"] == _nav_wall_backstop_s(999)

    def test_remaining_budget_forwarded_to_nav2(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """launch_nav2 receives a timeout_s from the wall-clock budget."""
        run_scenario(
            sample_seed,
            timeout_override_s=120,
            work_dir=Path("/tmp/ss_test"),
        )
        _mock_all_adapters["launch_nav2"].assert_called_once()
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert 0 < kwargs["timeout_s"] <= 120

    def test_remaining_budget_forwarded_to_rsp(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """launch_robot_state_publisher receives a timeout_s from the budget."""
        run_scenario(
            sample_seed,
            timeout_override_s=120,
            work_dir=Path("/tmp/ss_test"),
        )
        _mock_all_adapters["launch_robot_state_publisher"].assert_called_once()
        _, kwargs = _mock_all_adapters["launch_robot_state_publisher"].call_args
        assert 0 < kwargs["timeout_s"] <= 120

    def test_remaining_budget_forwarded_to_gazebo(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """launch_gazebo_headless receives a timeout_s from the wall-clock
        budget, not the hardcoded 30 s default; a slow gzserver launch
        inside a generous total budget must not be falsely timed out."""
        run_scenario(
            sample_seed,
            timeout_override_s=120,
            work_dir=Path("/tmp/ss_test"),
        )
        _mock_all_adapters["launch_gazebo_headless"].assert_called_once()
        _, kwargs = _mock_all_adapters["launch_gazebo_headless"].call_args
        assert 0 < kwargs["timeout_s"] <= 120

    def test_seed_max_runtime_used_when_no_override(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Without timeout_override_s, the seed's max_runtime_s sets both the
        sim budget and the extended nav wall backstop."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _, kwargs = _mock_all_adapters["send_nav_goal"].call_args
        assert kwargs["timeout_s"] == _nav_wall_backstop_s(60)


class TestSimTimeDeadline:
    """The nav goal uses the sim-time budget streamed from /clock."""

    def _captured_predicate(self, _mock_all_adapters: dict):
        _, kwargs = _mock_all_adapters["send_nav_goal"].call_args
        return kwargs["should_timeout"]

    def test_monitor_rebased_at_goal_dispatch(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The clock origin moves to the moment the goal is dispatched.

        That happens after every setup phase and before the goal goes out, so
        the sim time setup used is reported separately instead of counting
        against the drive.
        """
        monitor = _mock_all_adapters["mock_clock_monitor"]

        def _rebase() -> float:
            _mock_all_adapters["send_nav_goal"].assert_not_called()
            _mock_all_adapters["wait_for_localization"].assert_called_once()
            return 7.3

        monitor.rebase.side_effect = _rebase
        with caplog.at_level(logging.INFO):
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        monitor.rebase.assert_called_once()
        assert "60 sim-seconds from dispatch (setup consumed 7.3)" in caplog.text

    def test_result_records_dispatch_and_drive_on_the_sim_clock(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The dispatch instant and the drive's length are kept in sim seconds.

        Both come from the rebased monitor: the origin the rebase set is
        the instant every sim-time record shares, and the elapsed reading
        once the goal returns is the drive.
        """
        monitor = _mock_all_adapters["mock_clock_monitor"]
        monitor.rebase.return_value = 7.3
        monitor.origin_s.return_value = 61.25
        monitor.sim_elapsed_s.return_value = 36.9
        with caplog.at_level(logging.INFO):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.nav_dispatch_sim_s == 61.25
        assert result.nav_sim_duration_s == 36.9
        assert "Navigation returned after 36.9 sim-seconds" in caplog.text

    def test_no_clock_leaves_the_sim_anchor_unset(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Without a sample at dispatch there is no origin to count the drive from."""
        monitor = _mock_all_adapters["mock_clock_monitor"]
        monitor.sim_elapsed_s.return_value = 12.0
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.nav_dispatch_sim_s is None
        assert result.nav_sim_duration_s is None

    def test_timeout_the_predicate_never_called_is_the_wall_backstop(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A timeout returned without the budget predicate tripping names the action client's outer bound."""
        _mock_all_adapters["send_nav_goal"].return_value = {
            "status": "timeout",
            "duration_s": 12.0,
            "raw_output": "",
        }
        with caplog.at_level(logging.WARNING):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.nav_timeout_reason == "wall_backstop"
        assert "Navigation timed out: wall backstop" in caplog.text

    def test_a_finished_navigation_records_no_timeout_reason(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.nav_timeout_reason is None

    def test_no_clock_warns_at_dispatch(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert "navigation deadline falls back to wall-clock" in caplog.text

    def test_not_rebased_when_setup_fails(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("boom")
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.status == "error"
        _mock_all_adapters["mock_clock_monitor"].rebase.assert_not_called()

    def test_nav_goal_receives_predicate(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        _, kwargs = _mock_all_adapters["send_nav_goal"].call_args
        assert callable(kwargs["should_timeout"])

    def test_predicate_binds_on_sim_budget(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """False below the seed budget (60 s), True at/over it."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        predicate = self._captured_predicate(_mock_all_adapters)
        monitor = _mock_all_adapters["mock_clock_monitor"]

        monitor.sim_elapsed_s.return_value = 59.9
        assert predicate() is False
        monitor.sim_elapsed_s.return_value = 60.0
        assert predicate() is True

    def test_predicate_fires_on_stalled_clock(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """A sim clock that stopped advancing times the scenario out even
        with budget remaining."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        predicate = self._captured_predicate(_mock_all_adapters)
        monitor = _mock_all_adapters["mock_clock_monitor"]

        monitor.sim_elapsed_s.return_value = 10.0
        monitor.stalled.return_value = True
        assert predicate() is True

    def test_predicate_wall_fallback_without_clock(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """With no /clock samples the deadline falls back to the wall clock,
        so it stays False while the wall budget remains."""
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        predicate = self._captured_predicate(_mock_all_adapters)
        monitor = _mock_all_adapters["mock_clock_monitor"]

        monitor.sim_elapsed_s.return_value = None
        # The 60 s wall budget cannot have elapsed inside a mocked run.
        assert predicate() is False

    def test_monitor_started_after_engine_launch_and_stopped(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        monitor = _mock_all_adapters["mock_clock_monitor"]
        monitor.start.assert_called_once()
        monitor.stop.assert_called_once()

    def test_monitor_not_created_when_engine_launch_fails(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["launch_gazebo_headless"].side_effect = RuntimeError("boom")
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.status == "error"
        _mock_all_adapters["SimClockMonitor"].assert_not_called()

    def test_monitor_stopped_when_nav_goal_raises(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The cleanup phase stops the monitor on the nav-goal error path."""
        _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError("goal exploded")
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.status == "error"
        _mock_all_adapters["mock_clock_monitor"].stop.assert_called_once()


class TestPhaseTracking:
    """Phase list accuracy for a successful run."""

    def test_all_phases_recorded(self, sample_seed: ScenarioSeed, _mock_all_adapters: dict) -> None:
        """A successful run records every lifecycle phase.

        There is no separate Xvfb phase. The engine adapter owns the virtual
        display as part of launching the engine.
        """
        result = run_scenario(sample_seed, headless=True, work_dir=Path("/tmp/ss_test"))
        assert result.status == "passed"
        assert "xvfb" not in result.phases_completed
        for phase in [
            "load_seed",
            "generate_world",
            "generate_map",
            "launch_engine",
            "spawn_robot",
            "robot_state_publisher",
            "launch_nav2",
            "wait_localization",
            "start_metrics",
            "send_nav_goal",
            "stop_metrics",
            "wait_result",
            "evaluate_gates",
            "collect_result",
            "cleanup",
        ]:
            assert phase in result.phases_completed

    def test_a_phase_that_does_not_apply_logs_why_and_records_nothing(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A seed with no actors, run without simsentry-pro, skips four phases by name."""
        with (
            patch("simsentry.runner._get_actor_driver_starter", return_value=None),
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
        ):
            result = run_scenario(sample_seed, headless=True, work_dir=Path("/tmp/ss_test"))
        assert result.status == "passed"
        prefix = f"[{sample_seed.id}] Phase "
        for line in [
            "3: Skipping actor injection (the seed has no dynamic actors)",
            "11: Skipping the rosbag recorder (simsentry-pro is not installed)",
            "12: Skipping the actor driver (the seed has no dynamic actors)",
            "14: Skipping the rosbag recorder's shutdown (no rosbag recorder is running)",
        ]:
            assert prefix + line in caplog.messages
        assert not [p for p in result.phases_completed if p.startswith("skip_")]

    def test_every_phase_number_is_logged_once_a_run_passes(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A run that passes logs each of the 18 phase numbers, in order."""
        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            run_scenario(sample_seed, headless=True, work_dir=Path("/tmp/ss_test"))
        numbers = [
            int(m[1])
            for message in caplog.messages
            if (m := re.match(r"\[[^\]]+\] Phase (\d+): ", message)) is not None
        ]
        assert numbers == sorted(numbers)
        assert sorted(set(numbers)) == list(range(1, 19))


class TestRunSuite:
    """run_suite executes seeds sequentially and aggregates results."""

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_collects_all_results(self, sample_seed: ScenarioSeed) -> None:
        seeds = [sample_seed, sample_seed]
        results = run_suite(seeds, headless=True)
        assert len(results) == 2
        assert all(r.status == "passed" for r in results)

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_writes_suite_run_sidecar(self, sample_seed: ScenarioSeed, tmp_path: Path) -> None:
        from simsentry.reports.replay import load_suite_wall_time

        run_suite([sample_seed], headless=True, replay_dir=tmp_path)

        wall = load_suite_wall_time(tmp_path / "replays")
        assert wall is not None
        assert wall >= 0.0

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_suite_names_recorded_in_sidecar(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        from simsentry.reports.replay import load_suite_names

        run_suite(
            [sample_seed],
            headless=True,
            replay_dir=tmp_path,
            suite_names=["starter", "limits"],
        )

        assert load_suite_names(tmp_path / "replays") == ["starter", "limits"]

    def test_sidecar_written_even_on_interrupt(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        from simsentry.reports.replay import load_suite_wall_time

        with patch("simsentry.runner.run_scenario", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                run_suite([sample_seed], headless=True, replay_dir=tmp_path)

        assert load_suite_wall_time(tmp_path / "replays") is not None

    def test_sequential_seeds_share_one_private_work_dir(self, sample_seed: ScenarioSeed) -> None:
        seen: list[Path] = []

        def _fake_run_scenario(seed, **kwargs):
            seen.append(kwargs["work_dir"])
            return ScenarioResult(seed_id=seed.id, status="passed", engine="gazebo")

        with patch("simsentry.runner.run_scenario", side_effect=_fake_run_scenario):
            run_suite([sample_seed, sample_seed], headless=True)

        assert len(seen) == 2
        # One private per-run dir shared across the suite's seeds (per-seed
        # stale-file rotation relies on the shared dir), never a fixed path.
        assert seen[0] == seen[1]
        assert seen[0] is not None
        assert str(seen[0]) != "/tmp/simsentry"

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_mixed_outcomes(self, sample_seed: ScenarioSeed, _mock_all_adapters: dict) -> None:
        """First seed succeeds, second seed's Gazebo fails."""
        call_count = 0
        original_launch = _mock_all_adapters["launch_gazebo_headless"]

        def _launch_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Gazebo crashed on second run")
            return _mock_all_adapters["gz_proc"]

        original_launch.side_effect = _launch_side_effect

        results = run_suite([sample_seed, sample_seed])
        assert results[0].status == "passed"
        assert results[1].status == "error"

    def test_on_result_forwarded_sequentially(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """on_result fires once per seed, in order, on the sequential path."""
        seen: list[tuple[int, str]] = []
        run_suite(
            [sample_seed, sample_seed],
            on_result=lambda idx, r: seen.append((idx, r.status)),
        )
        assert [idx for idx, _ in seen] == [0, 1]
        assert all(status == "passed" for _, status in seen)


class TestRunSuiteParallel:
    """parallel > 1 dispatches through the worker pool.

    The pool is mocked here. Real cross-process determinism is checked in
    the Docker and host runs.
    """

    def test_parallel_routes_to_pool(self, sample_seed: ScenarioSeed) -> None:
        captured: dict = {}

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            captured.update(num_workers=num_workers, worker_fn=worker_fn, payloads=payloads)
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(
                        seed_id=payload["seed"].id,
                        status="passed",
                        engine=payload["engine"],
                    ),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite([sample_seed, sample_seed], parallel=3, engine="gazebo")

        assert captured["num_workers"] == 3
        assert captured["worker_fn"] is _run_scenario_task
        assert [p["seed"].id for p in captured["payloads"]] == [
            sample_seed.id,
            sample_seed.id,
        ]
        assert len(results) == 2
        assert all(r.status == "passed" for r in results)

    def test_single_seed_stays_sequential(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """One seed never spawns the pool, even with parallel > 1."""
        with patch("simsentry.runner.run_pool") as mock_pool:
            results = run_suite([sample_seed], parallel=8)
        mock_pool.assert_not_called()
        assert len(results) == 1

    @staticmethod
    def _passing_pool(payloads, worker_fn, *, on_result, **kwargs):
        for idx, payload in enumerate(payloads):
            on_result(
                idx,
                ScenarioResult(
                    seed_id=payload["seed"].id, status="passed", engine=payload["engine"]
                ),
            )
        return []

    @pytest.mark.parametrize(
        ("seed_count", "shape"), [(2, {"parallel": 2}), (1, {"reps": 2})], ids=["pool", "reps"]
    )
    def test_a_deadlocking_build_is_named_once_before_the_pool(
        self,
        sample_seed: ScenarioSeed,
        caplog: pytest.LogCaptureFixture,
        seed_count: int,
        shape: dict,
    ) -> None:
        """A worker's Phase 8 warning stays in its own files, so the parent names the build."""
        caplog.set_level(logging.WARNING, logger="simsentry.runner")
        build = Tf2Build(tf2=(0, 25, 23), tf2_ros=(0, 25, 23))
        with (
            patch("simsentry.runner.deadlocking_tf2_build", return_value=build),
            patch("simsentry.runner.run_pool", side_effect=self._passing_pool),
        ):
            run_suite([sample_seed] * seed_count, engine="gazebo", **shape)
        assert caplog.text.count(build.warning()) == 1

    def test_another_build_is_not_named_before_the_pool(
        self, sample_seed: ScenarioSeed, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING, logger="simsentry.runner")
        with patch("simsentry.runner.run_pool", side_effect=self._passing_pool):
            run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")
        assert "tf2_ros" not in caplog.text

    def test_payloads_carry_run_kwargs(self, sample_seed: ScenarioSeed) -> None:
        """Each payload forwards the run_scenario kwargs for one seed.

        The worker adds isolation. It is never built into the payload.
        """
        captured: dict = {}

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            captured["payloads"] = payloads
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed"),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [sample_seed, sample_seed],
                parallel=2,
                timeout_override_s=42,
                engine="gazebo",
            )

        p = captured["payloads"][0]
        assert p["timeout_override_s"] == 42
        assert p["engine"] == "gazebo"
        assert "isolation" not in p

    def test_lost_worker_becomes_error(self, sample_seed: ScenarioSeed) -> None:
        """A non-ScenarioResult slot (dead worker) is an error verdict."""

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            on_result(0, RuntimeError("worker died"))
            on_result(
                1,
                ScenarioResult(seed_id=payloads[1]["seed"].id, status="passed"),
            )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite([sample_seed, sample_seed], parallel=2)

        assert results[0].status == "error"
        assert "Worker did not return a result" in results[0].error_message
        assert results[1].status == "passed"

    def test_lost_worker_writes_error_bundle_to_disk(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A dead worker's seed survives into the committed report.

        The dead worker never reached run_scenario's bundle save, so the
        parallel collector writes a stub error bundle instead. A JUnit file
        regenerated from the bundles on disk then still has that testcase,
        rather than dropping a whole seed from the gate.
        """
        seed_a = sample_seed.model_copy(update={"id": "seed-dead"})
        seed_b = sample_seed.model_copy(update={"id": "seed-ok"})

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            # seed_a's worker died (no bundle); seed_b passed (its real worker
            # would have saved its own bundle; not simulated here).
            on_result(0, RuntimeError("worker died"))
            on_result(
                1,
                ScenarioResult(seed_id=payloads[1]["seed"].id, status="passed"),
            )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [seed_a, seed_b],
                parallel=2,
                engine="gazebo",
                replay_dir=tmp_path,
            )

        dead_bundle = tmp_path / "replays" / "seed-dead" / "result.json"
        assert dead_bundle.is_file()
        assert json.loads(dead_bundle.read_text())["status"] == "error"

        # The from-disk report regeneration includes the dead seed's testcase.
        from simsentry.reports.generate import JUNIT, emit_reports

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        xml = (tmp_path / "simsentry_results.xml").read_text()
        assert "seed-dead" in xml
        assert "<error" in xml

    def test_lost_worker_bundle_holds_the_workers_logs(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """The stub bundle holds what the dead worker left, and its text names the exit."""
        worker_dir = tmp_path / "pool" / "worker_1"
        worker_dir.mkdir(parents=True)
        (worker_dir / WORKER_LOG_NAME).write_text("Worker 1 online\n", encoding="utf-8")
        (worker_dir / GZSERVER_LOG_NAME).write_text("gzserver output\n", encoding="utf-8")
        (worker_dir / RUN_LOG_NAME).write_text("Phase 13: Sending nav goal\n", encoding="utf-8")
        lost = WorkerLostError(
            "Worker 1 ended by signal SIGKILL while it ran this scenario, before it "
            "returned a result.",
            worker_id=1,
            exit_code=-9,
            work_dir=worker_dir,
        )

        def _fake_pool(payloads, worker_fn, *, on_result, **kwargs):
            on_result(0, lost)
            on_result(1, ScenarioResult(seed_id=payloads[1]["seed"].id, status="passed"))
            return []

        seed_dead = sample_seed.model_copy(update={"id": "seed-dead"})
        seed_ok = sample_seed.model_copy(update={"id": "seed-ok"})
        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite(
                [seed_dead, seed_ok], parallel=2, engine="gazebo", replay_dir=tmp_path
            )

        assert results[0].error_message == (
            "Worker 1 ended by signal SIGKILL while it ran this scenario, before it returned "
            f"a result. The replay bundle contains the worker's log ({WORKER_LOG_NAME}) and the "
            "logs its processes left."
        )
        bundle = tmp_path / "replays" / "seed-dead"
        assert (bundle / WORKER_LOG_NAME).read_text() == "Worker 1 online\n"
        assert (bundle / GZSERVER_LOG_NAME).is_file()
        assert (bundle / RUN_LOG_NAME).read_text() == "Phase 13: Sending nav goal\n"
        assert json.loads((bundle / "result.json").read_text())["error_kind"] == "infrastructure"

    def _saved_bundle(self, replay_dir: Path, seed_id: str, result: ScenarioResult) -> Path:
        bundle = replay_dir / "replays" / seed_id
        bundle.mkdir(parents=True)
        (bundle / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        (bundle / "world.sdf").write_text("<sdf/>", encoding="utf-8")
        (bundle / GZSERVER_LOG_NAME).write_text("the worker's own copy\n", encoding="utf-8")
        return bundle

    def _run_with_lost(
        self, sample_seed: ScenarioSeed, tmp_path: Path, lost: WorkerLostError, started: str
    ) -> list[ScenarioResult]:
        def _fake_pool(payloads, worker_fn, *, on_result, **kwargs):
            on_result(0, lost)
            on_result(1, ScenarioResult(seed_id="seed-other", status="passed"))
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            return run_suite(
                [sample_seed, sample_seed.model_copy(update={"id": "seed-other"})],
                parallel=2,
                engine="gazebo",
                replay_dir=tmp_path,
                suite_started_at=started,
            )

    def _worker_dir(self, tmp_path: Path) -> Path:
        worker_dir = tmp_path / "pool" / "worker_0"
        worker_dir.mkdir(parents=True)
        (worker_dir / WORKER_LOG_NAME).write_text("Worker 0 online\n", encoding="utf-8")
        (worker_dir / GZSERVER_LOG_NAME).write_text("work folder copy\n", encoding="utf-8")
        return worker_dir

    def test_a_finished_seed_keeps_the_verdict_its_bundle_holds(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A result lost after the worker finished is read back from the bundle it saved."""
        started = "2026-09-23T10:00:00+00:00"
        saved = ScenarioResult(
            seed_id=sample_seed.id, status="failed", engine="gazebo", suite_started_at=started
        )
        bundle = self._saved_bundle(tmp_path, sample_seed.id, saved)
        lost = WorkerLostError(
            "Worker 0 finished this scenario, but ended by signal SIGKILL before its result "
            "reached the pool.",
            worker_id=0,
            exit_code=-9,
            work_dir=self._worker_dir(tmp_path),
            finished=True,
        )

        results = self._run_with_lost(sample_seed, tmp_path, lost, started)

        assert results[0] == saved
        assert ScenarioResult.model_validate_json((bundle / "result.json").read_text()) == saved
        assert (bundle / "world.sdf").is_file()
        assert (bundle / WORKER_LOG_NAME).read_text() == "Worker 0 online\n"

    def test_a_finished_seed_with_an_earlier_runs_bundle_gets_a_stub(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A bundle an earlier run left in the folder is never read as this run's verdict."""
        earlier = ScenarioResult(
            seed_id=sample_seed.id,
            status="passed",
            engine="gazebo",
            suite_started_at="2026-09-22T08:00:00+00:00",
        )
        bundle = self._saved_bundle(tmp_path, sample_seed.id, earlier)
        lost = WorkerLostError(
            "Worker 0 finished this scenario, but ended by signal SIGKILL before its result "
            "reached the pool.",
            worker_id=0,
            exit_code=-9,
            work_dir=self._worker_dir(tmp_path),
            finished=True,
        )

        results = self._run_with_lost(sample_seed, tmp_path, lost, "2026-09-23T10:00:00+00:00")

        assert results[0].status == "error"
        assert results[0].error_message.startswith("Worker 0 finished this scenario, but ")
        assert not (bundle / "world.sdf").exists()
        assert (bundle / GZSERVER_LOG_NAME).read_text() == "work folder copy\n"

    def test_a_stopped_workers_own_bundle_keeps_its_files(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A worker the stall stopped saved its bundle, which takes the pool's error in place."""
        started = "2026-09-23T10:00:00+00:00"
        interrupted = ScenarioResult(
            seed_id=sample_seed.id,
            status="error",
            engine="gazebo",
            suite_started_at=started,
            error_message="Interrupted by SIGTERM before the scenario finished, so there is no verdict.",
            error_kind="interrupted",
        )
        bundle = self._saved_bundle(tmp_path, sample_seed.id, interrupted)
        lost = WorkerLostError(
            "No result arrived for 560 s, so the pool stopped its workers. Worker 0 was running "
            "this scenario and exited with code 0.",
            worker_id=0,
            exit_code=0,
            work_dir=self._worker_dir(tmp_path),
        )

        results = self._run_with_lost(sample_seed, tmp_path, lost, started)

        assert results[0].error_kind == "infrastructure"
        on_disk = ScenarioResult.model_validate_json((bundle / "result.json").read_text())
        assert on_disk == results[0]
        assert json.loads((bundle / "metadata.json").read_text())["status"] == "error"
        assert (bundle / "world.sdf").is_file()
        assert (bundle / GZSERVER_LOG_NAME).read_text() == "the worker's own copy\n"
        assert (bundle / WORKER_LOG_NAME).read_text() == "Worker 0 online\n"


class TestRunSuiteIsaacRouting:
    """On Isaac, every run routes to the Pro suite runner, at any parallel or reps.

    That runner boots the engine in child processes (one per seed and rep at
    parallel 1, distinct seeds packed into one SimulationApp above it), so
    neither the Gazebo process pool nor an in-process run_scenario is used.
    The runner is mocked here. Its real behavior is checked on an Isaac host.
    """

    @staticmethod
    def _capturing_runner(captured: dict):
        def _fake(seeds, **kw):
            captured.update(kw, seeds=seeds)
            results = []
            for i, s in enumerate(seeds):
                r = ScenarioResult(seed_id=s.id, status="passed", engine="isaac")
                results.append(r)
                if kw.get("on_result") is not None:
                    kw["on_result"](i, r)
            return results

        return _fake

    def test_isaac_defaults_route_to_the_suite_runner(self, sample_seed: ScenarioSeed) -> None:
        """A plain --engine isaac suite never runs a seed in this process."""
        captured: dict = {}

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=self._capturing_runner(captured),
            ),
            patch("simsentry.runner.run_pool") as mock_pool,
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            results = run_suite(
                [sample_seed, sample_seed],
                engine="isaac",
                timeout_override_s=99,
            )

        assert captured["n_envs"] == 1
        assert captured["reps"] == 1
        assert captured["headless"] is True
        assert captured["engine"] == "isaac"
        assert captured["timeout_override_s"] == 99
        assert [s.id for s in captured["seeds"]] == [
            sample_seed.id,
            sample_seed.id,
        ]
        assert len(results) == 2
        assert all(r.status == "passed" for r in results)
        mock_pool.assert_not_called()
        mock_scenario.assert_not_called()

    def test_isaac_parallel_routes_with_n_envs(self, sample_seed: ScenarioSeed) -> None:
        captured: dict = {}

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=self._capturing_runner(captured),
            ),
            patch("simsentry.runner.run_pool") as mock_pool,
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            results = run_suite([sample_seed, sample_seed], parallel=4, engine="isaac")

        assert captured["n_envs"] == 4
        assert captured["reps"] == 1
        assert len(results) == 2
        mock_pool.assert_not_called()
        mock_scenario.assert_not_called()

    def test_isaac_reps_route_at_parallel_one(self, sample_seed: ScenarioSeed) -> None:
        """reps>1 alone routes too, one engine boot per rep, worst-of-N per seed."""
        captured: dict = {}

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=self._capturing_runner(captured),
            ),
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            run_suite([sample_seed], parallel=1, reps=3, engine="isaac")

        assert captured["n_envs"] == 1
        assert captured["reps"] == 3
        mock_scenario.assert_not_called()

    def test_isaac_parallel_single_seed_routes(self, sample_seed: ScenarioSeed) -> None:
        """Unlike the Gazebo pool (which needs >1 seed), the Isaac runner takes
        a single seed too; N counts envs, not seeds."""
        captured: dict = {}

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=self._capturing_runner(captured),
            ),
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            results = run_suite([sample_seed], parallel=2, engine="isaac")

        assert captured["n_envs"] == 2
        assert len(results) == 1
        mock_scenario.assert_not_called()

    def test_isaac_gui_routes_at_parallel_one(self, sample_seed: ScenarioSeed) -> None:
        """At parallel 1 each rep is its own engine boot, so a GUI request is
        forwarded instead of refused, one viewer per rep."""
        captured: dict = {}

        with patch(
            "simsentry.runner._get_isaac_suite_runner",
            return_value=self._capturing_runner(captured),
        ):
            run_suite([sample_seed], parallel=1, reps=2, headless=False, engine="isaac")

        assert captured["headless"] is False
        assert captured["reps"] == 2

    def test_isaac_no_pro_falls_back_sequential(self, sample_seed: ScenarioSeed) -> None:
        """No Pro suite runner installed → the sequential loop runs."""
        with (
            patch("simsentry.runner._get_isaac_suite_runner", return_value=None),
            patch(
                "simsentry.runner.run_scenario",
                return_value=ScenarioResult(
                    seed_id=sample_seed.id, status="passed", engine="isaac"
                ),
            ) as mock_scenario,
        ):
            results = run_suite([sample_seed], parallel=2, engine="isaac")

        mock_scenario.assert_called_once()
        assert len(results) == 1
        assert results[0].status == "passed"

    def test_isaac_no_pro_falls_back_at_defaults(self, sample_seed: ScenarioSeed) -> None:
        """Without Pro the sequential loop runs, where run_scenario names the
        missing adapter."""
        with (
            patch("simsentry.runner._get_isaac_suite_runner", return_value=None),
            patch(
                "simsentry.runner.run_scenario",
                return_value=ScenarioResult(
                    seed_id=sample_seed.id, status="error", error_kind="infrastructure"
                ),
            ) as mock_scenario,
        ):
            results = run_suite([sample_seed, sample_seed], engine="isaac")

        assert mock_scenario.call_count == 2
        assert [r.status for r in results] == ["error", "error"]

    def test_gazebo_parallel_ignores_vectorized_hook(self, sample_seed: ScenarioSeed) -> None:
        """Gazebo + parallel uses the process pool, never the Isaac vectorized
        path, even when the hook is present."""

        def _fake_vec(seeds, **kw):
            raise AssertionError("vectorized runner must not run for gazebo")

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed"),
                )
            return []

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=_fake_vec,
            ),
            patch("simsentry.runner.run_pool", side_effect=_fake_pool),
        ):
            results = run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert len(results) == 2
        assert all(r.status == "passed" for r in results)


class TestRunSuiteGazeboReps:
    """Off Isaac, reps > 1 runs each seed R times through the worker pool and
    reduces worst-of-N per seed.

    The pool is mocked here. Real cross-process isolation is checked in the
    Docker and host runs.
    """

    @staticmethod
    def _gate(name: str, status: GateStatus) -> GateResults:
        return GateResults(
            verdicts=[GateVerdict(gate_name=name, status=status, message="x")],
            all_passed=status != GateStatus.FAILED,
            evaluated=0 if status == GateStatus.SKIPPED else 1,
            passed=1 if status == GateStatus.PASSED else 0,
            failed=1 if status == GateStatus.FAILED else 0,
            skipped=1 if status == GateStatus.SKIPPED else 0,
            summary="test",
        )

    def test_reps_route_builds_rxm_tasks(self, sample_seed: ScenarioSeed) -> None:
        """reps>1 on Gazebo runs R×M tasks through the pool and fires on_result
        once per seed aggregate (not once per rep)."""
        captured: dict = {}
        fired: list[tuple[int, str]] = []

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            captured.update(num_workers=num_workers, worker_fn=worker_fn, payloads=payloads)
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(
                        seed_id=payload["seed"].id,
                        status="passed",
                        engine="gazebo",
                    ),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite(
                [sample_seed, sample_seed],
                parallel=2,
                reps=3,
                engine="gazebo",
                on_result=lambda idx, r: fired.append((idx, r.status)),
            )

        assert captured["num_workers"] == 2
        assert captured["worker_fn"] is _run_scenario_task
        assert len(captured["payloads"]) == 6  # 2 seeds × 3 reps
        assert len(fired) == 2  # one aggregate per seed, not per rep
        assert len(results) == 2
        assert all(r.status == "passed" for r in results)

    def test_reps_worst_of_n_catches_flip(self, sample_seed: ScenarioSeed) -> None:
        """One rep failing a safety gate fails the seed's worst-of-N aggregate,
        even when the other reps pass. A single run could miss that failure."""
        rep_results = [
            ScenarioResult(
                seed_id=sample_seed.id,
                status="passed",
                goal_reached=True,
                gate_evaluation=self._gate("min_clearance_m", GateStatus.PASSED),
                engine="gazebo",
            ),
            ScenarioResult(
                seed_id=sample_seed.id,
                status="failed",
                goal_reached=True,
                gate_evaluation=self._gate("min_clearance_m", GateStatus.FAILED),
                engine="gazebo",
            ),
            ScenarioResult(
                seed_id=sample_seed.id,
                status="passed",
                goal_reached=True,
                gate_evaluation=self._gate("min_clearance_m", GateStatus.PASSED),
                engine="gazebo",
            ),
        ]

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            for idx, payload in enumerate(payloads):
                on_result(idx, rep_results[idx])
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite([sample_seed], parallel=1, reps=3, engine="gazebo")

        assert len(results) == 1
        agg = results[0]
        assert agg.status == "failed"
        assert agg.gate_evaluation is not None
        assert agg.gate_evaluation.all_passed is False
        clearance = next(
            v for v in agg.gate_evaluation.verdicts if v.gate_name == "min_clearance_m"
        )
        assert clearance.status == GateStatus.FAILED

    def test_reps_single_seed_runs_all_reps(self, sample_seed: ScenarioSeed) -> None:
        """reps>1 also applies to a single seed, unlike the Gazebo parallel
        pool, which needs more than one seed. Reps count runs, not seeds."""
        captured: dict = {}

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            captured["payloads"] = payloads
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(
                        seed_id=payload["seed"].id,
                        status="passed",
                        engine="gazebo",
                    ),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite([sample_seed], parallel=1, reps=4, engine="gazebo")

        assert len(captured["payloads"]) == 4  # one seed × 4 reps
        assert len(results) == 1
        assert results[0].status == "passed"

    def test_reps_one_stays_sequential(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """reps == 1 never enters the reps pool; the sequential path runs."""
        with patch("simsentry.runner.run_pool") as mock_pool:
            results = run_suite([sample_seed], parallel=1, reps=1, engine="gazebo")
        mock_pool.assert_not_called()
        assert len(results) == 1

    def test_reps_lost_worker_is_error_rep(self, sample_seed: ScenarioSeed) -> None:
        """A dead-worker rep (non-ScenarioResult) becomes an error rep, so the
        worst-of-N aggregate is conservatively an error, never a silent pass."""

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            on_result(
                0,
                ScenarioResult(seed_id=sample_seed.id, status="passed", engine="gazebo"),
            )
            on_result(1, RuntimeError("worker died"))
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite([sample_seed], parallel=1, reps=2, engine="gazebo")

        assert len(results) == 1
        assert results[0].status == "error"
        assert "Worker did not return a result" in (results[0].error_message or "")

    def test_reps_lost_worker_stages_its_logs(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A lost rep's bundle is staged like any rep's, so the aggregate can promote it."""
        worker_dir = tmp_path / "pool" / "worker_0"
        worker_dir.mkdir(parents=True)
        (worker_dir / WORKER_LOG_NAME).write_text("Worker 0 online\n", encoding="utf-8")
        lost = WorkerLostError(
            "Worker 0 exited with code 1 while it ran this scenario, before it returned a result.",
            worker_id=0,
            exit_code=1,
            work_dir=worker_dir,
        )

        def _fake_pool(payloads, worker_fn, *, on_result, **kwargs):
            on_result(0, ScenarioResult(seed_id=sample_seed.id, status="passed", engine="gazebo"))
            on_result(1, lost)
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite(
                [sample_seed], parallel=1, reps=2, engine="gazebo", replay_dir=tmp_path
            )

        staged = tmp_path / "_reps" / "rep_1" / "replays" / sample_seed.id
        assert (staged / WORKER_LOG_NAME).read_text() == "Worker 0 online\n"
        assert results[0].error_message == (
            "rep 1: Worker 0 exited with code 1 while it ran this scenario, before it returned a "
            f"result. The bundle in _reps/rep_1/ contains the worker's log ({WORKER_LOG_NAME}) and "
            "the logs its processes left."
        )
        promoted = tmp_path / "replays" / sample_seed.id
        assert (promoted / WORKER_LOG_NAME).read_text() == "Worker 0 online\n"

    def test_reps_finished_rep_keeps_its_staged_verdict(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A rep whose result was lost after it finished counts with the verdict it saved."""
        started = "2026-09-23T10:00:00+00:00"
        staged = tmp_path / "_reps" / "rep_1" / "replays" / sample_seed.id
        staged.mkdir(parents=True)
        saved = ScenarioResult(
            seed_id=sample_seed.id,
            status="failed",
            engine="gazebo",
            suite_started_at=started,
        )
        (staged / "result.json").write_text(saved.model_dump_json(indent=2), encoding="utf-8")
        (staged / "world.sdf").write_text("<sdf/>", encoding="utf-8")
        lost = WorkerLostError(
            "Worker 0 finished this scenario, but ended by signal SIGKILL before its result "
            "reached the pool.",
            worker_id=0,
            exit_code=-9,
            work_dir=tmp_path / "pool" / "worker_0",
            finished=True,
        )

        def _fake_pool(payloads, worker_fn, *, on_result, **kwargs):
            on_result(
                0,
                ScenarioResult(
                    seed_id=sample_seed.id,
                    status="passed",
                    engine="gazebo",
                    suite_started_at=started,
                ),
            )
            on_result(1, lost)
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite(
                [sample_seed],
                parallel=1,
                reps=2,
                engine="gazebo",
                replay_dir=tmp_path,
                suite_started_at=started,
            )

        assert results[0].status == "failed"
        assert results[0].error_message is None
        assert (staged / "world.sdf").is_file()

    def test_reps_writes_aggregate_bundle_and_sidecar(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """With a replay dir, the seed's worst-of-N aggregate is saved as the
        canonical bundle with a determinism sidecar recording the drift."""
        import json

        rep_results = [
            ScenarioResult(
                seed_id=sample_seed.id,
                status="passed",
                goal_reached=True,
                gate_evaluation=self._gate("min_clearance_m", GateStatus.PASSED),
                engine="gazebo",
            ),
            ScenarioResult(
                seed_id=sample_seed.id,
                status="failed",
                goal_reached=True,
                gate_evaluation=self._gate("min_clearance_m", GateStatus.FAILED),
                engine="gazebo",
            ),
        ]

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            for idx, payload in enumerate(payloads):
                on_result(idx, rep_results[idx])
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [sample_seed],
                parallel=1,
                reps=2,
                engine="gazebo",
                replay_dir=tmp_path,
            )

        bundle = tmp_path / "replays" / sample_seed.id
        assert (bundle / "result.json").is_file()
        sidecar = bundle / "reps_determinism.json"
        assert sidecar.is_file()

        det = json.loads(sidecar.read_text(encoding="utf-8"))
        assert det["seed_id"] == sample_seed.id
        assert det["n_results"] == 2
        assert det["unanimous"] is False  # one rep passed, one failed

        result = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert result["status"] == "failed"

    _STARTED = "2026-09-28T10:00:00+00:00"

    @staticmethod
    def _stage(tmp_path: Path, rep: int, result: ScenarioResult) -> Path:
        staged = tmp_path / "_reps" / f"rep_{rep}" / "replays" / result.seed_id
        staged.mkdir(parents=True)
        (staged / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return staged

    def _interrupted_run(
        self, seed: ScenarioSeed, tmp_path: Path, reported: dict[int, ScenarioResult]
    ) -> list[ScenarioResult]:
        """Run two reps whose pool reports *reported*, then stops on a SIGTERM."""
        fired: list[ScenarioResult] = []

        def _fake_pool(payloads, worker_fn, *, on_result, **kwargs):
            for idx, result in reported.items():
                on_result(idx, result)
            raise KeyboardInterrupt("SIGTERM")

        with (
            patch("simsentry.runner.run_pool", side_effect=_fake_pool),
            pytest.raises(KeyboardInterrupt, match="SIGTERM"),
        ):
            run_suite(
                [seed],
                parallel=1,
                reps=2,
                engine="gazebo",
                replay_dir=tmp_path,
                suite_started_at=self._STARTED,
                on_result=lambda idx, result: fired.append(result),
            )
        return fired

    def test_an_interrupted_seed_is_reduced_and_promoted(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """The rep the interrupt stopped staged its bundle, and the seed gets a bundle of its own."""
        import json

        self._stage(
            tmp_path,
            1,
            ScenarioResult(
                seed_id=sample_seed.id,
                status="error",
                error_kind="interrupted",
                error_message=(
                    "Interrupted by SIGTERM before the scenario finished, so there is no verdict."
                ),
                engine="gazebo",
                suite_started_at=self._STARTED,
            ),
        )
        passed = ScenarioResult(
            seed_id=sample_seed.id, status="passed", engine="gazebo", suite_started_at=self._STARTED
        )

        (aggregate,) = self._interrupted_run(sample_seed, tmp_path, {0: passed})

        assert aggregate.status == "error"
        assert aggregate.error_kind == "interrupted"
        assert aggregate.error_message == (
            "rep 1: Interrupted by SIGTERM before the scenario finished, so there is no verdict."
        )
        bundle = tmp_path / "replays" / sample_seed.id
        saved = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert saved["error_kind"] == "interrupted"
        assert saved["suite_started_at"] == self._STARTED
        assert json.loads((bundle / "reps_determinism.json").read_text())["n_results"] == 2

    def test_a_rep_that_never_ran_counts_as_interrupted(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """One passed rep of two is not a worst-of-2 pass."""
        passed = ScenarioResult(
            seed_id=sample_seed.id, status="passed", engine="gazebo", suite_started_at=self._STARTED
        )

        (aggregate,) = self._interrupted_run(sample_seed, tmp_path, {0: passed})

        assert aggregate.status == "error"
        assert aggregate.error_kind == "interrupted"
        assert "rep 1: Interrupted by SIGTERM" in (aggregate.error_message or "")
        assert (tmp_path / "replays" / sample_seed.id / "result.json").is_file()

    def test_a_finished_rep_that_failed_a_gate_fails_the_interrupted_seed(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        failed = ScenarioResult(
            seed_id=sample_seed.id,
            status="failed",
            gate_evaluation=self._gate("min_clearance_m", GateStatus.FAILED),
            engine="gazebo",
            suite_started_at=self._STARTED,
        )

        (aggregate,) = self._interrupted_run(sample_seed, tmp_path, {0: failed})

        assert aggregate.status == "failed"
        assert aggregate.error_kind is None

    def test_a_seed_no_rep_of_which_ran_this_run_is_not_reported(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """A staged bundle an earlier run left is not this run's rep."""
        self._stage(
            tmp_path,
            0,
            ScenarioResult(
                seed_id=sample_seed.id,
                status="passed",
                engine="gazebo",
                suite_started_at="2026-01-01T00:00:00+00:00",
            ),
        )

        assert self._interrupted_run(sample_seed, tmp_path, {}) == []
        assert not (tmp_path / "replays" / sample_seed.id).exists()

    def test_promote_reps_bundle_copies_violation_owner(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        """The promoted bundle comes from the env that failed the gate, not
        simply the first env with status 'failed'.

        Its evidence is copied, a stale destination is deleted first, and
        result.json holds the aggregate verdict.
        """
        import json

        from simsentry.aggregation import (
            aggregate_worst_of_n,
            compare_env_determinism,
            representative_env_index,
        )
        from simsentry.runner import (
            _REPS_DETERMINISM_NAME,
            _REPS_STAGING_DIR,
            _promote_reps_aggregate_bundle,
        )

        per_seed = [
            ScenarioResult(
                seed_id=sample_seed.id,
                status="passed",
                goal_reached=True,
                gate_evaluation=self._gate("collisions", GateStatus.PASSED),
                engine="gazebo",
            ),
            ScenarioResult(
                seed_id=sample_seed.id,
                status="failed",
                goal_reached=True,
                gate_evaluation=self._gate("collisions", GateStatus.FAILED),
                engine="gazebo",
            ),
        ]
        aggregate = aggregate_worst_of_n(per_seed, seed_id=sample_seed.id, engine="gazebo")
        determinism = compare_env_determinism(per_seed, seed_id=sample_seed.id)

        # The failing env (index 1) owns the violation and must be promoted.
        assert representative_env_index(per_seed) == 1

        reps_root = tmp_path / _REPS_STAGING_DIR
        for idx in (0, 1):
            rep_bundle = reps_root / f"rep_{idx}" / "replays" / sample_seed.id
            (rep_bundle / "logs").mkdir(parents=True)
            (rep_bundle / "result.json").write_text(
                per_seed[idx].model_dump_json(indent=2), encoding="utf-8"
            )
            (rep_bundle / "world.sdf").write_text("<sdf/>", encoding="utf-8")
            (rep_bundle / f"rep{idx}_marker.txt").write_text("x", encoding="utf-8")
            (rep_bundle / "logs" / "nav2_container.log").write_text("boot", encoding="utf-8")

        # A stale canonical bundle must be replaced (rmtree path).
        dest = tmp_path / "replays" / sample_seed.id
        dest.mkdir(parents=True)
        (dest / "stale.txt").write_text("old", encoding="utf-8")

        _promote_reps_aggregate_bundle(
            sample_seed,
            aggregate,
            per_seed,
            determinism,
            tmp_path,
            reps_root,
            None,
        )

        # Evidence came from the violation owner (rep_1), copied via copytree.
        assert (dest / "world.sdf").is_file()
        assert (dest / "logs" / "nav2_container.log").is_file()
        assert (dest / "rep1_marker.txt").is_file()
        assert not (dest / "rep0_marker.txt").exists()
        assert not (dest / "stale.txt").exists()  # rmtree replaced the dest

        # result.json holds the AGGREGATE verdict, not the rep's narrower one.
        result = json.loads((dest / "result.json").read_text(encoding="utf-8"))
        assert result["status"] == "failed"
        assert result["gate_evaluation"]["summary"] == "0/1 gates passed"
        assert (dest / "metadata.json").is_file()
        assert (dest / _REPS_DETERMINISM_NAME).is_file()

    def test_gazebo_reps_ignores_vectorized_hook(self, sample_seed: ScenarioSeed) -> None:
        """Gazebo + reps uses the process pool, never the Isaac vectorized
        path, even when the hook is present."""

        def _fake_vec(seeds, **kw):
            raise AssertionError("vectorized runner must not run for gazebo")

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(
                        seed_id=payload["seed"].id,
                        status="passed",
                        engine="gazebo",
                    ),
                )
            return []

        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=_fake_vec,
            ),
            patch("simsentry.runner.run_pool", side_effect=_fake_pool),
        ):
            results = run_suite([sample_seed], parallel=1, reps=2, engine="gazebo")

        assert len(results) == 1
        assert results[0].status == "passed"


class TestRunSuiteGuiDisplayGuard:
    """parallel > 1 with headless=False is refused before any work starts.

    On Isaac the seeds would pack into one SimulationApp, which never opens a
    window. Reps > 1 at parallel=1 run on both engines with the real display,
    one viewer per rep.
    """

    def test_parallel_gui_raises(self, sample_seed: ScenarioSeed) -> None:
        with pytest.raises(ValueError, match="cannot share one real X display"):
            run_suite([sample_seed, sample_seed], parallel=2, headless=False)

    def test_parallel_gui_raises_from_config_reps_too(self, sample_seed: ScenarioSeed) -> None:
        with pytest.raises(ValueError, match="cannot share one real X display"):
            run_suite([sample_seed], parallel=2, reps=3, headless=False)

    def test_isaac_vectorized_parallel_gui_raises(self, sample_seed: ScenarioSeed) -> None:
        with (
            patch(
                "simsentry.runner._get_isaac_suite_runner",
                return_value=lambda **kw: [],
            ),
            pytest.raises(ValueError, match="never open a window"),
        ):
            run_suite(
                [sample_seed, sample_seed], parallel=2, reps=1, headless=False, engine="isaac"
            )

    def _capture_pool_run(
        self, sample_seed: ScenarioSeed, *, headless: bool
    ) -> tuple[dict, list[ScenarioResult]]:
        captured: dict = {}

        def _fake_pool(
            payloads,
            worker_fn,
            *,
            num_workers,
            base_dir,
            base_domain_id=0,
            keep_display=False,
            log_level,
            on_result,
            progress_timeout_s=None,
            review=None,
            runs_last=None,
        ):
            captured.update(num_workers=num_workers, keep_display=keep_display)
            for idx, payload in enumerate(payloads):
                assert payload["headless"] is headless
                on_result(
                    idx,
                    ScenarioResult(
                        seed_id=payload["seed"].id,
                        status="passed",
                        engine="gazebo",
                    ),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            results = run_suite(
                [sample_seed], parallel=1, reps=2, headless=headless, engine="gazebo"
            )
        return captured, results

    def test_reps_gui_pool_keeps_display(self, sample_seed: ScenarioSeed) -> None:
        captured, results = self._capture_pool_run(sample_seed, headless=False)
        assert captured == {"num_workers": 1, "keep_display": True}
        assert len(results) == 1
        assert results[0].status == "passed"

    def test_reps_headless_pool_uses_private_display(self, sample_seed: ScenarioSeed) -> None:
        captured, _ = self._capture_pool_run(sample_seed, headless=True)
        assert captured == {"num_workers": 1, "keep_display": False}


class TestWorkerIsolation:
    """run_scenario applies a WorkerIsolation's env + work_dir when given."""

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_isolation_applies_env_and_work_dir(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # setenv tracks the keys so monkeypatch restores them on teardown,
        # even though run_scenario overwrites them in place.
        monkeypatch.setenv("ROS_DOMAIN_ID", "sentinel")
        monkeypatch.setenv("GAZEBO_MASTER_URI", "sentinel")
        monkeypatch.setenv("DISPLAY", "sentinel")
        monkeypatch.setenv(PRIVATE_DISPLAY_ENV, "sentinel")
        iso = compute_worker_isolation(2, base_dir=tmp_path)

        run_scenario(sample_seed, isolation=iso)

        assert os.environ["ROS_DOMAIN_ID"] == "2"
        assert os.environ["GAZEBO_MASTER_URI"] == "http://localhost:11348"
        assert os.environ["DISPLAY"] == ":102"
        assert os.environ[PRIVATE_DISPLAY_ENV] == "1"
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["work_dir"] == iso.work_dir

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_gui_isolation_keeps_inherited_display(
        self,
        sample_seed: ScenarioSeed,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A GUI run gets its own ROS and Gazebo transport but keeps the real
        display.

        The viewer then opens where the user is, not on a private X display
        with no server behind it.
        """
        monkeypatch.setenv("ROS_DOMAIN_ID", "sentinel")
        monkeypatch.setenv("GAZEBO_MASTER_URI", "sentinel")
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setenv(PRIVATE_DISPLAY_ENV, "sentinel")
        iso = compute_worker_isolation(2, base_dir=tmp_path)

        run_scenario(sample_seed, headless=False, isolation=iso)

        assert os.environ["ROS_DOMAIN_ID"] == "2"
        assert os.environ["GAZEBO_MASTER_URI"] == "http://localhost:11348"
        assert os.environ["DISPLAY"] == ":0"
        assert os.environ[PRIVATE_DISPLAY_ENV] == "sentinel"

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_worker_records_its_own_domain(
        self,
        sample_seed: ScenarioSeed,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for key in ("ROS_DOMAIN_ID", "GAZEBO_MASTER_URI", "DISPLAY", PRIVATE_DISPLAY_ENV):
            monkeypatch.setenv(key, "7")
        iso = compute_worker_isolation(2, base_dir=tmp_path, base_domain_id=40)

        result = run_scenario(sample_seed, isolation=iso)

        assert result.ros_domain_id == 42

    @pytest.mark.usefixtures("_mock_all_adapters")
    @pytest.mark.parametrize(("value", "domain"), [("42", 42), ("", 0), (None, 0)])
    def test_a_sequential_run_records_the_domain_it_inherits(
        self,
        sample_seed: ScenarioSeed,
        monkeypatch: pytest.MonkeyPatch,
        value: str | None,
        domain: int,
    ) -> None:
        if value is None:
            monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
        else:
            monkeypatch.setenv("ROS_DOMAIN_ID", value)

        result = run_scenario(sample_seed)

        assert result.ros_domain_id == domain

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_no_isolation_leaves_env_untouched(
        self,
        sample_seed: ScenarioSeed,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
        monkeypatch.delenv("GAZEBO_MASTER_URI", raising=False)
        monkeypatch.delenv("DISPLAY", raising=False)

        run_scenario(sample_seed)

        assert "ROS_DOMAIN_ID" not in os.environ
        assert "GAZEBO_MASTER_URI" not in os.environ
        assert "DISPLAY" not in os.environ


def _make_mock_isaac_adapter(world_path: Path) -> tuple[MagicMock, MagicMock]:
    """Build a ``(mock class, mock instance)`` pair standing in for the Pro
    ``IsaacAdapter``.

    The capability flags have Isaac's values and ``run_blocking`` calls its
    function directly.
    """
    inst = MagicMock()
    inst.__enter__.return_value = inst
    inst.engine_name = "isaac"
    inst.needs_xvfb = False
    inst.clock_repeats_stamps = True
    inst.uses_ros2_daemon = True
    inst.renderer_first_frames_s = 0.0
    inst.sim_waits_past_limit_s = 0.0
    inst.needs_robot_state_publisher = False
    inst.record_rosbag = True
    inst.drive_actors_subprocess = False
    inst.provides_contact_log = True
    inst.scan_source = "point_cloud"
    inst.scan_band = None
    inst.low_scan = None
    inst.physics_thread = None
    inst.drive_probe_record = None
    inst.read_robot_pose.return_value = (0.0, 0.0, 0.0)
    inst.engine_exit.return_value = None
    inst.generate_world.return_value = world_path
    inst.nav2_initial_pose_override.return_value = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    inst.nav2_amcl_base_frame_id.return_value = "base_link"
    inst.run_blocking.side_effect = lambda fn, *a, **kw: fn(*a, **kw)
    cls = MagicMock(return_value=inst)
    return cls, inst


class TestEngineDispatch:
    """`--engine isaac` routes through IsaacAdapter instead of Gazebo."""

    def test_invalid_engine_raises(self, sample_seed: ScenarioSeed) -> None:
        with pytest.raises(ValueError, match="Unknown engine"):
            run_scenario(sample_seed, engine="bogus")

    def test_isaac_engine_uses_adapter(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Isaac dispatch builds IsaacAdapter and drives it through the lifecycle."""
        from simsentry.robot_profile import BUILTIN_ROBOT_PROFILES

        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac")

        assert result.status == "passed"
        assert result.engine == "isaac"
        assert result.metrics is not None
        assert result.metrics.engine == "isaac"
        # The adapter owns the lidar form the result records.
        assert result.scan_source == "point_cloud"
        # The adapter is constructed with the resolved profile + headless.
        cls.assert_called_once()
        _, ctor_kwargs = cls.call_args
        assert ctor_kwargs["headless"] is True
        assert ctor_kwargs["profile"] is BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        # World generation, engine launch, and spawn all route through
        # the adapter, not the Gazebo module-level helpers. The world
        # generator must receive the wall-clock budget so a hung child
        # cannot block the runner.
        inst.generate_world.assert_called_once()
        _, gen_kwargs = inst.generate_world.call_args
        assert "timeout_s" in gen_kwargs and gen_kwargs["timeout_s"] > 0
        inst.launch_engine.assert_called_once()
        inst.spawn_robot.assert_called_once_with(sample_seed, ANY, wall_deadline=ANY, held_stop=ANY)
        assert isinstance(inst.spawn_robot.call_args.kwargs["held_stop"], HeldStop)
        inst.__exit__.assert_called_once()
        # Gazebo path must NOT have been taken.
        _mock_all_adapters["launch_gazebo_headless"].assert_not_called()
        _mock_all_adapters["spawn_from_seed"].assert_not_called()
        # IsaacAdapter.needs_robot_state_publisher is False; the Isaac
        # robot publishes /tf via its baked OmniGraph.
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()

    def test_adapter_factory_builds_the_adapter_and_leaves_teardown(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A caller-built adapter is entered at launch and never torn down here."""
        from simsentry.robot_profile import RobotProfile

        _cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        built: list = []

        def _factory(profile, headless):
            built.append((profile, headless))
            return inst

        with patch("simsentry.runner._get_isaac_adapter", return_value=None):
            result = run_scenario(sample_seed, engine="isaac", adapter_factory=_factory)

        assert result.status == "passed"
        assert result.engine == "isaac"
        assert len(built) == 1
        assert isinstance(built[0][0], RobotProfile)
        assert built[0][1] is True
        inst.__enter__.assert_called_once()
        inst.__exit__.assert_not_called()

    def test_adapter_factory_failure_is_an_error_result(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        def _factory(profile, headless):
            raise ValueError("profile has no isaac_asset")

        result = run_scenario(sample_seed, engine="isaac", adapter_factory=_factory)

        assert result.status == "error"
        assert "profile has no isaac_asset" in (result.error_message or "")

    def test_clock_monitor_starts_after_engine_launch(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The sim-clock monitor must not start before launch_engine returns.

        launch_engine leaves ``os.environ`` in a state where system ROS 2
        subprocesses work. A monitor started earlier spawns its subscriber
        into the environment as it was before that, where the subscriber
        dies at interpreter start and every nav deadline quietly falls back
        to the wall clock.
        """
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        order: list[str] = []
        inst.launch_engine.side_effect = lambda *a, **k: order.append("launch_engine")
        _mock_all_adapters["mock_clock_monitor"].start.side_effect = lambda: order.append(
            "clock_start"
        )

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac")

        assert result.status == "passed"
        assert "launch_engine" in order and "clock_start" in order
        assert order.index("launch_engine") < order.index("clock_start")
        monitor_cls = _mock_all_adapters["SimClockMonitor"]
        assert monitor_cls.call_args.kwargs["repeats_stamps"] is True

    def test_the_gazebo_clock_monitor_is_told_its_publisher_never_repeats_a_stamp(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        result = run_scenario(sample_seed)

        assert result.status == "passed"
        monitor_cls = _mock_all_adapters["SimClockMonitor"]
        assert monitor_cls.call_args.kwargs["repeats_stamps"] is False

    def test_isaac_wraps_blocking_phases_with_run_blocking(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The Nav2-facing blocking calls (launch, localization wait, goal)
        each run through ``adapter.run_blocking`` so the runner's
        thread can drive the engine's step loop for the call's duration."""
        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        wrapped_fns: list = []

        def _wrap(fn, *args, **kwargs):
            wrapped_fns.append(fn)
            return fn(*args, **kwargs)

        inst.run_blocking.side_effect = _wrap

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(sample_seed, engine="isaac")

        assert result.status == "passed"
        from simsentry import runner as _runner_mod

        wrapped_ids = {id(fn) for fn in wrapped_fns}
        assert id(_runner_mod.launch_nav2) in wrapped_ids
        assert id(_runner_mod.wait_for_localization) in wrapped_ids
        assert id(_runner_mod.send_nav_goal) in wrapped_ids
        assert id(_runner_mod.read_amcl_pose) in wrapped_ids
        inst.__exit__.assert_called_once_with(None, None, None)

    def test_isaac_without_pro_errors(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """When Pro adapter discovery returns None, scenario errors cleanly."""
        with patch("simsentry.runner._get_isaac_adapter", return_value=None):
            result = run_scenario(sample_seed, engine="isaac")
        assert result.status == "error"
        assert "simsentry-pro" in (result.error_message or "")

    def test_isaac_adapter_construction_error_is_clean_verdict(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """A profile the Isaac adapter rejects, such as a BYOS profile with no
        Isaac USD asset, produces a clean 'error' verdict rather than an
        'Unexpected error' traceback from the catch-all."""
        bad_cls = MagicMock(side_effect=ValueError("RobotProfile 'custom' has no isaac_asset"))
        with patch("simsentry.runner._get_isaac_adapter", return_value=bad_cls):
            result = run_scenario(sample_seed, engine="isaac")
        assert result.status == "error"
        assert result.error_kind == "config"
        assert "isaac_asset" in (result.error_message or "")
        assert not (result.error_message or "").startswith("Unexpected error")

    def test_isaac_routes_actor_injection_through_adapter(
        self, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """A seed with dynamic actors passes them to the adapter's
        inject_dynamic_actors.

        Whether they are injected is up to the adapter. The Isaac adapter
        skips them with a warning.
        """
        from simsentry.scenarios.loader import DynamicActor

        seed = ScenarioSeed(
            id="wh_nav_adv_003",
            pack="warehouse_nav_v1",
            seed=42,
            layout=LayoutConfig(
                archetype="tight_aisle",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
                surface="dry_concrete",
            ),
            actors_robot=RobotConfig(
                start=Pose(x=-2.0, y=2.1, yaw=0.0),
                goal=Pose(x=3.2, y=0.0, yaw=0.0),
            ),
            actors_dynamic=[
                DynamicActor(
                    type="robot",
                    behavior="stationary",
                    start=Pose(x=0.0, y=-2.1, yaw=0.0),
                ),
            ],
            sensors=None,
            constraints=Constraints(max_runtime_s=60),
            gates=GateConfig(goal_reached=True),
            tags=["unit-test"],
        )

        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(seed, engine="isaac")

        assert result.status == "passed"
        inst.inject_dynamic_actors.assert_called_once()

    def test_engine_forwarded_through_run_suite(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """run_suite passes engine through to run_scenario on the no-Pro fallback."""
        with (
            patch("simsentry.runner._get_isaac_suite_runner", return_value=None),
            patch("simsentry.runner.run_scenario") as m_run,
        ):
            m_run.return_value = ScenarioResult(seed_id=sample_seed.id, status="passed")
            run_suite([sample_seed], engine="isaac")
        kwargs = m_run.call_args.kwargs
        assert kwargs["engine"] == "isaac"


class TestContactMetricsWiring:
    """Phase 7 picks the collision source from ``adapter.provides_contact_log``:
    a recorded topic stream for Gazebo, a pre-written log for Isaac."""

    def test_gazebo_records_contacts_topic(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Gazebo (provides_contact_log False) → the collector records the
        contacts topic; no contacts_log_path is passed."""
        from simsentry.adapters.gazebo import CONTACT_TOPIC

        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["contacts_topic"] == CONTACT_TOPIC
        assert kwargs["work_dir"] == Path("/tmp/ss_test")
        assert "contacts_log_path" not in kwargs

    def test_isaac_parses_pre_written_log(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Isaac (provides_contact_log True) → the collector parses the
        adapter-written contacts.log; no contacts_topic is passed."""
        from simsentry.eval.metrics import CONTACTS_LOG_NAME

        cls, _inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        work_dir = tmp_path / "wd"
        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            run_scenario(sample_seed, engine="isaac", work_dir=work_dir)

        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert kwargs["contacts_log_path"] == work_dir / CONTACTS_LOG_NAME
        assert "contacts_topic" not in kwargs


class TestGateFailure:
    """Gates can fail even when the robot reaches its goal (e.g. collision)."""

    def test_gate_failure_overrides_goal_reached(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Navigation succeeds but a gate fails → status='failed'."""
        _mock_all_adapters["evaluate_gates"].return_value = GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.FAILED,
                    expected="max: 0",
                    actual="2 collisions",
                    message="FAIL: 2 collisions (max allowed: 0)",
                ),
            ],
            all_passed=False,
            evaluated=2,
            passed=1,
            failed=1,
            skipped=0,
            summary="1/2 gates passed",
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "failed"
        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.gate_evaluation is not None
        assert result.gate_evaluation.all_passed is False
        assert result.gate_evaluation.failed == 1

    def test_unmeasured_gate_makes_the_scenario_an_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Navigation succeeds but a seed-defined gate went unmeasured → status='error'."""
        _mock_all_adapters["evaluate_gates"].return_value = GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.SKIPPED,
                    expected="max: 0",
                    actual="no contact data",
                    message="SKIP: contact sensor unavailable, collision gate inconclusive",
                ),
            ],
            all_passed=True,
            evaluated=1,
            passed=1,
            failed=0,
            skipped=1,
            inconclusive=1,
            summary="1/2 gates passed, 1 inconclusive",
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_message is not None
        assert result.error_message.startswith(
            "gates_inconclusive: collisions (contact sensor unavailable"
        )
        assert result.error_kind == "gates_inconclusive"
        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.gate_evaluation is not None
        assert result.gate_evaluation.inconclusive == 1
        assert result.metrics is not None

    def test_collector_reads_the_scenario_sim_clock(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        kwargs = _mock_all_adapters["MetricsCollector"].call_args.kwargs
        assert callable(kwargs["sim_clock"])


class TestMetricsCollectorStartFailure:
    """MetricsCollector.start() throws → status='error', cleanup runs."""

    def test_collector_start_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["mock_collector"].start.side_effect = RuntimeError(
            "Thread creation failed"
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "Metrics collector start failed" in (result.error_message or "")
        assert "start_metrics" not in result.phases_completed
        assert "send_nav_goal" not in result.phases_completed
        assert "cleanup" in result.phases_completed

    def test_a_contact_recorder_start_error_ends_the_run_before_nav2(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_collector = _mock_all_adapters["mock_collector"]
        mock_collector.start_contact_recording.side_effect = RuntimeError("bag folder unwritable")

        with caplog.at_level(logging.ERROR, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert "Phase 7 failed to start the contact recorder: bag folder unwritable" in caplog.text

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.error_message == "Metrics collector start failed: bag folder unwritable"
        _mock_all_adapters["launch_nav2"].assert_not_called()
        mock_collector.start.assert_not_called()
        mock_collector.stop.assert_called_once()
        assert "cleanup" in result.phases_completed


class TestNavGoalFailureStopsCollector:
    """If send_nav_goal raises, the collector is stopped and metrics preserved."""

    def test_collector_stopped_on_nav_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError(
            "Nav2 action server unavailable"
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "Send nav goal failed" in (result.error_message or "")
        # Collector was started and then stopped in the error handler.
        _mock_all_adapters["mock_collector"].start.assert_called_once()
        _mock_all_adapters["mock_collector"].stop.assert_called_once()
        # Partial metrics should be attached to the result.
        assert result.metrics is not None
        assert "start_metrics" in result.phases_completed
        assert "cleanup" in result.phases_completed


class TestOrphanCollectorCleanup:
    """If an unexpected exception occurs between start() and stop(),
    the finally block must stop the collector to prevent orphan threads."""

    def test_collector_stopped_in_finally(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Simulate an unexpected error after collector start but before stop."""
        _mock_all_adapters["evaluate_gates"].side_effect = RuntimeError(
            "Unexpected gate evaluation crash"
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "cleanup" in result.phases_completed


class TestCustomRobotConfig:
    """project_config with robot.model='custom' overrides seed robot settings."""

    def test_custom_model_valid_urdf(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Custom model with a valid URDF flows a 'custom' profile into spawn + RSP."""
        urdf = tmp_path / "my_robot.urdf"
        urdf.write_text("<robot name='test'/>")

        # Pre-create the SDF so materialize_custom_profile's URDF→SDF call
        # is satisfied via mock to avoid the gz subprocess in tests.
        generated_sdf = tmp_path / "my_robot.sdf"
        generated_sdf.write_text("<sdf/>")

        config = ProjectConfig(
            robot=ConfigRobotConfig(model="custom", urdf_path=urdf),
        )

        with patch(
            "simsentry.adapters.gazebo.urdf_to_sdf",
            return_value=generated_sdf,
        ):
            result = run_scenario(
                sample_seed,
                work_dir=Path("/tmp/ss_test"),
                project_config=config,
            )

        assert result.status == "passed"

        spawn_args = _mock_all_adapters["spawn_from_seed"].call_args
        spawn_profile: RobotProfile = spawn_args[0][1]
        assert spawn_profile.model_name == "custom"
        assert spawn_profile.gazebo_asset.urdf_path == urdf.resolve()

        rsp_args = _mock_all_adapters["launch_robot_state_publisher"].call_args
        rsp_profile: RobotProfile = rsp_args[0][0]
        assert rsp_profile is spawn_profile

    def test_custom_model_with_sdf(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Custom model with both URDF and SDF: the SDF wins in the profile."""
        urdf = tmp_path / "my_robot.urdf"
        urdf.write_text("<robot name='test'/>")
        sdf = tmp_path / "my_robot.sdf"
        sdf.write_text("<sdf/>")

        config = ProjectConfig(
            robot=ConfigRobotConfig(model="custom", urdf_path=urdf, sdf_path=sdf),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "passed"

        spawn_profile: RobotProfile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert spawn_profile.gazebo_asset.sdf_path == sdf.resolve()
        assert spawn_profile.gazebo_asset.urdf_path == urdf.resolve()

    def test_custom_model_missing_urdf_path(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Custom model without sdf/urdf → early error before any adapter call."""
        config = ProjectConfig(
            robot=ConfigRobotConfig(model="custom"),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "error"
        assert "urdf_path" in (result.error_message or "")
        # Must fail before Phase 2; no SDF generated, no adapters called.
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["spawn_from_seed"].assert_not_called()
        _mock_all_adapters["launch_robot_state_publisher"].assert_not_called()

    def test_custom_model_urdf_file_not_found(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Custom model with a urdf_path that doesn't exist on disk → early error."""
        missing = tmp_path / "does_not_exist.urdf"

        config = ProjectConfig(
            robot=ConfigRobotConfig(model="custom", urdf_path=missing),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "error"
        assert "URDF not found" in (result.error_message or "")
        assert str(missing) in (result.error_message or "")
        _mock_all_adapters["spawn_from_seed"].assert_not_called()

    def test_builtin_model_in_config_is_authoritative(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """The robot under test always comes from project_config.robot.model.

        The seed names no robot model, so resolution reads the config, into
        which the CLI has already merged ``--robot``. A built-in model name
        resolves directly.
        """
        config = ProjectConfig(
            robot=ConfigRobotConfig(model="turtlebot3_burger"),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "passed"

        # Profile resolution uses the CONFIG's model.
        rsp_profile: RobotProfile = _mock_all_adapters["launch_robot_state_publisher"].call_args[0][
            0
        ]
        assert rsp_profile is BUILTIN_ROBOT_PROFILES["turtlebot3_burger"]

        spawn_profile: RobotProfile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert spawn_profile is rsp_profile

    def test_no_project_config_uses_default_model(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Without project_config, resolution falls back to the config default model."""
        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=None,
        )

        assert result.status == "passed"

        rsp_profile: RobotProfile = _mock_all_adapters["launch_robot_state_publisher"].call_args[0][
            0
        ]
        assert rsp_profile is BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]

        spawn_profile: RobotProfile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert spawn_profile is rsp_profile


class TestNav2ConfigError:
    """The Nav2 file checks both runners make before the robot profile."""

    def test_a_path_the_run_cannot_stat_reads_as_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        blocked = tmp_path / "blocked" / "nav_bt.xml"
        stat = os.stat

        def _stat(path, *args, **kwargs):
            if path in (blocked, str(blocked)):
                raise PermissionError(13, "Permission denied", str(blocked))
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(os, "stat", _stat)

        assert _nav2_config_error(None, blocked) == f"Nav2 behavior tree file not found: {blocked}"


class TestNav2Config:
    """project_config.navigation fields wired into the runner."""

    def test_custom_params_and_bt_forwarded(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Valid nav2_params and behavior_tree are resolved and forwarded to launch_nav2."""
        params = tmp_path / "nav2_params.yaml"
        params.write_text("controller_server:\n  ros__parameters: {}\n")
        bt = tmp_path / "my_bt.xml"
        bt.write_text("<root/>")

        config = ProjectConfig(
            navigation=NavigationConfig(nav2_params=params, behavior_tree=bt),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "passed"
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["params_file"] == params
        assert kwargs["bt_xml_file"] == bt
        # A base_frame_id the user's own file sets must win over the adapter's.
        assert kwargs["user_params_file"] is True

    def test_params_file_not_found_early_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """nav2_params pointing to a missing file → error before Phase 2."""
        missing = tmp_path / "nonexistent_params.yaml"

        config = ProjectConfig(
            navigation=NavigationConfig(nav2_params=missing),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "error"
        assert "Nav2 params file not found" in (result.error_message or "")
        assert result.error_kind == "config"
        assert str(missing) in (result.error_message or "")
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_node_name_ros_refuses_is_an_early_config_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            "/local_costmap:\n  /local_costmap:\n    ros__parameters:\n      width: 3\n",
            encoding="utf-8",
        )
        config = ProjectConfig(navigation=NavigationConfig(nav2_params=params))

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), project_config=config)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert (result.error_message or "").startswith(f"Nav2 params file {params}: node name ")
        assert "'/local_costmap//local_costmap'" in (result.error_message or "")
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_a_block_under_a_namespace_is_an_early_config_error(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            "/robot1/controller_server:\n  ros__parameters:\n    controller_frequency: 20.0\n",
            encoding="utf-8",
        )
        config = ProjectConfig(navigation=NavigationConfig(nav2_params=params))
        profile = MagicMock(side_effect=AssertionError("the robot profile was resolved"))
        monkeypatch.setattr("simsentry.runner._resolve_robot_profile_for_run", profile)

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), project_config=config)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert (result.error_message or "").startswith(
            f"Nav2 params file {params}: block '/robot1/controller_server' names '/controller_server'"
        )
        profile.assert_not_called()
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_bt_xml_file_not_found_early_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """behavior_tree pointing to a missing file → error before Phase 2."""
        missing = tmp_path / "nonexistent_bt.xml"

        config = ProjectConfig(
            navigation=NavigationConfig(behavior_tree=missing),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "error"
        assert "Nav2 behavior tree file not found" in (result.error_message or "")
        assert result.error_kind == "config"
        assert str(missing) in (result.error_message or "")
        _mock_all_adapters["launch_nav2"].assert_not_called()

    def test_only_params_no_bt(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Only nav2_params set, behavior_tree left as None."""
        params = tmp_path / "nav2_params.yaml"
        params.write_text("controller_server:\n  ros__parameters: {}\n")

        config = ProjectConfig(
            navigation=NavigationConfig(nav2_params=params),
        )

        result = run_scenario(
            sample_seed,
            work_dir=Path("/tmp/ss_test"),
            project_config=config,
        )

        assert result.status == "passed"
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["params_file"] == params
        assert kwargs["bt_xml_file"] is None

    def test_profile_overlay_merged_when_user_params_absent(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """No user params_file → profile.nav2_params_overlay is merged in."""
        overlay = tmp_path / "carter.yaml"
        overlay.write_text("controller_server:\n  ros__parameters: {}\n")
        merged_target = tmp_path / "work" / "nav2_params_profile_merged.yaml"

        # Replace the resolver with one that returns the overlay path
        # itself; simulates a "merged" file having been written.
        _mock_all_adapters["_build_profile_overlay_params"].side_effect = lambda ov, out: ov

        with patch("simsentry.runner.resolve_robot_profile") as mock_resolve:
            from simsentry.robot_profile import (
                BUILTIN_ROBOT_PROFILES,
                RobotProfile,
            )

            tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
            mock_resolve.return_value = RobotProfile(
                **{**tb3.model_dump(), "nav2_params_overlay": overlay}
            )

            result = run_scenario(
                sample_seed,
                work_dir=tmp_path / "work",
                project_config=ProjectConfig(),
            )

        assert result.status == "passed"
        _mock_all_adapters["_build_profile_overlay_params"].assert_called_once()
        call_args = _mock_all_adapters["_build_profile_overlay_params"].call_args
        assert call_args.args[0] == overlay
        assert call_args.args[1] == merged_target
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["params_file"] == overlay

    def test_user_params_wins_over_profile_overlay(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """User-supplied nav2_params bypasses the profile overlay entirely."""
        user_params = tmp_path / "user.yaml"
        user_params.write_text("controller_server:\n  ros__parameters: {}\n")
        overlay = tmp_path / "carter.yaml"
        overlay.write_text("controller_server:\n  ros__parameters: {}\n")

        with patch("simsentry.runner.resolve_robot_profile") as mock_resolve:
            from simsentry.robot_profile import (
                BUILTIN_ROBOT_PROFILES,
                RobotProfile,
            )

            tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
            mock_resolve.return_value = RobotProfile(
                **{**tb3.model_dump(), "nav2_params_overlay": overlay}
            )

            result = run_scenario(
                sample_seed,
                work_dir=tmp_path / "work",
                project_config=ProjectConfig(
                    navigation=NavigationConfig(nav2_params=user_params),
                ),
            )

        assert result.status == "passed"
        _mock_all_adapters["_build_profile_overlay_params"].assert_not_called()
        _, kwargs = _mock_all_adapters["launch_nav2"].call_args
        assert kwargs["params_file"] == user_params

    def test_isaac_overlay_supersedes_default_on_isaac_engine(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """On Isaac, isaac_nav2_params_overlay is merged in place of nav2_params_overlay."""
        gazebo_overlay = tmp_path / "gazebo.yaml"
        gazebo_overlay.write_text("controller_server:\n  ros__parameters: {}\n")
        isaac_overlay = tmp_path / "turtlebot3_isaac.yaml"
        isaac_overlay.write_text("controller_server:\n  ros__parameters: {}\n")
        _mock_all_adapters["_build_profile_overlay_params"].side_effect = lambda ov, out: ov
        cls, _inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=cls),
            patch("simsentry.runner.resolve_robot_profile") as mock_resolve,
        ):
            from simsentry.robot_profile import (
                BUILTIN_ROBOT_PROFILES,
                RobotProfile,
            )

            tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
            mock_resolve.return_value = RobotProfile(
                **{
                    **tb3.model_dump(),
                    "nav2_params_overlay": gazebo_overlay,
                    "isaac_nav2_params_overlay": isaac_overlay,
                }
            )
            result = run_scenario(sample_seed, engine="isaac")

        assert result.status == "passed"
        call_args = _mock_all_adapters["_build_profile_overlay_params"].call_args
        # The Isaac overlay is chosen, not the engine-agnostic default.
        assert call_args.args[0] == isaac_overlay

    def test_isaac_overlay_ignored_on_gazebo_engine(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """On Gazebo, isaac_nav2_params_overlay is ignored and the default field wins."""
        gazebo_overlay = tmp_path / "gazebo.yaml"
        gazebo_overlay.write_text("controller_server:\n  ros__parameters: {}\n")
        isaac_overlay = tmp_path / "turtlebot3_isaac.yaml"
        isaac_overlay.write_text("controller_server:\n  ros__parameters: {}\n")
        _mock_all_adapters["_build_profile_overlay_params"].side_effect = lambda ov, out: ov

        with patch("simsentry.runner.resolve_robot_profile") as mock_resolve:
            from simsentry.robot_profile import (
                BUILTIN_ROBOT_PROFILES,
                RobotProfile,
            )

            tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
            mock_resolve.return_value = RobotProfile(
                **{
                    **tb3.model_dump(),
                    "nav2_params_overlay": gazebo_overlay,
                    "isaac_nav2_params_overlay": isaac_overlay,
                }
            )
            result = run_scenario(sample_seed)

        assert result.status == "passed"
        call_args = _mock_all_adapters["_build_profile_overlay_params"].call_args
        # A Gazebo run never uses the Isaac-only overlay.
        assert call_args.args[0] == gazebo_overlay


class _NoProLicense(RuntimeError):
    """Stand in for simsentry-pro's license error."""


def _refuse_pro_license(feature: str) -> None:
    """Stand in for simsentry-pro's license gate when no license resolves."""
    raise _NoProLicense(f"{feature} requires a valid simsentry-pro license, but none was found.")


class TestProLicenseRefusal:
    def test_none_when_a_license_resolves(self) -> None:
        assert _pro_license_refusal("Recording a rosbag") is None

    def test_quotes_the_gate_when_no_license_resolves(self) -> None:
        with patch(
            "simsentry.runner._get_pro_license_gate",
            return_value=(_refuse_pro_license, _NoProLicense),
        ):
            refusal = _pro_license_refusal("Recording a rosbag")
        assert refusal == (
            "Recording a rosbag requires a valid simsentry-pro license, but none was found."
        )

    def test_names_the_package_when_it_is_not_installed(self) -> None:
        with patch("simsentry.runner._get_pro_license_gate", return_value=None):
            refusal = _pro_license_refusal("Recording a rosbag")
        assert refusal == "Recording a rosbag requires simsentry-pro, which is not installed."

    def test_other_errors_from_the_gate_propagate(self) -> None:
        with (
            patch(
                "simsentry.runner._get_pro_license_gate",
                return_value=(MagicMock(side_effect=OSError("disk")), _NoProLicense),
            ),
            pytest.raises(OSError, match="disk"),
        ):
            _pro_license_refusal("Recording a rosbag")


class TestDynamicActorInjection:
    """Runner Phase 3: inject dynamic actors when simsentry-pro is installed."""

    @pytest.fixture()
    def seed_with_actors(self, sample_seed: ScenarioSeed) -> ScenarioSeed:
        """Return a seed that has one dynamic actor."""
        from simsentry.scenarios.loader import DynamicActor, Pose

        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.2,
            distance_m=5.0,
            start=Pose(x=4.7, y=5.0, yaw=-1.5708),
        )
        return sample_seed.model_copy(update={"actors_dynamic": [actor]})

    def test_pro_installed_injects_actors(
        self,
        seed_with_actors: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """When Pro is installed and seed has dynamic actors, injector is called."""
        mock_injector = MagicMock()
        healthy_proc = MagicMock(spec=subprocess.Popen)
        healthy_proc.pid = 4242
        healthy_proc.poll.return_value = None

        def _start(actors, work_dir, robot_outline=None):
            (Path(work_dir) / ACTOR_DRIVER_READY_NAME).touch()
            return healthy_proc, MagicMock()

        with (
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=mock_injector,
            ),
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=MagicMock(side_effect=_start),
            ),
            patch(
                "simsentry.runner._get_actor_driver_armer",
                return_value=MagicMock(),
            ),
            patch("time.sleep"),
        ):
            result = run_scenario(seed_with_actors, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "inject_dynamic_actors" in result.phases_completed
        mock_injector.assert_called_once()
        call_args = mock_injector.call_args
        assert call_args[0][0] == seed_with_actors.actors_dynamic

    def test_pro_not_installed_refuses_the_seed(
        self,
        seed_with_actors: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """Without simsentry-pro a seed with actors errors in Phase 1, before the world is built."""
        mock_injector = MagicMock()
        with (
            patch("simsentry.runner._get_pro_license_gate", return_value=None),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=mock_injector,
            ),
        ):
            result = run_scenario(seed_with_actors, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == (
            "The seed has 1 dynamic actor. Driving dynamic actors requires simsentry-pro, "
            "which is not installed. To run the seed without its actors, remove "
            "actors.dynamic from it."
        )
        assert result.phases_completed == ["load_seed", "cleanup"]
        _mock_all_adapters["generate_sdf_file"].assert_not_called()
        mock_injector.assert_not_called()

    def test_no_license_refuses_the_seed(
        self,
        seed_with_actors: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """With simsentry-pro and no license the refusal quotes Pro's own text."""
        mock_injector = MagicMock()
        with (
            patch(
                "simsentry.runner._get_pro_license_gate",
                return_value=(_refuse_pro_license, _NoProLicense),
            ),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=mock_injector,
            ),
        ):
            result = run_scenario(seed_with_actors, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == (
            "The seed has 1 dynamic actor. Driving dynamic actors requires a valid "
            "simsentry-pro license, but none was found. To run the seed without its "
            "actors, remove actors.dynamic from it."
        )
        _mock_all_adapters["generate_sdf_file"].assert_not_called()
        mock_injector.assert_not_called()

    def test_seed_without_actors_runs_without_a_license(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        with patch(
            "simsentry.runner._get_pro_license_gate",
            return_value=(_refuse_pro_license, _NoProLicense),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"

    def test_no_dynamic_actors_skips_injection(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """When seed has no dynamic actors, injector is never called."""
        mock_injector = MagicMock()
        with patch(
            "simsentry.adapters.gazebo_adapter._get_actor_injector",
            return_value=mock_injector,
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "inject_dynamic_actors" not in result.phases_completed
        mock_injector.assert_not_called()

    def test_injector_exception_returns_error(
        self,
        seed_with_actors: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """When the injector raises, scenario ends with status='error'."""
        mock_injector = MagicMock(side_effect=RuntimeError("SDF parse failed"))
        with patch(
            "simsentry.adapters.gazebo_adapter._get_actor_injector",
            return_value=mock_injector,
        ):
            result = run_scenario(seed_with_actors, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert "Dynamic actor injection failed" in result.error_message
        assert "inject_dynamic_actors" not in result.phases_completed


class TestArmDynamicActors:
    """The runner calls ``adapter.arm_dynamic_actors(seed, dispatch stamp)`` for
    every seed with actors, once the dispatch stamp is read and before the
    nav goal is sent.

    Isaac's in-process driver then starts at the same sim time as the Gazebo
    subprocess driver.
    """

    @pytest.fixture()
    def seed_with_actors(self, sample_seed: ScenarioSeed) -> ScenarioSeed:
        from simsentry.scenarios.loader import DynamicActor, Pose

        actor = DynamicActor(
            type="human",
            behavior="traverse",
            speed_mps=1.2,
            distance_m=5.0,
            start=Pose(x=4.7, y=5.0, yaw=-1.5708),
        )
        return sample_seed.model_copy(update={"actors_dynamic": [actor]})

    def test_gazebo_actor_seed_phases_include_arm(
        self,
        seed_with_actors: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        with (
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=MagicMock(),
            ),
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=None,
            ),
        ):
            result = run_scenario(seed_with_actors, work_dir=Path("/tmp/ss_test"))
        assert result.status == "passed"
        assert "arm_dynamic_actors" in result.phases_completed

    def test_seed_without_actors_skips_arm(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.status == "passed"
        assert "arm_dynamic_actors" not in result.phases_completed

    def test_isaac_actor_seed_arm_calls_adapter(
        self, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        from simsentry.scenarios.loader import DynamicActor

        seed = ScenarioSeed(
            id="wh_nav_adv_002",
            pack="warehouse_nav_v1",
            seed=42,
            layout=LayoutConfig(
                archetype="tight_aisle",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
                surface="dry_concrete",
            ),
            actors_robot=RobotConfig(
                start=Pose(x=-2.0, y=2.1, yaw=0.0),
                goal=Pose(x=3.2, y=0.0, yaw=0.0),
            ),
            actors_dynamic=[
                DynamicActor(
                    type="robot",
                    behavior="stationary",
                    start=Pose(x=0.0, y=-2.1, yaw=0.0),
                ),
            ],
            sensors=None,
            constraints=Constraints(max_runtime_s=60),
            gates=GateConfig(goal_reached=True),
            tags=["unit-test"],
        )

        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(seed, engine="isaac")

        assert result.status == "passed"
        inst.arm_dynamic_actors.assert_called_once_with(seed, result.nav_dispatch_sim_s)
        inst.stop_dynamic_actors.assert_called_once_with()
        assert "arm_dynamic_actors" in result.phases_completed

    def test_arm_failure_is_fatal(self, _mock_all_adapters: dict, tmp_path: Path) -> None:
        """A raise from arm_dynamic_actors errors the scenario.

        The run must not continue to gate evaluation with actors that never
        started.
        """
        from simsentry.scenarios.loader import DynamicActor

        seed = ScenarioSeed(
            id="wh_nav_adv_004",
            pack="warehouse_nav_v1",
            seed=42,
            layout=LayoutConfig(
                archetype="tight_aisle",
                aisle_width_m=1.7,
                shelf_height_m=2.0,
                num_aisles=4,
                surface="dry_concrete",
            ),
            actors_robot=RobotConfig(
                start=Pose(x=-2.0, y=2.1, yaw=0.0),
                goal=Pose(x=3.2, y=0.0, yaw=0.0),
            ),
            actors_dynamic=[
                DynamicActor(
                    type="human",
                    behavior="stationary",
                    start=Pose(x=0.0, y=-2.1, yaw=0.0),
                ),
            ],
            sensors=None,
            constraints=Constraints(max_runtime_s=60),
            gates=GateConfig(goal_reached=True),
            tags=["unit-test"],
        )

        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.arm_dynamic_actors.side_effect = RuntimeError("driver never anchored")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(seed, engine="isaac")

        assert result.status == "error"
        assert "Arm dynamic actors failed" in result.error_message
        assert "driver never anchored" in result.error_message
        assert result.gate_evaluation is None
        assert "arm_dynamic_actors" not in result.phases_completed
        assert "send_nav_goal" not in result.phases_completed
        assert result.metrics is not None


class TestRosbagRecording:
    """Runner Phases 11 + 14: rosbag recorder when simsentry-pro is installed."""

    def test_pro_installed_records_rosbag(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """When the recorder extension returns a (start, stop) pair, both run."""
        fake_proc = MagicMock(spec=subprocess.Popen)
        fake_proc.pid = 5555
        fake_proc.poll.return_value = None
        fake_log_fh = MagicMock()
        mock_start = MagicMock(return_value=(fake_proc, fake_log_fh))
        mock_stop = MagicMock()

        with patch(
            "simsentry.runner._get_rosbag_recorder",
            return_value=(mock_start, mock_stop),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "start_rosbag" in result.phases_completed
        assert "stop_rosbag" in result.phases_completed
        mock_start.assert_called_once()
        assert mock_start.call_args.args[0] == Path("/tmp/ss_test")
        mock_stop.assert_called_once_with(fake_proc, fake_log_fh)

    def test_no_license_records_no_bag(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """With simsentry-pro and no license the run records no bag and says so."""
        mock_start = MagicMock()
        mock_stop = MagicMock()
        with (
            patch(
                "simsentry.runner._get_rosbag_recorder",
                return_value=(mock_start, mock_stop),
            ),
            patch(
                "simsentry.runner._get_pro_license_gate",
                return_value=(_refuse_pro_license, _NoProLicense),
            ),
            caplog.at_level(logging.WARNING, logger="simsentry.runner"),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "start_rosbag" not in result.phases_completed
        mock_start.assert_not_called()
        mock_stop.assert_not_called()
        assert (
            f"[{sample_seed.id}] Phase 11: no rosbag, so the gates read the topic streams. "
            "Recording a rosbag requires a valid simsentry-pro license, but none was found."
        ) in caplog.messages

    def test_stop_runs_before_stop_metrics(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """Phase 14 (stop rosbag) precedes Phase 15 (stop metrics)."""
        fake_proc = MagicMock(spec=subprocess.Popen)
        fake_proc.pid = 5555
        fake_proc.poll.return_value = None
        mock_start = MagicMock(return_value=(fake_proc, MagicMock()))
        mock_stop = MagicMock()

        with patch(
            "simsentry.runner._get_rosbag_recorder",
            return_value=(mock_start, mock_stop),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        phases = result.phases_completed
        assert phases.index("start_rosbag") < phases.index("stop_rosbag")
        assert phases.index("stop_rosbag") < phases.index("stop_metrics")

    def test_pro_not_installed_skips_rosbag(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """Default fixture state: recorder extension returns ``None``."""
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "start_rosbag" not in result.phases_completed
        assert "stop_rosbag" not in result.phases_completed

    def test_an_engine_that_records_no_rosbag_logs_why(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An engine whose adapter records no bag skips the recorder, with Pro installed or not."""
        mock_start = MagicMock()
        with (
            patch(
                "simsentry.runner._get_rosbag_recorder",
                return_value=(mock_start, MagicMock()),
            ) as m_get_recorder,
            patch.object(
                GazeboAdapter, "record_rosbag", new_callable=PropertyMock, return_value=False
            ),
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        m_get_recorder.assert_not_called()
        mock_start.assert_not_called()
        assert (
            f"[{sample_seed.id}] Phase 11: Skipping the rosbag recorder "
            "(the rosbag recorder does not support this engine)"
        ) in caplog.messages

    def test_start_failure_is_non_fatal(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """A failing ``start_rosbag`` must not break the scenario."""
        mock_start = MagicMock(side_effect=FileNotFoundError("ros2 not on PATH"))
        mock_stop = MagicMock()

        with patch(
            "simsentry.runner._get_rosbag_recorder",
            return_value=(mock_start, mock_stop),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert "start_rosbag" not in result.phases_completed
        assert "stop_rosbag" not in result.phases_completed
        mock_stop.assert_not_called()

    def test_stop_runs_on_nav_goal_failure(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
    ) -> None:
        """When send_nav_goal raises, the recorder is still stopped."""
        fake_proc = MagicMock(spec=subprocess.Popen)
        fake_proc.pid = 5555
        fake_proc.poll.return_value = None
        fake_log_fh = MagicMock()
        mock_start = MagicMock(return_value=(fake_proc, fake_log_fh))
        mock_stop = MagicMock()

        _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError("nav goal blew up")

        with patch(
            "simsentry.runner._get_rosbag_recorder",
            return_value=(mock_start, mock_stop),
        ):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        mock_stop.assert_called_once_with(fake_proc, fake_log_fh)


def _record_a_bag(mocks: dict) -> MagicMock:
    """Stand in a recorder that writes a minimal ``<work_dir>/rosbag/`` during the run.

    Returns:
        The recorder's process handle.
    """
    fake_proc = MagicMock(spec=subprocess.Popen)
    fake_proc.pid = 5555
    fake_proc.poll.return_value = None

    def start(work_dir: Path, extra_topics: tuple = ()) -> tuple[MagicMock, MagicMock]:
        (work_dir / "rosbag").mkdir(parents=True, exist_ok=True)
        return fake_proc, MagicMock()

    mocks["_get_rosbag_recorder"].return_value = (start, MagicMock())
    return fake_proc


def _a_low_scan():
    """Give the Gazebo adapter under test the reference Carter's low scan."""
    low_scan = LowScan(
        topic="/scan_low",
        origin=ScanOffset(x=0.1, y=0.0, yaw=0.0, frame="low_lidar"),
    )
    return patch.object(GazeboAdapter, "low_scan", new_callable=PropertyMock, return_value=low_scan)


def _first_samples(waiting: list[str], **changes: object) -> FirstSamplesWait:
    """Return a stream wait's result: on time, or with *changes* to its record."""
    record: dict[str, object] = {
        "what": "the topic streams' first messages and a moving clock",
        "ended": "limit" if waiting else "done",
        "reader": "/clock",
        "reading_age_s": 0.0,
        "limit_s": 20.0,
        "wall_s": 20.0 if waiting else 1.0,
        "sim_s": 20.0 if waiting else 1.0,
        "past_limit_s": 0.0,
        "longest_still_s": 0.1,
        "still_stretches": 0,
        "still_sum_s": 0.0,
        "stood_still_s": 0.0,
    }
    record.update(changes)
    return FirstSamplesWait(waiting=waiting, record=SimWaitRecord.model_validate(record))


class TestGateStreamsAndOwnedProcesses:
    """The goal waits for every gate stream, and the owned processes are read after the drive."""

    def test_streams_whose_control_reader_received_nothing_end_the_run_as_the_readers(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            ["/odom"],
            ended="topic_readers_silent",
            wall_s=140.0,
            sim_s=140.0,
            past_limit_s=120.0,
            control_started_s=20.0,
            control_sim_s=120.0,
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == TOPIC_READERS_SILENT_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            "topic_readers_silent: the run waited 20 s for the topic streams' first messages "
            "and a moving clock, and /odom recorded no message. A second subscriber, started on "
            "/clock, received no message in 120 s while the simulation clock, read from /clock, "
            "advanced 120 s."
        )
        mocks["send_nav_goal"].assert_not_called()

    def test_a_control_reader_that_ends_after_every_read_stream_arrived_lets_the_goal_go_out(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            [],
            ended="topic_readers_silent",
            wall_s=140.0,
            sim_s=140.0,
            past_limit_s=120.0,
            control_started_s=20.0,
            control_sim_s=120.0,
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status != TOPIC_READERS_SILENT_STATUS
        mocks["send_nav_goal"].assert_called_once()

    def test_the_stream_wait_is_given_a_control_reader_for_the_streams_the_run_reads(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        collector = mocks["mock_collector"]

        run_scenario(sample_seed, work_dir=tmp_path)

        start_control = collector.wait_for_first_samples.call_args.kwargs["start_control"]
        collector.streams_without_sample.return_value = ["/odom"]
        assert start_control() is collector.start_clock_control.return_value
        collector.start_clock_control.reset_mock()
        collector.streams_without_sample.return_value = []
        assert start_control() is None
        collector.start_clock_control.assert_not_called()

    def test_a_simulator_that_stood_still_ends_the_run_as_its_own_error(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            ["/odom"],
            ended="simulator_stopped",
            wall_s=123.0,
            sim_s=2.0,
            past_limit_s=103.0,
            stood_still_s=120.2,
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SIMULATOR_STOPPED_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            "simulator_stopped: the simulation clock, read from /clock, did not advance for "
            "120 s while the run waited for the topic streams' first messages and a moving clock."
        )
        mocks["send_nav_goal"].assert_not_called()

    def test_a_clock_that_stood_still_ends_the_run_even_when_every_stream_started(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            [],
            ended="simulator_stopped",
            wall_s=121.0,
            sim_s=0.0,
            past_limit_s=101.0,
            stood_still_s=120.1,
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == SIMULATOR_STOPPED_STATUS
        mocks["send_nav_goal"].assert_not_called()

    def test_the_stream_wait_reads_the_runs_clock_subscriber_on_gazebo(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters

        run_scenario(sample_seed, work_dir=tmp_path)

        progress = mocks["mock_collector"].wait_for_first_samples.call_args.kwargs["progress"]
        assert progress is mocks["SimClockMonitor"].return_value

    def test_the_time_the_stream_wait_ran_past_its_limit_is_left_out_of_the_budget(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            [], wall_s=51.0, sim_s=20.0, past_limit_s=31.0
        )

        with patch.object(
            SetupBudget, "exclude", autospec=True, side_effect=SetupBudget.exclude
        ) as m_exclude:
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert 31.0 in [call.args[1] for call in m_exclude.call_args_list]

    def test_a_stream_with_no_message_ends_the_run_before_the_goal(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(["/odom"])

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == GATE_STREAM_NOT_STARTED_STATUS
        assert result.error_message == (
            "gate_stream_not_started: /odom recorded no message within 20 s (20 s on the "
            "simulation clock) of starting, so the goal was not sent. Nav2 or a gate reads it."
        )
        mocks["send_nav_goal"].assert_not_called()

    def test_a_stream_whose_reader_exited_names_the_exit_and_last_line(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        collector = _mock_all_adapters["mock_collector"]
        collector.wait_for_first_samples.return_value = _first_samples(["/odom"])
        collector.reader_exits.return_value = [
            'the /odom subscriber exited with code 1 after printing "xmlrpc.client.Fault: <Fault 1>"'
        ]

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.error_kind == "infrastructure"
        assert result.error_message == (
            "gate_stream_not_started: /odom recorded no message within 20 s (20 s on the "
            "simulation clock) of starting, so the goal was not sent. Nav2 or a gate reads it. "
            'The /odom subscriber exited with code 1 after printing "xmlrpc.client.Fault: <Fault 1>".'
        )
        collector.reader_exits.assert_called_once_with(["/odom"])
        calls = [name for name, _args, _kwargs in collector.mock_calls]
        assert calls.index("reader_exits") < calls.index("stop")

    def test_the_stream_error_gives_each_exited_reader_a_sentence(self) -> None:
        text = gate_streams_not_started_text(
            ["/odom", "/scan"],
            _first_samples(["/odom", "/scan"]).record,
            [
                'the /odom subscriber exited with code 1 after printing "a"',
                "the /scan subscriber exited with signal SIGSEGV and printed nothing",
            ],
        )
        assert text.endswith(
            'reads it. The /odom subscriber exited with code 1 after printing "a". '
            "The /scan subscriber exited with signal SIGSEGV and printed nothing."
        )

    def test_the_stream_error_says_when_the_control_reader_received_the_clock(self) -> None:
        record = _first_samples(
            ["/odom"], wall_s=41.0, sim_s=41.0, control_started_s=20.0, control_heard_s=21.0
        ).record
        text = gate_streams_not_started_text(["/odom"], record, [])
        assert text.endswith(
            "reads it. A second subscriber, started on /clock 20 s into the wait, received a "
            "message 1 s later."
        )

    def test_a_silent_scan_nothing_reads_starts_no_control_reader(self, tmp_path: Path) -> None:
        collector = MagicMock()
        collector.streams_without_sample.return_value = ["/scan"]
        with patch("simsentry.runner.amcl_reads_scan", return_value=False):
            assert stream_wait_control(collector, tmp_path / "nav2_params.yaml")() is None
        collector.start_clock_control.assert_not_called()
        with patch("simsentry.runner.amcl_reads_scan", return_value=True):
            control = stream_wait_control(collector, tmp_path / "nav2_params.yaml")()
        assert control is collector.start_clock_control.return_value

    def test_a_silent_scan_does_not_hold_a_clearance_gated_goal(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The clearance gate reads the world, so only Nav2 can need /scan."""
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(["/scan"])
        seed = sample_seed.model_copy(deep=True)
        seed.gates.min_clearance_m = GateMinNumber(min=0.25)

        with patch("simsentry.runner.amcl_reads_scan", return_value=False):
            result = run_scenario(seed, work_dir=tmp_path)

        assert result.nav_status != GATE_STREAM_NOT_STARTED_STATUS
        mocks["send_nav_goal"].assert_called_once()

    def test_a_silent_scan_ends_the_run_when_amcl_reads_it(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Nav2 would fail the goal on it, and no check would type that as a silence."""
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(["/scan"])
        assert sample_seed.gates.min_clearance_m is None

        with patch("simsentry.runner.amcl_reads_scan", return_value=True) as m_reads:
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == GATE_STREAM_NOT_STARTED_STATUS
        mocks["send_nav_goal"].assert_not_called()
        m_reads.assert_called_once_with(tmp_path / "nav2_params.yaml")

    def test_a_silent_scan_only_warns_when_amcl_does_not_read_it(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(["/scan"])
        assert sample_seed.gates.min_clearance_m is None

        with (
            patch("simsentry.runner.amcl_reads_scan", return_value=False),
            caplog.at_level(logging.WARNING, logger="simsentry.runner"),
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        mocks["send_nav_goal"].assert_called_once()
        assert "AMCL reads another topic, so the run sends the goal" in caplog.text

    def test_the_wait_starts_after_the_collector_with_its_limits(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        mocks["mock_collector"].start.assert_called_once_with(
            StackInputLimits(scan_s=1.0, odom_s=1.0),
            StackFrames(
                global_frame="map", odom_frame="odom", transform_tolerance_s=1.0, broadcasts=True
            ),
        )
        timeout_s, _ = mocks["mock_collector"].wait_for_first_samples.call_args.args
        assert timeout_s == 20.0

    def test_a_gazebo_run_waits_for_the_silence_checks_recorder(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        run_scenario(sample_seed, work_dir=tmp_path)

        _, also_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        assert also_waiting() == []
        mocks["mock_collector"].stack_recorder_missing.return_value = ["no /odom message"]
        assert also_waiting() == ["no /odom message"]

    def test_the_recorder_is_asked_with_the_newest_clock_sample(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The bag's first /odom stamp must be at or before dispatch, the newest clock sample."""
        mocks = _mock_all_adapters
        mocks["mock_clock_monitor"].latest_s.return_value = 61.25
        run_scenario(sample_seed, work_dir=tmp_path)

        _, also_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        mocks["mock_collector"].stack_recorder_missing.reset_mock()
        also_waiting()
        mocks["mock_collector"].stack_recorder_missing.assert_called_once_with(61.25)

    def test_the_wait_holds_for_the_bag_and_the_silence_checks_recorder(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        mocks["_get_rosbag_subscription_check"].return_value = MagicMock(
            return_value=["the rosbag's /scan"]
        )
        run_scenario(sample_seed, work_dir=tmp_path)

        _, also_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        mocks["mock_collector"].stack_recorder_missing.return_value = ["no /odom message"]
        assert also_waiting() == ["the rosbag's /scan", "no /odom message"]

    def test_an_isaac_run_does_not_wait_for_the_silence_checks_recorder(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].stack_recorder_missing.return_value = ["no /odom message"]
        cls, _ = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        _, also_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        assert also_waiting is None

    def test_a_recorder_with_no_transform_at_the_bound_lets_the_goal_out(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mocks = _mock_all_adapters
        mocks["mock_collector"].stack_recorder_missing.return_value = [
            "no /odom message",
            "no map to odom transform on /tf",
        ]
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            [], wall_s=20.0, sim_s=20.0
        )

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        mocks["send_nav_goal"].assert_called_once()
        assert (
            "The silence-check recorder had recorded no /odom message and no map to odom transform "
            "on /tf 20 s after the wait began, so the run sends the goal and may not measure the "
            "age of the map to odom transform"
        ) in caplog.text

    def test_a_run_that_ends_before_the_goal_logs_no_timeout_warning(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Both timeout warnings say the goal goes out, so neither is logged when none is sent."""
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        mocks["_get_rosbag_subscription_check"].return_value = MagicMock(
            return_value=["the rosbag's /odom"]
        )
        mocks["mock_collector"].stack_recorder_missing.return_value = ["no /odom message"]
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(["/odom"])

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.nav_status == GATE_STREAM_NOT_STARTED_STATUS
        mocks["send_nav_goal"].assert_not_called()
        assert "goal goes out" not in caplog.text

    def test_a_recording_bag_joins_the_wait(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        check = MagicMock(return_value=["the rosbag's /scan"])
        mocks["_get_rosbag_subscription_check"].return_value = check

        run_scenario(sample_seed, work_dir=tmp_path)

        _, bag_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        assert bag_waiting() == ["the rosbag's /scan"]
        check.assert_called_with(tmp_path)

    def test_a_recording_bag_records_the_low_scan_without_waiting_for_it(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """No gate reads the low scan, so the goal does not wait for the bag to subscribe to it."""
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        start, _ = mocks["_get_rosbag_recorder"].return_value
        recorder = MagicMock(side_effect=start)
        mocks["_get_rosbag_recorder"].return_value = (recorder, MagicMock())
        check = MagicMock(return_value=[])
        mocks["_get_rosbag_subscription_check"].return_value = check

        with _a_low_scan():
            run_scenario(sample_seed, work_dir=tmp_path)

        _, bag_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        bag_waiting()
        check.assert_called_with(tmp_path)
        assert recorder.call_args.kwargs["extra_topics"] == ("/scan_low",)

    def test_a_recorder_that_exited_leaves_the_wait(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        recorder = _record_a_bag(mocks)
        mocks["_get_rosbag_subscription_check"].return_value = MagicMock(
            return_value=["the rosbag's /scan"]
        )

        run_scenario(sample_seed, work_dir=tmp_path)

        _, bag_waiting = mocks["mock_collector"].wait_for_first_samples.call_args.args
        recorder.poll.return_value = 1
        assert bag_waiting() == []

    def test_a_recorder_that_never_subscribes_leaves_the_run_to_the_streams(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        mocks["_get_rosbag_subscription_check"].return_value = MagicMock(
            return_value=["the rosbag's /scan"]
        )
        mocks["mock_collector"].wait_for_first_samples.return_value = _first_samples(
            [], wall_s=20.0, sim_s=20.0
        )

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        mocks["send_nav_goal"].assert_called_once()
        assert "the rosbag's /scan not subscribed 20 s after the wait began" in caplog.text

    def test_an_exit_seen_after_the_drive_is_named_and_the_verdict_stays(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        mocks["send_nav_goal"].side_effect = lambda **_kwargs: (
            setattr(mocks["rsp_proc"].poll, "return_value", 1)
            or {"status": "succeeded", "duration_s": 12.5, "raw_output": ""}
        )

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert [(e.name, e.status, e.role) for e in result.owned_process_exits] == [
            ("robot_state_publisher", "code 1", "named")
        ]

    def test_a_bag_that_exited_during_the_drive_is_not_analyzed(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        mocks = _mock_all_adapters
        _record_a_bag(mocks)
        bag_proc = mocks["_get_rosbag_recorder"].return_value[0](tmp_path)[0]
        bag_proc.poll.return_value = -9
        analyzer = MagicMock()
        mocks["_get_rosbag_analyzer"].return_value = analyzer

        result = run_scenario(sample_seed, work_dir=tmp_path)

        analyzer.assert_not_called()
        assert [e.name for e in result.owned_process_exits] == ["the rosbag recorder"]


class TestRosbagAnalysis:
    """Runner extension point ``_get_rosbag_analyzer`` and its integration.

    The analyzer runs between Phase 15 (stop metrics) and Phase 16
    (evaluate nav result). On success it populates
    ``snapshot.rosbag_metrics``; on failure it logs and leaves the
    snapshot untouched so the polling values drive the gate verdict.
    """

    def test_a_prior_seeds_bag_is_not_analyzed(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A bag left in a shared work_dir by an earlier seed never feeds this seed's gates."""
        (tmp_path / "rosbag").mkdir()
        mock_analyze = MagicMock()

        with patch("simsentry.runner._get_rosbag_analyzer", return_value=mock_analyze):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        mock_analyze.assert_not_called()

    def test_no_pro_skips_analysis(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """Default fixture state: analyzer extension returns ``None``."""
        _record_a_bag(_mock_all_adapters)

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert "rosbag_analysis" not in result.phases_completed
        assert result.metrics is not None
        assert result.metrics.rosbag_metrics is None

    def test_analyzer_hydrates_snapshot(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A configured analyzer's return value lands on the snapshot."""
        _record_a_bag(_mock_all_adapters)

        rb = RosbagMetrics(
            max_speed_mps=1.3,
            min_lidar_range_m=0.22,
            message_counts={"/odom": 120, "/scan": 60},
            bag_duration_s=12.0,
        )
        mock_analyze = MagicMock(return_value=rb)

        with patch(
            "simsentry.runner._get_rosbag_analyzer",
            return_value=mock_analyze,
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert "rosbag_analysis" in result.phases_completed
        assert result.metrics is not None
        assert result.metrics.rosbag_metrics is not None
        assert result.metrics.rosbag_metrics.max_speed_mps == 1.3
        mock_analyze.assert_called_once()
        assert mock_analyze.call_args.args[0] == tmp_path / "rosbag"
        assert "outline" not in mock_analyze.call_args.kwargs

    def test_missing_bag_dir_skips_analysis(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """If Phase 11 never produced a bag directory, skip cleanly."""
        mock_analyze = MagicMock()
        # Intentionally do NOT create tmp_path / "rosbag".

        with patch(
            "simsentry.runner._get_rosbag_analyzer",
            return_value=mock_analyze,
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert "rosbag_analysis" not in result.phases_completed
        mock_analyze.assert_not_called()

    def test_analyzer_returning_none_is_non_fatal(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A ``None`` result leaves ``rosbag_metrics`` unset; no crash."""
        _record_a_bag(_mock_all_adapters)
        mock_analyze = MagicMock(return_value=None)

        with patch(
            "simsentry.runner._get_rosbag_analyzer",
            return_value=mock_analyze,
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert "rosbag_analysis" not in result.phases_completed
        assert result.metrics is not None
        assert result.metrics.rosbag_metrics is None

    def test_analyzer_exception_is_non_fatal(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """Analyzer raising an exception must not break the run."""
        _record_a_bag(_mock_all_adapters)
        mock_analyze = MagicMock(side_effect=RuntimeError("boom"))

        with patch(
            "simsentry.runner._get_rosbag_analyzer",
            return_value=mock_analyze,
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.status == "passed"
        assert "rosbag_analysis" not in result.phases_completed
        assert result.metrics is not None
        assert result.metrics.rosbag_metrics is None


class TestReplayBundleOnErrorPath:
    """A failed scenario must still produce a replay bundle when ``replay_dir``
    is set. The bundle is the user's only material for diagnosing the run."""

    def test_bundle_saved_on_handled_failure(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """Nav2 launch raises → ``_make_result`` fires → finally still saves the bundle."""
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("Nav2 timed out")

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            result = run_scenario(
                sample_seed,
                work_dir=tmp_path / "work",
                replay_dir=tmp_path / "report",
            )

        assert result.status == "error"
        m_save.assert_called_once()
        kwargs = m_save.call_args.kwargs
        assert kwargs["output_dir"] == tmp_path / "report"
        assert kwargs["result"] is result

    def test_bundle_saved_when_keyboard_interrupt_aborts_run(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """An interrupt still goes on to the caller, and the bundle names it.

        A plain Ctrl-C carries no signal name and reads as SIGINT.
        """
        _mock_all_adapters["params_from_seed"].side_effect = KeyboardInterrupt()

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            with pytest.raises(KeyboardInterrupt):
                run_scenario(
                    sample_seed,
                    work_dir=tmp_path / "work",
                    replay_dir=tmp_path / "report",
                )

        m_save.assert_called_once()
        kwargs = m_save.call_args.kwargs
        assert kwargs["output_dir"] == tmp_path / "report"
        saved = kwargs["result"]
        assert saved.seed_id == sample_seed.id
        assert saved.status == "error"
        assert saved.error_kind == "interrupted"
        assert saved.error_message == (
            "Interrupted by SIGINT before the scenario finished, so there is no verdict."
        )
        assert saved.phases_completed[-1] == "cleanup"

    def test_a_sigterm_names_itself_in_the_bundle(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        _mock_all_adapters["params_from_seed"].side_effect = KeyboardInterrupt("SIGTERM")

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
                run_scenario(
                    sample_seed,
                    work_dir=tmp_path / "work",
                    replay_dir=tmp_path / "report",
                )

        assert m_save.call_args.kwargs["result"].error_message.startswith(
            "Interrupted by SIGTERM before the scenario finished"
        )

    def test_a_signal_during_cleanup_lets_the_teardown_finish_and_still_stops_the_run(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        _restore_signal_handlers,
    ) -> None:
        """A signal that arrives in Phase 18 must not leave the engine running.

        Every later signal is logged, so the teardown has to raise the one it
        recorded, or nothing would stop the next scenario.
        """
        install_interrupt_handlers()

        def _signal_during_the_save(**_kwargs: object) -> None:
            os.kill(os.getpid(), signal.SIGTERM)

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            m_save.side_effect = _signal_during_the_save
            with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
                run_scenario(
                    sample_seed,
                    work_dir=tmp_path / "work",
                    replay_dir=tmp_path / "report",
                )

        m_save.assert_called_once()
        # The engine teardown follows the bundle save; skipping it would leave
        # this run's gzserver and Xvfb for the next one.
        _mock_all_adapters["kill_gazebo"].assert_called_once()
        assert m_save.call_args.kwargs["result"].status == "passed"

    def test_the_map_is_where_scenario_map_yaml_path_says(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        run_scenario(sample_seed, work_dir=tmp_path / "work")

        kwargs = _mock_all_adapters["generate_map"].call_args.kwargs
        written = Path(kwargs["output_dir"]) / f"{kwargs['name_prefix']}.yaml"
        assert written == scenario_map_yaml_path(tmp_path / "work", sample_seed.id)

    def test_a_signal_in_the_drive_stops_the_collector_without_reading_it(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        _restore_signal_handlers,
    ) -> None:
        """Phase 18 discards the snapshot, so reading the recordings would only delay the exit."""
        install_interrupt_handlers()
        _mock_all_adapters["send_nav_goal"].side_effect = lambda *a, **k: os.kill(
            os.getpid(), signal.SIGTERM
        )
        collector = _mock_all_adapters["mock_collector"]

        with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
            run_scenario(sample_seed, work_dir=tmp_path / "work")

        collector.stop_unread.assert_called_once_with()
        collector.stop.assert_not_called()

    def test_an_error_in_the_drive_without_a_signal_still_stops_the_collector(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError("goal client gone")
        collector = _mock_all_adapters["mock_collector"]

        run_scenario(sample_seed, work_dir=tmp_path / "work")

        collector.stop.assert_called()
        collector.stop_unread.assert_not_called()

    def test_the_result_is_passed_on_before_cleanup_stops_anything(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        passed_on: list[tuple[str, bool]] = []
        kill_nav2 = _mock_all_adapters["kill_nav2"]

        result = run_scenario(
            sample_seed,
            work_dir=tmp_path / "work",
            before_cleanup=lambda r: passed_on.append((r.status, kill_nav2.called)),
        )

        assert passed_on == [(result.status, False)]
        assert result.status == "passed"

    def test_an_error_in_the_callback_leaves_the_result(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def _raising(_result: ScenarioResult) -> None:
            raise OSError("no space left on device")

        result = run_scenario(sample_seed, work_dir=tmp_path / "work", before_cleanup=_raising)

        assert result.status == "passed"
        assert result.phases_completed[-1] == "cleanup"

    def test_an_interrupted_scenario_passes_on_no_result(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _mock_all_adapters["params_from_seed"].side_effect = KeyboardInterrupt("SIGTERM")
        passed_on: list[ScenarioResult] = []

        with pytest.raises(KeyboardInterrupt):
            run_scenario(sample_seed, work_dir=tmp_path / "work", before_cleanup=passed_on.append)

        assert passed_on == []

    def test_no_bundle_save_when_replay_dir_absent(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """Without ``replay_dir`` the runner does not invoke ``save_replay_bundle``,
        even on the failure path."""
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("Nav2 timed out")

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            result = run_scenario(
                sample_seed,
                work_dir=tmp_path / "work",
                replay_dir=None,
            )

        assert result.status == "error"
        m_save.assert_not_called()

    def test_bundle_saved_before_isaac_adapter_exit_on_failure(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """On the Isaac path ``save_replay_bundle`` must run before
        ``adapter.__exit__()``.

        ``SimulationApp.close()`` exits the Python process outright, so any
        cleanup placed after the Isaac teardown never runs in a real session.
        """
        _mock_all_adapters["launch_nav2"].side_effect = RuntimeError("Nav2 timed out")

        call_order: list[str] = []

        cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.__exit__.side_effect = lambda *a, **k: call_order.append("isaac_exit")

        def _save_side_effect(*args, **kwargs):
            call_order.append("save_replay")
            return None

        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=cls),
            patch(
                "simsentry.runner.save_replay_bundle",
                side_effect=_save_side_effect,
            ) as m_save,
        ):
            result = run_scenario(
                sample_seed,
                engine="isaac",
                work_dir=tmp_path / "work",
                replay_dir=tmp_path / "report",
            )

        assert result.status == "error"
        m_save.assert_called_once()
        assert call_order == ["save_replay", "isaac_exit"], (
            f"save_replay_bundle must run before adapter.__exit__(); got order: {call_order}"
        )


class TestEngineRunLogs:
    """The engine closes its run logs before the bundle copies them."""

    @staticmethod
    def _run(sample_seed: ScenarioSeed, inst: MagicMock, tmp_path: Path, save: MagicMock) -> None:
        with (
            patch("simsentry.runner._get_isaac_adapter", return_value=None),
            patch("simsentry.runner.save_replay_bundle", save),
        ):
            run_scenario(
                sample_seed,
                engine="isaac",
                work_dir=tmp_path / "work",
                replay_dir=tmp_path / "report",
                adapter_factory=lambda profile, headless: inst,
            )

    def test_a_caller_built_engine_closes_its_run_logs_before_the_bundle_is_saved(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        call_order: list[str] = []
        _cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.close_run_logs.side_effect = lambda: call_order.append("close_run_logs")
        save = MagicMock(
            side_effect=lambda *a, **k: (
                call_order.append("save_replay") or tmp_path / "report" / "replays" / sample_seed.id
            )
        )

        self._run(sample_seed, inst, tmp_path, save)

        assert call_order == ["close_run_logs", "save_replay"]
        inst.__exit__.assert_not_called()

    def test_a_log_close_that_raises_still_saves_the_bundle(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _cls, inst = _make_mock_isaac_adapter(tmp_path / "world.usda")
        inst.close_run_logs.side_effect = OSError("disk full")
        save = MagicMock(return_value=tmp_path / "report" / "replays" / sample_seed.id)

        with caplog.at_level(logging.ERROR, logger="simsentry.runner"):
            self._run(sample_seed, inst, tmp_path, save)

        save.assert_called_once()
        assert f"[{sample_seed.id}] Error closing the engine's run logs" in caplog.text


class TestLogsAfterTheEngineCloses:
    """A Gazebo bundle holds what the run and gzserver log while the engine closes."""

    def test_the_kill_line_reaches_the_bundled_logs(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "work"
        gz_log = work_dir / GZSERVER_LOG_NAME

        def _launch(*args: object, **kwargs: object) -> MagicMock:
            gz_log.write_text("server started\n", encoding="utf-8")
            return _mock_all_adapters["gz_proc"]

        def _kill(*args: object, **kwargs: object) -> None:
            logging.getLogger("simsentry.adapters.gazebo").warning(
                "gzserver did not exit after SIGINT; sending SIGKILL to the group"
            )
            with gz_log.open("a", encoding="utf-8") as fh:
                fh.write("server shutting down\n")

        _mock_all_adapters["launch_gazebo_headless"].side_effect = _launch
        _mock_all_adapters["kill_gazebo"].side_effect = _kill

        run_scenario(sample_seed, work_dir=work_dir, replay_dir=tmp_path / "out")

        bundle = tmp_path / "out" / "replays" / sample_seed.id
        bundled_log = (bundle / RUN_LOG_NAME).read_text(encoding="utf-8")
        assert "sending SIGKILL to the group" in bundled_log
        assert f"[{sample_seed.id}] Cleanup complete" in bundled_log
        assert (bundle / GZSERVER_LOG_NAME).read_text(encoding="utf-8") == (
            "server started\nserver shutting down\n"
        )

    def test_a_teardown_that_raises_still_reaches_the_bundled_log(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        def _kill(*args: object, **kwargs: object) -> None:
            logging.getLogger("simsentry.adapters.gazebo").warning(
                "gzserver did not exit after SIGINT; sending SIGKILL to the group"
            )
            raise OSError("kill failed")

        _mock_all_adapters["kill_gazebo"].side_effect = _kill

        run_scenario(sample_seed, work_dir=tmp_path / "work", replay_dir=tmp_path / "out")

        bundled_log = (tmp_path / "out" / "replays" / sample_seed.id / RUN_LOG_NAME).read_text(
            encoding="utf-8"
        )
        assert "sending SIGKILL to the group" in bundled_log
        assert f"[{sample_seed.id}] Error tearing down engine" in bundled_log
        assert f"[{sample_seed.id}] Cleanup complete" in bundled_log

    def test_an_engine_the_caller_closes_gets_no_second_copy(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        adapters: list[GazeboAdapter] = []

        def _factory(profile: object, headless: bool) -> GazeboAdapter:
            adapters.append(GazeboAdapter(profile))  # type: ignore[arg-type]
            return adapters[-1]

        run_scenario(
            sample_seed,
            work_dir=tmp_path / "work",
            replay_dir=tmp_path / "out",
            adapter_factory=_factory,
        )

        _mock_all_adapters["kill_gazebo"].assert_not_called()
        bundled_log = (tmp_path / "out" / "replays" / sample_seed.id / RUN_LOG_NAME).read_text(
            encoding="utf-8"
        )
        assert "Cleanup complete" not in bundled_log


class TestUnsavedBundle:
    """A run whose bundle was not saved keeps its files where a later seed cannot remove them."""

    @staticmethod
    def _block_the_bundle(report: Path, seed_id: str) -> None:
        (report / "replays").mkdir(parents=True)
        (report / "replays" / seed_id).write_text("not a folder\n", encoding="utf-8")

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_the_runs_files_move_aside_and_the_log_says_where(
        self, sample_seed: ScenarioSeed, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        work_dir = tmp_path / "work"
        self._block_the_bundle(tmp_path / "out", sample_seed.id)

        with caplog.at_level(logging.WARNING):
            result = run_scenario(sample_seed, work_dir=work_dir, replay_dir=tmp_path / "out")

        assert result.status == "passed"
        kept = work_dir / UNSAVED_RUNS_DIR / sample_seed.id
        assert f"[{sample_seed.id}] Phase 1: Validating seed" in (kept / RUN_LOG_NAME).read_text(
            encoding="utf-8"
        )
        assert not (work_dir / RUN_LOG_NAME).exists()
        record = BundleNotSaved.model_validate_json(
            (kept / bundle_not_saved_name(sample_seed.id)).read_text(encoding="utf-8")
        )
        assert record.seed_id == sample_seed.id
        assert f"The replay bundle was not saved. This run's files are in {kept}." in caplog.text

    def test_a_second_unsaved_run_of_a_seed_gets_its_own_folder(self, tmp_path: Path) -> None:
        for text in ("first run\n", "second run\n"):
            (tmp_path / RUN_LOG_NAME).write_text(text, encoding="utf-8")
            (tmp_path / "odom.log").write_text(text, encoding="utf-8")
            _set_aside_unsaved_run(tmp_path, "wh_nav_bas_001")

        unsaved = tmp_path / UNSAVED_RUNS_DIR
        assert (unsaved / "wh_nav_bas_001" / "odom.log").read_text() == "first run\n"
        assert (unsaved / "wh_nav_bas_001_2" / RUN_LOG_NAME).read_text() == "second run\n"
        assert not (tmp_path / "odom.log").exists()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_later_seed_in_the_folder_leaves_the_unsaved_files_alone(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        work_dir = tmp_path / "work"
        second = sample_seed.model_copy(update={"id": "wh_nav_bas_002"})
        self._block_the_bundle(tmp_path / "out", sample_seed.id)

        run_scenario(sample_seed, work_dir=work_dir, replay_dir=tmp_path / "out")
        run_scenario(second, work_dir=work_dir, replay_dir=tmp_path / "out")

        kept_log = work_dir / UNSAVED_RUNS_DIR / sample_seed.id / RUN_LOG_NAME
        assert f"[{sample_seed.id}] Cleanup complete" in kept_log.read_text(encoding="utf-8")
        assert (tmp_path / "out" / "replays" / "wh_nav_bas_002" / "result.json").is_file()


def _mkdtemp_giving(folder: Path) -> Callable[..., str]:
    """Return a ``tempfile.mkdtemp`` that gives *folder* to a call that names no parent folder."""
    real_mkdtemp = tempfile.mkdtemp

    def _mkdtemp(*args, dir=None, **kwargs) -> str:
        if dir is not None:
            return real_mkdtemp(*args, dir=dir, **kwargs)
        return str(folder)

    return _mkdtemp


class TestChildFilesFolder:
    """A Gazebo scenario's processes write their temporary files in a folder the scenario removes."""

    @staticmethod
    def _record_env_at_nav2_launch(mocks: dict, seen: dict) -> None:
        nav2_proc = mocks["launch_nav2"].return_value

        def _launch(*args, **kwargs):
            seen.update({name: os.environ.get(name) for name in ("TMPDIR", "TMP")})
            seen["env"] = dict(os.environ)
            return nav2_proc

        mocks["launch_nav2"].side_effect = _launch

    @pytest.mark.parametrize("end", ["passed", "failed", "timeout", "error", "interrupted"])
    def test_the_folder_is_in_the_work_folder_and_removed_at_every_end(
        self,
        _mock_all_adapters,
        sample_seed: ScenarioSeed,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        end: str,
    ) -> None:
        monkeypatch.setenv("TMPDIR", "/customer/tmp")
        monkeypatch.delenv("TMP", raising=False)
        seen: dict = {}
        self._record_env_at_nav2_launch(_mock_all_adapters, seen)
        if end == "failed":
            _mock_all_adapters["evaluate_gates"].return_value = GateResults(
                verdicts=[
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.FAILED,
                        expected="true",
                        actual="false (Nav2 aborted)",
                        message="FAIL: Nav2 aborted the goal [nav2]",
                    ),
                ],
                all_passed=False,
                evaluated=1,
                passed=0,
                failed=1,
                skipped=0,
                summary="0/1 gates passed",
            )
        elif end == "timeout":
            _mock_all_adapters["send_nav_goal"].return_value = {
                "status": "timeout",
                "duration_s": 60.0,
                "raw_output": "",
            }
        elif end == "error":
            _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError("goal client broke")
        elif end == "interrupted":
            _mock_all_adapters["send_nav_goal"].side_effect = KeyboardInterrupt
        work_dir = tmp_path / "work"

        with contextlib.ExitStack() as stack:
            if end == "interrupted":
                stack.enter_context(pytest.raises(KeyboardInterrupt))
            result = run_scenario(sample_seed, work_dir=work_dir, replay_dir=tmp_path / "out")
            assert result.status == end

        folder = Path(seen["TMPDIR"])
        assert folder.parent == work_dir
        assert folder.name.startswith(CHILD_FILES_PREFIX)
        assert seen["TMP"] == seen["TMPDIR"]
        assert seen["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert not folder.exists()
        assert os.environ["TMPDIR"] == "/customer/tmp"
        assert "TMP" not in os.environ
        assert not list(work_dir.glob(f"{CHILD_FILES_PREFIX}*"))

    def test_an_isaac_scenario_keeps_the_environment_it_was_given(
        self, _mock_all_adapters, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        seen: dict = {}
        cls, _ = _make_mock_isaac_adapter(tmp_path / "world.usda")
        self._record_env_at_nav2_launch(_mock_all_adapters, seen)

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            run_scenario(sample_seed, engine="isaac", work_dir=tmp_path)

        assert seen["TMPDIR"] == os.environ.get("TMPDIR")
        assert seen["env"].get("PYTHONDONTWRITEBYTECODE") == os.environ.get(
            "PYTHONDONTWRITEBYTECODE"
        )
        assert not list(tmp_path.glob(f"{CHILD_FILES_PREFIX}*"))

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_folder_that_cannot_be_made_is_the_scenarios_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        with patch(
            "simsentry.work_folder.tempfile.mkdtemp",
            side_effect=OSError(28, "No space left on device"),
        ):
            result = run_scenario(sample_seed, work_dir=tmp_path / "work", replay_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert "No space left on device" in (result.error_message or "")


class TestWorkFolderRemoval:
    """Whoever creates a work folder removes it, unless asked to keep it or a save failed."""

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_run_scenario_removes_the_folder_it_made(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        own = tmp_path / "simsentry_own"
        own.mkdir()

        with patch("simsentry.runner.tempfile.mkdtemp", side_effect=_mkdtemp_giving(own)):
            run_scenario(sample_seed, replay_dir=tmp_path / "out")

        assert not own.exists()
        assert (tmp_path / "out" / "replays" / sample_seed.id / RUN_LOG_NAME).is_file()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_run_scenario_keeps_its_folder_when_the_bundle_was_not_saved(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        own = tmp_path / "simsentry_own"
        own.mkdir()
        TestUnsavedBundle._block_the_bundle(tmp_path / "out", sample_seed.id)

        with patch("simsentry.runner.tempfile.mkdtemp", side_effect=_mkdtemp_giving(own)):
            run_scenario(sample_seed, replay_dir=tmp_path / "out")

        assert (
            own / UNSAVED_RUNS_DIR / sample_seed.id / bundle_not_saved_name(sample_seed.id)
        ).is_file()

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_folder_the_caller_passed_is_left_in_place(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        run_scenario(sample_seed, work_dir=tmp_path / "work", replay_dir=tmp_path / "out")

        assert (tmp_path / "work" / RUN_LOG_NAME).is_file()

    @pytest.mark.usefixtures("_mock_all_adapters")
    @pytest.mark.parametrize("keep", [False, True])
    def test_a_sequential_suite_removes_its_folder_unless_kept(
        self, sample_seed: ScenarioSeed, tmp_path: Path, keep: bool
    ) -> None:
        suite_dir = tmp_path / "simsentry_run_x"
        suite_dir.mkdir()

        with patch("simsentry.runner.tempfile.mkdtemp", side_effect=_mkdtemp_giving(suite_dir)):
            run_suite([sample_seed], replay_dir=tmp_path / "out", keep_work_dir=keep)

        assert suite_dir.exists() is keep

    @pytest.mark.usefixtures("_mock_all_adapters")
    def test_a_sequential_suite_keeps_its_folder_after_a_failed_save(
        self, sample_seed: ScenarioSeed, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        suite_dir = tmp_path / "simsentry_run_x"
        suite_dir.mkdir()
        second = sample_seed.model_copy(update={"id": "wh_nav_bas_002"})
        TestUnsavedBundle._block_the_bundle(tmp_path / "out", sample_seed.id)

        with (
            patch("simsentry.runner.tempfile.mkdtemp", side_effect=_mkdtemp_giving(suite_dir)),
            caplog.at_level(logging.WARNING),
        ):
            run_suite([sample_seed, second], replay_dir=tmp_path / "out")

        kept = suite_dir / UNSAVED_RUNS_DIR / sample_seed.id
        assert (kept / bundle_not_saved_name(sample_seed.id)).is_file()
        assert f"Kept the work directory {suite_dir}: 1 replay bundle(s)" in caplog.text
        assert f"{sample_seed.id} in {kept}" in caplog.text

    def test_an_interrupted_suite_removes_its_folder(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        suite_dir = tmp_path / "simsentry_run_x"
        suite_dir.mkdir()

        with (
            patch("simsentry.runner.tempfile.mkdtemp", side_effect=_mkdtemp_giving(suite_dir)),
            patch("simsentry.runner.run_scenario", side_effect=KeyboardInterrupt),
            pytest.raises(KeyboardInterrupt),
        ):
            run_suite([sample_seed], replay_dir=tmp_path / "out")

        assert not suite_dir.exists()

    @pytest.mark.parametrize("reps", [1, 2])
    @pytest.mark.parametrize("keep", [False, True])
    def test_the_pool_runs_in_a_folder_it_removes_unless_kept(
        self, sample_seed: ScenarioSeed, tmp_path: Path, reps: int, keep: bool
    ) -> None:
        seen: dict = {}

        def _fake_pool(payloads, worker_fn, *, on_result, base_dir, **kwargs):
            seen["base_dir"] = base_dir
            seen["existed"] = base_dir.is_dir()
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed", engine="gazebo"),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [sample_seed, sample_seed.model_copy(update={"id": "wh_nav_bas_002"})],
                parallel=2,
                reps=reps,
                keep_work_dir=keep,
            )

        assert seen["existed"]
        assert seen["base_dir"].name.startswith("simsentry_pool_")
        assert seen["base_dir"].exists() is keep
        if keep:
            shutil.rmtree(seen["base_dir"])

    def test_the_pool_folder_is_kept_when_a_worker_recorded_a_failed_save(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        seen: dict = {}

        def _fake_pool(payloads, worker_fn, *, on_result, base_dir, **kwargs):
            seen["base_dir"] = base_dir
            (base_dir / "worker_0").mkdir()
            (base_dir / "worker_0" / bundle_not_saved_name(sample_seed.id)).write_text("{}")
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed", engine="gazebo"),
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [sample_seed, sample_seed.model_copy(update={"id": "wh_nav_bas_002"})],
                parallel=2,
            )

        assert seen["base_dir"].is_dir()
        shutil.rmtree(seen["base_dir"])


class TestLostWorkerBundleNotSaved:
    """A stub bundle that cannot be saved keeps the worker's folder."""

    def test_a_failed_stub_save_records_it_in_the_workers_folder(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        worker_dir = tmp_path / "pool" / "worker_0"
        worker_dir.mkdir(parents=True)
        (worker_dir / WORKER_LOG_NAME).write_text("worker lines\n")
        TestUnsavedBundle._block_the_bundle(tmp_path / "out", sample_seed.id)
        lost = WorkerLostError(
            "Worker 0 ended by signal SIGKILL.", worker_id=0, work_dir=worker_dir
        )
        result = ScenarioResult(
            seed_id=sample_seed.id,
            status="error",
            engine="gazebo",
            error_message=str(lost),
            error_kind="infrastructure",
        )

        _save_lost_worker_bundle(sample_seed, result, tmp_path / "out", None, lost, None)

        assert (worker_dir / bundle_not_saved_name(sample_seed.id)).is_file()

    def test_a_stub_that_was_not_saved_is_not_named_in_the_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        worker_dir = tmp_path / "pool" / "worker_0"
        worker_dir.mkdir(parents=True)
        TestUnsavedBundle._block_the_bundle(tmp_path / "out", sample_seed.id)
        lost = WorkerLostError(
            "Worker 0 ended by signal SIGKILL while it ran this scenario.",
            worker_id=0,
            work_dir=worker_dir,
        )

        result = _lost_worker_result(
            sample_seed,
            lost,
            tmp_path / "out",
            "The replay bundle",
            None,
            engine="gazebo",
            suite_started_at=None,
            project_config=None,
            site_policy=None,
            robot_top_speed_mps=None,
            robot_top_speed_source=None,
        )

        assert result.error_message == (
            "Worker 0 ended by signal SIGKILL while it ran this scenario."
        )
        assert (worker_dir / bundle_not_saved_name(sample_seed.id)).is_file()

    def test_a_saved_stub_is_named_in_the_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        worker_dir = tmp_path / "pool" / "worker_0"
        worker_dir.mkdir(parents=True)
        (worker_dir / WORKER_LOG_NAME).write_text("worker lines\n")
        lost = WorkerLostError(
            "Worker 0 ended by signal SIGKILL while it ran this scenario.",
            worker_id=0,
            work_dir=worker_dir,
        )

        result = _lost_worker_result(
            sample_seed,
            lost,
            tmp_path / "out",
            "The replay bundle",
            None,
            engine="gazebo",
            suite_started_at=None,
            project_config=None,
            site_policy=None,
            robot_top_speed_mps=None,
            robot_top_speed_source=None,
        )

        bundle = tmp_path / "out" / "replays" / sample_seed.id
        assert result.error_message.endswith(
            f"The replay bundle contains the worker's log ({WORKER_LOG_NAME}) and the logs its "
            "processes left."
        )
        assert (
            ScenarioResult.model_validate_json(
                (bundle / "result.json").read_text(encoding="utf-8")
            ).error_message
            == result.error_message
        )
        assert (bundle / WORKER_LOG_NAME).read_text() == "worker lines\n"

    def test_a_failed_worker_log_copy_is_recorded(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        worker_dir = tmp_path / "worker_0"
        worker_dir.mkdir()
        (worker_dir / WORKER_LOG_NAME).write_text("worker lines\n")
        bundle = tmp_path / "out" / "replays" / sample_seed.id
        bundle.mkdir(parents=True)

        with patch("simsentry.runner.shutil.copy2", side_effect=OSError("disk full")):
            _copy_worker_log(sample_seed, worker_dir, bundle)

        assert (worker_dir / bundle_not_saved_name(sample_seed.id)).is_file()


class TestBuiltinContactExcludeLinks:
    """robot.contact_exclude_links from simsentry.yaml applies to built-ins."""

    def test_user_excludes_merged_into_profile(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                contact_exclude_links=["front_skid"],
            ),
        )
        run_scenario(
            sample_seed,
            headless=True,
            work_dir=tmp_path,
            project_config=cfg,
        )

        profile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert profile.collision.exclude_links == ["front_skid"]
        # The shared registry profile must not be mutated by the merge.
        assert BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].collision.exclude_links == []

    def test_no_excludes_is_noop(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        cfg = ProjectConfig(robot=ConfigRobotConfig(model="turtlebot3_waffle"))
        run_scenario(
            sample_seed,
            headless=True,
            work_dir=tmp_path,
            project_config=cfg,
        )

        profile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert profile.collision.exclude_links == []

    def test_spawn_z_offset_folded_into_builtin_profile(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """robot.spawn_z_offset applies to built-ins too, like
        contact_exclude_links, without changing the shared registry profile."""
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                spawn_z_offset=0.05,
            ),
        )
        run_scenario(
            sample_seed,
            headless=True,
            work_dir=tmp_path,
            project_config=cfg,
        )

        profile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert profile.spawn_z_offset == 0.05
        assert BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].spawn_z_offset is None

    def test_footprint_override_folded_into_builtin_profile(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """robot.footprint replaces the profile's polygon and keeps its lidar origin."""
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                footprint=[(0.3, 0.3), (0.3, -0.3), (-0.3, -0.3), (-0.3, 0.3)],
            ),
        )
        run_scenario(
            sample_seed,
            headless=True,
            work_dir=tmp_path,
            project_config=cfg,
        )

        profile = _mock_all_adapters["spawn_from_seed"].call_args[0][1]
        assert profile.outline is not None
        assert profile.outline.footprint_source == "config"
        assert profile.outline.extent_m() == (0.6, 0.6)
        assert profile.outline.scan_offset_source == "profile"
        assert profile.outline.scan_offset.x == -0.064
        registry = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline
        assert registry is not None
        assert registry.footprint_source == "profile"


class TestSeedChecks:
    """Phase 1 runs ``simsentry validate``'s seed checks and stops on a FAIL."""

    @staticmethod
    def _start_in_shelf(sample_seed: ScenarioSeed) -> ScenarioSeed:
        """The fixture seed with its start moved into the shelf row at y=0."""
        return sample_seed.model_copy(
            update={
                "actors_robot": sample_seed.actors_robot.model_copy(
                    update={"start": Pose(x=-2.0, y=-0.5, yaw=0.0)}
                )
            }
        )

    @staticmethod
    def _human_on_a_shelf(x: float) -> DynamicActor:
        return DynamicActor(type="human", behavior="stationary", start=Pose(x=x, y=0.0, yaw=0.0))

    def test_a_seed_validate_fails_errors_before_the_world_is_generated(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        result = run_scenario(self._start_in_shelf(sample_seed), headless=True, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message == (
            "The seed fails simsentry validate: robot start pose (-2.00, -0.50) is inside "
            "a shelf AABB. Fix the seed before running it"
        )
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["spawn_from_seed"].assert_not_called()

    def test_an_isaac_run_refuses_before_the_engine_boots(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        cls, _inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(
                self._start_in_shelf(sample_seed), engine="isaac", work_dir=tmp_path
            )

        assert result.error_kind == "config"
        cls.assert_not_called()

    def test_a_smaller_robot_is_checked_against_its_own_radius(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A start 0.20 m from a shelf face stops the waffle and runs a burger on its own params."""
        seed = sample_seed.model_copy(
            update={
                "actors_robot": sample_seed.actors_robot.model_copy(
                    update={"start": Pose(x=-2.0, y=-1.45, yaw=0.0)}
                )
            }
        )
        params = tmp_path / "nav2.yaml"
        params.write_text("bt_navigator:\n  ros__parameters: {}\n", encoding="utf-8")
        burger = ProjectConfig(
            robot=ConfigRobotConfig(model="turtlebot3_burger"),
            navigation=NavigationConfig(nav2_params=params),
        )

        waffle_result = run_scenario(seed, headless=True, work_dir=tmp_path / "waffle")
        burger_result = run_scenario(
            seed, headless=True, work_dir=tmp_path / "burger", project_config=burger
        )

        assert waffle_result.error_kind == "config"
        assert waffle_result.error_message == (
            "The seed fails simsentry validate: clearance at start (0.20 m) is below the "
            "robot's planning radius (0.28 m). Fix the seed before running it"
        )
        assert burger_result.error_kind is None
        assert burger_result.status == "passed"

    def test_the_shipped_tune_checks_the_start_against_its_costmap_circle(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """The burger's outline clears a start 0.20 m from a shelf face and its tune does not."""
        seed = sample_seed.model_copy(
            update={
                "actors_robot": sample_seed.actors_robot.model_copy(
                    update={"start": Pose(x=-2.0, y=-1.45, yaw=0.0)}
                )
            }
        )
        burger = ProjectConfig(robot=ConfigRobotConfig(model="turtlebot3_burger"))

        result = run_scenario(seed, headless=True, work_dir=tmp_path, project_config=burger)

        assert result.error_kind == "robot_out_of_envelope"
        assert "the start pose is 0.20 m" in result.error_message
        assert "the 0.28 m robot_radius of this robot's Nav2 tune" in result.error_message

    def test_every_fail_is_quoted_on_one_line(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """The JUnit message and the summary keep only the first line."""
        seed = self._start_in_shelf(sample_seed).model_copy(
            update={"actors_dynamic": [self._human_on_a_shelf(1.0)]}
        )

        result = run_scenario(seed, headless=True, work_dir=tmp_path)

        assert result.error_kind == "config"
        message = result.error_message or ""
        assert len(message.splitlines()) == 1
        assert "robot start pose (-2.00, -0.50) is inside a shelf AABB; actor 0 (human)" in message
        assert "start footprint at (1.00, 0.00, yaw=0.00) overlaps a shelf AABB" in message

    def test_a_warn_never_stops_the_run(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(sample_seed, headless=True, work_dir=tmp_path)

        assert result.error_kind is None
        assert result.status == "passed"
        assert any("is below the time its route needs" in r.getMessage() for r in caplog.records)

    def test_checks_that_cannot_run_keep_the_run_going(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An unchecked scenario still produces real verdicts, so it never becomes a false pass."""

        def unavailable(
            seed: ScenarioSeed, geometry: object = None, outline: object = None
        ) -> None:
            raise RuntimeError("no geometry")

        monkeypatch.setattr("simsentry.tools.visualize_seed.validate_seed", unavailable)

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(sample_seed, headless=True, work_dir=tmp_path)

        assert result.error_kind is None
        assert result.status == "passed"
        assert any("Seed checks unavailable: no geometry" in r.getMessage() for r in caplog.records)

    def test_a_seed_fail_is_reported_before_the_envelope(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A seed that is wrong and a robot too wide for it: the seed is named."""
        seed = TestRobotEnvelope._routable_seed(sample_seed).model_copy(
            update={"actors_dynamic": [self._human_on_a_shelf(0.0)]}
        )
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                footprint=[(0.85, 0.6), (0.85, -0.6), (-0.85, -0.6), (-0.85, 0.6)],
            ),
        )

        result = run_scenario(seed, headless=True, work_dir=tmp_path, project_config=cfg)

        assert result.error_kind == "config"
        assert (result.error_message or "").startswith(
            "The seed fails simsentry validate: actor 0 (human) start footprint"
        )


class TestRobotEnvelope:
    @staticmethod
    def _routable_seed(sample_seed: ScenarioSeed) -> ScenarioSeed:
        """A seed whose start and goal sit in opposite corners of a 6-aisle layout."""
        return sample_seed.model_copy(
            update={
                "layout": sample_seed.layout.model_copy(update={"num_aisles": 6}),
                "actors_robot": RobotConfig(
                    start=Pose(x=-9.4, y=10.5, yaw=0.0),
                    goal=Pose(x=9.4, y=-10.5, yaw=0.0),
                ),
            }
        )

    def test_robot_too_wide_errors_before_the_engine_boots(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """A robot with no route ends the scenario by name, not as a nav failure."""
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                footprint=[(0.85, 0.6), (0.85, -0.6), (-0.85, -0.6), (-0.85, 0.6)],
            ),
        )

        result = run_scenario(
            self._routable_seed(sample_seed),
            headless=True,
            work_dir=tmp_path,
            project_config=cfg,
        )

        assert result.status == "error"
        assert result.error_kind == "robot_out_of_envelope"
        assert "robot_out_of_envelope" in (result.error_message or "")
        assert "generate_world" not in result.phases_completed
        _mock_all_adapters["spawn_from_seed"].assert_not_called()

    def test_an_isaac_run_refuses_before_the_engine_boots(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        cfg = ProjectConfig(
            robot=ConfigRobotConfig(
                model="turtlebot3_waffle",
                footprint=[(0.85, 0.6), (0.85, -0.6), (-0.85, -0.6), (-0.85, 0.6)],
            ),
        )
        cls, _inst = _make_mock_isaac_adapter(tmp_path / "world.usda")

        with patch("simsentry.runner._get_isaac_adapter", return_value=cls):
            result = run_scenario(
                self._routable_seed(sample_seed),
                engine="isaac",
                work_dir=tmp_path,
                project_config=cfg,
            )

        assert result.error_kind == "robot_out_of_envelope"
        cls.assert_not_called()

    @staticmethod
    def _one_gap_seed(sample_seed: ScenarioSeed, gap_m: float) -> ScenarioSeed:
        """The routable seed with a keepout wall across it, open only in the start's aisle."""
        seed = TestRobotEnvelope._routable_seed(sample_seed)
        zones = [
            ForbiddenZone(x_min=-4.8, y_min=-17.0, x_max=-4.6, y_max=10.5 - gap_m / 2.0),
            ForbiddenZone(x_min=-4.8, y_min=10.5 + gap_m / 2.0, x_max=-4.6, y_max=17.0),
        ]
        return seed.model_copy(
            update={"layout": seed.layout.model_copy(update={"forbidden_zones": zones})}
        )

    def test_shipped_tune_refuses_a_gap_its_costmap_circle_does_not_plan(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        result = run_scenario(
            self._one_gap_seed(sample_seed, 0.75), headless=True, work_dir=tmp_path
        )

        assert result.status == "error"
        assert result.error_kind == "robot_out_of_envelope"
        assert "the 0.38 m robot_radius of its Nav2 tune" in (result.error_message or "")
        _mock_all_adapters["spawn_from_seed"].assert_not_called()

    def test_shipped_tune_runs_a_gap_its_costmap_circle_plans(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        result = run_scenario(
            self._one_gap_seed(sample_seed, 1.10), headless=True, work_dir=tmp_path
        )

        assert result.error_kind is None

    def test_the_users_nav2_params_keep_the_outlines_radius(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """The shipped tune's circle does not judge a run that launches the user's own params."""
        params = tmp_path / "nav2_params.yaml"
        params.write_text("amcl:\n  ros__parameters:\n    alpha1: 0.2\n", encoding="utf-8")
        cfg = ProjectConfig(navigation={"nav2_params": params})

        result = run_scenario(
            self._one_gap_seed(sample_seed, 0.75),
            headless=True,
            work_dir=tmp_path / "work",
            project_config=cfg,
        )

        assert result.error_kind is None

    def test_reference_robot_runs(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
    ) -> None:
        """The robot the packs are authored around is never out of envelope."""
        result = run_scenario(self._routable_seed(sample_seed), headless=True, work_dir=tmp_path)

        assert result.error_kind is None
        assert result.status == "passed"

    def test_unknown_outline_skips_the_check(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without an outline there is nothing to measure, so the run proceeds."""
        profile = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].model_copy(update={"outline": None})
        monkeypatch.setattr(
            "simsentry.runner._resolve_robot_profile_for_run",
            lambda *a, **k: profile,
        )

        result = run_scenario(self._routable_seed(sample_seed), headless=True, work_dir=tmp_path)

        assert result.error_kind is None
        assert result.status == "passed"

    def test_unavailable_check_warns_and_runs(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A check that cannot run is logged, and the scenario still produces real verdicts."""

        def unavailable(seed: ScenarioSeed) -> None:
            raise RuntimeError("no geometry")

        monkeypatch.setattr("simsentry.tools.visualize_seed.build_layout_geometry", unavailable)

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(
                self._routable_seed(sample_seed), headless=True, work_dir=tmp_path
            )

        assert result.error_kind is None
        assert result.status == "passed"
        assert any("Robot envelope check unavailable" in r.getMessage() for r in caplog.records)


def _actor_seed() -> ScenarioSeed:
    """A seed with one stationary dynamic actor (drives the Phase 12 hook)."""
    return ScenarioSeed(
        id="wh_nav_adv_001",
        pack="warehouse_nav_v1",
        seed=7,
        layout=LayoutConfig(
            archetype="tight_aisle",
            aisle_width_m=1.7,
            shelf_height_m=2.0,
            num_aisles=4,
            surface="dry_concrete",
        ),
        actors_robot=RobotConfig(
            start=Pose(x=-2.0, y=-2.1, yaw=0.0),
            goal=Pose(x=3.2, y=1.0, yaw=1.57),
        ),
        actors_dynamic=[
            DynamicActor(
                type="human",
                behavior="stationary",
                start=Pose(x=1.0, y=2.1, yaw=0.0),
            ),
        ],
        sensors=None,
        constraints=Constraints(max_runtime_s=60),
        gates=GateConfig(goal_reached=True),
        tags=["unit-test"],
    )


@pytest.mark.usefixtures("_mock_all_adapters")
class TestPhase12ActorDriver:
    """Phase 12 actor-driver launch, health check, and cleanup handling."""

    @staticmethod
    @contextlib.contextmanager
    def _patch_driver(
        proc: MagicMock,
        log_fh: MagicMock,
        armer: MagicMock | None = None,
        armer_available: bool = True,
        writes_ready_file: bool = True,
    ):
        """Patch the Pro actor-driver starter, armer, and injector so Phase 12
        runs against fakes regardless of whether simsentry-pro is installed.

        The fake starter writes the ready file the real driver writes after
        its first accepted pose, unless *writes_ready_file* is false.
        """

        def _start(actors, work_dir, robot_outline=None):
            if writes_ready_file:
                (Path(work_dir) / ACTOR_DRIVER_READY_NAME).touch()
            return proc, log_fh

        starter = MagicMock(side_effect=_start)
        armer_fn = (armer if armer is not None else MagicMock()) if armer_available else None
        with (
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=starter,
            ) as m_get_starter,
            patch(
                "simsentry.runner._get_actor_driver_armer",
                return_value=armer_fn,
            ),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=MagicMock(),
            ),
            patch("time.sleep"),
        ):
            yield m_get_starter, starter

    def test_driver_started_and_running(
        self, tmp_path: Path, _mock_all_adapters: dict, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None  # still running at the health check
        log_fh = MagicMock()
        seed = _actor_seed()

        with (
            self._patch_driver(proc, log_fh) as (_m_get, starter),
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
        ):
            result = run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
            )

        starter.assert_called_once()
        assert f"[{seed.id}] Phase 12: Starting the actor driver" in caplog.messages
        assert "start_actor_driver" in result.phases_completed
        # Stopped with the metrics, so its record is closed before the gates and not stopped again at cleanup.
        # terminate_process_group releases the registry entry itself, so
        # the runner never calls the self-exit release on this path.
        m_term = _mock_all_adapters["terminate_process_group"]
        m_term.assert_called_once_with(proc, name="actor driver", term_timeout=ACTOR_DRIVER_STOP_S)
        _mock_all_adapters["release_exited_session_leader"].assert_not_called()
        log_fh.close.assert_called_once()

    def test_driver_armed_before_goal_dispatch(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None
        m_goal = _mock_all_adapters["send_nav_goal"]
        armer = MagicMock()
        armer.side_effect = lambda work_dir, origin_s: m_goal.assert_not_called()

        with self._patch_driver(proc, MagicMock(), armer=armer) as (_m_get, starter):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.status == "passed"
        armer.assert_called_once()
        assert armer.call_args[0][0] == starter.call_args[0][1]
        # The driver's t=0 is the dispatch stamp, so it is armed after the stamp is read.
        assert armer.call_args[0][1] == result.nav_dispatch_sim_s
        assert "arm_dynamic_actors" in result.phases_completed
        m_goal.assert_called_once()

    def test_missing_armer_with_live_driver_is_fatal(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None
        log_fh = MagicMock()

        with self._patch_driver(proc, log_fh, armer_available=False):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.status == "error"
        assert "Arm dynamic actors failed" in result.error_message
        assert "arm_actor_driver is not importable" in result.error_message
        assert "send_nav_goal" not in result.phases_completed
        _mock_all_adapters["send_nav_goal"].assert_not_called()
        _mock_all_adapters["terminate_process_group"].assert_called_once_with(
            proc, name="actor driver"
        )
        log_fh.close.assert_called_once()

    def test_driver_death_is_fatal_and_dumps_log(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        _mock_all_adapters: dict,
    ) -> None:
        # The driver writes its traceback to actor_driver.log; an early
        # death must still close the handle and surface the tail.
        (tmp_path / "actor_driver.log").write_text(
            "Traceback (most recent call last):\nRuntimeError: boom\n",
            encoding="utf-8",
        )
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4243
        proc.poll.return_value = 1  # died before it placed its actors
        log_fh = MagicMock()

        with self._patch_driver(proc, log_fh, writes_ready_file=False):
            with caplog.at_level(logging.INFO):
                result = run_scenario(
                    _actor_seed(),
                    headless=True,
                    work_dir=tmp_path,
                )

        # A dead driver means the actors never moved, so the scenario must
        # error rather than continue to gate evaluation.
        assert result.status == "error"
        assert result.nav_status == ACTOR_DRIVER_EXITED_STATUS
        assert result.error_message == (
            "actor_driver_exited: the actor driver exited with code 1 before it placed "
            "its actors. The seed's actors do not follow their paths, so the run cannot "
            "show the encounter the seed sets up. Last line of actor_driver.log: "
            "RuntimeError: boom"
        )
        assert result.gate_evaluation is None
        assert "send_nav_goal" not in result.phases_completed
        # A run that sent no goal records no navigation duration.
        assert result.nav_duration_s is None
        # The collector was running, so its snapshot is attached to the error
        # result as evidence.
        assert result.metrics is not None
        # The process reference was cleared, so cleanup never kills its group.
        _mock_all_adapters["terminate_process_group"].assert_not_called()
        # The dead session leader is still removed from the registry, or the
        # sweep at the end of the pool run would kill its group by mistake.
        _mock_all_adapters["release_exited_session_leader"].assert_called_once_with(proc)
        # The log handle is closed and the end of the crash log is reported.
        log_fh.close.assert_called_once()
        assert "RuntimeError: boom" in caplog.text

    def test_driver_start_failure_is_fatal(self, tmp_path: Path) -> None:
        with (
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=MagicMock(side_effect=RuntimeError("no rclpy")),
            ),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector",
                return_value=MagicMock(),
            ),
            patch("time.sleep"),
        ):
            result = run_scenario(
                _actor_seed(),
                headless=True,
                work_dir=tmp_path,
            )

        assert result.status == "error"
        assert "Actor driver start failed" in result.error_message
        assert result.gate_evaluation is None
        assert "start_actor_driver" not in result.phases_completed
        assert "send_nav_goal" not in result.phases_completed
        assert result.metrics is not None

    def test_driver_skipped_when_engine_does_not_drive_actors(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        log_fh = MagicMock()
        seed = _actor_seed()
        with self._patch_driver(proc, log_fh) as (m_get_starter, starter):
            with (
                patch.object(
                    GazeboAdapter,
                    "drive_actors_subprocess",
                    new_callable=PropertyMock,
                    return_value=False,
                ),
                caplog.at_level(logging.INFO, logger="simsentry.runner"),
            ):
                run_scenario(
                    seed,
                    headless=True,
                    work_dir=tmp_path,
                )

        m_get_starter.assert_not_called()
        starter.assert_not_called()
        assert (
            f"[{seed.id}] Phase 12: Skipping the actor driver (the engine moves the actors itself)"
        ) in caplog.messages


class TestWaitForActorDriver:
    """What Phase 12 reads from a driver before the drive starts."""

    def test_a_ready_file_ends_the_wait(self, tmp_path: Path) -> None:
        (tmp_path / ACTOR_DRIVER_READY_NAME).touch()
        proc = MagicMock()
        proc.poll.return_value = None
        assert _wait_for_actor_driver(proc, tmp_path, timeout_s=1.0) is None

    def test_a_driver_that_exited_first_returns_its_status(self, tmp_path: Path) -> None:
        proc = MagicMock()
        proc.poll.return_value = 1
        assert _wait_for_actor_driver(proc, tmp_path, timeout_s=1.0) == 1

    def test_a_driver_that_does_neither_times_out(self, tmp_path: Path) -> None:
        proc = MagicMock()
        proc.poll.return_value = None
        with pytest.raises(TimeoutError, match="wrote no actor pose within 0 s"):
            _wait_for_actor_driver(proc, tmp_path, timeout_s=0.0)


@pytest.mark.usefixtures("_mock_all_adapters")
class TestActorDriverDuringTheDrive:
    """A driver that fails while the robot drives ends the run, one that finished does not."""

    @staticmethod
    @contextlib.contextmanager
    def _patch_driver(proc: MagicMock):
        def _start(actors, work_dir, robot_outline=None):
            (Path(work_dir) / ACTOR_DRIVER_READY_NAME).touch()
            return proc, MagicMock()

        with (
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=MagicMock(side_effect=_start),
            ),
            patch("simsentry.runner._get_actor_driver_armer", return_value=MagicMock()),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector", return_value=MagicMock()
            ),
        ):
            yield

    def test_a_driver_that_failed_ends_the_drive_as_an_error(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        (tmp_path / "actor_driver.log").write_text(
            "[INFO] Actor driver armed\nRuntimeError: set_entity_state gone\n", encoding="utf-8"
        )
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = -9

        def drive(**kwargs: object) -> dict:
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 42.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        with self._patch_driver(proc):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.status == "error"
        assert result.nav_status == ACTOR_DRIVER_EXITED_STATUS
        assert result.nav_timeout_reason is None
        assert result.error_message == (
            "actor_driver_exited: the actor driver exited with signal SIGKILL 42 s after "
            "goal dispatch. The seed's actors do not follow their paths, so the run cannot "
            "show the encounter the seed sets up. Last line of actor_driver.log: "
            "RuntimeError: set_entity_state gone"
        )
        assert result.gate_evaluation is None
        _mock_all_adapters["evaluate_gates"].assert_not_called()
        assert result.metrics is not None
        _mock_all_adapters["read_amcl_pose"].assert_not_called()
        assert result.metrics.end_belief_error is None

    def test_a_driver_that_finished_its_timeline_is_not_a_failure(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = 0

        def drive(**kwargs: object) -> dict:
            assert kwargs["should_timeout"]() is False  # type: ignore[operator]
            return {"status": "succeeded", "duration_s": 12.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        with self._patch_driver(proc):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.status == "passed"
        assert result.nav_status == "succeeded"
        _mock_all_adapters["read_amcl_pose"].assert_called_once()

    def test_an_engine_exit_is_named_before_the_driver_it_took_down(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = -9

        def drive(**kwargs: object) -> dict:
            (tmp_path / GZSERVER_LOG_NAME).write_text("[Msg] Loading world\ngzserver died\n")
            _mock_all_adapters["gz_proc"].poll.return_value = -6
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 7.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        with self._patch_driver(proc):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.nav_status == ENGINE_EXITED_STATUS


def _write_actor_record(
    work_dir: Path,
    stamps: "list[float]",
    calls: "list[list] | None" = None,
    *,
    closed: bool = False,
) -> None:
    """Write an actor record whose one actor has an entry at each stamp."""
    log = {
        "dynamic_actor_0": [[s, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, s, s] for s in stamps],
        "bodies": {"dynamic_actor_0": {"type": "human", "shape": "cylinder", "radius_m": 0.3}},
        "unrecorded_updates": {"dynamic_actor_0": []},
        "reads": {"dynamic_actor_0": []},
        "failed_calls": {"dynamic_actor_0": calls or []},
        "closed": closed,
    }
    (work_dir / "actor_positions.json").write_text(json.dumps(log), encoding="utf-8")


class TestActorRecordWatch:
    """The drive ends when an actor's record gains no entry for too long, naming the call that failed."""

    @staticmethod
    def _watch(work_dir: Path, now_s: "float | None" = None, exited: "int | None" = None):
        proc = MagicMock(spec=subprocess.Popen)
        proc.poll.return_value = exited
        return _ActorRecordWatch(proc, work_dir, lambda: now_s)

    def test_a_record_that_gains_an_entry_each_tick_does_not_fire(self, tmp_path: Path) -> None:
        _write_actor_record(tmp_path, [10.0 + 0.1 * i for i in range(30)])
        assert self._watch(tmp_path, now_s=13.0)() is None

    def test_a_gap_at_the_limit_does_not_fire(self, tmp_path: Path) -> None:
        _write_actor_record(tmp_path, [10.0, 10.0 + ACTOR_RECORD_GAP_LIMIT_S, 12.1])
        assert self._watch(tmp_path, now_s=12.2)() is None

    def test_a_gap_over_the_limit_names_the_set_that_failed(self, tmp_path: Path) -> None:
        calls = [[10.3, "set_entity_state timed out"], [11.4, "set_entity_state timed out"]]
        _write_actor_record(tmp_path, [10.0, 12.2, 12.3], calls)
        stall = self._watch(tmp_path, now_s=12.4)()
        assert stall is not None
        assert (stall.actor, stall.last_entry_s) == ("dynamic_actor_0", 10.0)
        assert stall.silent_s == pytest.approx(2.2)
        assert (stall.failed_call, stall.failed_count) == ("set_entity_state timed out", 2)

    def test_a_gap_over_the_limit_names_the_read_that_failed(self, tmp_path: Path) -> None:
        calls = [[9.0, "set_entity_state timed out"], [10.5, "get_entity_state timed out"]]
        _write_actor_record(tmp_path, [10.0, 12.5], calls)
        stall = self._watch(tmp_path, now_s=12.6)()
        assert stall is not None
        assert (stall.failed_call, stall.failed_count) == ("get_entity_state timed out", 1)

    def test_an_actor_whose_calls_keep_failing_fires_on_its_newest_entrys_age(
        self, tmp_path: Path
    ) -> None:
        """No later entry closes the gap, so the newest entry's age shows it while the driver writes."""
        _write_actor_record(tmp_path, [10.0], [[10.4, "get_entity_state failed"]])
        assert self._watch(tmp_path, now_s=10.0 + _ACTOR_RECORD_AGE_LIMIT_S)() is None
        stall = self._watch(tmp_path, now_s=10.1 + _ACTOR_RECORD_AGE_LIMIT_S)()
        assert stall is not None
        assert stall.failed_call == "get_entity_state failed"
        assert stall.silent_s == pytest.approx(_ACTOR_RECORD_AGE_LIMIT_S + 0.1)

    def test_a_driver_that_stopped_writing_names_no_call(self, tmp_path: Path) -> None:
        _write_actor_record(tmp_path, [10.0])
        stall = self._watch(tmp_path, now_s=20.0)()
        assert stall is not None
        assert stall.failed_call is None
        assert "the driver itself stopped writing the record" in stall.describe(
            "9 s after goal dispatch"
        )

    def test_the_error_names_the_actor_and_the_call(self) -> None:
        for call in ("get_entity_state timed out", "set_entity_state failed (no entity)"):
            stall = ActorRecordStall(
                actor="dynamic_actor_1",
                last_entry_s=40.0,
                silent_s=2.3,
                failed_call=call,
                failed_count=4,
            )
            assert stall.describe("12 s after goal dispatch") == (
                "actor_record_stalled: the actors' record held no new pose for dynamic_actor_1 for "
                "2.3 s of sim time from t=40.0 s, seen 12 s after goal dispatch. 4 calls on it failed "
                f"in that time, the last: {call}. The engine keeps an actor moving at its last "
                "velocity until an update reaches it, so the run cannot show the encounter the seed sets up."
            )

    def test_a_closed_record_ends_the_watch(self, tmp_path: Path) -> None:
        _write_actor_record(tmp_path, [10.0], closed=True)
        watch = self._watch(tmp_path, now_s=20.0)
        assert watch() is None
        _write_actor_record(tmp_path, [10.0])
        assert watch() is None

    def test_a_driver_that_exited_ends_the_watch(self, tmp_path: Path) -> None:
        _write_actor_record(tmp_path, [10.0, 13.0])
        assert self._watch(tmp_path, now_s=20.0, exited=0)() is None

    def test_no_record_yet_and_no_clock_do_not_fire(self, tmp_path: Path) -> None:
        assert self._watch(tmp_path, now_s=20.0)() is None
        _write_actor_record(tmp_path, [10.0])
        assert self._watch(tmp_path, now_s=None)() is None

    def test_a_stalled_record_ends_the_drive_as_an_error(
        self, tmp_path: Path, _mock_all_adapters: dict
    ) -> None:
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None

        def drive(**kwargs: object) -> dict:
            _write_actor_record(tmp_path, [10.0, 12.5], [[11.0, "set_entity_state timed out"]])
            assert kwargs["should_timeout"]() is True  # type: ignore[operator]
            return {"status": "timeout", "duration_s": 9.0, "raw_output": ""}

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        with TestActorDriverDuringTheDrive._patch_driver(proc):
            result = run_scenario(_actor_seed(), headless=True, work_dir=tmp_path)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == ACTOR_RECORD_STALLED_STATUS
        assert "dynamic_actor_0" in result.error_message
        assert "set_entity_state timed out" in result.error_message
        assert result.gate_evaluation is None


@pytest.mark.usefixtures("_mock_all_adapters")
class TestActorReleaseRecords:
    """The result records which actors the robot's progress released."""

    @staticmethod
    @contextlib.contextmanager
    def _patch_driver():
        proc = MagicMock(spec=subprocess.Popen)
        proc.pid = 4242
        proc.poll.return_value = None

        def _start(actors, work_dir, robot_outline=None):
            (Path(work_dir) / ACTOR_DRIVER_READY_NAME).touch()
            return proc, MagicMock()

        with (
            patch(
                "simsentry.runner._get_actor_driver_starter",
                return_value=MagicMock(side_effect=_start),
            ),
            patch("simsentry.runner._get_actor_driver_armer", return_value=MagicMock()),
            patch(
                "simsentry.adapters.gazebo_adapter._get_actor_injector", return_value=MagicMock()
            ),
        ):
            yield

    @staticmethod
    def _seed_with_trigger() -> ScenarioSeed:
        seed = _actor_seed()
        actor = DynamicActor(
            type="forklift",
            behavior="traverse",
            speed_mps=0.4,
            distance_m=4.0,
            start=Pose(x=1.0, y=2.1, yaw=0.0),
            trigger=ActorTrigger(x=8.0, y=8.0, radius_m=1.5),
        )
        return seed.model_copy(update={"actors_dynamic": [actor]})

    @staticmethod
    def _write_log(work_dir: Path, record: object) -> None:
        (work_dir / ACTOR_POSITIONS_NAME).write_text(
            json.dumps({"dynamic_actor_0": [], "triggers": {"dynamic_actor_0": record}}),
            encoding="utf-8",
        )

    def test_an_unreleased_actor_is_recorded_and_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._write_log(tmp_path, None)

        with self._patch_driver(), caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            result = run_scenario(self._seed_with_trigger(), headless=True, work_dir=tmp_path)

        (release,) = result.actor_releases
        assert release.released is False
        assert release.trigger.radius_m == 1.5
        assert "was never released" in caplog.text
        assert result.status == "passed"

    def test_a_released_actor_carries_its_time(self, tmp_path: Path) -> None:
        self._write_log(tmp_path, {"t_s": 18.4, "robot_distance_m": 0.7})

        with self._patch_driver():
            result = run_scenario(self._seed_with_trigger(), headless=True, work_dir=tmp_path)

        (release,) = result.actor_releases
        assert release.released is True
        assert release.released_at_s == 18.4

    def test_a_run_without_the_driver_log_records_nothing(self, tmp_path: Path) -> None:
        with self._patch_driver():
            result = run_scenario(self._seed_with_trigger(), headless=True, work_dir=tmp_path)
        assert result.actor_releases == []

    def test_a_seed_without_actors_records_nothing(self, sample_seed: ScenarioSeed) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.actor_releases == []


from simsentry.eval.gates import unreachable_gates  # noqa: E402

_POLICY = SitePolicy(speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.5})


class TestSitePolicyThreading:
    """The site policy and top speed reach gate evaluation and the result
    exactly as the caller resolved them."""

    def test_site_policy_reaches_evaluate_gates(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), site_policy=_POLICY)
        kwargs = _mock_all_adapters["evaluate_gates"].call_args.kwargs
        assert kwargs["site_policy"] is _POLICY

    def test_result_carries_policy_top_speed_and_unreachable_list(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        speedy = sample_seed.model_copy(
            update={
                "gates": sample_seed.gates.model_copy(
                    update={"max_speed_mps": GateMaxNumber(max=1.2)}
                )
            }
        )
        result = run_scenario(
            speedy,
            work_dir=Path("/tmp/ss_test"),
            site_policy=_POLICY,
            robot_top_speed_mps=0.26,
            robot_top_speed_source="profile",
        )
        assert result.site_policy == _POLICY
        assert result.robot_top_speed_mps == 0.26
        assert result.robot_top_speed_source == "profile"
        assert result.unreachable_gates == [
            "max_speed_mps limit 1.50 m/s is above the robot's 0.26 m/s top speed"
        ]
        assert result.unreachable_gates == unreachable_gates(
            speedy.gates, speedy.layout.speed_zones, 0.26, _POLICY
        )

    def test_unreachable_list_logged_once_at_info(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        speedy = sample_seed.model_copy(
            update={
                "gates": sample_seed.gates.model_copy(
                    update={"max_speed_mps": GateMaxNumber(max=1.2)}
                )
            }
        )
        with caplog.at_level("INFO", logger="simsentry.runner"):
            run_scenario(speedy, work_dir=Path("/tmp/ss_test"), robot_top_speed_mps=0.26)
        lines = [
            r.message for r in caplog.records if "not expected to trip these gates" in r.message
        ]
        assert lines == [
            f"[{speedy.id}] turtlebot3_waffle is not expected to trip these gates (top speed 0.26 m/s): "
            "max_speed_mps limit 1.20 m/s is above the robot's 0.26 m/s top speed"
        ]

    def test_no_unreachable_log_without_top_speed(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level("INFO", logger="simsentry.runner"):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))
        assert result.unreachable_gates == []
        assert result.robot_top_speed_mps is None
        assert not any("expected to trip these gates" in r.message for r in caplog.records)

    def test_early_error_result_still_carries_policy(self, sample_seed: ScenarioSeed) -> None:
        with patch(
            "simsentry.runner._resolve_robot_profile_for_run",
            side_effect=ValueError("no such robot"),
        ):
            result = run_scenario(
                sample_seed,
                work_dir=Path("/tmp/ss_test"),
                site_policy=_POLICY,
                robot_top_speed_mps=0.5,
                robot_top_speed_source="config",
            )
        assert result.status == "error"
        assert result.site_policy == _POLICY
        assert result.robot_top_speed_mps == 0.5
        assert result.robot_top_speed_source == "config"

    def test_run_suite_forwards_to_sequential_scenarios(self, sample_seed: ScenarioSeed) -> None:
        with patch("simsentry.runner.run_scenario") as mock_scenario:
            mock_scenario.return_value = ScenarioResult(seed_id=sample_seed.id, status="passed")
            run_suite(
                [sample_seed],
                site_policy=_POLICY,
                robot_top_speed_mps=0.26,
                robot_top_speed_source="profile",
            )
        kwargs = mock_scenario.call_args.kwargs
        assert kwargs["site_policy"] is _POLICY
        assert kwargs["robot_top_speed_mps"] == 0.26
        assert kwargs["robot_top_speed_source"] == "profile"

    def test_run_suite_forwards_to_the_pool_payloads(self, sample_seed: ScenarioSeed) -> None:
        seen: list[dict] = []

        def _fake_pool(payloads, task, **kw):
            for i, payload in enumerate(payloads):
                seen.append(payload)
                kw["on_result"](i, ScenarioResult(seed_id=payload["seed"].id, status="passed"))

        with patch("simsentry.runner.run_pool", side_effect=_fake_pool):
            run_suite(
                [sample_seed, sample_seed],
                parallel=2,
                site_policy=_POLICY,
                robot_top_speed_mps=0.26,
                robot_top_speed_source="profile",
            )
        assert len(seen) == 2
        assert all(p["site_policy"] is _POLICY for p in seen)
        assert all(p["robot_top_speed_mps"] == 0.26 for p in seen)
        assert all(p["robot_top_speed_source"] == "profile" for p in seen)

    def test_run_suite_forwards_to_the_vectorized_runner(self, sample_seed: ScenarioSeed) -> None:
        captured: dict = {}

        def _fake_vec(seeds, **kw):
            captured.update(kw)
            return [ScenarioResult(seed_id=s.id, status="passed", engine="isaac") for s in seeds]

        with (
            patch("simsentry.runner._get_isaac_suite_runner", return_value=_fake_vec),
            patch("simsentry.runner.run_pool"),
        ):
            run_suite(
                [sample_seed],
                parallel=2,
                engine="isaac",
                site_policy=_POLICY,
                robot_top_speed_mps=0.5,
                robot_top_speed_source="isaac_bake_cap",
            )
        assert captured["site_policy"] is _POLICY
        assert captured["robot_top_speed_mps"] == 0.5
        assert captured["robot_top_speed_source"] == "isaac_bake_cap"


class TestRosbagAnalyzerOdomOrigin:
    """The analyzer is told where a spawn-anchored ``/odom`` sits in the world."""

    def test_world_frame_odom_passes_no_origin(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _record_a_bag(_mock_all_adapters)
        mock_analyze = MagicMock(return_value=None)
        with patch("simsentry.runner._get_rosbag_analyzer", return_value=mock_analyze):
            run_scenario(sample_seed, work_dir=tmp_path)
        assert mock_analyze.call_args.kwargs["odom_origin"] is None

    def test_spawn_anchored_odom_passes_the_seed_start(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        _record_a_bag(_mock_all_adapters)
        mock_analyze = MagicMock(return_value=None)
        with (
            patch("simsentry.runner._get_rosbag_analyzer", return_value=mock_analyze),
            patch.object(
                GazeboAdapter,
                "odom_is_world_frame",
                new_callable=PropertyMock,
                return_value=False,
            ),
        ):
            run_scenario(sample_seed, work_dir=tmp_path)
        start = sample_seed.actors_robot.start
        assert mock_analyze.call_args.kwargs["odom_origin"] == (start.x, start.y, start.yaw)


class TestGoalCrossCheckInARun:
    """A run records where the robot ended, and checks a Nav2 success against it."""

    def test_success_at_the_goal_is_confirmed(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        snapshot_arg = _mock_all_adapters["evaluate_gates"].call_args[0][0]
        assert snapshot_arg.goal_reached is True
        assert snapshot_arg.end_distance_to_goal_m == pytest.approx(0.0)
        assert result.metrics.end_distance_to_goal_m == pytest.approx(0.0)
        assert result.metrics.nav_reported_status == "succeeded"

    def test_success_far_from_the_goal_fails_as_unverified(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, caplog
    ) -> None:
        """AMCL can relocalize onto the wrong place and let Nav2 report success
        with the robot an aisle away.

        The verdict follows where the robot ended, not the estimate.
        """
        goal = sample_seed.actors_robot.goal
        _mock_all_adapters["mock_snapshot"].speed_track = [
            (12.0, goal.x, goal.y + 6.0, goal.yaw, 0.0)
        ]
        _mock_all_adapters["evaluate_gates"].side_effect = evaluate_gates

        with caplog.at_level(logging.ERROR):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "failed"
        assert result.goal_reached is False
        assert result.nav_status == GOAL_UNVERIFIED_STATUS
        assert result.metrics.end_distance_to_goal_m == pytest.approx(6.0)
        assert result.metrics.end_pose == (goal.x, goal.y + 6.0, goal.yaw)
        verdict = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert verdict.status == GateStatus.FAILED
        assert verdict.message == (
            "FAIL: Nav2 reported success with the robot 6.00 m from the goal at the track's "
            "last sample, more than 0.60 m: Nav2's default xy_goal_tolerance (the launched Nav2 "
            "parameters could not be read) 0.25 m, plus 0.35 m for Nav2's localization error [stream]"
        )
        assert any("with the robot 6.00 m from the goal" in r.message for r in caplog.records)
        assert "localizer" not in caplog.text

    def test_a_success_is_judged_at_nav2s_result_with_the_launched_goal_tolerance(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """The robot arrived, and what moved it after Nav2's own result line is not in the verdict."""
        goal = sample_seed.actors_robot.goal
        launch = _mock_all_adapters["launch_nav2"]
        nav2_proc = launch.return_value
        controller = {
            "goal_checker_plugins": ["general_goal_checker"],
            "general_goal_checker": {"xy_goal_tolerance": 0.35},
        }

        def launch_with_params(*args: object, **kwargs: object) -> MagicMock:
            (tmp_path / NAV2_PARAMS_NAME).write_text(
                yaml.safe_dump({"controller_server": {"ros__parameters": controller}}),
                encoding="utf-8",
            )
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
                "[component_container_isolated-1] [INFO] [1029.700000000] [bt_navigator]: "
                "Goal succeeded\n",
                encoding="utf-8",
            )
            return nav2_proc

        launch.side_effect = launch_with_params
        monitor = _mock_all_adapters["mock_clock_monitor"]
        monitor.origin_s.return_value = 20.0
        monitor.sim_elapsed_s.return_value = 30.0
        monitor.wall_sim_pairs = [(1000.0, 20.0), (1030.0, 50.0)]
        _mock_all_adapters["mock_snapshot"].speed_track = [
            (49.6, goal.x + 0.65, goal.y, goal.yaw, 0.0),
            (49.9, goal.x + 0.95, goal.y, goal.yaw, 0.9),
            (52.0, goal.x + 1.4, goal.y, goal.yaw, 0.7),
        ]
        _mock_all_adapters["evaluate_gates"].side_effect = evaluate_gates

        result = run_scenario(sample_seed, work_dir=tmp_path)

        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.metrics.end_distance_to_goal_m == pytest.approx(0.65)
        assert result.metrics.end_pose == (goal.x + 0.65, goal.y, goal.yaw)
        assert result.metrics.end_pose_instant == "nav2_result"
        assert result.metrics.goal_tolerance_m == 0.35
        assert result.metrics.goal_tolerance_source == "general_goal_checker's xy_goal_tolerance"
        verdict = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert verdict.message == (
            "PASS: the robot was 0.65 m from the goal when Nav2 sent its result, "
            "within 0.70 m: general_goal_checker's xy_goal_tolerance 0.35 m, plus 0.35 m for Nav2's localization error [stream]"
        )

    def test_a_run_with_no_track_keeps_nav2s_verdict(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, caplog
    ) -> None:
        """A run that recorded no position must never fail on the check alone."""
        _mock_all_adapters["mock_snapshot"].speed_track = []

        with caplog.at_level(logging.WARNING):
            result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.metrics.end_distance_to_goal_m is None
        assert result.metrics.end_pose is None
        assert any("Nav2's report alone" in r.message for r in caplog.records)

    def test_a_failed_navigation_records_where_the_robot_stopped(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """A drive that ends short is the reading the report needs most."""
        goal = sample_seed.actors_robot.goal
        _mock_all_adapters["send_nav_goal"].return_value = {
            "status": "aborted",
            "duration_s": 20.0,
            "raw_output": "Goal finished with status: ABORTED",
        }
        _mock_all_adapters["mock_snapshot"].speed_track = [
            (20.0, goal.x - 0.2, goal.y, goal.yaw, 0.0)
        ]
        _mock_all_adapters["evaluate_gates"].side_effect = evaluate_gates

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.goal_reached is False
        assert result.nav_status == "aborted"
        assert result.metrics.nav_reported_status == "aborted"
        assert result.metrics.end_distance_to_goal_m == pytest.approx(0.2)
        verdict = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert verdict.message == (
            "FAIL: Nav2 aborted the goal, and the robot ended 0.20 m from the goal [stream]"
        )

    def test_the_run_records_what_nav2_reported_about_the_drive(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path
    ) -> None:
        """Nav2's log after the goal started and the client's result error reach the result."""

        def drive(*_args, **_kwargs) -> dict:
            (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
                "[INFO] [1.0] [bt_navigator]: Begin navigating from current location\n"
                "[ERROR] [2.0] [controller_server]: Failed to make progress\n"
                "[ERROR] [3.0] [controller_server]: Failed to make progress\n"
                "[ERROR] [4.0] [bt_navigator]: Goal failed\n",
                encoding="utf-8",
            )
            return {
                "status": "aborted",
                "duration_s": 20.0,
                "raw_output": (
                    "Result:\n    error_code: 105\nerror_msg: 'Failed to make progress'\n\n"
                    "Goal finished with status: ABORTED"
                ),
            }

        _mock_all_adapters["send_nav_goal"].side_effect = drive

        result = run_scenario(sample_seed, work_dir=tmp_path)

        drive = result.metrics.nav2_drive
        assert drive.error_code == 105
        assert drive.error_msg == "Failed to make progress"
        assert drive.describe_lines() == ["controller_server: Failed to make progress (2 times)"]

    def test_the_run_records_how_far_the_localizer_was_off(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """AMCL's last pose is paired with the track sample of its stamp."""
        goal = sample_seed.actors_robot.goal
        _mock_all_adapters["send_nav_goal"].return_value = {
            "status": "aborted",
            "duration_s": 20.0,
            "raw_output": "Goal finished with status: ABORTED",
        }
        _mock_all_adapters["mock_snapshot"].speed_track = [
            (19.0, goal.x - 2.0, goal.y, 0.0, 0.2),
            (20.0, goal.x - 1.8, goal.y, 0.0, 0.0),
        ]
        _mock_all_adapters["read_amcl_pose"].return_value = AmclPose(
            stamp_s=19.02, x=goal.x - 0.44, y=goal.y, yaw=0.0
        )

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        belief = result.metrics.end_belief_error
        assert belief is not None
        assert belief.error_m == pytest.approx(1.56)
        assert belief.stamp_s == pytest.approx(19.02)
        assert belief.source == "stream"

    def test_the_pose_is_read_after_the_drive_and_before_the_collector_stops(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """A robot still moving after a drive timeout keeps track samples near the pose."""
        calls: list[str] = []
        snapshot = _mock_all_adapters["mock_snapshot"]

        def drive(**_kwargs: object) -> dict:
            calls.append("drive")
            return {"status": "timeout", "duration_s": 300.0, "raw_output": ""}

        def read(**_kwargs: object) -> None:
            calls.append("read")

        def stop() -> MetricsSnapshot:
            calls.append("stop")
            return snapshot

        _mock_all_adapters["send_nav_goal"].side_effect = drive
        _mock_all_adapters["read_amcl_pose"].side_effect = read
        _mock_all_adapters["mock_collector"].stop.side_effect = stop

        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert calls == ["drive", "read", "stop"]

    def test_a_read_that_raises_leaves_the_verdict_alone(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level(logging.ERROR, logger="simsentry.runner")
        _mock_all_adapters["read_amcl_pose"].side_effect = RuntimeError("step loop crashed")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.metrics.end_belief_error is None
        assert "Reading AMCL's last pose failed" in caplog.text

    def test_the_end_pose_comes_from_the_ranked_track(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        """Ground truth is preferred over the odom stream, as it is for the zone gates."""
        goal = sample_seed.actors_robot.goal
        snapshot = _mock_all_adapters["mock_snapshot"]
        snapshot.speed_track = [(12.0, goal.x + 4.0, goal.y, goal.yaw, 0.0)]
        snapshot.ground_truth_speed_track = [(12.0, goal.x + 0.3, goal.y, goal.yaw, 0.0)]

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.goal_reached is True
        assert result.metrics.end_distance_to_goal_m == pytest.approx(0.3)


def _tail_result_builder(seed: ScenarioSeed):
    """A result builder for the judging tail that adds only the seed id."""

    def _make(status: str, **fields: object) -> ScenarioResult:
        return ScenarioResult(seed_id=seed.id, status=status, **fields)  # type: ignore[arg-type]

    return _make


class TestJudgeDrive:
    """The judging tail both runners call once the drive has ended."""

    @staticmethod
    def _judge(
        seed: ScenarioSeed,
        work_dir: Path,
        drive: DriveOutcome,
        *,
        snapshot: MetricsSnapshot | None = None,
        budget: SetupBudget | None = None,
        analyze_rosbag=None,
    ) -> ScenarioResult:
        return judge_drive(
            seed,
            drive,
            snapshot if snapshot is not None else MetricsSnapshot(engine="isaac"),
            work_dir=work_dir,
            budget=budget if budget is not None else SetupBudget(300),
            site_policy=None,
            make_result=_tail_result_builder(seed),
            label=f"{seed.id} env 1",
            error_prefix="env 1: ",
            analyze_rosbag=analyze_rosbag,
        )

    @pytest.mark.parametrize(
        ("drive_fields", "nav_status"),
        [
            (
                {"engine_exit": EngineExit(process="kit", returncode=-9, log_name="kit.log")},
                ENGINE_EXITED_STATUS,
            ),
            ({"nav2_exit": 0}, NAV2_EXITED_STATUS),
            ({"actor_driver_exit": 1}, ACTOR_DRIVER_EXITED_STATUS),
            (
                {
                    "actor_record_stall": ActorRecordStall(
                        actor="dynamic_actor_0", last_entry_s=40.0, silent_s=2.1
                    )
                },
                ACTOR_RECORD_STALLED_STATUS,
            ),
            (
                {
                    "nav_result": {
                        "status": "handshake_lost",
                        "duration_s": 31.0,
                        "abort_reason": "no goal acceptance within 30 s of dispatch",
                    }
                },
                "handshake_lost",
            ),
            (
                {"nav_result": {"status": NAV_GOAL_REJECTED_STATUS, "duration_s": 0.8}},
                NAV_GOAL_REJECTED_STATUS,
            ),
            (
                {
                    "nav_result": {
                        "status": NAV_GOAL_CLIENT_EXITED_STATUS,
                        "duration_s": 0.5,
                        "exit_code": 1,
                    }
                },
                NAV_GOAL_CLIENT_EXITED_STATUS,
            ),
        ],
    )
    def test_every_drive_error_starts_with_the_prefix(
        self, sample_seed: ScenarioSeed, tmp_path: Path, drive_fields: dict, nav_status: str
    ) -> None:
        drive = DriveOutcome(
            **{"nav_result": {"status": "succeeded", "duration_s": 12.0}, **drive_fields}
        )
        analyzed: list[MetricsSnapshot] = []

        result = self._judge(sample_seed, tmp_path, drive, analyze_rosbag=analyzed.append)

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == nav_status
        assert result.error_message is not None
        assert result.error_message.startswith("env 1: ")
        assert result.metrics is not None
        assert analyzed == []

    def test_a_judged_drive_records_the_tail_phases(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        goal = sample_seed.actors_robot.goal
        snapshot = MetricsSnapshot(
            engine="isaac",
            ground_truth_speed_track=[(52.0, goal.x + 0.2, goal.y, goal.yaw, 0.0)],
        )
        budget = SetupBudget(300)
        budget.phase_done("send_nav_goal")
        analyzed: list[MetricsSnapshot] = []

        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(
                nav_result={"status": "succeeded", "duration_s": 12.0},
                dispatch_sim_s=40.0,
                sim_duration_s=12.5,
            ),
            snapshot=snapshot,
            budget=budget,
            analyze_rosbag=analyzed.append,
        )

        assert result.status == "passed"
        assert result.goal_reached is True
        assert result.nav_dispatch_sim_s == 40.0
        assert result.nav_sim_duration_s == 12.5
        assert result.nav_duration_s == 12.0
        assert result.metrics is not None
        assert result.metrics.end_distance_to_goal_m == pytest.approx(0.2)
        assert result.metrics.nav_reported_status == "succeeded"
        assert analyzed == [snapshot]
        assert budget.phases == ["send_nav_goal", "wait_result", "evaluate_gates", "collect_result"]

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [(None, "wall_backstop"), ("sim_budget_spent", "sim_budget_spent")],
    )
    def test_a_timeout_names_the_bound_that_ended_it(
        self,
        sample_seed: ScenarioSeed,
        tmp_path: Path,
        reason: str | None,
        expected: str,
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(
                nav_result={"status": "timeout", "duration_s": 60.0}, timeout_reason=reason
            ),
        )
        assert result.status == "timeout"
        assert result.nav_timeout_reason == expected
        assert result.error_kind is None


def _write_server_timeout_nav2_log(work_dir: Path, *, server_abort_after: bool = False) -> None:
    """Write a Nav2 log whose behavior tree ends the navigation at a server timeout line."""
    prefix = "[component_container_isolated-1] [WARN] [1790438001.6] "
    body = [
        "[component_container_isolated-1] [INFO] [1790437990.0] [bt_navigator]: "
        "Begin navigating from current location (0.00, 0.00) to (14.10, 0.00)",
        prefix + "[bt_navigator_navigate_to_pose_rclcpp_node]: Timed out while waiting for "
        "action server to acknowledge goal request for follow_path",
    ]
    if server_abort_after:
        body.append(prefix + "[controller_server]: [follow_path] [ActionServer] Aborting handle.")
    body += [
        prefix + "[bt_navigator]: [navigate_to_pose] [ActionServer] Aborting handle.",
        "[component_container_isolated-1] [ERROR] [1790438001.6] [bt_navigator]: Goal failed",
    ]
    (work_dir / NAV2_CONTAINER_LOG_NAME).write_text("\n".join(body) + "\n", encoding="utf-8")


class TestJudgeDriveServerTimeout:
    """A navigation Nav2 ended on its own server timeout has no goal verdict."""

    _judge = staticmethod(TestJudgeDrive._judge)

    @staticmethod
    def _aborted() -> DriveOutcome:
        return DriveOutcome(nav_result={"status": "aborted", "duration_s": 52.0})

    @staticmethod
    def _track(*points: tuple[float, float]) -> MetricsSnapshot:
        track = [(40.0 + i, x, y, 0.0, 0.2) for i, (x, y) in enumerate(points)]
        return MetricsSnapshot(engine="isaac", ground_truth_speed_track=track)

    def test_the_run_is_an_infrastructure_error_that_names_the_line(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_server_timeout_nav2_log(tmp_path)
        result = self._judge(
            sample_seed, tmp_path, self._aborted(), snapshot=self._track((-1.0, -2.1))
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == "aborted"
        assert result.error_message is not None
        assert result.error_message.startswith(
            f"env 1: {NAV2_SERVER_TIMEOUT_STATUS}: Nav2 ended the navigation 52 s after goal "
            "dispatch because a server did not acknowledge a request"
        )
        assert result.error_message.endswith(
            "Nav2: bt_navigator_navigate_to_pose_rclcpp_node: Timed out while waiting for action "
            "server to acknowledge goal request for follow_path"
        )
        assert result.gate_evaluation is not None
        goal = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert goal.status == GateStatus.SKIPPED
        assert goal.message.startswith(
            "SKIP: Nav2 ended the navigation when a server missed its acknowledgment window, "
            "so the goal has no verdict (Nav2 aborted the goal, and the robot ended"
        )

    def test_a_gate_the_robot_failed_before_the_end_still_fails(
        self, zone_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_server_timeout_nav2_log(tmp_path)
        snapshot = self._track((-2.0, -2.1), (0.0, 0.0), (2.0, 2.0))
        result = self._judge(zone_seed, tmp_path, self._aborted(), snapshot=snapshot)

        assert result.status == "failed"
        assert result.error_kind is None
        assert result.error_message is None
        assert result.stall_after_failure == NAV2_SERVER_TIMEOUT_STATUS
        assert result.gate_evaluation is not None
        statuses = {v.gate_name: v.status for v in result.gate_evaluation.verdicts}
        assert statuses["forbidden_zone_entry"] == GateStatus.FAILED
        assert statuses["goal_reached"] == GateStatus.SKIPPED

    def test_a_server_abort_after_the_line_keeps_the_robot_verdict(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_server_timeout_nav2_log(tmp_path, server_abort_after=True)
        result = self._judge(
            sample_seed, tmp_path, self._aborted(), snapshot=self._track((-1.0, -2.1))
        )

        assert result.status == "failed"
        assert result.error_kind is None
        assert result.stall_after_failure is None
        assert result.gate_evaluation is not None
        goal = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert goal.status == GateStatus.FAILED

    def test_a_timeout_is_not_read_for_the_line(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_server_timeout_nav2_log(tmp_path)
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "timeout", "duration_s": 60.0}),
        )
        assert result.status == "timeout"
        assert result.error_kind is None


class TestJudgeDriveActorContact:
    """A moving actor's contact ends the part of the run the gates judge."""

    _CONTACT = ActorContact(
        actor="dynamic_actor_0",
        actor_type="human",
        bumper="left_wheel_link",
        stamp_s=72.3,
        collision_count=1,
    )

    @staticmethod
    def _seed(seed: ScenarioSeed) -> ScenarioSeed:
        return seed.model_copy(
            update={
                "gates": GateConfig(
                    collisions=GateMaxInt(max=0),
                    goal_reached=True,
                    max_speed_mps=GateMaxNumber(max=1.2),
                )
            }
        )

    def _snapshot(self, contact: ActorContact | None) -> MetricsSnapshot:
        speeds = [(round(70.0 + i / 30, 3), 0.5) for i in range(69)] + [
            (round(72.3 + i / 30, 3), 2.5) for i in range(30)
        ]
        return MetricsSnapshot(
            engine="isaac",
            collision_count=12,
            speed_samples=speeds,
            max_speed_mps=2.5,
            start_stamp_s=60.0,
            stop_stamp_s=90.0,
            odom_coverage=coverage_from_stamps(t for t, _ in speeds),
            actor_contact=contact,
        )

    def test_the_gates_judge_the_run_before_the_contact(
        self, sample_seed: ScenarioSeed, tmp_path: Path, caplog
    ) -> None:
        caplog.set_level(logging.WARNING)
        result = TestJudgeDrive._judge(
            self._seed(sample_seed),
            tmp_path,
            DriveOutcome(nav_result={"status": "aborted", "duration_s": 25.0}),
            snapshot=self._snapshot(self._CONTACT),
        )

        assert result.status == "failed"
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["collisions"].status == GateStatus.FAILED
        assert verdicts["collisions"].actual == "1 collision"
        assert verdicts["max_speed_mps"].status == GateStatus.PASSED
        assert verdicts["goal_reached"].status == GateStatus.SKIPPED
        assert verdicts["goal_reached"].message.startswith(
            "SKIP: dynamic_actor_0 (human) came into contact with the robot at t=72.3 s, and a "
            "moving actor keeps to its path whatever the robot does, so the goal has no verdict"
        )
        assert result.metrics.collision_count == 1
        assert result.metrics.max_speed_mps == 0.5
        assert result.metrics.actor_contact == self._CONTACT
        assert (
            "dynamic_actor_0 (human) came into contact with the robot's left_wheel_link"
            in caplog.text
        )

    def test_a_timeout_after_the_contact_is_the_gates_verdict(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = TestJudgeDrive._judge(
            self._seed(sample_seed),
            tmp_path,
            DriveOutcome(nav_result={"status": "timeout", "duration_s": 60.0}),
            snapshot=self._snapshot(self._CONTACT),
        )
        assert result.status == "failed"
        assert result.nav_status == "timeout"
        assert result.error_kind is None

    def test_a_run_no_moving_actor_reached_is_judged_whole(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        snapshot = self._snapshot(None)
        result = TestJudgeDrive._judge(
            self._seed(sample_seed),
            tmp_path,
            DriveOutcome(nav_result={"status": "timeout", "duration_s": 60.0}),
            snapshot=snapshot,
        )
        assert result.status == "timeout"
        assert result.metrics is snapshot
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["collisions"].actual == "12 collisions"
        assert verdicts["max_speed_mps"].status == GateStatus.FAILED


_HEARTBEAT_LOST_LINE = (
    "lifecycle_manager_localization: CRITICAL FAILURE: SERVER map_server IS DOWN after not "
    "receiving a heartbeat for 4000 ms. Shutting down related nodes."
)


def _write_heartbeat_nav2_log(work_dir: Path, *, server_timeout_line: bool = False) -> None:
    """Write a Nav2 log whose lifecycle managers reset their nodes after a missed heartbeat."""
    prefix = "[component_container_isolated-1]"
    body = [
        f"{prefix} [INFO] [1791431734.9] [bt_navigator]: Begin navigating from current "
        "location (-11.15, -0.25) to (0.00, 9.50)"
    ]
    if server_timeout_line:
        body.append(
            f"{prefix} [WARN] [1791431755.0] [bt_navigator_navigate_to_pose_rclcpp_node]: Timed "
            "out while waiting for action server to acknowledge goal request for follow_path"
        )
    body += [
        f"{prefix} [INFO] [1791431755.8] [lifecycle_manager_localization]: Have not received a "
        "heartbeat from map_server.",
        f"{prefix} [ERROR] [1791431755.8] [lifecycle_manager_localization]: CRITICAL FAILURE: "
        "SERVER map_server IS DOWN after not receiving a heartbeat for 4000 ms. Shutting down "
        "related nodes.",
        f"{prefix} [ERROR] [1791431755.9] [lifecycle_manager_navigation]: CRITICAL FAILURE: "
        "SERVER controller_server IS DOWN after not receiving a heartbeat for 4000 ms. Shutting "
        "down related nodes.",
        f"{prefix} [WARN] [1791431756.1] [bt_navigator]: [navigate_to_pose] [ActionServer] "
        "Aborting handle.",
        f"{prefix} [ERROR] [1791431756.2] [bt_navigator]: Goal failed",
    ]
    (work_dir / NAV2_CONTAINER_LOG_NAME).write_text("\n".join(body) + "\n", encoding="utf-8")


class TestJudgeDriveStackInputs:
    """An owned process's exit or a silence the stack reported ends the judged run."""

    _EXIT = OwnedExit(
        name="the scan merger",
        pid=11,
        status="signal SIGKILL",
        role="ends_drive",
        consequence="Nav2 reads the /scan it publishes.",
        seen_sim_s=72.3,
        after_dispatch_s=12.3,
    )

    @staticmethod
    def _snapshot(speed_before: float, **fields: object) -> MetricsSnapshot:
        speeds = [(round(70.0 + i / 30, 3), speed_before) for i in range(69)] + [
            (round(72.3 + i / 30, 3), 2.5) for i in range(30)
        ]
        return MetricsSnapshot(
            engine="isaac",
            collision_count=0,
            speed_samples=speeds,
            max_speed_mps=2.5,
            start_stamp_s=60.0,
            stop_stamp_s=90.0,
            odom_coverage=coverage_from_stamps(t for t, _ in speeds),
            **fields,
        )

    def test_an_exit_that_ended_the_drive_is_the_runs_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "timeout", "duration_s": 12.0},
                dispatch_sim_s=60.0,
                owned_exit=self._EXIT,
                owned_exits=[self._EXIT],
            ),
            snapshot=self._snapshot(0.5),
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == OWNED_PROCESS_EXITED_STATUS
        assert result.nav_timeout_reason is None
        assert result.error_message == (
            "env 1: owned_process_exited: the scan merger (PID 11) exited with signal SIGKILL, "
            "seen 12.3 s after goal dispatch. Nav2 reads the /scan it publishes. The gates judge "
            "the run up to that poll, and the navigation has no goal verdict."
        )
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["max_speed_mps"].status == GateStatus.PASSED
        assert verdicts["goal_reached"].status == GateStatus.SKIPPED
        assert result.metrics.max_speed_mps == 0.5
        assert result.owned_process_exits == [self._EXIT]

    def test_a_gate_failed_before_the_exit_fails_the_run(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "timeout", "duration_s": 12.0},
                dispatch_sim_s=60.0,
                owned_exit=self._EXIT,
            ),
            snapshot=self._snapshot(1.9),
        )
        assert result.status == "failed"
        assert result.error_message is None
        assert result.stall_after_failure == OWNED_PROCESS_EXITED_STATUS
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["max_speed_mps"].status == GateStatus.FAILED

    @staticmethod
    def _stack_log(work_dir: Path, wall_s: float) -> None:
        (work_dir / NAV2_CONTAINER_LOG_NAME).write_text(
            f"[component_container_isolated-1] [WARN] [{wall_s:.9f}] [collision_monitor]: "
            "Robot to stop due to invalid source.\n",
            encoding="utf-8",
        )

    def _silent_scan(self) -> MetricsSnapshot:
        return self._snapshot(
            0.5,
            scan_coverage=SourceCoverage(
                samples=600, first_stamp_s=60.0, last_stamp_s=90.0, silence_limit_s=1.0
            ),
        )

    # The /clock pairs below put sim 60.0 at wall 1000.0, one sim second per wall second.
    _SILENT_SCAN_ARRIVALS = {"/scan": [StreamArrival(None, 72.3), StreamArrival(None, 73.5)]}

    def test_a_silence_the_stack_reported_is_the_runs_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        self._stack_log(tmp_path, 1013.4)
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "aborted", "duration_s": 14.0},
                dispatch_sim_s=60.0,
                wall_sim_pairs=[(1000.0, 60.0), (1030.0, 90.0)],
                stack_input_arrivals=self._SILENT_SCAN_ARRIVALS,
            ),
            snapshot=self._silent_scan(),
        )

        assert result.status == "error"
        assert result.nav_status == STACK_INPUT_SILENT_STATUS
        assert result.error_message.startswith(
            "env 1: stack_input_silent: the newest /scan message SimSentry's subscriber held was "
            "stamped t=72.30 s until t=73.50 s (1.20 s, from 12.3 s after goal dispatch)"
        )
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["goal_reached"].status == GateStatus.SKIPPED
        assert result.metrics.max_speed_mps == 0.5

    def test_a_stall_sent_late_under_old_stamps_is_the_runs_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        self._stack_log(tmp_path, 1013.4)
        # Nothing arrives from sim 72.3 to 73.5, then two queued scans stamped inside the stall.
        arrivals = [StreamArrival(940.0 + s, s) for s in (72.1, 72.2, 72.3)] + [
            StreamArrival(1013.5, 72.9),
            StreamArrival(1013.501, 73.0),
        ]
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "aborted", "duration_s": 14.0},
                dispatch_sim_s=60.0,
                wall_sim_pairs=[(1000.0, 60.0), (1030.0, 90.0)],
                stack_input_arrivals={"/scan": arrivals},
            ),
            snapshot=self._silent_scan(),
        )

        assert result.status == "error"
        assert result.nav_status == STACK_INPUT_SILENT_STATUS
        assert "stamped t=72.30 s until t=73.50 s (1.20 s," in result.error_message

    def test_a_silence_to_the_navigation_end_the_stack_reported_is_the_runs_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        self._stack_log(tmp_path, 1013.4)
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "aborted", "duration_s": 14.0},
                dispatch_sim_s=60.0,
                sim_duration_s=14.0,
                wall_sim_pairs=[(1000.0, 60.0), (1030.0, 90.0)],
                stack_input_arrivals={
                    "/scan": [StreamArrival(None, 72.2), StreamArrival(None, 72.3)]
                },
            ),
            snapshot=self._snapshot(
                0.5,
                scan_coverage=SourceCoverage(
                    samples=370, first_stamp_s=60.0, last_stamp_s=72.3, silence_limit_s=1.0
                ),
            ),
        )

        assert result.status == "error"
        assert result.nav_status == STACK_INPUT_SILENT_STATUS
        assert result.error_message.startswith(
            "env 1: stack_input_silent: the newest /scan message SimSentry's subscriber held was "
            "stamped t=72.30 s until the navigation's end at t=74.00 s (1.70 s, from 12.3 s after "
            "goal dispatch)"
        )
        assert result.metrics.max_speed_mps == 0.5

    def test_a_silence_the_stack_did_not_report_leaves_the_verdict(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        self._stack_log(tmp_path, 1025.0)
        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "aborted", "duration_s": 14.0},
                dispatch_sim_s=60.0,
                wall_sim_pairs=[(1000.0, 60.0), (1030.0, 90.0)],
                stack_input_arrivals=self._SILENT_SCAN_ARRIVALS,
            ),
            snapshot=self._silent_scan(),
        )
        assert result.status == "failed"
        assert result.nav_status == "aborted"

    def test_a_bag_series_inside_the_clock_tick_before_the_first_stream_message_is_kept(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        def _analyze(snapshot: MetricsSnapshot) -> None:
            snapshot.rosbag_metrics = RosbagMetrics(
                max_speed_mps=0.5, speed_samples=[(0.02, 0.5)], first_stamp_s=60.0
            )

        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "succeeded", "duration_s": 14.0}, dispatch_sim_s=60.0
            ),
            snapshot=MetricsSnapshot(
                engine="gazebo",
                collision_count=0,
                speed_samples=[(60.028, 0.5), (70.0, 0.5)],
                max_speed_mps=0.5,
                start_stamp_s=59.0,
                stop_stamp_s=71.0,
                odom_coverage=coverage_from_stamps([60.028, 70.0]),
            ),
            analyze_rosbag=_analyze,
        )
        assert result.metrics.rosbag_metrics.max_speed_mps == 0.5

    def test_the_stream_leads_a_bag_series_that_starts_after_dispatch(
        self, sample_seed: ScenarioSeed, tmp_path: Path, caplog
    ) -> None:
        caplog.set_level(logging.WARNING)

        def _analyze(snapshot: MetricsSnapshot) -> None:
            snapshot.rosbag_metrics = RosbagMetrics(
                max_speed_mps=3.0,
                speed_samples=[(1.5, 3.0), (2.0, 3.0), (2.5, 0.5)],
                first_stamp_s=60.0,
            )

        result = TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(sample_seed),
            tmp_path,
            DriveOutcome(
                nav_result={"status": "succeeded", "duration_s": 14.0}, dispatch_sim_s=61.0
            ),
            snapshot=MetricsSnapshot(
                engine="isaac",
                collision_count=0,
                speed_samples=[(60.5, 0.5), (70.0, 0.5)],
                max_speed_mps=0.5,
                start_stamp_s=60.0,
                stop_stamp_s=71.0,
                odom_coverage=coverage_from_stamps([60.5, 70.0]),
            ),
            analyze_rosbag=_analyze,
        )
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        rosbag = result.metrics.rosbag_metrics
        assert rosbag.speed_samples == [(0.5, 0.5), (1.5, 3.0), (2.0, 3.0), (2.5, 0.5)]
        assert rosbag.stream_heads == {"odom": 61.5}
        assert verdicts["max_speed_mps"].status == GateStatus.FAILED
        assert verdicts["max_speed_mps"].message.endswith("[rosbag from t=61.5 s, stream before]")
        assert "The rosbag's first /odom message came after goal dispatch" in caplog.text


class TestJudgeDriveHeartbeatLost:
    """A run whose Nav2 lifecycle manager missed a heartbeat has no navigation verdict."""

    _judge = staticmethod(TestJudgeDrive._judge)
    _track = staticmethod(TestJudgeDriveServerTimeout._track)

    _MESSAGE_START = (
        f"env 1: {NAV2_HEARTBEAT_LOST_STATUS}: Nav2's lifecycle manager received no heartbeat "
        "from map_server for 4000 ms and shut down every node it manages, the first of 2 "
        "heartbeat losses in the log, so the run has no navigation verdict. The run ended "
    )

    def test_an_aborted_goal_is_an_infrastructure_error_that_names_the_heartbeat(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "aborted", "duration_s": 25.0}),
            snapshot=self._track((-1.0, -2.1)),
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(self._MESSAGE_START + "25 s after goal dispatch.")
        assert result.error_message.endswith(f"Nav2: {_HEARTBEAT_LOST_LINE}")
        assert result.gate_evaluation is not None
        goal = next(v for v in result.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert goal.status == GateStatus.SKIPPED
        assert goal.message.startswith(
            "SKIP: Nav2's lifecycle manager shut its nodes down after it missed a heartbeat, so "
            "the goal has no verdict (Nav2 aborted the goal, and the robot ended"
        )

    def test_a_timeout_is_the_same_error(self, sample_seed: ScenarioSeed, tmp_path: Path) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(
                nav_result={"status": "timeout", "duration_s": 240.0},
                timeout_reason="sim_budget_spent",
            ),
            snapshot=self._track((-1.0, -2.1)),
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.nav_timeout_reason is None
        assert result.error_message is not None
        assert "The run ended 240 s after goal dispatch." in result.error_message

    def test_a_gate_the_robot_failed_before_the_end_still_fails(
        self, zone_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        snapshot = self._track((-2.0, -2.1), (0.0, 0.0), (2.0, 2.0))
        result = self._judge(
            zone_seed,
            tmp_path,
            DriveOutcome(
                nav_result={"status": "timeout", "duration_s": 240.0},
                timeout_reason="sim_budget_spent",
            ),
            snapshot=snapshot,
        )

        assert result.status == "failed"
        assert result.error_kind is None
        assert result.error_message is None
        assert result.nav_status == "timeout"
        assert result.nav_timeout_reason is None
        assert result.stall_after_failure == NAV2_HEARTBEAT_LOST_STATUS
        assert result.gate_evaluation is not None
        statuses = {v.gate_name: v.status for v in result.gate_evaluation.verdicts}
        assert statuses["forbidden_zone_entry"] == GateStatus.FAILED
        assert statuses["goal_reached"] == GateStatus.SKIPPED

    @pytest.mark.parametrize(
        "nav_result",
        [
            {
                "status": "handshake_lost",
                "duration_s": 31.0,
                "abort_reason": "no goal acceptance within 30 s of dispatch",
            },
            {"status": NAV_GOAL_REJECTED_STATUS, "duration_s": 0.8},
        ],
    )
    def test_a_goal_that_never_ran_is_the_same_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path, nav_result: dict
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        result = self._judge(sample_seed, tmp_path, DriveOutcome(nav_result=nav_result))

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(self._MESSAGE_START)
        assert result.gate_evaluation is None

    def test_a_reached_goal_keeps_its_verdict(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        goal = sample_seed.actors_robot.goal
        snapshot = MetricsSnapshot(
            engine="isaac",
            ground_truth_speed_track=[(52.0, goal.x + 0.2, goal.y, goal.yaw, 0.0)],
        )
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "succeeded", "duration_s": 40.0}),
            snapshot=snapshot,
        )

        assert result.goal_reached is True
        assert result.nav_status == "succeeded"
        assert result.error_kind != "infrastructure"
        assert NAV2_HEARTBEAT_LOST_STATUS not in (result.error_message or "")

    def test_the_heartbeat_is_named_over_the_acknowledgment_window(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path, server_timeout_line=True)
        result = self._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "aborted", "duration_s": 25.0}),
            snapshot=self._track((-1.0, -2.1)),
        )

        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message is not None
        assert NAV2_SERVER_TIMEOUT_STATUS not in result.error_message


_DEADLOCKING_BUILD = Tf2Build(tf2=(0, 25, 23), tf2_ros=(0, 25, 23))


def _write_frozen_nav2_log(work_dir: Path, lines: int = 30) -> None:
    """Write a Nav2 log whose controller logs one stale transform stamp *lines* times."""
    prefix = "[component_container_isolated-1] [ERROR] [1790438001.601564401] [tf_help]: "
    body = [
        "[component_container_isolated-1] [INFO] [1790437990.0] [bt_navigator]: "
        "Begin navigating from current location (0.00, 0.00) to (14.10, 0.00)"
    ]
    for i in range(lines):
        body.append(prefix + "Transform data too old when converting from map to odom")
        body.append(prefix + f"Data time: {62 + i}s 300000000ns, Transform time: 61s 263000000ns")
    (work_dir / NAV2_CONTAINER_LOG_NAME).write_text("\n".join(body) + "\n", encoding="utf-8")


def _write_plan_far_nav2_log(work_dir: Path, lines: int = 409) -> None:
    """Write a Nav2 log whose controller finds no plan pose near the robot *lines* times."""
    body = [
        "[component_container_isolated-1] [INFO] [1790437990.0] [bt_navigator]: "
        "Begin navigating from current location (-9.40, -2.10) to (9.40, -2.10)"
    ]
    body += [
        "[component_container_isolated-1] [WARN] [1790438001.6] [controller_server]: "
        "Resulting plan has 0 poses in it."
    ] * lines
    (work_dir / NAV2_CONTAINER_LOG_NAME).write_text("\n".join(body) + "\n", encoding="utf-8")


class TestJudgeDriveTf2Deadlock:
    """A goal a deadlocked tf2 build stopped is an infrastructure error, not a verdict."""

    _judge = staticmethod(TestJudgeDrive._judge)

    @pytest.mark.parametrize("nav_status", ["aborted", "timeout", "failed"])
    def test_a_frozen_buffer_on_a_deadlocking_build_is_named(
        self, sample_seed: ScenarioSeed, tmp_path: Path, nav_status: str
    ) -> None:
        _write_frozen_nav2_log(tmp_path)
        analyzed: list[MetricsSnapshot] = []
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": nav_status, "duration_s": 150.0}),
                analyze_rosbag=analyzed.append,
            )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == TF2_DEADLOCK_STATUS
        assert result.gate_evaluation is None
        assert analyzed == []
        assert result.error_message is not None
        assert result.error_message.startswith(
            "env 1: tf2_deadlock: a transform Nav2 reads stopped updating at sim time 61.3 s. "
            "Nav2 logged 'Transform data too old when converting from map to odom' 30 times "
            "against that stamp"
        )
        assert "local costmap" not in result.error_message
        assert "(150 s after goal dispatch)" in result.error_message
        assert "tf2 0.25.23 and tf2_ros 0.25.23" in result.error_message
        assert "ros2/geometry2#990" in result.error_message
        assert result.error_message.endswith(TF2_DEADLOCK_FIX)

    def test_a_frozen_footprint_on_a_deadlocking_build_is_named(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        lookup = (
            "[component_container_isolated-1] [ERROR] [1790450939.1] [transformPoseInTargetFrame]: "
            "Extrapolation Error looking up target frame: Lookup would require extrapolation into "
            "the past.  Requested time 21.968000 but the earliest data is at time 25.168000, when "
            "looking up transform from frame [base_link] to frame [odom]"
        )
        missing = (
            "[component_container_isolated-1] [ERROR] [1790450939.1] [behavior_server]: "
            "Current footprint not available."
        )
        begin = (
            "[component_container_isolated-1] [INFO] [1790450929.0] [bt_navigator]: "
            "Begin navigating from current location (-9.40, 10.50) to (4.70, 6.30)"
        )
        (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
            "\n".join([begin, lookup, missing, lookup, missing]) + "\n", encoding="utf-8"
        )
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 33.7}),
            )
        assert result.nav_status == TF2_DEADLOCK_STATUS
        assert result.error_message is not None
        assert (
            "tf2_deadlock: the robot footprint Nav2 reads stopped updating at sim time 22.0 s. "
            "Nav2 logged 'Current footprint not available' 2 times against that stamp"
            in result.error_message
        )

    def test_plans_far_from_the_robot_on_a_deadlocking_build_are_named(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_plan_far_nav2_log(tmp_path)
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 212.0}),
            )
        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == TF2_DEADLOCK_STATUS
        assert result.gate_evaluation is None
        assert result.error_message is not None
        assert result.error_message.startswith(
            "env 1: tf2_deadlock: Nav2's plans stopped passing near the robot, "
        )
        assert (
            "Nav2 logged 'Resulting plan has 0 poses in it' 409 times, and Nav2 aborted the goal "
            "(212 s after goal dispatch)" in result.error_message
        )
        assert "sim time" not in result.error_message
        assert "local costmap" not in result.error_message
        assert result.error_message.endswith(TF2_DEADLOCK_FIX)

    def test_plans_far_from_the_robot_on_another_build_are_judged(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_plan_far_nav2_log(tmp_path)
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=None):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 212.0}),
            )
        assert result.status == "failed"
        assert result.nav_status == "aborted"
        assert result.error_kind is None

    def test_a_success_with_plans_far_from_the_robot_is_judged(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_plan_far_nav2_log(tmp_path)
        goal = sample_seed.actors_robot.goal
        snapshot = MetricsSnapshot(
            engine="gazebo",
            ground_truth_speed_track=[(52.0, goal.x + 0.2, goal.y, goal.yaw, 0.0)],
        )
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "succeeded", "duration_s": 150.0}),
                snapshot=snapshot,
            )
        assert result.status == "passed"
        assert result.nav_status == "succeeded"

    def test_the_message_says_what_nav2_reported(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_frozen_nav2_log(tmp_path)
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 150.0}),
            )
        assert result.error_message is not None
        assert "and Nav2 aborted the goal (150 s after goal dispatch)" in result.error_message

    def test_a_success_is_judged(self, sample_seed: ScenarioSeed, tmp_path: Path) -> None:
        _write_frozen_nav2_log(tmp_path)
        goal = sample_seed.actors_robot.goal
        snapshot = MetricsSnapshot(
            engine="isaac",
            ground_truth_speed_track=[(52.0, goal.x + 0.2, goal.y, goal.yaw, 0.0)],
        )
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "succeeded", "duration_s": 12.0}),
                snapshot=snapshot,
            )
        assert result.status == "passed"
        assert result.nav_status == "succeeded"

    def test_a_frozen_buffer_on_another_build_is_judged(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_frozen_nav2_log(tmp_path)
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=None):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 150.0}),
            )
        assert result.status == "failed"
        assert result.nav_status == "aborted"
        assert result.error_kind is None

    def test_a_buffer_that_fell_behind_is_judged(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_frozen_nav2_log(tmp_path, lines=3)
        with patch("simsentry.runner.deadlocking_tf2_build", return_value=_DEADLOCKING_BUILD):
            result = self._judge(
                sample_seed,
                tmp_path,
                DriveOutcome(nav_result={"status": "aborted", "duration_s": 150.0}),
            )
        assert result.status == "failed"
        assert result.nav_status == "aborted"


class TestMeasureEndBelief:
    """Pairing AMCL's last pose with the track the goal check reads."""

    def test_the_ranked_track_is_used(self) -> None:
        """Ground truth is preferred over the odom stream, as it is for the goal check."""
        snapshot = MetricsSnapshot(
            speed_track=[(50.0, 4.0, 0.0, 0.0, 0.0)],
            ground_truth_speed_track=[(50.0, 1.0, 0.0, 0.0, 0.0)],
        )
        pose = AmclPose(stamp_s=50.0, x=1.0, y=0.5, yaw=0.0)

        belief = measure_end_belief(pose, snapshot, seed_id="wh_nav_bas_002")

        assert belief is not None
        assert belief.error_m == pytest.approx(0.5)
        assert belief.source == "ground-truth"

    def test_no_pose_records_no_value(self) -> None:
        snapshot = MetricsSnapshot(speed_track=[(50.0, 4.0, 0.0, 0.0, 0.0)])

        assert measure_end_belief(None, snapshot, seed_id="wh_nav_bas_002") is None

    def test_a_pose_older_than_the_track_records_no_value(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A robot that never moved after the collector started has no sample near AMCL's pose."""
        caplog.set_level(logging.INFO, logger="simsentry.runner")
        snapshot = MetricsSnapshot(speed_track=[(50.0, 4.0, 0.0, 0.0, 0.0)])
        pose = AmclPose(stamp_s=50.0 - PAIRING_LIMIT_S - 3.0, x=4.0, y=0.0, yaw=0.0)

        assert measure_end_belief(pose, snapshot, seed_id="wh_nav_bas_002") is None
        assert "contains no sample within 0.1 s of AMCL's last pose (sim 46.9 s)" in caplog.text


class TestNavResultInstant:
    """Where the instant of a reported success comes from."""

    _PAIRS = [(1000.0, 60.0), (1030.0, 90.0)]

    @staticmethod
    def _log(tmp_path: Path, wall_s: float | None) -> Path:
        log = tmp_path / NAV2_CONTAINER_LOG_NAME
        if wall_s is not None:
            log.write_text(
                f"[component_container_isolated-1] [INFO] [{wall_s:.9f}] [bt_navigator]: "
                "Goal succeeded\n",
                encoding="utf-8",
            )
        return log

    def _drive(self, **overrides: object) -> DriveOutcome:
        fields: dict[str, object] = {
            "nav_result": {"status": "succeeded", "duration_s": 20.0},
            "dispatch_sim_s": 62.0,
            "sim_duration_s": 20.0,
            "wall_sim_pairs": self._PAIRS,
        }
        return DriveOutcome(**{**fields, **overrides})

    def test_nav2s_line_gives_the_instant_on_the_simulation_clock(self, tmp_path: Path) -> None:
        instant = nav_result_instant(self._drive(), self._log(tmp_path, 1021.6))

        assert instant is not None
        assert instant.sim_s == pytest.approx(81.6)
        assert instant.source == "nav2_result"

    def test_a_log_without_the_line_reads_the_goal_clients_return(self, tmp_path: Path) -> None:
        instant = nav_result_instant(self._drive(), self._log(tmp_path, None))

        assert instant == ResultInstant(82.0, "goal_client_return")

    @pytest.mark.parametrize("wall_s", [1022.1, 1001.9])
    def test_a_line_outside_the_drive_reads_the_goal_clients_return(
        self, tmp_path: Path, wall_s: float
    ) -> None:
        """The goal client returns after Nav2's result, and the goal was sent before it."""
        instant = nav_result_instant(self._drive(), self._log(tmp_path, wall_s))

        assert instant == ResultInstant(82.0, "goal_client_return")

    def test_a_line_at_the_goal_clients_return_is_nav2s(self, tmp_path: Path) -> None:
        instant = nav_result_instant(self._drive(), self._log(tmp_path, 1022.0))

        assert instant == ResultInstant(82.0, "nav2_result")

    @pytest.mark.parametrize("pairs", [[], [(1000.0, 60.0), (1020.0, 80.0)]])
    def test_pairs_that_do_not_span_the_line_read_the_goal_clients_return(
        self, tmp_path: Path, pairs: list[tuple[float, float]]
    ) -> None:
        instant = nav_result_instant(self._drive(wall_sim_pairs=pairs), self._log(tmp_path, 1021.6))

        assert instant == ResultInstant(82.0, "goal_client_return")

    @pytest.mark.parametrize("missing", ["dispatch_sim_s", "sim_duration_s"])
    def test_a_drive_without_a_clock_sample_has_no_instant(
        self, tmp_path: Path, missing: str
    ) -> None:
        drive = self._drive(**{missing: None})

        assert nav_result_instant(drive, self._log(tmp_path, 1021.6)) is None


class TestCrossCheckGoal:
    """Pure behavior of the goal cross-check."""

    _GOAL = Pose(x=3.0, y=1.0, yaw=0.0)
    _ORIGIN = Pose(x=0.0, y=0.0, yaw=0.0)
    _TOLERANCE = GoalTolerance(tolerance_m=0.25, source="general_goal_checker's xy_goal_tolerance")
    _LINE_M = 0.25 + GOAL_ARRIVAL_ALLOWANCE_M

    @staticmethod
    def _ending_at(x: float, y: float, yaw: float = 0.0) -> MetricsSnapshot:
        return MetricsSnapshot(speed_track=[(1.0, x, y, yaw, 0.0)])

    def _check(
        self, status: str, snapshot: MetricsSnapshot, goal: Pose | None = None, **kwargs: object
    ) -> GoalCrossCheck:
        kwargs.setdefault("tolerance", self._TOLERANCE)
        return cross_check_goal(status, goal or self._GOAL, snapshot, seed_id="s", **kwargs)

    def test_at_the_limit_confirms(self) -> None:
        check = self._check("succeeded", self._ending_at(self._LINE_M, 0.0), self._ORIGIN)

        assert check.goal_reached is True
        assert check.nav_status == "succeeded"
        assert check.end_distance_m == self._LINE_M
        assert check.end_pose == (self._LINE_M, 0.0, 0.0)

    def test_just_beyond_the_limit_is_unverified(self, caplog) -> None:
        with caplog.at_level(logging.ERROR):
            check = self._check(
                "succeeded", self._ending_at(0.0, self._LINE_M + 0.01), self._ORIGIN
            )

        assert check.goal_reached is False
        assert check.nav_status == GOAL_UNVERIFIED_STATUS
        assert check.end_distance_m == pytest.approx(self._LINE_M + 0.01)
        assert (
            "Nav2 reported success with the robot 0.61 m from the goal at the track's last "
            "sample, more than 0.60 m: general_goal_checker's xy_goal_tolerance 0.25 m, plus "
            "0.35 m for Nav2's localization error. The robot was at (0.00, 0.61) and the goal is at (0.00, 0.00)"
        ) in caplog.text
        assert "localizer" not in caplog.text

    def test_the_limit_follows_the_robots_own_goal_tolerance(self) -> None:
        """One end position is beyond a 0.25 m checker's limit and within a 0.35 m checker's."""
        snapshot = self._ending_at(3.65, 1.0)
        wide = GoalTolerance(tolerance_m=0.35, source="general_goal_checker's xy_goal_tolerance")

        assert self._check("succeeded", snapshot).nav_status == GOAL_UNVERIFIED_STATUS
        assert self._check("succeeded", snapshot, tolerance=wide).goal_reached is True

    def test_a_success_is_read_at_nav2s_result(self) -> None:
        """What moves the robot after Nav2's result is not in the judged distance."""
        snapshot = MetricsSnapshot(
            speed_track=[
                (100.0, 3.2, 1.0, 0.0, 0.1),
                (100.4, 3.3, 1.0, 0.0, 0.1),
                (101.5, 4.4, 1.0, 0.0, 0.9),
            ]
        )

        check = self._check("succeeded", snapshot, result=ResultInstant(100.5, "nav2_result"))

        assert check.goal_reached is True
        assert check.end_distance_m == pytest.approx(0.3)
        assert check.end_pose == (3.3, 1.0, 0.0)
        assert check.instant == "nav2_result"
        assert self._check("succeeded", snapshot).nav_status == GOAL_UNVERIFIED_STATUS

    def test_a_success_read_at_the_goal_clients_return_says_so(self, caplog) -> None:
        snapshot = MetricsSnapshot(
            speed_track=[(100.0, 3.3, 1.0, 0.0, 0.1), (100.4, 3.9, 1.0, 0.0, 0.9)]
        )

        with caplog.at_level(logging.ERROR):
            check = self._check(
                "succeeded", snapshot, result=ResultInstant(100.5, "goal_client_return")
            )

        assert check.nav_status == GOAL_UNVERIFIED_STATUS
        assert check.instant == "goal_client_return"
        assert (
            "Nav2 reported success with the robot 0.90 m from the goal when the goal client "
            "returned, more than 0.60 m"
        ) in caplog.text

    def test_a_result_before_the_first_sample_reads_the_last_sample(self) -> None:
        snapshot = MetricsSnapshot(speed_track=[(105.0, 3.2, 1.0, 0.0, 0.0)])

        check = self._check("succeeded", snapshot, result=ResultInstant(100.0, "nav2_result"))

        assert check.end_pose == (3.2, 1.0, 0.0)
        assert check.instant == "last_sample"

    @pytest.mark.parametrize("status", ["aborted", "timeout"])
    def test_a_non_success_is_read_at_the_last_sample(self, status: str) -> None:
        snapshot = MetricsSnapshot(
            speed_track=[(100.0, 9.0, 1.0, 0.0, 0.3), (102.0, 8.0, 1.0, 0.0, 0.3)]
        )

        check = self._check(status, snapshot, result=ResultInstant(100.5, "nav2_result"))

        assert check.end_pose == (8.0, 1.0, 0.0)
        assert check.end_distance_m == pytest.approx(5.0)
        assert check.instant == "last_sample"

    def test_a_track_whose_subscriber_exited_leaves_nav2s_success_standing(self) -> None:
        """The robot drove on after the last sample, so that sample proves nothing."""
        snapshot = MetricsSnapshot(
            speed_track=[(100.0, 9.0, 7.0, 0.0, 0.5)],
            odom_coverage=SourceCoverage(
                samples=300,
                first_stamp_s=50.0,
                last_stamp_s=100.0,
                reader_exit="signal SIGKILL",
            ),
            stop_stamp_s=111.0,
        )

        check = self._check("succeeded", snapshot, result=ResultInstant(100.0, "nav2_result"))

        assert check == GoalCrossCheck(True, "succeeded", None, None)

    @pytest.mark.parametrize("status", ["aborted", "canceled", "timeout", "failed"])
    def test_a_non_success_records_its_distance_and_is_never_flipped(self, status: str) -> None:
        check = self._check(status, self._ending_at(3.2, 1.0))

        assert check.goal_reached is False
        assert check.nav_status == status
        assert check.end_distance_m == pytest.approx(0.2)
        assert check.end_pose == (3.2, 1.0, 0.0)

    @pytest.mark.parametrize("status", ["succeeded", "aborted", "timeout"])
    def test_no_track_records_nothing(self, status: str) -> None:
        check = self._check(status, MetricsSnapshot())

        assert check == GoalCrossCheck(status == "succeeded", status, None, None)

    @staticmethod
    def _stopped_recording_at(x: float, y: float, *, tail_s: float) -> MetricsSnapshot:
        """A stream track whose last sample came *tail_s* before the run ended."""
        return MetricsSnapshot(
            speed_track=[(100.0, 0.0, 0.0, 0.0, 0.2), (113.0, x, y, 0.0, 0.2)],
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=113.0 + tail_s,
        )

    def test_a_track_that_stopped_early_never_fails_a_reported_success(self, caplog) -> None:
        """A recorder that died mid-route is not evidence about where the robot ended."""
        snapshot = self._stopped_recording_at(3.0, 7.0, tail_s=47.0)

        with caplog.at_level(logging.WARNING):
            check = self._check("succeeded", snapshot)

        assert check == GoalCrossCheck(True, "succeeded", None, None)
        assert any(
            "track [stream] ended 47 s before the run did" in r.message for r in caplog.records
        )

    @pytest.mark.parametrize("status", ["aborted", "timeout"])
    def test_a_track_that_stopped_early_names_no_distance(self, status: str) -> None:
        snapshot = self._stopped_recording_at(3.0, 7.0, tail_s=47.0)

        check = self._check(status, snapshot)

        assert check == GoalCrossCheck(False, status, None, None)

    def test_a_short_silence_before_the_end_still_checks_the_success(self) -> None:
        snapshot = self._stopped_recording_at(3.0, 7.0, tail_s=5.0)

        check = self._check("succeeded", snapshot)

        assert check.goal_reached is False
        assert check.nav_status == GOAL_UNVERIFIED_STATUS
        assert check.end_distance_m == pytest.approx(6.0)

    def test_the_allowance_is_0_35_m(self) -> None:
        assert GOAL_ARRIVAL_ALLOWANCE_M == 0.35


class TestServiceQosProfile:
    """Every ROS 2 subprocess a run launches inherits the Fast DDS profile."""

    def test_run_scenario_applies_the_profile(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv(DDS_PROFILE_ENV, raising=False)

        run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert os.environ[DDS_PROFILE_ENV] == str(profile_path())

    def test_run_suite_applies_the_profile(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv(DDS_PROFILE_ENV, raising=False)

        run_suite([sample_seed], replay_dir=tmp_path / "replays")

        assert os.environ[DDS_PROFILE_ENV] == str(profile_path())

    def test_run_suite_launches_a_copy_of_a_user_profile(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(
            (
                Path(__file__).parent / "fixtures" / "dds_profiles" / "nvidia_isaac_sim.xml"
            ).read_bytes()
        )
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))

        results = run_suite([sample_seed], replay_dir=tmp_path / "replays")

        copy = Path(os.environ[DDS_PROFILE_ENV])
        assert copy != user_file
        assert copy.name == "fastdds_profile.xml" and copy.is_file()
        assert [r.status for r in results] == ["passed"]

    def test_run_suite_types_a_profile_the_run_cannot_use_as_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        missing = tmp_path / "gone.xml"
        monkeypatch.setenv(DDS_PROFILE_ENV, str(missing))
        seen = []

        results = run_suite(
            [sample_seed],
            replay_dir=tmp_path / "replays",
            on_result=lambda index, result: seen.append((index, result)),
        )

        assert [r.status for r in results] == ["error"]
        assert results[0].error_kind == "config"
        assert results[0].error_message.startswith(f"{DDS_PROFILE_ENV} points to {missing}")
        assert seen == [(0, results[0])]
        assert os.environ[DDS_PROFILE_ENV] == str(missing)
        bundled = json.loads(
            (tmp_path / "replays" / "replays" / sample_seed.id / "result.json").read_text()
        )
        assert (bundled["status"], bundled["error_kind"]) == ("error", "config")

    def test_the_pool_and_the_isaac_runner_start_on_the_copy(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch
    ) -> None:
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(
            (
                Path(__file__).parent / "fixtures" / "dds_profiles" / "nvidia_isaac_sim.xml"
            ).read_bytes()
        )
        seen: list[str] = []

        def _record_profile(*_args, **_kwargs) -> list:
            seen.append(os.environ[DDS_PROFILE_ENV])
            return []

        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        with patch("simsentry.runner._run_suite_parallel", side_effect=_record_profile):
            run_suite([sample_seed, sample_seed], parallel=2)
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=_record_profile):
            run_suite([sample_seed], engine="isaac")

        assert len(seen) == 2
        assert all(Path(path).name == "fastdds_profile.xml" for path in seen)

    def test_only_an_isaac_suite_gives_a_user_profile_the_receive_buffer(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch
    ) -> None:
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(
            (
                Path(__file__).parent / "fixtures" / "dds_profiles" / "nvidia_isaac_sim.xml"
            ).read_bytes()
        )
        seen: list[bytes] = []

        def _record_profile(*_args, **_kwargs) -> list:
            seen.append(Path(os.environ[DDS_PROFILE_ENV]).read_bytes())
            return []

        monkeypatch.setattr("simsentry.dds_profile._copy_folder_path", tmp_path / "isaac")
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=_record_profile):
            run_suite([sample_seed], engine="isaac")
        monkeypatch.setattr("simsentry.dds_profile._copy_folder_path", tmp_path / "gazebo")
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        with patch("simsentry.runner._run_suite_parallel", side_effect=_record_profile):
            run_suite([sample_seed, sample_seed], parallel=2)

        buffer = f"<receiveBufferSize>{ISAAC_RECEIVE_BUFFER_BYTES}</receiveBufferSize>".encode()
        assert [buffer in data for data in seen] == [True, False]

    def test_an_isaac_suite_types_a_buffer_fast_dds_cannot_read_as_config(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch
    ) -> None:
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(
            b"<profiles><transport_descriptors><transport_descriptor>"
            b"<transport_id>t</transport_id><type>UDPv4</type>"
            b"<receiveBufferSize>large</receiveBufferSize></transport_descriptor>"
            b'</transport_descriptors><participant profile_name="p" is_default_profile="true">'
            b"<rtps><userTransports><transport_id>t</transport_id></userTransports>"
            b"</rtps></participant></profiles>"
        )
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        isaac_suite = MagicMock(return_value=[])

        with patch("simsentry.runner._get_isaac_suite_runner", return_value=isaac_suite):
            results = run_suite([sample_seed], engine="isaac", replay_dir=tmp_path / "replays")

        isaac_suite.assert_not_called()
        assert [(r.status, r.error_kind) for r in results] == [("error", "config")]
        assert results[0].error_message.startswith(
            f"{DDS_PROFILE_ENV} points to {user_file}, whose <receiveBufferSize> contains 'large'"
        )

    def test_run_scenario_types_a_profile_the_run_cannot_use_as_config(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        missing = tmp_path / "gone.xml"
        monkeypatch.setenv(DDS_PROFILE_ENV, str(missing))

        result = run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert result.status == "error"
        assert result.error_kind == "config"
        assert result.error_message.startswith(f"{DDS_PROFILE_ENV} points to {missing}")
        assert "cannot be read" in result.error_message


class TestFastDdsPin:
    """Every ROS 2 process a run starts loads Fast DDS, whatever the shell set."""

    def test_run_suite_replaces_another_rmw_and_names_it_once(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch,
        caplog,
    ) -> None:
        monkeypatch.setenv(RMW_ENV, "rmw_cyclonedds_cpp")
        text = replaced_rmw_text("rmw_cyclonedds_cpp")

        with caplog.at_level(logging.WARNING):
            results = run_suite([sample_seed, sample_seed], replay_dir=tmp_path / "replays")

        assert [r.status for r in results] == ["passed", "passed"]
        assert os.environ[RMW_ENV] == FAST_DDS_RMW
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert [r.getMessage() for r in warnings if r.getMessage() == text] == [text]
        run_log = (tmp_path / "replays" / "replays" / sample_seed.id / RUN_LOG_NAME).read_text(
            encoding="utf-8"
        )
        assert f"INFO  [{sample_seed.id}] {text}" in run_log

    def test_run_suite_names_nothing_when_the_shell_sets_fast_dds(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        tmp_path: Path,
        monkeypatch,
        caplog,
    ) -> None:
        monkeypatch.setenv(RMW_ENV, FAST_DDS_RMW)

        with caplog.at_level(logging.INFO):
            run_suite([sample_seed], replay_dir=tmp_path / "replays")

        assert os.environ[RMW_ENV] == FAST_DDS_RMW
        assert f"{RMW_ENV} was" not in caplog.text

    def test_the_check_and_every_runner_start_on_fast_dds(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch
    ) -> None:
        seen: list[str] = []

        def _record_rmw(*_args, **_kwargs) -> list:
            seen.append(os.environ[RMW_ENV])
            return []

        monkeypatch.setattr("simsentry.runner.check_fast_dds_loads", _record_rmw)
        monkeypatch.setenv(RMW_ENV, "rmw_cyclonedds_cpp")
        with patch("simsentry.runner._run_suite_parallel", side_effect=_record_rmw):
            run_suite([sample_seed, sample_seed], parallel=2)
        monkeypatch.setenv(RMW_ENV, "rmw_connextdds")
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=_record_rmw):
            run_suite([sample_seed], engine="isaac")

        assert seen == [FAST_DDS_RMW] * 4

    def test_an_isaac_suite_checks_on_the_environment_pro_gives_ros2(
        self, sample_seed: ScenarioSeed, monkeypatch
    ) -> None:
        checked: list = []
        monkeypatch.setattr(
            "simsentry.runner.check_fast_dds_loads", lambda env=None: checked.append(env)
        )
        monkeypatch.setattr(
            "simsentry.runner._get_isaac_ros_cli_env", lambda: lambda: {"PATH": "/usr/bin"}
        )
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=lambda *_a, **_k: []):
            run_suite([sample_seed], engine="isaac")
        with patch("simsentry.runner._run_suite_parallel", return_value=[]):
            run_suite([sample_seed, sample_seed], parallel=2)

        assert checked[0] == {"PATH": "/usr/bin"}
        assert checked[1] == {**os.environ, **NO_BYTECODE_ENV}

    def test_run_suite_refuses_a_host_that_cannot_load_fast_dds(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        def _cannot_load(env=None) -> None:
            raise DdsProfileError("this ROS 2 install cannot load it")

        monkeypatch.setattr("simsentry.runner.check_fast_dds_loads", _cannot_load)

        results = run_suite([sample_seed], replay_dir=tmp_path / "replays")

        assert [(r.status, r.error_kind) for r in results] == [("error", "config")]
        assert results[0].error_message == "this ROS 2 install cannot load it"
        _mock_all_adapters["launch_gazebo_headless"].assert_not_called()

    def test_run_suite_refuses_an_assert_for_another_rmw(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv(RMW_ASSERT_ENV, "rmw_cyclonedds_cpp")

        results = run_suite([sample_seed], engine="isaac", replay_dir=tmp_path / "replays")

        assert [(r.status, r.error_kind) for r in results] == [("error", "config")]
        assert results[0].error_message.startswith(f"{RMW_ASSERT_ENV} is rmw_cyclonedds_cpp.")

    def test_run_scenario_refuses_an_assert_for_another_rmw(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv(RMW_ASSERT_ENV, "rmw_cyclonedds_cpp")

        result = run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert (result.status, result.error_kind) == ("error", "config")
        assert RMW_ASSERT_ENV in result.error_message


class TestBlasThreadEnv:
    """Every process a run starts inherits an OpenBLAS thread count of one."""

    def test_run_scenario_applies_the_count(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv(BLAS_THREADS_ENV, raising=False)

        run_scenario(sample_seed, work_dir=tmp_path / "work")

        assert os.environ[BLAS_THREADS_ENV] == "1"

    def test_run_suite_applies_the_count(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv(BLAS_THREADS_ENV, raising=False)

        run_suite([sample_seed], replay_dir=tmp_path / "replays")

        assert os.environ[BLAS_THREADS_ENV] == "1"


class TestRunSuiteRosDomain:
    """Every shape reads ROS_DOMAIN_ID the same way, and a domain the run cannot use is refused first.

    The pool and the Isaac runner are mocked. The live pool's domains are
    read in the Docker smoke.
    """

    @staticmethod
    def _capturing_pool(captured: dict):
        def _fake(payloads, worker_fn, *, on_result, **kwargs):
            captured.update(kwargs, payloads=payloads)
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed", engine="gazebo"),
                )
            return []

        return _fake

    def test_a_domain_outside_the_safe_ranges_types_every_seed_config(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROS_DOMAIN_ID", "150")
        seen: list[tuple[int, ScenarioResult]] = []

        with (
            patch("simsentry.runner.run_pool") as mock_pool,
            patch("simsentry.runner.run_scenario") as mock_scenario,
        ):
            results = run_suite(
                [sample_seed, sample_seed],
                parallel=2,
                replay_dir=tmp_path / "replays",
                on_result=lambda index, result: seen.append((index, result)),
            )

        mock_pool.assert_not_called()
        mock_scenario.assert_not_called()
        assert [r.status for r in results] == ["error", "error"]
        assert {r.error_kind for r in results} == {"config"}
        assert results[0].error_message.startswith(
            "ROS_DOMAIN_ID=150 with 2 concurrent scenarios (--parallel) would use domains "
            "150 to 151, and 150 is outside the domains the run uses. "
        )
        assert results[0].error_message.endswith(
            "Set ROS_DOMAIN_ID between 0 and 100 or between 215 and 231."
        )
        assert seen == [(0, results[0]), (1, results[1])]
        bundled = json.loads(
            (tmp_path / "replays" / "replays" / sample_seed.id / "result.json").read_text()
        )
        assert (bundled["status"], bundled["error_kind"]) == ("error", "config")

    def test_a_leading_zero_is_refused_as_config(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROS_DOMAIN_ID", "042")

        with patch("simsentry.runner.run_scenario") as mock_scenario:
            results = run_suite([sample_seed])

        mock_scenario.assert_not_called()
        assert results[0].error_kind == "config"
        assert results[0].error_message.startswith("ROS_DOMAIN_ID='042' is not a plain decimal")

    def test_the_pool_starts_on_the_environment_base(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        monkeypatch.setenv("ROS_DOMAIN_ID", "30")
        captured: dict = {}

        with (
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
            patch("simsentry.runner.run_pool", side_effect=self._capturing_pool(captured)),
        ):
            results = run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert captured["base_domain_id"] == 30
        assert captured["num_workers"] == 2
        assert all(r.status == "passed" for r in results)
        assert "Workers on ROS domains 30 to 31" in caplog.text

    def test_an_unset_variable_is_domain_zero(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
        captured: dict = {}

        with patch("simsentry.runner.run_pool", side_effect=self._capturing_pool(captured)):
            run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert captured["base_domain_id"] == 0

    def test_reps_pass_the_base_to_the_pool(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A reps run at --parallel 1 is a pool of one worker on the caller's domain."""
        monkeypatch.setenv("ROS_DOMAIN_ID", "101")
        captured: dict = {}

        with patch("simsentry.runner.run_pool", side_effect=self._capturing_pool(captured)):
            results = run_suite([sample_seed], parallel=1, reps=2, engine="gazebo")

        assert captured["base_domain_id"] == 101
        assert captured["num_workers"] == 1
        assert results[0].status == "passed"

    def test_one_seed_at_a_range_edge_runs_whatever_parallel_says(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict, monkeypatch, caplog
    ) -> None:
        """A single seed never starts the pool, so only its own domain counts."""
        monkeypatch.setenv("ROS_DOMAIN_ID", "101")

        with (
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
            patch("simsentry.runner.run_pool") as mock_pool,
        ):
            results = run_suite([sample_seed], parallel=8)

        mock_pool.assert_not_called()
        assert results[0].status == "passed"
        assert "ROS domain 101" in caplog.text

    def test_the_pool_counts_only_the_workers_it_starts(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROS_DOMAIN_ID", "100")
        captured: dict = {}

        with patch("simsentry.runner.run_pool", side_effect=self._capturing_pool(captured)):
            two = run_suite([sample_seed, sample_seed], parallel=4, engine="gazebo")
            three = run_suite([sample_seed] * 3, parallel=4, engine="gazebo")

        assert [r.status for r in two] == ["passed", "passed"]
        assert len(captured["payloads"]) == 2
        assert [r.status for r in three] == ["error"] * 3
        assert "would use domains 100 to 102" in three[0].error_message
        assert three[0].error_message.endswith(
            "Set ROS_DOMAIN_ID between 0 and 99 or between 215 and 230, or run --parallel 2."
        )

    def test_reps_count_every_rep_a_worker_takes(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One seed at --reps 3 --parallel 3 is a pool of three workers, so it needs three domains."""
        monkeypatch.setenv("ROS_DOMAIN_ID", "100")

        with patch("simsentry.runner.run_pool") as mock_pool:
            results = run_suite([sample_seed], parallel=3, reps=3, engine="gazebo")

        mock_pool.assert_not_called()
        assert results[0].error_kind == "config"
        assert "with 3 concurrent scenarios (--parallel) would use domains 100 to 102" in (
            results[0].error_message
        )

    def test_a_pool_in_the_upper_safe_range_starts_there(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        monkeypatch.setenv("ROS_DOMAIN_ID", "215")
        captured: dict = {}

        with (
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
            patch("simsentry.runner.run_pool", side_effect=self._capturing_pool(captured)),
        ):
            results = run_suite([sample_seed, sample_seed], parallel=2, engine="gazebo")

        assert captured["base_domain_id"] == 215
        assert all(r.status == "passed" for r in results)
        assert "Workers on ROS domains 215 to 216" in caplog.text

    def test_packed_isaac_envs_take_one_domain_each(
        self, sample_seed: ScenarioSeed, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        """A packed Isaac run takes N domains from the base and is refused past the safe range like a pool."""
        captured: dict = {}
        runner = TestRunSuiteIsaacRouting._capturing_runner(captured)

        monkeypatch.setenv("ROS_DOMAIN_ID", "98")
        with (
            caplog.at_level(logging.INFO, logger="simsentry.runner"),
            patch("simsentry.runner._get_isaac_suite_runner", return_value=runner),
        ):
            packed = run_suite([sample_seed] * 4, parallel=4, engine="isaac")
        assert [r.status for r in packed] == ["passed"] * 4
        assert captured["n_envs"] == 4
        assert "Packed environments on ROS domains 98 to 101" in caplog.text

        captured.clear()
        monkeypatch.setenv("ROS_DOMAIN_ID", "100")
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=runner):
            refused = run_suite([sample_seed] * 4, parallel=4, engine="isaac")
        assert captured == {}
        assert [r.error_kind for r in refused] == ["config"] * 4
        assert "with 4 concurrent scenarios (--parallel) would use domains 100 to 103" in (
            refused[0].error_message
        )

        captured.clear()
        monkeypatch.setenv("ROS_DOMAIN_ID", "150")
        with patch("simsentry.runner._get_isaac_suite_runner", return_value=runner):
            single = run_suite([sample_seed], engine="isaac")
        assert captured == {}
        assert single[0].error_message.startswith(
            "ROS_DOMAIN_ID=150 is outside the domains the run uses."
        )


class TestPinnedIsaacAsset:
    """On Isaac Sim a built-in robot's profile goes through simsentry-pro's verified copy."""

    def test_isaac_returns_what_the_pro_hook_returns(self, monkeypatch: pytest.MonkeyPatch) -> None:
        registry_profile = _resolve_robot_profile_for_run(None, engine="gazebo")
        swapped = registry_profile.model_copy(update={"spawn_z_offset": 0.123})
        seen: list[RobotProfile] = []

        def _swap(profile: RobotProfile) -> RobotProfile:
            seen.append(profile)
            return swapped

        monkeypatch.setattr("simsentry.runner._get_pinned_asset_resolver", lambda: _swap)

        assert _resolve_robot_profile_for_run(None, engine="isaac") is swapped
        assert seen == [registry_profile]

    def test_gazebo_does_not_ask_the_pro_hook(self, monkeypatch: pytest.MonkeyPatch) -> None:
        hook = MagicMock(side_effect=AssertionError("the hook was asked"))
        monkeypatch.setattr("simsentry.runner._get_pinned_asset_resolver", hook)

        _resolve_robot_profile_for_run(None, engine="gazebo")

        hook.assert_not_called()

    def test_isaac_without_pro_keeps_the_registry_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.runner._get_pinned_asset_resolver", lambda: None)

        profile = _resolve_robot_profile_for_run(None, engine="isaac")

        assert profile == _resolve_robot_profile_for_run(None, engine="gazebo")

    def test_a_custom_robot_does_not_ask_the_pro_hook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        custom = MagicMock(name="custom_profile")
        hook = MagicMock(side_effect=AssertionError("the hook was asked"))
        monkeypatch.setattr("simsentry.runner.materialize_custom_profile", lambda *a, **k: custom)
        monkeypatch.setattr("simsentry.runner._get_pinned_asset_resolver", hook)
        config = ProjectConfig(robot=ConfigRobotConfig(model="custom"))

        assert _resolve_robot_profile_for_run(config, engine="isaac") is custom
        hook.assert_not_called()

    def test_a_missing_copy_ends_the_scenario_in_phase_1_as_config(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = "Robot 'carter' runs on Isaac Sim from a copy of its USD files on this host"

        def _missing(profile: RobotProfile) -> RobotProfile:
            raise ValueError(message)

        select_adapter = MagicMock(side_effect=AssertionError("an adapter was built"))
        monkeypatch.setattr("simsentry.runner._get_pinned_asset_resolver", lambda: _missing)
        monkeypatch.setattr("simsentry.runner._select_adapter", select_adapter)

        result = run_scenario(sample_seed, work_dir=tmp_path / "work", engine="isaac")

        assert (result.status, result.error_kind) == ("error", "config")
        assert result.error_message == message
        assert "generate_world" not in result.phases_completed
        select_adapter.assert_not_called()


class TestRecordWorldClearance:
    """The judged snapshot holds the world clearance reading, or why the run gives none."""

    def test_an_unknown_outline_is_the_reason(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        judged = MetricsSnapshot(speed_track=[(1.0, 0.0, 0.0, 0.0, 0.0)])
        _record_world_clearance(judged, sample_seed, None, tmp_path)
        assert judged.min_clearance_m is None
        assert judged.clearance_skip_reason == (
            "the robot's outline is unknown (set robot.footprint)"
        )
        assert judged.clearance_source == "stream"

    def test_the_seeds_world_is_measured_from_the_track(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        start = sample_seed.actors_robot.start
        judged = MetricsSnapshot(
            speed_track=[
                (1.0, start.x, start.y, start.yaw, 0.0),
                (1.1, start.x, start.y, start.yaw, 0.0),
            ]
        )
        outline = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline
        _record_world_clearance(judged, sample_seed, outline, tmp_path)
        assert judged.clearance_skip_reason is None
        assert judged.min_clearance_m is not None and judged.min_clearance_m > 0.0
        assert judged.clearance_body
        assert [t for t, _ in judged.clearance_samples] == [1.0, 1.1]


# The recorded bas_018 run: both managers lost a heartbeat, and the container
# then died when Nav2 brought its nodes up again.
_LAPSE_THEN_CRASH_LOG = (
    "[component_container_isolated-1] [INFO] [1793280969.234807089] "
    "[lifecycle_manager_navigation]: Managed nodes are active\n"
    "[component_container_isolated-1] [ERROR] [1793280974.834996669] "
    "[lifecycle_manager_navigation]: CRITICAL FAILURE: SERVER controller_server IS DOWN after "
    "not receiving a heartbeat for 4000 ms. Shutting down related nodes.\n"
    "[component_container_isolated-1] [ERROR] [1793280974.931419820] "
    "[lifecycle_manager_localization]: CRITICAL FAILURE: SERVER map_server IS DOWN after not "
    "receiving a heartbeat for 4000 ms. Shutting down related nodes.\n"
    "[component_container_isolated-1] Magick: abort due to signal 11 (SIGSEGV) "
    '"Segmentation Fault"...\n'
    "[ERROR] [component_container_isolated-1]: process has died [pid 708477, exit code -6, cmd "
    "'/opt/ros/jazzy/lib/rclcpp_components/component_container_isolated --ros-args'].\n"
)


class TestJudgeDriveLapseLabel:
    """A lost heartbeat is the run's error when Nav2 then exited or had already reported its result."""

    def test_a_nav2_exit_after_a_lost_heartbeat_reads_as_the_loss(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(_LAPSE_THEN_CRASH_LOG, encoding="utf-8")
        result = TestJudgeDrive._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "failed", "duration_s": 0.4}, nav2_exit=0),
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        first, _, second = result.error_message.partition("\n")
        assert first.startswith(
            f"env 1: {NAV2_HEARTBEAT_LOST_STATUS}: Nav2's lifecycle manager received no "
            "heartbeat from controller_server for 4000 ms"
        )
        assert second.startswith(
            "After the reset, Nav2's container component_container_isolated (pid 708477) died of "
            "signal SIGABRT"
        )
        assert second.endswith("Nav2's log is nav2_container.log in the replay bundle.")

    def test_a_launch_that_raised_after_a_lost_heartbeat_is_named_after_the_reset(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        log = _LAPSE_THEN_CRASH_LOG.replace(
            "[ERROR] [component_container_isolated-1]: process has died",
            "[ERROR] [launch]: Caught exception in launch (see debug for traceback): argument "
            "of type 'NoneType' is not iterable\n"
            "[ERROR] [component_container_isolated-1]: process has died",
        )
        (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(log, encoding="utf-8")
        result = TestJudgeDrive._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "failed", "duration_s": 0.4}, nav2_exit=1),
        )

        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_kind == "infrastructure"
        _, _, second = result.error_message.partition("\n")
        assert second == (
            "After the reset, the ros2 launch process that starts Nav2 raised an exception, shut "
            "down and exited with code 1. After the exception, Nav2's container "
            "component_container_isolated (pid 708477) died of signal SIGABRT (exit code -6) "
            "after GraphicsMagick's process-wide signal handler caught SIGSEGV in a thread it "
            "does not name. The launch's exception: argument of type 'NoneType' is not "
            "iterable. Nav2's log is nav2_container.log in the replay bundle."
        )

    def test_a_nav2_exit_with_no_lost_heartbeat_keeps_its_name(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        log = "\n".join(
            line for line in _LAPSE_THEN_CRASH_LOG.splitlines() if "CRITICAL" not in line
        )
        (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(log + "\n", encoding="utf-8")
        result = TestJudgeDrive._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "failed", "duration_s": 0.4}, nav2_exit=0),
        )

        assert result.nav_status == NAV2_EXITED_STATUS
        assert result.error_message.startswith(
            f"env 1: {NAV2_EXITED_STATUS}: Nav2's container component_container_isolated "
            "(pid 708477) died of signal SIGABRT"
        )

    def test_a_loss_after_nav2s_result_names_the_result(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        prefix = "[component_container_isolated-1]"
        (tmp_path / NAV2_CONTAINER_LOG_NAME).write_text(
            f"{prefix} [ERROR] [1791431718.0] [bt_navigator]: Goal failed\n"
            f"{prefix} [ERROR] [1791431756.7] [lifecycle_manager_navigation]: CRITICAL FAILURE: "
            "SERVER controller_server IS DOWN after not receiving a heartbeat for 4000 ms. "
            "Shutting down related nodes.\n",
            encoding="utf-8",
        )
        result = TestJudgeDrive._judge(
            sample_seed,
            tmp_path,
            DriveOutcome(nav_result={"status": "failed", "duration_s": 169.0}),
            snapshot=TestJudgeDriveHeartbeatLost._track((-1.0, -2.1)),
        )

        assert result.status == "error"
        assert result.nav_status == NAV2_HEARTBEAT_LOST_STATUS
        assert result.error_message.startswith(
            f"env 1: {NAV2_HEARTBEAT_LOST_STATUS}: Nav2 reported the navigation goal failed, and "
            "39 s later Nav2's lifecycle manager received no heartbeat from controller_server"
        )
        assert "so the goal's result is not the robot's verdict" in result.error_message
        assert "aborts the goal under way" not in result.error_message


def _ns(sim_s: float) -> int:
    """Wall nanoseconds of a message received at *sim_s*, one sim second per wall second."""
    return int((940.0 + sim_s) * 1e9)


def _silence_record(
    *,
    cmd_gap: tuple[float, float] | None = None,
    map_gap: tuple[float, float] | None = None,
    other_tf_every: int = 1,
    command_mps: float = 0.4,
) -> StackTopicRecord:
    """A recorder's bag from sim 60 to 90 s, with gaps whose inside holds no message.

    Inside *map_gap* only every *other_tf_every*-th other ``/tf`` message arrives.
    """
    sims = [60.0 + i / 100 for i in range(3001)]

    def inside(gap: tuple[float, float] | None, t: float) -> bool:
        return gap is not None and gap[0] < t < gap[1]

    return StackTopicRecord(
        frames=StackFrames(
            global_frame="map", odom_frame="odom", transform_tolerance_s=1.0, broadcasts=True
        ),
        odom=[(_ns(t), t) for t in sims[::3]],
        scan=[(_ns(t), t) for t in sims[::10]],
        cmd_vel=[(_ns(t), command_mps, 0.0, 0.0) for t in sims[::5] if not inside(cmd_gap, t)],
        map_odom=[(_ns(t), t + 1.0) for t in sims[::20] if not inside(map_gap, t)],
        other_tf_s=[
            t for i, t in enumerate(sims[::2]) if not inside(map_gap, t) or i % other_tf_every == 0
        ],
    )


class TestJudgeDriveStackSilences:
    """A silent /cmd_vel makes the run after it an error, and a silent localizer only a FAIL."""

    @staticmethod
    def _snapshot(speed_before: float, speed_after: float = 2.5, **fields: object):
        speeds = [(round(60.0 + i / 30, 3), speed_before) for i in range(369)] + [
            (round(72.3 + i / 30, 3), speed_after) for i in range(30)
        ]
        return MetricsSnapshot(
            engine="isaac",
            speed_samples=speeds,
            max_speed_mps=max(speed_before, speed_after),
            start_stamp_s=60.0,
            stop_stamp_s=90.0,
            odom_coverage=coverage_from_stamps(t for t, _ in speeds),
            **{"collision_count": 0, **fields},
        )

    @staticmethod
    def _judge(
        seed: ScenarioSeed,
        work_dir: Path,
        record: StackTopicRecord,
        snapshot,
        status,
        recorder_unread: str | None = None,
    ):
        return TestJudgeDrive._judge(
            TestJudgeDriveActorContact._seed(seed),
            work_dir,
            DriveOutcome(
                nav_result={"status": status, "duration_s": 30.0},
                dispatch_sim_s=60.0,
                sim_duration_s=30.0,
                stack_topics=record,
                stack_topics_unread=recorder_unread,
            ),
            snapshot=snapshot,
        )

    def test_a_record_with_no_command_names_cmd_vel_in_the_result(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        record = _silence_record().model_copy(update={"cmd_vel": []})
        result = self._judge(sample_seed, tmp_path, record, self._snapshot(0.5, 0.5), "succeeded")

        assert result.status == "passed"
        assert result.stack_silences.unread == (
            "the recorder kept no /cmd_vel message between goal dispatch and the navigation's end"
        )

    def test_a_recorder_that_exited_is_named_in_place_of_the_topics(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        record = _silence_record().model_copy(update={"cmd_vel": []})
        exited = "the silence checks' recorder exited with exit code 1"
        result = self._judge(
            sample_seed, tmp_path, record, self._snapshot(0.5, 0.5), "succeeded", exited
        )

        assert result.status == "passed"
        assert result.stack_silences.unread == exited

    def test_a_command_silence_voids_a_pass(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(cmd_gap=(72.2, 73.0)),
            self._snapshot(0.5, 0.5),
            "succeeded",
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == CMD_VEL_SILENT_STATUS
        assert result.error_message.startswith(
            f"env 1: {CMD_VEL_SILENT_STATUS}: /cmd_vel carried no message for 0.80 s of sim time "
            "after a non-zero command (+0.40 m/s, +0.00 rad/s), from t=72.20 s, 12.2 s after goal "
            "dispatch"
        )
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["goal_reached"].status == GateStatus.SKIPPED
        assert result.stack_silences.cmd_vel_largest_s == pytest.approx(0.8)

    def test_a_gate_failed_before_a_command_silence_fails_the_run(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(cmd_gap=(72.2, 73.0)),
            self._snapshot(1.9),
            "succeeded",
        )

        assert result.status == "failed"
        assert result.error_message is None
        assert result.stall_after_failure == CMD_VEL_SILENT_STATUS
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["max_speed_mps"].status == GateStatus.FAILED

    def test_a_gap_after_a_zero_command_is_no_command_silence(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(cmd_gap=(72.2, 73.0), command_mps=0.0),
            self._snapshot(0.5, 0.5),
            "succeeded",
        )

        assert result.status == "passed"
        assert result.stack_silences.cmd_vel is None

    def test_a_localizer_silence_leaves_a_pass_with_its_line(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(map_gap=(72.1, 74.1)),
            self._snapshot(0.5, 0.5),
            "succeeded",
        )

        assert result.status == "passed"
        silence = result.stack_silences.map_odom
        assert silence is not None
        assert (silence.start_s, silence.end_s) == pytest.approx((72.0, 74.2))
        assert silence.describe_pass().startswith(
            "The map to odom transform was not stamped for 2.20 s of sim time from t=72.00 s"
        )
        assert silence.describe_pass().endswith("so the run still passes.")

    def test_a_gate_failed_after_a_localizer_silence_is_an_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(map_gap=(72.1, 74.1)),
            self._snapshot(0.5),
            "succeeded",
        )

        assert result.status == "error"
        assert result.error_kind == "infrastructure"
        assert result.nav_status == MAP_ODOM_SILENT_STATUS
        assert result.error_message.startswith(
            f"env 1: {MAP_ODOM_SILENT_STATUS}: the map to odom transform was not stamped for 2.20 s"
        )
        assert result.metrics.max_speed_mps == 0.5

    def test_a_gate_failed_before_a_localizer_silence_fails_the_run(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(map_gap=(72.1, 74.1)),
            self._snapshot(1.9),
            "succeeded",
        )

        assert result.status == "failed"
        assert result.error_message is None
        assert result.stall_after_failure == MAP_ODOM_SILENT_STATUS

    def test_a_localizer_gap_the_recorder_lost_is_no_silence(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(map_gap=(72.1, 74.1), other_tf_every=3),
            self._snapshot(0.5),
            "succeeded",
        )

        assert result.status == "failed"
        assert result.stack_silences.map_odom is None
        assert result.stack_silences.map_odom_largest_s == pytest.approx(2.2)
        assert result.stack_silences.map_odom_largest_other_tf_of_peak < 0.5

    def test_a_contact_at_rest_inside_a_held_stack_is_an_error(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        held = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(map_gap=(72.1, 74.1), command_mps=0.0),
            self._snapshot(0.0, 0.0, collision_count=1, collision_stamps=[73.0]),
            "succeeded",
        )
        live = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(command_mps=0.0),
            self._snapshot(0.0, 0.0, collision_count=1, collision_stamps=[73.0]),
            "succeeded",
        )

        assert (held.status, held.nav_status) == ("error", MAP_ODOM_SILENT_STATUS)
        assert live.status == "failed"
        verdicts = {v.gate_name: v for v in live.gate_evaluation.verdicts}
        assert verdicts["collisions"].status == GateStatus.FAILED

    def test_a_command_silence_before_a_lost_heartbeat_names_both(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        _write_heartbeat_nav2_log(tmp_path)
        result = self._judge(
            sample_seed,
            tmp_path,
            _silence_record(cmd_gap=(72.2, 73.0)),
            self._snapshot(0.5),
            "aborted",
        )

        assert result.nav_status == CMD_VEL_SILENT_STATUS
        assert result.error_message.endswith(
            f"Nav2 then logged a lost heartbeat: {_HEARTBEAT_LOST_LINE}"
        )


class TestJudgeDriveWorldClearanceAfterSilence:
    """A run judged again before a localizer silence keeps its world clearance reading."""

    def test_the_window_before_the_silence_is_measured(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        seed = TestJudgeDriveActorContact._seed(sample_seed)
        seed.gates.min_clearance_m = GateMinNumber(min=0.05)
        start = seed.actors_robot.start
        track = [(round(60.0 + i / 10, 3), start.x, start.y, start.yaw, 0.0) for i in range(301)]
        result = judge_drive(
            seed,
            DriveOutcome(
                nav_result={"status": "succeeded", "duration_s": 30.0},
                dispatch_sim_s=60.0,
                sim_duration_s=30.0,
                stack_topics=_silence_record(map_gap=(72.1, 74.1)),
            ),
            TestJudgeDriveStackSilences._snapshot(0.5, speed_track=track),
            work_dir=tmp_path,
            budget=SetupBudget(300),
            site_policy=None,
            make_result=_tail_result_builder(seed),
            label=f"{seed.id} env 1",
            error_prefix="env 1: ",
            robot_outline=BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline,
        )

        assert result.nav_status == MAP_ODOM_SILENT_STATUS
        assert result.metrics.clearance_skip_reason is None
        assert result.metrics.min_clearance_m is not None
        assert max(t for t, _ in result.metrics.clearance_samples) < 72.0
        verdicts = {v.gate_name: v for v in result.gate_evaluation.verdicts}
        assert verdicts["min_clearance_m"].status == GateStatus.PASSED


def _cpu_wait_read(busiest: int) -> CpuWaitRead:
    return CpuWaitRead(
        waited_seconds=busiest,
        busiest_window_seconds=busiest,
        longest_wait_s=0.93,
        process="component_conta",
    )


def _short_result(seed_id: str, busiest: int = 12) -> ScenarioResult:
    result = ScenarioResult(seed_id=seed_id, status="passed", engine="gazebo")
    _record_cpu_wait(result, _cpu_wait_read(busiest), alone=False)
    return result


def _young() -> StackSilenceRead:
    return StackSilenceRead(map_odom_largest_age_s=0.3, transform_tolerance_s=1.0)


def _verdict_result(
    status: str = "passed", nav_status: str = "succeeded", **fields
) -> ScenarioResult:
    gates = GateResults(
        verdicts=[],
        all_passed=status == "passed",
        evaluated=1,
        passed=int(status == "passed"),
        failed=int(status != "passed"),
        skipped=0,
        summary="1 gate",
    )
    return ScenarioResult(
        seed_id="wh_nav_bas_001",
        status=status,
        engine="gazebo",
        nav_status=nav_status,
        goal_reached=status == "passed",
        gate_evaluation=gates,
        **fields,
    )


class _ReaderThatRead:
    """Stands in for the run's reader and returns one fixed reading."""

    read: CpuWaitRead | None = None
    started = 0

    def start(self) -> None:
        type(self).started += 1

    def stop(self) -> CpuWaitRead | None:
        return self.read


@pytest.fixture
def _cpu_wait_reader(monkeypatch: pytest.MonkeyPatch) -> type[_ReaderThatRead]:
    reader = type("_Reader", (_ReaderThatRead,), {})
    monkeypatch.setattr("simsentry.runner.CpuWaitReader", reader)
    return reader


class TestRunShortOfCpu:
    """A Gazebo run whose own threads waited too long for a CPU ends without a verdict."""

    def test_a_short_run_ends_as_an_error_that_names_the_host(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        _cpu_wait_reader: type[_ReaderThatRead],
        tmp_path: Path,
    ) -> None:
        _cpu_wait_reader.read = _cpu_wait_read(12)

        with patch("simsentry.runner.save_replay_bundle") as m_save:
            result = run_scenario(
                sample_seed, work_dir=tmp_path / "work", replay_dir=tmp_path / "report"
            )

        assert (result.status, result.error_kind) == ("error", "infrastructure")
        assert result.nav_status == HOST_CPU_SHORT_STATUS
        assert result.error_message is not None
        assert result.error_message.startswith(
            "host_cpu_short: In 12 of 60 seconds, one of the run's lower-priority threads "
        )
        assert result.gate_evaluation is None
        assert not result.goal_reached
        assert result.cpu_wait == _cpu_wait_read(12)
        assert result.phases_completed[-1] == "cleanup"
        assert m_save.call_args.kwargs["result"] is result

    def test_a_read_under_the_line_keeps_the_verdict(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        _cpu_wait_reader: type[_ReaderThatRead],
    ) -> None:
        _cpu_wait_reader.read = _cpu_wait_read(7)

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.cpu_wait == _cpu_wait_read(7)
        assert _cpu_wait_reader.started == 1

    def test_the_read_ends_before_the_result_is_stamped_and_after_nav2_is_stopped(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        _cpu_wait_reader: type[_ReaderThatRead],
    ) -> None:
        order: list[str] = []
        _mock_all_adapters["kill_nav2"].side_effect = lambda *_a: order.append("kill_nav2")
        _cpu_wait_reader.stop = lambda self: order.append("stop")  # type: ignore[method-assign]

        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert order == ["kill_nav2", "stop"]

    def test_a_host_without_the_counter_records_nothing(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        _cpu_wait_reader: type[_ReaderThatRead],
    ) -> None:
        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "passed"
        assert result.cpu_wait is None

    def test_an_error_of_the_runs_own_ends_as_the_hosts_and_stays_in_the_text(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_bas_001",
            status="error",
            error_kind="infrastructure",
            nav_status="nav2_heartbeat_lost",
            error_message="nav2_heartbeat_lost: the controller server went down",
            stack_silences=_young(),
        )

        _record_cpu_wait(result, _cpu_wait_read(40), alone=True)

        assert result.nav_status == HOST_CPU_SHORT_STATUS
        assert result.error_message is not None
        assert result.error_message.endswith(
            "The run itself ended with this error: nav2_heartbeat_lost: the controller server "
            "went down"
        )

    def test_a_setup_timeout_becomes_the_error(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_bas_001",
            status="timeout",
            error_kind="setup_timeout",
            error_message="The budget ran out before the Nav2 launch.",
        )

        _record_cpu_wait(result, _cpu_wait_read(8), alone=True)

        assert (result.status, result.error_kind) == ("error", "infrastructure")
        ScenarioResult.model_validate(result.model_dump())

    def test_an_interrupted_run_keeps_its_result(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_bas_001",
            status="error",
            error_kind="interrupted",
            error_message="Interrupted by SIGTERM before the scenario finished, so there is no verdict.",
        )

        _record_cpu_wait(result, _cpu_wait_read(30), alone=True)

        assert result.error_kind == "interrupted"
        assert result.nav_status is None
        assert result.cpu_wait == _cpu_wait_read(30)

    @pytest.mark.parametrize(
        ("status", "nav_status", "fields"),
        [
            ("passed", "succeeded", {}),
            ("failed", "aborted", {}),
            ("timeout", "timeout", {"nav_timeout_reason": "sim_budget_spent"}),
        ],
    )
    def test_a_run_alone_whose_transform_stayed_young_keeps_its_verdict(
        self, status: str, nav_status: str, fields: dict, caplog: pytest.LogCaptureFixture
    ) -> None:
        result = _verdict_result(status, nav_status, stack_silences=_young(), **fields)
        before = result.model_copy(deep=True)
        caplog.clear()

        with caplog.at_level(logging.WARNING, logger="simsentry.runner"):
            _record_cpu_wait(result, _cpu_wait_read(12), alone=True)

        assert result == before.model_copy(update={"cpu_wait": _cpu_wait_read(12)})
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
            (
                "WARNING",
                "[wh_nav_bas_001] In 12 of 60 seconds, one of the run's lower-priority threads "
                "(process component_conta) waited 0.5 s or more for a CPU. The threshold for CPU "
                "starvation is 8 such seconds. In the drive the localizer's map to odom transform "
                "was up to 0.30 s old, and AMCL's transform_tolerance is 1 s. No other run of the "
                "suite was running at the same time, and the transform's age stayed under that "
                "tolerance for the whole drive, so the run keeps its verdict.",
            )
        ]

    @pytest.mark.parametrize(
        ("status", "nav_status", "fields", "named"),
        [
            (
                "timeout",
                "timeout",
                {"nav_timeout_reason": "sim_clock_stalled"},
                "The run itself timed out: the simulator clock stopped advancing, so the drive "
                "could not finish.",
            ),
            (
                "timeout",
                "timeout",
                {"nav_timeout_reason": "wall_backstop"},
                "The run itself timed out: the drive's wall-clock limit ran out before its "
                "sim-time budget did.",
            ),
            (
                "failed",
                "aborted",
                {"stall_after_failure": NAV2_HEARTBEAT_LOST_STATUS},
                "The run itself failed a gate, and in the same drive Nav2 lost a heartbeat "
                "(nav2_heartbeat_lost).",
            ),
            (
                "failed",
                "aborted",
                {"stall_after_failure": NAV2_SERVER_TIMEOUT_STATUS},
                "The run itself failed a gate, and in the same drive a Nav2 server missed its "
                "acknowledgment window (nav2_server_timeout).",
            ),
            (
                "failed",
                "timeout",
                {"nav_timeout_reason": "wall_backstop"},
                "The run itself timed out: the drive's wall-clock limit ran out before its "
                "sim-time budget did.",
            ),
            (
                "failed",
                "timeout",
                {"stall_after_failure": CMD_VEL_SILENT_STATUS},
                "The run itself failed a gate, and in the same drive Nav2's /cmd_vel fell silent "
                "(nav2_cmd_vel_silent).",
            ),
        ],
    )
    def test_a_run_alone_ends_as_the_error_when_the_host_can_have_ended_its_drive(
        self, status: str, nav_status: str, fields: dict, named: str
    ) -> None:
        result = _verdict_result(status, nav_status, stack_silences=_young(), **fields)

        _record_cpu_wait(result, _cpu_wait_read(12), alone=True)

        assert (result.status, result.error_kind) == ("error", "infrastructure")
        assert (result.nav_status, result.nav_timeout_reason) == (HOST_CPU_SHORT_STATUS, None)
        assert result.error_message is not None
        assert (
            "so it has no verdict. " + named + " Run it on a host with more free CPU."
        ) in result.error_message

    def test_a_run_beside_others_ends_as_the_error_whatever_its_age(self) -> None:
        result = _verdict_result(stack_silences=_young())

        _record_cpu_wait(result, _cpu_wait_read(12), alone=False)

        assert (result.status, result.nav_status) == ("error", HOST_CPU_SHORT_STATUS)
        assert result.error_message is not None
        assert (
            "The threshold for CPU starvation is 8 such seconds. In the drive the localizer's map to "
            "odom transform was up to 0.30 s old, and AMCL's transform_tolerance is 1 s. The result of such a run may not "
            "reflect what the robot does, so it has no verdict. Run it on a host with more free "
            "CPU."
        ) in result.error_message

    @pytest.mark.parametrize(
        ("silences", "named"),
        [
            (
                StackSilenceRead(map_odom_largest_age_s=1.0, transform_tolerance_s=1.0),
                "was up to 1.00 s old, and AMCL's transform_tolerance is 1 s.",
            ),
            (
                StackSilenceRead(
                    map_odom_largest_age_s=0.3,
                    transform_tolerance_s=1.0,
                    unread="the silence checks' recorder exited before the run stopped it",
                ),
                "is 1 s. The silence checks' recorder exited before the run stopped it.",
            ),
            (StackSilenceRead(), "No age of the localizer's map to odom transform was read"),
            (None, "No age of the localizer's map to odom transform was read"),
        ],
    )
    def test_a_run_alone_ends_as_the_error_unless_its_record_shows_the_transform_young(
        self, silences: StackSilenceRead | None, named: str
    ) -> None:
        result = _verdict_result(stack_silences=silences)

        _record_cpu_wait(result, _cpu_wait_read(12), alone=True)

        assert (result.status, result.error_kind) == ("error", "infrastructure")
        assert (result.nav_status, result.gate_evaluation) == (HOST_CPU_SHORT_STATUS, None)
        assert result.error_message is not None
        assert named in result.error_message

    @pytest.mark.parametrize(("kwargs", "alone"), [({}, False), ({"alone": True}, True)])
    def test_the_run_hands_on_whether_it_runs_alone(
        self,
        sample_seed: ScenarioSeed,
        _mock_all_adapters: dict,
        _cpu_wait_reader: type[_ReaderThatRead],
        kwargs: dict,
        alone: bool,
    ) -> None:
        _cpu_wait_reader.read = _cpu_wait_read(12)

        with patch("simsentry.runner._record_cpu_wait") as record:
            run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"), **kwargs)

        assert record.call_args.kwargs["alone"] == alone
        assert set(record.call_args.kwargs) == {"alone", "dispatch_read", "drive_end_read"}

    def test_an_isaac_run_reads_no_waits(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader = MagicMock()
        monkeypatch.setattr("simsentry.runner.CpuWaitReader", reader)

        run_scenario(
            sample_seed,
            engine="isaac",
            work_dir=tmp_path,
            adapter_factory=MagicMock(side_effect=RuntimeError("no engine")),
        )

        reader.assert_not_called()


_GAP_REASON = (
    "the contact recording contains no message from base_link between sim 36.55 and 36.65 s"
)


def _gap_result(*, other_gate_skipped: bool = False) -> ScenarioResult:
    """Return a run whose collision gate skipped on a gap in a contact sensor's messages and whose other gates passed."""
    verdicts = [
        GateVerdict(
            gate_name="collisions",
            status=GateStatus.SKIPPED,
            message=f"SKIP: {_GAP_REASON}, collision gate inconclusive",
        ),
        GateVerdict(gate_name="goal_reached", status=GateStatus.PASSED, message="PASS"),
    ]
    if other_gate_skipped:
        verdicts.append(
            GateVerdict(
                gate_name="max_speed_mps",
                status=GateStatus.SKIPPED,
                message="SKIP: the /odom subscriber exited, speed gate inconclusive",
            )
        )
    return ScenarioResult(
        seed_id="wh_nav_adv_010",
        status="error",
        engine="gazebo",
        error_kind="gates_inconclusive",
        nav_status="succeeded",
        error_message=f"gates_inconclusive: collisions ({_GAP_REASON})",
        gate_evaluation=GateResults(
            verdicts=verdicts, evaluated=2, passed=1, skipped=1, inconclusive=1, summary="2 gates"
        ),
        metrics=MetricsSnapshot(
            contact_source_error=_GAP_REASON,
            contact_sensor_gap=ContactGap(
                bumper="base_link",
                from_stamp_s=36.547,
                to_stamp_s=36.652,
                steps=105,
                kept_steps=100,
            ),
        ),
    )


def _drive_reads(
    all_waiting_s: float | None = 4.24, throttled: int | None = 0
) -> tuple[HostRead, HostRead]:
    """Return the host reads around a 40 s drive in which every task waited *all_waiting_s*."""

    def read(wall_s: float, waited_usec: int | None, throttle_count: int | None) -> HostRead:
        pressure = "some avg10=1.00 avg60=0.50 avg300=0.10 total=900000"
        if waited_usec is not None:
            pressure += f"\nfull avg10=0.50 avg60=0.20 avg300=0.05 total={waited_usec}"
        return HostRead(
            wall_s=wall_s,
            pressure={},
            vmstat=None,
            cgroup_cpu_stat=None if throttle_count is None else {"nr_throttled": throttle_count},
            cgroup_cpu_max=None,
            cgroup_cpu_pressure=pressure,
            nav2_threads=None,
        )

    waited = None if all_waiting_s is None else 5_000_000 + round(all_waiting_s * 1e6)
    start = None if all_waiting_s is None else 5_000_000
    return read(1000.0, start, 3), read(
        1040.0, waited, None if throttled is None else 3 + throttled
    )


class TestContactGapShortOfCpu:
    """A gap in a contact sensor's messages in a drive whose container waited for its CPUs ends the run as short of CPU."""

    @staticmethod
    def _record(result: ScenarioResult, reads: tuple[HostRead, HostRead], busiest: int = 0) -> None:
        _record_cpu_wait(
            result,
            _cpu_wait_read(busiest),
            alone=True,
            dispatch_read=reads[0],
            drive_end_read=reads[1],
        )

    def test_the_gap_under_a_waiting_container_ends_as_the_hosts(self) -> None:
        result = _gap_result()

        self._record(result, _drive_reads())

        assert (result.status, result.error_kind) == ("error", "infrastructure")
        assert result.nav_status == HOST_CPU_SHORT_STATUS
        assert result.gate_evaluation is None
        assert result.cpu_wait is not None
        assert result.cpu_wait.contact_gap == ContactGapWait(
            bumper="base_link",
            from_stamp_s=36.547,
            to_stamp_s=36.652,
            steps=105,
            kept_steps=100,
            all_waiting_share=0.106,
        )
        assert result.error_message is not None
        assert result.error_message.startswith(
            "host_cpu_short: 105 physics steps passed between two contact messages from base_link"
        )
        assert result.error_message.endswith(
            f"The run itself ended with this error: gates_inconclusive: collisions ({_GAP_REASON})"
        )

    def test_a_container_that_waited_under_the_line_keeps_the_runs_own_error(self) -> None:
        result = _gap_result()

        self._record(result, _drive_reads(all_waiting_s=1.1))

        assert (result.error_kind, result.nav_status) == ("gates_inconclusive", "succeeded")
        assert result.error_message == f"gates_inconclusive: collisions ({_GAP_REASON})"
        assert result.cpu_wait is not None and result.cpu_wait.contact_gap is None

    def test_a_throttled_container_keeps_the_runs_own_error(self) -> None:
        result = _gap_result()

        self._record(result, _drive_reads(throttled=2))

        assert (result.error_kind, result.nav_status) == ("gates_inconclusive", "succeeded")
        assert result.error_message == f"gates_inconclusive: collisions ({_GAP_REASON})"

    @pytest.mark.parametrize(
        "reads", [_drive_reads(all_waiting_s=None), _drive_reads(throttled=None)]
    )
    def test_a_host_with_no_reading_keeps_the_runs_own_error_and_says_so(
        self, reads: tuple[HostRead, HostRead]
    ) -> None:
        result = _gap_result()

        self._record(result, reads)

        assert (result.error_kind, result.nav_status) == ("gates_inconclusive", "succeeded")
        assert result.error_message == (
            f"gates_inconclusive: collisions ({_GAP_REASON}) This host does not report how "
            "long the run's container waited for a CPU (no full line in the cgroup's "
            "cpu.pressure, or no nr_throttled count in its cpu.stat), so the run cannot be "
            "classified as CPU-starved."
        )

    def test_a_run_with_no_host_reads_keeps_its_own_error_and_says_so(self) -> None:
        result = _gap_result()

        _record_cpu_wait(result, _cpu_wait_read(0), alone=True)

        assert result.error_kind == "gates_inconclusive"
        assert result.error_message is not None
        assert result.error_message.endswith("so the run cannot be classified as CPU-starved.")

    def test_a_second_gate_without_a_verdict_keeps_the_runs_own_error(self) -> None:
        result = _gap_result(other_gate_skipped=True)

        self._record(result, _drive_reads())

        assert (result.error_kind, result.nav_status) == ("gates_inconclusive", "succeeded")
        assert result.error_message == f"gates_inconclusive: collisions ({_GAP_REASON})"

    def test_a_gate_the_robot_failed_stands_beside_the_gap(self) -> None:
        result = _gap_result()
        result.status, result.error_kind, result.error_message = "failed", None, None

        self._record(result, _drive_reads())

        assert (result.status, result.nav_status) == ("failed", "succeeded")
        assert result.gate_evaluation is not None

    def test_a_skip_that_is_no_sensor_gap_keeps_the_runs_own_error(self) -> None:
        result = _gap_result()
        assert result.metrics is not None
        result.metrics.contact_sensor_gap = None

        self._record(result, _drive_reads())

        assert (result.error_kind, result.nav_status) == ("gates_inconclusive", "succeeded")
        assert result.error_message == f"gates_inconclusive: collisions ({_GAP_REASON})"

    def test_a_run_over_the_count_ends_on_the_count(self) -> None:
        result = _gap_result()

        self._record(result, _drive_reads(), busiest=12)

        assert result.nav_status == HOST_CPU_SHORT_STATUS
        assert result.cpu_wait is not None and result.cpu_wait.contact_gap is None
        assert result.error_message is not None
        assert result.error_message.startswith(
            "host_cpu_short: In 12 of 60 seconds, one of the run's lower-priority threads"
        )

    def test_the_run_runs_once_more_and_its_record_holds_the_gap(self) -> None:
        suite = SuiteCpuWait(counter_live=True)
        review = _short_run_review(suite, [("wh_nav_adv_010", None)], None)
        assert review is not None
        result = _gap_result()
        self._record(result, _drive_reads())

        assert review.after_run(0, result, 1) == RUN_LAST
        assert review.runs_last(0)
        assert [short.contact_gap for short in suite.retried_runs] == [result.cpu_wait.contact_gap]
        assert suite.retried_runs[0].waited_seconds == 0


class TestShortRunReview:
    """A run short of CPU runs again: at once with fewer workers, or once more after the other runs."""

    @staticmethod
    def _suite(workers: int | None = 4, live: bool = True) -> SuiteCpuWait:
        return SuiteCpuWait(counter_live=live, workers_started=workers, workers_ended=workers)

    def test_a_suite_that_reads_no_waits_reviews_nothing(self) -> None:
        tasks = [("wh_nav_bas_001", None)]

        assert _short_run_review(None, tasks, None) is None
        assert _short_run_review(self._suite(live=False), tasks, None) is None

    def test_a_short_run_beside_others_runs_again_with_one_worker_fewer(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        suite = self._suite()
        queued: list[tuple[int, ScenarioResult, ShortRun]] = []
        review = _short_run_review(
            suite,
            [("wh_nav_bas_001", None), ("wh_nav_bas_002", None)],
            lambda idx, value, short: queued.append((idx, value, short)),
        )
        assert review is not None
        short = _short_result("wh_nav_bas_002")
        caplog.clear()

        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            workers = review.after_run(1, short, 4)

        record = ShortRun(
            seed_id="wh_nav_bas_002", waited_seconds=12, max_concurrent_runs=4, workers=3
        )
        assert workers == 3
        assert suite.workers_ended == 3
        assert suite.retried_runs == [record]
        assert queued == [(1, short, record)]
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
            (
                "WARNING",
                "wh_nav_bas_002 was CPU-starved while 3 other runs were running (12 of 60 seconds "
                "in which a lower-priority thread waited 0.5 s or more for a CPU). It is retried, "
                "and the suite continues with 3 workers.",
            )
        ]

    def test_a_run_that_started_before_the_count_was_lowered_does_not_lower_it_again(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        suite = self._suite()
        review = _short_run_review(suite, [("wh_nav_bas_001", None)] * 3, None)
        assert review is not None

        short = _short_result("wh_nav_bas_001")
        caplog.clear()

        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            counts = [review.after_run(idx, short, 4) for idx in range(3)]

        assert counts == [3, 3, 3]
        assert suite.workers_ended == 3
        assert len(suite.retried_runs) == 3
        assert len(suite.runs_that_lowered()) == 1
        assert [r.levelname for r in caplog.records] == ["WARNING", "INFO", "INFO"]

    def test_each_round_lowers_by_one_down_to_one_worker(self) -> None:
        suite = self._suite()
        review = _short_run_review(suite, [("wh_nav_bas_001", None)], None)
        assert review is not None

        counts = [
            review.after_run(0, _short_result("wh_nav_bas_001"), beside) for beside in (4, 3, 2)
        ]

        assert counts == [3, 2, 1]
        assert suite.workers_ended == 1

    def test_a_run_that_ran_short_alone_waits_and_runs_once_more(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        suite = self._suite(workers=None)
        waiting: list[tuple[int, ScenarioResult, ShortRun]] = []
        review = _short_run_review(
            suite,
            [("wh_nav_bas_001", None)],
            lambda idx, value, short: waiting.append((idx, value, short)),
        )
        assert review is not None
        short = _short_result("wh_nav_bas_001")
        caplog.clear()

        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            held = review.after_run(0, short, 1)

        record = ShortRun(
            seed_id="wh_nav_bas_001", waited_seconds=12, max_concurrent_runs=1, workers=1
        )
        assert held == RUN_LAST
        assert suite.retried_runs == []
        assert waiting == [(0, short, record)]
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
            (
                "WARNING",
                "wh_nav_bas_001 was CPU-starved while no other run of the suite was running (12 of "
                "60 seconds in which a lower-priority thread waited 0.5 s or more for a CPU). It "
                "is retried after the suite's other runs.",
            )
        ]

        assert review.runs_last(0) is True
        assert suite.retried_runs == [record]
        assert suite.runs_that_lowered() == []
        assert suite.workers_ended is None

    def test_a_second_run_that_is_not_short_keeps_the_others_waiting_for_theirs(self) -> None:
        suite = self._suite(workers=1)
        review = _short_run_review(
            suite, [("wh_nav_bas_001", None), ("wh_nav_bas_002", None)], None
        )
        assert review is not None
        for idx, seed_id in enumerate(("wh_nav_bas_001", "wh_nav_bas_002")):
            assert review.after_run(idx, _short_result(seed_id), 1) == RUN_LAST
        passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", engine="gazebo")

        assert review.runs_last(0) is True
        assert review.after_run(0, passed, 1) is None
        assert review.runs_last(1) is True

        assert suite.retry_cpu_starved is False
        assert [short.seed_id for short in suite.retried_runs] == [
            "wh_nav_bas_001",
            "wh_nav_bas_002",
        ]

    def test_after_a_short_second_run_no_further_run_runs_a_second_time(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        suite = self._suite(workers=1)
        seeds = ("wh_nav_bas_001", "wh_nav_bas_002", "wh_nav_bas_003")
        review = _short_run_review(suite, [(seed_id, None) for seed_id in seeds], None)
        assert review is not None
        for idx, seed_id in enumerate(seeds[:2]):
            assert review.after_run(idx, _short_result(seed_id), 1) == RUN_LAST
        assert review.runs_last(0) is True
        second = _short_result("wh_nav_bas_001")
        caplog.clear()

        with caplog.at_level(logging.INFO, logger="simsentry.runner"):
            again = review.after_run(0, second, 1)

        assert again is None
        assert suite.retry_cpu_starved is True
        assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
            (
                "WARNING",
                "A retried run that ran alone was CPU-starved again and has no verdict. The suite "
                "retries no further runs.",
            )
        ]
        assert review.runs_last(1) is False
        assert review.after_run(2, _short_result("wh_nav_bas_003"), 1) is None
        assert [short.seed_id for short in suite.retried_runs] == ["wh_nav_bas_001"]

    def test_a_run_short_beside_others_and_then_alone_still_runs_once_more(self) -> None:
        suite = self._suite(workers=2)
        review = _short_run_review(suite, [("wh_nav_bas_001", None)], None)
        assert review is not None

        assert review.after_run(0, _short_result("wh_nav_bas_001"), 2) == 1
        assert review.after_run(0, _short_result("wh_nav_bas_001"), 1) == RUN_LAST
        assert review.runs_last(0) is True

        assert [short.max_concurrent_runs for short in suite.retried_runs] == [2, 1]
        assert len(suite.runs_that_lowered()) == 1

    def test_other_results_are_recorded_as_they_are(self) -> None:
        suite = self._suite()
        review = _short_run_review(suite, [("wh_nav_bas_001", None)], None)
        assert review is not None
        passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", engine="gazebo")
        passed.cpu_wait = _cpu_wait_read(7)

        assert review.after_run(0, passed, 4) is None
        assert review.after_run(0, passed, 1) is None
        assert review.after_run(0, WorkerLostError("gone"), 4) is None
        assert suite.retried_runs == []

    def test_a_task_released_to_run_once_more_is_marked_to_run_alone(self) -> None:
        suite = self._suite(workers=1)
        review = _short_run_review(
            suite, [("wh_nav_bas_001", None), ("wh_nav_bas_002", None)], None
        )
        assert review is not None
        payloads: list[dict] = [{}, {}]
        runs_last = _released_alone(review, payloads)
        for idx, seed_id in enumerate(("wh_nav_bas_001", "wh_nav_bas_002")):
            assert review.after_run(idx, _short_result(seed_id), 1) == RUN_LAST

        assert runs_last(0) is True
        assert payloads == [{"alone": True}, {}]
        assert review.after_run(0, _short_result("wh_nav_bas_001"), 1) is None
        assert runs_last(1) is False
        assert payloads == [{"alone": True}, {}]

    def test_a_rep_is_named_with_its_number(self) -> None:
        suite = self._suite(workers=2)
        review = _short_run_review(suite, [("wh_nav_bas_001", 0), ("wh_nav_bas_001", 1)], None)
        assert review is not None

        review.after_run(1, _short_result("wh_nav_bas_001"), 2)

        assert suite.retried_runs[0].rep == 1


class TestRunSuiteCpuWait:
    """A Gazebo suite records what it read of its runs' waits for a CPU."""

    @staticmethod
    def _pool_with_one_short_run(captured: dict):
        def _fake(payloads, worker_fn, *, on_result, review, runs_last, **kwargs):
            captured["again"] = review(0, _short_result(payloads[0]["seed"].id), 2)
            captured["alone"] = review(1, _short_result(payloads[1]["seed"].id, 9), 1)
            captured["marked_before"] = [payload.get("alone", False) for payload in payloads]
            captured["once_more"] = runs_last(1)
            captured["marked_after"] = [payload.get("alone", False) for payload in payloads]
            for idx, payload in enumerate(payloads):
                on_result(
                    idx,
                    ScenarioResult(seed_id=payload["seed"].id, status="passed", engine="gazebo"),
                )
            return []

        return _fake

    def test_a_pool_records_its_worker_count(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        records: list[SuiteCpuWait] = []

        with patch(
            "simsentry.runner.run_pool", side_effect=TestRunSuiteRosDomain._capturing_pool({})
        ):
            run_suite(
                [sample_seed] * 3,
                parallel=2,
                engine="gazebo",
                replay_dir=tmp_path,
                on_cpu_wait=records.append,
            )

        quiet = SuiteCpuWait(counter_live=True, workers_started=2, workers_ended=2)
        assert records == [quiet]
        assert load_suite_cpu_wait(tmp_path / "replays") == quiet

    def test_a_cpu_starved_run_is_reported_until_it_is_retried(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        captured: dict = {}
        reruns: list[tuple[int, ScenarioResult]] = []
        records: list[SuiteCpuWait] = []
        other = sample_seed.model_copy(update={"id": "wh_nav_bas_902"})

        with patch(
            "simsentry.runner.run_pool", side_effect=self._pool_with_one_short_run(captured)
        ):
            results = run_suite(
                [sample_seed, other],
                parallel=2,
                engine="gazebo",
                replay_dir=tmp_path,
                on_cpu_wait=records.append,
                on_rerun=lambda idx, result: reruns.append((idx, result)),
            )

        assert (captured["again"], captured["alone"], captured["once_more"]) == (1, RUN_LAST, True)
        assert captured["marked_before"] == [False, False]
        assert captured["marked_after"] == [False, True]
        assert [r.status for r in results] == ["passed", "passed"]
        assert [idx for idx, _ in reruns] == [0, 1]
        for _, queued in reruns:
            assert (queued.status, queued.nav_status) == ("error", HOST_CPU_SHORT_STATUS)
            assert queued.error_message is not None
            assert (
                "No age of the localizer's map to odom transform was read" in queued.error_message
            )
        assert reruns[0][1].error_message.endswith(
            "so it has no verdict. It is retried, and the suite continues with 1 worker."
        )
        assert reruns[1][1].error_message.endswith(
            "so it has no verdict. It is retried after the suite's other runs."
        )
        record = load_suite_cpu_wait(tmp_path / "replays")
        assert record is not None
        assert (record.workers_started, record.workers_ended) == (2, 1)
        assert record.retried_runs == [
            ShortRun(seed_id=sample_seed.id, waited_seconds=12, max_concurrent_runs=2, workers=1),
            ShortRun(seed_id=other.id, waited_seconds=9, max_concurrent_runs=1, workers=1),
        ]

    def test_reps_are_reviewed_by_rep(self, sample_seed: ScenarioSeed, tmp_path: Path) -> None:
        captured: dict = {}

        def _fake(payloads, worker_fn, *, on_result, review, **kwargs):
            captured["again"] = review(1, _short_result(sample_seed.id), 2)
            for idx in range(len(payloads)):
                on_result(
                    idx, ScenarioResult(seed_id=sample_seed.id, status="passed", engine="gazebo")
                )
            return []

        with patch("simsentry.runner.run_pool", side_effect=_fake):
            run_suite([sample_seed], parallel=2, reps=2, engine="gazebo", replay_dir=tmp_path)

        record = load_suite_cpu_wait(tmp_path / "replays")
        assert record is not None
        assert captured["again"] == 1
        assert record.retried_runs == [
            ShortRun(
                seed_id=sample_seed.id, rep=1, waited_seconds=12, max_concurrent_runs=2, workers=1
            )
        ]

    def test_reps_at_one_worker_are_reviewed_too(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        captured: dict = {}

        with patch(
            "simsentry.runner.run_pool",
            side_effect=TestRunSuiteRosDomain._capturing_pool(captured),
        ):
            run_suite([sample_seed], reps=2, engine="gazebo", replay_dir=tmp_path)

        assert captured["review"] is not None
        assert captured["runs_last"] is not None

    @staticmethod
    def _seeds(sample_seed: ScenarioSeed, count: int) -> list[ScenarioSeed]:
        return [
            sample_seed.model_copy(update={"id": f"wh_nav_bas_90{number}"})
            for number in range(1, count + 1)
        ]

    @staticmethod
    def _passed(seed: ScenarioSeed) -> ScenarioResult:
        return ScenarioResult(seed_id=seed.id, status="passed", engine="gazebo")

    def test_one_at_a_time_a_short_run_runs_once_more_after_the_others(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        first, second, third = seeds = self._seeds(sample_seed, 3)
        short = _short_result(first.id)
        runs = [short, self._passed(second), self._passed(third), self._passed(first)]
        events: list[tuple[str, int, str]] = []

        with patch("simsentry.runner.run_scenario", side_effect=runs) as run:
            results = run_suite(
                seeds,
                engine="gazebo",
                replay_dir=tmp_path,
                on_result=lambda idx, result: events.append(("result", idx, result.status)),
                on_rerun=lambda idx, result: events.append(("waits", idx, result.error_message)),
            )

        assert [call.args[0].id for call in run.call_args_list] == [
            first.id,
            second.id,
            third.id,
            first.id,
        ]
        assert [call.kwargs["alone"] for call in run.call_args_list] == [True] * 4
        assert [r.status for r in results] == ["passed", "passed", "passed"]
        assert [(kind, idx) for kind, idx, _ in events] == [
            ("waits", 0),
            ("result", 1),
            ("result", 2),
            ("result", 0),
        ]
        assert events[0][2].endswith("It is retried after the suite's other runs.")
        assert events[3][2] == "passed"
        assert load_suite_cpu_wait(tmp_path / "replays") == SuiteCpuWait(
            counter_live=True,
            retried_runs=[
                ShortRun(seed_id=first.id, waited_seconds=12, max_concurrent_runs=1, workers=1)
            ],
        )

    def test_one_at_a_time_a_cpu_starved_run_that_keeps_its_verdict_is_not_retried(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        first, second = seeds = self._seeds(sample_seed, 2)
        kept = _verdict_result(stack_silences=_young()).model_copy(update={"seed_id": first.id})
        _record_cpu_wait(kept, _cpu_wait_read(12), alone=True)

        with patch(
            "simsentry.runner.run_scenario", side_effect=[kept, self._passed(second)]
        ) as run:
            results = run_suite(seeds, engine="gazebo", replay_dir=tmp_path)

        assert run.call_count == 2
        assert results[0] is kept
        assert load_suite_cpu_wait(tmp_path / "replays") == SuiteCpuWait(counter_live=True)

    def test_one_at_a_time_a_short_second_run_ends_the_second_runs(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        seeds = self._seeds(sample_seed, 3)
        firsts = [_short_result(seed.id, 10 + idx) for idx, seed in enumerate(seeds)]
        second = _short_result(seeds[0].id, 40)
        reported: list[tuple[int, ScenarioResult]] = []

        with patch("simsentry.runner.run_scenario", side_effect=[*firsts, second]) as run:
            results = run_suite(
                seeds,
                engine="gazebo",
                replay_dir=tmp_path,
                on_result=lambda idx, result: reported.append((idx, result)),
            )

        assert run.call_count == 4
        assert results == [second, firsts[1], firsts[2]]
        assert reported == [(0, second), (1, firsts[1]), (2, firsts[2])]
        assert results[1].error_message is not None
        assert results[1].error_message.endswith("Run it on a host with more free CPU.")
        record = load_suite_cpu_wait(tmp_path / "replays")
        assert record is not None
        assert record.retry_cpu_starved is True
        assert [short.seed_id for short in record.retried_runs] == [seeds[0].id]

    def test_a_suite_of_one_scenario_runs_its_short_run_once_more(
        self, sample_seed: ScenarioSeed, tmp_path: Path
    ) -> None:
        records: list[SuiteCpuWait] = []
        short = _short_result(sample_seed.id)
        passed = self._passed(sample_seed)

        with patch("simsentry.runner.run_scenario", side_effect=[short, passed]):
            results = run_suite(
                [sample_seed], engine="gazebo", replay_dir=tmp_path, on_cpu_wait=records.append
            )

        assert results == [passed]
        assert records[0].retried_runs == [
            ShortRun(seed_id=sample_seed.id, waited_seconds=12, max_concurrent_runs=1, workers=1)
        ]

    def test_one_at_a_time_without_the_counter_runs_nothing_again(
        self, sample_seed: ScenarioSeed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.runner.wait_counter_live", lambda: False)
        short = _short_result(sample_seed.id)

        with patch("simsentry.runner.run_scenario", return_value=short) as run:
            results = run_suite([sample_seed], engine="gazebo", replay_dir=tmp_path)

        assert run.call_count == 1
        assert results == [short]

    def test_a_host_without_the_counter_is_named_once(
        self,
        sample_seed: ScenarioSeed,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr("simsentry.runner.wait_counter_live", lambda: False)
        captured: dict = {}

        with (
            caplog.at_level(logging.WARNING, logger="simsentry.runner"),
            patch(
                "simsentry.runner.run_pool",
                side_effect=TestRunSuiteRosDomain._capturing_pool(captured),
            ),
        ):
            run_suite([sample_seed] * 3, parallel=2, engine="gazebo", replay_dir=tmp_path)

        assert captured["review"] is None
        assert caplog.text.count("This host does not report how long a thread waits") == 1
        assert load_suite_cpu_wait(tmp_path / "replays") == SuiteCpuWait(
            counter_live=False, workers_started=2, workers_ended=2
        )

    def test_isaac_records_nothing(self, sample_seed: ScenarioSeed, tmp_path: Path) -> None:
        records: list[SuiteCpuWait] = []

        with patch(
            "simsentry.runner._get_isaac_suite_runner", return_value=MagicMock(return_value=[])
        ):
            run_suite(
                [sample_seed], engine="isaac", replay_dir=tmp_path, on_cpu_wait=records.append
            )

        assert records == []
        assert load_suite_cpu_wait(tmp_path / "replays") is None


class TestHostCountersInEveryBundle:
    """Every run writes the host counters before Nav2 is stopped, whatever phase it ended in."""

    def test_a_run_that_ends_in_setup_writes_the_cleanup_read(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        order: list[str] = []
        cleanup_read = MagicMock(name="cleanup_read")
        _mock_all_adapters["read_host"].return_value = cleanup_read
        _mock_all_adapters["write_host_counters"].side_effect = lambda *_a: order.append("write")
        _mock_all_adapters["kill_nav2"].side_effect = lambda *_a: order.append("kill_nav2")
        _mock_all_adapters["mock_collector"].start.side_effect = RuntimeError("no thread")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        _mock_all_adapters["read_host"].assert_called_once_with(8888)
        _mock_all_adapters["write_host_counters"].assert_called_once_with(
            Path("/tmp/ss_test"),
            {"dispatch": None, "drive_end": None, "cleanup": cleanup_read},
        )
        assert order == ["write", "kill_nav2"]

    def test_a_driven_run_writes_all_three_reads(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        reads = [MagicMock(name=when) for when in ("dispatch", "drive_end", "cleanup")]
        _mock_all_adapters["read_host"].side_effect = reads

        run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert [c.args for c in _mock_all_adapters["read_host"].call_args_list] == [(8888,)] * 3
        assert [c.args for c in _mock_all_adapters["write_host_counters"].call_args_list] == [
            (Path("/tmp/ss_test"), {"dispatch": reads[0], "drive_end": None, "cleanup": None}),
            (Path("/tmp/ss_test"), {"dispatch": reads[0], "drive_end": reads[1], "cleanup": None}),
            (
                Path("/tmp/ss_test"),
                {"dispatch": reads[0], "drive_end": reads[1], "cleanup": reads[2]},
            ),
        ]

    def test_a_goal_that_raises_keeps_the_dispatch_read(
        self, sample_seed: ScenarioSeed, _mock_all_adapters: dict
    ) -> None:
        reads = [MagicMock(name=when) for when in ("dispatch", "cleanup")]
        _mock_all_adapters["read_host"].side_effect = reads
        _mock_all_adapters["send_nav_goal"].side_effect = RuntimeError("client died")

        result = run_scenario(sample_seed, work_dir=Path("/tmp/ss_test"))

        assert result.status == "error"
        assert _mock_all_adapters["write_host_counters"].call_args.args == (
            Path("/tmp/ss_test"),
            {"dispatch": reads[0], "drive_end": None, "cleanup": reads[1]},
        )
