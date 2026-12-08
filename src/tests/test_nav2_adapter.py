# SPDX-License-Identifier: MIT
"""Tests for the Nav2 adapter module.

Every test runs without a ROS 2 installation: subprocess calls are
mocked so that the suite can execute in plain CI environments.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
import signal
import os
import subprocess
import sys
import tempfile
import types
from unittest.mock import MagicMock, patch
from pathlib import Path

import pytest
import yaml

import simsentry
from simsentry.adapters.clock import SecondClockError
from simsentry.adapters.nav2 import (
    BT_SERVER_TIMEOUT_MIN_MS,
    COSTMAP_FILTER_LOG_NAMES,
    KEEPOUT_FILTER_INFO_TOPIC,
    KEEPOUT_MASK_TOPIC,
    SPEED_FILTER_INFO_TOPIC,
    SPEED_LIMIT_TOPIC,
    SPEED_MASK_TOPIC,
    CostmapFilterActivationTimeoutError,
    CostmapFilterKind,
    CostmapFilterServerExitedError,
    LocalizationWait,
    Nav2BringupAbortedError,
    NAV_GOAL_CLIENT_EXITED_STATUS,
    NAV_GOAL_CLIENT_LOG_NAME,
    AMCL_POSE_READ_TIMEOUT_S,
    NAV_GOAL_REJECTED_STATUS,
    _build_run_nav2_params,
    ament_share,
    _node_block,
    _build_initial_pose_msg,
    _build_nav_goal_msg,
    _call_lifecycle_service,
    _build_profile_overlay_params,
    _parse_nav_result,
    _republish_initial_pose,
    _start_tf_static_reader,
    _wait_for_nav2_active,
    NAV2_DEFAULT_BEHAVIOR_TREE,
    NAV2_LAUNCH_FILE,
    NAV2_LAUNCH_LOCK_NOT_SET_MARKER,
    find_goal_handshake_failure,
    find_goal_start,
    inject_keepout_filter_params,
    inject_speed_filter_params,
    configured_costmap_filter,
    kill_costmap_filter_servers,
    kill_nav2,
    kill_robot_state_publisher,
    launch_costmap_filter_servers,
    launch_nav2,
    launch_robot_state_publisher,
    launched_behavior_tree,
    launched_goal_tolerance,
    GoalTolerance,
    NAV2_DEFAULT_XY_GOAL_TOLERANCE_M,
    launched_params,
    load_nav2_params,
    Nav2ParamsNameError,
    nav2_params_name_error,
    check_nav2_node_names,
    read_amcl_pose,
    reset_ros2_daemon,
    send_nav_goal,
    wait_for_localization,
    yaw_to_quaternion,
)
from simsentry.eval.gates import SPEED_MASK_STEP_MPS
from simsentry.robot_profile import (
    GazeboAssetConfig,
    RobotProfile,
)


def _profile_with_urdf(urdf_path: Path, name: str = "test_robot") -> RobotProfile:
    return RobotProfile(
        model_name=name,
        gazebo_asset=GazeboAssetConfig(urdf_path=urdf_path),
    )


_NAVIGATION = "lifecycle_manager_navigation"
_LOCALIZATION = "lifecycle_manager_localization"


def _manager_active_line(logger_name: str) -> str:
    """Return the line a Nav2 lifecycle manager logs once its nodes are active."""
    return (
        f"[component_container_isolated-1] [INFO] [1789491389.048] [{logger_name}]: "
        "\x1b[34m\x1b[1mManaged nodes are active\x1b[0m\x1b[0m\n"
    )


def _aborted_bringup_lines(manager: str = _LOCALIZATION) -> str:
    """Return what Humble's Nav2 logged when map_server could not configure (a partial params file)."""
    prefix = "[component_container_isolated-1]"
    return (
        f"{prefix} [ERROR] [1790240132.960242373] [map_server]: "
        "Caught exception in callback for transition 10\n"
        f"{prefix} [ERROR] [1790240132.960260533] [map_server]: "
        "Original error: parameter 'yaml_filename' is not initialized\n"
        f"{prefix} [WARN] [1790240132.960270353] [map_server]: "
        "Callback returned ERROR during the transition: configure\n"
        f"{prefix} [FATAL] [1790240132.960276893] [map_server]: "
        "Lifecycle node map_server does not have error state implemented\n"
        f"{prefix} [ERROR] [1790240132.960355184] [{manager}]: "
        "Failed to change state for node: map_server\n"
        f"{prefix} [ERROR] [1790240132.960364614] [{manager}]: "
        "Failed to bring up all requested nodes. Aborting bringup.\n"
    )


def _resource_abort_lines(before: str = "") -> str:
    """Return what Humble's Nav2 logged when the global costmap could not start a thread."""
    prefix = "[component_container_isolated-1]"
    node = "global_costmap.global_costmap"
    return (
        before + f"{prefix} [ERROR] [1789673673.680612206] [{node}]: "
        "Caught exception in callback for transition 10\n"
        f"{prefix} [ERROR] [1789673673.680730430] [{node}]: "
        "Original error: Resource temporarily unavailable\n"
        f"{prefix} [ERROR] [1789673673.681504190] [{_NAVIGATION}]: "
        "Failed to change state for node: planner_server\n"
        f"{prefix} [ERROR] [1789673673.681581784] [{_NAVIGATION}]: "
        "Failed to bring up all requested nodes. Aborting bringup.\n"
    )


_RESOURCE_FAILURE = (
    "global_costmap.global_costmap: Original error: Resource temporarily unavailable"
)


_HEARTBEAT_LOST_LINE = (
    "CRITICAL FAILURE: SERVER amcl IS DOWN after not receiving a heartbeat for 4000 ms. "
    "Shutting down related nodes."
)


def _heartbeat_abort_lines() -> str:
    """Return what Humble's Nav2 logged when one manager lost a heartbeat and the other could not form a bond."""
    prefix = "[component_container_isolated-1]"
    return (
        _manager_active_line(_LOCALIZATION)
        + f"{prefix} [INFO] [1791239454.116] [{_LOCALIZATION}]: "
        "Have not received a heartbeat from amcl.\n"
        f"{prefix} [ERROR] [1791239454.117] [{_LOCALIZATION}]: "
        f"{_HEARTBEAT_LOST_LINE}\n"
        f"{prefix} [ERROR] [1791239458.112] [{_NAVIGATION}]: "
        "Server velocity_smoother was unable to be reached after 4.00s by bond. "
        "This server may be misconfigured.\n"
        f"{prefix} [ERROR] [1791239458.113] [{_NAVIGATION}]: "
        "Failed to bring up all requested nodes. Aborting bringup.\n"
    )


_ABORT_FIRST_LINE = (
    "Nav2 aborted its bringup. First error in nav2_container.log: "
    "map_server: Original error: parameter 'yaml_filename' is not initialized"
)


def _map_yaml(directory: Path) -> Path:
    """Write the map YAML stand-in a Nav2 launch needs."""
    path = directory / "launch_map.yaml"
    path.write_text("image: launch_map.pgm\n", encoding="utf-8")
    return path


def _launch_logs_active(mock_popen: MagicMock, proc: MagicMock, *lines: str) -> None:
    """Make the mocked Nav2 launch write *lines*, or both managers' active lines."""
    text = "".join(
        lines or (_manager_active_line(_NAVIGATION), _manager_active_line(_LOCALIZATION))
    )

    def launch(*args, **kwargs):
        kwargs["stdout"].write(text)
        kwargs["stdout"].flush()
        return proc

    mock_popen.side_effect = launch


class _Clock:
    """Stand in for ``time.monotonic`` and ``time.sleep``, appending timed writes to a log."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.log: Path | None = None
        self.writes: list[tuple[float, str]] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        due = [text for at, text in self.writes if at <= self.now]
        self.writes = [(at, text) for at, text in self.writes if at > self.now]
        if due and self.log is not None:
            with self.log.open("a") as log:
                log.write("".join(due))


@pytest.fixture
def clock():
    """Patch the Nav2 adapter's clock with a :class:`_Clock`."""
    fake = _Clock()
    with (
        patch("simsentry.adapters.nav2.time.monotonic", fake.monotonic),
        patch("simsentry.adapters.nav2.time.sleep", fake.sleep),
    ):
        yield fake


class TestYawToQuaternion:
    """Verify the yaw → quaternion conversion for 2-D navigation."""

    def test_yaw_zero(self) -> None:
        """yaw=0 → identity rotation (0, 0, 0, 1)."""
        qx, qy, qz, qw = yaw_to_quaternion(0.0)
        assert qx == 0.0
        assert qy == 0.0
        assert qz == pytest.approx(0.0)
        assert qw == pytest.approx(1.0)

    def test_yaw_half_pi(self) -> None:
        """yaw=π/2 → 90° counter-clockwise."""
        qx, qy, qz, qw = yaw_to_quaternion(math.pi / 2)
        assert qx == 0.0
        assert qy == 0.0
        assert qz == pytest.approx(math.sin(math.pi / 4), abs=1e-6)
        assert qw == pytest.approx(math.cos(math.pi / 4), abs=1e-6)
        # sin(π/4) ≈ cos(π/4) ≈ 0.7071
        assert qz == pytest.approx(0.7071, abs=1e-3)
        assert qw == pytest.approx(0.7071, abs=1e-3)

    def test_yaw_pi(self) -> None:
        """yaw=π → 180° rotation."""
        qx, qy, qz, qw = yaw_to_quaternion(math.pi)
        assert qx == 0.0
        assert qy == 0.0
        assert qz == pytest.approx(1.0, abs=1e-6)
        assert qw == pytest.approx(0.0, abs=1e-6)

    def test_yaw_negative(self) -> None:
        """yaw=-π/2 → 90° clockwise."""
        qx, qy, qz, qw = yaw_to_quaternion(-math.pi / 2)
        assert qx == 0.0
        assert qy == 0.0
        assert qz == pytest.approx(-0.7071, abs=1e-3)
        assert qw == pytest.approx(0.7071, abs=1e-3)

    def test_qx_qy_always_zero(self) -> None:
        """For any yaw the x and y quaternion components must be zero."""
        for yaw in [0.0, 0.5, 1.0, -1.0, math.pi, -math.pi]:
            qx, qy, _, _ = yaw_to_quaternion(yaw)
            assert qx == 0.0
            assert qy == 0.0


class TestBuildInitialPoseMsg:
    """Verify the /initialpose YAML message structure."""

    def test_contains_frame_id(self) -> None:
        msg = _build_initial_pose_msg(1.0, 2.0, 0.0)
        assert "frame_id: map" in msg

    def test_contains_position(self) -> None:
        msg = _build_initial_pose_msg(3.5, -1.2, 0.0)
        assert "x: 3.5" in msg
        assert "y: -1.2" in msg
        assert "z: 0.0" in msg

    def test_quaternion_from_yaw(self) -> None:
        """Yaw=π/2 should produce the correct qz/qw in the message."""
        msg = _build_initial_pose_msg(0.0, 0.0, math.pi / 2)
        _, _, qz, qw = yaw_to_quaternion(math.pi / 2)
        assert f"z: {qz}" in msg
        assert f"w: {qw}" in msg

    def test_covariance_present(self) -> None:
        msg = _build_initial_pose_msg(0.0, 0.0, 0.0)
        assert "covariance:" in msg
        assert "0.25" in msg
        assert "0.068" in msg


class TestBuildNavGoalMsg:
    """Verify the NavigateToPose action goal YAML structure."""

    def test_contains_frame_id(self) -> None:
        msg = _build_nav_goal_msg(1.0, 0.0, 0.0)
        assert "frame_id: 'map'" in msg

    def test_contains_target_position(self) -> None:
        msg = _build_nav_goal_msg(5.0, -3.0, 0.0)
        assert "x: 5.0" in msg
        assert "y: -3.0" in msg

    def test_quaternion_from_yaw(self) -> None:
        msg = _build_nav_goal_msg(0.0, 0.0, math.pi)
        _, _, qz, qw = yaw_to_quaternion(math.pi)
        assert f"z: {qz}" in msg
        assert f"w: {qw}" in msg


class TestParseNavResult:
    """Verify extraction of navigation status from action client output."""

    def test_succeeded(self) -> None:
        output = (
            "Waiting for an action server...\n"
            "Sending goal...\n"
            "Goal accepted with ID: abc123\n"
            "Result:\n"
            "  std_msgs.msg.Empty()\n"
            "Goal finished with status: SUCCEEDED\n"
        )
        assert _parse_nav_result(output) == "succeeded"

    def test_aborted(self) -> None:
        output = "Goal accepted with ID: abc123\nGoal finished with status: ABORTED\n"
        assert _parse_nav_result(output) == "aborted"

    def test_canceled(self) -> None:
        output = "Goal accepted with ID: abc123\nGoal finished with status: CANCELED\n"
        assert _parse_nav_result(output) == "canceled"

    def test_numeric_status_succeeded(self) -> None:
        output = "Goal accepted with ID: abc\nstatus: 4\n"
        assert _parse_nav_result(output) == "succeeded"

    def test_numeric_status_aborted(self) -> None:
        output = "Goal accepted with ID: abc\nstatus: 6\n"
        assert _parse_nav_result(output) == "aborted"

    def test_output_without_an_acceptance_reads_as_a_client_that_exited(self) -> None:
        assert _parse_nav_result("") == NAV_GOAL_CLIENT_EXITED_STATUS
        assert _parse_nav_result("something unexpected") == NAV_GOAL_CLIENT_EXITED_STATUS

    def test_accepted_but_no_result_returns_failed(self) -> None:
        output = "Goal accepted with ID: abc123\n"
        assert _parse_nav_result(output) == "failed"

    def test_a_goal_nav2_rejected_is_not_a_client_that_exited(self) -> None:
        output = (
            "Waiting for an action server to become available...\n"
            "Sending goal:\n     pose:\n  header:\n    frame_id: map\n\n"
            "Goal was rejected.\n"
        )
        assert _parse_nav_result(output) == NAV_GOAL_REJECTED_STATUS


class TestWaitForLocalization:
    """Verify the AMCL localization readiness check."""

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_success_on_first_poll(
        self, mock_run: MagicMock, mock_monotonic: MagicMock, mock_sleep: MagicMock
    ) -> None:
        """AMCL publishes immediately → the wait reads confirmed."""
        mock_monotonic.side_effect = [0.0, 1.0]
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="position:\n  x: 1.0\n  y: 2.0\n",
        )

        result = wait_for_localization(x=1.0, y=2.0, yaw=0.0, timeout_s=10)
        assert result == LocalizationWait(confirmed=True, timeout_s=10.0)
        assert mock_run.call_args.args[0] == [
            "ros2",
            "topic",
            "echo",
            "--once",
            "/amcl_pose",
            "geometry_msgs/msg/PoseWithCovarianceStamped",
        ]

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_without_the_daemon_the_echo_reads_the_latched_pose_from_its_own_node(
        self, mock_run: MagicMock, mock_monotonic: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_monotonic.side_effect = [0.0, 1.0]
        mock_run.return_value = MagicMock(returncode=0, stdout="position:\n  x: 1.0\n")

        result = wait_for_localization(x=1.0, y=2.0, yaw=0.0, timeout_s=10, use_daemon=False)

        assert result.confirmed
        assert mock_run.call_args.args[0] == [
            "ros2",
            "topic",
            "echo",
            "--once",
            "--no-daemon",
            "--qos-durability",
            "transient_local",
            "--qos-reliability",
            "reliable",
            "/amcl_pose",
            "geometry_msgs/msg/PoseWithCovarianceStamped",
        ]

    @patch("simsentry.adapters.nav2._republish_initial_pose")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_timeout_returns_false(
        self,
        mock_run: MagicMock,
        mock_monotonic: MagicMock,
        mock_sleep: MagicMock,
        mock_republish: MagicMock,
    ) -> None:
        """AMCL never publishes → the wait records that the goal went out unconfirmed."""
        # monotonic() is called: once for deadline, then twice per
        # loop iteration (while-condition + elapsed calc).
        mock_monotonic.side_effect = [
            0.0,  # deadline = 0 + 30 = 30
            1.0,  # while check iter 1 (< 30)
            5.0,  # elapsed calc iter 1 (5s, < 10 → no re-pub)
            12.0,  # while check iter 2 (< 30)
            12.0,  # elapsed calc iter 2 (12s, > 10 → re-publish)
            31.0,  # while check iter 3 (≥ 30 → exit loop)
        ]
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=5)

        result = wait_for_localization(x=0.0, y=0.0, yaw=0.0, timeout_s=30)
        assert result == LocalizationWait(confirmed=False, timeout_s=30.0)
        assert "30s" in result.describe()

    @patch("simsentry.adapters.nav2._republish_initial_pose")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_republishes_after_10s(
        self,
        mock_run: MagicMock,
        mock_monotonic: MagicMock,
        mock_sleep: MagicMock,
        mock_republish: MagicMock,
    ) -> None:
        """If no pose after 10s, re-publishes initial pose then succeeds."""
        # monotonic() is called: once for deadline, then twice per
        # loop iteration (while-condition + elapsed calc).
        mock_monotonic.side_effect = [
            0.0,  # deadline = 0 + 30 = 30
            1.0,  # while check iter 1 (< 30)
            5.0,  # elapsed calc iter 1 (5s, < 10 → no re-pub)
            12.0,  # while check iter 2 (< 30)
            12.0,  # elapsed calc iter 2 (12s, > 10 → re-publish)
            13.0,  # while check iter 3 (< 30)
        ]
        mock_run.side_effect = [
            subprocess.TimeoutExpired(cmd="ros2", timeout=5),  # first poll
            subprocess.TimeoutExpired(cmd="ros2", timeout=5),  # second poll
            MagicMock(returncode=0, stdout="position:\n  x: 1.0\n"),  # third poll
        ]

        result = wait_for_localization(x=1.0, y=2.0, yaw=0.5, timeout_s=30)
        assert result.confirmed is True
        mock_republish.assert_called_once()
        assert mock_republish.call_args.args == (1.0, 2.0, 0.5)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_the_check_runs_each_poll_and_ends_the_wait(
        self, mock_run: MagicMock, mock_monotonic: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_monotonic.side_effect = [0.0, 1.0, 5.0, 6.0]
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=5)
        polls = 0

        def check() -> None:
            nonlocal polls
            polls += 1
            if polls == 2:
                raise SecondClockError("another clock")

        with pytest.raises(SecondClockError, match="another clock"):
            wait_for_localization(x=0.0, y=0.0, yaw=0.0, timeout_s=30, check=check)
        assert mock_run.call_count == 1

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_an_echo_that_fails_is_polled_again(
        self, mock_run: MagicMock, mock_monotonic: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_monotonic.side_effect = [0.0, 1.0, 2.0, 3.0]
        mock_run.side_effect = [
            subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr=""),
            subprocess.CompletedProcess(args=[], returncode=0, stdout="position:\n  x: 1.0\n"),
        ]
        check = MagicMock()

        result = wait_for_localization(x=0.0, y=0.0, yaw=0.0, timeout_s=30, check=check)
        assert result == LocalizationWait(confirmed=True, timeout_s=30.0)
        assert check.call_count == 2


_AMCL_POSE_ECHO = """header:
  stamp:
    sec: 118
    nanosec: 250000000
  frame_id: map
pose:
  pose:
    position:
      x: 13.2
      y: -0.4
      z: 0.0
    orientation:
      x: 0.0
      y: 0.0
      z: 0.7071067811865476
      w: 0.7071067811865476
  covariance:
  - 0.02
  - 0.0
---
"""


class TestReadAmclPose:
    """One read of AMCL's latched pose after the drive."""

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_reads_the_latched_pose(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout=_AMCL_POSE_ECHO)

        pose = read_amcl_pose()

        assert pose is not None
        assert (pose.stamp_s, pose.x, pose.y) == (118.25, 13.2, -0.4)
        assert pose.yaw == pytest.approx(math.pi / 2)
        cmd = mock_run.call_args.args[0]
        assert cmd == [
            "ros2",
            "topic",
            "echo",
            "--once",
            "--qos-durability",
            "transient_local",
            "--qos-reliability",
            "reliable",
            "/amcl_pose",
            "geometry_msgs/msg/PoseWithCovarianceStamped",
        ]
        assert mock_run.call_args.kwargs["timeout"] == AMCL_POSE_READ_TIMEOUT_S

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_the_read_runs_in_the_given_environment(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout=_AMCL_POSE_ECHO)
        env = {"ROS_DOMAIN_ID": "71", "PATH": "/opt/ros/bin"}

        read_amcl_pose(env=env)

        assert "/amcl_pose" in mock_run.call_args.args[0]
        assert mock_run.call_args.kwargs["env"] == env

    @pytest.mark.parametrize(
        "error",
        [
            subprocess.TimeoutExpired(cmd="ros2", timeout=AMCL_POSE_READ_TIMEOUT_S),
            FileNotFoundError("ros2"),
            OSError(11, "Resource temporarily unavailable"),
        ],
    )
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_a_read_that_cannot_finish_returns_none(
        self, mock_run: MagicMock, error: Exception
    ) -> None:
        mock_run.side_effect = error

        assert read_amcl_pose() is None

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_a_failed_echo_returns_none_and_logs_its_last_line(
        self, mock_run: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="a\nno such type\n")

        with caplog.at_level(logging.WARNING, logger="simsentry.adapters.nav2"):
            assert read_amcl_pose() is None
        assert "Reading /amcl_pose exited with code 1: no such type" in caplog.text

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_without_the_daemon_the_read_makes_its_own_node(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout=_AMCL_POSE_ECHO)

        assert read_amcl_pose(use_daemon=False) is not None
        assert mock_run.call_args.args[0] == [
            "ros2",
            "topic",
            "echo",
            "--once",
            "--no-daemon",
            "--qos-durability",
            "transient_local",
            "--qos-reliability",
            "reliable",
            "/amcl_pose",
            "geometry_msgs/msg/PoseWithCovarianceStamped",
        ]

    @pytest.mark.parametrize(
        "stdout",
        ["", "The passed message type is invalid\n", "header:\n  frame_id: map\n", "a: [b\n"],
    )
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_output_without_a_pose_returns_none(self, mock_run: MagicMock, stdout: str) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout=stdout)

        assert read_amcl_pose() is None


class TestRepublishInitialPose:
    """Verify the fire-and-forget initial pose re-publish."""

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_sends_correct_topic(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        _republish_initial_pose(1.0, 2.0, 0.5)

        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert "/initialpose" in cmd

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_timeout_does_not_raise(self, mock_run: MagicMock) -> None:
        """A timeout during the re-publish is ignored (fire and forget)."""
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=10)
        # Should not raise.
        _republish_initial_pose(0.0, 0.0, 0.0)


class TestSendNavGoal:
    """Verify the navigation goal flow with mocked subprocess."""

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Goal accepted with ID: x\nGoal finished with status: SUCCEEDED\n",
            stderr="",
        )
        result = send_nav_goal(1.0, 0.0, 0.0)

        assert result["status"] == "succeeded"
        assert isinstance(result["duration_s"], float)
        assert result["duration_s"] >= 0.0
        assert "SUCCEEDED" in result["raw_output"]

        cmd = mock_run.call_args[0][0]
        # --feedback is omitted to keep the client's output small.
        assert "--feedback" not in cmd
        assert "/navigate_to_pose" in cmd
        assert "nav2_msgs/action/NavigateToPose" in cmd

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_aborted(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Goal accepted with ID: x\nGoal finished with status: ABORTED\n",
            stderr="",
        )
        result = send_nav_goal(1.0, 0.0, 0.0)
        assert result["status"] == "aborted"

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_timeout(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=120)
        result = send_nav_goal(1.0, 0.0, 0.0, timeout_s=120)

        assert result["status"] == "timeout"
        assert result["raw_output"] == ""

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_ros2_not_found(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = FileNotFoundError("ros2 not found")
        result = send_nav_goal(1.0, 0.0, 0.0)

        assert result["status"] == "failed"
        assert result["raw_output"] == ""


class _FakeProc:
    """Fake action-client process for the polled ``send_nav_goal`` path.

    ``poll`` yields each value in *poll_seq* once, then repeats the last
    (``[None, 0]`` → ``None``, then ``0`` forever).
    """

    def __init__(self, poll_seq: list, *, pid: int = 4321) -> None:
        self._seq = list(poll_seq)
        self.pid = pid
        self.returncode = None

    def poll(self):
        self.returncode = self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]
        return self.returncode

    def wait(self, timeout=None):
        return 0


class TestSendNavGoalSimDeadline:
    """With ``should_timeout`` set, the deadline comes from that callback.

    The callback reads sim time, not the wall clock. ``timeout_s`` is only a
    backstop against a stalled client.
    """

    @pytest.fixture(autouse=True)
    def _instant_poll(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Don't actually sleep between polls; this keeps the tests instant.
        monkeypatch.setattr("simsentry.adapters.nav2._NAV_GOAL_POLL_INTERVAL_S", 0.0)

    def test_success_parses_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        term: list = []

        def fake_popen(cmd, *, stdout, stderr, env):
            stdout.write("Goal finished with status: SUCCEEDED\n")
            return _FakeProc([None, 0])

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda *a, **k: term.append(k.get("name")),
        )
        result = send_nav_goal(1.0, 0.0, 0.0, timeout_s=300, should_timeout=lambda: False)
        assert result["status"] == "succeeded"
        assert "SUCCEEDED" in result["raw_output"]
        # Finished on its own; never canceled.
        assert term == []

    def test_success_releases_session_leader(self, monkeypatch: pytest.MonkeyPatch) -> None:
        released: list = []
        proc = _FakeProc([None, 0])

        def fake_popen(cmd, *, stdout, stderr, env):
            stdout.write("Goal finished with status: SUCCEEDED\n")
            return proc

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        monkeypatch.setattr(
            "simsentry.adapters.nav2.release_exited_session_leader",
            lambda p: released.append(p),
        )

        send_nav_goal(1.0, 0.0, 0.0, timeout_s=300, should_timeout=lambda: False)

        # The finished client is removed from the registry, so a later sweep
        # does not warn about killing a live worker.
        assert released == [proc]

    def test_sim_budget_cancels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        term: list = []
        monkeypatch.setattr(
            "simsentry.adapters.nav2.popen_session_leader",
            lambda *a, **k: _FakeProc([None]),  # never finishes on its own
        )
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda p, **k: term.append(k.get("name")),
        )
        calls = {"n": 0}

        def should_to() -> bool:
            calls["n"] += 1
            return calls["n"] >= 2  # budget runs out on the second check

        # A huge wall backstop proves the sim predicate is what cancels.
        result = send_nav_goal(1.0, 0.0, 0.0, timeout_s=100_000, should_timeout=should_to)
        assert result["status"] == "timeout"
        assert result["raw_output"] == ""
        assert term == ["nav goal"]

    def test_wall_backstop_cancels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        term: list = []
        monkeypatch.setattr(
            "simsentry.adapters.nav2.popen_session_leader",
            lambda *a, **k: _FakeProc([None]),
        )
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda p, **k: term.append(1),
        )
        # should_timeout never fires; timeout_s=0 trips the backstop at once.
        result = send_nav_goal(1.0, 0.0, 0.0, timeout_s=0, should_timeout=lambda: False)
        assert result["status"] == "timeout"
        assert term  # canceled by the wall backstop

    def test_ros2_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_popen(*a, **k):
            raise FileNotFoundError("ros2 not found")

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        result = send_nav_goal(1.0, 0.0, 0.0, should_timeout=lambda: False)
        assert result["status"] == "failed"
        assert result["raw_output"] == ""

    def test_keyboard_interrupt_kills_client_and_closes_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        term: list = []
        proc = _FakeProc([None])  # never finishes on its own
        monkeypatch.setattr(
            "simsentry.adapters.nav2.popen_session_leader",
            lambda *a, **k: proc,
        )
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda p, **k: term.append((p, k.get("name"))),
        )
        made: list = []
        real_tmpfile = tempfile.TemporaryFile

        def capture_tmpfile(*a, **k):
            f = real_tmpfile(*a, **k)
            made.append(f)
            return f

        monkeypatch.setattr("simsentry.adapters.nav2.tempfile.TemporaryFile", capture_tmpfile)

        def interrupt() -> bool:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            send_nav_goal(1.0, 0.0, 0.0, timeout_s=300, should_timeout=interrupt)
        # The action client's group was killed and the capture file closed,
        # ensuring a Ctrl-C mid-poll does not orphan either.
        assert term == [(proc, "nav goal")]
        assert made and made[0].closed

    def test_early_abort_cancels_with_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        term: list = []
        monkeypatch.setattr(
            "simsentry.adapters.nav2.popen_session_leader",
            lambda *a, **k: _FakeProc([None]),  # never finishes on its own
        )
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda p, **k: term.append(k.get("name")),
        )
        calls = {"n": 0}

        def abort_check(output: str) -> str | None:
            calls["n"] += 1
            return "handshake gone" if calls["n"] >= 2 else None

        result = send_nav_goal(
            1.0,
            0.0,
            0.0,
            timeout_s=100_000,
            should_timeout=lambda: False,
            early_abort=abort_check,
        )
        assert result["status"] == "handshake_lost"
        assert result["abort_reason"] == "handshake gone"
        assert term == ["nav goal"]

    def test_early_abort_sees_client_output_and_stays_quiet(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        term: list = []
        seen: list[str] = []
        envs: list[dict] = []

        def fake_popen(cmd, *, stdout, stderr, env):
            envs.append(env)
            stdout.write("Goal accepted with ID: abc\nGoal finished with status: SUCCEEDED\n")
            # The peek reads via pread, which only sees flushed bytes; the
            # real client only flushes pre-exit because it is launched with
            # PYTHONUNBUFFERED=1 (asserted below).
            stdout.flush()
            return _FakeProc([None, 0])

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        monkeypatch.setattr(
            "simsentry.adapters.nav2.terminate_process_group",
            lambda p, **k: term.append(1),
        )

        def abort_check(output: str) -> str | None:
            seen.append(output)
            return None

        result = send_nav_goal(
            1.0,
            0.0,
            0.0,
            timeout_s=300,
            should_timeout=lambda: False,
            early_abort=abort_check,
        )
        assert result["status"] == "succeeded"
        assert any("Goal accepted" in s for s in seen)
        assert term == []
        # Block-buffered client output would never reach the pread peek.
        assert envs[0]["PYTHONUNBUFFERED"] == "1"

    def test_a_client_that_exits_with_nothing_is_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "simsentry.adapters.nav2.popen_session_leader",
            lambda *a, **k: _FakeProc([None, 1]),
        )
        monkeypatch.setattr("simsentry.adapters.nav2.terminate_process_group", lambda *a, **k: None)

        result = send_nav_goal(1.0, 0.0, 0.0, timeout_s=300, should_timeout=lambda: False)

        assert result["status"] == NAV_GOAL_CLIENT_EXITED_STATUS
        assert result["exit_code"] == 1

    def test_the_client_output_is_kept_in_the_work_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def fake_popen(cmd, *, stdout, stderr, env):
            stdout.write("Goal finished with status: SUCCEEDED\n")
            return _FakeProc([None, 0])

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        monkeypatch.setattr("simsentry.adapters.nav2.terminate_process_group", lambda *a, **k: None)

        result = send_nav_goal(
            1.0, 0.0, 0.0, timeout_s=300, should_timeout=lambda: False, work_dir=tmp_path
        )

        assert result["status"] == "succeeded"
        assert (tmp_path / NAV_GOAL_CLIENT_LOG_NAME).read_text() == (
            "Goal finished with status: SUCCEEDED\n"
        )

    def test_a_canceled_client_still_leaves_its_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A run with no status to report is the one that needs the client's words."""

        def fake_popen(cmd, *, stdout, stderr, env):
            stdout.write("Waiting for an action server to become available...\n")
            stdout.flush()
            return _FakeProc([None])

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        monkeypatch.setattr("simsentry.adapters.nav2.terminate_process_group", lambda *a, **k: None)

        result = send_nav_goal(
            1.0, 0.0, 0.0, timeout_s=0, should_timeout=lambda: False, work_dir=tmp_path
        )

        assert result["status"] == "timeout"
        assert "Waiting for an action server" in (tmp_path / NAV_GOAL_CLIENT_LOG_NAME).read_text()


class TestFindGoalHandshakeFailure:
    def test_missing_log_returns_none(self, tmp_path: Path) -> None:
        assert find_goal_handshake_failure(tmp_path / "absent.log") is None

    def test_log_without_marker_returns_none(self, tmp_path: Path) -> None:
        log = tmp_path / "nav2_container.log"
        log.write_text("[bt_navigator]: Begin navigating from current location\n")
        assert find_goal_handshake_failure(log) is None

    def test_returns_last_matching_line_stripped(self, tmp_path: Path) -> None:
        log = tmp_path / "nav2_container.log"
        log.write_text(
            "[bt_navigator]: Begin navigating\n"
            "  [bt_navigator.rclcpp_action]: Failed to send goal response aaa "
            "(timeout): client will not receive response  \n"
            "[controller_server]: something else\n"
            "  [bt_navigator.rclcpp_action]: Failed to send goal response bbb "
            "(timeout): client will not receive response\n"
        )
        line = find_goal_handshake_failure(log)
        assert line is not None
        assert line.startswith("[bt_navigator.rclcpp_action]")
        assert "bbb" in line


class TestFindGoalStart:
    _STARTED = (
        "[component_container_isolated-1] [INFO] [1789647745.123116905] [bt_navigator]: "
        "Begin navigating from current location (-9.40, 10.50) to (4.70, 6.30)"
    )

    def test_missing_log_returns_none(self, tmp_path: Path) -> None:
        assert find_goal_start(tmp_path / "absent.log") is None

    def test_unreadable_log_returns_none(self, tmp_path: Path) -> None:
        assert find_goal_start(tmp_path) is None

    def test_lost_goal_response_is_not_a_start(self, tmp_path: Path) -> None:
        log = tmp_path / "nav2_container.log"
        log.write_text(
            "[lifecycle_manager_navigation]: Managed nodes are active\n"
            "[bt_navigator.rclcpp_action]: Failed to send goal response aaa "
            "(timeout): client will not receive response\n"
        )
        assert find_goal_start(log) is None

    def test_returns_the_start_line_stripped(self, tmp_path: Path) -> None:
        log = tmp_path / "nav2_container.log"
        log.write_text(f"[controller_server]: Activating\n  {self._STARTED}  \n")
        assert find_goal_start(log) == self._STARTED

    def test_reads_a_stack_launched_without_a_container(self, tmp_path: Path) -> None:
        line = (
            "[bt_navigator-4] [INFO] [1789648059.731609643] [bt_navigator]: "
            "Begin navigating from current location (-18.93, 2.00) to (18.93, 2.00)"
        )
        log = tmp_path / "nav2_container.log"
        log.write_text(f"{line}\n")
        assert find_goal_start(log) == line


class TestLaunchNav2:
    """Verify the Nav2 launch flow with mocked subprocess."""

    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_check_that_raises_kills_the_launch(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_terminate: MagicMock,
        clock: _Clock,
        tmp_path: Path,
    ) -> None:
        map_file = tmp_path / "map.yaml"
        map_file.write_text("image: m.pgm\n")
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc, _manager_active_line(_LOCALIZATION))

        def check() -> None:
            if clock.now >= 2.0:
                raise SecondClockError("another clock")

        with pytest.raises(SecondClockError, match="another clock"):
            launch_nav2(
                use_sim_time=True, map_yaml=map_file, timeout_s=30, work_dir=tmp_path, check=check
            )
        mock_terminate.assert_called_once()
        assert mock_terminate.call_args.args[0] is mock_proc

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_launch_map_mode(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """With a map file, Nav2 starts the packaged launch file with the map and no SLAM."""
        map_file = tmp_path / "test_map.yaml"
        map_file.write_text("image: test.pgm\n")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 99
        _launch_logs_active(mock_popen, mock_proc)

        proc = launch_nav2(use_sim_time=True, map_yaml=map_file, timeout_s=30)

        assert proc is mock_proc
        launch_cmd = mock_popen.call_args[0][0]
        assert launch_cmd[:3] == ["ros2", "launch", str(NAV2_LAUNCH_FILE)]
        assert NAV2_LAUNCH_FILE.is_file()
        assert f"map:={map_file}" in launch_cmd
        assert "slam:=False" in launch_cmd

    @pytest.mark.parametrize("lock_set", [True, False])
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_launch_that_set_no_lock_is_named_in_the_runs_log(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        lock_set: bool,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        map_file = tmp_path / "test_map.yaml"
        map_file.write_text("image: test.pgm\n")
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 99
        launch_line = (
            "[WARNING] [launch]: SimSentry's Nav2 launch file set no lock around LaunchContext's "
            "cache of its locals, because LaunchContext has no _get_combined_locals method"
        )
        lines = [_manager_active_line(_NAVIGATION), _manager_active_line(_LOCALIZATION)]
        if not lock_set:
            lines.insert(0, f"\x1b[33m{launch_line}\x1b[0m\n")
        _launch_logs_active(mock_popen, mock_proc, *lines)

        with caplog.at_level("WARNING", logger="simsentry.adapters.nav2"):
            launch_nav2(use_sim_time=True, map_yaml=map_file, timeout_s=30, work_dir=tmp_path)

        warned = [
            r.getMessage()
            for r in caplog.records
            if NAV2_LAUNCH_LOCK_NOT_SET_MARKER in r.getMessage()
        ]
        assert warned == (
            [] if lock_set else [f"The Nav2 launch logged in nav2_container.log: {launch_line}"]
        )

    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_timeout_names_the_nodes_still_inactive(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_terminate: MagicMock,
        clock: _Clock,
        tmp_path: Path,
    ) -> None:
        """A stack that never activates fails with the nodes still waited on.

        The teardown on that path is mocked: a MagicMock's pid reads as 1, so a
        real terminate_process_group would signal process group 1.
        """
        map_file = tmp_path / "map.yaml"
        map_file.write_text("image: m.pgm\n")
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc, _manager_active_line(_LOCALIZATION))
        clock.log = tmp_path / "work" / "nav2_container.log"
        clock.writes = [
            (at / 2, "[global_costmap]: Timed out waiting for transform\n") for at in range(60)
        ]
        mock_run.side_effect = lambda cmd, **kwargs: MagicMock(
            stdout="active [Active]\n"
            if cmd[-1] == "/controller_server"
            else "inactive [Inactive]\n"
        )

        with pytest.raises(RuntimeError) as excinfo:
            launch_nav2(map_yaml=map_file, timeout_s=5, work_dir=tmp_path / "work")

        assert str(excinfo.value).startswith(
            "Nav2 nodes did not reach 'active' within 5s. Still waiting on: /bt_navigator.\n"
            "Nav2's log is nav2_container.log in the replay bundle.\n"
        )

    @patch("simsentry.adapters.nav2.kill_nav2")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_an_aborted_bringup_stops_nav2_and_quotes_its_first_error(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_kill: MagicMock,
        clock: _Clock,
        tmp_path: Path,
    ) -> None:
        """A lifecycle manager's abort ends the launch at once, with Nav2's reason first."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc, _aborted_bringup_lines())

        with pytest.raises(RuntimeError) as excinfo:
            launch_nav2(map_yaml=_map_yaml(tmp_path), timeout_s=290, work_dir=tmp_path / "work")

        assert str(excinfo.value).split("\n")[:2] == [
            _ABORT_FIRST_LINE,
            "Nav2's log is nav2_container.log in the replay bundle.",
        ]
        mock_kill.assert_called_once_with(mock_proc)
        assert clock.now == 0.0
        mock_run.assert_not_called()

    def test_missing_map_file_raises(self) -> None:
        """If map_yaml points to a non-existent file, raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Map YAML not found"):
            launch_nav2(map_yaml="/nonexistent/map.yaml", timeout_s=5)

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_premature_exit_raises(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """If the launch process dies immediately, raise RuntimeError."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1
        mock_proc.returncode = 1
        mock_popen.return_value = mock_proc

        with pytest.raises(RuntimeError, match="exited prematurely"):
            launch_nav2(map_yaml=_map_yaml(tmp_path), timeout_s=5)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.kill_nav2")
    def test_keyboard_interrupt_kills_subprocess(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """KeyboardInterrupt during the readiness wait kills the subprocess."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        mock_sleep.side_effect = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            launch_nav2(map_yaml=_map_yaml(tmp_path), use_sim_time=True, timeout_s=30)

        mock_kill.assert_called_once_with(mock_proc)


def _states(active: set[str]) -> object:
    """Return a ``subprocess.run`` stand-in that reports the *active* nodes active."""

    def run(cmd: list[str], **kwargs) -> MagicMock:
        state = "active [Active]" if cmd[-1] in active else "inactive [Inactive]"
        return MagicMock(stdout=f"{state}\n", returncode=0)

    return run


@patch("simsentry.adapters.nav2.subprocess.run")
class TestNav2Readiness:
    """The wait reads each manager's active line and queries lifecycle states only as a fallback."""

    BOTH_MANAGERS = (_NAVIGATION, _LOCALIZATION)

    @staticmethod
    def _proc(returncode: int | None = None) -> MagicMock:
        proc = MagicMock()
        proc.poll.return_value = returncode
        proc.returncode = returncode
        return proc

    @staticmethod
    def _log(tmp_path: Path, clock: _Clock, text: str = "") -> Path:
        log = tmp_path / "nav2_container.log"
        log.write_text(text)
        clock.log = log
        return log

    @staticmethod
    def _queried(mock_run: MagicMock) -> list[str]:
        return [c.args[0][3] for c in mock_run.call_args_list]

    def test_both_managers_logged_is_ready_without_a_query(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        text = _manager_active_line(_NAVIGATION) + _manager_active_line(_LOCALIZATION)
        log = self._log(tmp_path, clock, text)

        assert _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 30, {}) == []
        mock_run.assert_not_called()
        assert clock.sleeps == []

    def test_the_wait_holds_for_the_localization_manager(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _manager_active_line(_NAVIGATION))
        clock.writes = [(3.0, _manager_active_line(_LOCALIZATION))]

        assert _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 30, {}) == []
        assert clock.now == pytest.approx(3.0, abs=0.25)
        assert set(clock.sleeps) == {0.2}
        mock_run.assert_not_called()

    def test_the_check_runs_each_poll_and_ends_the_wait(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _manager_active_line(_NAVIGATION))
        clock.writes = [(30.0, _manager_active_line(_LOCALIZATION))]
        polls = 0

        def check() -> None:
            nonlocal polls
            polls += 1
            if clock.now >= 1.0:
                raise SecondClockError("another clock")

        with pytest.raises(SecondClockError, match="another clock"):
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {}, check)
        assert clock.now == pytest.approx(1.0, abs=0.25)
        assert polls == len(clock.sleeps) + 1
        mock_run.assert_not_called()

    def test_a_line_written_in_two_parts_is_read_whole(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        line = _manager_active_line(_NAVIGATION)
        split = line.index("nodes are active")
        log = self._log(tmp_path, clock, line[:split])
        clock.writes = [(1.0, line[split:])]

        assert _wait_for_nav2_active(self._proc(), log, (_NAVIGATION,), 30, {}) == []
        assert clock.now == pytest.approx(1.0, abs=0.25)

    def test_a_node_launched_in_its_own_process_logs_the_same_line(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        line = (
            "[lifecycle_manager-11] [INFO] [1789648059.731] [lifecycle_manager_navigation]: "
            "Managed nodes are active\n"
        )
        log = self._log(tmp_path, clock, line)

        assert _wait_for_nav2_active(self._proc(), log, (_NAVIGATION,), 30, {}) == []

    def test_a_quiet_log_falls_back_to_the_lifecycle_query(
        self,
        mock_run: MagicMock,
        clock: _Clock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        log = self._log(
            tmp_path, clock, "[INFO] [launch]: Default logging verbosity is set to INFO\n"
        )

        def second_round(cmd: list[str], **kwargs) -> MagicMock:
            if mock_run.call_count > 3:
                return _states({cmd[-1]})(cmd)
            return _states(set())(cmd)

        mock_run.side_effect = second_round

        with caplog.at_level("WARNING", logger="simsentry.adapters.nav2"):
            assert _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 60, {}) == []

        nodes = ["/controller_server", "/bt_navigator", "/amcl"]
        assert self._queried(mock_run) == nodes + nodes
        assert clock.sleeps[0] == 0.2
        assert clock.sleeps[-1] == 1.0
        assert clock.now == pytest.approx(11.0, abs=0.25)
        assert "logged no 'Managed nodes are active' line" in caplog.text

    def test_the_fallback_queries_in_the_launch_environment(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock)
        mock_run.side_effect = _states({"/controller_server", "/bt_navigator"})
        env = {"ROS_DOMAIN_ID": "73"}

        assert _wait_for_nav2_active(self._proc(), log, (_NAVIGATION,), 60, env) == []
        assert self._queried(mock_run) == ["/controller_server", "/bt_navigator"]
        assert [c.kwargs["env"] for c in mock_run.call_args_list] == [env, env]

    def test_without_the_daemon_the_fallback_calls_each_nodes_get_state(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock)
        env = {"ROS_DOMAIN_ID": "73"}

        with patch("simsentry.adapters.nav2._call_lifecycle_service") as mock_call:
            mock_call.return_value = MagicMock(state="active")
            missing = _wait_for_nav2_active(
                self._proc(), log, (_NAVIGATION,), 60, env, use_daemon=False
            )

        assert missing == []
        assert [c.args[1:3] for c in mock_call.call_args_list] == [
            ("/controller_server", "get_state"),
            ("/bt_navigator", "get_state"),
        ]
        assert [c.args[5] for c in mock_call.call_args_list] == [env, env]
        mock_run.assert_not_called()

    def test_without_the_daemon_a_node_that_is_not_active_stays_missing(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock)
        answers = {"/controller_server": "active", "/bt_navigator": "inactive"}

        with patch("simsentry.adapters.nav2._call_lifecycle_service") as mock_call:
            mock_call.side_effect = lambda _server, node, *_rest: MagicMock(state=answers[node])
            missing = _wait_for_nav2_active(
                self._proc(), log, (_NAVIGATION,), 15, {}, use_daemon=False
            )

        assert missing == ["/bt_navigator"]
        mock_run.assert_not_called()

    def test_a_growing_log_is_queried_only_at_the_deadline(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _manager_active_line(_LOCALIZATION))
        clock.writes = [
            (at / 2, "[global_costmap]: Timed out waiting for transform\n") for at in range(1, 80)
        ]
        mock_run.side_effect = _states({"/controller_server"})

        missing = _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 30, {})

        assert missing == ["/bt_navigator"]
        # AMCL's manager reported, so only the navigation manager's nodes are queried.
        assert self._queried(mock_run) == ["/controller_server", "/bt_navigator"]
        assert clock.now == pytest.approx(30.0, abs=0.25)
        assert set(clock.sleeps) == {0.2}

    def test_a_line_logged_during_the_last_query_counts(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _manager_active_line(_LOCALIZATION))
        clock.writes = [(at / 2, "[amcl]: waiting\n") for at in range(1, 20)]

        def navigation_reports_mid_query(cmd: list[str], **kwargs) -> MagicMock:
            with log.open("a") as out:
                out.write(_manager_active_line(_NAVIGATION))
            return _states(set())(cmd)

        mock_run.side_effect = navigation_reports_mid_query

        assert _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 5, {}) == []

    def test_the_launch_exiting_during_the_wait_raises(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock)

        with pytest.raises(RuntimeError, match="exited prematurely with code 3"):
            _wait_for_nav2_active(self._proc(3), log, self.BOTH_MANAGERS, 30, {})

    def test_a_launch_killed_by_a_signal_names_it(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock)

        with pytest.raises(RuntimeError) as excinfo:
            _wait_for_nav2_active(self._proc(-9), log, self.BOTH_MANAGERS, 30, {})

        assert str(excinfo.value).split("\n")[0] == (
            "Nav2 launch exited prematurely with signal SIGKILL"
        )

    def test_an_exit_quotes_the_first_error_and_the_tail(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _aborted_bringup_lines())

        with pytest.raises(RuntimeError) as excinfo:
            _wait_for_nav2_active(self._proc(3), log, self.BOTH_MANAGERS, 30, {})

        first, pointer, tail = str(excinfo.value).split("\n")[:3]
        assert first == (
            "Nav2 launch exited prematurely with code 3. First error in nav2_container.log: "
            "map_server: Original error: parameter 'yaml_filename' is not initialized"
        )
        assert pointer == "Nav2's log is nav2_container.log in the replay bundle."
        assert tail == "Nav2 output tail:"

    def test_a_launch_that_raised_is_named_before_the_container_it_killed(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        """launch's exception line, its SIGKILL of the container, then its exit 1."""
        log = self._log(
            tmp_path,
            clock,
            "[INFO] [launch_ros.actions.load_composable_nodes]: Loaded node '/amcl' in "
            "container '/nav2_container'\n"
            "[ERROR] [launch]: Caught exception in launch (see debug for traceback): argument "
            "of type 'NoneType' is not iterable\n"
            "[ERROR] [component_container_isolated-1]: process[component_container_isolated-1] "
            "failed to terminate '10.0' seconds after receiving 'SIGTERM', escalating to "
            "'SIGKILL'\n"
            "[ERROR] [component_container_isolated-1]: process has died [pid 1123, exit code "
            "-9, cmd '/opt/ros/humble/lib/rclcpp_components/component_container_isolated "
            "--ros-args --log-level info --ros-args -r __node:=nav2_container'].\n",
        )

        with pytest.raises(RuntimeError) as excinfo:
            _wait_for_nav2_active(self._proc(1), log, self.BOTH_MANAGERS, 30, {})

        first, pointer, tail = str(excinfo.value).split("\n")[:3]
        assert first == (
            "The ros2 launch process that starts Nav2 raised an exception during the bringup, "
            "shut down and exited with code 1. After the exception, Nav2's container "
            "component_container_isolated (pid 1123) died of signal SIGKILL (exit code -9). The "
            "launch's exception: argument of type 'NoneType' is not iterable"
        )
        assert pointer == "Nav2's log is nav2_container.log in the replay bundle."
        assert tail == "Nav2 output tail:"

    def test_a_container_that_died_is_named_with_its_signal(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        """GraphicsMagick's abort line, the container's death, then launch's exit 0."""
        log = self._log(
            tmp_path,
            clock,
            "[component_container_isolated-1] [INFO] [1791669782.260241051] "
            "[planner_server]: Planner Server has GridBased  planners available.\n"
            "[component_container_isolated-1] Magick: abort due to signal 11 (SIGSEGV) "
            '"Segmentation Fault"...\n'
            "[ERROR] [component_container_isolated-1]: process has died [pid 319121, exit "
            "code -6, cmd '/opt/ros/humble/lib/rclcpp_components/component_container_isolated "
            "--ros-args --log-level info --ros-args -r __node:=nav2_container --params-file "
            "/tmp/launch_params_6yh83f7h --params-file /tmp/launch_params_2mpp1w0t -r /tf:=tf "
            "-r /tf_static:=tf_static'].\n",
        )

        with pytest.raises(RuntimeError) as excinfo:
            _wait_for_nav2_active(self._proc(0), log, self.BOTH_MANAGERS, 30, {})

        first, pointer, tail = str(excinfo.value).split("\n")[:3]
        assert first == (
            "Nav2's container component_container_isolated (pid 319121) died of signal SIGABRT "
            "(exit code -6) during the bringup after GraphicsMagick's process-wide signal "
            "handler caught SIGSEGV in a thread it does not name, and the launch exited with "
            "code 0"
        )
        assert pointer == "Nav2's log is nav2_container.log in the replay bundle."
        assert tail == "Nav2 output tail:"

    def test_an_aborted_bringup_ends_the_wait_at_once(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _aborted_bringup_lines())

        with pytest.raises(Nav2BringupAbortedError) as excinfo:
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})

        text = str(excinfo.value)
        assert text.split("\n")[0] == _ABORT_FIRST_LINE
        assert text.endswith("Failed to bring up all requested nodes. Aborting bringup.")
        assert clock.sleeps == []
        mock_run.assert_not_called()

    def test_an_abort_on_the_runs_inputs_is_a_config_error(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _aborted_bringup_lines())

        with pytest.raises(Nav2BringupAbortedError) as excinfo:
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})

        assert excinfo.value.resource_failure is None
        assert excinfo.value.error_kind == "config"

    def test_an_abort_on_a_resource_limit_is_the_hosts(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _resource_abort_lines())

        with pytest.raises(Nav2BringupAbortedError) as excinfo:
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})

        assert excinfo.value.resource_failure == _RESOURCE_FAILURE
        assert excinfo.value.error_kind == "infrastructure"
        assert str(excinfo.value).split("\n")[0] == (
            f"Nav2 aborted its bringup. First error in nav2_container.log: {_RESOURCE_FAILURE}"
        )

    def test_an_abort_after_a_missed_heartbeat_is_the_hosts(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _heartbeat_abort_lines())

        with pytest.raises(Nav2BringupAbortedError) as excinfo:
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})

        loss = excinfo.value.heartbeat_loss
        assert loss is not None
        assert (loss.manager, loss.node, loss.timeout_ms, loss.count) == (
            _LOCALIZATION,
            "amcl",
            4000,
            1,
        )
        assert loss.line == f"{_LOCALIZATION}: {_HEARTBEAT_LOST_LINE}"
        assert excinfo.value.resource_failure is None
        assert excinfo.value.error_kind == "infrastructure"
        assert str(excinfo.value).split("\n")[0] == (
            f"Nav2 aborted its bringup. First error in nav2_container.log: {_LOCALIZATION}: "
            f"{_HEARTBEAT_LOST_LINE}"
        )

    def test_a_resource_failure_after_another_error_is_quoted_too(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        earlier = (
            "[component_container_isolated-1] [ERROR] [1789673670.1] "
            "[local_costmap.local_costmap]: KeepoutFilter: Failed to get costmap frame (odom) "
            "transformation to mask frame (map) with error\n"
        )
        log = self._log(tmp_path, clock, _resource_abort_lines(before=earlier))

        with pytest.raises(Nav2BringupAbortedError) as excinfo:
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})

        assert excinfo.value.error_kind == "infrastructure"
        first = str(excinfo.value).split("\n")[0]
        assert "First error in nav2_container.log: local_costmap.local_costmap: " in first
        assert first.endswith(f". Nav2 also logged a resource failure: {_RESOURCE_FAILURE}")

    def test_an_abort_logged_during_the_wait_ends_it(
        self, mock_run: MagicMock, clock: _Clock, tmp_path: Path
    ) -> None:
        log = self._log(tmp_path, clock, _manager_active_line(_LOCALIZATION))
        clock.writes = [(3.0, _aborted_bringup_lines(_NAVIGATION))]

        with pytest.raises(Nav2BringupAbortedError, match="Nav2 aborted its bringup"):
            _wait_for_nav2_active(self._proc(), log, self.BOTH_MANAGERS, 300, {})
        assert clock.now == pytest.approx(3.0, abs=0.25)


class TestKillNav2:
    """Verify the Nav2 teardown signals the launch's process group."""

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_clean_termination(self, mock_killpg: MagicMock) -> None:
        mock_proc = MagicMock()
        mock_proc.pid = 42
        mock_proc.wait.return_value = 0

        kill_nav2(mock_proc)

        mock_killpg.assert_called_once_with(42, signal.SIGTERM)
        mock_proc.wait.assert_called()

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_sigkill_on_timeout(self, mock_killpg: MagicMock) -> None:
        mock_proc = MagicMock()
        mock_proc.pid = 42
        mock_proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="nav2", timeout=10),
            0,
        ]

        kill_nav2(mock_proc)

        assert [c.args for c in mock_killpg.call_args_list] == [
            (42, signal.SIGTERM),
            (42, signal.SIGKILL),
        ]

    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.process_group.os.killpg")
    def test_scoped_to_own_group_no_name_based_pkill(
        self, mock_killpg: MagicMock, mock_run: MagicMock
    ) -> None:
        # Scoped to the launch's own process group. A name-based pkill would
        # also kill a concurrent worker's Nav2 nodes.
        mock_proc = MagicMock()
        mock_proc.pid = 42
        mock_proc.wait.return_value = 0

        kill_nav2(mock_proc)

        mock_run.assert_not_called()
        assert mock_killpg.call_args[0][0] == 42


_TF_STATIC_TREE: str = "transforms:\n- header:\n"


def _tf_static_reader(*polls: object, returncode: int = 0) -> MagicMock:
    """Return a mock reader whose timed polls return or raise *polls* in turn."""
    reader = MagicMock(returncode=returncode)
    timed = iter(polls)

    def communicate(timeout: float | None = None) -> tuple[str, None]:
        if timeout is None:
            return ("", None)
        poll = next(timed)
        if isinstance(poll, BaseException):
            raise poll
        return (str(poll), None)

    reader.communicate.side_effect = communicate
    return reader


def _no_tree_yet() -> subprocess.TimeoutExpired:
    return subprocess.TimeoutExpired(cmd="ros2", timeout=0.5)


class TestTfStaticReader:
    """Verify the /tf_static reader's command and process."""

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_reads_the_latched_tree_in_the_run_session(self, mock_popen: MagicMock) -> None:
        _start_tf_static_reader()

        echo_cmd = mock_popen.call_args[0][0]
        assert "/tf_static" in echo_cmd
        assert "--once" in echo_cmd
        assert echo_cmd[echo_cmd.index("--qos-durability") + 1] == "transient_local"
        # A best-effort reader is served no latched message, so both flags ship.
        assert echo_cmd[echo_cmd.index("--qos-reliability") + 1] == "reliable"
        assert "tf2_msgs/msg/TFMessage" in echo_cmd
        # The reader makes its own node, so it starts no ros2 daemon.
        assert "--no-daemon" in echo_cmd
        assert mock_popen.call_args.kwargs["stdout"] is subprocess.PIPE
        assert "start_new_session" not in mock_popen.call_args.kwargs

    @patch("simsentry.adapters.nav2.subprocess.Popen", side_effect=FileNotFoundError)
    def test_missing_ros2_is_named(self, mock_popen: MagicMock) -> None:
        with pytest.raises(RuntimeError, match="'ros2' not found on PATH"):
            _start_tf_static_reader()


class TestLaunchRobotStatePublisher:
    """Verify robot_state_publisher launch with mocked subprocess (profile-based)."""

    @pytest.fixture(autouse=True)
    def tf_static_reader(self):
        """Patch the /tf_static reader, which reads the tree on its first poll."""
        with patch(
            "simsentry.adapters.nav2._start_tf_static_reader",
            side_effect=lambda: _tf_static_reader(_TF_STATIC_TREE),
        ) as start:
            yield start

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_success(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")
        work = tmp_path / "work"

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 4444
        mock_popen.return_value = mock_proc

        proc = launch_robot_state_publisher(
            _profile_with_urdf(urdf),
            timeout_s=30,
            work_dir=work,
        )

        assert proc is mock_proc
        cmd = mock_popen.call_args[0][0]
        assert "robot_state_publisher" in cmd
        assert "--params-file" in cmd
        # Detached so teardown can killpg the ros2-run wrapper and its node.
        assert mock_popen.call_args.kwargs["start_new_session"] is True
        # Output captured beside the params file, never left in an unread PIPE.
        assert mock_popen.call_args.kwargs["stderr"] is subprocess.STDOUT
        assert (work / "robot_state_publisher.log").is_file()

        import yaml

        params = yaml.safe_load((work / "rsp_params.yaml").read_text())
        rsp = params["robot_state_publisher"]["ros__parameters"]
        assert rsp["use_sim_time"] is True
        assert "base_link" in rsp["robot_description"]

        # The phase ends on the tree a reader received, not on a fixed wait.
        tf_static_reader.assert_called_once()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_namespace_stripped(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot><link name='${namespace}base_link'/></robot>")
        work = tmp_path / "work"

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 4444
        mock_popen.return_value = mock_proc

        launch_robot_state_publisher(_profile_with_urdf(urdf), timeout_s=30, work_dir=work)

        import yaml

        params = yaml.safe_load((work / "rsp_params.yaml").read_text())
        desc = params["robot_state_publisher"]["ros__parameters"]["robot_description"]
        assert "${namespace}" not in desc
        assert "base_link" in desc

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_immediate_exit_raises(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot/>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1
        mock_proc.returncode = 1

        def crash_into_log(cmd, **kwargs):
            kwargs["stdout"].write("error msg\n")
            return mock_proc

        mock_popen.side_effect = crash_into_log

        # The crash detail is read back from the on-disk log.
        with pytest.raises(
            RuntimeError, match=r"(?s)exited with code 1 before its /tf_static was read.*error msg"
        ):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf),
                timeout_s=30,
                work_dir=tmp_path / "work",
            )

    @patch("simsentry.adapters.nav2.kill_robot_state_publisher")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_exit_while_a_reader_runs_kills_the_reader(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        mock_kill: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.side_effect = [None, 1, 1]
        mock_proc.returncode = 1
        mock_popen.return_value = mock_proc
        reader = _tf_static_reader(_no_tree_yet())
        tf_static_reader.side_effect = None
        tf_static_reader.return_value = reader

        with pytest.raises(RuntimeError, match="exited with code 1 before its /tf_static was read"):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf), timeout_s=30, work_dir=tmp_path / "work"
            )

        reader.kill.assert_called_once()
        mock_kill.assert_not_called()

    def test_missing_urdf_file_raises(self, tmp_path: pytest.TempPathFactory) -> None:
        """If the profile's urdf_path is not on disk, raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="URDF not found"):
            launch_robot_state_publisher(
                _profile_with_urdf(tmp_path / "nonexistent.urdf"),
                timeout_s=30,
            )

    def test_profile_without_gazebo_asset_raises(self) -> None:
        prof = RobotProfile(model_name="isaac_only")
        with pytest.raises(ValueError, match="no Gazebo URDF"):
            launch_robot_state_publisher(prof, timeout_s=30)

    def test_profile_with_sdf_only_raises(self) -> None:
        prof = RobotProfile(
            model_name="sdf_only",
            gazebo_asset=GazeboAssetConfig(sdf_path=Path("/foo.sdf")),
        )
        with pytest.raises(ValueError, match="no Gazebo URDF"):
            launch_robot_state_publisher(prof, timeout_s=30)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.kill_robot_state_publisher")
    def test_keyboard_interrupt_kills_subprocess(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 4444
        mock_popen.return_value = mock_proc

        reader = _tf_static_reader(KeyboardInterrupt())
        tf_static_reader.side_effect = None
        tf_static_reader.return_value = reader

        with pytest.raises(KeyboardInterrupt):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf),
                timeout_s=30,
                work_dir=tmp_path / "work",
            )

        mock_kill.assert_called_once_with(mock_proc)
        reader.kill.assert_called_once()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_slow_reader_is_left_to_read(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """A reader that has not read the tree yet keeps running until it does."""
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc
        reader = _tf_static_reader(*[_no_tree_yet()] * 20, _TF_STATIC_TREE)
        tf_static_reader.side_effect = None
        tf_static_reader.return_value = reader

        proc = launch_robot_state_publisher(
            _profile_with_urdf(urdf), timeout_s=30, work_dir=tmp_path / "work"
        )

        assert proc is mock_proc
        tf_static_reader.assert_called_once()
        reader.kill.assert_not_called()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_reader_that_exits_without_the_tree_is_started_again(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc
        tf_static_reader.side_effect = [
            _tf_static_reader("", returncode=1),
            _tf_static_reader(_TF_STATIC_TREE),
        ]

        proc = launch_robot_state_publisher(
            _profile_with_urdf(urdf), timeout_s=30, work_dir=tmp_path / "work"
        )

        assert proc is mock_proc
        assert tf_static_reader.call_count == 2

    @patch("simsentry.adapters.nav2.kill_robot_state_publisher")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_publisher_that_dies_after_publishing_is_named(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        mock_kill: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """The tree is latched, so a publisher that sends it and dies is still caught."""
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        # Alive while the tree is read, gone when the crash window closes.
        mock_proc.poll.side_effect = [None, -9, -9]
        mock_proc.returncode = -9
        mock_popen.return_value = mock_proc

        with pytest.raises(
            RuntimeError, match="exited with code -9 just after publishing /tf_static"
        ):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf), timeout_s=30, work_dir=tmp_path / "work"
            )

    @patch("simsentry.adapters.nav2.kill_robot_state_publisher")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_no_static_tree_names_the_publisher(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        mock_monotonic: MagicMock,
        mock_kill: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """A publisher that stays up but whose tree is never read fails its own phase."""
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        def log_and_run(cmd, **kwargs):
            kwargs["stdout"].write("waiting for robot_description\n")
            return mock_proc

        mock_popen.side_effect = log_and_run
        mock_monotonic.side_effect = [0.0, 0.0, 1.0, 99.0]
        reader = _tf_static_reader(_no_tree_yet(), _no_tree_yet())
        tf_static_reader.side_effect = None
        tf_static_reader.return_value = reader

        with pytest.raises(
            RuntimeError,
            match=(
                r"(?s)robot_state_publisher's transform tree was not read from /tf_static "
                r"within 15s while the publisher kept running.*robot_description"
            ),
        ):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf), timeout_s=15, work_dir=tmp_path / "work"
            )

        mock_kill.assert_called_once_with(mock_proc)
        reader.kill.assert_called_once()

    @patch("simsentry.adapters.nav2.kill_robot_state_publisher")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_the_wait_lasts_the_time_it_is_given(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        mock_monotonic: MagicMock,
        mock_kill: MagicMock,
        tf_static_reader: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """One reader runs for the whole wait, however long the caller gives it."""
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot name='waffle'><link name='base_link'/></robot>")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc
        mock_monotonic.side_effect = [0.0, 0.0, 20.0, 599.0, 601.0]
        reader = _tf_static_reader(*[_no_tree_yet()] * 3)
        tf_static_reader.side_effect = None
        tf_static_reader.return_value = reader

        with pytest.raises(RuntimeError, match="not read from /tf_static within 600s"):
            launch_robot_state_publisher(
                _profile_with_urdf(urdf), work_dir=tmp_path / "work", timeout_s=600
            )

        tf_static_reader.assert_called_once()
        assert reader.communicate.call_args_list[0].kwargs["timeout"] == 0.5
        assert reader.communicate.call_args_list[-1].kwargs == {}

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_work_dir_created(
        self,
        mock_popen: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        urdf = tmp_path / "waffle.urdf"
        urdf.write_text("<robot/>")
        work = tmp_path / "deep" / "nested" / "work"

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 6666
        mock_popen.return_value = mock_proc

        launch_robot_state_publisher(_profile_with_urdf(urdf), timeout_s=30, work_dir=work)

        assert work.is_dir()
        assert (work / "rsp_params.yaml").is_file()


class TestKillRobotStatePublisher:
    """Verify robot_state_publisher teardown signals its process group."""

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_clean_termination(self, mock_killpg: MagicMock) -> None:
        mock_proc = MagicMock()
        mock_proc.pid = 4444
        mock_proc.wait.return_value = 0

        kill_robot_state_publisher(mock_proc)

        mock_killpg.assert_called_once_with(4444, signal.SIGTERM)
        mock_proc.wait.assert_called()

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_group_cleaned_even_if_leader_exited(self, mock_killpg: MagicMock) -> None:
        # A crashed ros2-run wrapper can orphan its node, so teardown SIGTERMs
        # the whole group instead of checking poll() first.
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 0  # leader already dead
        mock_proc.pid = 4444
        mock_proc.wait.return_value = 0

        kill_robot_state_publisher(mock_proc)

        mock_killpg.assert_called_once_with(4444, signal.SIGTERM)

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_sigkill_on_timeout(self, mock_killpg: MagicMock) -> None:
        mock_proc = MagicMock()
        mock_proc.pid = 4444
        mock_proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="rsp", timeout=5),
            0,
        ]

        kill_robot_state_publisher(mock_proc)

        assert [c.args for c in mock_killpg.call_args_list] == [
            (4444, signal.SIGTERM),
            (4444, signal.SIGKILL),
        ]


class TestLaunchNav2Inputs:
    """Verify the params and behavior tree files the Nav2 launch receives."""

    def test_missing_params_file_raises(self, tmp_path: Path) -> None:
        """If params_file points to a non-existent file, raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Custom Nav2 params file not found"):
            launch_nav2(
                map_yaml=_map_yaml(tmp_path),
                params_file=Path("/nonexistent/nav2_params.yaml"),
                timeout_s=5,
            )

    def test_missing_bt_xml_file_raises(self, tmp_path: Path) -> None:
        """If bt_xml_file points to a non-existent file, raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Custom behavior tree XML not found"):
            launch_nav2(
                map_yaml=_map_yaml(tmp_path), bt_xml_file=Path("/nonexistent/bt.xml"), timeout_s=5
            )

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_params_file_appended_map_mode(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: pytest.TempPathFactory,
    ) -> None:
        """The params_file is appended to the bringup_launch command."""
        map_file = tmp_path / "test_map.yaml"
        map_file.write_text("image: test.pgm\n")
        params = tmp_path / "nav2_params.yaml"
        params.write_text("controller_server:\n")

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 104
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            use_sim_time=True,
            map_yaml=map_file,
            params_file=params,
            timeout_s=30,
        )

        launch_cmd = mock_popen.call_args[0][0]
        assert launch_cmd[:3] == ["ros2", "launch", str(NAV2_LAUNCH_FILE)]
        assert f"params_file:={params}" in launch_cmd

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_bt_xml_written_into_merged_params_map_mode(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """The bt_xml_file reaches bt_navigator through the params tree."""
        import yaml

        default = tmp_path / "nav2_default.yaml"
        default.write_text(
            yaml.dump({"bt_navigator": {"ros__parameters": {"bt_loop_duration": 10}}}),
            encoding="utf-8",
        )
        mock_resolve_default.return_value = default
        map_file = tmp_path / "test_map.yaml"
        map_file.write_text("image: test.pgm\n")
        bt_file = tmp_path / "my_bt.xml"
        bt_file.write_text("<root/>")
        work = tmp_path / "work"

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 101
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            use_sim_time=True,
            map_yaml=map_file,
            bt_xml_file=bt_file,
            work_dir=work,
            timeout_s=30,
        )

        merged_path = work / "nav2_params_merged.yaml"
        bt_params = yaml.safe_load(merged_path.read_text(encoding="utf-8"))["bt_navigator"][
            "ros__parameters"
        ]
        assert bt_params["default_nav_to_pose_bt_xml"] == str(bt_file.resolve())
        assert bt_params["bt_loop_duration"] == 10

        launch_cmd = mock_popen.call_args[0][0]
        assert launch_cmd[:3] == ["ros2", "launch", str(NAV2_LAUNCH_FILE)]
        assert f"params_file:={merged_path}" in launch_cmd
        assert not any("default_bt_xml_filename" in arg for arg in launch_cmd)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_user_params_and_bt_merge_into_one_file(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """The user's params file is the merge base for the behavior tree key."""
        import yaml

        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            yaml.dump({"controller_server": {"ros__parameters": {"controller_frequency": 5.0}}}),
            encoding="utf-8",
        )
        bt_file = tmp_path / "my_bt.xml"
        bt_file.write_text("<root/>")
        work = tmp_path / "work"

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 102
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            params_file=params,
            bt_xml_file=bt_file,
            work_dir=work,
            timeout_s=30,
        )

        merged_path = work / "nav2_params_merged.yaml"
        merged = yaml.safe_load(merged_path.read_text(encoding="utf-8"))
        assert merged["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"] == str(
            bt_file.resolve()
        )
        assert merged["controller_server"]["ros__parameters"]["controller_frequency"] == 5.0

        launch_cmd = mock_popen.call_args[0][0]
        assert f"params_file:={merged_path}" in launch_cmd
        assert not any(f"params_file:={params}" == arg for arg in launch_cmd)
        assert not any("default_bt_xml_filename" in arg for arg in launch_cmd)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_no_params_no_bt_unchanged(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Without params_file or bt_xml_file the command is unchanged."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 103
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(map_yaml=_map_yaml(tmp_path), use_sim_time=True, timeout_s=30)

        launch_cmd = mock_popen.call_args[0][0]
        assert not any("params_file" in arg for arg in launch_cmd)
        assert not any("default_bt_xml_filename" in arg for arg in launch_cmd)


class TestLaunchNav2InitialPose:
    """Verify the ``initial_pose`` param triggers a deep-merged params YAML."""

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_initial_pose_builds_merged_params_from_default(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """No user params_file → merge against nav2_bringup default."""
        import yaml

        # Stand in for /opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml.
        default = tmp_path / "nav2_default.yaml"
        default.write_text(
            yaml.dump(
                {
                    "controller_server": {"ros__parameters": {"controller_frequency": 20.0}},
                    "amcl": {"ros__parameters": {"max_particles": 2000}},
                }
            ),
            encoding="utf-8",
        )
        mock_resolve_default.return_value = default

        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 200
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            initial_pose=(1.5, 2.5, 0.7),
            work_dir=work,
            timeout_s=30,
        )

        merged_path = work / "nav2_params_merged.yaml"
        assert merged_path.is_file()

        merged = yaml.safe_load(merged_path.read_text(encoding="utf-8"))
        amcl = merged["amcl"]["ros__parameters"]
        assert amcl["set_initial_pose"] is True
        assert amcl["initial_pose"] == {"x": 1.5, "y": 2.5, "z": 0.0, "yaw": 0.7}
        # Existing leaves from the base survive the merge.
        assert amcl["max_particles"] == 2000
        assert merged["controller_server"]["ros__parameters"]["controller_frequency"] == 20.0

        launch_cmd = mock_popen.call_args[0][0]
        assert f"params_file:={merged_path}" in launch_cmd
        # The original default file is NOT used directly; only the merged copy is.
        assert not any(f"params_file:={default}" == arg for arg in launch_cmd)
        # The merged file is what the launch received, so it is the copy kept.
        assert (work / "nav2_params.yaml").read_bytes() == merged_path.read_bytes()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_initial_pose_merges_with_user_params_file(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """User-supplied params_file is the merge base; defaults are NOT consulted."""
        import yaml

        user_params = tmp_path / "user_nav2.yaml"
        user_params.write_text(
            yaml.dump(
                {
                    "controller_server": {"ros__parameters": {"controller_frequency": 5.0}},
                }
            ),
            encoding="utf-8",
        )

        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 201
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            params_file=user_params,
            initial_pose=(-3.0, 4.0, -1.5),
            work_dir=work,
            timeout_s=30,
        )

        # The default-resolver must not be called when the user supplied a base.
        mock_resolve_default.assert_not_called()

        merged_path = work / "nav2_params_merged.yaml"
        merged = yaml.safe_load(merged_path.read_text(encoding="utf-8"))
        # User's controller_frequency survives; this confirms user file was the base.
        assert merged["controller_server"]["ros__parameters"]["controller_frequency"] == 5.0
        assert merged["amcl"]["ros__parameters"]["set_initial_pose"] is True
        assert merged["amcl"]["ros__parameters"]["initial_pose"] == {
            "x": -3.0,
            "y": 4.0,
            "z": 0.0,
            "yaw": -1.5,
        }

        launch_cmd = mock_popen.call_args[0][0]
        assert f"params_file:={merged_path}" in launch_cmd

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_amcl_base_frame_id_override(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """``amcl_base_frame_id`` overrides AMCL's default ``base_footprint``."""
        import yaml

        default = tmp_path / "nav2_default.yaml"
        default.write_text(
            yaml.dump(
                {
                    "amcl": {"ros__parameters": {"base_frame_id": "base_footprint"}},
                }
            ),
            encoding="utf-8",
        )
        mock_resolve_default.return_value = default

        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 203
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            initial_pose=(0.0, 0.0, 0.0),
            amcl_base_frame_id="base_link",
            work_dir=work,
            timeout_s=30,
        )

        merged = yaml.safe_load((work / "nav2_params_merged.yaml").read_text(encoding="utf-8"))
        assert merged["amcl"]["ros__parameters"]["base_frame_id"] == "base_link"
        # The same override must reach ``collision_monitor``. Otherwise its
        # TF lookup against ``scan`` (frame ``base_link``) fails silently,
        # every ``cmd_vel`` is dropped, and the controller's velocity
        # commands never get past the smoother.
        assert merged["collision_monitor"]["ros__parameters"]["base_frame_id"] == "base_link"

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_amcl_base_frame_id_ignored_without_initial_pose(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """``amcl_base_frame_id`` alone (no ``initial_pose``) is a no-op."""
        work = tmp_path / "work"
        stock = tmp_path / "stock_nav2.yaml"
        stock.write_text("amcl:\n  ros__parameters: {}\n", encoding="utf-8")
        mock_resolve_default.return_value = stock
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 204
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            amcl_base_frame_id="base_link",
            work_dir=work,
            timeout_s=30,
        )

        assert not (work / "nav2_params_merged.yaml").exists()
        # The launch received the stock defaults, so they are the copy kept.
        assert (work / "nav2_params.yaml").read_text(encoding="utf-8") == stock.read_text(
            encoding="utf-8"
        )

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_no_initial_pose_does_not_merge(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Without ``initial_pose`` the merged YAML is never written (gazebo path)."""
        user_params = tmp_path / "user_nav2.yaml"
        user_params.write_text("controller_server:\n", encoding="utf-8")

        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 202
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            params_file=user_params,
            work_dir=work,
            timeout_s=30,
        )

        mock_resolve_default.assert_not_called()
        assert not (work / "nav2_params_merged.yaml").exists()
        assert (work / "nav2_params.yaml").read_text(encoding="utf-8") == "controller_server:\n"

        launch_cmd = mock_popen.call_args[0][0]
        # The user's params_file is passed through verbatim.
        assert f"params_file:={user_params}" in launch_cmd

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_unlocated_stock_params_leave_no_copy(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Stock defaults the host cannot locate launch without a kept copy, with a warning.

        The suite-wide fixture hides nav2_bringup, which is this test's premise.
        """
        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 205
        _launch_logs_active(mock_popen, mock_proc)

        with caplog.at_level("WARNING", logger="simsentry.adapters.nav2"):
            launch_nav2(
                map_yaml=_map_yaml(tmp_path), use_sim_time=True, work_dir=work, timeout_s=30
            )

        assert not (work / "nav2_params.yaml").exists()
        assert "no nav2_params.yaml kept" in caplog.text
        launch_cmd = mock_popen.call_args[0][0]
        assert not any(arg.startswith("params_file:=") for arg in launch_cmd)


class TestLaunchNav2DaemonReset:
    """``ros2 daemon stop && start`` runs only when ``initial_pose`` is set.

    The daemon reset guards against a stale lifecycle cache left by a
    crashed run. The Gazebo path runs in a fresh container, so
    ``initial_pose is not None`` stands in for "this is the Isaac path".
    """

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_daemon_reset_called_when_initial_pose_set(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        import yaml

        default = tmp_path / "nav2_default.yaml"
        default.write_text(
            yaml.dump({"amcl": {"ros__parameters": {}}}),
            encoding="utf-8",
        )
        mock_resolve_default.return_value = default

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            initial_pose=(0.0, 0.0, 0.0),
            work_dir=tmp_path / "work",
            timeout_s=30,
        )

        run_calls = [list(c.args[0]) for c in mock_run.call_args_list]
        assert ["ros2", "daemon", "stop"] in run_calls
        assert ["ros2", "daemon", "start"] in run_calls
        # Order: stop comes before start.
        stop_idx = run_calls.index(["ros2", "daemon", "stop"])
        start_idx = run_calls.index(["ros2", "daemon", "start"])
        assert stop_idx < start_idx

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_a_launch_that_uses_no_daemon_leaves_it_alone(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        import yaml

        default = tmp_path / "nav2_default.yaml"
        default.write_text(yaml.dump({"amcl": {"ros__parameters": {}}}), encoding="utf-8")
        mock_resolve_default.return_value = default
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            initial_pose=(0.0, 0.0, 0.0),
            work_dir=tmp_path / "work",
            timeout_s=30,
            use_daemon=False,
        )

        mock_run.assert_not_called()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_daemon_reset_skipped_without_initial_pose(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc)

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            work_dir=tmp_path / "work",
            timeout_s=30,
        )

        run_calls = [list(c.args[0]) for c in mock_run.call_args_list]
        assert ["ros2", "daemon", "stop"] not in run_calls
        assert ["ros2", "daemon", "start"] not in run_calls

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_daemon_reset_swallows_failures(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Missing ros2 binary or daemon timeout must not break Nav2 launch."""
        import yaml

        default = tmp_path / "nav2_default.yaml"
        default.write_text(
            yaml.dump({"amcl": {"ros__parameters": {}}}),
            encoding="utf-8",
        )
        mock_resolve_default.return_value = default

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc)

        def _run_side_effect(cmd, *args, **kwargs):
            if cmd[:3] == ["ros2", "daemon", "stop"]:
                raise FileNotFoundError("ros2")
            if cmd[:3] == ["ros2", "daemon", "start"]:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=10)
            return MagicMock(returncode=0)

        mock_run.side_effect = _run_side_effect

        # Must not raise: a failed daemon reset is ignored.
        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            initial_pose=(1.0, 1.0, 0.0),
            work_dir=tmp_path / "work",
            timeout_s=30,
        )


class TestLaunchNav2ContainerLog:
    """A Nav2 activation timeout must report the tail of the container log.

    ``ros2 launch`` merges component-container output into its own stdout,
    so the on-disk ``nav2_container.log`` holds both launch diagnostics and
    the output of the lifecycle nodes it hosts.
    """

    @patch("simsentry.adapters.nav2.kill_nav2")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_timeout_includes_log_tail_in_runtime_error(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_kill: MagicMock,
        clock: _Clock,
        tmp_path: Path,
    ) -> None:
        log_payload = (
            "[component_container_isolated-1] [INFO] launching\n"
            "[component_container_isolated-1] [ERROR] local_costmap: Timed out\n"
            "[component_container_isolated-1] [ERROR] configuring failed\n"
        )

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.side_effect = lambda *args, **kwargs: (
            kwargs["stdout"].write(log_payload),
            kwargs["stdout"].flush(),
            mock_proc,
        )[-1]

        # Lifecycle queries return inactive.
        mock_run.return_value = MagicMock(stdout="unknown\n", returncode=0)

        work = tmp_path / "work"
        with pytest.raises(RuntimeError) as excinfo:
            launch_nav2(map_yaml=_map_yaml(tmp_path), use_sim_time=True, timeout_s=1, work_dir=work)

        msg = str(excinfo.value)
        assert "did not reach 'active'" in msg
        assert "Nav2's log is nav2_container.log in the replay bundle" in msg
        assert str(work) not in msg
        assert "Nav2 output tail" in msg
        assert "local_costmap: Timed out" in msg
        assert "configuring failed" in msg
        # kill_nav2 is called with the launched proc. The outer
        # ``except BaseException`` kills again while ``proc.poll()`` still
        # reports None, which the mock cannot avoid, so this does not assert
        # a single call.
        assert mock_kill.call_count >= 1
        for call in mock_kill.call_args_list:
            assert call.args == (mock_proc,)
        # The log file is created in work_dir and contains what Popen
        # was handed.
        log_path = work / "nav2_container.log"
        assert log_path.is_file()
        assert "configuring failed" in log_path.read_text(encoding="utf-8")

    @patch("simsentry.adapters.nav2.kill_nav2")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_timeout_with_empty_log_renders_placeholder(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_kill: MagicMock,
        clock: _Clock,
        tmp_path: Path,
    ) -> None:
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc
        mock_run.return_value = MagicMock(stdout="unknown\n", returncode=0)

        with pytest.raises(RuntimeError) as excinfo:
            launch_nav2(
                map_yaml=_map_yaml(tmp_path),
                use_sim_time=True,
                timeout_s=1,
                work_dir=tmp_path / "work",
            )

        # Empty log renders an explicit placeholder instead of a bare line.
        assert "(empty)" in str(excinfo.value)

    @patch("simsentry.adapters.nav2.kill_nav2")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_launch_routes_stdout_stderr_to_log_file(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        mock_kill: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Popen gets the log file and stderr=STDOUT, and the parent closes its handle."""
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        _launch_logs_active(mock_popen, mock_proc)

        work = tmp_path / "work"
        launch_nav2(map_yaml=_map_yaml(tmp_path), use_sim_time=True, timeout_s=30, work_dir=work)

        call_kwargs = mock_popen.call_args.kwargs
        # stdout must be a file object pointing at the log file, released
        # once the child holds its own descriptor.
        assert hasattr(call_kwargs["stdout"], "write")
        assert call_kwargs["stdout"].closed
        assert call_kwargs["stderr"] == subprocess.STDOUT
        # Detached into its own session so teardown can killpg the node tree.
        assert call_kwargs["start_new_session"] is True
        assert (work / "nav2_container.log").is_file()


class TestBuildProfileOverlayParams:
    """Robot-profile Nav2 overlay merges onto stock nav2_bringup defaults."""

    def _write(self, path: Path, data: dict) -> None:
        import yaml as _yaml

        path.write_text(_yaml.dump(data), encoding="utf-8")

    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_overlay_wins_at_leaves_and_base_survives_elsewhere(
        self,
        mock_resolve_default: MagicMock,
        tmp_path: Path,
    ) -> None:
        import yaml as _yaml

        default = tmp_path / "stock.yaml"
        self._write(
            default,
            {
                "controller_server": {
                    "ros__parameters": {
                        "controller_frequency": 20.0,
                        "failure_tolerance": 0.3,
                    }
                },
                "local_costmap": {
                    "local_costmap": {
                        "ros__parameters": {
                            "robot_radius": 0.22,
                            "inflation_layer": {"inflation_radius": 0.70},
                        }
                    }
                },
            },
        )
        mock_resolve_default.return_value = default

        overlay = tmp_path / "carter.yaml"
        self._write(
            overlay,
            {
                "controller_server": {"ros__parameters": {"failure_tolerance": 1.0}},
                "local_costmap": {
                    "local_costmap": {
                        "ros__parameters": {
                            "robot_radius": 0.35,
                            "inflation_layer": {"inflation_radius": 0.55},
                        }
                    }
                },
            },
        )

        out = tmp_path / "out.yaml"
        result = _build_profile_overlay_params(overlay, out)

        assert result == out
        merged = _yaml.safe_load(out.read_text(encoding="utf-8"))
        # Overlay leaves win.
        assert merged["controller_server"]["ros__parameters"]["failure_tolerance"] == 1.0
        assert merged["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"] == 0.35
        assert (
            merged["local_costmap"]["local_costmap"]["ros__parameters"]["inflation_layer"][
                "inflation_radius"
            ]
            == 0.55
        )
        # Base leaves outside the overlay survive.
        assert merged["controller_server"]["ros__parameters"]["controller_frequency"] == 20.0

    def test_missing_overlay_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Nav2 params overlay not found"):
            _build_profile_overlay_params(tmp_path / "nope.yaml", tmp_path / "out.yaml")


class TestBuildRunNav2ParamsTopics:
    """The merged params keep every topic name the base file holds."""

    def test_absolute_topics_are_kept(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(
            "controller_server:\n  ros__parameters:\n    odom_topic: /odom\n",
            encoding="utf-8",
        )
        import yaml

        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(1.0, 2.0, 0.0))
        data = yaml.safe_load(out.read_text())
        assert data["controller_server"]["ros__parameters"]["odom_topic"] == "/odom"
        assert data["amcl"]["ros__parameters"]["set_initial_pose"] is True


class TestBuildRunNav2ParamsBehaviorTree:
    """``bt_xml_file`` becomes ``bt_navigator``'s navigate_to_pose tree."""

    @staticmethod
    def _bt_params(path: Path) -> dict:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data.get("bt_navigator", {}).get("ros__parameters", {})

    def test_writes_the_absolute_path(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text("amcl:\n  ros__parameters:\n    max_particles: 2000\n", encoding="utf-8")
        bt = tmp_path / "trees" / "nav_bt.xml"
        bt.parent.mkdir()
        bt.write_text("<root/>", encoding="utf-8")

        out = _build_run_nav2_params(base, tmp_path / "out.yaml", bt_xml_file=bt)
        assert self._bt_params(out)["default_nav_to_pose_bt_xml"] == str(bt.resolve())

    def test_an_explicit_tree_replaces_the_base_files_key(self, tmp_path: Path) -> None:
        import yaml

        base = tmp_path / "user.yaml"
        base.write_text(
            yaml.dump(
                {
                    "bt_navigator": {
                        "ros__parameters": {
                            "default_nav_to_pose_bt_xml": "/their/tree.xml",
                            "bt_loop_duration": 10,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        bt = tmp_path / "nav_bt.xml"
        bt.write_text("<root/>", encoding="utf-8")

        out = _build_run_nav2_params(base, tmp_path / "out.yaml", bt_xml_file=bt, user_params=True)
        params = self._bt_params(out)
        assert params["default_nav_to_pose_bt_xml"] == str(bt.resolve())
        assert params["bt_loop_duration"] == 10

    def test_no_tree_leaves_the_base_alone(self, tmp_path: Path) -> None:
        import yaml

        base = tmp_path / "user.yaml"
        base.write_text(
            yaml.dump(
                {"bt_navigator": {"ros__parameters": {"default_nav_to_pose_bt_xml": "/theirs.xml"}}}
            ),
            encoding="utf-8",
        )

        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._bt_params(out)["default_nav_to_pose_bt_xml"] == "/theirs.xml"

    def test_written_without_an_initial_pose(self, tmp_path: Path) -> None:
        import yaml

        base = tmp_path / "base.yaml"
        base.write_text("amcl:\n  ros__parameters:\n    max_particles: 2000\n", encoding="utf-8")
        bt = tmp_path / "nav_bt.xml"
        bt.write_text("<root/>", encoding="utf-8")

        out = _build_run_nav2_params(base, tmp_path / "out.yaml", bt_xml_file=bt)
        assert self._bt_params(out)["default_nav_to_pose_bt_xml"] == str(bt.resolve())
        amcl = yaml.safe_load(out.read_text(encoding="utf-8"))["amcl"]["ros__parameters"]
        assert "set_initial_pose" not in amcl
        assert "initial_pose" not in amcl


class TestLaunchedBehaviorTree:
    """The tree a launched params file drives: its own key, else bt_navigator's default."""

    def _params(self, tmp_path: Path, text: str) -> Path:
        path = tmp_path / "nav2_params.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_the_named_tree(self, tmp_path: Path) -> None:
        tree = tmp_path / "custom_bt.xml"
        tree.write_text("<root/>", encoding="utf-8")
        params = self._params(
            tmp_path,
            f"bt_navigator:\n  ros__parameters:\n    default_nav_to_pose_bt_xml: {tree}\n",
        )
        assert launched_behavior_tree(params) == tree

    def test_a_named_tree_that_is_not_a_file_is_none(self, tmp_path: Path) -> None:
        params = self._params(
            tmp_path,
            "bt_navigator:\n  ros__parameters:\n    default_nav_to_pose_bt_xml: /no/such.xml\n",
        )
        assert launched_behavior_tree(params) is None

    @pytest.mark.parametrize(
        "text",
        [
            "bt_navigator:\n  ros__parameters:\n    use_sim_time: true\n",
            "bt_navigator:\n  ros__parameters:\n    default_nav_to_pose_bt_xml: ''\n",
            "amcl:\n  ros__parameters: {}\n",
            "[1, 2]\n",
            "",
        ],
    )
    def test_no_named_tree_falls_back_to_the_default(self, tmp_path: Path, text: str) -> None:
        default = tmp_path / "share" / NAV2_DEFAULT_BEHAVIOR_TREE
        with patch(
            "simsentry.adapters.nav2._resolve_nav2_default_behavior_tree", return_value=default
        ):
            assert launched_behavior_tree(self._params(tmp_path, text)) == default

    def test_an_unreadable_file_is_none(self, tmp_path: Path) -> None:
        assert launched_behavior_tree(self._params(tmp_path, "bt_navigator: [\n")) is None
        assert launched_behavior_tree(tmp_path / "missing.yaml") is None

    def test_the_default_comes_from_the_installed_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tree = tmp_path / "behavior_trees" / NAV2_DEFAULT_BEHAVIOR_TREE
        tree.parent.mkdir()
        tree.write_text("<root/>", encoding="utf-8")
        packages = types.ModuleType("ament_index_python.packages")
        packages.get_package_share_directory = lambda name: (  # type: ignore[attr-defined]
            str(tmp_path) if name == "nav2_bt_navigator" else pytest.fail(name)
        )
        packages.PackageNotFoundError = KeyError  # type: ignore[attr-defined]
        monkeypatch.setitem(
            sys.modules, "ament_index_python", types.ModuleType("ament_index_python")
        )
        monkeypatch.setitem(sys.modules, "ament_index_python.packages", packages)

        params = self._params(tmp_path, "bt_navigator: {}\n")
        assert launched_behavior_tree(params) == tree


# nav2_bringup's stock controller_server goal checker keys, on Humble 1.1.20 and Jazzy 1.3.13.
STOCK_GOAL_CHECKER_PARAMS: dict = {
    "controller_server": {
        "ros__parameters": {
            "goal_checker_plugins": ["general_goal_checker"],
            "general_goal_checker": {
                "stateful": True,
                "plugin": "nav2_controller::SimpleGoalChecker",
                "xy_goal_tolerance": 0.25,
                "yaw_goal_tolerance": 0.25,
            },
        }
    }
}


def _follow_path_tree(follow_path_attributes: str) -> str:
    """Return a behavior tree whose one ``FollowPath`` node carries the given attributes."""
    return (
        '<root><BehaviorTree ID="MainTree"><PipelineSequence>'
        f'<FollowPath path="{{path}}" controller_id="FollowPath"{follow_path_attributes}/>'
        "</PipelineSequence></BehaviorTree></root>"
    )


class TestLaunchedGoalTolerance:
    """The position tolerance of the launched goal checker, and where it was read."""

    _TWO_CHECKERS: dict = {
        "goal_checker_plugins": ["precise", "coarse"],
        "precise": {"xy_goal_tolerance": 0.1},
        "coarse": {"xy_goal_tolerance": 0.5},
    }

    @staticmethod
    def _params(tmp_path: Path, controller: dict, tree: str | None = None) -> Path:
        params: dict = {"controller_server": {"ros__parameters": controller}}
        if tree is not None:
            tree_path = tmp_path / "tree.xml"
            tree_path.write_text(tree, encoding="utf-8")
            params["bt_navigator"] = {
                "ros__parameters": {"default_nav_to_pose_bt_xml": str(tree_path)}
            }
        path = tmp_path / "nav2_params.yaml"
        path.write_text(yaml.safe_dump(params), encoding="utf-8")
        return path

    def test_the_one_listed_checker_is_read(self, tmp_path: Path) -> None:
        params = self._params(
            tmp_path,
            {
                "goal_checker_plugins": ["general_goal_checker"],
                "general_goal_checker": {"xy_goal_tolerance": 0.35, "yaw_goal_tolerance": 0.5},
            },
        )
        assert launched_goal_tolerance(params) == GoalTolerance(
            tolerance_m=0.35, source="general_goal_checker's xy_goal_tolerance"
        )

    def test_no_plugin_list_reads_nav2s_default_checker(self, tmp_path: Path) -> None:
        params = self._params(tmp_path, {"goal_checker": {"xy_goal_tolerance": 0.4}})
        assert launched_goal_tolerance(params) == GoalTolerance(
            tolerance_m=0.4, source="goal_checker's xy_goal_tolerance"
        )

    @pytest.mark.parametrize(
        "checker",
        [
            {"plugin": "nav2_controller::SimpleGoalChecker"},
            {"xy_goal_tolerance": "wide"},
            {"xy_goal_tolerance": True},
            {"xy_goal_tolerance": -0.1},
            None,
        ],
    )
    def test_a_checker_that_sets_no_tolerance_gets_nav2s_default(
        self, tmp_path: Path, checker: dict | None
    ) -> None:
        controller: dict = {"goal_checker_plugins": ["general_goal_checker"]}
        if checker is not None:
            controller["general_goal_checker"] = checker
        assert launched_goal_tolerance(self._params(tmp_path, controller)) == GoalTolerance(
            tolerance_m=NAV2_DEFAULT_XY_GOAL_TOLERANCE_M,
            source="Nav2's default xy_goal_tolerance (general_goal_checker sets none)",
        )

    def test_a_block_that_names_the_node_by_wildcard_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / "nav2_params.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "/**/controller_server": {
                        "ros__parameters": {
                            "goal_checker_plugins": ["general_goal_checker"],
                            "general_goal_checker": {"xy_goal_tolerance": 0.3},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        assert launched_goal_tolerance(path).tolerance_m == 0.3

    def test_the_checker_the_tree_names_is_read(self, tmp_path: Path) -> None:
        params = self._params(
            tmp_path, self._TWO_CHECKERS, _follow_path_tree(' goal_checker_id="precise"')
        )
        assert launched_goal_tolerance(params) == GoalTolerance(
            tolerance_m=0.1, source="precise's xy_goal_tolerance"
        )

    @pytest.mark.parametrize(
        "tree",
        [
            _follow_path_tree(""),
            _follow_path_tree(' goal_checker_id="{selected_goal_checker}"'),
            _follow_path_tree(' goal_checker_id="another"'),
            "<root",
            None,
        ],
    )
    def test_several_checkers_and_no_single_one_named_give_the_largest_tolerance(
        self, tmp_path: Path, tree: str | None
    ) -> None:
        with patch(
            "simsentry.adapters.nav2._resolve_nav2_default_behavior_tree", return_value=None
        ):
            tolerance = launched_goal_tolerance(self._params(tmp_path, self._TWO_CHECKERS, tree))
        assert tolerance == GoalTolerance(
            tolerance_m=0.5,
            source=(
                "the largest xy_goal_tolerance of the goal checkers precise, coarse "
                "(the run could not tell which of them the behavior tree uses)"
            ),
        )

    def test_one_of_several_checkers_without_a_tolerance_counts_at_nav2s_default(
        self, tmp_path: Path
    ) -> None:
        controller = {"goal_checker_plugins": ["a", "b"], "a": {"xy_goal_tolerance": 0.1}}
        with patch(
            "simsentry.adapters.nav2._resolve_nav2_default_behavior_tree", return_value=None
        ):
            tolerance = launched_goal_tolerance(self._params(tmp_path, controller))
        assert tolerance.tolerance_m == NAV2_DEFAULT_XY_GOAL_TOLERANCE_M

    def test_a_file_that_cannot_be_read_gets_nav2s_default(self, tmp_path: Path) -> None:
        unreadable = tmp_path / "nav2_params.yaml"
        unreadable.write_text("controller_server: [\n", encoding="utf-8")
        for path in (unreadable, tmp_path / "missing.yaml"):
            assert launched_goal_tolerance(path) == GoalTolerance(
                tolerance_m=NAV2_DEFAULT_XY_GOAL_TOLERANCE_M,
                source=(
                    "Nav2's default xy_goal_tolerance "
                    "(the launched Nav2 parameters could not be read)"
                ),
            )

    @pytest.mark.parametrize(
        ("overlay", "expected"),
        [("turtlebot3.yaml", 0.25), ("turtlebot3_burger.yaml", 0.25)],
    )
    def test_the_shipped_overlays_name_their_tolerance(
        self, tmp_path: Path, overlay: str, expected: float
    ) -> None:
        """The overlay is merged onto nav2_bringup's stock goal checker, as a run launches it."""
        stock = tmp_path / "stock_nav2_params.yaml"
        stock.write_text(yaml.safe_dump(STOCK_GOAL_CHECKER_PARAMS), encoding="utf-8")
        launched = tmp_path / "nav2_params.yaml"
        with patch("simsentry.adapters.nav2._resolve_nav2_default_params", return_value=stock):
            _build_profile_overlay_params(
                Path(simsentry.__file__).parent / "nav2_params" / overlay, launched
            )
        assert launched_goal_tolerance(launched) == GoalTolerance(
            tolerance_m=expected, source="general_goal_checker's xy_goal_tolerance"
        )


class TestBuildRunNav2ParamsBaseFrame:
    """``base_frame_id`` replaces stock and overlay values; the user's own file wins."""

    @staticmethod
    def _write(path: Path, data: dict) -> Path:
        import yaml

        path.write_text(yaml.dump(data), encoding="utf-8")
        return path

    @staticmethod
    def _frame_ids(path: Path) -> dict[str, str | None]:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return {
            node: data.get(node, {}).get("ros__parameters", {}).get("base_frame_id")
            for node in ("amcl", "collision_monitor")
        }

    def test_replaces_stock_values_on_both_nodes(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "stock.yaml",
            {
                "amcl": {"ros__parameters": {"base_frame_id": "base_footprint"}},
                "collision_monitor": {"ros__parameters": {"base_frame_id": "base_footprint"}},
            },
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), base_frame_id="base_link"
        )
        assert self._frame_ids(out) == {"amcl": "base_link", "collision_monitor": "base_link"}

    def test_user_file_keeps_its_amcl_value_and_gets_the_other_node_filled(
        self, tmp_path: Path
    ) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"amcl": {"ros__parameters": {"base_frame_id": "base_footprint"}}},
        )
        out = _build_run_nav2_params(
            base,
            tmp_path / "out.yaml",
            initial_pose=(0.0, 0.0, 0.0),
            base_frame_id="base_link",
            user_params=True,
        )
        assert self._frame_ids(out) == {
            "amcl": "base_footprint",
            "collision_monitor": "base_link",
        }

    def test_user_file_keeps_its_collision_monitor_value(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"collision_monitor": {"ros__parameters": {"base_frame_id": "chassis"}}},
        )
        out = _build_run_nav2_params(
            base,
            tmp_path / "out.yaml",
            initial_pose=(0.0, 0.0, 0.0),
            base_frame_id="base_link",
            user_params=True,
        )
        assert self._frame_ids(out) == {"amcl": "base_link", "collision_monitor": "chassis"}

    def test_user_file_without_frame_ids_gets_both_filled(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"controller_server": {"ros__parameters": {"odom_topic": "/odom"}}},
        )
        out = _build_run_nav2_params(
            base,
            tmp_path / "out.yaml",
            initial_pose=(0.0, 0.0, 0.0),
            base_frame_id="base_link",
            user_params=True,
        )
        assert self._frame_ids(out) == {"amcl": "base_link", "collision_monitor": "base_link"}

    def test_user_file_keeps_a_wildcard_value_on_both_nodes(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {
                "/**": {"ros__parameters": {"base_frame_id": "chassis"}},
                "amcl": {"ros__parameters": {"laser_max_range": 12.0}},
            },
        )
        out = _build_run_nav2_params(
            base,
            tmp_path / "out.yaml",
            initial_pose=(0.0, 0.0, 0.0),
            base_frame_id="base_link",
            user_params=True,
        )
        assert self._frame_ids(out) == {"amcl": "chassis", "collision_monitor": "chassis"}

    def test_a_nodes_own_value_wins_over_the_wildcard(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {
                "/**": {"ros__parameters": {"base_frame_id": "chassis"}},
                "collision_monitor": {"ros__parameters": {"base_frame_id": "base_footprint"}},
            },
        )
        out = _build_run_nav2_params(
            base,
            tmp_path / "out.yaml",
            initial_pose=(0.0, 0.0, 0.0),
            base_frame_id="base_link",
            user_params=True,
        )
        assert self._frame_ids(out) == {"amcl": "chassis", "collision_monitor": "base_footprint"}

    def test_none_leaves_the_base_alone(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "stock.yaml",
            {"amcl": {"ros__parameters": {"base_frame_id": "base_footprint"}}},
        )
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._frame_ids(out) == {"amcl": "base_footprint", "collision_monitor": None}

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_launch_nav2_forwards_user_params_file(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        user_file = self._write(
            tmp_path / "user.yaml",
            {"amcl": {"ros__parameters": {"base_frame_id": "base_footprint"}}},
        )
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 205
        _launch_logs_active(mock_popen, mock_proc)
        work = tmp_path / "work"

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            params_file=user_file,
            initial_pose=(0.0, 0.0, 0.0),
            amcl_base_frame_id="base_link",
            user_params_file=True,
            work_dir=work,
            timeout_s=30,
        )

        assert self._frame_ids(work / "nav2_params_merged.yaml") == {
            "amcl": "base_footprint",
            "collision_monitor": "base_link",
        }


class TestBuildRunNav2ParamsTransformTolerance:
    """The run fills both costmaps' ``transform_tolerance``; a user's own value wins, ``/**`` too."""

    @staticmethod
    def _write(path: Path, data: dict) -> Path:
        import yaml

        path.write_text(yaml.dump(data), encoding="utf-8")
        return path

    @staticmethod
    def _tolerances(path: Path) -> dict[str, float | None]:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return {
            costmap: data.get(costmap, {})
            .get(costmap, {})
            .get("ros__parameters", {})
            .get("transform_tolerance")
            for costmap in ("global_costmap", "local_costmap")
        }

    @staticmethod
    def _costmap(value: float) -> dict:
        return {
            costmap: {costmap: {"ros__parameters": {"transform_tolerance": value}}}
            for costmap in ("global_costmap", "local_costmap")
        }

    def test_stock_defaults_get_the_runs_value(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "stock.yaml",
            {"global_costmap": {"global_costmap": {"ros__parameters": {"robot_radius": 0.22}}}},
        )
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    def test_an_overlay_value_is_replaced(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "overlay.yaml", self._costmap(0.3))
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    def test_a_user_file_keeps_both_its_values(self, tmp_path: Path) -> None:
        import yaml

        base = self._write(tmp_path / "user.yaml", self._costmap(0.3))
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(1.5, 2.5, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 0.3, "local_costmap": 0.3}
        amcl = yaml.safe_load(out.read_text(encoding="utf-8"))["amcl"]["ros__parameters"]
        assert amcl["initial_pose"]["x"] == 1.5

    def test_a_user_file_gets_the_costmap_it_leaves_unset_filled(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {
                "global_costmap": {
                    "global_costmap": {"ros__parameters": {"transform_tolerance": 0.3}}
                }
            },
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 0.3, "local_costmap": 10.0}

    def test_a_user_file_without_the_key_gets_both_filled(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"controller_server": {"ros__parameters": {"odom_topic": "/odom"}}},
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    def test_a_user_files_wildcard_value_is_written_into_both_costmaps(
        self, tmp_path: Path
    ) -> None:
        base = self._write(
            tmp_path / "user.yaml", {"/**": {"ros__parameters": {"transform_tolerance": 0.5}}}
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 0.5, "local_costmap": 0.5}

    def test_a_costmaps_own_block_wins_over_the_wildcard(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {
                "/**": {"ros__parameters": {"transform_tolerance": 0.5}},
                "local_costmap": {
                    "local_costmap": {"ros__parameters": {"transform_tolerance": 0.4}}
                },
            },
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 0.5, "local_costmap": 0.4}

    def test_a_one_level_wildcard_does_not_reach_a_costmap(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml", {"/*": {"ros__parameters": {"transform_tolerance": 0.5}}}
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    def test_an_overlays_wildcard_value_is_replaced(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "overlay.yaml", {"/**": {"ros__parameters": {"transform_tolerance": 0.5}}}
        )
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    def test_a_costmap_block_that_is_not_a_mapping_is_filled(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"global_costmap": None, "local_costmap": {"local_costmap": "not a mapping"}},
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )
        assert self._tolerances(out) == {"global_costmap": 10.0, "local_costmap": 10.0}

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_launch_nav2_keeps_a_user_files_value(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        user_file = self._write(tmp_path / "user.yaml", self._costmap(0.3))
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 206
        _launch_logs_active(mock_popen, mock_proc)
        work = tmp_path / "work"

        launch_nav2(
            map_yaml=_map_yaml(tmp_path),
            use_sim_time=True,
            params_file=user_file,
            initial_pose=(0.0, 0.0, 0.0),
            user_params_file=True,
            work_dir=work,
            timeout_s=30,
        )

        assert self._tolerances(work / "nav2_params_merged.yaml") == {
            "global_costmap": 0.3,
            "local_costmap": 0.3,
        }


def _launch_ros_params(tree: dict, node: str) -> dict:
    """Return the parameters launch_ros loads for *node* from *tree*, wildcard blocks left out.

    launch_ros strips the leading ``/`` from each name in a block's path,
    joins the names with ``/``, and keeps the last block of each joined name
    whole.
    """
    blocks: dict[str, dict] = {}

    def walk(subtree: dict, names: list[str]) -> None:
        for key, value in subtree.items():
            if key == "ros__parameters":
                blocks["/".join(names)] = value
                return
            if isinstance(value, dict):
                walk(value, [*names, key.lstrip("/")])

    walk(tree, [])
    return blocks.get(node, {})


def _rcl_node_names(tree: dict) -> list[str]:
    """Return the node names rcl reads from *tree*, each joined the way rcl joins nested names."""
    names: list[str] = []

    def walk(subtree: dict, joined: str) -> None:
        for key, value in subtree.items():
            if key == "ros__parameters":
                names.append(joined)
            elif isinstance(value, dict):
                separator = "" if not joined or joined.endswith("/") else "/"
                walk(value, f"{joined}{separator}{key}")

    walk(tree, "")
    return names


_BLOCK = {"ros__parameters": {"width": 3}}


class TestBuildRunNav2ParamsActivationDeadline:
    """Each costmap's ``initial_transform_timeout`` is set above the sim time at Nav2's launch."""

    @staticmethod
    def _write(path: Path, data: dict) -> Path:
        import yaml

        path.write_text(yaml.dump(data), encoding="utf-8")
        return path

    @staticmethod
    def _timeouts(path: Path) -> dict[str, object]:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return {
            costmap: data.get(costmap, {})
            .get(costmap, {})
            .get("ros__parameters", {})
            .get("initial_transform_timeout")
            for costmap in ("global_costmap", "local_costmap")
        }

    @staticmethod
    def _costmap(value: object) -> dict:
        return {
            costmap: {costmap: {"ros__parameters": {"initial_transform_timeout": value}}}
            for costmap in ("global_costmap", "local_costmap")
        }

    def test_an_unset_key_is_kept_past_the_launch(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "stock.yaml", {"amcl": {"ros__parameters": {}}})
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", launch_sim_time_s=56.6)
        timeouts = self._timeouts(out)
        assert timeouts == {"global_costmap": 77.0, "local_costmap": 77.0}
        assert all(isinstance(value, float) for value in timeouts.values())

    def test_an_early_launch_keeps_nav2s_default(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "stock.yaml", {"amcl": {"ros__parameters": {}}})
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", launch_sim_time_s=30.2)
        assert self._timeouts(out) == {"global_costmap": 60.0, "local_costmap": 60.0}

    def test_a_larger_user_value_is_kept(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "user.yaml", self._costmap(120.0))
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=56.6
        )
        assert self._timeouts(out) == {"global_costmap": 120.0, "local_costmap": 120.0}

    def test_a_smaller_user_value_is_raised(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "user.yaml", self._costmap(5.0))
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=40.0
        )
        assert self._timeouts(out) == {"global_costmap": 60.0, "local_costmap": 60.0}

    def test_a_user_wildcard_value_counts(self, tmp_path: Path) -> None:
        base = self._write(
            tmp_path / "user.yaml",
            {"/**": {"ros__parameters": {"initial_transform_timeout": 90.0}}},
        )
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=56.6
        )
        assert self._timeouts(out) == {"global_costmap": 90.0, "local_costmap": 90.0}

    def test_a_value_that_is_not_a_float_is_left_as_written(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "user.yaml", self._costmap(30))
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=56.6
        )
        timeouts = self._timeouts(out)
        assert timeouts == {"global_costmap": 30, "local_costmap": 30}
        assert all(isinstance(value, int) for value in timeouts.values())

    def test_the_written_value_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        base = self._write(tmp_path / "user.yaml", self._costmap(120.0))
        with caplog.at_level("INFO", logger="simsentry.adapters.nav2"):
            _build_run_nav2_params(
                base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=56.6
            )
        for costmap in ("global_costmap", "local_costmap"):
            assert (
                f"{costmap} waits for its first transform until sim 120 s or later "
                f"(the sim time at Nav2's launch, 56.6 s) → {tmp_path / 'out.yaml'}"
            ) in caplog.text

    def test_a_value_that_is_not_a_float_logs_no_wait(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        base = self._write(tmp_path / "user.yaml", self._costmap(30))
        with caplog.at_level("INFO", logger="simsentry.adapters.nav2"):
            _build_run_nav2_params(
                base, tmp_path / "out.yaml", user_params=True, launch_sim_time_s=56.6
            )
        assert "waits for its first transform" not in caplog.text

    def test_no_launch_sim_time_leaves_the_key_alone(self, tmp_path: Path) -> None:
        base = self._write(tmp_path / "stock.yaml", {"amcl": {"ros__parameters": {}}})
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0))
        assert self._timeouts(out) == {"global_costmap": None, "local_costmap": None}


class TestLaunchNav2ActivationDeadline:
    """The deadline is written on every distro but Humble, with or without an initial pose."""

    @staticmethod
    def _launch(
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        tmp_path: Path,
        **kwargs: object,
    ) -> Path:
        default = tmp_path / "nav2_default.yaml"
        default.write_text("amcl:\n  ros__parameters:\n    max_particles: 2000\n", encoding="utf-8")
        mock_resolve_default.return_value = default
        work = tmp_path / "work"
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 210
        _launch_logs_active(mock_popen, mock_proc)
        launch_nav2(map_yaml=_map_yaml(tmp_path), work_dir=work, timeout_s=30, **kwargs)
        return work

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_jazzy_merges_the_deadline_without_a_pose(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import yaml

        monkeypatch.setenv("ROS_DISTRO", "jazzy")
        work = self._launch(mock_resolve_default, mock_popen, tmp_path, launch_sim_time_s=64.97)
        merged = yaml.safe_load((work / "nav2_params_merged.yaml").read_text(encoding="utf-8"))
        for costmap in ("global_costmap", "local_costmap"):
            params = merged[costmap][costmap]["ros__parameters"]
            assert params["initial_transform_timeout"] == 85.0
        assert f"params_file:={work / 'nav2_params_merged.yaml'}" in mock_popen.call_args[0][0]

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_humble_writes_no_deadline_and_merges_nothing_for_it(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import yaml

        monkeypatch.setenv("ROS_DISTRO", "humble")
        work = self._launch(mock_resolve_default, mock_popen, tmp_path, launch_sim_time_s=64.97)
        assert not (work / "nav2_params_merged.yaml").exists()
        posed = self._launch(
            mock_resolve_default,
            mock_popen,
            tmp_path,
            launch_sim_time_s=64.97,
            initial_pose=(0.0, 0.0, 0.0),
        )
        merged = yaml.safe_load((posed / "nav2_params_merged.yaml").read_text(encoding="utf-8"))
        for costmap in ("global_costmap", "local_costmap"):
            assert "initial_transform_timeout" not in merged[costmap][costmap]["ros__parameters"]

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_jazzy_without_a_sim_time_warns_and_writes_no_deadline(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv("ROS_DISTRO", "jazzy")
        with caplog.at_level("WARNING", logger="simsentry.adapters.nav2"):
            work = self._launch(mock_resolve_default, mock_popen, tmp_path)
        assert "No sim time is known at Nav2's launch" in caplog.text
        assert not (work / "nav2_params_merged.yaml").exists()

    @pytest.mark.parametrize(
        ("process_distro", "launch_distro", "merged"),
        [("jazzy", "humble", False), ("humble", "jazzy", True)],
    )
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_the_launch_environment_names_the_distro(
        self,
        mock_resolve_default: MagicMock,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        process_distro: str,
        launch_distro: str,
        merged: bool,
    ) -> None:
        monkeypatch.setenv("ROS_DISTRO", process_distro)
        work = self._launch(
            mock_resolve_default,
            mock_popen,
            tmp_path,
            launch_sim_time_s=64.97,
            env={"ROS_DISTRO": launch_distro, "ROS_DOMAIN_ID": "51"},
        )
        assert (work / "nav2_params_merged.yaml").exists() is merged


class TestBuildRunNav2ParamsServerTimeout:
    """The run raises ``bt_navigator.default_server_timeout`` to its minimum; a larger value stays."""

    @staticmethod
    def _build(tmp_path: Path, base_data: dict, **kwargs: object) -> int | None:
        import yaml

        base = tmp_path / "base.yaml"
        base.write_text(yaml.dump(base_data), encoding="utf-8")
        out = _build_run_nav2_params(
            base, tmp_path / "out.yaml", initial_pose=(0.0, 0.0, 0.0), **kwargs
        )
        data = yaml.safe_load(out.read_text(encoding="utf-8"))
        return data["bt_navigator"]["ros__parameters"].get("default_server_timeout")

    @staticmethod
    def _bt(value: object) -> dict:
        return {"bt_navigator": {"ros__parameters": {"default_server_timeout": value}}}

    def test_nav2s_stock_value_is_raised(self, tmp_path: Path) -> None:
        assert self._build(tmp_path, self._bt(20)) == BT_SERVER_TIMEOUT_MIN_MS

    def test_a_file_that_leaves_the_key_unset_gets_it(self, tmp_path: Path) -> None:
        base = {"controller_server": {"ros__parameters": {"odom_topic": "/odom"}}}
        assert self._build(tmp_path, base, user_params=True) == BT_SERVER_TIMEOUT_MIN_MS

    def test_a_user_files_short_window_is_raised(self, tmp_path: Path) -> None:
        assert self._build(tmp_path, self._bt(20), user_params=True) == BT_SERVER_TIMEOUT_MIN_MS

    def test_a_user_files_longer_window_is_kept(self, tmp_path: Path) -> None:
        assert self._build(tmp_path, self._bt(5000), user_params=True) == 5000

    def test_a_longer_wildcard_value_is_written_into_bt_navigator(self, tmp_path: Path) -> None:
        base = {"/**": {"ros__parameters": {"default_server_timeout": 3000}}}
        assert self._build(tmp_path, base, user_params=True) == 3000

    def test_a_value_that_is_not_a_whole_number_is_replaced(self, tmp_path: Path) -> None:
        assert self._build(tmp_path, self._bt(True)) == BT_SERVER_TIMEOUT_MIN_MS
        assert self._build(tmp_path, self._bt(2500.0)) == BT_SERVER_TIMEOUT_MIN_MS

    def test_the_behavior_tree_key_is_written_beside_it(self, tmp_path: Path) -> None:
        import yaml

        bt_xml = tmp_path / "tree.xml"
        bt_xml.write_text("<root/>", encoding="utf-8")
        base = tmp_path / "base.yaml"
        base.write_text(yaml.dump(self._bt(20)), encoding="utf-8")
        out = _build_run_nav2_params(base, tmp_path / "out.yaml", bt_xml_file=bt_xml)
        block = yaml.safe_load(out.read_text(encoding="utf-8"))["bt_navigator"]["ros__parameters"]
        assert block == {
            "default_server_timeout": BT_SERVER_TIMEOUT_MIN_MS,
            "default_nav_to_pose_bt_xml": str(bt_xml.resolve()),
        }


class TestCheckNav2NodeNames:
    """A params tree launches as written unless ROS 2 refuses a name or a block reaches no node."""

    @pytest.mark.parametrize(
        "tree",
        [
            {"/local_costmap/local_costmap": _BLOCK},
            {"/local_costmap": {"local_costmap": _BLOCK}},
            {"local_costmap/local_costmap": _BLOCK},
            {"local_costmap/": {"local_costmap": _BLOCK}},
            {"/": {"local_costmap": {"local_costmap": _BLOCK}}},
        ],
    )
    def test_every_spelling_rcl_accepts_names_the_costmap(self, tree: dict) -> None:
        check_nav2_node_names(tree)
        assert launched_params(tree, "/local_costmap/local_costmap") == {"width": 3}

    @pytest.mark.parametrize(
        ("tree", "name"),
        [
            ({"/local_costmap": {"/local_costmap": _BLOCK}}, "/local_costmap//local_costmap"),
            ({"//local_costmap/local_costmap": _BLOCK}, "//local_costmap/local_costmap"),
            ({"local_costmap/": _BLOCK}, "local_costmap/"),
            ({"/": _BLOCK}, "/"),
        ],
    )
    def test_a_name_rcl_refuses_is_refused(self, tree: dict, name: str) -> None:
        with pytest.raises(Nav2ParamsNameError, match="repeated or trailing slash") as raised:
            check_nav2_node_names(tree)
        assert repr(name) in str(raised.value)

    @pytest.mark.parametrize(
        ("tree", "name", "node"),
        [
            (
                {"/robot1/controller_server": _BLOCK},
                "/robot1/controller_server",
                "/controller_server",
            ),
            (
                {"/robot1/local_costmap/local_costmap": _BLOCK},
                "/robot1/local_costmap/local_costmap",
                "/local_costmap/local_costmap",
            ),
            ({"robot1": {"amcl": _BLOCK}}, "robot1/amcl", "/amcl"),
            ({"/robot1/**": _BLOCK}, "/robot1/**", "/**"),
            ({"/robot1/*": _BLOCK}, "/robot1/*", "/*"),
        ],
    )
    def test_a_block_under_a_namespace_is_refused(self, tree: dict, name: str, node: str) -> None:
        with pytest.raises(Nav2ParamsNameError, match="under a namespace") as raised:
            check_nav2_node_names(tree)
        assert f"block {name!r} names {node!r}" in str(raised.value)
        assert f"Rename the block to {node!r}." in str(raised.value)

    def test_a_file_with_one_namespaced_block_among_root_ones_is_refused(self) -> None:
        tree = {"amcl": _BLOCK, "controller_server": _BLOCK, "/robot1/bt_navigator": _BLOCK}
        with pytest.raises(Nav2ParamsNameError, match="'/robot1/bt_navigator'"):
            check_nav2_node_names(tree)

    def test_the_refusal_counts_the_other_namespaced_blocks(self) -> None:
        tree = {f"/robot1/{node}": _BLOCK for node in ("amcl", "bt_navigator", "map_server")}
        with pytest.raises(Nav2ParamsNameError) as raised:
            check_nav2_node_names(tree)
        assert str(raised.value).endswith(" 2 more blocks name nodes under a namespace.")

    @pytest.mark.parametrize(
        "tree",
        [
            {"/**/controller_server": _BLOCK},
            {"/local_costmap/*": _BLOCK},
            {"map_saver": _BLOCK, "robot_state_publisher": _BLOCK},
            {"/robot1/ekf_filter_node": _BLOCK},
            {"/**": _BLOCK, "**": _BLOCK},
        ],
    )
    def test_a_block_that_reaches_a_node_or_names_no_node_of_the_run_passes(
        self, tree: dict
    ) -> None:
        check_nav2_node_names(tree)

    def test_the_shipped_files_pass(self) -> None:
        import yaml

        import simsentry

        files = [Path(__file__).parent / "fixtures" / "nav2_params_diffbot.yaml"]
        files += sorted((Path(simsentry.__file__).parent / "nav2_params").glob("*.yaml"))
        assert len(files) > 1
        for path in files:
            check_nav2_node_names(yaml.safe_load(path.read_text(encoding="utf-8")))

    def test_the_tree_it_is_given_stays_as_it_was(self) -> None:
        tree = {"/amcl": {"ros__parameters": {"scan_topic": "scan"}}, "/**": _BLOCK}
        check_nav2_node_names(tree)
        assert tree == {"/amcl": {"ros__parameters": {"scan_topic": "scan"}}, "/**": _BLOCK}

    def test_parameter_names_inside_a_block_are_not_node_names(self) -> None:
        block = {"ros__parameters": {"qos_overrides": {"/tf": {"publisher": {"depth": 10}}}}}
        check_nav2_node_names({"/amcl": block})
        assert launched_params({"/amcl": block}, "/amcl") == block["ros__parameters"]

    def test_an_entry_that_is_no_mapping_is_skipped(self) -> None:
        tree = {"/global_costmap": None, "amcl": _BLOCK}
        check_nav2_node_names(tree)
        assert launched_params(tree, "/amcl") == {"width": 3}
        assert launched_params(tree, "/global_costmap/global_costmap") == {}


class TestNodeBlock:
    """The run writes a node's keys into the own block the node applies last."""

    def test_a_composed_node_gets_them_in_the_later_of_two_spellings(self) -> None:
        tree = {
            "/controller_server": {"ros__parameters": {"a": 1}},
            "controller_server": {"ros__parameters": {"b": 2}},
        }
        _node_block(tree, ("controller_server",))["c"] = 3
        assert tree["controller_server"]["ros__parameters"] == {"b": 2, "c": 3}
        assert launched_params(tree, "/controller_server") == {"b": 2, "c": 3}

    def test_a_costmap_gets_them_in_the_entry_applied_last(self) -> None:
        tree = {
            "/local_costmap/local_costmap": {"ros__parameters": {"width": 3}},
            "local_costmap": {"local_costmap": {"ros__parameters": {"width": 4}}},
        }
        _node_block(tree, ("local_costmap", "local_costmap"))["width"] = 5
        assert tree["local_costmap"]["local_costmap"]["ros__parameters"] == {"width": 5}
        assert launched_params(tree, "/local_costmap/local_costmap") == {"width": 5}

    def test_a_leading_slash_block_takes_them_where_it_is_the_only_one(self) -> None:
        tree = {"/amcl": {"ros__parameters": {"a": 1}}}
        _node_block(tree, ("amcl",))["b"] = 2
        assert tree == {"/amcl": {"ros__parameters": {"a": 1, "b": 2}}}

    def test_a_costmap_wildcard_applied_after_the_own_block_takes_them(self) -> None:
        tree = {
            "/local_costmap/local_costmap": {"ros__parameters": {"filters": ["a"]}},
            "local_costmap/*": {"ros__parameters": {"filters": ["w"]}},
        }
        _node_block(tree, ("local_costmap", "local_costmap"))["filters"] = ["w", "keepout"]
        assert tree["local_costmap/*"]["ros__parameters"]["filters"] == ["w", "keepout"]
        assert launched_params(tree, "/local_costmap/local_costmap")["filters"] == ["w", "keepout"]

    def test_a_wildcard_for_every_node_applied_after_the_own_block_gets_a_plain_one_after_it(
        self,
    ) -> None:
        tree = {
            "/": {"global_costmap": {"global_costmap": {"ros__parameters": {"filters": ["a"]}}}},
            "/**": {"ros__parameters": {"filters": ["w"]}},
        }
        _node_block(tree, ("global_costmap", "global_costmap"))["filters"] = ["w", "keepout"]
        assert tree["/**"] == {"ros__parameters": {"filters": ["w"]}}
        assert launched_params(tree, "/global_costmap/global_costmap")["filters"] == [
            "w",
            "keepout",
        ]

    def test_a_node_without_a_block_gets_a_plain_one(self) -> None:
        tree = {"/**": _BLOCK}
        _node_block(tree, ("local_costmap", "local_costmap"))["width"] = 5
        assert tree["local_costmap"]["local_costmap"]["ros__parameters"] == {"width": 5}
        assert tree["/**"] == _BLOCK


class TestLoadNav2Params:
    """One read for every Nav2 params file, and the error a refused name gives."""

    def test_a_file_is_read_as_written(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text("/amcl:\n  ros__parameters:\n    scan_topic: scan\n", encoding="utf-8")
        assert load_nav2_params(path) == {"/amcl": {"ros__parameters": {"scan_topic": "scan"}}}

    def test_a_file_without_a_mapping_reads_as_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        assert load_nav2_params(path) == {}

    def test_a_refused_name_is_reported_with_its_file(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text(
            "/local_costmap:\n  /local_costmap:\n    ros__parameters:\n      width: 3\n",
            encoding="utf-8",
        )
        message = nav2_params_name_error(path)
        assert message is not None
        assert message.startswith(f"Nav2 params file {path}: node name ")
        assert "'/local_costmap//local_costmap'" in message

    def test_a_block_under_a_namespace_is_reported_with_its_file(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text("/robot1/amcl:\n  ros__parameters:\n    a: 1\n", encoding="utf-8")
        message = nav2_params_name_error(path)
        assert message is not None
        assert message.startswith(f"Nav2 params file {path}: block '/robot1/amcl' names '/amcl'")

    def test_a_refused_name_counts_as_unreadable_yaml(self, tmp_path: Path) -> None:
        import yaml

        path = tmp_path / "p.yaml"
        path.write_text("//amcl:\n  ros__parameters:\n    scan_topic: scan\n", encoding="utf-8")
        with pytest.raises(yaml.YAMLError):
            load_nav2_params(path)

    @pytest.mark.parametrize("text", ["/amcl:\n  ros__parameters:\n    a: 1\n", "foo: [1, 2\n"])
    def test_a_file_rcl_reads_or_yaml_cannot_parse_is_no_name_error(
        self, tmp_path: Path, text: str
    ) -> None:
        path = tmp_path / "p.yaml"
        path.write_text(text, encoding="utf-8")
        assert nav2_params_name_error(path) is None

    def test_no_file_is_no_name_error(self) -> None:
        assert nav2_params_name_error(None) is None


class TestLaunchedParams:
    """A node's parameters, read the way the node gets them."""

    def test_a_wildcard_block_applies_before_the_nodes_own(self) -> None:
        tree = {
            "**": {"ros__parameters": {"use_sim_time": True, "base_frame_id": "base_link"}},
            "amcl": {"ros__parameters": {"base_frame_id": "chassis"}},
        }
        assert launched_params(tree, "/amcl") == {"use_sim_time": True, "base_frame_id": "chassis"}

    def test_a_costmap_takes_nested_parameters_key_by_key(self) -> None:
        tree = {
            "**": {"ros__parameters": {"inflation_layer": {"inflation_radius": 0.55, "a": 1}}},
            "local_costmap": {
                "local_costmap": {
                    "ros__parameters": {"inflation_layer": {"inflation_radius": 0.35}}
                }
            },
        }
        assert launched_params(tree, "/local_costmap/local_costmap") == {
            "inflation_layer": {"inflation_radius": 0.35, "a": 1}
        }

    def test_another_node_takes_a_top_level_key_whole(self) -> None:
        tree = {
            "**": {"ros__parameters": {"FollowPath": {"max_vel_x": 0.4, "max_speed_xy": 0.4}}},
            "controller_server": {"ros__parameters": {"FollowPath": {"max_vel_x": 0.26}}},
        }
        assert launched_params(tree, "/controller_server") == {"FollowPath": {"max_vel_x": 0.26}}

    def test_one_star_stands_for_one_name(self) -> None:
        tree = {"*": {"ros__parameters": {"use_sim_time": True}}}
        assert launched_params(tree, "/amcl") == {"use_sim_time": True}
        assert launched_params(tree, "/local_costmap/local_costmap") == {}

    def test_a_node_no_block_names_has_no_parameters(self) -> None:
        assert launched_params({"amcl": {"ros__parameters": {"a": 1}}}, "/bt_navigator") == {}

    def test_a_nested_wildcard_applies_after_the_wildcard_it_extends(self) -> None:
        tree = {
            "/**": {"ros__parameters": {"robot_radius": 0.66, "controller_frequency": 30.0}},
            "/**/local_costmap": {"ros__parameters": {"robot_radius": 0.44}},
            "/**/controller_server": {"ros__parameters": {"controller_frequency": 25.0}},
        }
        assert launched_params(tree, "/local_costmap/local_costmap")["robot_radius"] == 0.44
        assert launched_params(tree, "/controller_server")["controller_frequency"] == 25.0

    def test_launch_ros_skips_a_block_after_its_mappings_own_parameters(self) -> None:
        tree = {
            "**": {
                "ros__parameters": {"smoothing_frequency": 30.0},
                "velocity_smoother": {"ros__parameters": {"smoothing_frequency": 15.0}},
            }
        }
        assert launched_params(tree, "/velocity_smoother") == {"smoothing_frequency": 30.0}

    def test_two_wildcard_spellings_give_a_costmap_both_and_another_node_the_later(self) -> None:
        tree = {
            "/**": {"ros__parameters": {"a": 1}},
            "**": {"ros__parameters": {"b": 2}},
        }
        assert launched_params(tree, "/local_costmap/local_costmap") == {"a": 1, "b": 2}
        assert launched_params(tree, "/amcl") == {"a": 1}

    def test_two_spellings_of_a_costmap_apply_in_sorted_order(self) -> None:
        tree = {
            "local_costmap": {"local_costmap": {"ros__parameters": {"width": 3, "a": 1}}},
            "/local_costmap/local_costmap": {"ros__parameters": {"width": 4, "b": 2}},
        }
        assert launched_params(tree, "/local_costmap/local_costmap") == {
            "width": 3,
            "a": 1,
            "b": 2,
        }


_KEEPOUT_PLUGIN = "nav2_costmap_2d::KeepoutFilter"
_INFLATION_PLUGIN = "nav2_costmap_2d::InflationLayer"


class TestLeadingSlashParamsFile:
    """A params file keyed the way ``ros2 param dump`` writes it launches with every key."""

    _LOCAL_INFLATION = {"plugin": _INFLATION_PLUGIN, "inflation_radius": 0.5}

    def _customer_file(self, tmp_path: Path) -> Path:
        import yaml

        tree = {
            "/**": {"ros__parameters": {"use_sim_time": True}},
            "/amcl": {"ros__parameters": {"laser_max_range": 12.0}},
            "/bt_navigator": {"ros__parameters": {"bt_loop_duration": 20}},
            "/controller_server": {
                "ros__parameters": {
                    "controller_frequency": 17.0,
                    "FollowPath": {"plugin": "dwb_core::DWBLocalPlanner", "max_vel_x": 0.4},
                }
            },
            "/local_costmap/local_costmap": {
                "ros__parameters": {
                    "robot_radius": 0.33,
                    "plugins": ["voxel_layer", "inflation_layer"],
                    "voxel_layer": {"plugin": "nav2_costmap_2d::VoxelLayer"},
                    "inflation_layer": dict(self._LOCAL_INFLATION),
                    "filters": ["site_filter"],
                    "site_filter": {"plugin": "nav2_costmap_2d::BinaryFilter"},
                }
            },
            "/global_costmap": {"global_costmap": {"ros__parameters": {"robot_radius": 0.33}}},
        }
        path = tmp_path / "customer.yaml"
        path.write_text(yaml.safe_dump(tree, sort_keys=False), encoding="utf-8")
        return path

    def _launched(self, tmp_path: Path) -> Path:
        tree = tmp_path / "tree.xml"
        tree.write_text("<root/>", encoding="utf-8")
        keepout = inject_keepout_filter_params(
            self._customer_file(tmp_path), tmp_path / "keepout.yaml"
        )
        speed = inject_speed_filter_params(keepout, tmp_path / "speed.yaml")
        return _build_run_nav2_params(
            speed,
            tmp_path / "launched.yaml",
            initial_pose=(1.0, 2.0, 0.0),
            bt_xml_file=tree,
            base_frame_id="base_link",
            user_params=True,
        )

    def test_rcl_reads_no_repeated_slash(self, tmp_path: Path) -> None:
        import yaml

        tree = yaml.safe_load(self._launched(tmp_path).read_text(encoding="utf-8"))
        names = _rcl_node_names(tree)
        assert names
        assert not [name for name in names if "//" in name]

    def test_the_files_blocks_keep_their_names_and_take_the_runs_keys(self, tmp_path: Path) -> None:
        import yaml

        tree = yaml.safe_load(self._launched(tmp_path).read_text(encoding="utf-8"))

        assert sorted(tree) == [
            "/**",
            "/amcl",
            "/bt_navigator",
            "/controller_server",
            "/global_costmap",
            "/local_costmap/local_costmap",
            "collision_monitor",
        ]
        assert tree["/**"] == {"ros__parameters": {"use_sim_time": True}}
        controller = _launch_ros_params(tree, "controller_server")
        assert controller["controller_frequency"] == 17.0
        assert controller["FollowPath"]["max_vel_x"] == 0.4
        assert controller["speed_limit_topic"] == SPEED_LIMIT_TOPIC
        amcl = _launch_ros_params(tree, "amcl")
        assert amcl["laser_max_range"] == 12.0
        assert amcl["set_initial_pose"] is True
        bt_navigator = _launch_ros_params(tree, "bt_navigator")
        assert bt_navigator["bt_loop_duration"] == 20
        assert bt_navigator["default_nav_to_pose_bt_xml"] == str((tmp_path / "tree.xml").resolve())
        local = tree["/local_costmap/local_costmap"]["ros__parameters"]
        assert local["robot_radius"] == 0.33
        assert local["transform_tolerance"] == 10.0
        assert local["filters"] == ["site_filter", "keepout_filter", "keepout_inflation"]
        assert local["site_filter"] == {"plugin": "nav2_costmap_2d::BinaryFilter"}
        assert local["keepout_inflation"] == self._LOCAL_INFLATION
        global_ = tree["/global_costmap"]["global_costmap"]["ros__parameters"]
        assert global_["robot_radius"] == 0.33
        assert global_["filters"] == [
            "keepout_filter",
            "keepout_inflation",
            "speed_update_window",
            "speed_filter",
        ]
        assert global_["speed_update_window"] == {
            "plugin": "nav2_costmap_2d::ObstacleLayer",
            "enabled": True,
            "observation_sources": "",
            "footprint_clearing_enabled": True,
            "combination_method": 2,
        }

    def test_the_launched_file_holds_no_yaml_alias(self, tmp_path: Path) -> None:
        import yaml

        path = tmp_path / "customer.yaml"
        shared = {"ros__parameters": {"filters": ["site_filter"], "plugins": ["inflation_layer"]}}
        shared["ros__parameters"]["inflation_layer"] = {
            "plugin": _INFLATION_PLUGIN,
            "inflate_around_unknown": [True],
        }
        path.write_text(yaml.safe_dump({"/**": shared}), encoding="utf-8")
        keepout = inject_keepout_filter_params(path, tmp_path / "keepout.yaml")
        speed = inject_speed_filter_params(keepout, tmp_path / "speed.yaml")
        launched = _build_run_nav2_params(
            speed, tmp_path / "launched.yaml", initial_pose=(0.0, 0.0, 0.0), user_params=True
        )

        text = launched.read_text(encoding="utf-8")
        assert "&id" not in text
        assert "*id" not in text

    def test_the_customers_tree_is_the_one_the_bundle_keeps(self, tmp_path: Path) -> None:
        launched = self._launched(tmp_path)
        assert launched_behavior_tree(launched) == (tmp_path / "tree.xml").resolve()

    @pytest.mark.parametrize(
        ("costmap_key", "entry"),
        [
            ("/local_costmap/local_costmap", "keepout_filter"),
            ("/local_costmap/local_costmap", "site_keepout"),
            ("/**", "site_keepout"),
        ],
    )
    def test_a_customers_own_keepout_filter_is_found(
        self, tmp_path: Path, costmap_key: str, entry: str
    ) -> None:
        import yaml

        block = {"ros__parameters": {"filters": [entry], entry: {"plugin": _KEEPOUT_PLUGIN}}}
        path = tmp_path / "own.yaml"
        path.write_text(yaml.safe_dump({costmap_key: block}), encoding="utf-8")

        found = configured_costmap_filter(path, CostmapFilterKind.KEEPOUT)

        assert found == f"local_costmap.{entry}"


_ENV_ON_72 = {"ROS_DOMAIN_ID": "72", "PATH": "/opt/ros/bin"}


class TestLaunchNav2Environment:
    """A launch given an environment runs itself, its daemon bounce and its queries in it."""

    @patch("simsentry.adapters.nav2.reset_ros2_daemon")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_the_launch_and_its_bounce_take_the_environment(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        mock_reset: MagicMock,
        tmp_path: Path,
    ) -> None:
        map_file = tmp_path / "map.yaml"
        map_file.write_text("image: m.pgm\n", encoding="utf-8")
        params = tmp_path / "params.yaml"
        params.write_text(
            "controller_server:\n  ros__parameters:\n    odom_topic: /odom\n",
            encoding="utf-8",
        )

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 7
        _launch_logs_active(
            mock_popen,
            mock_proc,
            _manager_active_line(_NAVIGATION),
            _manager_active_line(_LOCALIZATION),
        )

        launch_nav2(
            map_yaml=map_file,
            params_file=params,
            initial_pose=(1.0, 2.0, 0.0),
            amcl_base_frame_id="base_link",
            work_dir=tmp_path,
            env=_ENV_ON_72,
            timeout_s=30,
        )

        launch_cmd = mock_popen.call_args[0][0]
        assert not [arg for arg in launch_cmd if arg.startswith("namespace:=")]
        assert mock_popen.call_args.kwargs["env"] == _ENV_ON_72
        mock_reset.assert_called_once_with(env=_ENV_ON_72)
        # The managers reported, so no lifecycle state was queried.
        mock_run.assert_not_called()

        import yaml

        merged = yaml.safe_load((tmp_path / "nav2_params_merged.yaml").read_text())
        assert merged["controller_server"]["ros__parameters"]["odom_topic"] == "/odom"

    @patch("simsentry.adapters.nav2.reset_ros2_daemon")
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.run")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_launch_told_not_to_reset_the_daemon_leaves_it(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        mock_sleep: MagicMock,
        mock_reset: MagicMock,
        tmp_path: Path,
    ) -> None:
        map_file = tmp_path / "map.yaml"
        map_file.write_text("image: m.pgm\n", encoding="utf-8")
        params = tmp_path / "params.yaml"
        params.write_text("amcl:\n  ros__parameters: {}\n", encoding="utf-8")
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.pid = 7
        _launch_logs_active(
            mock_popen,
            mock_proc,
            _manager_active_line(_NAVIGATION),
            _manager_active_line(_LOCALIZATION),
        )

        launch_nav2(
            map_yaml=map_file,
            params_file=params,
            initial_pose=(1.0, 2.0, 0.0),
            work_dir=tmp_path,
            env=_ENV_ON_72,
            reset_daemon=False,
            timeout_s=30,
        )

        assert mock_popen.call_args.kwargs["env"] == _ENV_ON_72
        mock_reset.assert_not_called()


class TestNav2FunctionsRunInTheGivenEnvironment:
    """The publish, echo and action subprocesses run in the environment they are given."""

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_republish_initial_pose(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        _republish_initial_pose(1.0, 2.0, 0.0, env=_ENV_ON_72)
        assert "/initialpose" in mock_run.call_args[0][0]
        assert mock_run.call_args.kwargs["env"] == _ENV_ON_72

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic")
    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_wait_for_localization(
        self,
        mock_run: MagicMock,
        mock_monotonic: MagicMock,
        mock_sleep: MagicMock,
    ) -> None:
        mock_monotonic.side_effect = [0.0, 1.0]
        mock_run.return_value = MagicMock(returncode=0, stdout="position:\n  x: 1.0\n  y: 2.0\n")
        wait_for_localization(1.0, 2.0, 0.0, timeout_s=10, env=_ENV_ON_72)
        assert "/amcl_pose" in mock_run.call_args[0][0]
        assert mock_run.call_args.kwargs["env"] == _ENV_ON_72

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_send_nav_goal(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Goal finished with status: SUCCEEDED\n",
        )
        send_nav_goal(1.0, 2.0, 0.0, env=_ENV_ON_72)
        assert "/navigate_to_pose" in mock_run.call_args[0][0]
        assert mock_run.call_args.kwargs["env"] == _ENV_ON_72

    def test_the_polled_goal_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        launched: dict = {}

        def fake_popen(cmd, **kwargs):
            launched.update(kwargs)
            proc = MagicMock()
            proc.poll.return_value = 0
            proc.returncode = 0
            proc.wait.return_value = 0
            return proc

        monkeypatch.setattr("simsentry.adapters.nav2.popen_session_leader", fake_popen)
        send_nav_goal(1.0, 0.0, 0.0, timeout_s=300, should_timeout=lambda: False, env=_ENV_ON_72)
        assert launched["env"] == {**_ENV_ON_72, "PYTHONUNBUFFERED": "1"}

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_the_daemon_bounce(self, mock_run: MagicMock) -> None:
        reset_ros2_daemon(env=_ENV_ON_72)
        assert [c.args[0] for c in mock_run.call_args_list] == [
            ["ros2", "daemon", "stop"],
            ["ros2", "daemon", "start"],
        ]
        assert [c.kwargs["env"] for c in mock_run.call_args_list] == [_ENV_ON_72, _ENV_ON_72]

    @patch("simsentry.adapters.nav2.subprocess.run")
    def test_an_absent_environment_inherits_this_process(self, mock_run: MagicMock) -> None:
        reset_ros2_daemon()
        assert mock_run.call_args.kwargs["env"] == dict(os.environ)


class TestInjectKeepoutFilterParams:
    """Keepout plugin injection into both costmap scopes."""

    def _stock_like(self, tmp_path: Path) -> Path:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    "controller_server": {"ros__parameters": {"controller_frequency": 20.0}},
                    "local_costmap": {"local_costmap": {"ros__parameters": {"robot_radius": 0.22}}},
                    "global_costmap": {
                        "global_costmap": {"ros__parameters": {"robot_radius": 0.22}}
                    },
                }
            ),
            encoding="utf-8",
        )
        return base

    def test_injects_into_both_costmaps(self, tmp_path: Path) -> None:
        import yaml as _yaml

        out = inject_keepout_filter_params(self._stock_like(tmp_path), tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        for scope in ("local_costmap", "global_costmap"):
            rp = data[scope][scope]["ros__parameters"]
            assert rp["filters"] == ["keepout_filter", "keepout_inflation"]
            assert rp["keepout_filter"]["plugin"] == "nav2_costmap_2d::KeepoutFilter"
            assert rp["keepout_filter"]["enabled"] is True
            assert rp["keepout_filter"]["filter_info_topic"] == KEEPOUT_FILTER_INFO_TOPIC
            # Base values survive the injection.
            assert rp["robot_radius"] == 0.22
        assert data["controller_server"]["ros__parameters"]["controller_frequency"] == 20.0

    def _with_inflation(self, tmp_path: Path, local: dict, global_: dict) -> Path:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    scope: {
                        scope: {
                            "ros__parameters": {
                                "plugins": ["obstacle_layer", "inflation_layer"],
                                "obstacle_layer": {"plugin": "nav2_costmap_2d::ObstacleLayer"},
                                "inflation_layer": inflation,
                            }
                        }
                    }
                    for scope, inflation in (("local_costmap", local), ("global_costmap", global_))
                }
            ),
            encoding="utf-8",
        )
        return base

    def test_each_costmap_inflates_the_zones_with_its_own_settings(self, tmp_path: Path) -> None:
        import yaml as _yaml

        local = {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.40,
            "cost_scaling_factor": 3.0,
        }
        global_ = {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.55,
            "cost_scaling_factor": 2.5,
        }
        out = inject_keepout_filter_params(
            self._with_inflation(tmp_path, local, global_), tmp_path / "out.yaml"
        )
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        for scope, inflation in (("local_costmap", local), ("global_costmap", global_)):
            rp = data[scope][scope]["ros__parameters"]
            assert rp["filters"] == ["keepout_filter", "keepout_inflation"]
            assert rp["keepout_inflation"] == inflation
            assert rp["plugins"] == ["obstacle_layer", "inflation_layer"]

    def test_the_keepout_inflation_follows_the_keepout_filter(self, tmp_path: Path) -> None:
        import yaml as _yaml

        inflation = {"plugin": "nav2_costmap_2d::InflationLayer", "inflation_radius": 0.40}
        base = self._with_inflation(tmp_path, inflation, inflation)
        once = inject_keepout_filter_params(base, tmp_path / "once.yaml")
        twice = inject_keepout_filter_params(once, tmp_path / "twice.yaml")
        with_speed = inject_speed_filter_params(twice, tmp_path / "speed.yaml")
        data = _yaml.safe_load(with_speed.read_text(encoding="utf-8"))
        assert data["global_costmap"]["global_costmap"]["ros__parameters"]["filters"] == [
            "keepout_filter",
            "keepout_inflation",
            "speed_update_window",
            "speed_filter",
        ]
        assert data["local_costmap"]["local_costmap"]["ros__parameters"]["filters"] == [
            "keepout_filter",
            "keepout_inflation",
        ]

    def test_inflation_settings_in_a_wildcard_block_are_read(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    "/**": {
                        "ros__parameters": {
                            "inflation_layer": {
                                "plugin": "nav2_costmap_2d::InflationLayer",
                                "inflation_radius": 0.55,
                                "cost_scaling_factor": 3.0,
                            }
                        }
                    },
                    "local_costmap": {
                        "local_costmap": {
                            "ros__parameters": {
                                "plugins": ["inflation_layer"],
                                "inflation_layer": {"inflation_radius": 0.35},
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        out = inject_keepout_filter_params(base, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        local = data["local_costmap"]["local_costmap"]["ros__parameters"]
        assert local["keepout_inflation"] == {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.35,
            "cost_scaling_factor": 3.0,
        }
        global_rp = data["global_costmap"]["global_costmap"]["ros__parameters"]
        assert global_rp["keepout_inflation"] == {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.55,
            "cost_scaling_factor": 3.0,
        }

    def test_nav2_default_layers_take_their_default_types(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    "local_costmap": {"local_costmap": {"ros__parameters": {"robot_radius": 0.22}}},
                    "global_costmap": {
                        "global_costmap": {
                            "ros__parameters": {
                                "plugins": ["static_layer", "obstacle_layer", "inflation_layer"],
                                "inflation_layer": {"inflation_radius": 0.50},
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        out = inject_keepout_filter_params(base, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        local = data["local_costmap"]["local_costmap"]["ros__parameters"]
        assert local["keepout_inflation"] == {"plugin": "nav2_costmap_2d::InflationLayer"}
        global_rp = data["global_costmap"]["global_costmap"]["ros__parameters"]
        assert global_rp["filters"] == ["keepout_filter", "keepout_inflation"]
        assert global_rp["keepout_inflation"] == {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.50,
        }

    def test_a_costmap_without_an_inflation_layer_gets_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    scope: {
                        scope: {
                            "ros__parameters": {
                                "plugins": ["obstacle_layer"],
                                "obstacle_layer": {"plugin": "nav2_costmap_2d::ObstacleLayer"},
                            }
                        }
                    }
                    for scope in ("local_costmap", "global_costmap")
                }
            ),
            encoding="utf-8",
        )
        with caplog.at_level("WARNING", logger="simsentry.adapters.nav2"):
            out = inject_keepout_filter_params(base, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        for scope in ("local_costmap", "global_costmap"):
            rp = data[scope][scope]["ros__parameters"]
            assert rp["filters"] == ["keepout_filter"]
            assert "keepout_inflation" not in rp
            assert f"{scope} loads no nav2_costmap_2d::InflationLayer" in caplog.text

    def test_a_stock_shaped_file_inflates_with_its_own_settings(self, tmp_path: Path) -> None:
        import yaml as _yaml

        fixture = Path(__file__).parent / "fixtures" / "nav2_params_diffbot.yaml"
        stock_shaped = _yaml.safe_load(fixture.read_text(encoding="utf-8"))
        out = inject_keepout_filter_params(fixture, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        for scope in ("local_costmap", "global_costmap"):
            rp = data[scope][scope]["ros__parameters"]
            assert rp["filters"] == ["keepout_filter", "keepout_inflation"]
            own = stock_shaped[scope][scope]["ros__parameters"]["inflation_layer"]
            assert rp["keepout_inflation"] == own

    def test_appends_to_existing_filters_list(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    "local_costmap": {
                        "local_costmap": {"ros__parameters": {"filters": ["speed_filter"]}}
                    },
                }
            ),
            encoding="utf-8",
        )
        out = inject_keepout_filter_params(base, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        rp = data["local_costmap"]["local_costmap"]["ros__parameters"]
        assert rp["filters"] == ["speed_filter", "keepout_filter", "keepout_inflation"]

    @patch("simsentry.adapters.nav2._resolve_nav2_default_params")
    def test_none_base_starts_from_stock_defaults(
        self, mock_resolve: MagicMock, tmp_path: Path
    ) -> None:
        import yaml as _yaml

        mock_resolve.return_value = self._stock_like(tmp_path)
        out = inject_keepout_filter_params(None, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        assert "keepout_filter" in data["global_costmap"]["global_costmap"]["ros__parameters"]
        mock_resolve.assert_called_once()


class TestConfiguredKeepoutFilter:
    """A keepout filter a costmap loads is found under any entry name."""

    def test_none_path_is_not_configured(self) -> None:
        assert configured_costmap_filter(None, CostmapFilterKind.KEEPOUT) is None

    def test_plain_params_not_configured(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "local_costmap:\n  local_costmap:\n    ros__parameters:\n      robot_radius: 0.22\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) is None

    def test_a_block_under_the_own_key_the_filters_list_omits_is_not_loaded(
        self, tmp_path: Path
    ) -> None:
        """A leftover block is never loaded, so the run's own filter replaces it."""
        p = tmp_path / "p.yaml"
        p.write_text(
            "local_costmap:\n  local_costmap:\n    ros__parameters:\n"
            "      keepout_filter:\n        plugin: nav2_costmap_2d::KeepoutFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) is None

    def test_detects_the_own_key_the_filters_list_names(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [keepout_filter]\n"
            "      keepout_filter:\n        plugin: nav2_costmap_2d::KeepoutFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) == (
            "global_costmap.keepout_filter"
        )

    def test_detects_filters_list_entry(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "local_costmap:\n  local_costmap:\n    ros__parameters:\n"
            "      filters: [keepout_filter]\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) == (
            "local_costmap.keepout_filter"
        )

    def test_detects_the_plugin_under_another_entry_name(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [my_keepout]\n"
            "      my_keepout:\n        plugin: nav2_costmap_2d::KeepoutFilter\n"
            "        filter_info_topic: /my/costmap_filter_info\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) == (
            "global_costmap.my_keepout"
        )

    def test_a_speed_entry_under_another_name_is_not_a_keepout(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [my_limits]\n"
            "      my_limits:\n        plugin: nav2_costmap_2d::SpeedFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) is None
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) == "global_costmap.my_limits"

    def test_a_plugin_block_the_filters_list_omits_is_not_loaded(self, tmp_path: Path) -> None:
        """Nav2 instantiates only the entries the list names, so nothing owns that block."""
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: []\n"
            "      my_keepout:\n        plugin: nav2_costmap_2d::KeepoutFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) is None

    def test_an_entry_without_a_block_is_not_configured(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [my_keepout]\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.KEEPOUT) is None

    def test_unreadable_file_is_not_configured(self, tmp_path: Path) -> None:
        assert (
            configured_costmap_filter(tmp_path / "missing.yaml", CostmapFilterKind.KEEPOUT) is None
        )


class TestInjectSpeedFilterParams:
    """The speed filter goes into the global costmap only, and names its limit topic."""

    _UPDATE_WINDOW = {
        "plugin": "nav2_costmap_2d::ObstacleLayer",
        "enabled": True,
        "observation_sources": "",
        "footprint_clearing_enabled": True,
        "combination_method": 2,
    }

    def _stock_like(self, tmp_path: Path) -> Path:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            _yaml.dump(
                {
                    "controller_server": {"ros__parameters": {"controller_frequency": 20.0}},
                    "local_costmap": {"local_costmap": {"ros__parameters": {"robot_radius": 0.22}}},
                    "global_costmap": {
                        "global_costmap": {"ros__parameters": {"robot_radius": 0.22}}
                    },
                }
            ),
            encoding="utf-8",
        )
        return base

    def test_injects_into_the_global_costmap_only(self, tmp_path: Path) -> None:
        import yaml as _yaml

        out = inject_speed_filter_params(self._stock_like(tmp_path), tmp_path / "out.yaml")

        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        global_rp = data["global_costmap"]["global_costmap"]["ros__parameters"]
        assert global_rp["filters"] == ["speed_update_window", "speed_filter"]
        assert global_rp["speed_filter"] == {
            "plugin": "nav2_costmap_2d::SpeedFilter",
            "enabled": True,
            "filter_info_topic": SPEED_FILTER_INFO_TOPIC,
            "speed_limit_topic": SPEED_LIMIT_TOPIC,
        }
        assert global_rp["robot_radius"] == 0.22
        local_rp = data["local_costmap"]["local_costmap"]["ros__parameters"]
        assert "filters" not in local_rp
        assert "speed_filter" not in local_rp
        assert "speed_update_window" not in local_rp

    def test_an_obstacle_layer_with_no_source_precedes_the_speed_filter(
        self, tmp_path: Path
    ) -> None:
        import yaml as _yaml

        out = inject_speed_filter_params(self._stock_like(tmp_path), tmp_path / "out.yaml")

        global_rp = _yaml.safe_load(out.read_text(encoding="utf-8"))["global_costmap"][
            "global_costmap"
        ]["ros__parameters"]
        assert global_rp["speed_update_window"] == self._UPDATE_WINDOW
        assert "plugins" not in global_rp

    def test_the_costmaps_own_layers_do_not_change_the_added_layer(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            "global_costmap:\n"
            "  global_costmap:\n"
            "    ros__parameters:\n"
            "      plugins: [static_layer, inflation_layer]\n"
            "      static_layer:\n"
            "        plugin: nav2_costmap_2d::StaticLayer\n"
            "      inflation_layer:\n"
            "        plugin: nav2_costmap_2d::InflationLayer\n",
            encoding="utf-8",
        )
        out = inject_speed_filter_params(base, tmp_path / "out.yaml")
        rp = _yaml.safe_load(out.read_text(encoding="utf-8"))["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]
        assert rp["plugins"] == ["static_layer", "inflation_layer"]
        assert rp["filters"] == ["speed_update_window", "speed_filter"]
        assert rp["speed_update_window"] == self._UPDATE_WINDOW

    def test_an_entry_of_the_same_name_is_replaced(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            "global_costmap:\n"
            "  global_costmap:\n"
            "    ros__parameters:\n"
            "      filters: [speed_update_window, site_filter]\n"
            "      speed_update_window:\n"
            "        plugin: nav2_costmap_2d::BinaryFilter\n"
            "      site_filter:\n"
            "        plugin: nav2_costmap_2d::BinaryFilter\n",
            encoding="utf-8",
        )
        out = inject_speed_filter_params(base, tmp_path / "out.yaml")
        rp = _yaml.safe_load(out.read_text(encoding="utf-8"))["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]
        assert rp["filters"] == ["site_filter", "speed_update_window", "speed_filter"]
        assert rp["speed_update_window"] == self._UPDATE_WINDOW
        assert rp["site_filter"] == {"plugin": "nav2_costmap_2d::BinaryFilter"}

    def test_controller_server_subscribes_on_the_same_topic(self, tmp_path: Path) -> None:
        import yaml as _yaml

        out = inject_speed_filter_params(self._stock_like(tmp_path), tmp_path / "out.yaml")

        controller = _yaml.safe_load(out.read_text(encoding="utf-8"))["controller_server"]
        assert controller["ros__parameters"]["speed_limit_topic"] == SPEED_LIMIT_TOPIC
        assert controller["ros__parameters"]["controller_frequency"] == 20.0
        assert SPEED_LIMIT_TOPIC.startswith("/")

    def test_appends_to_existing_filters_list(self, tmp_path: Path) -> None:
        import yaml as _yaml

        base = tmp_path / "base.yaml"
        base.write_text(
            "global_costmap:\n"
            "  global_costmap:\n"
            "    ros__parameters:\n"
            "      filters: [keepout_filter]\n"
            "      keepout_filter:\n"
            "        plugin: nav2_costmap_2d::KeepoutFilter\n",
            encoding="utf-8",
        )
        out = inject_speed_filter_params(base, tmp_path / "out.yaml")
        rp = _yaml.safe_load(out.read_text(encoding="utf-8"))["global_costmap"]["global_costmap"][
            "ros__parameters"
        ]
        assert rp["filters"] == ["keepout_filter", "speed_update_window", "speed_filter"]
        assert rp["keepout_filter"]["plugin"] == "nav2_costmap_2d::KeepoutFilter"

    def test_chains_after_the_keepout_injection(self, tmp_path: Path) -> None:
        import yaml as _yaml

        keepout_out = inject_keepout_filter_params(
            self._stock_like(tmp_path), tmp_path / "keepout.yaml"
        )
        out = inject_speed_filter_params(keepout_out, tmp_path / "speed.yaml")

        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        global_rp = data["global_costmap"]["global_costmap"]["ros__parameters"]
        local_rp = data["local_costmap"]["local_costmap"]["ros__parameters"]
        assert global_rp["filters"] == [
            "keepout_filter",
            "keepout_inflation",
            "speed_update_window",
            "speed_filter",
        ]
        assert local_rp["filters"] == ["keepout_filter", "keepout_inflation"]

    def test_injection_is_idempotent(self, tmp_path: Path) -> None:
        import yaml as _yaml

        first = inject_speed_filter_params(self._stock_like(tmp_path), tmp_path / "one.yaml")
        second = inject_speed_filter_params(first, tmp_path / "two.yaml")
        rp = _yaml.safe_load(second.read_text(encoding="utf-8"))["global_costmap"][
            "global_costmap"
        ]["ros__parameters"]
        assert rp["filters"] == ["speed_update_window", "speed_filter"]
        assert rp["speed_update_window"] == self._UPDATE_WINDOW

    def test_none_base_starts_from_stock_defaults(self, tmp_path: Path) -> None:
        import yaml as _yaml

        stock = self._stock_like(tmp_path)
        with patch("simsentry.adapters.nav2._resolve_nav2_default_params", return_value=stock):
            out = inject_speed_filter_params(None, tmp_path / "out.yaml")
        data = _yaml.safe_load(out.read_text(encoding="utf-8"))
        assert "speed_filter" in data["global_costmap"]["global_costmap"]["ros__parameters"]


class TestConfiguredSpeedFilter:
    """A speed filter a costmap loads is found under any entry name."""

    def test_none_params_is_not_configured(self) -> None:
        assert configured_costmap_filter(None, CostmapFilterKind.SPEED) is None

    def test_stock_like_params_is_not_configured(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n      robot_radius: 0.22\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) is None

    def test_a_listed_block_in_either_costmap_counts(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "local_costmap:\n  local_costmap:\n    ros__parameters:\n"
            "      filters: [speed_filter]\n"
            "      speed_filter:\n        plugin: nav2_costmap_2d::SpeedFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) == "local_costmap.speed_filter"

    def test_a_block_the_filters_list_omits_does_not_count(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [keepout_filter]\n"
            "      speed_filter:\n        plugin: nav2_costmap_2d::SpeedFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) is None

    def test_filters_list_entry_counts(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [speed_filter]\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) == (
            "global_costmap.speed_filter"
        )

    def test_keepout_filter_alone_does_not_count(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [keepout_filter]\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) is None

    def test_detects_the_plugin_under_another_entry_name(self, tmp_path: Path) -> None:
        p = tmp_path / "p.yaml"
        p.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [dock_limits]\n"
            "      dock_limits:\n        plugin: nav2_costmap_2d::SpeedFilter\n",
            encoding="utf-8",
        )
        assert configured_costmap_filter(p, CostmapFilterKind.SPEED) == "global_costmap.dock_limits"

    def test_missing_file_is_not_configured(self, tmp_path: Path) -> None:
        assert configured_costmap_filter(tmp_path / "missing.yaml", CostmapFilterKind.SPEED) is None


def _change_state_text(success: bool, label: str) -> str:
    """Return what ``ros2 service call`` prints for a ``change_state`` answered with *success*."""
    return (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.ChangeState_Request(transition="
        f"lifecycle_msgs.msg.Transition(id=0, label='{label}'))\n\n"
        f"response:\nlifecycle_msgs.srv.ChangeState_Response(success={success})\n\n"
    )


def _get_state_text(label: str, state_id: int) -> str:
    """Return what ``ros2 service call`` prints for a ``get_state`` answered with *label*."""
    return (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.GetState_Request()\n\n"
        "response:\nlifecycle_msgs.srv.GetState_Response(current_state="
        f"lifecycle_msgs.msg.State(id={state_id}, label='{label}'))\n\n"
    )


_SIGINT_TEXT = (
    "waiting for service to become available...\n"
    "failed to check service availability: rcl node's context is invalid, at ./src/rcl/node.c:428\n"
)


class _FakeCli:
    """A fake ``ros2 service call`` process whose first *hangs* waits time out before it answers."""

    def __init__(
        self, output: str = "", returncode: int = 0, *, hangs: int = 0, heeds_sigint: bool = True
    ) -> None:
        self.output = output
        self.returncode = returncode
        self.signals: list[int] = []
        self.killed = False
        self.timeouts: list[float | None] = []
        self._hangs = hangs
        self._heeds_sigint = heeds_sigint

    def communicate(self, timeout: float | None = None) -> tuple[str, None]:
        self.timeouts.append(timeout)
        if self._hangs > 0:
            self._hangs -= 1
            raise subprocess.TimeoutExpired(cmd="ros2", timeout=timeout or 0.0)
        return self.output, None

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)
        if sig == signal.SIGINT and self._heeds_sigint:
            self._hangs = 0
            self.output = _SIGINT_TEXT
            self.returncode = 1

    def kill(self) -> None:
        self.killed = True
        self._hangs = 0
        self.output = ""
        self.returncode = -9


def _lifecycle_cli(scripted=None, default=None):
    """Return a ``subprocess.Popen`` side effect that answers lifecycle service calls.

    *scripted* maps ``(service, label)``, the label ``None`` for ``get_state``, to the
    fakes handed out in order. *default* is asked next. Then a transition answers
    ``success=True`` and ``get_state`` answers ``unconfigured``. Every fake handed
    out is on ``popen.made``.
    """
    queues = {key: list(fakes) for key, fakes in (scripted or {}).items()}
    made: list[_FakeCli] = []

    def popen(cmd: list[str], **_kwargs: object) -> _FakeCli:
        service = cmd[3]
        label = cmd[5].partition("label: ")[2].rstrip("}") if len(cmd) > 5 else None
        fake = None
        queue = queues.get((service, label))
        if queue:
            fake = queue.pop(0)
        elif default is not None:
            fake = default(service, label)
        if fake is None:
            if label is None:
                fake = _FakeCli(_get_state_text("unconfigured", 1))
            else:
                fake = _FakeCli(_change_state_text(True, label))
        made.append(fake)
        return fake

    popen.made = made
    return popen


def _cli_calls(mock_cli: MagicMock, node: str) -> list[str]:
    """Return the transition labels sent to *node* and its ``get_state`` reads, in order."""
    labels = []
    for call in mock_cli.call_args_list:
        cmd = call.args[0]
        assert cmd[:3] == ["ros2", "service", "call"]
        if cmd[3].rsplit("/", 1)[0] != node:
            continue
        labels.append(cmd[5].partition("label: ")[2].rstrip("}") if len(cmd) > 5 else "get_state")
    return labels


def _ticking_clock(step: float):
    """Return a ``time.monotonic`` stand-in that advances *step* seconds per read."""
    now = [0.0]

    def monotonic() -> float:
        now[0] += step
        return now[0]

    return monotonic


def _two_live_procs() -> list[MagicMock]:
    procs = [MagicMock(pid=101), MagicMock(pid=102)]
    for p in procs:
        p.poll.return_value = None
    return procs


class TestLaunchCostmapFilterServers:
    """Both servers of a filter launch as session leaders and reach 'active'."""

    @pytest.fixture()
    def mask_yaml(self, tmp_path: Path) -> Path:
        p = tmp_path / "mask.yaml"
        p.write_text("image: mask.pgm\nresolution: 0.05\n", encoding="utf-8")
        return p

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_keepout_servers_launch_and_activate(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        procs = _two_live_procs()
        mock_popen.side_effect = procs
        mock_cli.side_effect = _lifecycle_cli()

        result = launch_costmap_filter_servers(
            CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work"
        )

        assert result == procs
        mask_cmd = mock_popen.call_args_list[0].args[0]
        info_cmd = mock_popen.call_args_list[1].args[0]
        assert "map_server" in mask_cmd
        assert "__node:=filter_mask_server" in mask_cmd
        assert f"yaml_filename:={mask_yaml.resolve()}" in mask_cmd
        assert f"topic_name:={KEEPOUT_MASK_TOPIC}" in mask_cmd
        assert "frame_id:=map" in mask_cmd
        assert "costmap_filter_info_server" in info_cmd
        assert "__node:=costmap_filter_info_server" in info_cmd
        assert f"mask_topic:={KEEPOUT_MASK_TOPIC}" in info_cmd
        assert f"filter_info_topic:={KEEPOUT_FILTER_INFO_TOPIC}" in info_cmd
        assert "type:=0" in info_cmd
        assert "base:=0.0" in info_cmd
        assert "multiplier:=1.0" in info_cmd
        log_paths = [c.kwargs["log_path"] for c in mock_popen.call_args_list]
        assert log_paths == [
            tmp_path / "work" / "keepout_mask_server.log",
            tmp_path / "work" / "keepout_info_server.log",
        ]
        # configure + activate for each of the two nodes, each as a service call to the node itself.
        assert _cli_calls(mock_cli, "/filter_mask_server") == ["configure", "activate"]
        assert _cli_calls(mock_cli, "/costmap_filter_info_server") == ["configure", "activate"]
        assert mock_cli.call_args_list[0].args[0] == [
            "ros2",
            "service",
            "call",
            "/filter_mask_server/change_state",
            "lifecycle_msgs/srv/ChangeState",
            "{transition: {label: configure}}",
        ]

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_the_servers_and_their_lifecycle_calls_run_in_the_given_environment(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        procs = _two_live_procs()
        mock_popen.side_effect = procs
        mock_cli.side_effect = _lifecycle_cli()

        launch_costmap_filter_servers(
            CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work", env=_ENV_ON_72
        )

        mask_cmd = mock_popen.call_args_list[0].args[0]
        info_cmd = mock_popen.call_args_list[1].args[0]
        assert not [arg for arg in mask_cmd + info_cmd if arg.startswith("__ns:=")]
        # Absolute, so the costmap node one level below resolves them here.
        assert f"topic_name:={KEEPOUT_MASK_TOPIC}" in mask_cmd
        assert f"mask_topic:={KEEPOUT_MASK_TOPIC}" in info_cmd
        assert f"filter_info_topic:={KEEPOUT_FILTER_INFO_TOPIC}" in info_cmd
        assert [c.kwargs["env"] for c in mock_popen.call_args_list] == [_ENV_ON_72, _ENV_ON_72]
        assert _cli_calls(mock_cli, "/filter_mask_server") == ["configure", "activate"]
        assert _cli_calls(mock_cli, "/costmap_filter_info_server") == ["configure", "activate"]
        assert [c.kwargs["env"] for c in mock_cli.call_args_list] == [_ENV_ON_72] * 4

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_speed_servers_publish_absolute_limits_at_the_mask_step(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        procs = _two_live_procs()
        mock_popen.side_effect = procs
        mock_cli.side_effect = _lifecycle_cli()

        result = launch_costmap_filter_servers(
            CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work"
        )

        assert result == procs
        mask_cmd = mock_popen.call_args_list[0].args[0]
        info_cmd = mock_popen.call_args_list[1].args[0]
        assert "map_server" in mask_cmd
        assert "__node:=speed_filter_mask_server" in mask_cmd
        assert f"topic_name:={SPEED_MASK_TOPIC}" in mask_cmd
        assert "costmap_filter_info_server" in info_cmd
        assert "__node:=speed_costmap_filter_info_server" in info_cmd
        assert f"mask_topic:={SPEED_MASK_TOPIC}" in info_cmd
        assert f"filter_info_topic:={SPEED_FILTER_INFO_TOPIC}" in info_cmd
        # CostmapFilterInfo type 2: absolute m/s, limit = base + multiplier * cell.
        assert "type:=2" in info_cmd
        assert "base:=0.0" in info_cmd
        assert f"multiplier:={SPEED_MASK_STEP_MPS}" in info_cmd
        log_paths = [c.kwargs["log_path"] for c in mock_popen.call_args_list]
        assert log_paths == [
            tmp_path / "work" / "speed_mask_server.log",
            tmp_path / "work" / "speed_info_server.log",
        ]
        assert _cli_calls(mock_cli, "/speed_filter_mask_server") == ["configure", "activate"]
        assert _cli_calls(mock_cli, "/speed_costmap_filter_info_server") == [
            "configure",
            "activate",
        ]

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_kinds_share_no_node_name_or_topic(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """A seed with both zone kinds runs both filters side by side."""
        mock_popen.side_effect = _two_live_procs() + _two_live_procs()
        mock_cli.side_effect = _lifecycle_cli()

        launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")
        launch_costmap_filter_servers(CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work")

        def _ros_args(cmd: list[str]) -> set[str]:
            return {
                arg
                for arg in cmd
                if arg.startswith(
                    ("__node:=", "topic_name:=", "mask_topic:=", "filter_info_topic:=")
                )
            }

        keepout_args = _ros_args(mock_popen.call_args_list[0].args[0]) | _ros_args(
            mock_popen.call_args_list[1].args[0]
        )
        speed_args = _ros_args(mock_popen.call_args_list[2].args[0]) | _ros_args(
            mock_popen.call_args_list[3].args[0]
        )
        assert keepout_args
        assert speed_args
        assert keepout_args.isdisjoint(speed_args)
        assert COSTMAP_FILTER_LOG_NAMES == (
            "keepout_mask_server.log",
            "keepout_info_server.log",
            "speed_mask_server.log",
            "speed_info_server.log",
        )

    @patch("simsentry.adapters.nav2.os.cpu_count", return_value=8)
    @patch("simsentry.adapters.nav2.os.getloadavg", return_value=(3.3, 2.0, 1.0))
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_activation_timeout_raises_and_tears_down(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_load: MagicMock,
        mock_cpus: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        mock_popen.side_effect = _two_live_procs()
        mock_cli.side_effect = _lifecycle_cli()

        with pytest.raises(CostmapFilterActivationTimeoutError) as caught:
            launch_costmap_filter_servers(
                CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work", timeout_s=0
            )

        assert str(caught.value) == (
            "Speed filter servers did not reach 'active' within 0 s. Still waiting on: "
            "speed mask server (no call answered), speed filter info server (no call answered).\n"
            "Load average 3.3 on 8 CPUs when the wait ended. The servers' logs are "
            "speed_mask_server.log and speed_info_server.log in the replay bundle.\n"
            "No lifecycle call was made."
        )
        assert mock_cli.call_count == 0
        assert mock_term.call_count == 2

    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_premature_server_exit_raises_named_error(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        dead = MagicMock(pid=101)
        dead.poll.return_value = 1
        dead.returncode = 1
        alive = MagicMock(pid=102)
        alive.poll.return_value = None
        mock_popen.side_effect = [dead, alive]
        mock_cli.side_effect = _lifecycle_cli()

        with pytest.raises(CostmapFilterServerExitedError) as caught:
            launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")

        assert str(caught.value).startswith(
            "keepout mask server (ros2 run nav2_map_server map_server) exited with code 1 "
            "before it was activated. Its log is keepout_mask_server.log in the replay bundle.\n"
            "Log tail:\n"
        )

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_server_that_died_after_its_activation_says_so(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        mask = MagicMock(pid=101)
        mask.poll.side_effect = itertools.chain([None], itertools.repeat(1))
        mask.returncode = 1
        info = MagicMock(pid=102)
        info.poll.return_value = None
        mock_popen.side_effect = [mask, info]

        def info_refuses(service: str, label: str | None) -> _FakeCli | None:
            if service == "/costmap_filter_info_server/change_state":
                return _FakeCli(_change_state_text(False, label or ""))
            return None

        mock_cli.side_effect = _lifecycle_cli(default=info_refuses)

        with pytest.raises(CostmapFilterServerExitedError) as caught:
            launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")

        assert str(caught.value).startswith(
            "keepout mask server (ros2 run nav2_map_server map_server) exited with code 1 "
            "after it was activated. Its log is keepout_mask_server.log in the replay bundle.\n"
        )
        assert mock_term.call_count == 2

    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_server_that_died_of_a_signal_names_it_from_ros2_runs_exit(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """ros2 run printed its node's signal and exited 245."""
        work = tmp_path / "work"
        work.mkdir()
        (work / "speed_info_server.log").write_text(
            "[INFO] [1791703039.205753520] [costmap_filter_info_server]: This is costmap "
            "filter info publisher\n"
            "[INFO] [1791703039.220453963] [speed_costmap_filter_info_server]: \n"
            "\tspeed_costmap_filter_info_server lifecycle node launched. \n"
            "\tWaiting on external lifecycle transitions to activate\n"
            "\tSee https://design.ros2.org/articles/node_lifecycle.html for more information.\n"
            "[ros2run]: Segmentation fault\n",
            encoding="utf-8",
        )
        alive = MagicMock(pid=101)
        alive.poll.return_value = None
        dead = MagicMock(pid=102)
        dead.poll.return_value = 245
        dead.returncode = 245
        mock_popen.side_effect = [alive, dead]
        mock_cli.side_effect = _lifecycle_cli()

        with pytest.raises(CostmapFilterServerExitedError) as caught:
            launch_costmap_filter_servers(CostmapFilterKind.SPEED, mask_yaml, work)

        first, pointer, *tail = str(caught.value).split("\n")
        assert first == (
            "speed filter info server (ros2 run nav2_map_server costmap_filter_info_server) "
            "died of signal SIGSEGV (exit code 245) before it was activated. Its log is "
            "speed_info_server.log in the replay bundle."
        )
        assert pointer == "Log tail:"
        assert tail[-1] == "[ros2run]: Segmentation fault"
        assert mock_term.call_count == 2

    def test_missing_mask_yaml_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Speed mask YAML not found"):
            launch_costmap_filter_servers(
                CostmapFilterKind.SPEED, tmp_path / "missing.yaml", tmp_path / "work"
            )

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_held_answer_is_read_back_and_the_transition_is_not_sent_again(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """A configure whose answer outlives the call's budget is stopped, then the state is read."""
        procs = _two_live_procs()
        mock_popen.side_effect = procs
        held = _FakeCli(hangs=1)
        mock_cli.side_effect = _lifecycle_cli(
            {
                ("/filter_mask_server/change_state", "configure"): [held],
                ("/filter_mask_server/get_state", None): [_FakeCli(_get_state_text("inactive", 2))],
            }
        )

        result = launch_costmap_filter_servers(
            CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work"
        )

        assert result == procs
        assert _cli_calls(mock_cli, "/filter_mask_server") == ["configure", "get_state", "activate"]
        assert _cli_calls(mock_cli, "/costmap_filter_info_server") == ["configure", "activate"]
        assert held.signals == [signal.SIGINT]
        assert not held.killed
        mock_sleep.assert_not_called()

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_state_still_in_transition_is_read_again_and_nothing_is_sent(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """A server still inside its configure callback is asked for its state, not sent a transition."""
        mock_popen.side_effect = _two_live_procs()
        mock_cli.side_effect = _lifecycle_cli(
            {
                ("/filter_mask_server/change_state", "configure"): [_FakeCli(hangs=1)],
                ("/filter_mask_server/get_state", None): [
                    _FakeCli(_get_state_text("configuring", 10)),
                    _FakeCli(_get_state_text("configuring", 10)),
                    _FakeCli(_get_state_text("inactive", 2)),
                ],
            }
        )

        launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")

        assert _cli_calls(mock_cli, "/filter_mask_server") == [
            "configure",
            "get_state",
            "get_state",
            "get_state",
            "activate",
        ]
        mock_sleep.assert_called_once_with(1.0)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_refused_transition_is_sent_again_only_after_the_pause(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """A configure the server answers with success=False is followed by a state read and a pause."""
        mock_popen.side_effect = _two_live_procs()
        mock_cli.side_effect = _lifecycle_cli(
            {
                ("/filter_mask_server/change_state", "configure"): [
                    _FakeCli(_change_state_text(False, "configure"))
                ],
            }
        )

        launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")

        assert _cli_calls(mock_cli, "/filter_mask_server") == [
            "configure",
            "get_state",
            "configure",
            "activate",
        ]
        mock_sleep.assert_called_once_with(1.0)

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_an_interrupted_launcher_kills_its_call_and_its_servers(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        mock_popen.side_effect = _two_live_procs()
        interrupted = _FakeCli()
        interrupted.communicate = MagicMock(side_effect=KeyboardInterrupt)
        mock_cli.side_effect = _lifecycle_cli(
            {("/filter_mask_server/change_state", "configure"): [interrupted]}
        )

        with pytest.raises(KeyboardInterrupt):
            launch_costmap_filter_servers(CostmapFilterKind.KEEPOUT, mask_yaml, tmp_path / "work")

        assert interrupted.killed
        assert mock_term.call_count == 2

    @patch("simsentry.adapters.nav2.os.cpu_count", return_value=16)
    @patch("simsentry.adapters.nav2.os.getloadavg", return_value=(31.2, 30.0, 28.0))
    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic", side_effect=_ticking_clock(0.5))
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_the_timeout_text_names_the_states_the_load_the_logs_and_every_call(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_clock: MagicMock,
        mock_sleep: MagicMock,
        mock_load: MagicMock,
        mock_cpus: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """The mask server refuses every configure, and the info server never answers."""

        def answers(service: str, label: str | None) -> _FakeCli:
            if service.startswith("/speed_filter_mask_server/"):
                if label is None:
                    return _FakeCli(_get_state_text("unconfigured", 1))
                return _FakeCli(_change_state_text(False, label))
            return _FakeCli("waiting for service to become available...\n", returncode=1)

        mock_popen.side_effect = _two_live_procs()
        cli = _lifecycle_cli(default=answers)
        mock_cli.side_effect = cli

        with pytest.raises(CostmapFilterActivationTimeoutError) as caught:
            launch_costmap_filter_servers(
                CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work", timeout_s=20
            )

        first, load, heading, *call_lines = str(caught.value).split("\n")
        assert re.fullmatch(
            r"Speed filter servers did not reach 'active' within 20 s\. Still waiting on: "
            r"speed mask server \(state unconfigured at \+\d+\.\d s\), "
            r"speed filter info server \(no call answered\)\.",
            first,
        ), first
        assert load == (
            "Load average 31.2 on 16 CPUs when the wait ended. The servers' logs are "
            "speed_mask_server.log and speed_info_server.log in the replay bundle."
        )
        assert heading == "Lifecycle calls, timed from the servers' launch:"
        single = r"^  speed (mask server|filter info server) (configure|get_state) at \+\d+\.\d s: "
        grouped = (
            r"^  speed (mask server|filter info server) (configure|get_state), \d+ times from "
            r"\+\d+\.\d s to \+\d+\.\d s: "
        )
        answer = (
            r"(success=False|state unconfigured|exit 1: waiting for service to become "
            r"available\.\.\.) \((\d+\.\d s|\d+\.\d s each|\d+\.\d to \d+\.\d s each)\)$"
        )
        for line in call_lines:
            assert re.match(single + answer, line) or re.match(grouped + answer, line), line
        assert any("speed mask server configure" in line for line in call_lines)
        assert any("speed mask server get_state" in line for line in call_lines)
        assert any("speed filter info server configure" in line for line in call_lines)
        assert any(" times from " in line for line in call_lines)
        assert len(call_lines) == 4
        assert all(
            timeout <= 10.0 for fake in cli.made for timeout in fake.timeouts if timeout is not None
        )
        assert mock_term.call_count == 2

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic", side_effect=_ticking_clock(0.5))
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_server_that_died_in_the_last_round_is_named_and_not_timed_out(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_clock: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """The mask server dies while its configure waits, and the budget ends in that round."""
        mask = MagicMock(pid=101)
        mask.poll.side_effect = itertools.chain([None], itertools.repeat(245))
        mask.returncode = 245
        info = MagicMock(pid=102)
        info.poll.return_value = None
        mock_popen.side_effect = [mask, info]
        mock_cli.side_effect = _lifecycle_cli(
            {("/speed_filter_mask_server/change_state", "configure"): [_FakeCli(hangs=1)]}
        )

        with pytest.raises(CostmapFilterServerExitedError) as caught:
            launch_costmap_filter_servers(
                CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work", timeout_s=2
            )

        assert str(caught.value).startswith(
            "speed mask server (ros2 run nav2_map_server map_server) "
        )
        assert "before it was activated" in str(caught.value)
        assert mock_term.call_count == 2

    @patch("simsentry.adapters.nav2.time.sleep")
    @patch("simsentry.adapters.nav2.time.monotonic", side_effect=_ticking_clock(0.5))
    @patch("simsentry.adapters.nav2.terminate_process_group")
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    @patch("simsentry.adapters.nav2.popen_session_leader")
    def test_a_pending_server_with_no_state_read_names_its_last_answer(
        self,
        mock_popen: MagicMock,
        mock_cli: MagicMock,
        mock_term: MagicMock,
        mock_clock: MagicMock,
        mock_sleep: MagicMock,
        mask_yaml: Path,
        tmp_path: Path,
    ) -> None:
        """The mask server refuses every configure and never answers a state read."""

        def answers(service: str, label: str | None) -> _FakeCli | None:
            if service == "/speed_filter_mask_server/change_state":
                return _FakeCli(_change_state_text(False, label or ""))
            if service == "/speed_filter_mask_server/get_state":
                return _FakeCli(hangs=1)
            return None

        mock_popen.side_effect = _two_live_procs()
        mock_cli.side_effect = _lifecycle_cli(default=answers)

        with pytest.raises(CostmapFilterActivationTimeoutError) as caught:
            launch_costmap_filter_servers(
                CostmapFilterKind.SPEED, mask_yaml, tmp_path / "work", timeout_s=20
            )

        first = str(caught.value).split("\n")[0]
        assert re.fullmatch(
            r"Speed filter servers did not reach 'active' within 20 s\. Still waiting on: "
            r"speed mask server \(configure success=False at \+\d+\.\d s\)\.",
            first,
        ), first


class TestCallLifecycleService:
    """One service call's command, its answer read from both distros' texts, and how it is stopped."""

    _HUMBLE_GET_STATE = (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.GetState_Request()\n\n"
        "response:\n"
        "lifecycle_msgs.srv.GetState_Response(current_state=lifecycle_msgs.msg.State(id=1, "
        "label='unconfigured'))\n\n"
    )
    _HUMBLE_CHANGE_STATE_REFUSED = (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.ChangeState_Request(transition="
        "lifecycle_msgs.msg.Transition(id=0, label='configure'))\n\n"
        "response:\n"
        "lifecycle_msgs.srv.ChangeState_Response(success=False)\n\n"
    )
    _JAZZY_GET_STATE = (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.GetState_Request()\n\n"
        "response:\n"
        "lifecycle_msgs.srv.GetState_Response(current_state=lifecycle_msgs.msg.State(id=2, "
        "label='inactive'))\n\n"
    )
    _JAZZY_CHANGE_STATE_MADE = (
        "waiting for service to become available...\n"
        "requester: making request: lifecycle_msgs.srv.ChangeState_Request(transition="
        "lifecycle_msgs.msg.Transition(id=0, label='activate'))\n\n"
        "response:\n"
        "lifecycle_msgs.srv.ChangeState_Response(success=True)\n\n"
    )

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_transition_is_one_service_call_by_label(self, mock_cli: MagicMock) -> None:
        mock_cli.return_value = _FakeCli(_change_state_text(True, "activate"))

        call = _call_lifecycle_service(
            "speed mask server", "/speed_filter_mask_server", "activate", 10.0, 0.0
        )

        assert mock_cli.call_args.args[0] == [
            "ros2",
            "service",
            "call",
            "/speed_filter_mask_server/change_state",
            "lifecycle_msgs/srv/ChangeState",
            "{transition: {label: activate}}",
        ]
        assert call.success is True
        assert call.state is None
        assert call.answer == "success=True"

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_state_read_is_one_service_call(self, mock_cli: MagicMock) -> None:
        mock_cli.return_value = _FakeCli(_get_state_text("active", 3))

        call = _call_lifecycle_service("speed mask server", "/n", "get_state", 10.0, 0.0)

        assert mock_cli.call_args.args[0] == [
            "ros2",
            "service",
            "call",
            "/n/get_state",
            "lifecycle_msgs/srv/GetState",
        ]
        assert call.state == "active"
        assert call.success is None
        assert call.answer == "state active"

    @pytest.mark.parametrize(
        ("text", "call", "success", "state", "answer"),
        [
            (_HUMBLE_GET_STATE, "get_state", None, "unconfigured", "state unconfigured"),
            (_HUMBLE_CHANGE_STATE_REFUSED, "configure", False, None, "success=False"),
            (_JAZZY_GET_STATE, "get_state", None, "inactive", "state inactive"),
            (_JAZZY_CHANGE_STATE_MADE, "activate", True, None, "success=True"),
        ],
        ids=["humble get_state", "humble refused", "jazzy get_state", "jazzy made"],
    )
    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_both_distros_recorded_texts_are_read(
        self,
        mock_cli: MagicMock,
        text: str,
        call: str,
        success: bool | None,
        state: str | None,
        answer: str,
    ) -> None:
        """ros2cli 0.18.20 (Humble) and 0.32.12 (Jazzy) print the response the same way."""
        mock_cli.return_value = _FakeCli(text)

        record = _call_lifecycle_service("s", "/n", call, 10.0, 0.0)

        assert (record.success, record.state, record.answer) == (success, state, answer)

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_call_that_outlives_its_budget_gets_sigint(self, mock_cli: MagicMock) -> None:
        held = _FakeCli(hangs=1)
        mock_cli.return_value = held

        call = _call_lifecycle_service("s", "/n", "configure", 7.5, 0.0)

        assert held.signals == [signal.SIGINT]
        assert not held.killed
        assert held.timeouts == [7.5, 3.0]
        assert call.answer == "no answer in 7.5 s, stopped with SIGINT"
        assert call.success is None

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_call_that_ignores_sigint_is_killed(self, mock_cli: MagicMock) -> None:
        stuck = _FakeCli(hangs=2, heeds_sigint=False)
        mock_cli.return_value = stuck

        call = _call_lifecycle_service("s", "/n", "get_state", 10.0, 0.0)

        assert stuck.signals == [signal.SIGINT]
        assert stuck.killed
        assert call.answer == "no answer in 10.0 s, killed with SIGKILL after SIGINT"
        assert call.state is None

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_a_failed_call_quotes_its_last_line(self, mock_cli: MagicMock) -> None:
        mock_cli.return_value = _FakeCli(_SIGINT_TEXT, returncode=1)

        call = _call_lifecycle_service("s", "/n", "configure", 10.0, 0.0)

        assert call.answer == (
            "exit 1: failed to check service availability: rcl node's context is invalid, "
            "at ./src/rcl/node.c:428"
        )
        assert call.success is None

    @patch("simsentry.adapters.nav2.subprocess.Popen")
    def test_an_answer_in_another_wording_is_not_trusted(self, mock_cli: MagicMock) -> None:
        mock_cli.return_value = _FakeCli("response:\nChangeState_Response(ok=True)\n")

        call = _call_lifecycle_service("s", "/n", "configure", 10.0, 0.0)

        assert call.answer == "unreadable answer: ChangeState_Response(ok=True)"
        assert call.success is None


class TestKillCostmapFilterServers:
    @patch("simsentry.adapters.nav2.terminate_process_group")
    def test_terminates_each_group(self, mock_term: MagicMock) -> None:
        proc = MagicMock(pid=101)

        kill_costmap_filter_servers([proc])

        mock_term.assert_called_once_with(proc, name="costmap filter server")

    @patch("simsentry.adapters.nav2.terminate_process_group", side_effect=OSError("gone"))
    def test_teardown_error_does_not_propagate(self, mock_term: MagicMock) -> None:
        kill_costmap_filter_servers([MagicMock(pid=101)])


from simsentry.adapters import nav2 as _nav2_mod  # noqa: E402
from simsentry.adapters.nav2 import (  # noqa: E402
    _release_nav2_default_params,
    _resolve_nav2_default_params,
    load_effective_nav2_params,
)


def _write_stock_file(root: Path, distro: str, max_vel_x: float) -> Path:
    stock = root / distro / "share" / "nav2_bringup" / "params" / "nav2_params.yaml"
    stock.parent.mkdir(parents=True)
    stock.write_text(
        f"controller_server:\n  ros__parameters:\n    FollowPath:\n      max_vel_x: {max_vel_x}\n",
        encoding="utf-8",
    )
    return stock


class TestAmentShare:
    """A ROS 2 package's share folder from the ament index, imported with no bytecode written."""

    @staticmethod
    def _fake_ament(root: Path, monkeypatch: pytest.MonkeyPatch, share: Path) -> Path:
        package = root / "ament_index_python"
        package.mkdir()
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "packages.py").write_text(
            "class PackageNotFoundError(KeyError):\n"
            "    pass\n"
            "def get_package_share_directory(name):\n"
            "    if name != 'nav2_bringup':\n"
            "        raise PackageNotFoundError(name)\n"
            f"    return {str(share)!r}\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(root))
        monkeypatch.delitem(sys.modules, "ament_index_python", raising=False)
        monkeypatch.delitem(sys.modules, "ament_index_python.packages", raising=False)
        monkeypatch.setattr(sys, "dont_write_bytecode", False)
        return package

    def test_the_share_folder_resolves_and_no_bytecode_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        package = self._fake_ament(tmp_path, monkeypatch, tmp_path / "share" / "nav2_bringup")

        assert ament_share("nav2_bringup") == tmp_path / "share" / "nav2_bringup"
        assert not (package / "__pycache__").exists()
        assert sys.dont_write_bytecode is False

    def test_a_package_the_index_does_not_hold_is_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fake_ament(tmp_path, monkeypatch, tmp_path / "share")

        assert ament_share("turtlebot3_gazebo") is None

    def test_no_ament_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A None entry in sys.modules makes the import raise ImportError.
        monkeypatch.setitem(sys.modules, "ament_index_python.packages", None)
        monkeypatch.setattr(sys, "dont_write_bytecode", False)

        assert ament_share("turtlebot3_gazebo") is None
        assert sys.dont_write_bytecode is False


class TestReleaseNav2DefaultParams:
    """The stock params file of one ROS 2 release, whatever release is sourced."""

    @staticmethod
    def _sourced(monkeypatch: pytest.MonkeyPatch, distro: str, share: Path) -> None:
        monkeypatch.setenv("ROS_DISTRO", distro)
        packages = types.ModuleType("ament_index_python.packages")
        packages.get_package_share_directory = lambda name: str(share)  # type: ignore[attr-defined]
        packages.PackageNotFoundError = KeyError  # type: ignore[attr-defined]
        monkeypatch.setitem(
            sys.modules, "ament_index_python", types.ModuleType("ament_index_python")
        )
        monkeypatch.setitem(sys.modules, "ament_index_python.packages", packages)

    def test_the_sourced_release_is_found_through_the_ament_index(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sourced = _write_stock_file(tmp_path / "overlay", "humble", 0.26)
        self._sourced(monkeypatch, "humble", sourced.parent.parent)
        monkeypatch.setattr(_nav2_mod, "_ROS_INSTALL_ROOT", tmp_path / "opt_ros")
        assert _release_nav2_default_params("humble") == sourced

    def test_another_release_is_read_from_its_install_folder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sourced = _write_stock_file(tmp_path / "overlay", "humble", 0.26)
        self._sourced(monkeypatch, "humble", sourced.parent.parent)
        jazzy = _write_stock_file(tmp_path / "opt_ros", "jazzy", 0.5)
        monkeypatch.setattr(_nav2_mod, "_ROS_INSTALL_ROOT", tmp_path / "opt_ros")
        assert _release_nav2_default_params("jazzy") == jazzy

    def test_a_release_not_installed_gives_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        sourced = _write_stock_file(tmp_path / "overlay", "humble", 0.26)
        self._sourced(monkeypatch, "humble", sourced.parent.parent)
        monkeypatch.setattr(_nav2_mod, "_ROS_INSTALL_ROOT", tmp_path / "opt_ros")
        assert _release_nav2_default_params("jazzy") is None

    @pytest.mark.parametrize("distro", ["humble", "jazzy"])
    def test_the_sourced_release_is_the_file_the_launch_starts_from(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, distro: str
    ) -> None:
        """A run's top speed and its Nav2 launch read one stock file."""
        sourced = _write_stock_file(tmp_path / "overlay", distro, 0.26)
        self._sourced(monkeypatch, distro, sourced.parent.parent)
        monkeypatch.setattr(_nav2_mod, "_ROS_INSTALL_ROOT", tmp_path / "opt_ros")
        assert _release_nav2_default_params(distro) == sourced
        assert _resolve_nav2_default_params() == sourced


class TestLoadEffectiveNav2Params:
    """Without a user file, the tree starts from the named release's stock file."""

    def test_reads_the_named_releases_stock_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        humble = _write_stock_file(tmp_path, "humble", 0.26)
        monkeypatch.setattr(
            _nav2_mod,
            "_release_nav2_default_params",
            lambda distro: humble if distro == "humble" else None,
        )
        tree = load_effective_nav2_params(None, None, "humble")
        assert tree["controller_server"]["ros__parameters"]["FollowPath"]["max_vel_x"] == 0.26
        assert load_effective_nav2_params(None, None, "jazzy") is None
        assert load_effective_nav2_params(None, None, None) is None

    def test_a_user_file_is_the_whole_tree_on_any_release(self, tmp_path: Path) -> None:
        user = _write_stock_file(tmp_path, "user", 0.7)
        tree = load_effective_nav2_params(user, None, None)
        assert tree["controller_server"]["ros__parameters"]["FollowPath"]["max_vel_x"] == 0.7
