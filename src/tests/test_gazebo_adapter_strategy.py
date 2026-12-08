# SPDX-License-Identifier: MIT
"""Tests for ``simsentry.adapters.gazebo_adapter.GazeboAdapter``.

``GazeboAdapter`` is the Gazebo implementation of the
:class:`~simsentry.adapters.isaac.EngineAdapter` contract. All subprocess
interaction is mocked. These tests run without Gazebo, ROS 2, Xvfb, or any
robot model files on disk.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from simsentry.adapters.drive_preflight import HeldStop
from simsentry.adapters.gazebo import GROUND_TRUTH_TOPIC, GZSERVER_FUEL_FOLDER_NAME
from simsentry.adapters.gazebo_adapter import (
    ROBOT_POSE_READ_TIMEOUT_S,
    GazeboAdapter,
    _ensure_xvfb,
    _require_gui_display,
    _stop_gzclient,
)
from simsentry.adapters import process_group
from simsentry.adapters.isaac import EngineAdapter
from simsentry.adapters.physics_thread import PhysicsThreadPriority
from simsentry.isolation import PRIVATE_DISPLAY_ENV
from simsentry.robot_profile import GazeboAssetConfig, RobotProfile

_GAZEBO_ADAPTER = "simsentry.adapters.gazebo_adapter"

_PICKED = PhysicsThreadPriority(
    outcome="picked",
    thread_id=145,
    paused_sleeps_per_s=994.0,
    next_sleeps_per_s=88.0,
    paused_cpu_share=0.028,
    running_cpu_share=0.25,
)
_LOWERED = _PICKED.model_copy(update={"outcome": "lowered", "nice": 10})

_PROFILE = RobotProfile(
    model_name="test_robot",
    gazebo_asset=GazeboAssetConfig(sdf_path=Path("/tmp/robot.sdf")),
)


def _robot_sdf(tmp_path: Path, plugin_body: str | None) -> Path:
    """Write a robot SDF whose model runs a diff drive with *plugin_body*, or none."""
    plugin = (
        ""
        if plugin_body is None
        else f'<plugin name="dd" filename="libgazebo_ros_diff_drive.so">{plugin_body}</plugin>'
    )
    path = tmp_path / "robot.sdf"
    path.write_text(
        f'<sdf version="1.7"><model name="r"><link name="base_footprint"/>{plugin}</model></sdf>'
    )
    return path


def _profile(sdf_path: Path) -> RobotProfile:
    return RobotProfile(model_name="test_robot", gazebo_asset=GazeboAssetConfig(sdf_path=sdf_path))


def _make_seed(
    seed_id: str = "wh_nav_bas_001",
    actors_dynamic: list | None = None,
) -> MagicMock:
    """Build a lightweight stub with the seed fields the adapter reads."""
    seed = MagicMock()
    seed.id = seed_id
    seed.actors_dynamic = actors_dynamic if actors_dynamic is not None else []
    return seed


class TestEnsureXvfb:
    """``_ensure_xvfb`` launches on the process's own DISPLAY.

    Concurrent workers each get their own framebuffer that way.
    """

    @pytest.fixture(autouse=True)
    def _private_lock_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Read X lock files from a test folder, not this host's /tmp."""
        lock_dir = tmp_path / "xlocks"
        lock_dir.mkdir()
        monkeypatch.setattr(f"{_GAZEBO_ADAPTER}._X_LOCK_DIR", lock_dir)
        return lock_dir

    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_a_live_x_server_on_the_display_is_refused_on_every_call(
        self,
        mock_popen: MagicMock,
        _private_lock_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A leftover Xvfb fails every scenario by the same text, never only the first."""
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        (_private_lock_dir / ".X99-lock").write_text(f"{os.getpid():>10}\n")

        texts = []
        for _ in range(2):
            with pytest.raises(RuntimeError) as excinfo:
                _ensure_xvfb()
            texts.append(str(excinfo.value))

        assert texts[0] == texts[1]
        assert f"Another X server (pid {os.getpid()}) is already running on :99." in texts[0]
        assert "Stop it and rerun, or set DISPLAY=:99 to run on it." in texts[0]
        mock_popen.assert_not_called()
        assert "DISPLAY" not in os.environ

    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_a_live_x_server_on_a_workers_display_is_refused_without_reuse_advice(
        self,
        mock_popen: MagicMock,
        _private_lock_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":101")
        monkeypatch.setenv(PRIVATE_DISPLAY_ENV, "1")
        (_private_lock_dir / ".X101-lock").write_text(f"{os.getpid():>10}\n")

        with pytest.raises(RuntimeError, match=r"is already running on :101") as excinfo:
            _ensure_xvfb()

        assert str(excinfo.value).endswith("Stop it and rerun.")
        mock_popen.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.time.sleep")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_a_lock_left_by_a_dead_server_does_not_refuse(
        self,
        mock_popen: MagicMock,
        _mock_sleep: MagicMock,
        _private_lock_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Xvfb replaces a stale lock itself, so only a live pid refuses."""
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        gone = subprocess.run(
            [sys.executable, "-c", "import os; print(os.getpid())"],
            capture_output=True,
            text=True,
            check=True,
        )
        (_private_lock_dir / ".X99-lock").write_text(f"{gone.stdout.strip():>10}\n")
        proc = MagicMock()
        proc.poll.return_value = None
        mock_popen.return_value = proc

        assert _ensure_xvfb() is proc

    @patch(f"{_GAZEBO_ADAPTER}.release_exited_session_leader")
    @patch(f"{_GAZEBO_ADAPTER}.time.sleep")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_a_start_that_fails_leaves_display_unset(
        self,
        mock_popen: MagicMock,
        _mock_sleep: MagicMock,
        mock_release: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A later scenario must not read the failed start's display as one to reuse."""
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        mock_popen.return_value = proc

        with pytest.raises(RuntimeError, match="Xvfb exited immediately with code 1"):
            _ensure_xvfb()

        assert "DISPLAY" not in os.environ
        mock_release.assert_called_once_with(proc)

    @patch(f"{_GAZEBO_ADAPTER}.time.sleep")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_default_display_when_unset(
        self,
        mock_popen: MagicMock,
        _mock_sleep: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        proc = MagicMock()
        proc.poll.return_value = None
        mock_popen.return_value = proc

        result = _ensure_xvfb()

        assert result is proc
        assert mock_popen.call_args[0][0][:2] == ["Xvfb", ":99"]
        # Xvfb is silent: its output is discarded, never left in an unread PIPE.
        assert mock_popen.call_args.kwargs["stdout"] is subprocess.DEVNULL
        assert mock_popen.call_args.kwargs["stderr"] is subprocess.DEVNULL
        import os

        assert os.environ["DISPLAY"] == ":99"

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    @patch(f"{_GAZEBO_ADAPTER}.time.sleep")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_starts_on_worker_display(
        self,
        mock_popen: MagicMock,
        _mock_sleep: MagicMock,
        mock_run: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A worker's DISPLAY with no X server on it gets its own Xvfb."""
        monkeypatch.setenv("DISPLAY", ":103")
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        mock_run.return_value = MagicMock(returncode=1)  # xdpyinfo: not serving
        proc = MagicMock()
        proc.poll.return_value = None
        mock_popen.return_value = proc

        result = _ensure_xvfb()

        assert result is proc
        assert mock_popen.call_args[0][0][:2] == ["Xvfb", ":103"]

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_reuses_active_display(
        self,
        mock_popen: MagicMock,
        mock_run: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An already-served DISPLAY is reused, not relaunched."""
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.delenv(PRIVATE_DISPLAY_ENV, raising=False)
        mock_run.return_value = MagicMock(returncode=0)  # xdpyinfo: serving

        assert _ensure_xvfb() is None
        mock_popen.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    @patch(f"{_GAZEBO_ADAPTER}.time.sleep")
    @patch(f"{_GAZEBO_ADAPTER}.popen_session_leader")
    def test_private_display_never_reused(
        self,
        mock_popen: MagicMock,
        _mock_sleep: MagicMock,
        mock_run: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A pool worker's assigned display always gets a fresh private Xvfb.

        That holds even when a leaked server already answers on it.
        """
        monkeypatch.setenv("DISPLAY", ":100")
        monkeypatch.setenv(PRIVATE_DISPLAY_ENV, "1")
        proc = MagicMock()
        proc.poll.return_value = None
        mock_popen.return_value = proc

        result = _ensure_xvfb()

        assert result is proc
        assert mock_popen.call_args[0][0][:2] == ["Xvfb", ":100"]
        mock_run.assert_not_called()  # no xdpyinfo probe, so reuse is skipped


class TestRequireGuiDisplay:
    """``_require_gui_display`` fails a GUI launch fast, before gzserver."""

    def test_unset_display_raises_named_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DISPLAY", raising=False)
        with pytest.raises(RuntimeError, match="DISPLAY is unset"):
            _require_gui_display()

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    def test_dead_display_raises_named_error(
        self, mock_run: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":7")
        mock_run.return_value = MagicMock(returncode=1)
        with pytest.raises(RuntimeError, match="':7' did not answer an xdpyinfo probe"):
            _require_gui_display()

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    def test_probe_timeout_raises_named_error(
        self, mock_run: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":7")
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="xdpyinfo", timeout=5)
        with pytest.raises(RuntimeError, match="did not answer an xdpyinfo probe"):
            _require_gui_display()

    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run", side_effect=FileNotFoundError)
    def test_missing_xdpyinfo_raises_install_hint(
        self, _mock_run: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":0")
        with pytest.raises(RuntimeError, match="xdpyinfo binary not found"):
            _require_gui_display()

    @patch(f"{_GAZEBO_ADAPTER}.shutil.which", return_value=None)
    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    def test_missing_gzclient_raises_install_hint(
        self,
        mock_run: MagicMock,
        _mock_which: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":0")
        mock_run.return_value = MagicMock(returncode=0)
        with pytest.raises(RuntimeError, match="gzclient binary not found"):
            _require_gui_display()

    @patch(f"{_GAZEBO_ADAPTER}.shutil.which", return_value="/usr/bin/gzclient")
    @patch(f"{_GAZEBO_ADAPTER}.subprocess.run")
    def test_live_display_with_gzclient_passes(
        self,
        mock_run: MagicMock,
        _mock_which: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":0")
        mock_run.return_value = MagicMock(returncode=0)
        _require_gui_display()


class TestStopGzclient:
    """``_stop_gzclient`` treats the viewer as presentation-only."""

    @patch(f"{_GAZEBO_ADAPTER}.release_exited_session_leader")
    @patch(f"{_GAZEBO_ADAPTER}.terminate_process_group")
    def test_running_viewer_gets_group_teardown(
        self, mock_terminate: MagicMock, mock_release: MagicMock
    ) -> None:
        proc = MagicMock()
        proc.poll.return_value = None
        _stop_gzclient(proc)
        mock_terminate.assert_called_once_with(proc, name="gzclient")
        mock_release.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.release_exited_session_leader")
    @patch(f"{_GAZEBO_ADAPTER}.terminate_process_group")
    def test_dead_viewer_warns_and_releases(
        self,
        mock_terminate: MagicMock,
        mock_release: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        with caplog.at_level("WARNING", logger=_GAZEBO_ADAPTER):
            _stop_gzclient(proc)
        mock_terminate.assert_not_called()
        mock_release.assert_called_once_with(proc)
        assert any("gzclient exited mid-run" in r.message for r in caplog.records)


class TestProtocolConformance:
    def test_satisfies_engine_adapter_protocol(self) -> None:
        assert isinstance(GazeboAdapter(_PROFILE), EngineAdapter)


class TestCapabilities:
    def test_capabilities(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        assert adapter.engine_name == "gazebo"
        assert adapter.needs_xvfb is True
        assert adapter.clock_repeats_stamps is False
        assert adapter.uses_ros2_daemon is False
        assert adapter.needs_robot_state_publisher is True
        assert adapter.record_rosbag is True
        assert adapter.drive_actors_subprocess is True
        assert adapter.provides_contact_log is False
        assert adapter.provides_drive_preflight is False
        assert adapter.provides_ground_truth_speed_track is False
        assert adapter.drain_ground_truth_speed_track() == []
        # The ray-sensor plugin publishes the LaserScan itself.
        assert adapter.scan_source == "laser_scan"


class TestOwnedProcesses:
    def test_an_adapter_that_started_no_display_owns_nothing(self) -> None:
        assert GazeboAdapter(_PROFILE).owned_processes() == []

    def test_the_xvfb_it_started_is_named_and_does_not_end_the_drive(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        xvfb = MagicMock(spec=subprocess.Popen)
        adapter._xvfb_proc = xvfb
        [owned] = adapter.owned_processes()
        assert (owned.name, owned.proc, owned.role) == ("Xvfb", xvfb, "named")


class TestOdometryFrame:
    """The robot SDF's diff drive decides whether ``/odom`` is the world pose."""

    @pytest.mark.parametrize(
        "plugin_body",
        [
            "<update_rate>30</update_rate>",
            "<odometry_source>1</odometry_source>",
            "<odometry_source> 1 </odometry_source>",
        ],
    )
    def test_a_world_source_keeps_odom_as_the_zone_track(
        self, tmp_path: Path, plugin_body: str
    ) -> None:
        adapter = GazeboAdapter(_profile(_robot_sdf(tmp_path, plugin_body)))
        assert adapter.odom_is_world_frame is True
        assert adapter.ground_truth_odom_topic is None

    @pytest.mark.parametrize(
        "plugin_body",
        [
            "<odometry_source>0</odometry_source>",
            "<odometry_source>2</odometry_source>",
            "<odometry_source>world</odometry_source>",
            None,
        ],
    )
    def test_any_other_robot_gets_a_ground_truth_topic(
        self, tmp_path: Path, plugin_body: str | None
    ) -> None:
        adapter = GazeboAdapter(_profile(_robot_sdf(tmp_path, plugin_body)))
        assert adapter.odom_is_world_frame is False
        assert adapter.ground_truth_odom_topic == GROUND_TRUTH_TOPIC

    def test_an_unreadable_sdf_is_not_world_frame(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        adapter = GazeboAdapter(_profile(tmp_path / "missing.sdf"))
        with caplog.at_level("WARNING", logger=_GAZEBO_ADAPTER):
            assert adapter.odom_is_world_frame is False
        assert any("odometry source" in r.message for r in caplog.records)

    def test_a_profile_without_an_sdf_is_not_world_frame(self) -> None:
        adapter = GazeboAdapter(RobotProfile(model_name="test_robot"))
        assert adapter.odom_is_world_frame is False

    def test_the_sdf_is_read_once(self, tmp_path: Path) -> None:
        adapter = GazeboAdapter(_profile(_robot_sdf(tmp_path, None)))
        with patch(f"{_GAZEBO_ADAPTER}.parse_sdf_diff_drive", return_value=None) as mock_read:
            assert adapter.ground_truth_odom_topic == GROUND_TRUTH_TOPIC
            mock_read.assert_called_once()


class TestDriveProbeMembers:
    def test_runner_runs_the_probe_so_the_adapter_records_none(self) -> None:
        assert GazeboAdapter(_PROFILE).drive_probe_record is None

    def test_drive_state_reads_the_diff_drive_wheel_joints(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text(
            "<robot name='r'><link name='base_link'/>"
            "<gazebo><plugin name='dd' filename='libgazebo_ros_diff_drive.so'>"
            "<left_joint>wheel_l</left_joint><right_joint>wheel_r</right_joint>"
            "</plugin></gazebo></robot>",
            encoding="utf-8",
        )
        profile = _PROFILE.model_copy(
            update={"gazebo_asset": GazeboAssetConfig(sdf_path=tmp_path / "r.sdf", urdf_path=urdf)}
        )
        source = GazeboAdapter(profile).drive_state_source()
        with patch("simsentry.adapters.gazebo.sample_joint_rate", return_value=2.0) as m_rate:
            source.drive_response()
        assert [c.args[0] for c in m_rate.call_args_list] == ["wheel_l", "wheel_r"]

    def test_unreadable_urdf_leaves_the_wheel_reading_out(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("not xml", encoding="utf-8")
        profile = _PROFILE.model_copy(
            update={"gazebo_asset": GazeboAssetConfig(sdf_path=tmp_path / "r.sdf", urdf_path=urdf)}
        )
        source = GazeboAdapter(profile).drive_state_source()
        with patch("simsentry.adapters.gazebo.sample_joint_rate") as m_rate:
            assert source.drive_response().wheel_speed_radps is None
        m_rate.assert_not_called()


def _odom_document(x: float, y: float, yaw: float) -> str:
    """Build one ``ros2 topic echo --once`` document of ``nav_msgs/msg/Odometry``."""
    return (
        "header:\n  stamp:\n    sec: 12\n    nanosec: 500000000\n  frame_id: odom\n"
        "child_frame_id: base_footprint\npose:\n  pose:\n    position:\n"
        f"      x: {x}\n      y: {y}\n      z: 0.0\n    orientation:\n      x: 0.0\n      y: 0.0\n"
        f"      z: {math.sin(yaw / 2.0)}\n      w: {math.cos(yaw / 2.0)}\n"
        "twist:\n  twist:\n    linear:\n      x: 0.0\n      y: 0.0\n      z: 0.0\n"
    )


def _echo(stdout: str, returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class TestReadRobotPose:
    """One message of the robot's world-frame odometry gives AMCL its start."""

    def _read(self, world_odom: bool, **run_kwargs):
        with (
            patch.object(
                GazeboAdapter,
                "odom_is_world_frame",
                new_callable=PropertyMock,
                return_value=world_odom,
            ),
            patch(f"{_GAZEBO_ADAPTER}.subprocess.run", **run_kwargs) as m_run,
        ):
            pose = GazeboAdapter(_PROFILE).read_robot_pose()
        return pose, m_run

    def test_world_frame_odometry_is_read_once(self) -> None:
        pose, m_run = self._read(True, return_value=_echo(_odom_document(1.5, -2.0, 0.1)))
        assert pose == pytest.approx((1.5, -2.0, 0.1), abs=1e-3)
        assert m_run.call_args.args[0][-7:] == [
            "ros2",
            "topic",
            "echo",
            "--once",
            "--no-daemon",
            "/odom",
            "nav_msgs/msg/Odometry",
        ]
        assert m_run.call_args.kwargs["timeout"] == ROBOT_POSE_READ_TIMEOUT_S

    def test_wheel_odometry_reads_the_ground_truth_topic(self) -> None:
        pose, m_run = self._read(False, return_value=_echo(_odom_document(0.2, 0.3, 0.0)))
        assert pose == pytest.approx((0.2, 0.3, 0.0), abs=1e-3)
        assert m_run.call_args.args[0][-2] == GROUND_TRUTH_TOPIC

    def test_no_message_in_time_is_none(self) -> None:
        pose, _ = self._read(True, side_effect=subprocess.TimeoutExpired(cmd="ros2", timeout=20))
        assert pose is None

    def test_a_reader_that_exits_raises_with_its_last_line(self) -> None:
        stderr = "Traceback (most recent call last):\n  ...\nRuntimeError: no domain\n\n"
        with pytest.raises(RuntimeError) as raised:
            self._read(True, return_value=_echo("", returncode=1, stderr=stderr))
        assert str(raised.value) == (
            'the /odom subscriber exited with code 1 after printing "RuntimeError: no domain"'
        )

    def test_a_reader_that_exits_silently_says_so(self) -> None:
        with pytest.raises(RuntimeError) as raised:
            self._read(True, return_value=_echo("", returncode=1))
        assert str(raised.value) == "the /odom subscriber exited with code 1 and printed nothing"

    def test_an_echo_that_cannot_start_is_none(self) -> None:
        pose, _ = self._read(True, side_effect=OSError("ros2 not found"))
        assert pose is None

    def test_a_document_without_a_pose_is_none(self) -> None:
        pose, _ = self._read(True, return_value=_echo("header:\n  frame_id: odom\n"))
        assert pose is None


class TestContextManager:
    def test_enter_returns_self(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        with adapter as entered:
            assert entered is adapter

    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    def test_exit_tears_down_launched_engine(
        self,
        mock_kill_xvfb: MagicMock,
        mock_kill_gz: MagicMock,
        mock_launch: MagicMock,
        mock_ensure_xvfb: MagicMock,
        tmp_path: Path,
    ) -> None:
        with GazeboAdapter(_PROFILE) as adapter:
            adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=30)
        mock_kill_gz.assert_called_once_with(mock_launch.return_value)
        mock_kill_xvfb.assert_called_once_with(mock_ensure_xvfb.return_value)

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    def test_run_processes_are_lowered_inside_the_context_only(
        self, _mock_kill_gz: MagicMock, _mock_kill_xvfb: MagicMock
    ) -> None:
        assert process_group.run_command(["ros2"]) == ["ros2"]
        with GazeboAdapter(_PROFILE):
            assert process_group._run_processes_lowered
        assert not process_group._run_processes_lowered

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo", side_effect=RuntimeError("teardown failed"))
    def test_a_failed_teardown_still_ends_the_lowering(
        self, _mock_kill_gz: MagicMock, _mock_kill_xvfb: MagicMock
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter._gz_proc = MagicMock()
        with pytest.raises(RuntimeError, match="teardown failed"):
            with adapter:
                pass
        assert not process_group._run_processes_lowered


class TestTeardown:
    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    def test_kills_both_processes(self, mock_kill_gz: MagicMock, mock_kill_xvfb: MagicMock) -> None:
        adapter = GazeboAdapter(_PROFILE)
        gz, xvfb = MagicMock(), MagicMock()
        adapter._gz_proc, adapter._xvfb_proc = gz, xvfb
        adapter.teardown()
        mock_kill_gz.assert_called_once_with(gz)
        mock_kill_xvfb.assert_called_once_with(xvfb)
        assert adapter._gz_proc is None
        assert adapter._xvfb_proc is None

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    def test_noop_when_nothing_launched(
        self, mock_kill_gz: MagicMock, mock_kill_xvfb: MagicMock
    ) -> None:
        GazeboAdapter(_PROFILE).teardown()
        mock_kill_gz.assert_not_called()
        mock_kill_xvfb.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    def test_idempotent(self, mock_kill_gz: MagicMock, mock_kill_xvfb: MagicMock) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter._gz_proc = MagicMock()
        adapter._xvfb_proc = MagicMock()
        adapter.teardown()
        adapter.teardown()
        mock_kill_gz.assert_called_once()
        mock_kill_xvfb.assert_called_once()

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(
        f"{_GAZEBO_ADAPTER}.kill_gazebo",
        side_effect=RuntimeError("gzserver teardown failed"),
    )
    def test_kills_xvfb_even_if_gazebo_teardown_raises(
        self, mock_kill_gz: MagicMock, mock_kill_xvfb: MagicMock
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter._gz_proc = MagicMock()
        adapter._xvfb_proc = MagicMock()
        with pytest.raises(RuntimeError, match="gzserver teardown failed"):
            adapter.teardown()
        mock_kill_xvfb.assert_called_once()

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}._stop_gzclient")
    def test_viewer_stopped_before_server_before_display(
        self,
        mock_stop_gzclient: MagicMock,
        mock_kill_gz: MagicMock,
        mock_kill_xvfb: MagicMock,
    ) -> None:
        """The viewer stops first, so it never hangs on a gzserver that is gone."""
        manager = MagicMock()
        manager.attach_mock(mock_stop_gzclient, "stop_gzclient")
        manager.attach_mock(mock_kill_gz, "kill_gazebo")
        manager.attach_mock(mock_kill_xvfb, "kill_xvfb")

        adapter = GazeboAdapter(_PROFILE)
        adapter._gzclient_proc = MagicMock()
        adapter._gz_proc = MagicMock()
        adapter._xvfb_proc = MagicMock()
        adapter.teardown()

        assert [name for name, _, _ in manager.mock_calls] == [
            "stop_gzclient",
            "kill_gazebo",
            "kill_xvfb",
        ]
        assert adapter._gzclient_proc is None

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(
        f"{_GAZEBO_ADAPTER}._stop_gzclient",
        side_effect=RuntimeError("gzclient teardown failed"),
    )
    def test_kills_server_and_xvfb_even_if_gzclient_teardown_raises(
        self,
        _mock_stop_gzclient: MagicMock,
        mock_kill_gz: MagicMock,
        mock_kill_xvfb: MagicMock,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter._gzclient_proc = MagicMock()
        adapter._gz_proc = MagicMock()
        adapter._xvfb_proc = MagicMock()
        with pytest.raises(RuntimeError, match="gzclient teardown failed"):
            adapter.teardown()
        mock_kill_gz.assert_called_once()
        mock_kill_xvfb.assert_called_once()

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb", side_effect=RuntimeError("Xvfb teardown failed"))
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_removes_the_fuel_folders_even_if_xvfb_teardown_raises(
        self,
        _mock_launch: MagicMock,
        _mock_kill_gz: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        _mock_kill_xvfb: MagicMock,
        tmp_path: Path,
    ) -> None:
        (tmp_path / GZSERVER_FUEL_FOLDER_NAME / "fuel.example.com").mkdir(parents=True)
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=30)
        with pytest.raises(RuntimeError, match="Xvfb teardown failed"):
            adapter.teardown()
        assert not (tmp_path / GZSERVER_FUEL_FOLDER_NAME).exists()

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}._stop_gzclient")
    def test_idempotent_with_viewer(
        self,
        mock_stop_gzclient: MagicMock,
        _mock_kill_gz: MagicMock,
        _mock_kill_xvfb: MagicMock,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter._gzclient_proc = MagicMock()
        adapter._gz_proc = MagicMock()
        adapter._xvfb_proc = MagicMock()
        adapter.teardown()
        adapter.teardown()
        mock_stop_gzclient.assert_called_once()


class TestRunBlocking:
    def test_returns_fn_result(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        assert adapter.run_blocking(lambda a, b: a + b, 2, 3) == 5

    def test_forwards_args_and_kwargs(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        fn = MagicMock(return_value="done")
        result = adapter.run_blocking(fn, 1, 2, key="value")
        assert result == "done"
        fn.assert_called_once_with(1, 2, key="value")

    def test_propagates_exception(self) -> None:
        adapter = GazeboAdapter(_PROFILE)

        def _boom() -> None:
            raise ValueError("from fn")

        with pytest.raises(ValueError, match="from fn"):
            adapter.run_blocking(_boom)


class TestNav2Overrides:
    def test_initial_pose_override_returns_seed_start(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        seed = _make_seed()
        seed.actors_robot.start.x = -4.0
        seed.actors_robot.start.y = 3.5
        seed.actors_robot.start.yaw = 0.0
        assert adapter.nav2_initial_pose_override(seed) == {
            "x": -4.0,
            "y": 3.5,
            "yaw": 0.0,
        }

    def test_amcl_base_frame_id_is_none(self) -> None:
        adapter = GazeboAdapter(_PROFILE)
        assert adapter.nav2_amcl_base_frame_id() is None


class TestGenerateWorld:
    @patch(f"{_GAZEBO_ADAPTER}.generate_sdf_file")
    @patch(f"{_GAZEBO_ADAPTER}.params_from_seed")
    def test_writes_sdf_named_for_seed(
        self,
        mock_params: MagicMock,
        mock_generate: MagicMock,
        tmp_path: Path,
    ) -> None:
        seed = _make_seed("wh_nav_bas_007")
        result = GazeboAdapter.generate_world(seed, tmp_path, timeout_s=30)
        assert result == tmp_path / "wh_nav_bas_007.sdf"
        mock_params.assert_called_once_with(seed)
        mock_generate.assert_called_once_with(
            mock_params.return_value, tmp_path / "wh_nav_bas_007.sdf"
        )

    @patch(f"{_GAZEBO_ADAPTER}.generate_sdf_file")
    @patch(f"{_GAZEBO_ADAPTER}.params_from_seed")
    def test_creates_missing_work_dir(
        self,
        _mock_params: MagicMock,
        _mock_generate: MagicMock,
        tmp_path: Path,
    ) -> None:
        nested = tmp_path / "does" / "not" / "exist"
        GazeboAdapter.generate_world(_make_seed(), nested, timeout_s=5)
        assert nested.is_dir()


class TestLaunchEngine:
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_headless_starts_xvfb_then_gazebo(
        self,
        mock_launch: MagicMock,
        mock_ensure_xvfb: MagicMock,
        tmp_path: Path,
    ) -> None:
        world = tmp_path / "w.sdf"
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(world, headless=True, timeout_s=90)
        mock_ensure_xvfb.assert_called_once()
        mock_launch.assert_called_once_with(world, timeout_s=90)
        assert adapter._gz_proc is mock_launch.return_value
        assert adapter._xvfb_proc is mock_ensure_xvfb.return_value

    @patch(f"{_GAZEBO_ADAPTER}.start_paused_world", return_value=_PICKED)
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_the_paused_world_is_started_and_its_physics_thread_kept(
        self,
        mock_launch: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        mock_start: MagicMock,
        tmp_path: Path,
    ) -> None:
        world = tmp_path / "w.sdf"
        adapter = GazeboAdapter(_PROFILE)
        assert adapter.physics_thread is None

        adapter.launch_engine(world, headless=True, timeout_s=90)

        mock_start.assert_called_once_with(mock_launch.return_value, tmp_path / "gzserver.log")
        assert adapter.physics_thread == _PICKED

    @patch(f"{_GAZEBO_ADAPTER}.start_paused_world", side_effect=RuntimeError("stays paused"))
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_a_world_that_stays_paused_is_torn_down_with_the_adapter(
        self,
        mock_launch: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        _mock_kill_xvfb: MagicMock,
        mock_kill_gz: MagicMock,
        _mock_start: MagicMock,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(RuntimeError, match="stays paused"):
            with GazeboAdapter(_PROFILE) as adapter:
                adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)

        mock_kill_gz.assert_called_once_with(mock_launch.return_value)
        assert adapter.physics_thread is None

    @patch(f"{_GAZEBO_ADAPTER}.add_properties_plugin")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_custom_robot_world_gets_the_joint_properties_plugin(
        self,
        mock_launch: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        mock_add: MagicMock,
        tmp_path: Path,
    ) -> None:
        manager = MagicMock()
        manager.attach_mock(mock_add, "add_plugin")
        manager.attach_mock(mock_launch, "launch")
        adapter = GazeboAdapter(_PROFILE.model_copy(update={"model_name": "custom"}))
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)
        assert [c[0] for c in manager.mock_calls] == ["add_plugin", "launch"]
        mock_add.assert_called_once_with(tmp_path / "w.sdf")

    @patch(f"{_GAZEBO_ADAPTER}.add_properties_plugin")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_builtin_robot_world_is_left_alone(
        self,
        _mock_launch: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        mock_add: MagicMock,
        tmp_path: Path,
    ) -> None:
        GazeboAdapter(_PROFILE).launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)
        mock_add.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.launch_gzclient")
    @patch(f"{_GAZEBO_ADAPTER}._require_gui_display")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_not_headless_skips_xvfb(
        self,
        mock_launch: MagicMock,
        mock_ensure_xvfb: MagicMock,
        _mock_require_display: MagicMock,
        _mock_gzclient: MagicMock,
        tmp_path: Path,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=False, timeout_s=30)
        mock_ensure_xvfb.assert_not_called()
        mock_launch.assert_called_once()
        assert adapter._xvfb_proc is None

    @patch(f"{_GAZEBO_ADAPTER}.launch_gzclient")
    @patch(f"{_GAZEBO_ADAPTER}._require_gui_display")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_gui_verifies_display_then_attaches_gzclient(
        self,
        mock_launch: MagicMock,
        mock_require_display: MagicMock,
        mock_gzclient: MagicMock,
        tmp_path: Path,
    ) -> None:
        """The GUI path probes the display before gzserver launches and
        attaches the viewer only once gzserver reports ready."""
        manager = MagicMock()
        manager.attach_mock(mock_require_display, "require_display")
        manager.attach_mock(mock_launch, "launch_server")
        manager.attach_mock(mock_gzclient, "launch_gzclient")

        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=False, timeout_s=30)

        assert [name for name, _, _ in manager.mock_calls] == [
            "require_display",
            "launch_server",
            "launch_gzclient",
        ]
        assert adapter._gz_proc is mock_launch.return_value
        assert adapter._gzclient_proc is mock_gzclient.return_value
        mock_gzclient.assert_called_once_with(tmp_path / "w.sdf")

    @patch(f"{_GAZEBO_ADAPTER}.launch_gzclient")
    @patch(
        f"{_GAZEBO_ADAPTER}._require_gui_display",
        side_effect=RuntimeError("DISPLAY is unset"),
    )
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_gui_preflight_failure_prevents_server_launch(
        self,
        mock_launch: MagicMock,
        _mock_require_display: MagicMock,
        mock_gzclient: MagicMock,
        tmp_path: Path,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        with pytest.raises(RuntimeError, match="DISPLAY is unset"):
            adapter.launch_engine(tmp_path / "w.sdf", headless=False, timeout_s=30)
        mock_launch.assert_not_called()
        mock_gzclient.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.launch_gzclient")
    @patch(f"{_GAZEBO_ADAPTER}._require_gui_display")
    @patch(
        f"{_GAZEBO_ADAPTER}.launch_gazebo_headless",
        side_effect=RuntimeError("gzserver exited prematurely"),
    )
    def test_gui_no_gzclient_when_server_launch_fails(
        self,
        _mock_launch: MagicMock,
        _mock_require_display: MagicMock,
        mock_gzclient: MagicMock,
        tmp_path: Path,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        with pytest.raises(RuntimeError, match="gzserver exited prematurely"):
            adapter.launch_engine(tmp_path / "w.sdf", headless=False, timeout_s=30)
        mock_gzclient.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}.launch_gzclient")
    @patch(f"{_GAZEBO_ADAPTER}._require_gui_display")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_headless_never_probes_display_or_launches_gzclient(
        self,
        _mock_launch: MagicMock,
        _mock_ensure_xvfb: MagicMock,
        mock_require_display: MagicMock,
        mock_gzclient: MagicMock,
        tmp_path: Path,
    ) -> None:
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=30)
        mock_require_display.assert_not_called()
        mock_gzclient.assert_not_called()
        assert adapter._gzclient_proc is None


class TestSpawnRobot:
    @pytest.mark.parametrize(
        ("plugin_body", "publish"),
        [
            ("<odometry_source>1</odometry_source>", False),
            ("<odometry_source>0</odometry_source>", True),
        ],
    )
    @patch(f"{_GAZEBO_ADAPTER}.spawn_from_seed", return_value=None)
    def test_delegates_to_spawn_from_seed(
        self, mock_spawn: MagicMock, tmp_path: Path, plugin_body: str, publish: bool
    ) -> None:
        profile = _profile(_robot_sdf(tmp_path, plugin_body))
        adapter = GazeboAdapter(profile)
        seed = _make_seed()
        adapter.spawn_robot(seed, tmp_path, held_stop=HeldStop())
        mock_spawn.assert_called_once_with(
            seed, profile, work_dir=tmp_path, publish_ground_truth=publish
        )

    @patch(
        f"{_GAZEBO_ADAPTER}.spawn_from_seed",
        side_effect=RuntimeError('spawn_entity exited with code 1 after printing "why"'),
    )
    def test_a_failed_spawn_keeps_its_reason(self, _mock_spawn: MagicMock, tmp_path: Path) -> None:
        adapter = GazeboAdapter(_PROFILE)
        with pytest.raises(RuntimeError, match='exited with code 1 after printing "why"'):
            adapter.spawn_robot(_make_seed(), tmp_path, held_stop=HeldStop())

    @staticmethod
    def _launched(tmp_path: Path) -> GazeboAdapter:
        adapter = GazeboAdapter(_PROFILE)
        with (
            patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb"),
            patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless", return_value=MagicMock(pid=64)),
            patch(f"{_GAZEBO_ADAPTER}.start_paused_world", return_value=_PICKED),
        ):
            adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)
        return adapter

    def test_the_physics_thread_is_lowered_once_the_robot_is_in(self, tmp_path: Path) -> None:
        adapter = self._launched(tmp_path)
        steps = MagicMock()
        steps.lower.return_value = _LOWERED

        with (
            patch(f"{_GAZEBO_ADAPTER}.spawn_from_seed", steps.spawn),
            patch(f"{_GAZEBO_ADAPTER}.lower_physics_thread", steps.lower),
        ):
            adapter.spawn_robot(_make_seed(), tmp_path, held_stop=HeldStop())

        assert [call[0] for call in steps.mock_calls] == ["spawn", "lower"]
        steps.lower.assert_called_once_with(64, _PICKED)
        assert adapter.physics_thread == _LOWERED

    def test_a_failed_spawn_leaves_the_physics_thread_as_it_was(self, tmp_path: Path) -> None:
        adapter = self._launched(tmp_path)

        with (
            patch(f"{_GAZEBO_ADAPTER}.spawn_from_seed", side_effect=RuntimeError("no robot")),
            patch(f"{_GAZEBO_ADAPTER}.lower_physics_thread") as mock_lower,
            pytest.raises(RuntimeError, match="no robot"),
        ):
            adapter.spawn_robot(_make_seed(), tmp_path, held_stop=HeldStop())

        mock_lower.assert_not_called()
        assert adapter.physics_thread == _PICKED

    @patch(f"{_GAZEBO_ADAPTER}.lower_physics_thread")
    @patch(f"{_GAZEBO_ADAPTER}.spawn_from_seed", return_value=None)
    def test_a_spawn_with_no_launched_world_lowers_nothing(
        self, _mock_spawn: MagicMock, mock_lower: MagicMock, tmp_path: Path
    ) -> None:
        GazeboAdapter(_PROFILE).spawn_robot(_make_seed(), tmp_path, held_stop=HeldStop())

        mock_lower.assert_not_called()


class TestEngineExit:
    def test_none_before_launch(self) -> None:
        assert GazeboAdapter(_PROFILE).engine_exit() is None

    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_none_while_gzserver_runs(
        self, mock_launch: MagicMock, _mock_xvfb: MagicMock, tmp_path: Path
    ) -> None:
        mock_launch.return_value.poll.return_value = None
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)
        assert adapter.engine_exit() is None

    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_exited_gzserver_reports_status_and_last_log_line(
        self, mock_launch: MagicMock, _mock_xvfb: MagicMock, tmp_path: Path
    ) -> None:
        (tmp_path / "gzserver.log").write_text("[Msg] Loading world\nAssertion failed.\n\n")
        mock_launch.return_value.poll.return_value = -6
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)

        exit_ = adapter.engine_exit()

        assert exit_ is not None
        assert exit_.process == "gzserver"
        assert exit_.returncode == -6
        assert exit_.log_name == "gzserver.log"
        assert exit_.last_log_line == "Assertion failed."

    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_missing_log_leaves_the_line_out(
        self, mock_launch: MagicMock, _mock_xvfb: MagicMock, tmp_path: Path
    ) -> None:
        mock_launch.return_value.poll.return_value = 255
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)

        exit_ = adapter.engine_exit()

        assert exit_ is not None
        assert exit_.last_log_line is None

    @patch(f"{_GAZEBO_ADAPTER}._kill_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.kill_gazebo")
    @patch(f"{_GAZEBO_ADAPTER}._ensure_xvfb")
    @patch(f"{_GAZEBO_ADAPTER}.launch_gazebo_headless")
    def test_none_after_teardown(
        self,
        mock_launch: MagicMock,
        _mock_xvfb: MagicMock,
        _mock_kill_gz: MagicMock,
        _mock_kill_xvfb: MagicMock,
        tmp_path: Path,
    ) -> None:
        mock_launch.return_value.poll.return_value = -6
        adapter = GazeboAdapter(_PROFILE)
        adapter.launch_engine(tmp_path / "w.sdf", headless=True, timeout_s=90)
        adapter.teardown()
        assert adapter.engine_exit() is None


class TestInjectDynamicActors:
    @patch(f"{_GAZEBO_ADAPTER}._get_actor_injector")
    def test_calls_pro_injector_with_actors_and_world(
        self, mock_get_injector: MagicMock, tmp_path: Path
    ) -> None:
        injector = MagicMock()
        mock_get_injector.return_value = injector
        actors = [MagicMock(), MagicMock()]
        seed = _make_seed(actors_dynamic=actors)
        world = tmp_path / "w.sdf"
        GazeboAdapter(_PROFILE).inject_dynamic_actors(seed, world, tmp_path)
        injector.assert_called_once_with(actors, world)

    @patch(f"{_GAZEBO_ADAPTER}._get_actor_injector")
    def test_noop_when_seed_has_no_actors(
        self, mock_get_injector: MagicMock, tmp_path: Path
    ) -> None:
        seed = _make_seed(actors_dynamic=[])
        GazeboAdapter(_PROFILE).inject_dynamic_actors(seed, tmp_path / "w.sdf", tmp_path)
        mock_get_injector.assert_not_called()

    @patch(f"{_GAZEBO_ADAPTER}._get_actor_injector", return_value=None)
    def test_raises_when_pro_absent(self, _mock_get_injector: MagicMock, tmp_path: Path) -> None:
        seed = _make_seed(actors_dynamic=[MagicMock()])
        with pytest.raises(RuntimeError, match="requires simsentry-pro, which is not installed"):
            GazeboAdapter(_PROFILE).inject_dynamic_actors(seed, tmp_path / "w.sdf", tmp_path)


class TestArmDynamicActors:
    def test_is_a_no_op_for_actor_bearing_seed(self) -> None:
        """Gazebo's actor driver subprocess is armed by the start file the runner writes.

        ``arm_dynamic_actors`` therefore does nothing here, but it must still
        accept a seed with actors without raising.
        """
        seed = _make_seed(actors_dynamic=[MagicMock()])
        assert GazeboAdapter(_PROFILE).arm_dynamic_actors(seed, 12.5) is None

    def test_is_a_no_op_for_seed_without_actors(self) -> None:
        seed = _make_seed(actors_dynamic=[])
        assert GazeboAdapter(_PROFILE).arm_dynamic_actors(seed, None) is None

    def test_stop_is_a_no_op(self) -> None:
        """The runner stops the subprocess driver it started, so the adapter has nothing to stop."""
        assert GazeboAdapter(_PROFILE).stop_dynamic_actors() is None
