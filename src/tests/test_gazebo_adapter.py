# SPDX-License-Identifier: MIT
"""Tests for ``simsentry.adapters.gazebo``.

All subprocess interactions are mocked; these tests run without
Gazebo, ROS 2, or any robot model files on disk.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters.clock import ClockPublisherPresentError
from simsentry.adapters.gazebo import (
    CONTACT_TOPIC,
    FUEL_FOLDER_ENV,
    GAZEBO_DEFAULT_MASTER_PORT,
    GROUND_TRUTH_TOPIC,
    GZCLIENT_FUEL_FOLDER_NAME,
    GZSERVER_FUEL_FOLDER_NAME,
    GZSERVER_RASTERIZER_THREADS,
    MODEL_DATABASE_ENV,
    RASTERIZER_THREADS_ENV,
    ContactSensorInjectionError,
    FrictionDirectionError,
    GazeboDriveState,
    GazeboMasterPortInUseError,
    GroundTruthInjectionError,
    LinkInertialError,
    NoContactSensorLinkError,
    SensorRemovalError,
    SpawnRequest,
    _build_spawn_command,
    _derive_spawn_z,
    add_properties_plugin,
    check_gazebo_master_port,
    collision_extents,
    gazebo_master_port,
    inject_contact_sensors,
    inject_ground_truth_publisher,
    kill_gazebo,
    _start_factory_call,
    launch_gazebo_headless,
    launch_gzclient,
    model_downloads,
    remove_fuel_folders,
    remove_sensors,
    resolve_model_path,
    rewrite_mesh_uris,
    sample_joint_rate,
    sample_model_pose_via_gz_cli,
    sdf_url_references,
    set_friction_directions,
    set_link_inertials,
    spawn_from_seed,
    spawn_mesh_folders,
    spawn_robot_subprocess,
    start_paused_world,
    urdf_to_sdf,
)
from simsentry.adapters.physics_thread import PhysicsThreadPriority
from simsentry.adapters.process_group import (
    lower_run_processes,
    session_registry_path,
    set_session_registry,
)
from simsentry.collision_mesh import (
    ConversionDownloadError,
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    UrlReferenceError,
)
from simsentry.dds_profile import DDS_PROFILE_ENV, LOCALHOST_ONLY_ENV
from simsentry.dds_profile import profile_path as dds_profile_path
from simsentry.robot_profile import (
    BUILTIN_ROBOT_PROFILES,
    CollisionConfig,
    GazeboAssetConfig,
    LinkInertial,
    RobotProfile,
)


def _profile_with_sdf(sdf_path: Path) -> RobotProfile:
    return RobotProfile(
        model_name="test_robot",
        gazebo_asset=GazeboAssetConfig(sdf_path=sdf_path),
    )


class TestResolveModelPath:
    """Tests for ``resolve_model_path`` (profile-based)."""

    def test_returns_sdf_path_from_profile(self, tmp_path: Path) -> None:
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf/>")
        prof = _profile_with_sdf(sdf)
        assert resolve_model_path(prof) == sdf.resolve()

    def test_missing_gazebo_asset_raises(self) -> None:
        prof = RobotProfile(model_name="isaac_only")
        with pytest.raises(ValueError, match="no Gazebo SDF"):
            resolve_model_path(prof)

    def test_urdf_only_profile_raises(self) -> None:
        prof = RobotProfile(
            model_name="urdf_only",
            gazebo_asset=GazeboAssetConfig(urdf_path=Path("/foo.urdf")),
        )
        with pytest.raises(ValueError, match="no Gazebo SDF"):
            resolve_model_path(prof)

    def test_missing_sdf_file_raises_file_not_found(self, tmp_path: Path) -> None:
        prof = _profile_with_sdf(tmp_path / "nonexistent.sdf")
        with pytest.raises(FileNotFoundError, match="Robot SDF not found"):
            resolve_model_path(prof)

    def test_empty_sdf_file_raises_runtime_error(self, tmp_path: Path) -> None:
        sdf = tmp_path / "empty.sdf"
        sdf.write_text("")
        prof = _profile_with_sdf(sdf)
        with pytest.raises(RuntimeError, match="is empty"):
            resolve_model_path(prof)

    @patch("simsentry.adapters.gazebo.Path.is_file", return_value=True)
    def test_builtin_waffle_profile_resolves(self, _mock_is_file: MagicMock) -> None:
        # The empty-file check still runs, so mock stat.st_size > 0 too.
        with patch.object(Path, "stat") as mock_stat:
            mock_stat.return_value = MagicMock(st_size=1024)
            path = resolve_model_path(BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"])
        assert path == Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        )


_SAMPLE_GZ_MODEL_OUTPUT = "3.50 -1.20 0.00 0.00 0.00 1.57\n"


def _make_completed(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


class TestSampleModelPoseViaGzCli:
    """Verify the free helper parses ``gz model -m <name> -p`` output."""

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_parses_valid_output(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed(_SAMPLE_GZ_MODEL_OUTPUT)
        result = sample_model_pose_via_gz_cli("some_model")
        assert result is not None
        x, y, yaw = result
        assert x == pytest.approx(3.50)
        assert y == pytest.approx(-1.20)
        assert yaw == pytest.approx(1.57)
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert cmd == ["gz", "model", "-m", "some_model", "-p"]

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_returns_none_on_timeout(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=[], timeout=3)
        assert sample_model_pose_via_gz_cli("some_model") is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_returns_none_on_missing_binary(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = FileNotFoundError("gz")
        assert sample_model_pose_via_gz_cli("some_model") is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_returns_none_on_non_zero_exit(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("", returncode=1)
        assert sample_model_pose_via_gz_cli("some_model") is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_returns_none_on_short_output(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("1.0 2.0\n")
        assert sample_model_pose_via_gz_cli("some_model") is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_returns_none_on_unparseable_floats(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _make_completed("not_a_number 2.0 0.0 0.0 0.0 0.0\n")
        assert sample_model_pose_via_gz_cli("some_model") is None


class TestUrdfToSdf:
    """Tests for ``urdf_to_sdf``."""

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_success_writes_sdf(self, mock_run: MagicMock, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        out_dir = tmp_path / "output"

        mock_run.return_value = MagicMock(returncode=0, stdout="<sdf>converted</sdf>", stderr="")

        result = urdf_to_sdf(urdf_file, output_dir=out_dir)

        assert result == (out_dir / "robot.sdf").resolve()
        assert result.read_text() == "<sdf>converted</sdf>"

        # Verify the command was correct.
        cmd = mock_run.call_args[0][0]
        assert cmd[0:3] == ["gz", "sdf", "-p"]
        assert cmd[3] == str(urdf_file.resolve())

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_the_conversion_gets_an_empty_fuel_folder_of_its_own(
        self, mock_run: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        out_dir = tmp_path / "output"
        (out_dir / "gz_sdf_fuel").mkdir(parents=True)
        (out_dir / "gz_sdf_fuel" / "left.txt").write_text("x")
        monkeypatch.setenv("IGN_FUEL_CACHE_PATH", str(tmp_path / "home_fuel"))
        seen: list[tuple[str, list[Path]]] = []

        def run(*args: object, **kwargs: object) -> MagicMock:
            folder = kwargs["env"]["IGN_FUEL_CACHE_PATH"]  # type: ignore[index]
            seen.append((folder, list(Path(folder).iterdir())))
            return MagicMock(returncode=0, stdout="<sdf/>", stderr="")

        mock_run.side_effect = run

        urdf_to_sdf(urdf_file, output_dir=out_dir)

        assert seen == [(str((out_dir / "gz_sdf_fuel").resolve()), [])]
        assert not (out_dir / "gz_sdf_fuel").exists()

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_a_model_the_conversion_downloads_is_refused(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        def run(*args: object, **kwargs: object) -> MagicMock:
            model = Path(kwargs["env"]["IGN_FUEL_CACHE_PATH"]) / "fuel.example.com/a/models/part/1"  # type: ignore[index]
            model.mkdir(parents=True)
            (model / "model.config").write_text("<model/>")
            (model / "model.sdf").write_text("<sdf/>")
            return MagicMock(returncode=0, stdout="<sdf/>", stderr="")

        mock_run.side_effect = run

        with pytest.raises(ConversionDownloadError) as caught:
            urdf_to_sdf(urdf_file, output_dir=tmp_path / "output")
        assert caught.value.models == ("fuel.example.com/a/models/part/1",)
        assert caught.value.urls == ()
        assert not (tmp_path / "output" / "gz_sdf_fuel").exists()

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_a_url_the_conversion_could_not_download_is_refused(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        url = "https://fuel.example.com/1.0/a/models/part/1"
        # gz sdf's output with nothing listening on the server's port, measured on gazebo11.
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="<sdf/>",
            stderr=(
                "libcurl: (7) Failed to connect to fuel.example.com port 443 after 5 ms: "
                f"Connection refused\nError Code 12 Msg: Unable to find uri[{url}]\n"
                f"Error Code 11 Msg: Invalid uri[{url}]. Should be model://{url}\n"
            ),
        )

        with pytest.raises(ConversionDownloadError) as caught:
            urdf_to_sdf(urdf_file, output_dir=tmp_path)
        assert caught.value.urls == (url,)
        assert caught.value.models == ()

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_a_download_cut_off_by_the_timeout_is_refused(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        def run(*args: object, **kwargs: object) -> MagicMock:
            folder = Path(kwargs["env"]["IGN_FUEL_CACHE_PATH"])  # type: ignore[index]
            (folder / "fuel.example.com").mkdir()
            (folder / "fuel.example.com" / "part.zip").write_bytes(b"PK")
            raise subprocess.TimeoutExpired(
                cmd="gz",
                timeout=30,
                stderr=f"Error Code 12 Msg: Unable to find uri[{url}]\n".encode(),
            )

        url = "https://fuel.example.com/1.0/a/models/other/1"
        mock_run.side_effect = run

        with pytest.raises(ConversionDownloadError) as caught:
            urdf_to_sdf(urdf_file, output_dir=tmp_path)
        assert caught.value.models == ("fuel.example.com/part.zip",)
        assert caught.value.urls == (url,)
        assert not (tmp_path / "gz_sdf_fuel").exists()

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_a_local_include_it_cannot_find_is_not_a_download(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="<sdf>converted</sdf>",
            stderr="Error Code 12 Msg: Unable to find uri[model://missing_part]\n",
        )

        assert urdf_to_sdf(urdf_file, output_dir=tmp_path).read_text() == "<sdf>converted</sdf>"

    def test_missing_urdf_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="URDF file not found"):
            urdf_to_sdf(tmp_path / "nonexistent.urdf")

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_missing_gz_binary_raises_file_not_found(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        mock_run.side_effect = FileNotFoundError()

        with pytest.raises(FileNotFoundError, match="gz"):
            urdf_to_sdf(urdf_file, output_dir=tmp_path)

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_nonzero_exit_raises_runtime_error(self, mock_run: MagicMock, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="parse error")

        with pytest.raises(RuntimeError, match="conversion failed"):
            urdf_to_sdf(urdf_file, output_dir=tmp_path)

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_empty_stdout_raises_runtime_error(self, mock_run: MagicMock, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        with pytest.raises(RuntimeError) as exc_info:
            urdf_to_sdf(urdf_file, output_dir=tmp_path)
        assert str(exc_info.value) == (
            "URDF→SDF conversion produced no SDF. "
            "Check that the URDF is valid and not a xacro file."
        )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_empty_stdout_quotes_what_gz_sdf_said(
        self, mock_run: MagicMock, tmp_path: Path
    ) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        # gz sdf's output on a joint to a missing link, measured on Humble's gazebo11.
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="",
            stderr="Error:   Failed to build tree: child link [no_such_link] of joint [j] "
            "not found\n",
        )

        with pytest.raises(RuntimeError) as exc_info:
            urdf_to_sdf(urdf_file, output_dir=tmp_path)
        assert str(exc_info.value) == (
            "URDF→SDF conversion produced no SDF. gz sdf said: Error: Failed to build tree: "
            "child link [no_such_link] of joint [j] not found. Check that the URDF is valid "
            "and not a xacro file."
        )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_empty_stdout_drops_color_codes(self, mock_run: MagicMock, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="",
            stderr="\x1b[1;31mError [parser.cc:403]\x1b[0m Error parsing XML in file [robot.urdf]: "
            "Error reading end tag.\n",
        )

        with pytest.raises(RuntimeError) as exc_info:
            urdf_to_sdf(urdf_file, output_dir=tmp_path)
        assert "\x1b" not in str(exc_info.value)
        assert (
            "gz sdf said: Error [parser.cc:403] Error parsing XML in file [robot.urdf]: "
            "Error reading end tag. Check" in str(exc_info.value)
        )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_timeout_raises_runtime_error(self, mock_run: MagicMock, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        mock_run.side_effect = subprocess.TimeoutExpired(cmd="gz", timeout=30)

        with pytest.raises(RuntimeError, match="timed out"):
            urdf_to_sdf(urdf_file, output_dir=tmp_path)

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_default_output_dir(self, mock_run: MagicMock, tmp_path: Path) -> None:
        """When output_dir is None, a fresh private temp directory is used."""
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")

        mock_run.return_value = MagicMock(returncode=0, stdout="<sdf/>", stderr="")

        with patch(
            "simsentry.adapters.gazebo.tempfile.mkdtemp",
            return_value=str(tmp_path / "private"),
        ) as mock_mkdtemp:
            (tmp_path / "private").mkdir()
            result = urdf_to_sdf(urdf_file)
        mock_mkdtemp.assert_called_once()
        assert result.parent == (tmp_path / "private").resolve()


_SINGLE_LINK_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="simple_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.4 0.3 0.15</size></box></geometry>
      </collision>
    </link>
  </model>
</sdf>
"""

_MULTI_LINK_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="multi_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.4 0.3 0.15</size></box></geometry>
      </collision>
    </link>
    <link name="left_wheel_link">
      <collision name="left_wheel_collision">
        <geometry><cylinder><radius>0.1</radius><length>0.04</length></cylinder></geometry>
      </collision>
    </link>
    <link name="right_wheel_link">
      <collision name="right_wheel_collision">
        <geometry><cylinder><radius>0.1</radius><length>0.04</length></cylinder></geometry>
      </collision>
    </link>
  </model>
</sdf>
"""

_MIXED_LINK_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="mixed_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.4 0.3 0.15</size></box></geometry>
      </collision>
    </link>
    <link name="lidar_link">
      <!-- visual-only link, no collision -->
      <visual name="lidar_visual">
        <geometry><cylinder><radius>0.04</radius><length>0.02</length></cylinder></geometry>
      </visual>
    </link>
  </model>
</sdf>
"""

_ALREADY_PATCHED_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="patched_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.4 0.3 0.15</size></box></geometry>
      </collision>
      <sensor name="existing_contact" type="contact">
        <always_on>true</always_on>
      </sensor>
    </link>
  </model>
</sdf>
"""

_NO_MODEL_SDF = """\
<?xml version="1.0" ?>
<sdf version="1.7">
  <world name="empty"/>
</sdf>
"""


def _write_sdf(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


class TestInjectContactSensors:
    """Tests for ``inject_contact_sensors``."""

    def test_dtd_sdf_is_refused(self, tmp_path: Path) -> None:
        """A DTD-carrying SDF (entity-expansion surface; the file can be
        operator-supplied via BYOS robot.sdf_path) is treated as
        unparseable: the injection fails by name instead of the parser
        expanding entities."""
        dtd_sdf = _SINGLE_LINK_SDF.replace(
            '<?xml version="1.0" ?>',
            '<?xml version="1.0" ?><!DOCTYPE sdf [<!ENTITY a "b">]>',
        )
        sdf = _write_sdf(tmp_path, "dtd.sdf", dtd_sdf)

        with pytest.raises(ContactSensorInjectionError, match="could not parse"):
            inject_contact_sensors(sdf, tmp_path / "work")

    def test_single_link_gets_sensor_and_plugin(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF)
        work = tmp_path / "work"

        out = inject_contact_sensors(sdf, work)

        assert out == work / "robot_contact.sdf"
        assert out.is_file()
        tree = ET.parse(out)
        link = tree.getroot().find("model/link")
        assert link is not None
        sensors = link.findall("sensor")
        assert len(sensors) == 1
        assert sensors[0].get("type") == "contact"
        assert sensors[0].get("name") == "base_link_contact"
        plugin = sensors[0].find("plugin")
        assert plugin is not None
        assert plugin.get("filename") == "libgazebo_ros_bumper.so"
        remapping = plugin.find("ros/remapping")
        assert remapping is not None
        assert CONTACT_TOPIC in (remapping.text or "")
        contact_collisions = [c.text for c in sensors[0].findall("contact/collision")]
        assert contact_collisions == ["base_collision"]

    def test_multi_link_robot_every_link_patched(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)

        out = inject_contact_sensors(sdf, tmp_path / "work")

        assert out != sdf
        tree = ET.parse(out)
        model = tree.getroot().find("model")
        assert model is not None
        links = model.findall("link")
        assert len(links) == 3
        for link in links:
            sensors = [s for s in link.findall("sensor") if s.get("type") == "contact"]
            assert len(sensors) == 1, f"Link {link.get('name')} missing contact sensor"
            assert sensors[0].get("name") == f"{link.get('name')}_contact"

    def test_link_without_collision_is_skipped(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "mixed.sdf", _MIXED_LINK_SDF)

        out = inject_contact_sensors(sdf, tmp_path / "work")

        tree = ET.parse(out)
        model = tree.getroot().find("model")
        assert model is not None
        base_link = model.find("link[@name='base_link']")
        lidar_link = model.find("link[@name='lidar_link']")
        assert base_link is not None and lidar_link is not None
        assert len(base_link.findall("sensor")) == 1
        assert lidar_link.findall("sensor") == []

    def test_already_patched_link_is_not_double_patched(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "patched.sdf", _ALREADY_PATCHED_SDF)

        out = inject_contact_sensors(sdf, tmp_path / "work")

        tree = ET.parse(out)
        link = tree.getroot().find("model/link")
        assert link is not None
        contact_sensors = [s for s in link.findall("sensor") if s.get("type") == "contact"]
        assert len(contact_sensors) == 1
        # The pre-existing sensor was named "existing_contact".
        assert contact_sensors[0].get("name") == "existing_contact"

    def test_malformed_sdf_is_refused(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "bad.sdf", "<sdf><model><unclosed>")

        with pytest.raises(ContactSensorInjectionError, match="could not parse"):
            inject_contact_sensors(sdf, tmp_path / "work")

        # Ensure no output file was written.
        assert not (tmp_path / "work" / "robot_contact.sdf").exists()

    def test_missing_model_element_is_refused(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "world_only.sdf", _NO_MODEL_SDF)

        with pytest.raises(ContactSensorInjectionError, match="no <model> element"):
            inject_contact_sensors(sdf, tmp_path / "work")

        assert not (tmp_path / "work" / "robot_contact.sdf").exists()

    def test_no_collision_bearing_links_is_refused(self, tmp_path: Path) -> None:
        sdf_xml = (
            '<?xml version="1.0" ?>'
            '<sdf version="1.7"><model name="vis_only">'
            '<link name="vis_link"><visual name="v"/></link>'
            "</model></sdf>"
        )
        sdf = _write_sdf(tmp_path, "vis_only.sdf", sdf_xml)

        with pytest.raises(NoContactSensorLinkError, match="no link .* has a <collision>"):
            inject_contact_sensors(sdf, tmp_path / "work")

        assert not (tmp_path / "work" / "robot_contact.sdf").exists()

    def test_a_robot_with_no_collision_names_its_urdf(self, tmp_path: Path) -> None:
        """The SDF read may be a copy in the work folder, so the robot's own file is named too."""
        sdf = _write_sdf(
            tmp_path,
            "vis_only.sdf",
            '<sdf version="1.7"><model name="vis_only"><link name="vis_link"/></model></sdf>',
        )
        urdf = tmp_path / "vis_only.urdf"

        with pytest.raises(NoContactSensorLinkError) as exc_info:
            inject_contact_sensors(sdf, tmp_path / "work", robot_urdf=urdf)

        assert str(exc_info.value) == (
            f"contact sensor injection: no link in {sdf} has a <collision> element, "
            f"so no link can carry a contact sensor (robot URDF {urdf})"
        )

    @pytest.mark.parametrize(
        ("sdf_xml", "exclude_links", "refusal"),
        [
            (
                '<sdf version="1.7"><model name="vis_only"><link name="vis_link"/></model></sdf>',
                [],
                "no link in {} has a <collision> element",
            ),
            (
                _MULTI_LINK_SDF,
                ["base_link", "left_wheel_link", "right_wheel_link"],
                "every collision-bearing link in {} is listed",
            ),
        ],
    )
    def test_a_refusal_names_the_sdf_the_copy_came_from(
        self, tmp_path: Path, sdf_xml: str, exclude_links: list[str], refusal: str
    ) -> None:
        """The copy is deleted with the work folder, so the file the user edits is named."""
        copy = _write_sdf(tmp_path, "robot_meshes.sdf", sdf_xml)
        source = tmp_path / "user" / "robot.sdf"

        with pytest.raises(NoContactSensorLinkError) as exc_info:
            inject_contact_sensors(
                copy, tmp_path / "work", exclude_links=exclude_links, source_sdf=source
            )

        assert refusal.format(source) in str(exc_info.value)
        assert str(copy) not in str(exc_info.value)

    def test_missing_sdf_file_is_refused(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.sdf"

        with pytest.raises(ContactSensorInjectionError, match="could not parse") as exc_info:
            inject_contact_sensors(missing, tmp_path / "work")

        assert not isinstance(exc_info.value, NoContactSensorLinkError)

    def test_patched_sdf_is_well_formed_xml(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)

        out = inject_contact_sensors(sdf, tmp_path / "work")

        # Should re-parse cleanly.
        ET.fromstring(out.read_text(encoding="utf-8"))

    def test_work_dir_created_if_missing(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF)
        nested = tmp_path / "does" / "not" / "exist"
        assert not nested.exists()

        out = inject_contact_sensors(sdf, nested)

        assert nested.is_dir()
        assert out == nested / "robot_contact.sdf"

    def test_original_sdf_is_not_mutated(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF)
        original_text = sdf.read_text(encoding="utf-8")

        inject_contact_sensors(sdf, tmp_path / "work")

        assert sdf.read_text(encoding="utf-8") == original_text

    def test_exclude_links_skips_named_link(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)

        out = inject_contact_sensors(
            sdf,
            tmp_path / "work",
            exclude_links=["left_wheel_link"],
        )

        assert out == tmp_path / "work" / "robot_contact.sdf"
        tree = ET.parse(out)
        model = tree.getroot().find("model")
        assert model is not None

        left = model.find("link[@name='left_wheel_link']")
        base = model.find("link[@name='base_link']")
        right = model.find("link[@name='right_wheel_link']")
        assert left is not None and base is not None and right is not None

        # Excluded link has no contact sensor.
        assert [s for s in left.findall("sensor") if s.get("type") == "contact"] == []
        # Non-excluded links still patched.
        assert len([s for s in base.findall("sensor") if s.get("type") == "contact"]) == 1
        assert len([s for s in right.findall("sensor") if s.get("type") == "contact"]) == 1

    def test_exclude_links_all_collision_bearing_is_refused(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)

        with pytest.raises(NoContactSensorLinkError, match="every collision-bearing link"):
            inject_contact_sensors(
                sdf,
                tmp_path / "work",
                exclude_links=[
                    "base_link",
                    "left_wheel_link",
                    "right_wheel_link",
                ],
            )

        assert not (tmp_path / "work" / "robot_contact.sdf").exists()

    def test_exclude_links_unknown_name_is_noop_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)

        with caplog.at_level("WARNING", logger="simsentry.adapters.gazebo"):
            out = inject_contact_sensors(
                sdf,
                tmp_path / "work",
                exclude_links=["this_link_does_not_exist"],
            )

        # Every real link was still patched.
        tree = ET.parse(out)
        model = tree.getroot().find("model")
        assert model is not None
        for link in model.findall("link"):
            sensors = [s for s in link.findall("sensor") if s.get("type") == "contact"]
            assert len(sensors) == 1, f"link {link.get('name')} missing contact sensor"

        # And a warning naming the typo, and the merge that also produces it, was logged.
        warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
        assert any("this_link_does_not_exist" in msg for msg in warnings)
        assert any("urdf-exclude-links" in msg for msg in warnings)


_WHEELED_SDF = """\
<sdf version="1.7">
  <model name="wheeled_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.3 0.2 0.1</size></box></geometry>
      </collision>
    </link>
    <link name="left_wheel_link">
      <collision name="left_wheel_collision">
        <geometry><cylinder><radius>0.03</radius><length>0.02</length></cylinder></geometry>
        <surface><friction><ode><mu>1.0</mu><fdir1>0 0 0</fdir1></ode></friction></surface>
      </collision>
    </link>
    <link name="right_wheel_link">
      <collision name="right_wheel_collision">
        <geometry><cylinder><radius>0.03</radius><length>0.02</length></cylinder></geometry>
      </collision>
    </link>
  </model>
</sdf>
"""


def _collision(sdf_path: Path, name: str) -> ET.Element:
    [found] = [c for c in ET.parse(sdf_path).getroot().iter("collision") if c.get("name") == name]
    return found


class TestSetFrictionDirections:
    """Tests for ``set_friction_directions``."""

    def test_a_named_collision_gets_its_direction(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)
        work = tmp_path / "work"

        out = set_friction_directions(sdf, work, {"left_wheel_collision": (0.0, 0.0, 1.0)})

        assert out == work / "robot_friction.sdf"
        ode = _collision(out, "left_wheel_collision").find("surface/friction/ode")
        assert ode.findtext("fdir1") == "0 0 1"
        assert ode.findtext("mu") == "1.0"

    def test_a_collision_with_no_surface_gets_one(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        out = set_friction_directions(
            sdf, tmp_path / "work", {"right_wheel_collision": (0.0, 0.5, 1.0)}
        )

        right = _collision(out, "right_wheel_collision")
        assert right.findtext("surface/friction/ode/fdir1") == "0 0.5 1"

    def test_a_collision_that_is_not_named_keeps_its_surface(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        out = set_friction_directions(
            sdf, tmp_path / "work", {"right_wheel_collision": (0.0, 0.0, 1.0)}
        )

        assert _collision(out, "left_wheel_collision").findtext("surface/friction/ode/fdir1") == (
            "0 0 0"
        )
        assert _collision(out, "base_collision").find("surface") is None

    def test_no_directions_returns_the_sdf_unchanged(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        assert set_friction_directions(sdf, tmp_path / "work", {}) == sdf
        assert not (tmp_path / "work").exists()

    def test_a_missing_collision_raises_with_its_name(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        with pytest.raises(FrictionDirectionError, match="0 collisions named 'caster_collision'"):
            set_friction_directions(sdf, tmp_path / "work", {"caster_collision": (0.0, 0.0, 1.0)})

    def test_a_collision_name_used_twice_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(
            tmp_path, "twice.sdf", _WHEELED_SDF.replace("right_wheel_collision", "base_collision")
        )

        with pytest.raises(FrictionDirectionError, match="2 collisions named 'base_collision'"):
            set_friction_directions(sdf, tmp_path / "work", {"base_collision": (0.0, 0.0, 1.0)})

    def test_an_sdf_that_does_not_parse_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "bad.sdf", "<sdf><model")

        with pytest.raises(FrictionDirectionError, match="could not parse"):
            set_friction_directions(sdf, tmp_path / "work", {"base_collision": (0.0, 0.0, 1.0)})


def _link(sdf_path: Path, name: str) -> ET.Element:
    [found] = [
        link for link in ET.parse(sdf_path).getroot().iter("link") if link.get("name") == name
    ]
    return found


class TestSetLinkInertials:
    """Tests for ``set_link_inertials``."""

    def test_a_named_link_gets_its_inertial_first(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)
        work = tmp_path / "work"

        out = set_link_inertials(
            sdf, work, {"base_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 0.001))}
        )

        assert out == work / "robot_inertials.sdf"
        base = _link(out, "base_link")
        assert base[0].tag == "inertial"
        assert base.findtext("inertial/mass") == "1"
        matrix = base.find("inertial/inertia")
        assert [matrix.findtext(tag) for tag in ("ixx", "iyy", "izz")] == ["1", "1", "0.001"]
        assert [matrix.findtext(tag) for tag in ("ixy", "ixz", "iyz")] == ["0", "0", "0"]
        assert base.find("collision") is not None

    def test_a_link_that_is_not_named_stays_without_one(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        out = set_link_inertials(
            sdf,
            tmp_path / "work",
            {"left_wheel_link": LinkInertial(mass_kg=0.5, inertia_kg_m2=(0.1, 0.2, 0.3))},
        )

        assert _link(out, "left_wheel_link").findtext("inertial/inertia/iyy") == "0.2"
        assert _link(out, "base_link").find("inertial") is None
        assert _link(out, "right_wheel_link").find("inertial") is None

    def test_no_inertials_returns_the_sdf_unchanged(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        assert set_link_inertials(sdf, tmp_path / "work", {}) == sdf
        assert not (tmp_path / "work").exists()

    def test_a_missing_link_raises_with_its_name(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)

        with pytest.raises(LinkInertialError, match="0 links named 'caster_link'"):
            set_link_inertials(
                sdf,
                tmp_path / "work",
                {"caster_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 1.0))},
            )

    def test_a_link_name_used_twice_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(
            tmp_path, "twice.sdf", _WHEELED_SDF.replace("right_wheel_link", "base_link")
        )

        with pytest.raises(LinkInertialError, match="2 links named 'base_link'"):
            set_link_inertials(
                sdf,
                tmp_path / "work",
                {"base_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 1.0))},
            )

    def test_a_link_that_states_an_inertial_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(
            tmp_path,
            "declared.sdf",
            _WHEELED_SDF.replace(
                '<link name="base_link">',
                '<link name="base_link"><inertial><mass>2</mass></inertial>',
            ),
        )

        with pytest.raises(LinkInertialError, match="'base_link' already has an <inertial>"):
            set_link_inertials(
                sdf,
                tmp_path / "work",
                {"base_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 1.0))},
            )

    def test_an_sdf_that_does_not_parse_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "bad.sdf", "<sdf><model")

        with pytest.raises(LinkInertialError, match="could not parse"):
            set_link_inertials(
                sdf,
                tmp_path / "work",
                {"base_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 1.0))},
            )


_SENSOR_SDF = """\
<sdf version="1.7">
  <model name="sensing_bot">
    <link name="base_link">
      <collision name="base_collision">
        <geometry><box><size>0.3 0.2 0.1</size></box></geometry>
      </collision>
      <sensor name="imu" type="imu"><update_rate>200</update_rate></sensor>
    </link>
    <link name="camera_link">
      <sensor name="camera" type="camera">
        <update_rate>30</update_rate>
        <plugin name="camera_driver" filename="libgazebo_ros_camera.so"/>
      </sensor>
    </link>
  </model>
</sdf>
"""


def _sensor_names(sdf_path: Path) -> list[str]:
    return [sensor.get("name") for sensor in ET.parse(sdf_path).getroot().iter("sensor")]


class TestRemoveSensors:
    """Tests for ``remove_sensors``."""

    def test_a_named_sensor_goes_and_its_link_stays(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "sensing.sdf", _SENSOR_SDF)
        work = tmp_path / "work"

        out = remove_sensors(sdf, work, ["camera"])

        assert out == work / "robot_sensors.sdf"
        assert _sensor_names(out) == ["imu"]
        assert _link(out, "camera_link") is not None
        assert "libgazebo_ros_camera.so" not in out.read_text()

    def test_no_names_returns_the_sdf_unchanged(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "sensing.sdf", _SENSOR_SDF)

        assert remove_sensors(sdf, tmp_path / "work", []) == sdf
        assert not (tmp_path / "work").exists()

    def test_a_missing_sensor_raises_with_its_name(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "sensing.sdf", _SENSOR_SDF)

        with pytest.raises(SensorRemovalError, match="0 sensors named 'depth'"):
            remove_sensors(sdf, tmp_path / "work", ["depth"])

    def test_a_sensor_name_used_twice_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "twice.sdf", _SENSOR_SDF.replace('name="imu"', 'name="camera"'))

        with pytest.raises(SensorRemovalError, match="2 sensors named 'camera'"):
            remove_sensors(sdf, tmp_path / "work", ["camera"])

    def test_an_sdf_that_does_not_parse_raises(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "bad.sdf", "<sdf><model")

        with pytest.raises(SensorRemovalError, match="could not parse"):
            remove_sensors(sdf, tmp_path / "work", ["camera"])


class TestInjectGroundTruthPublisher:
    """Tests for ``inject_ground_truth_publisher``."""

    def _plugin(self, path: Path) -> ET.Element:
        [plugin] = [
            p
            for p in ET.parse(path).getroot().find("model").findall("plugin")
            if p.get("filename") == "libgazebo_ros_p3d.so"
        ]
        return plugin

    def test_the_first_link_publishes_its_world_pose(self, tmp_path: Path) -> None:
        sdf = _write_sdf(tmp_path, "multi.sdf", _MULTI_LINK_SDF)
        work = tmp_path / "work"

        out = inject_ground_truth_publisher(sdf, work)

        assert out == work / "robot_ground_truth.sdf"
        plugin = self._plugin(out)
        assert plugin.findtext("body_name") == "base_link"
        assert plugin.findtext("frame_name") == "world"
        assert plugin.findtext("update_rate") == "50"
        namespace = plugin.findtext("ros/namespace")
        remap_from, _, remap_to = plugin.findtext("ros/remapping").partition(":=")
        assert remap_from == "odom"
        assert f"{namespace}/{remap_to}" == GROUND_TRUTH_TOPIC

    def test_a_missed_remap_still_stays_off_odom(self, tmp_path: Path) -> None:
        out = inject_ground_truth_publisher(
            _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF), tmp_path / "work"
        )
        assert self._plugin(out).findtext("ros/namespace") not in ("", "/")

    def test_the_named_canonical_link_wins(self, tmp_path: Path) -> None:
        sdf = _write_sdf(
            tmp_path,
            "canonical.sdf",
            _MULTI_LINK_SDF.replace(
                '<model name="multi_bot">',
                '<model name="multi_bot" canonical_link="left_wheel_link">',
            ),
        )
        out = inject_ground_truth_publisher(sdf, tmp_path / "work")
        assert self._plugin(out).findtext("body_name") == "left_wheel_link"

    def test_the_contact_sensors_are_kept(self, tmp_path: Path) -> None:
        contact = inject_contact_sensors(
            _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF), tmp_path / "work"
        )
        out = inject_ground_truth_publisher(contact, tmp_path / "work")
        link = ET.parse(out).getroot().find("model/link")
        assert [s.get("type") for s in link.findall("sensor")] == ["contact"]

    def test_a_model_that_carries_the_publisher_is_returned_unchanged(self, tmp_path: Path) -> None:
        once = inject_ground_truth_publisher(
            _write_sdf(tmp_path, "simple.sdf", _SINGLE_LINK_SDF), tmp_path / "work"
        )
        assert inject_ground_truth_publisher(once, tmp_path / "again") == once
        assert not (tmp_path / "again").exists()

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            (_NO_MODEL_SDF, "no <model>"),
            ('<sdf version="1.7"><model name="empty"/></sdf>', "no named <link>"),
            ("<sdf><model", "could not parse"),
        ],
    )
    def test_a_robot_that_cannot_carry_it_raises(
        self, tmp_path: Path, content: str, match: str
    ) -> None:
        sdf = _write_sdf(tmp_path, "bad.sdf", content)
        with pytest.raises(GroundTruthInjectionError, match=match):
            inject_ground_truth_publisher(sdf, tmp_path / "work")


class TestSpawnRequest:
    """Tests for the ``SpawnRequest`` dataclass."""

    def test_defaults(self) -> None:
        req = SpawnRequest()
        assert req.entity_name == "robot_under_test"
        assert req.z == 0.01
        assert req.x == 0.0
        assert req.y == 0.0
        assert req.yaw == 0.0

    def test_from_seed_data(self) -> None:
        """SpawnRequest can be built with realistic seed values."""
        sdf = Path("/some/model.sdf")
        req = SpawnRequest(
            entity_name="waffle",
            model_sdf_path=sdf,
            x=-2.0,
            y=-0.5,
            z=0.01,
            yaw=1.57,
        )
        assert req.entity_name == "waffle"
        assert req.model_sdf_path == sdf
        assert req.x == -2.0
        assert req.y == -0.5
        assert req.yaw == pytest.approx(1.57)


class TestBuildSpawnCommand:
    """Tests for ``_build_spawn_command``."""

    def test_command_structure(self) -> None:
        req = SpawnRequest(
            entity_name="test_bot",
            model_sdf_path=Path("/models/bot.sdf"),
            x=1.0,
            y=2.0,
            z=0.01,
            yaw=3.14,
        )
        cmd = _build_spawn_command(req)

        assert cmd[0:4] == ["ros2", "run", "gazebo_ros", "spawn_entity.py"]
        assert "-entity" in cmd
        assert cmd[cmd.index("-entity") + 1] == "test_bot"
        assert "-file" in cmd
        assert cmd[cmd.index("-file") + 1] == "/models/bot.sdf"
        assert "-x" in cmd
        assert cmd[cmd.index("-x") + 1] == "1.0"
        assert "-y" in cmd
        assert cmd[cmd.index("-y") + 1] == "2.0"
        assert "-z" in cmd
        assert cmd[cmd.index("-z") + 1] == "0.01"
        assert "-Y" in cmd
        assert cmd[cmd.index("-Y") + 1] == "3.14"


class TestSpawnRobotSubprocess:
    """Tests for ``spawn_robot_subprocess``."""

    # spawn_entity.py's output when the service refuses a name already in the world.
    _ALREADY_EXISTS = (
        "[INFO] [1726921230.1] [spawn_entity]: Spawn Entity started\n"
        "[INFO] [1726921230.2] [spawn_entity]: Calling service /spawn_entity\n"
        "[INFO] [1726921230.5] [spawn_entity]: Spawn status: Entity [waffle] already exists.\n"
        "[ERROR] [1726921230.5] [spawn_entity]: Spawn service failed. Exiting.\n"
    )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_success_returns_quietly(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        assert spawn_robot_subprocess(req) is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_failure_quotes_the_services_reason(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=1, stderr=self._ALREADY_EXISTS, stdout="")
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(RuntimeError) as exc_info:
            spawn_robot_subprocess(req)
        assert str(exc_info.value) == (
            'spawn_entity exited with code 1 after printing "[INFO] [1726921230.5] '
            '[spawn_entity]: Spawn status: Entity [waffle] already exists."'
        )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_failure_with_one_line_quotes_that_line(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=1,
            stderr="\x1b[31m[ERROR] [1.0] [spawn_entity]: Spawn service failed. Exiting.\x1b[0m\n",
            stdout="",
        )
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(
            RuntimeError, match=r'printing "\[ERROR\] \[1\.0\] \[spawn_entity\]: Spawn'
        ):
            spawn_robot_subprocess(req)

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_failure_by_signal_with_no_output(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=-11, stderr="", stdout="")
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(RuntimeError) as exc_info:
            spawn_robot_subprocess(req)
        assert str(exc_info.value) == "spawn_entity exited with signal SIGSEGV and printed nothing"

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_timeout_raises(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=5)
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(TimeoutError) as exc_info:
            spawn_robot_subprocess(req, timeout_s=5)
        assert str(exc_info.value) == "spawn_entity did not complete within 5s"

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_timeout_quotes_the_last_line_it_printed(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(
            cmd="ros2",
            timeout=5,
            stderr=b"[INFO] [2.0] [spawn_entity]: Waiting for service /spawn_entity\n",
        )
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(TimeoutError) as exc_info:
            spawn_robot_subprocess(req, timeout_s=5)
        assert str(exc_info.value) == (
            'spawn_entity did not complete within 5s. It last printed "[INFO] [2.0] '
            '[spawn_entity]: Waiting for service /spawn_entity"'
        )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_missing_ros2_raises(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = FileNotFoundError()
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        with pytest.raises(FileNotFoundError, match="ros2"):
            spawn_robot_subprocess(req)

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_passes_correct_timeout(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        req = SpawnRequest(model_sdf_path=Path("/m.sdf"))
        spawn_robot_subprocess(req, timeout_s=42)
        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["timeout"] == 42


class TestSpawnFromSeed:
    """Tests for ``spawn_from_seed`` (profile-based)."""

    @patch("simsentry.adapters.gazebo.remove_sensors", new=lambda p, _w, _n: p)
    @patch("simsentry.adapters.gazebo.set_link_inertials", side_effect=lambda p, _w, _i: p)
    @patch("simsentry.adapters.gazebo.set_friction_directions", side_effect=lambda p, _w, _d: p)
    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch(
        "simsentry.adapters.gazebo.resolve_model_path",
        return_value=Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        ),
    )
    def test_extracts_seed_fields(
        self,
        mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_inject: MagicMock,
        _mock_friction: MagicMock,
        _mock_inertials: MagicMock,
    ) -> None:
        mock_inject.side_effect = lambda p, _w, **_kw: p  # passthrough
        seed = _make_stub_seed(x=-2.0, y=-0.5, yaw=1.57)
        profile = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        spawn_from_seed(seed, profile)
        mock_resolve.assert_called_once_with(profile)

        req: SpawnRequest = mock_spawn.call_args[0][0]
        assert req.x == -2.0
        assert req.y == -0.5
        assert req.yaw == pytest.approx(1.57)
        assert req.z == 0.01

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess")
    def test_a_robot_that_names_a_url_is_refused_before_the_spawn(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        sdf = tmp_path / "bot.sdf"
        sdf.write_text(_URL_SDF, encoding="utf-8")

        with pytest.raises(UrlReferenceError) as caught:
            spawn_from_seed(_make_stub_seed(), _profile_with_sdf(sdf), work_dir=tmp_path / "work")

        assert list(caught.value.references) == _URL_SDF_REFERENCES
        mock_spawn.assert_not_called()
        assert not (tmp_path / "work").exists()

    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch(
        "simsentry.adapters.gazebo.resolve_model_path",
        return_value=Path("/tmp/my_robot.sdf"),
    )
    def test_forwards_profile_through(
        self,
        mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_inject: MagicMock,
    ) -> None:
        """``resolve_model_path`` is invoked with the supplied profile."""
        mock_inject.side_effect = lambda p, _w, **_kw: p
        seed = _make_stub_seed()
        custom_profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=Path("/tmp/my_robot.sdf")),
        )
        spawn_from_seed(seed, custom_profile)
        mock_resolve.assert_called_once_with(custom_profile)

    @patch("simsentry.adapters.gazebo.remove_sensors", new=lambda p, _w, _n: p)
    @patch("simsentry.adapters.gazebo.set_link_inertials", side_effect=lambda p, _w, _i: p)
    @patch("simsentry.adapters.gazebo.set_friction_directions", side_effect=lambda p, _w, _d: p)
    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch(
        "simsentry.adapters.gazebo.resolve_model_path",
        return_value=Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        ),
    )
    def test_timeout_kwarg_forwarded(
        self,
        mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_inject: MagicMock,
        _mock_friction: MagicMock,
        _mock_inertials: MagicMock,
    ) -> None:
        mock_inject.side_effect = lambda p, _w, **_kw: p
        seed = _make_stub_seed()
        profile = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        spawn_from_seed(seed, profile, timeout_s=15)
        _, kwargs = mock_spawn.call_args
        assert kwargs["timeout_s"] == 15

    @patch("simsentry.adapters.gazebo.remove_sensors", new=lambda p, _w, _n: p)
    @patch("simsentry.adapters.gazebo.set_link_inertials", side_effect=lambda p, _w, _i: p)
    @patch("simsentry.adapters.gazebo.set_friction_directions", side_effect=lambda p, _w, _d: p)
    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch(
        "simsentry.adapters.gazebo.resolve_model_path",
        return_value=Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        ),
    )
    def test_uses_patched_sdf_path(
        self,
        mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_inject: MagicMock,
        _mock_friction: MagicMock,
        _mock_inertials: MagicMock,
    ) -> None:
        patched = Path("/tmp/work/robot_contact.sdf")
        mock_inject.return_value = patched
        seed = _make_stub_seed()
        profile = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]

        spawn_from_seed(seed, profile, work_dir=Path("/tmp/work"))

        mock_inject.assert_called_once_with(
            Path("/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"),
            Path("/tmp/work"),
            exclude_links=[],
            robot_urdf=profile.gazebo_asset.urdf_path,
            source_sdf=Path(
                "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
            ),
        )
        req: SpawnRequest = mock_spawn.call_args[0][0]
        assert req.model_sdf_path == patched

    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch(
        "simsentry.adapters.gazebo.resolve_model_path",
        return_value=Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        ),
    )
    def test_forwards_contact_exclude_links_from_profile(
        self,
        mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_inject: MagicMock,
    ) -> None:
        """``profile.collision.exclude_links`` propagates to the injector."""
        mock_inject.side_effect = lambda p, _w, **_kw: p
        seed = _make_stub_seed()
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=Path("/tmp/r.sdf")),
            collision=CollisionConfig(exclude_links=["front_skid", "rear_skid"]),
        )

        spawn_from_seed(seed, profile, work_dir=Path("/tmp/work"))

        _, kwargs = mock_inject.call_args
        assert kwargs["exclude_links"] == ["front_skid", "rear_skid"]

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_the_contact_sensors_go_into_the_copy_with_the_friction_directions(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(
                sdf_path=sdf, friction_directions={"left_wheel_collision": (0.0, 0.0, 1.0)}
            ),
        )

        spawn_from_seed(_make_stub_seed(), profile, work_dir=tmp_path / "work")

        spawned = mock_spawn.call_args[0][0].model_sdf_path
        assert spawned == tmp_path / "work" / "robot_contact.sdf"
        left = _collision(spawned, "left_wheel_collision")
        assert left.findtext("surface/friction/ode/fdir1") == "0 0 1"
        assert ET.parse(spawned).getroot().find("model/link/sensor") is not None

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_the_link_inertials_go_into_the_copy_after_the_friction_directions(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        sdf = _write_sdf(tmp_path, "wheels.sdf", _WHEELED_SDF)
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(
                sdf_path=sdf,
                friction_directions={"left_wheel_collision": (0.0, 0.0, 1.0)},
                link_inertials={
                    "base_link": LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 0.001))
                },
            ),
        )

        spawn_from_seed(_make_stub_seed(), profile, work_dir=tmp_path / "work")

        spawned = mock_spawn.call_args[0][0].model_sdf_path
        assert spawned == tmp_path / "work" / "robot_contact.sdf"
        assert _link(spawned, "base_link").findtext("inertial/inertia/izz") == "0.001"
        assert (
            _collision(spawned, "left_wheel_collision").findtext("surface/friction/ode/fdir1")
            == "0 0 1"
        )
        assert (tmp_path / "work" / "robot_inertials.sdf").is_file()

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_the_profile_s_removed_sensors_are_not_spawned(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        sdf = _write_sdf(tmp_path, "sensing.sdf", _SENSOR_SDF)
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf, removed_sensors=["camera"]),
        )

        spawn_from_seed(_make_stub_seed(), profile, work_dir=tmp_path / "work")

        spawned = mock_spawn.call_args[0][0].model_sdf_path
        assert "camera" not in _sensor_names(spawned)
        assert "imu" in _sensor_names(spawned)
        assert (tmp_path / "work" / "robot_sensors.sdf").is_file()

    @patch("simsentry.adapters.gazebo.inject_ground_truth_publisher")
    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch("simsentry.adapters.gazebo.resolve_model_path", return_value=Path("/tmp/r.sdf"))
    @pytest.mark.parametrize("publish", [True, False])
    def test_the_ground_truth_publisher_follows_the_contact_patch(
        self,
        _mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_contacts: MagicMock,
        mock_ground_truth: MagicMock,
        publish: bool,
    ) -> None:
        mock_contacts.return_value = Path("/tmp/work/robot_contact.sdf")
        mock_ground_truth.return_value = Path("/tmp/work/robot_ground_truth.sdf")
        profile = _profile_with_sdf(Path("/tmp/r.sdf"))

        spawn_from_seed(
            _make_stub_seed(), profile, work_dir=Path("/tmp/work"), publish_ground_truth=publish
        )

        req: SpawnRequest = mock_spawn.call_args[0][0]
        if publish:
            mock_ground_truth.assert_called_once_with(
                Path("/tmp/work/robot_contact.sdf"), Path("/tmp/work")
            )
            assert req.model_sdf_path == Path("/tmp/work/robot_ground_truth.sdf")
        else:
            mock_ground_truth.assert_not_called()
            assert req.model_sdf_path == Path("/tmp/work/robot_contact.sdf")

    @patch(
        "simsentry.adapters.gazebo.inject_ground_truth_publisher",
        side_effect=GroundTruthInjectionError("ground-truth publisher: no named <link>"),
    )
    @patch("simsentry.adapters.gazebo.inject_contact_sensors")
    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    @patch("simsentry.adapters.gazebo.resolve_model_path", return_value=Path("/tmp/r.sdf"))
    def test_a_robot_without_the_publisher_still_spawns(
        self,
        _mock_resolve: MagicMock,
        mock_spawn: MagicMock,
        mock_contacts: MagicMock,
        _mock_ground_truth: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_contacts.return_value = Path("/tmp/work/robot_contact.sdf")
        with caplog.at_level("WARNING", logger="simsentry.adapters.gazebo"):
            spawn_from_seed(
                _make_stub_seed(),
                _profile_with_sdf(Path("/tmp/r.sdf")),
                work_dir=Path("/tmp/work"),
                publish_ground_truth=True,
            )
        assert mock_spawn.call_args[0][0].model_sdf_path == Path("/tmp/work/robot_contact.sdf")
        assert any("zone gates will have no track" in r.message for r in caplog.records)


class TestSampleJointRate:
    _ANSWER = (
        "requester: making request: gazebo_msgs.srv.GetJointProperties_Request("
        "joint_name='left_wheel_joint')\n\nresponse:\n"
        "gazebo_msgs.srv.GetJointProperties_Response(type=0, damping=[], position=[1.2], "
        "rate=[{rate}], success={success}, status_message='GetJointProperties: got properties')\n"
    )

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_reads_the_first_axis_rate(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0, stdout=self._ANSWER.format(rate="-3.25", success="True")
        )
        assert sample_joint_rate("left_wheel_joint") == -3.25
        cmd = mock_run.call_args.args[0]
        assert cmd[:4] == ["ros2", "service", "call", "/get_joint_properties"]
        assert cmd[-1] == "{joint_name: 'left_wheel_joint'}"

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_unknown_joint_is_no_reading(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0, stdout=self._ANSWER.format(rate="", success="False")
        )
        assert sample_joint_rate("nope") is None

    @patch(
        "simsentry.adapters.gazebo.subprocess.run",
        side_effect=subprocess.TimeoutExpired("ros2", 10),
    )
    def test_absent_service_is_no_reading(self, _mock_run: MagicMock) -> None:
        assert sample_joint_rate("left_wheel_joint") is None


class TestGazeboDriveState:
    @patch("simsentry.adapters.gazebo.sample_joint_rate", side_effect=[1.5, -4.0])
    def test_drive_response_is_the_fastest_wheel(self, mock_rate: MagicMock) -> None:
        state = GazeboDriveState(["left_wheel_joint", "right_wheel_joint"]).drive_response()
        assert state.wheel_speed_radps == 4.0
        assert state.drive_target_radps is None
        assert [c.args[0] for c in mock_rate.call_args_list] == [
            "left_wheel_joint",
            "right_wheel_joint",
        ]

    @patch("simsentry.adapters.gazebo.sample_joint_rate", return_value=None)
    def test_no_wheel_reading_is_left_out(self, _mock_rate: MagicMock) -> None:
        assert GazeboDriveState(["left_wheel_joint"]).drive_response().wheel_speed_radps is None

    @patch("simsentry.adapters.gazebo.subprocess.run")
    def test_drive_target_is_none_with_no_call(self, mock_run: MagicMock) -> None:
        assert GazeboDriveState(["left_wheel_joint"]).drive_target() is None
        mock_run.assert_not_called()

    @patch("simsentry.adapters.gazebo.sample_model_pose_via_gz_cli", return_value=(1.0, 2.0, 0.5))
    def test_chassis_pose_is_the_robot_entity(self, mock_pose: MagicMock) -> None:
        assert GazeboDriveState([]).chassis_pose() == (1.0, 2.0, 0.5)
        mock_pose.assert_called_once_with("robot_under_test")


class TestAddPropertiesPlugin:
    def test_adds_the_world_plugin_once(self, tmp_path: Path) -> None:
        world = tmp_path / "w.sdf"
        world.write_text(
            "<sdf version='1.7'><world name='default'><gravity>0 0 -9.8</gravity></world></sdf>"
        )

        add_properties_plugin(world)
        add_properties_plugin(world)

        plugins = ET.parse(world).getroot().find("world").findall("plugin")
        assert [(p.get("name"), p.get("filename")) for p in plugins] == [
            ("gazebo_ros_properties", "libgazebo_ros_properties.so")
        ]
        assert ET.parse(world).getroot().find("world/gravity").text == "0 0 -9.8"

    def test_world_without_a_world_element_is_rejected(self, tmp_path: Path) -> None:
        world = tmp_path / "w.sdf"
        world.write_text("<sdf version='1.7'/>")
        with pytest.raises(ValueError, match="no <world> element"):
            add_properties_plugin(world)


_FACTORY_ANSWER = (
    "requester: making request: gazebo_msgs.srv.GetModelList_Request()\n\n"
    "response:\ngazebo_msgs.srv.GetModelList_Response(model_names=[], success=True)\n"
)


def _answered_call() -> MagicMock:
    """Return a factory call that gzserver answered."""
    return MagicMock(returncode=0, **{"communicate.return_value": (_FACTORY_ANSWER, None)})


def _waiting_call() -> MagicMock:
    """Return a factory call that waits for its service until it is killed."""

    def communicate(timeout: float | None = None) -> tuple[str, None]:
        if timeout is not None:
            raise subprocess.TimeoutExpired(cmd="ros2", timeout=timeout)
        return ("", None)

    return MagicMock(**{"communicate.side_effect": communicate})


class TestLaunchGazeboHeadless:
    """Tests for ``launch_gazebo_headless``."""

    @pytest.fixture(autouse=True)
    def _free_master_port(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Skip the real port bind and clock query, so a Gazebo on this host cannot fail these."""
        monkeypatch.setattr("simsentry.adapters.gazebo.check_gazebo_master_port", lambda env: None)
        monkeypatch.setattr("simsentry.adapters.gazebo.check_no_clock_publisher", lambda env: None)

    @pytest.fixture(autouse=True)
    def _factory_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Answer the factory call at once, unless a test gives it another call."""
        self.start_call = MagicMock(return_value=_answered_call())
        monkeypatch.setattr("simsentry.adapters.gazebo._start_factory_call", self.start_call)

    @patch("simsentry.adapters.process_group.shutil.which", return_value="/opt/ros/bin/ros2")
    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.process_group.subprocess.Popen")
    def test_gzserver_keeps_the_run_priority_its_readiness_call_does_not(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        _mock_which: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The call is one ``ros2 service call``, which makes its own node and queries no ros2 daemon."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.setattr("simsentry.adapters.gazebo._start_factory_call", _start_factory_call)
        gzserver = MagicMock(pid=12345, **{"poll.return_value": None})
        mock_popen.side_effect = [gzserver, _answered_call()]
        mock_monotonic.side_effect = [0.0, 1.0]

        lower_run_processes(True)
        try:
            launch_gazebo_headless(world, timeout_s=30)
        finally:
            lower_run_processes(False)

        gzserver_cmd, call_cmd = (call.args[0] for call in mock_popen.call_args_list)
        assert gzserver_cmd[0] == "gzserver"
        assert call_cmd[:2] == ["nice", "-n"]
        assert call_cmd[3:] == [
            "ros2",
            "service",
            "call",
            "/get_model_list",
            "gazebo_msgs/srv/GetModelList",
        ]
        call_kwargs = mock_popen.call_args_list[1].kwargs
        assert "start_new_session" not in call_kwargs
        assert call_kwargs["stderr"] is subprocess.STDOUT
        assert call_kwargs["env"]["PYTHONUNBUFFERED"] == "1"

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_command_and_env(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.delenv("DISPLAY", raising=False)  # single-run default

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        proc_mock.pid = 12345
        mock_popen.return_value = proc_mock

        # The factory plugin answers the first call.
        mock_monotonic.side_effect = [0.0, 1.0]  # start, first check

        result = launch_gazebo_headless(world, timeout_s=30)

        assert result is proc_mock
        popen_args = mock_popen.call_args
        cmd = popen_args[0][0]
        assert cmd[0] == "gzserver"
        # gzserver's own errors reach its log only with --verbose.
        assert cmd[1] == "--verbose"
        # The world starts paused, so its physics thread can be found by its sleep.
        assert cmd[2] == "-u"
        assert str(world) in cmd
        assert "-s" in cmd
        assert "libgazebo_ros_init.so" in cmd
        assert "libgazebo_ros_factory.so" in cmd
        assert popen_args[1]["env"]["DISPLAY"] == ":99"
        # Detached into its own session so teardown can killpg it alone.
        assert popen_args[1]["start_new_session"] is True
        # gzserver's output is captured beside the world, never left in an
        # unread PIPE; the parent's handle is released once launched.
        assert popen_args[1]["stderr"] is subprocess.STDOUT
        assert popen_args[1]["stdout"].closed
        assert (tmp_path / "gzserver.log").is_file()

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_inherits_worker_display(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """gzserver inherits a worker's private DISPLAY rather than :99."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.setenv("DISPLAY", ":103")  # a worker's private display

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        mock_popen.return_value = proc_mock
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        assert mock_popen.call_args[1]["env"]["DISPLAY"] == ":103"

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_bounds_the_software_rasterizer(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Mesa's llvmpipe inside gzserver gets a fixed thread count, not one per CPU."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.delenv(RASTERIZER_THREADS_ENV, raising=False)
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        env = mock_popen.call_args[1]["env"]
        assert env["LP_NUM_THREADS"] == str(GZSERVER_RASTERIZER_THREADS)

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_keeps_the_callers_rasterizer_threads(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A value the caller set wins, for a robot whose lidar renders on the GPU path."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.setenv(RASTERIZER_THREADS_ENV, "8")
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        with caplog.at_level(logging.INFO, logger="simsentry.adapters.gazebo"):
            launch_gazebo_headless(world, timeout_s=30)

        assert mock_popen.call_args[1]["env"]["LP_NUM_THREADS"] == "8"
        assert "gzserver keeps LP_NUM_THREADS=8 from the environment" in caplog.text

    @pytest.mark.parametrize(
        "value",
        [None, "", "http://models.gazebosim.org", "http://models.example.internal/"],
    )
    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_turns_the_online_model_database_off(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        value: str | None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """gzserver gets an empty URI whatever the environment names, a database of the caller's own included."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        if value is None:
            monkeypatch.delenv(MODEL_DATABASE_ENV, raising=False)
        else:
            monkeypatch.setenv(MODEL_DATABASE_ENV, value)
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        assert mock_popen.call_args[1]["env"][MODEL_DATABASE_ENV] == ""

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_gives_gzserver_an_empty_fuel_folder_beside_the_world(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A file an earlier Gazebo start downloaded is gone, whatever folder the environment names."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        left = tmp_path / GZSERVER_FUEL_FOLDER_NAME / "fuel.example.com" / "model.sdf"
        left.parent.mkdir(parents=True)
        left.write_text("<sdf/>")
        monkeypatch.setenv(FUEL_FOLDER_ENV, str(tmp_path / "shared"))
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        folder = Path(mock_popen.call_args[1]["env"][FUEL_FOLDER_ENV])
        assert folder == tmp_path / GZSERVER_FUEL_FOLDER_NAME
        assert folder.is_dir() and not any(folder.iterdir())

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_gzserver_alone_launches_the_larger_segment(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """gzserver's env names its own profile copy, and this process keeps the run's."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.setenv(DDS_PROFILE_ENV, str(dds_profile_path()))
        monkeypatch.delenv(LOCALHOST_ONLY_ENV, raising=False)
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        copy = Path(mock_popen.call_args[1]["env"][DDS_PROFILE_ENV])
        assert copy.name == "gzserver_fastdds_profile.xml"
        assert b"<listenSocketBufferSize>2621440</listenSocketBufferSize>" in copy.read_bytes()
        assert os.environ[DDS_PROFILE_ENV] == str(dds_profile_path())

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_localhost_only_leaves_only_gzserver_env(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """gzserver starts with the localhost transports in its copy, and the checks before it keep the variable."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.delenv(DDS_PROFILE_ENV, raising=False)
        monkeypatch.setenv(LOCALHOST_ONLY_ENV, "1")
        clock_check_envs: list[dict[str, str]] = []
        monkeypatch.setattr(
            "simsentry.adapters.gazebo.check_no_clock_publisher",
            lambda env: clock_check_envs.append(dict(env)),
        )
        mock_popen.return_value = MagicMock(poll=MagicMock(return_value=None))
        mock_monotonic.side_effect = [0.0, 1.0]

        launch_gazebo_headless(world, timeout_s=30)

        env = mock_popen.call_args[1]["env"]
        assert LOCALHOST_ONLY_ENV not in env
        assert b"<address>127.0.0.1</address>" in Path(env[DDS_PROFILE_ENV]).read_bytes()
        assert os.environ[LOCALHOST_ONLY_ENV] == "1"
        assert clock_check_envs[0][LOCALHOST_ONLY_ENV] == "1"
        assert DDS_PROFILE_ENV not in clock_check_envs[0]

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    @patch("simsentry.adapters.gazebo.kill_gazebo")
    def test_timeout_raises_runtime_error(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        mock_popen.return_value = proc_mock

        # The call is never answered; monotonic ticks past deadline.
        call = _waiting_call()
        self.start_call.return_value = call
        mock_monotonic.side_effect = [0.0, 5.0, 6.0, 35.0]

        with pytest.raises(RuntimeError, match="did not expose /spawn_entity"):
            launch_gazebo_headless(world, timeout_s=30)

        mock_kill.assert_called_once_with(proc_mock)
        self.start_call.assert_called_once_with()
        call.send_signal.assert_called_once_with(signal.SIGINT)
        call.kill.assert_called_once_with()

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_a_call_that_exits_unanswered_is_started_again(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        mock_popen.return_value = proc_mock
        failed = MagicMock(returncode=1, **{"communicate.return_value": ("", None)})
        self.start_call.side_effect = [failed, _answered_call()]
        mock_monotonic.side_effect = [0.0, 1.0, 3.0]

        assert launch_gazebo_headless(world, timeout_s=30) is proc_mock

        assert self.start_call.call_count == 2
        mock_sleep.assert_called_once_with(1.0)

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_a_request_without_a_reply_is_asked_again(
        self,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The call itself waits for its reply without limit, so a lost reply would block the launch."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        mock_popen.return_value = proc_mock
        sent = b"waiting for service to become available...\nrequester: making request: X()\n"

        def communicate(timeout: float | None = None) -> tuple[str, None]:
            if timeout == 0.5:
                raise subprocess.TimeoutExpired(cmd="ros2", timeout=timeout, output=sent)
            return ("", None)

        unanswered = MagicMock(**{"communicate.side_effect": communicate})
        self.start_call.side_effect = [unanswered, _answered_call()]
        # start, poll, request seen at 1.5, reply still due, poll, 10.5 s without a reply, poll.
        mock_monotonic.side_effect = [0.0, 1.0, 1.5, 1.6, 5.0, 12.0, 12.5]

        with caplog.at_level(logging.WARNING, logger="simsentry.adapters.gazebo"):
            assert launch_gazebo_headless(world, timeout_s=60) is proc_mock

        unanswered.send_signal.assert_called_once_with(signal.SIGINT)
        unanswered.kill.assert_not_called()
        assert self.start_call.call_count == 2
        assert "did not answer within 10 s, retrying" in caplog.text

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    @patch("simsentry.adapters.gazebo.kill_gazebo")
    def test_a_call_that_failed_is_named_when_the_wait_ends(
        self,
        _mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        proc_mock = MagicMock()
        proc_mock.poll.return_value = None
        mock_popen.return_value = proc_mock
        output = "Traceback (most recent call last):\n  ...\nRuntimeError: no rmw\n"
        failed = MagicMock(returncode=1, **{"communicate.return_value": (output, None)})
        self.start_call.side_effect = [failed, _waiting_call()]
        mock_monotonic.side_effect = [0.0, 1.0, 3.0, 31.0]

        with pytest.raises(RuntimeError) as excinfo:
            launch_gazebo_headless(world, timeout_s=30)

        assert str(excinfo.value).startswith(
            "Gazebo did not expose /spawn_entity within 30s. The last ros2 service call that "
            'requested it exited with code 1 after printing "RuntimeError: no rmw".\nLog tail:'
        )

    def test_missing_world_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="World SDF not found"):
            launch_gazebo_headless(tmp_path / "nope.sdf")

    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_premature_exit_raises_with_log_tail(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A gzserver that dies before readiness fails with its log tail."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        proc_mock.poll.return_value = 1  # already dead
        proc_mock.returncode = 1

        def _die_with_output(*_args, **kwargs):
            kwargs["stdout"].write("[Err] [Plugin.hh:180] Failed to load plugin\n")
            return proc_mock

        mock_popen.side_effect = _die_with_output

        with pytest.raises(RuntimeError, match="exited prematurely") as excinfo:
            launch_gazebo_headless(world, timeout_s=10)

        assert "Failed to load plugin" in str(excinfo.value)

    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_premature_exit_releases_the_leader(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A gzserver that died leaves the registry, so no later sweep reaps its group."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        proc_mock = MagicMock()
        proc_mock.poll.return_value = 255
        proc_mock.returncode = 255
        proc_mock.pid = 4242
        mock_popen.return_value = proc_mock
        set_session_registry(session_registry_path(tmp_path))
        try:
            with patch("simsentry.adapters.process_group._proc_starttime", return_value="7"):
                with pytest.raises(RuntimeError, match="exited prematurely"):
                    launch_gazebo_headless(world, timeout_s=10)
            assert session_registry_path(tmp_path).read_text() == ""
        finally:
            set_session_registry(None)

    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_a_clock_publisher_on_the_domain_refuses_before_gzserver_starts(
        self, mock_popen: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        monkeypatch.setenv("ROS_DOMAIN_ID", "5")
        seen_env: list[dict] = []

        def _refuse(env):
            seen_env.append(env)
            raise ClockPublisherPresentError("Another process already publishes a clock")

        monkeypatch.setattr("simsentry.adapters.gazebo.check_no_clock_publisher", _refuse)
        with pytest.raises(ClockPublisherPresentError):
            launch_gazebo_headless(world, timeout_s=30)
        mock_popen.assert_not_called()
        assert seen_env[0]["ROS_DOMAIN_ID"] == "5"

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    @patch("simsentry.adapters.gazebo.kill_gazebo")
    def test_readiness_timeout_raises_with_log_tail(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """A gzserver whose factory plugin never answers fails with its log tail."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None

        def _launch_with_output(*_args, **kwargs):
            kwargs["stdout"].write("[Msg] Waiting for master.\n")
            return proc_mock

        mock_popen.side_effect = _launch_with_output
        self.start_call.return_value = _waiting_call()
        # start, two polls of the call, then past the deadline.
        mock_monotonic.side_effect = [0.0, 1.0, 1.0, 10.1]

        with pytest.raises(RuntimeError, match="did not expose /spawn_entity") as excinfo:
            launch_gazebo_headless(world, timeout_s=10)

        mock_kill.assert_called_once_with(proc_mock)
        assert "Waiting for master" in str(excinfo.value)

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    @patch("simsentry.adapters.gazebo.kill_gazebo")
    def test_service_from_another_gzserver_does_not_hide_an_exit(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """An answer from a leaked gzserver is not readiness when this gzserver exited."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        # Running at the loop top, exited once the call is answered.
        proc_mock.poll.side_effect = [None, 255, 255, 255]
        proc_mock.returncode = 255
        mock_popen.return_value = proc_mock
        mock_monotonic.side_effect = [0.0, 1.0]

        with pytest.raises(RuntimeError, match="exited prematurely with code 255"):
            launch_gazebo_headless(world, timeout_s=30)

        mock_kill.assert_not_called()

    @patch("simsentry.adapters.gazebo.time.sleep")
    @patch("simsentry.adapters.gazebo.time.monotonic")
    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    @patch("simsentry.adapters.gazebo.kill_gazebo")
    def test_keyboard_interrupt_kills_subprocess(
        self,
        mock_kill: MagicMock,
        mock_popen: MagicMock,
        mock_monotonic: MagicMock,
        _mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        """KeyboardInterrupt during the readiness wait kills gzserver and interrupts the call."""
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")

        proc_mock = MagicMock()
        proc_mock.poll.return_value = None  # still running
        proc_mock.pid = 12345
        mock_popen.return_value = proc_mock

        # The wait for the call raises KeyboardInterrupt (simulating Ctrl+C).
        call = MagicMock(**{"communicate.side_effect": [KeyboardInterrupt(), ("", None)]})
        self.start_call.return_value = call
        mock_monotonic.side_effect = [0.0, 1.0]

        with pytest.raises(KeyboardInterrupt):
            launch_gazebo_headless(world, timeout_s=30)

        mock_kill.assert_called_once_with(proc_mock)
        call.send_signal.assert_called_once_with(signal.SIGINT)
        call.kill.assert_not_called()


_PICKED = PhysicsThreadPriority(
    outcome="picked",
    thread_id=145,
    paused_sleeps_per_s=994.0,
    next_sleeps_per_s=88.0,
    paused_cpu_share=0.028,
)
_MEASURED = _PICKED.model_copy(update={"running_cpu_share": 0.25})


class TestStartPausedWorld:
    """``start_paused_world`` picks the physics thread while paused, then unpauses the world."""

    @pytest.fixture
    def steps(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        steps = MagicMock()
        steps.pick.return_value = _PICKED
        steps.measure.return_value = _MEASURED
        steps.run.return_value = MagicMock(
            returncode=0, stdout="response:\nstd_srvs.srv.Empty_Response()\n", stderr=""
        )
        monkeypatch.setattr("simsentry.adapters.gazebo.pick_physics_thread", steps.pick)
        monkeypatch.setattr("simsentry.adapters.gazebo.measure_running_share", steps.measure)
        monkeypatch.setattr("simsentry.adapters.gazebo.subprocess.run", steps.run)
        return steps

    @staticmethod
    def _gzserver(tmp_path: Path) -> tuple[MagicMock, Path]:
        log = tmp_path / "gzserver.log"
        log.write_text("[Msg] Loading world file\n")
        return MagicMock(pid=64, returncode=None, **{"poll.return_value": None}), log

    def test_the_thread_is_picked_before_the_world_runs_and_measured_after(
        self, steps: MagicMock, tmp_path: Path
    ) -> None:
        proc, log = self._gzserver(tmp_path)

        record = start_paused_world(proc, log)

        assert record == _MEASURED
        assert [call[0] for call in steps.mock_calls] == ["pick", "run", "measure"]
        steps.pick.assert_called_once_with(64, 1000)
        steps.measure.assert_called_once_with(64, _PICKED)
        assert steps.run.call_args[0][0] == [
            "ros2",
            "service",
            "call",
            "/unpause_physics",
            "std_srvs/srv/Empty",
        ]
        assert steps.run.call_args.kwargs["timeout"] == 10.0

    @patch("simsentry.adapters.process_group.shutil.which", return_value="/opt/ros/bin/ros2")
    def test_the_unpause_call_runs_below_the_world(
        self, _mock_which: MagicMock, steps: MagicMock, tmp_path: Path
    ) -> None:
        proc, log = self._gzserver(tmp_path)

        lower_run_processes(True)
        try:
            start_paused_world(proc, log)
        finally:
            lower_run_processes(False)

        assert steps.run.call_args[0][0][:4] == ["nice", "-n", "10", "ros2"]

    def test_a_call_with_no_answer_is_sent_again(self, steps: MagicMock, tmp_path: Path) -> None:
        proc, log = self._gzserver(tmp_path)
        steps.run.side_effect = [
            subprocess.TimeoutExpired(cmd="ros2", timeout=10.0),
            MagicMock(returncode=1, stdout="", stderr="rcl error"),
            MagicMock(returncode=0, stdout="response:\n", stderr=""),
        ]

        assert start_paused_world(proc, log) == _MEASURED
        assert steps.run.call_count == 3

    def test_a_world_that_stays_paused_ends_the_launch(
        self, steps: MagicMock, tmp_path: Path
    ) -> None:
        proc, log = self._gzserver(tmp_path)
        steps.run.return_value = MagicMock(returncode=1, stdout="", stderr="rcl  error\n")

        with pytest.raises(RuntimeError) as excinfo:
            start_paused_world(proc, log)

        message = str(excinfo.value)
        assert "did not answer /unpause_physics in 3 calls" in message
        assert "Last call: rcl error." in message
        assert "Loading world file" in message
        assert steps.run.call_count == 3
        steps.measure.assert_not_called()

    def test_three_calls_with_no_answer_name_the_wait(
        self, steps: MagicMock, tmp_path: Path
    ) -> None:
        proc, log = self._gzserver(tmp_path)
        steps.run.side_effect = subprocess.TimeoutExpired(cmd="ros2", timeout=10.0)

        with pytest.raises(RuntimeError, match="Last call: no answer within 10s"):
            start_paused_world(proc, log)

    def test_a_gzserver_that_exited_is_named_not_called(
        self, steps: MagicMock, tmp_path: Path
    ) -> None:
        proc, log = self._gzserver(tmp_path)
        proc.poll.return_value = 1
        proc.returncode = 1

        with pytest.raises(RuntimeError, match="gzserver exited prematurely with code 1"):
            start_paused_world(proc, log)

        steps.run.assert_not_called()

    def test_a_world_with_no_pick_still_runs_and_says_so(
        self, steps: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc, log = self._gzserver(tmp_path)
        no_thread = PhysicsThreadPriority(
            outcome="no_thread", paused_sleeps_per_s=88.0, next_sleeps_per_s=12.0
        )
        steps.pick.return_value = no_thread
        steps.measure.return_value = no_thread

        with caplog.at_level("WARNING", logger="simsentry.adapters.gazebo"):
            record = start_paused_world(proc, log)

        assert record == no_thread
        steps.run.assert_called_once()
        assert "physics thread was not found (the thread that sleeps most" in caplog.text
        assert "slept 88.0 times a second while paused, the second most 12.0" in caplog.text

    def test_a_pick_logs_no_warning(
        self, steps: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc, log = self._gzserver(tmp_path)

        with caplog.at_level("WARNING", logger="simsentry.adapters.gazebo"):
            start_paused_world(proc, log)

        assert caplog.text == ""


class TestGazeboMasterPort:
    """``gazebo_master_port`` reads the port the way gzserver parses ``GAZEBO_MASTER_URI``."""

    def test_unset_uses_gazebo_default(self) -> None:
        assert gazebo_master_port({}) == GAZEBO_DEFAULT_MASTER_PORT == 11345

    def test_empty_uses_gazebo_default(self) -> None:
        assert gazebo_master_port({"GAZEBO_MASTER_URI": ""}) == 11345

    def test_uri_port(self) -> None:
        assert gazebo_master_port({"GAZEBO_MASTER_URI": "http://localhost:11348"}) == 11348

    def test_uri_without_port_uses_default(self) -> None:
        assert gazebo_master_port({"GAZEBO_MASTER_URI": "http://localhost"}) == 11345

    def test_non_numeric_port_is_unknown(self) -> None:
        assert gazebo_master_port({"GAZEBO_MASTER_URI": "http://localhost:abc"}) is None


class TestCheckGazeboMasterPort:
    """``check_gazebo_master_port`` refuses a master port another process listens on."""

    def test_listener_on_master_port_raises(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("", 0))
            holder.listen()
            port = holder.getsockname()[1]
            with pytest.raises(GazeboMasterPortInUseError, match=f"master port {port}") as excinfo:
                check_gazebo_master_port({"GAZEBO_MASTER_URI": f"http://localhost:{port}"})
        assert "already in use" in str(excinfo.value)
        assert "left running by an earlier run" in str(excinfo.value)

    def test_free_port_passes(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as unused:
            unused.bind(("", 0))
            port = unused.getsockname()[1]
        check_gazebo_master_port({"GAZEBO_MASTER_URI": f"http://localhost:{port}"})

    def test_unknown_port_is_not_checked(self) -> None:
        check_gazebo_master_port({"GAZEBO_MASTER_URI": "http://localhost:abc"})

    @patch("simsentry.adapters.gazebo.subprocess.Popen")
    def test_launch_refuses_before_starting_gzserver(
        self, mock_popen: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world = tmp_path / "test.sdf"
        world.write_text("<sdf/>")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("", 0))
            holder.listen()
            monkeypatch.setenv("GAZEBO_MASTER_URI", f"http://localhost:{holder.getsockname()[1]}")
            with pytest.raises(GazeboMasterPortInUseError):
                launch_gazebo_headless(world, timeout_s=30)
        mock_popen.assert_not_called()


class TestLaunchGzclient:
    """``launch_gzclient`` attaches the GUI viewer to the running gzserver."""

    @patch("simsentry.adapters.gazebo.popen_session_leader")
    def test_launches_session_leader_with_inherited_env(
        self, mock_popen: MagicMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setenv("GAZEBO_MASTER_URI", "http://localhost:11346")

        proc = launch_gzclient(tmp_path / "w.sdf")

        assert proc is mock_popen.return_value
        args, kwargs = mock_popen.call_args
        assert args[0] == ["gzclient"]
        assert kwargs["env"]["DISPLAY"] == ":0"
        assert kwargs["env"]["GAZEBO_MASTER_URI"] == "http://localhost:11346"
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL

    @pytest.mark.parametrize(
        "value", [None, "http://models.gazebosim.org", "http://models.example.internal/"]
    )
    @patch("simsentry.adapters.gazebo.popen_session_leader")
    def test_the_online_model_database_is_turned_off(
        self,
        mock_popen: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        value: str | None,
    ) -> None:
        """The viewer gets the server's rule, so neither downloads a model."""
        if value is None:
            monkeypatch.delenv(MODEL_DATABASE_ENV, raising=False)
        else:
            monkeypatch.setenv(MODEL_DATABASE_ENV, value)

        launch_gzclient(tmp_path / "w.sdf")

        assert mock_popen.call_args[1]["env"][MODEL_DATABASE_ENV] == ""

    @patch("simsentry.adapters.gazebo.popen_session_leader")
    def test_the_viewer_gets_an_empty_fuel_folder_of_its_own(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        left = tmp_path / GZCLIENT_FUEL_FOLDER_NAME / "model.sdf"
        left.parent.mkdir()
        left.write_text("<sdf/>")

        launch_gzclient(tmp_path / "w.sdf")

        folder = Path(mock_popen.call_args[1]["env"][FUEL_FOLDER_ENV])
        assert folder == tmp_path / GZCLIENT_FUEL_FOLDER_NAME
        assert folder.is_dir() and not any(folder.iterdir())

    @patch(
        "simsentry.adapters.gazebo.popen_session_leader",
        side_effect=FileNotFoundError,
    )
    def test_missing_binary_raises_install_hint(
        self, _mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        with pytest.raises(RuntimeError, match="gzclient binary not found"):
            launch_gzclient(tmp_path / "w.sdf")


class TestRemoveFuelFolders:
    def test_removes_both_folders_and_what_they_hold(self, tmp_path: Path) -> None:
        for name in (GZSERVER_FUEL_FOLDER_NAME, GZCLIENT_FUEL_FOLDER_NAME):
            (tmp_path / name / "fuel.example.com").mkdir(parents=True)

        remove_fuel_folders(tmp_path / "w.sdf")
        remove_fuel_folders(tmp_path / "w.sdf")

        assert list(tmp_path.iterdir()) == []


_GREEN, _RED, _PLAIN = "\x1b[1;32m", "\x1b[1;31m", "\x1b[0m"
_DOWNLOADED_LOG = (
    f"{_GREEN}[Msg] {_PLAIN}{_GREEN}Downloaded model URL: {_PLAIN}{_GREEN}\n"
    f"{_PLAIN}{_GREEN}          {_PLAIN}{_GREEN}https://fuel.example.com/1.0/a/models/part"
    f"{_PLAIN}{_GREEN}\n{_PLAIN}{_GREEN}      to: {_PLAIN}{_GREEN}\n"
    f"{_PLAIN}{_GREEN}          {_PLAIN}{_GREEN}/work/gzserver_fuel/fuel.example.com/a/models/part/1"
    f"{_PLAIN}{_GREEN}\n{_PLAIN}"
)
_FAILED_URL = "http://fuel.example.com/1.0/a/models/part/1/files/meshes/body.stl"
_FAILED_LOG = "".join(
    f"{_PLAIN}{_RED}[Err] [FuelModelDatabase.cc:{line}] {_PLAIN}{_RED}Unable to download model["
    f"{_PLAIN}{_RED}{_FAILED_URL}{_PLAIN}{_RED}]\n"
    for line in (258, 320)
)


class TestModelDownloads:
    """The two lines Gazebo's Fuel client writes are found with gzserver's color codes in them."""

    def test_a_download_and_a_failed_download_are_each_named_once(self, tmp_path: Path) -> None:
        log = tmp_path / "gzserver.log"
        log.write_text(
            "[Msg] Loading world file\n" + _DOWNLOADED_LOG + _FAILED_LOG, encoding="utf-8"
        )
        assert model_downloads(log) == ["https://fuel.example.com/1.0/a/models/part", _FAILED_URL]

    def test_a_mesh_gazebo_did_not_find_is_no_download(self, tmp_path: Path) -> None:
        log = tmp_path / "gzserver.log"
        log.write_text(
            f"{_RED}[Err] [MeshShape.cc:64] {_PLAIN}{_RED}Failed to find mesh file ["
            f"{_PLAIN}{_RED}meshes/body.stl{_PLAIN}{_RED}]\n",
            encoding="utf-8",
        )
        assert model_downloads(log) == []

    def test_a_missing_log_names_none(self, tmp_path: Path) -> None:
        assert model_downloads(tmp_path / "gzserver.log") == []


class TestKillGazebo:
    """``kill_gazebo`` tears down gzserver's process group, not a name sweep."""

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_sends_sigint_to_the_group(self, mock_killpg: MagicMock) -> None:
        proc = MagicMock()
        proc.pid = 999
        proc.wait.return_value = None  # exits cleanly after SIGINT

        kill_gazebo(proc)

        mock_killpg.assert_called_once_with(999, signal.SIGINT)
        proc.wait.assert_called_once()

    @patch("simsentry.adapters.process_group.os.killpg")
    def test_escalates_from_sigint_straight_to_sigkill(self, mock_killpg: MagicMock) -> None:
        """gzserver's plugins swallow SIGTERM, so there is no SIGTERM step to wait out."""
        proc = MagicMock()
        proc.pid = 999
        proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="gzserver", timeout=5),
            None,  # succeeds after SIGKILL
        ]

        kill_gazebo(proc)

        assert [c.args for c in mock_killpg.call_args_list] == [
            (999, signal.SIGINT),
            (999, signal.SIGKILL),
        ]
        assert [c.kwargs["timeout"] for c in proc.wait.call_args_list] == [5.0, 5.0]

    @patch("simsentry.adapters.gazebo.subprocess.run")
    @patch("simsentry.adapters.process_group.os.killpg")
    def test_scoped_to_own_group_no_name_based_pkill(
        self, mock_killpg: MagicMock, mock_run: MagicMock
    ) -> None:
        # Teardown targets this gzserver's pid (== its group), so a
        # concurrent worker's gzserver survives; never a `pkill gzserver`.
        proc = MagicMock()
        proc.pid = 999
        proc.wait.return_value = None

        kill_gazebo(proc)

        mock_run.assert_not_called()
        assert mock_killpg.call_args[0][0] == 999


def _make_stub_seed(
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
) -> MagicMock:
    """Build a lightweight mock matching the ``ScenarioSeed`` interface.

    Only the fields accessed by the Gazebo adapter are populated.
    """
    seed = MagicMock()
    seed.id = "wh_nav_bas_001"
    seed.actors_robot.start.x = x
    seed.actors_robot.start.y = y
    seed.actors_robot.start.yaw = yaw
    return seed


_AXLE_ROOTED_SDF = """<sdf version="1.7"><model name="axle_bot">
<link name="base_link">
  <collision name="base">
    <pose>0 0 0.1 0 0 0</pose>
    <geometry><box><size>0.4 0.3 0.12</size></box></geometry>
  </collision>
</link>
<link name="wheel_left">
  <pose>0.1 0.18 0 -1.5707963267948966 0 0</pose>
  <collision name="w">
    <geometry><cylinder><radius>0.15</radius><length>0.05</length></cylinder></geometry>
  </collision>
</link>
<link name="caster">
  <pose>-0.15 0 -0.1 0 0 0</pose>
  <collision name="c">
    <geometry><sphere><radius>0.05</radius></sphere></geometry>
  </collision>
</link>
</model></sdf>"""

_GROUND_ROOTED_SDF = """<sdf version="1.7"><model name="ground_bot">
<link name="base">
  <pose>0 0 0.01 0 0 0</pose>
  <collision name="b">
    <pose>0 0 0.05 0 0 0</pose>
    <geometry><box><size>0.2 0.2 0.1</size></box></geometry>
  </collision>
</link>
<link name="wheel">
  <pose>0 0.1 0.033 -1.5707963267948966 0 0</pose>
  <collision name="w">
    <geometry><cylinder><radius>0.033</radius><length>0.018</length></cylinder></geometry>
  </collision>
</link>
</model></sdf>"""

_MESH_ONLY_SDF = """<sdf version="1.7"><model name="mesh_bot">
<link name="l">
  <collision name="c">
    <geometry><mesh><uri>model://mesh_bot/meshes/body.dae</uri></mesh></geometry>
  </collision>
</link>
</model></sdf>"""


_MESH_WHEELS_SDF = """<sdf version="1.7"><model name="mesh_wheel_bot">
<link name="wheel_left">
  <pose>0.1 0.18 0 -1.5707963267948966 0 0</pose>
  <collision name="w">
    <geometry><mesh><uri>WHEEL_URI</uri></mesh></geometry>
  </collision>
</link>
<link name="wheel_right">
  <pose>0.1 -0.18 0 -1.5707963267948966 0 0</pose>
  <collision name="w">
    <geometry><mesh><uri>WHEEL_URI</uri></mesh></geometry>
  </collision>
</link>
<link name="lidar">
  <pose>0 0 0.2 0 0 0</pose>
  <collision name="c">
    <geometry><cylinder><radius>0.04</radius><length>0.02</length></cylinder></geometry>
  </collision>
</link>
</model></sdf>"""

# A skid box reaching 0.06 m below the origin above mesh wheels reaching 0.1 m below it.
_SKID_OVER_MESH_WHEELS_SDF = _MESH_WHEELS_SDF.replace(
    '<link name="lidar">',
    '<link name="skid"><collision name="s"><pose>0 0 -0.05 0 0 0</pose>'
    "<geometry><box><size>0.1 0.1 0.02</size></box></geometry></collision></link>"
    '<link name="lidar">',
)


def _mesh_wheels_sdf(tmp_path: Path, write_box_stl, template: str = _MESH_WHEELS_SDF) -> Path:
    """Write the mesh-wheel SDF with 0.1 m radius wheels as boxes in an STL file."""
    wheel = write_box_stl(tmp_path / "meshes" / "wheel.stl", (0.2, 0.2, 0.04))
    sdf = tmp_path / "robot.sdf"
    sdf.write_text(template.replace("WHEEL_URI", f"file://{wheel}"), encoding="utf-8")
    return sdf


_RELATIVE_MESH_SDF = """<sdf version="1.7"><model name="m">
<link name="base_link">
  <collision name="c"><geometry><mesh><uri>meshes/body.stl</uri></mesh></geometry></collision>
  <visual name="v"><geometry><mesh><uri>meshes/body.stl</uri></mesh></geometry></visual>
</link>
<link name="wheel">
  <collision name="c"><geometry><mesh><uri>package://robot/meshes/wheel.stl</uri></mesh></geometry></collision>
  <visual name="v"><geometry><mesh><uri>model://robot/meshes/wheel.dae</uri></mesh></geometry></visual>
</link>
</model></sdf>"""


class TestRewriteMeshUris:
    """The spawn copy names each mesh the way Gazebo finds the file SimSentry reads."""

    def test_relative_and_package_meshes_are_rewritten(self, tmp_path: Path, write_box_stl) -> None:
        body = write_box_stl(tmp_path / "urdf_dir" / "meshes" / "body.stl", (0.2, 0.2, 0.2))
        sdf = tmp_path / "robot.sdf"
        sdf.write_text(_RELATIVE_MESH_SDF, encoding="utf-8")

        copy = rewrite_mesh_uris(sdf, tmp_path / "work", [tmp_path, tmp_path / "urdf_dir"])

        assert copy == tmp_path / "work" / "robot_meshes.sdf"
        text = copy.read_text(encoding="utf-8")
        assert not text.startswith("<?xml")
        uris = [uri.text for uri in ET.fromstring(text).iter("uri")]
        assert uris == [
            str(body),
            str(body),
            "model://robot/meshes/wheel.stl",
            "model://robot/meshes/wheel.dae",
        ]

    def test_an_sdf_gazebo_already_resolves_is_used_as_it_is(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        body = write_box_stl(tmp_path / "body.stl", (0.2, 0.2, 0.2))
        sdf = tmp_path / "robot.sdf"
        sdf.write_text(
            _MESH_ONLY_SDF.replace("model://mesh_bot/meshes/body.dae", f"file://{body}"),
            encoding="utf-8",
        )
        assert rewrite_mesh_uris(sdf, tmp_path / "work", [tmp_path]) == sdf
        assert not (tmp_path / "work").exists()

    def test_an_escaped_file_mesh_becomes_the_decoded_path(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        body = write_box_stl(tmp_path / "my parts" / "body.stl", (0.2, 0.2, 0.2))
        sdf = tmp_path / "robot.sdf"
        sdf.write_text(
            _MESH_ONLY_SDF.replace(
                "model://mesh_bot/meshes/body.dae", f"file://{tmp_path}/my%20parts/body.stl"
            ),
            encoding="utf-8",
        )
        copy = rewrite_mesh_uris(sdf, tmp_path / "work", [tmp_path])
        assert [uri.text for uri in ET.parse(copy).getroot().iter("uri")] == [str(body.resolve())]

    def test_a_relative_mesh_found_nowhere_stays_relative(self, tmp_path: Path) -> None:
        sdf = tmp_path / "robot.sdf"
        sdf.write_text(_RELATIVE_MESH_SDF, encoding="utf-8")
        copy = rewrite_mesh_uris(sdf, tmp_path / "work", [tmp_path])
        uris = [uri.text for uri in ET.parse(copy).getroot().iter("uri")]
        assert uris[:2] == ["meshes/body.stl", "meshes/body.stl"]

    def test_an_unparsable_sdf_is_left_to_the_next_step(self, tmp_path: Path) -> None:
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf", encoding="utf-8")
        assert rewrite_mesh_uris(sdf, tmp_path / "work", [tmp_path]) == sdf


class TestCollisionExtents:
    """Collision-extent derivation from SDF geometry, and the meshes it cannot read."""

    def _write(self, tmp_path: Path, content: str) -> Path:
        sdf = tmp_path / "robot.sdf"
        sdf.write_text(content, encoding="utf-8")
        return sdf

    def test_axle_rooted_robot_extent_is_wheel_bottom(self, tmp_path: Path) -> None:
        """A rotated wheel cylinder centered on the model origin reaches its
        full radius below it; it is deeper than base box and caster sphere."""
        extent = collision_extents(self._write(tmp_path, _AXLE_ROOTED_SDF)).lowest_m
        assert extent == pytest.approx(-0.15)

    def test_root_model_sdf_resolves_like_wrapped_form(self, tmp_path: Path) -> None:
        """An SDF whose root element is <model> (no <sdf> wrapper) derives
        the same extent: the shape contact-sensor injection accepts."""
        root_model = _AXLE_ROOTED_SDF.removeprefix('<sdf version="1.7">').removesuffix("</sdf>")
        extent = collision_extents(self._write(tmp_path, root_model)).lowest_m
        assert extent == pytest.approx(-0.15)

    def test_ground_rooted_robot_extent_is_zero(self, tmp_path: Path) -> None:
        extent = collision_extents(self._write(tmp_path, _GROUND_ROOTED_SDF)).lowest_m
        assert extent == pytest.approx(0.0)

    def test_mesh_wheels_are_measured_from_their_vertices(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        extents = collision_extents(_mesh_wheels_sdf(tmp_path, write_box_stl))
        assert extents.lowest_m == pytest.approx(-0.1)
        assert extents.unreadable_meshes == []

    def test_a_low_primitive_does_not_hide_lower_mesh_wheels(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        sdf = _mesh_wheels_sdf(tmp_path, write_box_stl, _SKID_OVER_MESH_WHEELS_SDF)
        assert collision_extents(sdf).lowest_m == pytest.approx(-0.1)

    def test_mesh_scale_is_applied(self, tmp_path: Path, write_box_stl) -> None:
        body = write_box_stl(tmp_path / "body.stl", (400.0, 300.0, 300.0))
        sdf = self._write(
            tmp_path,
            f"""<sdf version="1.7"><model name="m"><link name="l"><collision name="c">
            <geometry><mesh><uri>file://{body}</uri><scale>0.001 0.001 0.001</scale></mesh>
            </geometry></collision></link></model></sdf>""",
        )
        assert collision_extents(sdf).lowest_m == pytest.approx(-0.15)

    def test_a_relative_mesh_is_looked_up_in_each_folder(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        write_box_stl(tmp_path / "robot" / "meshes" / "body.stl", (0.2, 0.2, 0.2))
        sdf = self._write(
            tmp_path,
            """<sdf version="1.7"><model name="m"><link name="l"><collision name="c">
            <geometry><mesh><uri>meshes/body.stl</uri></mesh></geometry>
            </collision></link></model></sdf>""",
        )
        extents = collision_extents(sdf, [tmp_path, tmp_path / "robot"])
        assert extents.lowest_m == pytest.approx(-0.1)

    def test_a_package_mesh_is_looked_up_and_named_where_gazebo_looks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_box_stl
    ) -> None:
        write_box_stl(tmp_path / "install" / "share" / "robot" / "body.stl", (0.2, 0.2, 0.2))
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        sdf = self._write(
            tmp_path,
            _MESH_ONLY_SDF.replace("model://mesh_bot/meshes/body.dae", "package://robot/body.stl"),
        )
        assert collision_extents(sdf).unreadable_meshes == [
            UnreadableMesh(
                "l",
                "model://robot/body.stl",
                "not found in ~/.gazebo/models or on GAZEBO_MODEL_PATH",
            )
        ]
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "install" / "share"))
        assert collision_extents(sdf).lowest_m == pytest.approx(-0.1)

    def test_an_unreadable_mesh_is_listed_and_left_out(self, tmp_path: Path) -> None:
        extents = collision_extents(self._write(tmp_path, _MESH_ONLY_SDF))
        assert extents.lowest_m is None
        assert extents.unreadable_meshes == [
            UnreadableMesh(
                "l", "model://mesh_bot/meshes/body.dae", "SimSentry reads STL and OBJ meshes only"
            )
        ]

    def test_an_unreadable_mesh_does_not_hide_the_primitives(self, tmp_path: Path) -> None:
        mixed = _MESH_ONLY_SDF.replace(
            "</collision>",
            '</collision><collision name="p"><pose>0 0 -0.02 0 0 0</pose>'
            "<geometry><sphere><radius>0.03</radius></sphere></geometry></collision>",
        )
        extent = collision_extents(self._write(tmp_path, mixed)).lowest_m
        assert extent == pytest.approx(-0.05)

    def test_a_submesh_is_not_read(self, tmp_path: Path, write_box_stl) -> None:
        body = write_box_stl(tmp_path / "body.stl", (0.2, 0.2, 0.2))
        sdf = self._write(
            tmp_path,
            f"""<sdf version="1.7"><model name="m"><link name="l"><collision name="c">
            <geometry><mesh><uri>file://{body}</uri><submesh><name>part</name></submesh></mesh>
            </geometry></collision></link></model></sdf>""",
        )
        (mesh,) = collision_extents(sdf).unreadable_meshes
        assert mesh.reason == "names a submesh, which SimSentry does not read"

    def test_rotated_box_uses_support_not_aabb_of_upright_shape(self, tmp_path: Path) -> None:
        """A thin box rolled 90° extends its long half-side downward."""
        sdf = self._write(
            tmp_path,
            """<sdf version="1.7"><model name="m">
            <link name="l">
              <collision name="c">
                <pose>0 0 0 1.5707963267948966 0 0</pose>
                <geometry><box><size>0.1 0.4 0.02</size></box></geometry>
              </collision>
            </link></model></sdf>""",
        )
        assert collision_extents(sdf).lowest_m == pytest.approx(-0.2)

    def test_missing_file_returns_none(self, tmp_path: Path) -> None:
        assert collision_extents(tmp_path / "nope.sdf").lowest_m is None

    def test_malformed_pose_returns_none(self, tmp_path: Path) -> None:
        sdf = self._write(
            tmp_path,
            """<sdf version="1.7"><model name="m"><link name="l">
            <pose>not a pose</pose>
            <collision name="c"><geometry><sphere><radius>0.05</radius></sphere></geometry>
            </collision></link></model></sdf>""",
        )
        assert collision_extents(sdf).lowest_m is None

    def test_no_model_element_returns_none(self, tmp_path: Path) -> None:
        extents = collision_extents(self._write(tmp_path, "<sdf version='1.7'></sdf>"))
        assert extents.lowest_m is None


_URL_SDF = """<sdf version="1.7"><model name="bot">
  <include><uri>https://fuel.example.com/1.0/a/models/part</uri></include>
  <link name="base_link">
    <collision name="c"><geometry><mesh>
      <uri>http://fuel.example.com/body.stl</uri>
    </mesh></geometry></collision>
    <visual name="v">
      <geometry><mesh><uri>http://fuel.example.com/body.stl</uri></mesh></geometry>
      <material><script><uri>https://fuel.example.com/skin.material</uri></script></material>
    </visual>
  </link>
  <link name="lidar">
    <visual name="v"><geometry><mesh><uri>model://bot/lidar.dae</uri></mesh></geometry></visual>
  </link>
</model></sdf>"""
_URL_SDF_REFERENCES = [
    UrlReference(None, True, "https://fuel.example.com/1.0/a/models/part"),
    UrlReference("base_link", False, "http://fuel.example.com/body.stl"),
    UrlReference("base_link", False, "https://fuel.example.com/skin.material"),
]


class TestSdfUrlReferences:
    """Every ``<uri>`` Gazebo would download is named, whatever element holds it."""

    def test_each_url_is_named_once_with_what_holds_it(self, tmp_path: Path) -> None:
        sdf = tmp_path / "bot.sdf"
        sdf.write_text(_URL_SDF, encoding="utf-8")
        assert sdf_url_references(sdf) == _URL_SDF_REFERENCES

    def test_an_sdf_of_local_files_names_none(self, tmp_path: Path) -> None:
        sdf = tmp_path / "bot.sdf"
        sdf.write_text(_RELATIVE_MESH_SDF, encoding="utf-8")
        assert sdf_url_references(sdf) == []

    def test_an_sdf_that_cannot_be_parsed_names_none(self, tmp_path: Path) -> None:
        sdf = tmp_path / "bot.sdf"
        sdf.write_text("<sdf", encoding="utf-8")
        assert sdf_url_references(sdf) == []
        assert sdf_url_references(tmp_path / "gone.sdf") == []


class TestSpawnMeshFolders:
    def test_the_sdf_folder_comes_before_the_urdf_folder(self, tmp_path: Path) -> None:
        asset = GazeboAssetConfig(
            sdf_path=tmp_path / "work" / "robot.sdf", urdf_path=tmp_path / "robot" / "r.urdf"
        )
        assert spawn_mesh_folders(asset) == [tmp_path / "work", tmp_path / "robot"]

    def test_one_folder_is_listed_once(self, tmp_path: Path) -> None:
        asset = GazeboAssetConfig(sdf_path=tmp_path / "r.sdf", urdf_path=tmp_path / "r.urdf")
        assert spawn_mesh_folders(asset) == [tmp_path]

    def test_no_asset_has_no_folder(self) -> None:
        assert spawn_mesh_folders(None) == []


def _dae_file(path: Path) -> None:
    """Write an empty DAE file, which Gazebo finds and SimSentry does not read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


class TestDeriveSpawnZ:
    """Spawn-height policy: explicit offset > derivation > default."""

    def test_lifts_submerged_robot_to_clearance(self, tmp_path: Path) -> None:
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_AXLE_ROOTED_SDF, encoding="utf-8")
        profile = _profile_with_sdf(sdf)
        assert _derive_spawn_z(profile, sdf) == pytest.approx(0.16)

    def test_ground_rooted_robot_keeps_default(self, tmp_path: Path) -> None:
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_GROUND_ROOTED_SDF, encoding="utf-8")
        assert _derive_spawn_z(_profile_with_sdf(sdf), sdf) == 0.01

    def test_flush_at_default_height_keeps_default(self, tmp_path: Path) -> None:
        """Lowest extent exactly -clearance (the stock TB3 shape) must not
        shift the spawn: the reference robot stays byte-identical."""
        sdf = tmp_path / "r.sdf"
        sdf.write_text(
            """<sdf version="1.7"><model name="m"><link name="w">
            <pose>0 0 0.023 -1.5707963267948966 0 0</pose>
            <collision name="c"><geometry>
            <cylinder><radius>0.033</radius><length>0.018</length></cylinder>
            </geometry></collision></link></model></sdf>""",
            encoding="utf-8",
        )
        assert _derive_spawn_z(_profile_with_sdf(sdf), sdf) == 0.01

    def test_mesh_wheels_under_a_high_primitive_lift_the_spawn(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        sdf = _mesh_wheels_sdf(tmp_path, write_box_stl)
        assert _derive_spawn_z(_profile_with_sdf(sdf), sdf) == pytest.approx(0.11)

    def test_a_low_primitive_does_not_hide_lower_mesh_wheels(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        sdf = _mesh_wheels_sdf(tmp_path, write_box_stl, _SKID_OVER_MESH_WHEELS_SDF)
        assert _derive_spawn_z(_profile_with_sdf(sdf), sdf) == pytest.approx(0.11)

    def test_a_relative_mesh_is_found_next_to_the_urdf(self, tmp_path: Path, write_box_stl) -> None:
        write_box_stl(tmp_path / "robot" / "meshes" / "wheel.stl", (0.2, 0.2, 0.04))
        sdf = tmp_path / "work" / "robot.sdf"
        sdf.parent.mkdir()
        sdf.write_text(_MESH_WHEELS_SDF.replace("WHEEL_URI", "meshes/wheel.stl"), encoding="utf-8")
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf, urdf_path=tmp_path / "robot" / "r.urdf"),
        )
        assert _derive_spawn_z(profile, sdf) == pytest.approx(0.11)

    def test_an_unreadable_mesh_without_an_offset_is_refused(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "wheel.dae")
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_MESH_WHEELS_SDF.replace("WHEEL_URI", "meshes/wheel.dae"), encoding="utf-8")
        with pytest.raises(UnreadableMeshError) as caught:
            _derive_spawn_z(_profile_with_sdf(sdf), sdf)
        assert caught.value.fields == ("robot.spawn_z_offset",)
        assert [mesh.link for mesh in caught.value.meshes] == ["wheel_left", "wheel_right"]

    def test_an_offset_stands_in_for_an_unreadable_mesh(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _dae_file(tmp_path / "meshes" / "wheel.dae")
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_MESH_WHEELS_SDF.replace("WHEEL_URI", "meshes/wheel.dae"), encoding="utf-8")
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=0.1,
        )
        with caplog.at_level("INFO", logger="simsentry.adapters.gazebo"):
            assert _derive_spawn_z(profile, sdf) == pytest.approx(0.11)
        assert [r for r in caplog.records if r.levelname == "WARNING"] == []
        assert "meshes/wheel.dae on link 'wheel_left'" in caplog.text
        assert "robot.spawn_z_offset adds 0.100 m" in caplog.text

    @pytest.mark.parametrize("spawn_z_offset", [None, 0.1])
    def test_a_mesh_gazebo_cannot_find_is_refused_whatever_the_offset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spawn_z_offset: float | None
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        sdf = tmp_path / "r.sdf"
        sdf.write_text(
            _MESH_WHEELS_SDF.replace("WHEEL_URI", "model://robot/meshes/wheel.stl"),
            encoding="utf-8",
        )
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=spawn_z_offset,
        )
        with pytest.raises(MissingMeshError) as caught:
            _derive_spawn_z(profile, sdf)
        assert [mesh.link for mesh in caught.value.meshes] == ["wheel_left", "wheel_right"]

    @pytest.mark.parametrize("spawn_z_offset", [None, 0.1])
    def test_a_plain_path_gazebo_cannot_find_is_refused_whatever_the_offset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spawn_z_offset: float | None
    ) -> None:
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", str(tmp_path / "resources"))
        (tmp_path / "start").mkdir()
        monkeypatch.chdir(tmp_path / "start")
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_MESH_WHEELS_SDF.replace("WHEEL_URI", "meshes/wheel.dae"), encoding="utf-8")
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=spawn_z_offset,
        )
        with pytest.raises(MissingMeshError) as caught:
            _derive_spawn_z(profile, sdf)
        assert [mesh.reference for mesh in caught.value.meshes] == ["meshes/wheel.dae"] * 2

    def test_an_offset_stands_in_for_a_model_mesh_in_another_format(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        wheel = tmp_path / "models" / "robot" / "meshes" / "wheel.dae"
        wheel.parent.mkdir(parents=True)
        wheel.write_bytes(b"")
        sdf = tmp_path / "r.sdf"
        sdf.write_text(
            _MESH_WHEELS_SDF.replace("WHEEL_URI", "model://robot/meshes/wheel.dae"),
            encoding="utf-8",
        )
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=0.1,
        )
        assert _derive_spawn_z(profile, sdf) == pytest.approx(0.11)

    def test_a_zero_offset_counts_as_set(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "wheel.dae")
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_MESH_WHEELS_SDF.replace("WHEEL_URI", "meshes/wheel.dae"), encoding="utf-8")
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=0.0,
        )
        assert _derive_spawn_z(profile, sdf) == 0.01

    def test_primitive_only_robot_does_not_warn(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_GROUND_ROOTED_SDF, encoding="utf-8")
        with caplog.at_level("WARNING", logger="simsentry.adapters.gazebo"):
            _derive_spawn_z(_profile_with_sdf(sdf), sdf)
        assert [r for r in caplog.records if r.levelname == "WARNING"] == []

    def test_explicit_offset_adds_to_derivation(self, tmp_path: Path) -> None:
        sdf = tmp_path / "r.sdf"
        sdf.write_text(_AXLE_ROOTED_SDF, encoding="utf-8")
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=0.2,
        )
        # The axle-rooted SDF derives 0.16 m on its own; the offset adds to it.
        assert _derive_spawn_z(profile, sdf) == pytest.approx(0.36)


class TestSpawnZIntegration:
    """spawn_from_seed spawns at the derived height."""

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_the_spawned_sdf_names_the_mesh_the_height_was_read_from(
        self, mock_spawn: MagicMock, tmp_path: Path, write_box_stl
    ) -> None:
        body = write_box_stl(tmp_path / "robot" / "meshes" / "body.stl", (0.4, 0.3, 0.3))
        sdf = tmp_path / "robot" / "robot.sdf"
        sdf.write_text(
            _MESH_ONLY_SDF.replace("model://mesh_bot/meshes/body.dae", "meshes/body.stl"),
            encoding="utf-8",
        )
        seed = _make_stub_seed()
        seed.actors_dynamic = []

        spawn_from_seed(seed, _profile_with_sdf(sdf), work_dir=tmp_path / "work")

        req: SpawnRequest = mock_spawn.call_args[0][0]
        assert req.z == pytest.approx(0.16)
        spawned = ET.parse(req.model_sdf_path).getroot()
        assert [uri.text for uri in spawned.iter("uri")] == [str(body)]

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_submerged_robot_spawn_request_is_lifted(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        sdf = tmp_path / "axle_bot.sdf"
        sdf.write_text(_AXLE_ROOTED_SDF, encoding="utf-8")
        seed = _make_stub_seed(x=1.0, y=2.0)
        seed.actors_dynamic = []

        spawn_from_seed(seed, _profile_with_sdf(sdf), work_dir=tmp_path)

        req: SpawnRequest = mock_spawn.call_args[0][0]
        assert req.z == pytest.approx(0.16)

    @patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None)
    def test_offset_profile_spawn_request_uses_offset(
        self, mock_spawn: MagicMock, tmp_path: Path
    ) -> None:
        _dae_file(tmp_path / "meshes" / "body.dae")
        sdf = tmp_path / "mesh_bot.sdf"
        sdf.write_text(
            _MESH_ONLY_SDF.replace("model://mesh_bot/meshes/body.dae", "meshes/body.dae"),
            encoding="utf-8",
        )
        seed = _make_stub_seed()
        seed.actors_dynamic = []
        profile = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf),
            spawn_z_offset=0.15,
        )

        spawn_from_seed(seed, profile, work_dir=tmp_path)

        req: SpawnRequest = mock_spawn.call_args[0][0]
        assert req.z == pytest.approx(0.16)
