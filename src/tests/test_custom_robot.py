# SPDX-License-Identifier: MIT
"""Tests for custom robot support and Nav2 config passthrough.

Covers profile building for BYOS robots, the Gazebo adapter's
``spawn_from_seed`` wiring and the Nav2 adapter's
``launch_robot_state_publisher`` wiring. Also covers the runner side:
custom-robot validation and Nav2 config path validation and wiring.

All ROS 2 and Gazebo subprocess interactions are mocked. The real
``test_diffbot.urdf`` fixture is used where the test needs actual
file content on disk.
"""

from __future__ import annotations

import contextlib
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters.drive_preflight import DrivePreflightOutcome
from simsentry.adapters.gazebo import (
    NoContactSensorLinkError,
    SpawnRequest,
    spawn_from_seed,
    urdf_to_sdf,
)
from simsentry.adapters.nav2 import LocalizationWait, launch_robot_state_publisher
from simsentry.config import NavigationConfig, ProjectConfig, RobotConfig
from simsentry.doctor import DiffDriveFacts
from simsentry.robot_profile import (
    BUILTIN_ROBOT_PROFILES,
    GazeboAssetConfig,
    RobotProfile,
    ensure_plain_urdf,
    materialize_custom_profile,
)
from simsentry.runner import ScenarioResult, run_scenario
from simsentry.worlds.map_generator import MapResult


_FIXTURE_URDF = Path(__file__).resolve().parent / "fixtures" / "robots" / "test_diffbot.urdf"
_STUB_MAP = MapResult(
    yaml_path=Path("stub_map.yaml"),
    pgm_path=Path("stub_map.pgm"),
    width_px=10,
    height_px=10,
    resolution=0.05,
    origin_x=0.0,
    origin_y=0.0,
)

# Minimal valid SDF content returned by the mocked ``gz sdf -p`` command.
_STUB_SDF_XML = textwrap.dedent("""\
    <?xml version="1.0" ?>
    <sdf version="1.7">
      <model name="test_diffbot">
        <link name="base_link"/>
      </model>
    </sdf>
""")


def _make_project_config(
    *,
    model: str = "custom",
    urdf_path: Path | None = None,
    sdf_path: Path | None = None,
    isaac_usd_path: str | None = None,
    config_dir: Path | None = None,
    spawn_z_offset: float | None = None,
) -> ProjectConfig:
    cfg = ProjectConfig(
        robot=RobotConfig(
            model=model,
            urdf_path=urdf_path,
            sdf_path=sdf_path,
            isaac_usd_path=isaac_usd_path,
            spawn_z_offset=spawn_z_offset,
        ),
    )
    if config_dir is not None:
        cfg._config_dir = config_dir
    return cfg


def _make_seed(
    *,
    seed_id: str = "test_custom_001",
    start_x: float = 0.0,
    start_y: float = 0.0,
    start_yaw: float = 0.0,
    goal_x: float = 1.0,
    goal_y: float = 0.0,
    goal_yaw: float = 0.0,
) -> MagicMock:
    seed = MagicMock()
    seed.id = seed_id
    seed.actors_robot.start.x = start_x
    seed.actors_robot.start.y = start_y
    seed.actors_robot.start.yaw = start_yaw
    seed.goal.x = goal_x
    seed.goal.y = goal_y
    seed.goal.yaw = goal_yaw
    seed.layout.archetype = "tight_aisle"
    seed.layout.num_aisles = 4
    # A bare MagicMock attribute is truthy and would enter the costmap
    # filter branches. These tests use a seed with no zones.
    seed.layout.forbidden_zones = None
    seed.layout.speed_zones = None
    seed.constraints.max_runtime_s = 120
    seed.gates = MagicMock(collisions=None)
    seed.actors_dynamic = []
    return seed


class TestMaterializeGazebo:
    """Tests for ``materialize_custom_profile(engine='gazebo')`` integration with the adapters."""

    def test_sdf_only_requires_urdf(self, tmp_path: Path) -> None:
        """SDF alone is rejected; RSP needs the URDF on the Gazebo path."""
        sdf_file = tmp_path / "my_robot.sdf"
        sdf_file.write_text(_STUB_SDF_XML)

        cfg = _make_project_config(
            model="custom",
            sdf_path=sdf_file,
            config_dir=tmp_path,
        )
        with pytest.raises(ValueError, match="urdf_path"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_urdf_only_triggers_conversion(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        expected_sdf = tmp_path / "robot.sdf"
        expected_sdf.write_text(_STUB_SDF_XML)

        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf_file,
            config_dir=tmp_path,
        )

        with patch(
            "simsentry.adapters.gazebo.urdf_to_sdf",
            return_value=expected_sdf,
        ) as mock_convert:
            prof = materialize_custom_profile(cfg, engine="gazebo")

        mock_convert.assert_called_once()
        assert prof.gazebo_asset.sdf_path == expected_sdf.resolve()
        assert prof.gazebo_asset.urdf_path == urdf_file.resolve()

    def test_no_paths_raises_value_error(self, tmp_path: Path) -> None:
        cfg = _make_project_config(model="custom", config_dir=tmp_path)
        with pytest.raises(ValueError, match="urdf_path"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_spawn_z_offset_carried_to_profile(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "robot.urdf"
        urdf_file.write_text("<robot/>")
        expected_sdf = tmp_path / "robot.sdf"
        expected_sdf.write_text(_STUB_SDF_XML)

        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf_file,
            config_dir=tmp_path,
            spawn_z_offset=0.15,
        )

        with patch(
            "simsentry.adapters.gazebo.urdf_to_sdf",
            return_value=expected_sdf,
        ):
            prof = materialize_custom_profile(cfg, engine="gazebo")

        assert prof.spawn_z_offset == 0.15


class TestMaterializeIsaac:
    """Tests for ``materialize_custom_profile(engine='isaac')``."""

    def test_isaac_usd_path_populates_profile(self, tmp_path: Path) -> None:
        usd = tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        cfg = _make_project_config(
            model="custom",
            isaac_usd_path=str(usd),
            config_dir=tmp_path,
        )
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.isaac_asset is not None
        assert prof.gazebo_asset is None
        assert prof.isaac_asset.usd_url_or_path == str(usd)

    def test_isaac_usd_path_relative_resolves_against_config_dir(self, tmp_path: Path) -> None:
        usd = tmp_path / "robots" / "robot.usda"
        usd.parent.mkdir(parents=True, exist_ok=True)
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        cfg = _make_project_config(
            model="custom",
            isaac_usd_path="./robots/robot.usda",
            config_dir=tmp_path,
        )
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.isaac_asset.usd_url_or_path == str(usd.resolve())

    def test_urdf_only_triggers_conversion(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot/>")
        converted_usd = tmp_path / "cache" / "abc123" / "robot.usd"
        converted_usd.parent.mkdir(parents=True, exist_ok=True)
        converted_usd.write_text("#usda 1.0\n", encoding="utf-8")
        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf,
            config_dir=tmp_path,
        )

        with patch(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter",
            return_value=MagicMock(return_value=converted_usd),
        ) as m_disc:
            prof = materialize_custom_profile(cfg, engine="isaac")

        m_disc.assert_called_once_with()
        converter = m_disc.return_value
        converter.assert_called_once_with(
            urdf.resolve(), base_frame="base_link", top_speed_mps=None
        )
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.usd_url_or_path == str(converted_usd.resolve())
        assert prof.gazebo_asset is None

    def test_isaac_usd_path_wins_when_both_set(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot/>")
        usd = tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf,
            isaac_usd_path=str(usd),
            config_dir=tmp_path,
        )

        with patch(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter",
        ) as m_disc:
            prof = materialize_custom_profile(cfg, engine="isaac")

        m_disc.assert_not_called()
        assert prof.isaac_asset.usd_url_or_path == str(usd)

    def test_missing_urdf_raises_file_not_found(self, tmp_path: Path) -> None:
        cfg = _make_project_config(
            model="custom",
            urdf_path=tmp_path / "ghost.urdf",
            config_dir=tmp_path,
        )
        with pytest.raises(FileNotFoundError, match="URDF not found"):
            materialize_custom_profile(cfg, engine="isaac")

    def test_pro_converter_missing_raises_runtime_error(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot/>")
        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf,
            config_dir=tmp_path,
        )
        with patch(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter",
            return_value=None,
        ):
            with pytest.raises(RuntimeError, match="simsentry-pro"):
                materialize_custom_profile(cfg, engine="isaac")

    def test_no_paths_raises_value_error(self, tmp_path: Path) -> None:
        cfg = _make_project_config(model="custom", config_dir=tmp_path)
        with pytest.raises(ValueError, match="isaac_usd_path or robot.urdf_path"):
            materialize_custom_profile(cfg, engine="isaac")

    def test_collision_config_propagates_through_isaac_branch(self, tmp_path: Path) -> None:
        usd = tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        cfg = ProjectConfig(
            robot=RobotConfig(
                model="custom",
                isaac_usd_path=str(usd),
                contact_exclude_links=["left_wheel", "right_wheel"],
            ),
        )
        cfg._config_dir = tmp_path
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.collision.exclude_links == ["left_wheel", "right_wheel"]


class TestUrdfToSdf:
    """Tests for :func:`urdf_to_sdf` subprocess wrapper."""

    def test_urdf_to_sdf_success(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "bot.urdf"
        urdf_file.write_text("<robot/>")
        output_dir = tmp_path / "output"

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = _STUB_SDF_XML
        mock_result.stderr = ""

        with patch("subprocess.run", return_value=mock_result) as mock_run:
            sdf_path = urdf_to_sdf(urdf_file, output_dir=output_dir)

        mock_run.assert_called_once()
        assert sdf_path.exists()
        assert sdf_path.suffix == ".sdf"
        assert sdf_path.stem == "bot"
        assert sdf_path.read_text() == _STUB_SDF_XML

    def test_urdf_to_sdf_gz_not_found(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "bot.urdf"
        urdf_file.write_text("<robot/>")

        with patch(
            "subprocess.run",
            side_effect=FileNotFoundError("gz not found"),
        ):
            with pytest.raises(FileNotFoundError, match="(?i)gz"):
                urdf_to_sdf(urdf_file)

    def test_urdf_to_sdf_conversion_fails(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "bot.urdf"
        urdf_file.write_text("<robot/>")

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_result.stderr = "Error: invalid URDF"

        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(RuntimeError, match="(?i)conversion failed"):
                urdf_to_sdf(urdf_file)


class TestEnsurePlainUrdf:
    """Tests for :func:`ensure_plain_urdf` and its BYOS call sites."""

    @pytest.mark.parametrize("name", ["bot.xacro", "bot.urdf.xacro"])
    def test_xacro_suffix_rejected(self, tmp_path: Path, name: str) -> None:
        f = tmp_path / name
        f.write_text("<robot/>")
        with pytest.raises(ValueError, match="xacro"):
            ensure_plain_urdf(f)

    @pytest.mark.parametrize(
        "markup",
        [
            "<robot name='x'><link name='${prefix}_base'/></robot>",
            "<robot name='x'><mesh filename='$(find pkg)/m.dae'/></robot>",
            "<robot name='x'><xacro:include filename='common.xacro'/></robot>",
        ],
    )
    def test_inline_xacro_rejected(self, tmp_path: Path, markup: str) -> None:
        f = tmp_path / "bot.urdf"
        f.write_text(markup)
        with pytest.raises(ValueError, match="pre-flatten"):
            ensure_plain_urdf(f)

    def test_expanded_urdf_with_xacro_residue_passes(self, tmp_path: Path) -> None:
        f = tmp_path / "bot.urdf"
        f.write_text(
            "<!-- <xacro:include filename='$(find pkg)/c.urdf'/> -->"
            "<robot name='x' xmlns:xacro='http://ros.org/wiki/xacro'>"
            "<link name='base_link'/></robot>"
        )
        ensure_plain_urdf(f)

    def test_urdf_to_sdf_rejects_xacro_before_subprocess(self, tmp_path: Path) -> None:
        f = tmp_path / "bot.urdf"
        f.write_text("<robot name='x'><xacro:include filename='c.xacro'/></robot>")
        with patch("subprocess.run") as mock_run:
            with pytest.raises(ValueError, match="pre-flatten"):
                urdf_to_sdf(f)
        mock_run.assert_not_called()

    def test_materialize_rejects_xacro_urdf_even_with_sdf(self, tmp_path: Path) -> None:
        """With sdf_path set the conversion is skipped, but the xacro URDF must still be rejected."""
        urdf_file = tmp_path / "bot.urdf"
        urdf_file.write_text("<robot name='x'><link name='${prefix}_base'/></robot>")
        sdf_file = tmp_path / "bot.sdf"
        sdf_file.write_text(_STUB_SDF_XML)

        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf_file,
            sdf_path=sdf_file,
            config_dir=tmp_path,
        )
        with pytest.raises(ValueError, match="pre-flatten"):
            materialize_custom_profile(cfg, engine="gazebo")


class TestSpawnFromSeedCustom:
    """``spawn_from_seed`` uses the profile built for a custom robot."""

    def test_spawn_uses_custom_sdf(self, tmp_path: Path) -> None:
        sdf_file = tmp_path / "custom_bot.sdf"
        sdf_file.write_text(_STUB_SDF_XML)

        prof = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf_file),
        )
        seed = _make_seed()

        with patch(
            "simsentry.adapters.gazebo.spawn_robot_subprocess",
            return_value=None,
        ) as mock_spawn:
            spawn_from_seed(seed, prof)
        mock_spawn.assert_called_once()
        request: SpawnRequest = mock_spawn.call_args[0][0]
        # The stub's only link has no collision, so no contact sensor fits
        # it; without a collisions gate the resolved SDF spawns as is.
        assert request.model_sdf_path == sdf_file

    def test_spawn_refuses_sensorless_robot_when_collisions_gated(self, tmp_path: Path) -> None:
        """A robot that cannot carry a contact sensor cannot measure collisions.

        The spawn fails before the robot moves rather than the gate SKIPping
        at the end of the run.
        """
        sdf_file = tmp_path / "custom_bot.sdf"
        sdf_file.write_text(_STUB_SDF_XML)
        urdf_file = tmp_path / "custom_bot.urdf"

        prof = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(sdf_path=sdf_file, urdf_path=urdf_file),
        )
        seed = _make_seed()
        seed.gates = MagicMock(collisions=MagicMock())

        with (
            patch(
                "simsentry.adapters.gazebo.spawn_robot_subprocess",
                return_value=None,
            ) as mock_spawn,
            pytest.raises(NoContactSensorLinkError, match="no link") as exc_info,
        ):
            spawn_from_seed(seed, prof)

        mock_spawn.assert_not_called()
        assert f"(robot URDF {urdf_file})" in str(exc_info.value)

    def test_a_sensorless_robot_with_rewritten_meshes_names_its_own_sdf(
        self, tmp_path: Path
    ) -> None:
        """A package:// mesh makes the run spawn a copy, and the refusal names the original SDF."""
        sdf_file = tmp_path / "custom_bot.sdf"
        sdf_file.write_text(
            '<sdf version="1.7"><model name="bot"><link name="base_link"><visual name="v">'
            "<geometry><mesh><uri>package://bot/meshes/body.stl</uri></mesh></geometry>"
            "</visual></link></model></sdf>"
        )
        work_dir = tmp_path / "work"
        prof = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(
                sdf_path=sdf_file, urdf_path=tmp_path / "custom_bot.urdf"
            ),
        )
        seed = _make_seed()
        seed.gates = MagicMock(collisions=MagicMock())

        with (
            patch("simsentry.adapters.gazebo.spawn_robot_subprocess", return_value=None),
            pytest.raises(NoContactSensorLinkError) as exc_info,
        ):
            spawn_from_seed(seed, prof, work_dir=work_dir)

        assert (work_dir / "robot_meshes.sdf").is_file()
        assert f"no link in {sdf_file} has a <collision> element" in str(exc_info.value)
        assert "robot_meshes.sdf" not in str(exc_info.value)

    def test_spawn_builtin_uses_builtin_profile(self) -> None:
        seed = _make_seed()
        builtin = Path("/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf")

        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "stat") as mock_stat,
            patch(
                "simsentry.adapters.gazebo.set_friction_directions",
                side_effect=lambda p, _w, _d: p,
            ),
            patch(
                "simsentry.adapters.gazebo.set_link_inertials",
                side_effect=lambda p, _w, _i: p,
            ),
            patch("simsentry.adapters.gazebo.remove_sensors", side_effect=lambda p, _w, _n: p),
            patch(
                "simsentry.adapters.gazebo.inject_contact_sensors",
                side_effect=lambda p, _w, **_kw: p,
            ),
            patch(
                "simsentry.adapters.gazebo.spawn_robot_subprocess",
                return_value=None,
            ) as mock_spawn,
        ):
            mock_stat.return_value = MagicMock(st_size=1024)
            spawn_from_seed(
                seed,
                BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"],
            )
        mock_spawn.assert_called_once()
        request: SpawnRequest = mock_spawn.call_args[0][0]
        assert request.model_sdf_path == builtin


def _tf_static_reader() -> MagicMock:
    """Return a /tf_static reader that reads the published tree on its first poll."""
    reader = MagicMock(returncode=0)
    reader.communicate.return_value = ("transforms:\n- header:\n", None)
    return reader


class TestRobotStatePublisherCustom:
    """``launch_robot_state_publisher`` reads URDF from the profile."""

    def test_rsp_custom_urdf(self, tmp_path: Path) -> None:
        urdf_file = tmp_path / "test_diffbot.urdf"
        if _FIXTURE_URDF.exists():
            urdf_file.write_text(_FIXTURE_URDF.read_text())
        else:
            urdf_file.write_text("<robot name='test_diffbot'/>")

        prof = RobotProfile(
            model_name="custom",
            gazebo_asset=GazeboAssetConfig(urdf_path=urdf_file),
        )

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        with (
            patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
            patch(
                "simsentry.adapters.nav2._start_tf_static_reader",
                return_value=_tf_static_reader(),
            ),
            patch("time.sleep"),
        ):
            proc = launch_robot_state_publisher(
                prof,
                use_sim_time=True,
                timeout_s=5,
                work_dir=tmp_path / "work",
            )

        assert proc is mock_proc
        mock_popen.assert_called_once()
        params_file = tmp_path / "work" / "rsp_params.yaml"
        assert params_file.exists()
        params_text = params_file.read_text()
        assert "robot_description" in params_text
        assert "test_diffbot" in params_text

    def test_rsp_builtin_profile(self, tmp_path: Path) -> None:
        prof = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]

        mock_proc = MagicMock()
        mock_proc.poll.return_value = None

        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(
                Path,
                "read_text",
                return_value="<robot name='turtlebot3_waffle'/>",
            ),
            patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
            patch(
                "simsentry.adapters.nav2._start_tf_static_reader",
                return_value=_tf_static_reader(),
            ),
            patch("time.sleep"),
        ):
            proc = launch_robot_state_publisher(
                prof,
                use_sim_time=True,
                timeout_s=5,
                work_dir=tmp_path / "work",
            )

        assert proc is mock_proc
        mock_popen.assert_called_once()
        cmd = mock_popen.call_args[0][0]
        assert "robot_state_publisher" in cmd


class TestRunnerCustomRobotValidation:
    """Tests for early validation in :func:`run_scenario` for custom robots."""

    _RUNNER_PATCHES: list[str] = [
        "simsentry.runner.params_from_seed",
        "simsentry.adapters.gazebo_adapter.params_from_seed",
        "simsentry.adapters.gazebo_adapter.generate_sdf_file",
        "simsentry.adapters.gazebo_adapter._ensure_xvfb",
        "simsentry.adapters.gazebo_adapter.launch_gazebo_headless",
        "simsentry.adapters.gazebo_adapter.add_properties_plugin",
        "simsentry.runner.launch_nav2",
        "simsentry.runner.wait_for_localization",
        "simsentry.runner.probe_drive",
        "simsentry.runner.MetricsCollector",
        "simsentry.runner.kill_nav2",
        "simsentry.runner.kill_robot_state_publisher",
        "simsentry.adapters.gazebo_adapter.kill_gazebo",
        "simsentry.adapters.gazebo_adapter._kill_xvfb",
        "simsentry.runner.save_replay_bundle",
        "simsentry.runner._build_profile_overlay_params",
        "time.sleep",
    ]

    def _enter_runner_mocks(
        self,
        stack: contextlib.ExitStack,
    ) -> dict[str, MagicMock]:
        mocks: dict[str, MagicMock] = {}
        for target in self._RUNNER_PATCHES:
            m = stack.enter_context(patch(target))
            short_name = target.rsplit(".", 1)[-1]
            mocks[short_name] = m

        mocks["_build_profile_overlay_params"].side_effect = lambda overlay, out: overlay
        # Every attribute of a bare MagicMock is truthy, so the probe mock
        # has to return a real DrivePreflightOutcome.
        mocks["probe_drive"].return_value = DrivePreflightOutcome(
            ok=True, message="forward +0.020 m"
        )

        # The seed is a stub, so its map is too.
        stack.enter_context(
            patch("simsentry.runner.generate_map", return_value=_STUB_MAP),
        )
        mocks["spawn_from_seed"] = stack.enter_context(
            patch("simsentry.adapters.gazebo_adapter.spawn_from_seed", return_value=None),
        )
        # URDF to SDF conversion is mocked, so no SDF is on disk. A plugin
        # block with no odometry_source publishes the world pose.
        stack.enter_context(
            patch(
                "simsentry.adapters.gazebo_adapter.parse_sdf_diff_drive",
                return_value=DiffDriveFacts(),
            )
        )
        mocks["launch_robot_state_publisher"] = stack.enter_context(
            patch("simsentry.runner.launch_robot_state_publisher"),
        )
        mocks["send_nav_goal"] = stack.enter_context(
            patch(
                "simsentry.runner.send_nav_goal",
                return_value={
                    "status": "succeeded",
                    "duration_s": 5.0,
                    "raw_output": "",
                },
            ),
        )
        mocks["evaluate_gates"] = stack.enter_context(
            patch("simsentry.runner.evaluate_gates"),
        )
        mocks["evaluate_gates"].return_value = MagicMock(
            all_passed=True,
            summary="all passed",
        )

        mocks.get("_ensure_xvfb", MagicMock()).return_value = None
        # A bare MagicMock's poll() is not None, which reads as an exited process.
        mocks["launch_gazebo_headless"].return_value.poll.return_value = None
        mocks["launch_nav2"].return_value.poll.return_value = None
        mocks.get("wait_for_localization", MagicMock()).return_value = LocalizationWait(
            confirmed=True, timeout_s=30.0
        )

        return mocks

    def _run_with_config(
        self,
        project_config: ProjectConfig,
        tmp_path: Path,
    ) -> ScenarioResult:
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            self._enter_runner_mocks(stack)
            result = run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=project_config,
            )

        return result

    def test_runner_custom_robot_no_paths(self, tmp_path: Path) -> None:
        """model='custom' with no sdf_path/urdf_path → error result."""
        cfg = _make_project_config(model="custom")
        result = self._run_with_config(cfg, tmp_path)

        assert result.status == "error"
        assert result.error_message is not None
        assert "urdf_path" in result.error_message.lower()

    def test_runner_custom_robot_urdf_not_found(self, tmp_path: Path) -> None:
        """model='custom' with nonexistent urdf_path → error result."""
        cfg = _make_project_config(
            model="custom",
            urdf_path=tmp_path / "nonexistent.urdf",
            config_dir=tmp_path,
        )
        result = self._run_with_config(cfg, tmp_path)

        assert result.status == "error"
        assert result.error_message is not None
        assert "not found" in result.error_message.lower() or "urdf" in result.error_message.lower()

    def test_runner_custom_robot_wiring(self, tmp_path: Path) -> None:
        """A valid custom config passes the built profile to spawn and to RSP."""
        urdf_file = tmp_path / "my_robot.urdf"
        urdf_file.write_text("<robot name='my_robot'/>")
        sdf_file = tmp_path / "my_robot.sdf"
        sdf_file.write_text(_STUB_SDF_XML)

        cfg = _make_project_config(
            model="custom",
            urdf_path=urdf_file,
            sdf_path=sdf_file,
            config_dir=tmp_path,
        )
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            mocks = self._enter_runner_mocks(stack)
            mocks["launch_robot_state_publisher"].return_value = MagicMock()

            run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        mock_spawn = mocks["spawn_from_seed"]
        mock_rsp = mocks["launch_robot_state_publisher"]

        mock_spawn.assert_called_once()
        spawn_args = mock_spawn.call_args
        # spawn_from_seed(seed, profile, ...)
        spawn_profile: RobotProfile = spawn_args[0][1]
        assert spawn_profile.model_name == "custom"
        assert spawn_profile.gazebo_asset is not None
        assert spawn_profile.gazebo_asset.sdf_path == sdf_file.resolve()
        assert spawn_profile.gazebo_asset.urdf_path == urdf_file.resolve()

        mock_rsp.assert_called_once()
        # launch_robot_state_publisher(profile, ...) (positional)
        rsp_profile: RobotProfile = mock_rsp.call_args[0][0]
        assert rsp_profile is spawn_profile


class TestRunnerNav2ConfigPassthrough:
    """Tests for Nav2 config path validation and wiring in :func:`run_scenario`."""

    _RUNNER_PATCHES: list[str] = [
        "simsentry.runner.params_from_seed",
        "simsentry.adapters.gazebo_adapter.params_from_seed",
        "simsentry.adapters.gazebo_adapter.generate_sdf_file",
        "simsentry.adapters.gazebo_adapter._ensure_xvfb",
        "simsentry.adapters.gazebo_adapter.launch_gazebo_headless",
        "simsentry.adapters.gazebo_adapter.add_properties_plugin",
        "simsentry.runner.launch_nav2",
        "simsentry.runner.wait_for_localization",
        "simsentry.runner.probe_drive",
        "simsentry.runner.MetricsCollector",
        "simsentry.runner.kill_nav2",
        "simsentry.runner.kill_robot_state_publisher",
        "simsentry.adapters.gazebo_adapter.kill_gazebo",
        "simsentry.adapters.gazebo_adapter._kill_xvfb",
        "simsentry.runner.save_replay_bundle",
        "simsentry.runner._build_profile_overlay_params",
        "time.sleep",
    ]

    def _enter_runner_mocks(
        self,
        stack: contextlib.ExitStack,
    ) -> dict[str, MagicMock]:
        mocks: dict[str, MagicMock] = {}
        for target in self._RUNNER_PATCHES:
            m = stack.enter_context(patch(target))
            short_name = target.rsplit(".", 1)[-1]
            mocks[short_name] = m

        mocks["_build_profile_overlay_params"].side_effect = lambda overlay, out: overlay
        # Every attribute of a bare MagicMock is truthy, so the probe mock
        # has to return a real DrivePreflightOutcome.
        mocks["probe_drive"].return_value = DrivePreflightOutcome(
            ok=True, message="forward +0.020 m"
        )

        # The seed is a stub, so its map is too.
        stack.enter_context(
            patch("simsentry.runner.generate_map", return_value=_STUB_MAP),
        )
        mocks["spawn_from_seed"] = stack.enter_context(
            patch("simsentry.adapters.gazebo_adapter.spawn_from_seed", return_value=None),
        )
        # URDF to SDF conversion is mocked, so no SDF is on disk. A plugin
        # block with no odometry_source publishes the world pose.
        stack.enter_context(
            patch(
                "simsentry.adapters.gazebo_adapter.parse_sdf_diff_drive",
                return_value=DiffDriveFacts(),
            )
        )
        mocks["launch_robot_state_publisher"] = stack.enter_context(
            patch("simsentry.runner.launch_robot_state_publisher"),
        )
        mocks["send_nav_goal"] = stack.enter_context(
            patch(
                "simsentry.runner.send_nav_goal",
                return_value={
                    "status": "succeeded",
                    "duration_s": 5.0,
                    "raw_output": "",
                },
            ),
        )
        mocks["evaluate_gates"] = stack.enter_context(
            patch("simsentry.runner.evaluate_gates"),
        )
        mocks["evaluate_gates"].return_value = MagicMock(
            all_passed=True,
            summary="all passed",
        )

        mocks.get("_ensure_xvfb", MagicMock()).return_value = None
        # A bare MagicMock's poll() is not None, which reads as an exited process.
        mocks["launch_gazebo_headless"].return_value.poll.return_value = None
        mocks["launch_nav2"].return_value.poll.return_value = None
        mocks.get("wait_for_localization", MagicMock()).return_value = LocalizationWait(
            confirmed=True, timeout_s=30.0
        )

        return mocks

    def _make_nav_config(
        self,
        *,
        nav2_params: Path | None = None,
        behavior_tree: Path | None = None,
        config_dir: Path | None = None,
    ) -> ProjectConfig:
        cfg = ProjectConfig(
            navigation=NavigationConfig(
                nav2_params=nav2_params,
                behavior_tree=behavior_tree,
            ),
        )
        if config_dir is not None:
            cfg._config_dir = config_dir
        return cfg

    def _patch_no_overlay_profile(self, stack: contextlib.ExitStack) -> None:
        """Force the resolved RobotProfile to expose ``nav2_params_overlay=None``.

        Built-in TB3 profiles pick up a Pro Nav2 overlay through the
        discovery hook in :mod:`simsentry.robot_profile`. A test that
        asserts ``params_file`` is ``None`` needs a profile with no
        overlay, so that the runner does not merge one in.
        """
        from simsentry.robot_profile import (
            BUILTIN_ROBOT_PROFILES,
            RobotProfile,
        )

        tb3 = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        mock_resolve = stack.enter_context(patch("simsentry.runner.resolve_robot_profile"))
        mock_resolve.return_value = RobotProfile(
            **{**tb3.model_dump(), "nav2_params_overlay": None}
        )

    def test_runner_nav2_params_not_found(self, tmp_path: Path) -> None:
        cfg = self._make_nav_config(
            nav2_params=tmp_path / "missing_params.yaml",
            config_dir=tmp_path,
        )
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            self._enter_runner_mocks(stack)
            result = run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        assert result.status == "error"
        assert result.error_message is not None
        assert "nav2 params file not found" in result.error_message.lower()

    def test_runner_bt_xml_not_found(self, tmp_path: Path) -> None:
        cfg = self._make_nav_config(
            behavior_tree=tmp_path / "missing_bt.xml",
            config_dir=tmp_path,
        )
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            self._enter_runner_mocks(stack)
            result = run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        assert result.status == "error"
        assert result.error_message is not None
        assert "behavior tree file not found" in result.error_message.lower()

    def test_runner_nav2_params_wiring(self, tmp_path: Path) -> None:
        params_file = tmp_path / "custom_nav2_params.yaml"
        params_file.write_text("controller_server:\n")

        cfg = self._make_nav_config(
            nav2_params=params_file,
            config_dir=tmp_path,
        )
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            mocks = self._enter_runner_mocks(stack)
            run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        mock_launch = mocks["launch_nav2"]
        mock_launch.assert_called_once()
        _, kwargs = mock_launch.call_args
        assert kwargs.get("params_file") == params_file

    def test_runner_bt_xml_wiring(self, tmp_path: Path) -> None:
        bt_file = tmp_path / "custom_bt.xml"
        bt_file.write_text("<root/>")

        cfg = self._make_nav_config(
            behavior_tree=bt_file,
            config_dir=tmp_path,
        )
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            mocks = self._enter_runner_mocks(stack)
            self._patch_no_overlay_profile(stack)
            run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        mock_launch = mocks["launch_nav2"]
        mock_launch.assert_called_once()
        _, kwargs = mock_launch.call_args
        assert kwargs.get("bt_xml_file") == bt_file

    def test_runner_nav2_config_none_no_effect(self, tmp_path: Path) -> None:
        cfg = self._make_nav_config(config_dir=tmp_path)
        seed = _make_seed()

        with contextlib.ExitStack() as stack:
            mocks = self._enter_runner_mocks(stack)
            self._patch_no_overlay_profile(stack)
            run_scenario(
                seed,
                headless=True,
                work_dir=tmp_path,
                project_config=cfg,
            )

        mock_launch = mocks["launch_nav2"]
        mock_launch.assert_called_once()
        _, kwargs = mock_launch.call_args
        assert kwargs.get("params_file") is None
        assert kwargs.get("bt_xml_file") is None
