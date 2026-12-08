# SPDX-License-Identifier: MIT
"""Unit tests for simsentry.config: project configuration loader."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from simsentry.config import (
    ConfigLoadError,
    NavigationConfig,
    ProjectConfig,
    ProjectConfigTransfer,
    RobotConfig,
    _DISCOVERY_FILENAMES,
    load_config,
)
from simsentry.robot_outline import ScanOffset


@pytest.fixture()
def minimal_yaml(tmp_path: Path) -> Path:
    """Write a minimal config file with only robot.model set."""
    cfg = tmp_path / "simsentry.yaml"
    cfg.write_text("robot:\n  model: turtlebot3_burger\n", encoding="utf-8")
    return cfg


@pytest.fixture()
def full_yaml(tmp_path: Path) -> Path:
    """Write a config file with every field populated."""
    data = {
        "version": 1,
        "robot": {
            "model": "custom",
            "urdf_path": "robots/my_robot.urdf",
            "sdf_path": "robots/my_robot.sdf",
        },
        "navigation": {
            "nav2_params": "nav2/params.yaml",
            "behavior_tree": "nav2/bt.xml",
            "keepout_filter": False,
        },
        "engine": "isaac",
        "headless": False,
        "timeout": 120,
        "report_dir": "./reports",
        "report_format": "json",
    }
    cfg = tmp_path / "simsentry.yaml"
    cfg.write_text(yaml.dump(data), encoding="utf-8")
    return cfg


class TestDefaultConfig:
    """Loading with no config file should produce hardcoded defaults."""

    def test_default_fields(self) -> None:
        cfg = load_config(search_dirs=[])
        assert cfg.version == 1
        assert cfg.robot.model == "turtlebot3_waffle"
        assert cfg.robot.urdf_path is None
        assert cfg.robot.sdf_path is None
        assert cfg.robot.spawn_z_offset is None
        assert cfg.navigation.nav2_params is None
        assert cfg.navigation.behavior_tree is None
        assert cfg.navigation.keepout_filter is True
        assert cfg.engine == "gazebo"
        assert cfg.headless is True
        assert cfg.timeout is None
        assert cfg.report_dir == Path("./output")
        assert cfg.report_format == "junit"
        assert cfg.parallel == 1
        assert cfg.reps == 1

    def test_version_is_one(self) -> None:
        cfg = load_config(search_dirs=[])
        assert cfg.version == 1


class TestMinimalConfig:
    """A config with only robot.model should default everything else."""

    def test_only_model_set(self, minimal_yaml: Path) -> None:
        cfg = load_config(config_path=minimal_yaml)
        assert cfg.robot.model == "turtlebot3_burger"
        # All other fields keep defaults.
        assert cfg.version == 1
        assert cfg.engine == "gazebo"
        assert cfg.headless is True
        assert cfg.timeout is None
        assert cfg.report_dir == Path("./output")
        assert cfg.report_format == "junit"
        assert cfg.parallel == 1
        assert cfg.reps == 1
        assert cfg.navigation.nav2_params is None

    def test_parallel_loaded_from_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("parallel: 4\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.parallel == 4

    def test_reps_loaded_from_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("reps: 3\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.reps == 3

    @pytest.mark.parametrize("value", [0, -1])
    def test_parallel_below_one_rejected_at_model(self, value: int) -> None:
        """Reject the value at the model, not just at the CLI, so any caller is guarded."""
        with pytest.raises(ValidationError):
            ProjectConfig(parallel=value)

    @pytest.mark.parametrize("value", [0, -1])
    def test_reps_below_one_rejected_at_model(self, value: int) -> None:
        with pytest.raises(ValidationError):
            ProjectConfig(reps=value)

    def test_parallel_zero_yaml_surfaces_as_config_load_error(
        self,
        tmp_path: Path,
    ) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("parallel: 0\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError):
            load_config(config_path=cfg_file)

    def test_reps_zero_yaml_surfaces_as_config_load_error(
        self,
        tmp_path: Path,
    ) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("reps: 0\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError):
            load_config(config_path=cfg_file)

    def test_defaults_have_no_config_source(self) -> None:
        """Report no config source when the values come from built-in defaults.

        The run path reads that as permission to pick a default robot.
        """
        assert ProjectConfig().has_config_source() is False

    def test_loaded_config_reports_source(self, minimal_yaml: Path) -> None:
        cfg = load_config(config_path=minimal_yaml)
        assert cfg.has_config_source() is True

    def test_empty_file_still_counts_as_a_config_source(
        self,
        tmp_path: Path,
    ) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.has_config_source() is True


class TestFullConfig:
    """A config with every field populated."""

    def test_all_fields(self, full_yaml: Path) -> None:
        cfg = load_config(config_path=full_yaml)
        assert cfg.version == 1
        assert cfg.robot.model == "custom"
        assert cfg.robot.urdf_path == Path("robots/my_robot.urdf")
        assert cfg.robot.sdf_path == Path("robots/my_robot.sdf")
        assert cfg.navigation.nav2_params == Path("nav2/params.yaml")
        assert cfg.navigation.behavior_tree == Path("nav2/bt.xml")
        assert cfg.navigation.keepout_filter is False
        assert cfg.engine == "isaac"
        assert cfg.headless is False
        assert cfg.timeout == 120
        assert cfg.report_dir == Path("./reports")
        assert cfg.report_format == "json"


class TestPathResolution:
    """ProjectConfig.resolve_path() behavior."""

    def test_none_returns_none(self) -> None:
        cfg = ProjectConfig()
        assert cfg.resolve_path(None) is None

    def test_absolute_path_unchanged(self) -> None:
        cfg = ProjectConfig()
        absolute = Path("/opt/robot/model.urdf")
        assert cfg.resolve_path(absolute) == absolute

    def test_relative_path_resolved_against_config_dir(self, tmp_path: Path) -> None:
        cfg = ProjectConfig()
        cfg._config_dir = tmp_path / "project"
        resolved = cfg.resolve_path(Path("robots/bot.urdf"))
        assert resolved == tmp_path / "project" / "robots" / "bot.urdf"

    def test_config_dir_set_from_file(self, minimal_yaml: Path) -> None:
        cfg = load_config(config_path=minimal_yaml)
        assert cfg._config_dir == minimal_yaml.resolve().parent


class TestDiscovery:
    """Config file discovery and precedence."""

    def test_explicit_path_wins_over_cwd(self, tmp_path: Path) -> None:
        """Explicit --config should be used even if CWD has a file."""
        cwd_file = tmp_path / "simsentry.yaml"
        cwd_file.write_text("engine: gazebo\n", encoding="utf-8")

        explicit = tmp_path / "custom.yaml"
        explicit.write_text("engine: isaac\n", encoding="utf-8")

        cfg = load_config(config_path=explicit, search_dirs=[tmp_path])
        assert cfg.engine == "isaac"

    def test_cwd_yaml_discovered(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("engine: isaac\n", encoding="utf-8")

        cfg = load_config(search_dirs=[tmp_path])
        assert cfg.engine == "isaac"

    def test_yml_extension_discovered(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yml"
        cfg_file.write_text("engine: isaac\n", encoding="utf-8")

        cfg = load_config(search_dirs=[tmp_path])
        assert cfg.engine == "isaac"

    def test_yaml_preferred_over_yml(self, tmp_path: Path) -> None:
        """When both .yaml and .yml exist, .yaml wins."""
        (tmp_path / "simsentry.yaml").write_text("engine: gazebo\n", encoding="utf-8")
        (tmp_path / "simsentry.yml").write_text("engine: isaac\n", encoding="utf-8")

        cfg = load_config(search_dirs=[tmp_path])
        assert cfg.engine == "gazebo"

    def test_discovery_filenames_constant(self) -> None:
        assert _DISCOVERY_FILENAMES == ["simsentry.yaml", "simsentry.yml"]


class TestSimsentryConfigEnv:
    """``SIMSENTRY_CONFIG`` environment-variable discovery."""

    def test_env_var_loaded_when_no_explicit_path(self, tmp_path: Path, monkeypatch) -> None:
        cfg_file = tmp_path / "byos.yaml"
        cfg_file.write_text("engine: isaac\n", encoding="utf-8")
        monkeypatch.setenv("SIMSENTRY_CONFIG", str(cfg_file))

        cfg = load_config()
        assert cfg.engine == "isaac"

    def test_explicit_path_wins_over_env_var(self, tmp_path: Path, monkeypatch) -> None:
        env_file = tmp_path / "env.yaml"
        env_file.write_text("engine: isaac\n", encoding="utf-8")
        explicit = tmp_path / "explicit.yaml"
        explicit.write_text("engine: gazebo\n", encoding="utf-8")
        monkeypatch.setenv("SIMSENTRY_CONFIG", str(env_file))

        cfg = load_config(config_path=explicit)
        assert cfg.engine == "gazebo"

    def test_env_var_missing_file_raises(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("SIMSENTRY_CONFIG", str(tmp_path / "does_not_exist.yaml"))
        with pytest.raises(FileNotFoundError, match="SIMSENTRY_CONFIG"):
            load_config()


class TestErrors:
    """Invalid input should produce clear errors."""

    def test_explicit_path_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.yaml"
        with pytest.raises(FileNotFoundError):
            load_config(config_path=missing)

    def test_invalid_yaml_raises_config_load_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text("{{not: valid: yaml::", encoding="utf-8")
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert exc_info.value.path == bad
        assert "YAML" in exc_info.value.reason

    def test_unknown_keys_raise_config_load_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text("bogus_key: 42\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert exc_info.value.path == bad

    def test_unknown_robot_key_raises_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text("robot:\n  model: waffle\n  wheels: 4\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError):
            load_config(config_path=bad)

    def test_invalid_field_type_raises_config_load_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text("version: not_an_int\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert exc_info.value.path == bad


class TestEmptyFile:
    """An empty YAML file should produce defaults with a WARNING."""

    def test_empty_file_returns_defaults(self, tmp_path: Path) -> None:
        empty = tmp_path / "simsentry.yaml"
        empty.write_text("", encoding="utf-8")
        cfg = load_config(config_path=empty)
        assert cfg.version == 1
        assert cfg.robot.model == "turtlebot3_waffle"
        assert cfg.engine == "gazebo"

    def test_empty_file_logs_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        empty = tmp_path / "simsentry.yaml"
        empty.write_text("", encoding="utf-8")
        target = logging.getLogger("simsentry.config")
        target.addHandler(caplog.handler)
        caplog.handler.setLevel(logging.WARNING)
        try:
            load_config(config_path=empty)
        finally:
            target.removeHandler(caplog.handler)
        assert any("empty" in r.message.lower() for r in caplog.records)

    def test_empty_file_config_dir_set(self, tmp_path: Path) -> None:
        empty = tmp_path / "simsentry.yaml"
        empty.write_text("", encoding="utf-8")
        cfg = load_config(config_path=empty)
        assert cfg._config_dir == empty.resolve().parent


class TestVersionField:
    """Version handling: defaults, wrong type."""

    def test_missing_version_defaults_to_one(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("engine: gazebo\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.version == 1

    def test_wrong_version_type_raises_error(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("version: two\n", encoding="utf-8")
        with pytest.raises(ConfigLoadError):
            load_config(config_path=cfg_file)


class TestExtraForbid:
    """All models reject unknown fields."""

    def test_project_config_forbids_extra(self) -> None:
        with pytest.raises(Exception):
            ProjectConfig(unknown_field="oops")

    def test_robot_config_forbids_extra(self) -> None:
        with pytest.raises(Exception):
            RobotConfig(unknown_field="oops")

    def test_navigation_config_forbids_extra(self) -> None:
        with pytest.raises(Exception):
            NavigationConfig(unknown_field="oops")


class TestNullSubModels:
    """YAML bare keys (``navigation:`` with no value) parse as None.

    The ``_coerce_none_to_default`` validator should convert None to an
    empty dict so that sub-model defaults apply.
    """

    def test_navigation_null_produces_default(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("version: 1\nnavigation:\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.navigation.nav2_params is None

    def test_robot_null_produces_default(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("version: 1\nrobot:\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.model == "turtlebot3_waffle"

    def test_navigation_empty_dict_still_works(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text("version: 1\nnavigation: {}\n", encoding="utf-8")
        cfg = load_config(config_path=cfg_file)
        assert cfg.navigation.nav2_params is None


class TestBYOSRobotFields:
    """Custom-robot profile fields on RobotConfig.

    The fields are accepted only when ``robot.model == "custom"``. Setting
    one on a built-in model is a ConfigLoadError.
    """

    def test_isaac_usd_path_defaults_to_none(self) -> None:
        assert ProjectConfig().robot.isaac_usd_path is None

    def test_custom_model_accepts_byos_fields(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n"
            "  model: custom\n"
            "  urdf_path: ./robots/x.urdf\n"
            "  isaac_usd_path: ./robots/x.usda\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.model == "custom"
        assert cfg.robot.isaac_usd_path == "./robots/x.usda"

    def test_builtin_model_rejects_isaac_usd_path(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: turtlebot3_burger\n  isaac_usd_path: ./robots/x.usda\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert "isaac_usd_path" in exc_info.value.reason
        assert "Fields set that need model 'custom': ['isaac_usd_path']" in exc_info.value.reason

    def test_drive_preflight_defaults_to_true(self) -> None:
        assert ProjectConfig().robot.drive_preflight is True

    def test_custom_model_accepts_drive_preflight_off(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: custom\n  urdf_path: ./robots/x.urdf\n  drive_preflight: false\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.drive_preflight is False

    def test_builtin_model_rejects_drive_preflight_off(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: turtlebot3_waffle\n  drive_preflight: false\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert "drive_preflight" in exc_info.value.reason

    def test_builtin_model_with_default_drive_preflight_ok(self, tmp_path: Path) -> None:
        """An explicit ``true`` on a built-in model is a no-op (the default)."""
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: turtlebot3_waffle\n  drive_preflight: true\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.drive_preflight is True

    def test_base_frame_defaults_to_base_link(self) -> None:
        assert ProjectConfig().robot.base_frame == "base_link"

    def test_custom_model_accepts_base_frame(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n"
            "  model: custom\n"
            "  isaac_usd_path: ./robots/x.usda\n"
            "  base_frame: base_footprint\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.base_frame == "base_footprint"

    @pytest.mark.parametrize("value", ['""', "/World/robot/base_link", "robot/base_link"])
    def test_base_frame_must_be_a_leaf_prim_name(self, tmp_path: Path, value: str) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            f"robot:\n  model: custom\n  isaac_usd_path: ./robots/x.usda\n  base_frame: {value}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert "base_frame" in exc_info.value.reason

    def test_builtin_model_rejects_non_default_base_frame(self, tmp_path: Path) -> None:
        """A built-in profile names its own frame; a differing value is a config error."""
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: turtlebot3_waffle\n  base_frame: base_footprint\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError) as exc_info:
            load_config(config_path=bad)
        assert "base_frame" in exc_info.value.reason

    def test_builtin_model_with_default_base_frame_ok(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: turtlebot3_waffle\n  base_frame: base_link\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.base_frame == "base_link"

    def test_extra_field_still_rejected(self, tmp_path: Path) -> None:
        """extra=forbid still rejects a field the model does not define."""
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: custom\n  not_a_real_field: 1\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError):
            load_config(config_path=bad)


class TestSpawnZOffset:
    """``robot.spawn_z_offset``: the explicit Gazebo spawn-height override."""

    def test_loaded_from_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: custom\n  urdf_path: ./r.urdf\n  spawn_z_offset: 0.15\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.spawn_z_offset == 0.15

    def test_negative_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: custom\n  urdf_path: ./r.urdf\n  spawn_z_offset: -0.05\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError):
            load_config(config_path=bad)

    def test_allowed_on_builtin_model(self, tmp_path: Path) -> None:
        """The offset applies to built-in models too, like contact_exclude_links.

        The BYOS-only fields do not.
        """
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: turtlebot3_waffle\n  spawn_z_offset: 0.02\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.spawn_z_offset == 0.02


class TestRobotOutlineFields:
    """``robot.footprint`` and ``robot.scan_offset``: the outline overrides."""

    def test_loaded_from_yaml_on_any_model(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "simsentry.yaml"
        cfg_file.write_text(
            "robot:\n  model: turtlebot3_waffle\n"
            "  footprint: [[0.3, 0.2], [0.3, -0.2], [-0.3, -0.2], [-0.3, 0.2]]\n"
            "  scan_offset: {x: 0.1, y: -0.02, yaw: 3.1416}\n",
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file)
        assert cfg.robot.footprint == [(0.3, 0.2), (0.3, -0.2), (-0.3, -0.2), (-0.3, 0.2)]
        assert cfg.robot.scan_offset == ScanOffset(x=0.1, y=-0.02, yaw=3.1416)

    def test_defaults_are_unset(self) -> None:
        cfg = ProjectConfig()
        assert cfg.robot.footprint is None
        assert cfg.robot.scan_offset is None

    @pytest.mark.parametrize(
        ("footprint", "reason"),
        [
            ("[[0, 0], [1, 0]]", "at least 3"),
            ("[[0, 0], [1, 0], [2, 0]]", "no area"),
        ],
    )
    def test_bad_footprint_rejected(self, tmp_path: Path, footprint: str, reason: str) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            f"robot:\n  model: turtlebot3_waffle\n  footprint: {footprint}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError, match=reason):
            load_config(config_path=bad)

    def test_scan_offset_unknown_key_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "simsentry.yaml"
        bad.write_text(
            "robot:\n  model: turtlebot3_waffle\n  scan_offset: {x: 0, y: 0, z: 0.2}\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigLoadError):
            load_config(config_path=bad)


def _write_cfg(tmp_path: Path, body: str) -> Path:
    cfg_file = tmp_path / "simsentry.yaml"
    cfg_file.write_text(body, encoding="utf-8")
    return cfg_file


class TestSiteConfig:
    """``site:`` holds the facility's speed policy."""

    def test_site_block_loads(self, tmp_path: Path) -> None:
        cfg = load_config(
            config_path=_write_cfg(
                tmp_path,
                "robot:\n  model: turtlebot3_waffle\n"
                "site:\n  speed_limit_mps: 1.5\n"
                "  speed_zone_limits_mps:\n    pedestrian_crossing: 0.5\n    ramp: 0.8\n"
                "  min_clearance_m: 0.4\n",
            )
        )
        assert cfg.site.speed_limit_mps == 1.5
        assert cfg.site.speed_zone_limits_mps == {"pedestrian_crossing": 0.5, "ramp": 0.8}
        assert cfg.site.min_clearance_m == 0.4
        assert cfg.site.is_empty() is False

    def test_a_clearance_floor_alone_is_a_policy(self, tmp_path: Path) -> None:
        cfg = load_config(config_path=_write_cfg(tmp_path, "site:\n  min_clearance_m: 0.5\n"))
        assert cfg.site.speed_limit_mps is None
        assert cfg.site.min_clearance_m == 0.5
        assert cfg.site.is_empty() is False

    def test_clearance_floor_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigLoadError, match="min_clearance_m"):
            load_config(config_path=_write_cfg(tmp_path, "site:\n  min_clearance_m: 0\n"))

    def test_absent_and_bare_site_blocks_are_empty(self, tmp_path: Path) -> None:
        assert ProjectConfig().site.is_empty() is True
        cfg = load_config(config_path=_write_cfg(tmp_path, "robot:\n  model: custom\nsite:\n"))
        assert cfg.site.is_empty() is True

    def test_unknown_zone_class_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigLoadError, match="speed_zone_limits_mps"):
            load_config(
                config_path=_write_cfg(
                    tmp_path, "site:\n  speed_zone_limits_mps:\n    crosswalk: 0.5\n"
                )
            )

    @pytest.mark.parametrize(
        "body",
        [
            "site:\n  speed_limit_mps: 2.5\n",
            "site:\n  speed_limit_mps: 0\n",
            "site:\n  speed_zone_limits_mps:\n    ramp: 2.5\n",
            "site:\n  speed_zone_limits_mps:\n    ramp: 0\n",
        ],
    )
    def test_limits_outside_the_mask_range_rejected(self, tmp_path: Path, body: str) -> None:
        with pytest.raises(ConfigLoadError):
            load_config(config_path=_write_cfg(tmp_path, body))

    def test_extra_key_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigLoadError, match="speed_limit"):
            load_config(config_path=_write_cfg(tmp_path, "site:\n  speed_limit: 1.0\n"))


class TestRobotTopSpeed:
    """``robot.top_speed_mps`` says how fast the robot can go, on any model."""

    def test_allowed_on_builtin_model(self, tmp_path: Path) -> None:
        cfg = load_config(
            config_path=_write_cfg(
                tmp_path, "robot:\n  model: turtlebot3_waffle\n  top_speed_mps: 1.5\n"
            )
        )
        assert cfg.robot.top_speed_mps == 1.5

    def test_defaults_to_unknown(self) -> None:
        assert ProjectConfig().robot.top_speed_mps is None

    def test_non_positive_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigLoadError):
            load_config(
                config_path=_write_cfg(
                    tmp_path, "robot:\n  model: turtlebot3_waffle\n  top_speed_mps: 0\n"
                )
            )


class TestSpeedFilterFlag:
    def test_defaults_on(self) -> None:
        assert ProjectConfig().navigation.speed_filter is True

    def test_opt_out_loads(self, tmp_path: Path) -> None:
        cfg = load_config(
            config_path=_write_cfg(
                tmp_path, "robot:\n  model: turtlebot3_waffle\nnavigation:\n  speed_filter: false\n"
            )
        )
        assert cfg.navigation.speed_filter is False


class TestProjectConfigTransfer:
    """A config crosses a process boundary with its path-resolution context."""

    def test_round_trip_keeps_config_dir_and_source(self, full_yaml: Path) -> None:
        cfg = load_config(config_path=full_yaml)
        transfer = ProjectConfigTransfer.model_validate_json(
            ProjectConfigTransfer.of(cfg).model_dump_json()
        )
        restored = transfer.restore()

        assert restored.robot.model == cfg.robot.model
        assert restored.has_config_source()
        assert restored.resolve_path(restored.robot.urdf_path) == cfg.resolve_path(
            cfg.robot.urdf_path
        )
        assert restored.resolve_path(restored.robot.urdf_path).is_absolute()

    def test_defaults_carry_no_source(self) -> None:
        cfg = ProjectConfig()
        restored = ProjectConfigTransfer.of(cfg).restore()

        assert not restored.has_config_source()
        assert restored.resolve_path(Path("nav2/params.yaml")) == cfg.resolve_path(
            Path("nav2/params.yaml")
        )

    def test_rejects_unknown_fields(self) -> None:
        with pytest.raises(ValidationError):
            ProjectConfigTransfer.model_validate(
                {"config": {}, "config_dir": "/tmp", "source_path": None, "extra": 1}
            )
