# SPDX-License-Identifier: MIT
"""Unit tests for simsentry.robot_profile: typed per-robot descriptor."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from pydantic import ValidationError

from simsentry.adapters.gazebo import remove_sensors, set_friction_directions, set_link_inertials
from simsentry.collision_mesh import (
    MissingMeshError,
    UnreadableMesh,
    UnreadableMeshError,
    UrlReference,
    UrlReferenceError,
)
from simsentry.config import ProjectConfig, RobotConfig
from simsentry.robot_outline import (
    OUTLINE_SOURCE_CONFIG,
    OUTLINE_SOURCE_PROFILE,
    OUTLINE_SOURCE_URDF,
    OUTLINE_SOURCE_USD,
    LowScan,
    RobotOutline,
    ScanOffset,
    derive_urdf_outline,
)
from simsentry.worlds.route_model import costmap_nearest_center_m
from simsentry.robot_profile import (
    BUILTIN_ROBOT_PROFILES,
    CollisionConfig,
    GazeboAssetConfig,
    IsaacAssetConfig,
    IsaacLowLidar,
    LinkInertial,
    RobotProfile,
    _get_extension_profiles,
    _tb3_gazebo_sdf_path,
    _tb3_gazebo_urdf_path,
    combine_mesh_refusals,
    materialize_custom_profile,
    resolve_robot_outline,
    resolve_robot_profile,
    robot_engines,
)


_DIFFBOT_URDF = Path(__file__).resolve().parent / "fixtures" / "robots" / "test_diffbot.urdf"
_SQUARE = [(0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5)]


class TestExtraForbid:
    """Every sub-model rejects unknown fields."""

    def test_isaac_asset_config_forbids_extra(self) -> None:
        with pytest.raises(ValidationError):
            IsaacAssetConfig(
                usd_url_or_path="/foo.usd",
                rogue="oops",
            )

    def test_gazebo_asset_config_forbids_extra(self) -> None:
        with pytest.raises(ValidationError):
            GazeboAssetConfig(
                sdf_path=Path("/foo.sdf"),
                urdf_path=Path("/foo.urdf"),
                rogue="oops",
            )

    def test_collision_config_forbids_extra(self) -> None:
        with pytest.raises(ValidationError):
            CollisionConfig(rogue="oops")

    def test_robot_profile_forbids_extra(self) -> None:
        with pytest.raises(ValidationError):
            RobotProfile(model_name="x", rogue="oops")


class TestLowScan:
    _SCAN = LowScan(
        topic="/scan_low",
        origin=ScanOffset(x=0.25, y=0.0, frame="low_lidar"),
    )
    _LIDAR = IsaacLowLidar(usd_path="/lidar.usd", height_m=0.15, min_echo_distance_m=0.05)

    def test_a_low_lidar_needs_the_scan_it_publishes(self) -> None:
        asset = IsaacAssetConfig(usd_url_or_path="/robot.usd", low_lidar=self._LIDAR)
        with pytest.raises(ValidationError, match="low_lidar needs low_scan"):
            RobotProfile(model_name="r", isaac_asset=asset)
        profile = RobotProfile(model_name="r", isaac_asset=asset, low_scan=self._SCAN)
        assert profile.low_scan == self._SCAN

    def test_the_builtin_robots_have_none(self) -> None:
        for profile in BUILTIN_ROBOT_PROFILES.values():
            assert profile.low_scan is None
            assert profile.isaac_asset is None or profile.isaac_asset.low_lidar is None


class TestDefaults:
    def test_isaac_asset_config_defaults(self) -> None:
        asset = IsaacAssetConfig(usd_url_or_path="/foo.usd")
        assert asset.camera_helper_paths == ()
        assert asset.action_graph_path is None
        assert asset.chassis_link_name == "base_link"
        assert asset.base_frame == "base_link"
        assert asset.drive_speed_cap_mps is None

    @pytest.mark.parametrize("bad", [0.0, -0.26])
    def test_isaac_asset_drive_speed_cap_rejects_non_positive(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            IsaacAssetConfig(usd_url_or_path="/foo.usd", drive_speed_cap_mps=bad)

    def test_collision_config_defaults(self) -> None:
        collision = CollisionConfig()
        assert collision.exclude_links == []
        assert collision.contact_force_threshold_n == 1.0

    def test_robot_profile_defaults(self) -> None:
        prof = RobotProfile(model_name="bare_minimum")
        assert prof.isaac_asset is None
        assert prof.gazebo_asset is None
        assert prof.collision == CollisionConfig()
        assert prof.nav2_params_overlay is None
        assert prof.isaac_nav2_params_overlay is None


class TestCollisionThreshold:
    """contact_force_threshold_n: the Isaac PhysX recorder's collision cutoff."""

    def test_default_is_one_newton(self) -> None:
        assert CollisionConfig().contact_force_threshold_n == 1.0

    def test_custom_value_accepted(self) -> None:
        cfg = CollisionConfig(contact_force_threshold_n=7.5)
        assert cfg.contact_force_threshold_n == 7.5

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_non_positive_rejected(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            CollisionConfig(contact_force_threshold_n=bad)


_TB3_OVERLAY_NAMES = {
    "turtlebot3_waffle": "turtlebot3.yaml",
    "turtlebot3_burger": "turtlebot3_burger.yaml",
}
_TB3_ISAAC_OVERLAY_NAMES = {
    "turtlebot3_waffle": "turtlebot3_isaac.yaml",
    "turtlebot3_burger": "turtlebot3_burger_isaac.yaml",
}


class TestBuiltinProfiles:
    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_present(self, name: str) -> None:
        assert name in BUILTIN_ROBOT_PROFILES
        prof = BUILTIN_ROBOT_PROFILES[name]
        assert prof.model_name == name

    @pytest.mark.parametrize(
        ("name", "expected_top_speed"),
        [("turtlebot3_waffle", 0.26), ("turtlebot3_burger", 0.22)],
    )
    def test_builtin_top_speed_matches_stock_nav2_cap(
        self, name: str, expected_top_speed: float
    ) -> None:
        assert BUILTIN_ROBOT_PROFILES[name].top_speed_mps == pytest.approx(expected_top_speed)

    @pytest.mark.parametrize(
        ("name", "extent", "scan_x"),
        [
            ("turtlebot3_waffle", (0.27, 0.306), -0.064),
            ("turtlebot3_burger", (0.1411, 0.178), -0.032),
        ],
    )
    def test_builtin_outline_pinned(
        self, name: str, extent: tuple[float, float], scan_x: float
    ) -> None:
        outline = BUILTIN_ROBOT_PROFILES[name].outline
        assert outline is not None
        assert outline.footprint_source == OUTLINE_SOURCE_PROFILE
        assert outline.extent_m() == pytest.approx(extent, abs=1e-3)
        assert outline.scan_offset == ScanOffset(x=scan_x, y=0.0, yaw=0.0, frame="base_scan")
        assert outline.scan_offset_source == OUTLINE_SOURCE_PROFILE

    def test_waffle_bounding_radius_is_corner_to_corner(self) -> None:
        outline = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline
        assert outline is not None
        assert outline.bounding_radius_m() == pytest.approx(0.2377, abs=1e-3)

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_outline_matches_installed_urdf(self, name: str, tmp_path: Path) -> None:
        """The pinned constants equal what the parser reads from the installed URDF."""
        urdf = _tb3_gazebo_urdf_path(name)
        if not urdf.is_file():
            pytest.skip(f"{urdf} is not installed")
        # The packaged description keeps xacro's ${namespace} in link names
        # despite the .urdf suffix; a run flattens it, and its default is empty.
        flattened = tmp_path / urdf.name
        flattened.write_text(
            urdf.read_text(encoding="utf-8").replace("${namespace}", ""), encoding="utf-8"
        )
        derived = derive_urdf_outline(flattened)
        pinned = BUILTIN_ROBOT_PROFILES[name].outline
        assert derived is not None
        assert pinned is not None
        assert derived.extent_m() == pytest.approx(pinned.extent_m(), abs=1e-3)
        assert derived.bounding_radius_m() == pytest.approx(pinned.bounding_radius_m(), abs=1e-3)
        assert derived.scan_offset is not None
        assert pinned.scan_offset is not None
        assert derived.scan_offset.x == pytest.approx(pinned.scan_offset.x, abs=1e-3)
        assert derived.scan_offset.y == pytest.approx(pinned.scan_offset.y, abs=1e-3)
        assert derived.scan_offset.frame == pinned.scan_offset.frame

    def test_top_speed_defaults_to_none_and_rejects_non_positive(self) -> None:
        prof = RobotProfile(model_name="bare")
        assert prof.top_speed_mps is None
        with pytest.raises(ValidationError):
            RobotProfile(model_name="bare", top_speed_mps=0.0)

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_has_gazebo_paths(self, name: str) -> None:
        prof = BUILTIN_ROBOT_PROFILES[name]
        assert prof.gazebo_asset is not None
        # The stock TB3 install paths under the ROS share directory.
        assert prof.gazebo_asset.sdf_path == Path(
            f"/opt/ros/humble/share/turtlebot3_gazebo/models/{name}/model.sdf"
        )
        assert prof.gazebo_asset.urdf_path == Path(
            f"/opt/ros/humble/share/turtlebot3_description/urdf/{name}.urdf"
        )
        # Each TB3 variant ships a packaged Nav2 overlay whose inflation, obstacle
        # range and goal acceptance match the Isaac overlay, so both engines route
        # and accept goals alike. The Isaac overlay lives in a separate field.
        assert prof.nav2_params_overlay is not None
        assert prof.nav2_params_overlay.name == _TB3_OVERLAY_NAMES[name]
        assert prof.nav2_params_overlay.is_file()

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_overlay_carries_shared_tune_values(self, name: str) -> None:
        """The packaged overlay holds the shared costmap and acceptance values.

        The Pro side tests that the Isaac overlay matches. This test covers
        the free half on its own CI.
        """
        import yaml

        prof = BUILTIN_ROBOT_PROFILES[name]
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        for scope in ("local_costmap", "global_costmap"):
            params = data[scope][scope]["ros__parameters"]
            layer = params["inflation_layer"]
            assert set(layer) == {"cost_scaling_factor", "inflation_radius"}
            assert layer["cost_scaling_factor"] == 3.0
            assert layer["inflation_radius"] == pytest.approx(params["robot_radius"] + 0.16)
        checker = data["controller_server"]["ros__parameters"]["general_goal_checker"]
        assert checker == {"xy_goal_tolerance": 0.25, "yaw_goal_tolerance": 0.5}

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_overlay_marks_obstacles_out_to_the_clearing_range(self, name: str) -> None:
        """Both costmaps mark obstacles out to 3.0 m, stock's clearing range, and their layers set no key but that and inf_is_valid.

        At stock's 2.5 m an unmapped obstacle 2.5 to 3.0 m away is cleared and not marked
        again until it is within 2.5 m. The planner then keeps finding a route through it.
        """
        import yaml

        prof = BUILTIN_ROBOT_PROFILES[name]
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        for scope, layer in (
            ("local_costmap", "voxel_layer"),
            ("global_costmap", "obstacle_layer"),
        ):
            assert data[scope][scope]["ros__parameters"][layer] == {
                "scan": {"obstacle_max_range": 3.0, "inf_is_valid": True}
            }

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_overlay_weights_dwb_path_over_goal(self, name: str) -> None:
        """The packaged overlay must halve DWB's goal critics, set its minimum speeds and leave its path critics at stock.

        Raised path critics tighten the line at every corner and gap, and
        cost clearance on the margin seeds, so the block holds the two goal
        keys, the two minimum speeds and no path critic key. With no
        minimum speed the slowest turn in place can be the cheapest
        trajectory beside a body. The burger's block also holds its two
        velocity caps.
        """
        import yaml

        prof = BUILTIN_ROBOT_PROFILES[name]
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        follow_path = data["controller_server"]["ros__parameters"]["FollowPath"]
        expected = {
            "GoalDist.scale": 12.0,
            "GoalAlign.scale": 12.0,
            "min_speed_xy": 0.05,
            "min_speed_theta": 0.32,
        }
        if name == "turtlebot3_burger":
            expected.update({"max_vel_x": 0.22, "max_speed_xy": 0.22})
        assert follow_path == expected

    def test_burger_overlay_caps_nav2_at_its_rated_speed(self) -> None:
        """The burger's overlay caps DWB and the velocity smoother at the profile's 0.22 m/s."""
        import yaml

        prof = BUILTIN_ROBOT_PROFILES["turtlebot3_burger"]
        assert prof.top_speed_mps == 0.22
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        follow_path = data["controller_server"]["ros__parameters"]["FollowPath"]
        assert follow_path["max_vel_x"] == follow_path["max_speed_xy"] == prof.top_speed_mps
        smoother = data["velocity_smoother"]["ros__parameters"]
        assert smoother == {
            "max_velocity": [prof.top_speed_mps, 0.0, 1.0],
            "min_velocity": [-prof.top_speed_mps, 0.0, -1.0],
        }

    def test_burger_overlay_is_the_waffle_tune_with_its_own_caps(self) -> None:
        """Apart from its velocity caps, robot_radius and inflation_radius the burger's overlay equals the waffle's key for key."""
        import yaml

        burger = yaml.safe_load(
            BUILTIN_ROBOT_PROFILES["turtlebot3_burger"].nav2_params_overlay.read_text(
                encoding="utf-8"
            )
        )
        waffle = yaml.safe_load(
            BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].nav2_params_overlay.read_text(
                encoding="utf-8"
            )
        )
        follow_path = burger["controller_server"]["ros__parameters"]["FollowPath"]
        del follow_path["max_vel_x"], follow_path["max_speed_xy"]
        del burger["velocity_smoother"]
        for overlay in (burger, waffle):
            for scope in ("local_costmap", "global_costmap"):
                params = overlay[scope][scope]["ros__parameters"]
                del params["robot_radius"], params["inflation_layer"]["inflation_radius"]
        assert burger == waffle
        assert "velocity_smoother" not in waffle

    @pytest.mark.parametrize(
        ("name", "radius_m"), [("turtlebot3_waffle", 0.38), ("turtlebot3_burger", 0.28)]
    )
    def test_builtin_overlay_robot_radius_keeps_the_center_off_obstacles(
        self, name: str, radius_m: float
    ) -> None:
        """The nearest costmap cell the robot's center can reach is at least 0.15 m beyond the outline."""
        import yaml

        prof = BUILTIN_ROBOT_PROFILES[name]
        assert prof.outline is not None
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        for scope in ("local_costmap", "global_costmap"):
            assert data[scope][scope]["ros__parameters"]["robot_radius"] == radius_m
        margin_m = costmap_nearest_center_m(radius_m) - prof.outline.bounding_radius_m()
        assert margin_m >= 0.15

    def test_stock_robot_radius_leaves_a_turning_waffle_a_hundredth_of_a_meter(self) -> None:
        """Stock's 0.22 m lets the waffle's center reach a cell 0.25 m from an obstacle."""
        outline = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].outline
        assert outline is not None
        assert costmap_nearest_center_m(0.22) == pytest.approx(0.25)
        assert 0.25 - outline.bounding_radius_m() == pytest.approx(0.012, abs=0.001)

    def test_waffle_overlay_passes_the_costmap_outline_check(self) -> None:
        """The doctor check finds no costmap circle smaller than the waffle's outline."""
        import yaml

        from simsentry.doctor import _check_costmap_outline

        prof = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        findings = _check_costmap_outline(data, prof.outline)
        assert [(f.check, f.level) for f in findings] == [("nav2-robot-radius", "info")] * 2

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_overlay_narrows_amcl_motion_noise(self, name: str) -> None:
        """The packaged overlay sets AMCL's four motion noise values to 0.001 and nothing else in its block."""
        import yaml

        prof = BUILTIN_ROBOT_PROFILES[name]
        data = yaml.safe_load(prof.nav2_params_overlay.read_text(encoding="utf-8"))
        assert data["amcl"] == {
            "ros__parameters": {"alpha1": 0.001, "alpha2": 0.001, "alpha3": 0.001, "alpha4": 0.001}
        }

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_isaac_asset_is_pro_shipped_usd(self, name: str) -> None:
        """TB3 maps to the Pro-shipped ``<variant>_ros.usd`` (or None without Pro)."""
        import importlib.util

        spec = importlib.util.find_spec("simsentry_pro")
        prof = BUILTIN_ROBOT_PROFILES[name]
        if spec is None or spec.origin is None:
            assert prof.isaac_asset is None
            return
        expected = Path(spec.origin).parent / "robot_assets" / f"{name}_ros.usd"
        # Set only when the Pro package actually ships the USD.
        if not expected.is_file():
            assert prof.isaac_asset is None
            return
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.usd_url_or_path == str(expected)
        assert prof.isaac_asset.action_graph_path == "ActionGraph"
        # No cameras on TB3. Nothing for the bridge to disable.
        assert prof.isaac_asset.camera_helper_paths == ()

    def test_isaac_asset_is_none_when_the_pro_usd_is_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An installed simsentry_pro that ships no USD must not name a missing path.

        That is what the public PyPI placeholder package looks like.
        """
        import importlib.util

        from simsentry.robot_profile import _tb3_isaac_asset

        stub_init = tmp_path / "simsentry_pro" / "__init__.py"
        stub_init.parent.mkdir(parents=True)
        stub_init.write_text("", encoding="utf-8")
        stub_spec = importlib.util.spec_from_file_location("simsentry_pro", stub_init)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: stub_spec)

        assert _tb3_isaac_asset("turtlebot3_waffle") is None

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_isaac_nav2_overlay_is_pro_shipped(self, name: str) -> None:
        """Each TB3 variant has an Isaac-only Nav2 overlay shipped by Pro, or None without Pro."""
        import importlib.util

        spec = importlib.util.find_spec("simsentry_pro")
        prof = BUILTIN_ROBOT_PROFILES[name]
        if spec is None or spec.origin is None:
            assert prof.isaac_nav2_params_overlay is None
            return
        expected = Path(spec.origin).parent / "nav2_params" / _TB3_ISAAC_OVERLAY_NAMES[name]
        # Set only when the Pro package actually ships the file.
        if expected.is_file():
            assert prof.isaac_nav2_params_overlay == expected
        else:
            assert prof.isaac_nav2_params_overlay is None

    def test_the_waffle_wheels_state_their_friction_direction_along_the_axle(self) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None
        assert asset.friction_directions == {
            "wheel_left_collision": (0.0, 0.0, 1.0),
            "wheel_right_collision": (0.0, 0.0, 1.0),
        }

    def test_the_burger_spawns_with_the_friction_directions_its_model_states(self) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_burger"].gazebo_asset
        assert asset is not None
        assert asset.friction_directions == {}

    def test_the_installed_waffle_holds_each_named_wheel_collision_once(
        self, tmp_path: Path
    ) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None and asset.sdf_path is not None
        if not asset.sdf_path.is_file():
            pytest.skip(f"{asset.sdf_path} is not installed")
        copy = set_friction_directions(asset.sdf_path, tmp_path, asset.friction_directions)
        directions = {
            collision.get("name"): collision.findtext("surface/friction/ode/fdir1")
            for collision in ET.parse(copy).getroot().iter("collision")
            if collision.get("name") in asset.friction_directions
        }
        assert directions == {"wheel_left_collision": "0 0 1", "wheel_right_collision": "0 0 1"}

    def test_the_waffle_spawns_without_its_camera(self) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None
        assert asset.removed_sensors == ["camera"]

    def test_the_burger_spawns_with_every_sensor_its_model_states(self) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_burger"].gazebo_asset
        assert asset is not None
        assert asset.removed_sensors == []

    def test_the_installed_waffle_holds_its_camera_once_and_keeps_its_imu_and_lidar(
        self, tmp_path: Path
    ) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None and asset.sdf_path is not None
        if not asset.sdf_path.is_file():
            pytest.skip(f"{asset.sdf_path} is not installed")
        copy = remove_sensors(asset.sdf_path, tmp_path, asset.removed_sensors)
        types = sorted(sensor.get("type") for sensor in ET.parse(copy).getroot().iter("sensor"))
        assert types == ["imu", "ray"]

    def test_the_waffle_links_that_state_no_inertial_get_one_with_a_small_yaw_inertia(
        self,
    ) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None
        assert asset.link_inertials == {
            name: LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 0.001))
            for name in ("base_footprint", "imu_link", "camera_link")
        }

    def test_the_burger_spawns_with_the_inertials_its_model_states(self) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_burger"].gazebo_asset
        assert asset is not None
        assert asset.link_inertials == {}

    def test_the_installed_waffle_holds_each_named_link_once_with_no_inertial(
        self, tmp_path: Path
    ) -> None:
        asset = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"].gazebo_asset
        assert asset is not None and asset.sdf_path is not None
        if not asset.sdf_path.is_file():
            pytest.skip(f"{asset.sdf_path} is not installed")
        copy = set_link_inertials(asset.sdf_path, tmp_path, asset.link_inertials)
        written = {
            link.get("name"): link.findtext("inertial/inertia/izz")
            for link in ET.parse(copy).getroot().iter("link")
            if link.get("name") in asset.link_inertials
        }
        assert written == {"base_footprint": "0.001", "imu_link": "0.001", "camera_link": "0.001"}
        assert sum(1 for _ in ET.parse(copy).getroot().iter("inertial")) == 10

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_builtin_profile_excludes_no_link(self, name: str) -> None:
        """A wheel or caster that strikes a rack counts on both engines, as the chassis does."""
        assert BUILTIN_ROBOT_PROFILES[name].collision.exclude_links == []


class TestAmentAssetResolution:
    """TB3 Gazebo asset paths resolve via the ament index, Humble fallback."""

    def test_sdf_path_falls_back_to_humble(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("simsentry.robot_profile.ament_share", lambda _pkg: None)
        assert _tb3_gazebo_sdf_path("turtlebot3_waffle") == Path(
            "/opt/ros/humble/share/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        )

    def test_urdf_path_falls_back_to_humble(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("simsentry.robot_profile.ament_share", lambda _pkg: None)
        assert _tb3_gazebo_urdf_path("turtlebot3_burger") == Path(
            "/opt/ros/humble/share/turtlebot3_description/urdf/turtlebot3_burger.urdf"
        )

    def test_sdf_path_uses_ament_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "simsentry.robot_profile.ament_share",
            lambda pkg: Path(f"/overlay/{pkg}"),
        )
        assert _tb3_gazebo_sdf_path("turtlebot3_waffle") == Path(
            "/overlay/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf"
        )

    def test_urdf_path_uses_ament_when_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "simsentry.robot_profile.ament_share",
            lambda pkg: Path(f"/overlay/{pkg}"),
        )
        assert _tb3_gazebo_urdf_path("turtlebot3_waffle") == Path(
            "/overlay/turtlebot3_description/urdf/turtlebot3_waffle.urdf"
        )


class TestRoundTrip:
    """Pydantic model_dump → model_validate is an identity for built-ins."""

    @pytest.mark.parametrize("name", ["turtlebot3_waffle", "turtlebot3_burger"])
    def test_model_dump_round_trip(self, name: str) -> None:
        original = BUILTIN_ROBOT_PROFILES[name]
        revived = RobotProfile.model_validate(original.model_dump())
        assert revived == original


class TestResolveRobotProfile:
    def test_builtin_lookup_waffle(self) -> None:
        assert (
            resolve_robot_profile("turtlebot3_waffle")
            is BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]
        )

    def test_builtin_lookup_burger(self) -> None:
        assert (
            resolve_robot_profile("turtlebot3_burger")
            is BUILTIN_ROBOT_PROFILES["turtlebot3_burger"]
        )

    def test_unknown_raises_value_error(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            resolve_robot_profile("nonexistent_robot_42")
        # The error message lists the profiles that are available.
        assert "turtlebot3_waffle" in str(exc_info.value)
        assert "nonexistent_robot_42" in str(exc_info.value)

    def test_extension_profile_resolves(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub = RobotProfile(model_name="carter")
        monkeypatch.setattr(
            "simsentry.robot_profile._get_extension_profiles",
            lambda: {"carter": stub},
        )
        assert resolve_robot_profile("carter") is stub

    def test_builtin_wins_over_extension_on_collision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Extension cannot shadow a built-in profile name."""
        rogue = RobotProfile(model_name="turtlebot3_waffle")
        monkeypatch.setattr(
            "simsentry.robot_profile._get_extension_profiles",
            lambda: {"turtlebot3_waffle": rogue},
        )
        assert resolve_robot_profile("turtlebot3_waffle") is not rogue

    def test_extension_missing_without_pro(self) -> None:
        # Pro profiles are not in BUILTIN_ROBOT_PROFILES, so resolving an
        # extension name without Pro raises.
        with pytest.raises(ValueError):
            resolve_robot_profile("carter_must_not_resolve_without_pro")


class TestRobotEngines:
    """A robot runs where its profile has an asset, or where a custom robot's files allow."""

    def _config(self, robot: dict) -> ProjectConfig:
        return ProjectConfig(robot=RobotConfig(**robot))

    def test_builtin_robot_runs_where_its_profile_has_an_asset(self) -> None:
        config = self._config({"model": "turtlebot3_waffle"})
        on_isaac = resolve_robot_profile("turtlebot3_waffle").isaac_asset is not None
        assert robot_engines(config) == (("gazebo", "isaac") if on_isaac else ("gazebo",))

    def test_profile_with_only_an_isaac_asset_runs_on_isaac(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = RobotProfile(
            model_name="isaacbot", isaac_asset=IsaacAssetConfig(usd_url_or_path="/r.usd")
        )
        monkeypatch.setattr(
            "simsentry.robot_profile._get_extension_profiles", lambda: {"isaacbot": stub}
        )
        assert robot_engines(self._config({"model": "isaacbot"})) == ("isaac",)

    def test_custom_urdf_runs_on_both(self) -> None:
        config = self._config({"model": "custom", "urdf_path": "r.urdf"})
        assert robot_engines(config) == ("gazebo", "isaac")

    def test_custom_usd_alone_runs_on_isaac(self) -> None:
        config = self._config({"model": "custom", "isaac_usd_path": "r.usd"})
        assert robot_engines(config) == ("isaac",)

    def test_custom_without_a_file_runs_nowhere(self) -> None:
        assert robot_engines(self._config({"model": "custom"})) == ()

    def test_unknown_model_raises(self) -> None:
        with pytest.raises(ValueError):
            robot_engines(self._config({"model": "nonexistent_robot_42"}))


class TestExtensionDiscovery:
    def test_returns_empty_dict_when_pro_absent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Setting an entry in sys.modules to None forces ImportError on any
        # later ``from <module> import ...``.
        monkeypatch.setitem(sys.modules, "simsentry_pro.robots", None)
        assert _get_extension_profiles() == {}

    def test_returns_pro_profiles_when_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub = RobotProfile(model_name="stub_robot")

        # Build a fake simsentry_pro.robots module on the fly.
        import types

        fake_module = types.ModuleType("simsentry_pro.robots")
        fake_module.get_extension_profiles = lambda: {"stub_robot": stub}  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "simsentry_pro.robots", fake_module)

        # The parent ``simsentry_pro`` package needs to exist for the
        # ``from simsentry_pro.robots import ...`` machinery to find the
        # synthetic submodule above. Create a minimal placeholder if the
        # real package isn't installed in this environment.
        if "simsentry_pro" not in sys.modules:
            parent = types.ModuleType("simsentry_pro")
            monkeypatch.setitem(sys.modules, "simsentry_pro", parent)

        result = _get_extension_profiles()
        assert result == {"stub_robot": stub}


class TestGazeboAssetValidator:
    def test_both_none_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GazeboAssetConfig()

    def test_only_sdf_accepted(self) -> None:
        cfg = GazeboAssetConfig(sdf_path=Path("/foo.sdf"))
        assert cfg.sdf_path == Path("/foo.sdf")
        assert cfg.urdf_path is None

    def test_only_urdf_accepted(self) -> None:
        cfg = GazeboAssetConfig(urdf_path=Path("/foo.urdf"))
        assert cfg.sdf_path is None
        assert cfg.urdf_path == Path("/foo.urdf")

    def test_no_friction_direction_is_set_by_default(self) -> None:
        assert GazeboAssetConfig(sdf_path=Path("/foo.sdf")).friction_directions == {}

    def test_no_link_inertial_is_set_by_default(self) -> None:
        assert GazeboAssetConfig(sdf_path=Path("/foo.sdf")).link_inertials == {}


class TestLinkInertial:
    """Tests for ``LinkInertial``."""

    def test_holds_a_mass_and_the_inertia_diagonal(self) -> None:
        inertial = LinkInertial(mass_kg=1.0, inertia_kg_m2=(1.0, 1.0, 0.001))
        assert inertial.mass_kg == 1.0
        assert inertial.inertia_kg_m2 == (1.0, 1.0, 0.001)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"mass_kg": 0.0, "inertia_kg_m2": (1.0, 1.0, 1.0)},
            {"mass_kg": 1.0, "inertia_kg_m2": (1.0, 0.0, 1.0)},
            {"mass_kg": 1.0, "inertia_kg_m2": (1.0, 1.0, -0.001)},
            {"mass_kg": 1.0, "inertia_kg_m2": (1.0, 1.0)},
            {"mass_kg": 1.0, "inertia_kg_m2": (1.0, 1.0, 1.0), "ixy": 0.0},
        ],
    )
    def test_rejects_a_non_positive_or_malformed_value(self, kwargs: dict) -> None:
        with pytest.raises(ValidationError):
            LinkInertial(**kwargs)


def _make_project_config(
    tmp_path: Path,
    **robot_kwargs,
) -> ProjectConfig:
    cfg = ProjectConfig(robot=RobotConfig(model="custom", **robot_kwargs))
    cfg._config_dir = tmp_path
    return cfg


class TestMaterializeCustomProfileIsaac:
    def test_full_isaac_profile(self, tmp_path: Path) -> None:
        cfg = _make_project_config(
            tmp_path,
            isaac_usd_path="/Isaac/Samples/Robots/Carter_ROS.usd",
        )
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.model_name == "custom"
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.usd_url_or_path == ("/Isaac/Samples/Robots/Carter_ROS.usd")
        assert prof.gazebo_asset is None

    def test_missing_isaac_usd_path_raises(self, tmp_path: Path) -> None:
        cfg = _make_project_config(tmp_path)
        with pytest.raises(ValueError, match="isaac_usd_path"):
            materialize_custom_profile(cfg, engine="isaac")

    def test_collision_links_propagate(self, tmp_path: Path) -> None:
        cfg = _make_project_config(
            tmp_path,
            isaac_usd_path="/foo.usd",
            contact_exclude_links=["caster"],
        )
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.collision.exclude_links == ["caster"]

    @pytest.mark.parametrize(
        "url",
        [
            "omniverse://localhost/NVIDIA/Assets/Isaac/Robots/Foo.usd",
            "omni://server/Library/Bar.usda",
            "http://example.com/robots/Baz.usdc",
            "https://example.com/robots/Baz.USD",
            "file:///workspace/robots/my_robot.usda",
        ],
    )
    def test_url_scheme_passthrough(self, tmp_path: Path, url: str) -> None:
        """A URL-shaped value is passed through unchanged."""
        cfg = _make_project_config(tmp_path, isaac_usd_path=url)
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.usd_url_or_path == url

    def test_absolute_local_path_passthrough(self, tmp_path: Path) -> None:
        """Absolute local paths are returned unchanged.

        The adapter decides at run time whether they are real files or paths
        under the asset root.
        """
        cfg = _make_project_config(tmp_path, isaac_usd_path="/workspace/robots/my_robot.usd")
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.usd_url_or_path == "/workspace/robots/my_robot.usd"

    def test_relative_path_resolved_against_config_dir(self, tmp_path: Path) -> None:
        """A relative path resolves against the config file's parent
        directory: same rule as URDF/SDF resolution."""
        cfg = _make_project_config(tmp_path, isaac_usd_path="./robots/my_robot.usda")
        prof = materialize_custom_profile(cfg, engine="isaac")
        assert prof.isaac_asset is not None
        expected = str((tmp_path / "robots" / "my_robot.usda").resolve())
        assert prof.isaac_asset.usd_url_or_path == expected


class TestMaterializeIsaacOutline:
    """The Isaac path derives the outline from the USD (Pro hook) or the URDF."""

    def test_usd_path_uses_the_pro_hook(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usd = tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        calls: list[tuple[str, str]] = []

        def fake_deriver(usd_ref: str, chassis: str) -> RobotOutline:
            calls.append((usd_ref, chassis))
            return RobotOutline(footprint=_SQUARE, footprint_source=OUTLINE_SOURCE_USD)

        monkeypatch.setattr(
            "simsentry.robot_profile._get_isaac_usd_outline_deriver", lambda: fake_deriver
        )
        prof = materialize_custom_profile(
            _make_project_config(tmp_path, isaac_usd_path=str(usd)), engine="isaac"
        )
        assert calls == [(str(usd), "base_link")]
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_USD
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.chassis_link_name == "base_link"
        assert prof.isaac_asset.base_frame == "base_link"

    def test_base_frame_names_the_chassis_prim_and_the_odom_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``robot.base_frame`` reaches the USD measurement and both asset fields."""
        usd = tmp_path / "robot.usda"
        usd.write_text("#usda 1.0\n", encoding="utf-8")
        calls: list[tuple[str, str]] = []

        def fake_deriver(usd_ref: str, chassis: str) -> RobotOutline:
            calls.append((usd_ref, chassis))
            return RobotOutline(footprint=_SQUARE, footprint_source=OUTLINE_SOURCE_USD)

        monkeypatch.setattr(
            "simsentry.robot_profile._get_isaac_usd_outline_deriver", lambda: fake_deriver
        )
        prof = materialize_custom_profile(
            _make_project_config(tmp_path, isaac_usd_path=str(usd), base_frame="base_footprint"),
            engine="isaac",
        )
        assert calls == [(str(usd), "base_footprint")]
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.chassis_link_name == "base_footprint"
        assert prof.isaac_asset.base_frame == "base_footprint"

    def test_usd_path_without_pro_leaves_outline_unknown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.robot_profile._get_isaac_usd_outline_deriver", lambda: None)
        prof = materialize_custom_profile(
            _make_project_config(tmp_path, isaac_usd_path="/foo.usd"), engine="isaac"
        )
        assert prof.outline is None

    def test_full_config_outline_skips_the_hook(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def never(*_args: object) -> RobotOutline:
            raise AssertionError("the USD must not be read when the config sets both parts")

        monkeypatch.setattr("simsentry.robot_profile._get_isaac_usd_outline_deriver", lambda: never)
        prof = materialize_custom_profile(
            _make_project_config(
                tmp_path,
                isaac_usd_path="/foo.usd",
                footprint=_SQUARE,
                scan_offset=ScanOffset(x=0.1, y=0.0),
            ),
            engine="isaac",
        )
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_CONFIG
        assert prof.outline.scan_offset_source == OUTLINE_SOURCE_CONFIG

    def test_urdf_path_derives_from_the_urdf(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        converted = tmp_path / "robot.usd"
        converted.write_text("#usda 1.0\n", encoding="utf-8")
        monkeypatch.setattr(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter",
            lambda: lambda _urdf, base_frame, top_speed_mps: converted,
        )
        prof = materialize_custom_profile(
            _make_project_config(tmp_path, urdf_path=_DIFFBOT_URDF), engine="isaac"
        )
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_URDF
        assert prof.outline.bounding_radius_m() == pytest.approx(0.25, abs=1e-3)

    def test_urdf_path_threads_base_frame_and_top_speed_into_the_bake(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        converted = tmp_path / "robot.usd"
        converted.write_text("#usda 1.0\n", encoding="utf-8")
        bakes: list[tuple[str, float | None]] = []

        def convert(_urdf: Path, base_frame: str, top_speed_mps: float | None) -> Path:
            bakes.append((base_frame, top_speed_mps))
            return converted

        monkeypatch.setattr(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter", lambda: convert
        )
        prof = materialize_custom_profile(
            _make_project_config(
                tmp_path, urdf_path=_DIFFBOT_URDF, base_frame="base_footprint", top_speed_mps=0.4
            ),
            engine="isaac",
        )
        assert bakes == [("base_footprint", 0.4)]
        assert prof.isaac_asset is not None
        assert prof.isaac_asset.chassis_link_name == "base_footprint"
        assert prof.isaac_asset.base_frame == "base_footprint"


class TestMaterializeGazeboOutline:
    """The Gazebo path derives the outline from the URDF; the config replaces parts of it."""

    @staticmethod
    def _config(tmp_path: Path, **robot_kwargs) -> ProjectConfig:
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf/>", encoding="utf-8")
        return _make_project_config(tmp_path, urdf_path=_DIFFBOT_URDF, sdf_path=sdf, **robot_kwargs)

    def test_outline_derived_from_urdf(self, tmp_path: Path) -> None:
        prof = materialize_custom_profile(self._config(tmp_path), engine="gazebo")
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_URDF
        assert prof.outline.bounding_radius_m() == pytest.approx(0.25, abs=1e-3)
        assert prof.outline.scan_offset is not None
        assert prof.outline.scan_offset.frame == "lidar_link"
        assert prof.outline.scan_offset_source == OUTLINE_SOURCE_URDF

    def test_config_footprint_replaces_only_the_polygon(self, tmp_path: Path) -> None:
        prof = materialize_custom_profile(
            self._config(tmp_path, footprint=_SQUARE), engine="gazebo"
        )
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_CONFIG
        assert prof.outline.extent_m() == (1.0, 1.0)
        assert prof.outline.scan_offset_source == OUTLINE_SOURCE_URDF

    def test_full_config_outline_skips_derivation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def never(_path: Path) -> RobotOutline:
            raise AssertionError("the URDF must not be measured when the config sets both parts")

        monkeypatch.setattr("simsentry.robot_profile.derive_urdf_outline", never)
        prof = materialize_custom_profile(
            self._config(tmp_path, footprint=_SQUARE, scan_offset=ScanOffset(x=0.0, y=0.0)),
            engine="gazebo",
        )
        assert prof.outline is not None
        assert prof.outline.scan_offset_source == OUTLINE_SOURCE_CONFIG


def _dae_body_urdf(tmp_path: Path) -> Path:
    """The diffbot fixture with its chassis collision a DAE mesh, written beside it."""
    urdf = tmp_path / "dae_bot.urdf"
    text = _DIFFBOT_URDF.read_text(encoding="utf-8")
    body = '<box size="0.4 0.3 0.15"/>'
    assert text.count(body) == 2
    urdf.write_text(text.replace(body, '<mesh filename="meshes/body.dae"/>'), encoding="utf-8")
    _empty_file(tmp_path / "meshes" / "body.dae")
    return urdf


def _sdf_with_mesh(path: Path, link: str, uri: str) -> Path:
    path.write_text(
        f'<sdf version="1.7"><model name="m"><link name="{link}"><collision name="c">'
        f"<geometry><mesh><uri>{uri}</uri></mesh></geometry></collision></link></model></sdf>",
        encoding="utf-8",
    )
    return path


_BODY = UnreadableMesh("base_link", "meshes/body.dae", "SimSentry reads STL and OBJ meshes only")
_CHASSIS = UnreadableMesh(
    "chassis", "meshes/chassis.dae", "SimSentry reads STL and OBJ meshes only"
)


_WHEEL = UnreadableMesh(
    "wheel", "model://robot/wheel.stl", "not found in ~/.gazebo/models or on GAZEBO_MODEL_PATH"
)
_DAE_WHEEL = UnreadableMesh(
    "wheel", "model://robot/wheel.dae", "SimSentry reads STL and OBJ meshes only"
)


@pytest.fixture
def model_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Make a folder under *tmp_path* the one folder Gazebo looks a ``model://`` mesh up in."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
    return tmp_path / "models"


def _empty_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.mark.usefixtures("model_folder")
class TestCombineMeshRefusals:
    @pytest.fixture(autouse=True)
    def _mesh_folder(self, tmp_path: Path) -> None:
        """Write the DAE meshes the plain paths name, so Gazebo finds them."""
        for mesh in (_BODY, _CHASSIS):
            _empty_file(tmp_path / "robot" / mesh.reference)
        self.folders = [tmp_path / "robot"]

    def test_nothing_unreadable_is_no_refusal(self) -> None:
        assert (
            combine_mesh_refusals(None, [], spawn_height_measured=True, mesh_folders=self.folders)
            is None
        )

    def test_the_outline_alone(self) -> None:
        refusal = combine_mesh_refusals(
            UnreadableMeshError([_BODY], ["robot.footprint"]),
            [],
            spawn_height_measured=True,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, UnreadableMeshError)
        assert refusal.meshes == (_BODY,)
        assert refusal.fields == ("robot.footprint",)

    def test_the_spawn_height_alone(self) -> None:
        refusal = combine_mesh_refusals(
            None, [_BODY], spawn_height_measured=True, mesh_folders=self.folders
        )
        assert isinstance(refusal, UnreadableMeshError)
        assert refusal.meshes == (_BODY,)
        assert refusal.fields == ("robot.spawn_z_offset",)

    def test_a_set_spawn_offset_leaves_the_spawn_meshes_out(self) -> None:
        assert (
            combine_mesh_refusals(
                None, [_BODY], spawn_height_measured=False, mesh_folders=self.folders
            )
            is None
        )

    def test_a_mesh_both_cannot_read_is_named_once(self) -> None:
        refusal = combine_mesh_refusals(
            UnreadableMeshError([_BODY], ["robot.footprint"]),
            [_BODY],
            spawn_height_measured=True,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, UnreadableMeshError)
        assert refusal.meshes == (_BODY,)
        assert refusal.fields == ("robot.footprint", "robot.spawn_z_offset")

    def test_a_package_mesh_matches_its_model_reference(self, model_folder: Path) -> None:
        _empty_file(model_folder / "robot" / "wheel.dae")
        package = UnreadableMesh(
            "wheel", "package://robot/wheel.dae", "SimSentry reads STL and OBJ meshes only"
        )
        refusal = combine_mesh_refusals(
            UnreadableMeshError([package], ["robot.footprint"]),
            [_DAE_WHEEL],
            spawn_height_measured=True,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, UnreadableMeshError)
        assert refusal.meshes == (package,)

    @pytest.mark.parametrize("spawn_height_measured", [True, False])
    def test_a_mesh_gazebo_cannot_find_is_refused_whatever_is_set(
        self, spawn_height_measured: bool
    ) -> None:
        # gz sdf -p writes package:// as model://, which Gazebo does not look up
        # under AMENT_PREFIX_PATH, so the outline can read a wheel Gazebo cannot find.
        refusal = combine_mesh_refusals(
            UnreadableMeshError([_BODY], ["robot.footprint"]),
            [_BODY, _WHEEL],
            spawn_height_measured=spawn_height_measured,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, MissingMeshError)
        assert refusal.meshes == (_WHEEL,)

    @pytest.mark.parametrize("spawn_height_measured", [True, False])
    def test_a_plain_path_gazebo_cannot_find_is_refused_whatever_is_set(
        self, spawn_height_measured: bool
    ) -> None:
        nowhere = UnreadableMesh(
            "base_link", "meshes/gone.dae", "SimSentry reads STL and OBJ meshes only"
        )
        refusal = combine_mesh_refusals(
            UnreadableMeshError([nowhere], ["robot.footprint"]),
            [nowhere, _CHASSIS],
            spawn_height_measured=spawn_height_measured,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, MissingMeshError)
        assert refusal.meshes == (nowhere,)

    def test_a_hand_authored_sdf_adds_its_own_meshes(self) -> None:
        refusal = combine_mesh_refusals(
            UnreadableMeshError([_BODY], ["robot.footprint"]),
            [_CHASSIS],
            spawn_height_measured=True,
            mesh_folders=self.folders,
        )
        assert isinstance(refusal, UnreadableMeshError)
        assert refusal.meshes == (_BODY, _CHASSIS)


class TestMaterializeRefusesUnreadableMeshes:
    """A mesh the outline or the spawn height needs is read, or the run is refused."""

    @staticmethod
    def _converting_to(monkeypatch: pytest.MonkeyPatch, sdf: Path) -> None:
        monkeypatch.setattr(
            "simsentry.adapters.gazebo.urdf_to_sdf", lambda _urdf, output_dir=None: sdf
        )

    def test_gazebo_names_both_fields_and_the_urdf_meshes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        urdf = _dae_body_urdf(tmp_path)
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/body.dae")
        )
        with pytest.raises(UnreadableMeshError) as caught:
            materialize_custom_profile(
                _make_project_config(tmp_path, urdf_path=urdf), engine="gazebo"
            )
        assert caught.value.fields == ("robot.footprint", "robot.spawn_z_offset")
        assert caught.value.meshes == (
            UnreadableMesh(
                "base_link", "meshes/body.dae", "SimSentry reads STL and OBJ meshes only"
            ),
        )
        assert "outline and Gazebo spawn height" in str(caught.value)

    def test_a_configured_footprint_leaves_the_spawn_height(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/body.dae")
        )
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), footprint=_SQUARE)
        with pytest.raises(UnreadableMeshError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert caught.value.fields == ("robot.spawn_z_offset",)

    def test_a_configured_spawn_offset_leaves_the_footprint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/body.dae")
        )
        cfg = _make_project_config(
            tmp_path, urdf_path=_dae_body_urdf(tmp_path), spawn_z_offset=0.05
        )
        with pytest.raises(UnreadableMeshError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert caught.value.fields == ("robot.footprint",)

    def test_both_fields_set_runs_and_keeps_the_urdf_lidar(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/body.dae")
        )
        cfg = _make_project_config(
            tmp_path, urdf_path=_dae_body_urdf(tmp_path), footprint=_SQUARE, spawn_z_offset=0.05
        )
        prof = materialize_custom_profile(cfg, engine="gazebo")
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_CONFIG
        assert prof.outline.scan_offset_source == OUTLINE_SOURCE_URDF

    @pytest.mark.parametrize("set_both", [False, True])
    def test_a_mesh_gazebo_cannot_find_is_refused_whatever_is_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_folder: Path, set_both: bool
    ) -> None:
        self._converting_to(
            monkeypatch,
            _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "model://robot/meshes/body.stl"),
        )
        settings = {"footprint": _SQUARE, "spawn_z_offset": 0.05} if set_both else {}
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), **settings)
        with pytest.raises(MissingMeshError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert str(caught.value) == (
            "Gazebo cannot find the robot's collision mesh: link 'base_link' uses "
            "model://robot/meshes/body.stl. Gazebo would load the robot without that "
            "collision. It looks for a model:// mesh in these directories: "
            f"{tmp_path}/home/.gazebo/models, {model_folder}. A package:// mesh reaches "
            "Gazebo as model://. SimSentry starts Gazebo with its online model database off, "
            "so Gazebo downloads no model from a database. Put the directory that contains each "
            "model or package on GAZEBO_MODEL_PATH, or correct the mesh path."
        )

    @pytest.mark.parametrize("set_both", [False, True])
    def test_a_plain_path_gazebo_cannot_find_is_refused_whatever_is_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, set_both: bool
    ) -> None:
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", str(tmp_path / "resources"))
        (tmp_path / "start").mkdir()
        monkeypatch.chdir(tmp_path / "start")
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/gone.dae")
        )
        settings = {"footprint": _SQUARE, "spawn_z_offset": 0.05} if set_both else {}
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), **settings)
        with pytest.raises(MissingMeshError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert [mesh.reference for mesh in caught.value.meshes] == ["meshes/gone.dae"]

    def test_a_plain_path_gazebo_finds_in_the_start_folder_runs_with_both_fields_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", str(tmp_path / "resources"))
        _empty_file(tmp_path / "start" / "parts" / "body.dae")
        monkeypatch.chdir(tmp_path / "start")
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "parts/body.dae")
        )
        cfg = _make_project_config(
            tmp_path, urdf_path=_dae_body_urdf(tmp_path), footprint=_SQUARE, spawn_z_offset=0.05
        )
        assert materialize_custom_profile(cfg, engine="gazebo").spawn_z_offset == 0.05

    @pytest.mark.parametrize("set_both", [False, True])
    def test_a_mesh_named_by_url_is_refused_whatever_is_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, set_both: bool
    ) -> None:
        url = "https://fuel.example.com/1.0/a/models/part/1/files/meshes/body.stl"
        self._converting_to(monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", url))
        settings = {"footprint": _SQUARE, "spawn_z_offset": 0.05} if set_both else {}
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), **settings)
        with pytest.raises(UrlReferenceError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert caught.value.references == (UrlReference("base_link", False, url),)

    def test_a_url_in_the_urdf_is_refused_before_the_conversion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        url = "https://fuel.example.com/1.0/a/models/part/1"
        urdf = _dae_body_urdf(tmp_path)
        urdf.write_text(
            urdf.read_text(encoding="utf-8").replace(
                "</robot>", f"<gazebo><include><uri>{url}</uri></include></gazebo></robot>"
            ),
            encoding="utf-8",
        )
        converted: list[Path] = []
        monkeypatch.setattr(
            "simsentry.adapters.gazebo.urdf_to_sdf",
            lambda urdf_path, output_dir=None: converted.append(urdf_path),
        )
        cfg = _make_project_config(tmp_path, urdf_path=urdf)
        with pytest.raises(UrlReferenceError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert caught.value.references == (UrlReference(None, False, url),)
        assert converted == []

    def test_a_url_is_refused_ahead_of_a_mesh_gazebo_cannot_find(
        self, tmp_path: Path, model_folder: Path
    ) -> None:
        url = "https://fuel.example.com/1.0/a/models/part"
        sdf = tmp_path / "spawn.sdf"
        sdf.write_text(
            f'<sdf version="1.7"><model name="m"><include><uri>{url}</uri></include>'
            '<link name="base_link"><collision name="c"><geometry><mesh>'
            "<uri>model://robot/meshes/body.stl</uri></mesh></geometry></collision></link>"
            "</model></sdf>",
            encoding="utf-8",
        )
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), sdf_path=sdf)
        with pytest.raises(UrlReferenceError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert caught.value.references == (UrlReference(None, True, url),)

    def test_a_model_mesh_in_another_format_runs_with_both_fields_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_folder: Path
    ) -> None:
        _empty_file(model_folder / "robot" / "meshes" / "body.dae")
        self._converting_to(
            monkeypatch,
            _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "model://robot/meshes/body.dae"),
        )
        cfg = _make_project_config(
            tmp_path, urdf_path=_dae_body_urdf(tmp_path), footprint=_SQUARE, spawn_z_offset=0.05
        )
        assert materialize_custom_profile(cfg, engine="gazebo").spawn_z_offset == 0.05

    def test_a_hand_authored_sdf_lists_its_own_meshes(self, tmp_path: Path) -> None:
        _empty_file(tmp_path / "meshes" / "chassis.dae")
        sdf = _sdf_with_mesh(tmp_path / "spawn.sdf", "chassis", "meshes/chassis.dae")
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path), sdf_path=sdf)
        with pytest.raises(UnreadableMeshError) as caught:
            materialize_custom_profile(cfg, engine="gazebo")
        assert [mesh.link for mesh in caught.value.meshes] == ["base_link", "chassis"]

    def test_readable_meshes_pass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_box_stl
    ) -> None:
        write_box_stl(tmp_path / "meshes" / "body.stl", (0.4, 0.3, 0.15))
        urdf = tmp_path / "stl_bot.urdf"
        urdf.write_text(
            _dae_body_urdf(tmp_path).read_text(encoding="utf-8").replace("body.dae", "body.stl"),
            encoding="utf-8",
        )
        self._converting_to(
            monkeypatch, _sdf_with_mesh(tmp_path / "c.sdf", "base_link", "meshes/body.stl")
        )
        prof = materialize_custom_profile(
            _make_project_config(tmp_path, urdf_path=urdf), engine="gazebo"
        )
        assert prof.outline is not None
        assert prof.outline.footprint_source == OUTLINE_SOURCE_URDF
        assert prof.outline.bounding_radius_m() == pytest.approx(0.25, abs=1e-3)

    def test_isaac_refuses_before_converting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def never(_urdf: Path, base_frame: str) -> Path:
            raise AssertionError("the URDF must not be converted when the run is refused")

        monkeypatch.setattr(
            "simsentry.robot_profile._get_isaac_urdf_to_usd_converter", lambda: never
        )
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path))
        with pytest.raises(UnreadableMeshError) as caught:
            materialize_custom_profile(cfg, engine="isaac")
        assert caught.value.fields == ("robot.footprint",)

    def test_validate_resolution_names_the_footprint(self, tmp_path: Path) -> None:
        cfg = _make_project_config(tmp_path, urdf_path=_dae_body_urdf(tmp_path))
        with pytest.raises(UnreadableMeshError) as caught:
            resolve_robot_outline(cfg)
        assert caught.value.fields == ("robot.footprint",)


class TestMaterializeCustomProfileGazebo:
    def test_sdf_only_requires_urdf(self, tmp_path: Path) -> None:
        """SDF alone is rejected on Gazebo: RSP needs the URDF TF tree."""
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf/>")
        cfg = _make_project_config(tmp_path, sdf_path=sdf)
        with pytest.raises(ValueError, match="urdf_path"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_urdf_only_triggers_conversion(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot name='r'/>")
        converted = tmp_path / "robot.sdf"
        converted.write_text("<sdf/>")

        def fake_urdf_to_sdf(p: Path, output_dir: Path | None = None) -> Path:
            assert Path(p).resolve() == urdf.resolve()
            return converted

        monkeypatch.setattr("simsentry.adapters.gazebo.urdf_to_sdf", fake_urdf_to_sdf)
        cfg = _make_project_config(tmp_path, urdf_path=urdf)
        prof = materialize_custom_profile(cfg, engine="gazebo")
        assert prof.gazebo_asset.sdf_path == converted.resolve()
        assert prof.gazebo_asset.urdf_path == urdf.resolve()

    def test_urdf_conversion_uses_sdf_output_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The conversion writes into the caller's per-worker directory.

        Using a shared default would let concurrent workers race on one
        SDF path.
        """
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot name='r'/>")
        worker_dir = tmp_path / "worker_0"
        converted = worker_dir / "robot.sdf"
        captured: dict = {}

        def fake_urdf_to_sdf(p: Path, output_dir: Path | None = None) -> Path:
            captured["output_dir"] = output_dir
            return converted

        monkeypatch.setattr("simsentry.adapters.gazebo.urdf_to_sdf", fake_urdf_to_sdf)
        cfg = _make_project_config(tmp_path, urdf_path=urdf)
        materialize_custom_profile(cfg, engine="gazebo", sdf_output_dir=worker_dir)
        assert captured["output_dir"] == worker_dir

    def test_sdf_and_urdf_both_populate(self, tmp_path: Path) -> None:
        """An explicit SDF overrides the spawn geometry; the URDF is kept."""
        urdf = tmp_path / "robot.urdf"
        urdf.write_text("<robot name='r'/>")
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf/>")
        cfg = _make_project_config(tmp_path, urdf_path=urdf, sdf_path=sdf)
        prof = materialize_custom_profile(cfg, engine="gazebo")
        assert prof.gazebo_asset is not None
        assert prof.gazebo_asset.sdf_path == sdf.resolve()
        assert prof.gazebo_asset.urdf_path == urdf.resolve()
        assert prof.isaac_asset is None

    def test_neither_sdf_nor_urdf_raises(self, tmp_path: Path) -> None:
        cfg = _make_project_config(tmp_path)
        with pytest.raises(ValueError, match="urdf_path"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_missing_urdf_file_raises_when_sdf_present(self, tmp_path: Path) -> None:
        """A set-but-missing URDF is rejected even when an SDF exists."""
        sdf = tmp_path / "robot.sdf"
        sdf.write_text("<sdf/>")
        cfg = _make_project_config(tmp_path, urdf_path=tmp_path / "ghost.urdf", sdf_path=sdf)
        with pytest.raises(FileNotFoundError, match="URDF not found"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_missing_urdf_file_raises(self, tmp_path: Path) -> None:
        cfg = _make_project_config(tmp_path, urdf_path=tmp_path / "nonexistent.urdf")
        with pytest.raises(FileNotFoundError, match="URDF not found"):
            materialize_custom_profile(cfg, engine="gazebo")


class TestMaterializeCustomProfileMisuse:
    def test_non_custom_model_raises(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(robot=RobotConfig(model="turtlebot3_waffle"))
        cfg._config_dir = tmp_path
        with pytest.raises(ValueError, match="robot.model == 'custom'"):
            materialize_custom_profile(cfg, engine="gazebo")

    def test_unknown_engine_raises(self, tmp_path: Path) -> None:
        cfg = _make_project_config(
            tmp_path,
            isaac_usd_path="/foo.usd",
        )
        with pytest.raises(ValueError, match="Unknown engine"):
            materialize_custom_profile(cfg, engine="bogus")


import simsentry.robot_profile as _profile_mod  # noqa: E402
from simsentry.robot_profile import (  # noqa: E402
    derive_top_speed_mps,
    resolve_costmap_robot_radius,
    resolve_robot_top_speed,
)


def _controller_params(plugin: str, name: str = "FollowPath", **caps) -> dict:
    return {
        "controller_server": {
            "ros__parameters": {
                "controller_plugins": [name],
                name: {"plugin": plugin, **caps},
            }
        }
    }


class TestDeriveTopSpeed:
    def test_dwb_takes_the_lower_of_its_two_caps(self) -> None:
        params = _controller_params("dwb_core::DWBLocalPlanner", max_vel_x=0.26, max_speed_xy=0.3)
        assert derive_top_speed_mps(params) == pytest.approx(0.26)

    def test_dwb_with_one_cap(self) -> None:
        params = _controller_params("dwb_core::DWBLocalPlanner", max_speed_xy=0.22)
        assert derive_top_speed_mps(params) == pytest.approx(0.22)

    def test_mppi(self) -> None:
        params = _controller_params("nav2_mppi_controller::MPPIController", vx_max=0.5)
        assert derive_top_speed_mps(params) == pytest.approx(0.5)

    def test_a_controller_set_in_a_wildcard_block_is_read(self) -> None:
        block = _controller_params("nav2_mppi_controller::MPPIController", vx_max=0.5)
        assert derive_top_speed_mps({"**": block["controller_server"]}) == pytest.approx(0.5)

    def test_regulated_pure_pursuit(self) -> None:
        params = _controller_params(
            "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
            desired_linear_vel=0.8,
        )
        assert derive_top_speed_mps(params) == pytest.approx(0.8)

    def test_rotation_shim_reads_its_primary_controller(self) -> None:
        params = _controller_params(
            "nav2_rotation_shim_controller::RotationShimController",
            primary_controller="nav2_mppi_controller::MPPIController",
            vx_max=0.7,
        )
        assert derive_top_speed_mps(params) == pytest.approx(0.7)

    def test_custom_plugin_name_from_controller_plugins(self) -> None:
        params = _controller_params(
            "nav2_mppi_controller::MPPIController", name="Cruise", vx_max=1.5
        )
        assert derive_top_speed_mps(params) == pytest.approx(1.5)

    def test_missing_controller_plugins_defaults_to_follow_path(self) -> None:
        params = _controller_params("nav2_mppi_controller::MPPIController", vx_max=0.5)
        del params["controller_server"]["ros__parameters"]["controller_plugins"]
        assert derive_top_speed_mps(params) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"controller_server": {}},
            _controller_params("some_vendor::TebController", max_vel_x=1.0),
            _controller_params("nav2_mppi_controller::MPPIController"),
            _controller_params("nav2_mppi_controller::MPPIController", vx_max="fast"),
            _controller_params("nav2_mppi_controller::MPPIController", vx_max=True),
        ],
    )
    def test_unknown_or_capless_trees_yield_none(self, params: dict) -> None:
        assert derive_top_speed_mps(params) is None


_WAFFLE = BUILTIN_ROBOT_PROFILES["turtlebot3_waffle"]


class TestResolveCostmapRobotRadius:
    @pytest.mark.parametrize(
        ("name", "radius_m"), [("turtlebot3_waffle", 0.38), ("turtlebot3_burger", 0.28)]
    )
    @pytest.mark.parametrize("engine", ["gazebo", "isaac"])
    def test_builtin_turtlebot3_reads_its_overlay(
        self, name: str, radius_m: float, engine: str
    ) -> None:
        profile = BUILTIN_ROBOT_PROFILES[name]
        assert resolve_costmap_robot_radius(None, profile, engine) == radius_m
        cfg = ProjectConfig(robot={"model": name})
        assert resolve_costmap_robot_radius(cfg, profile, engine) == radius_m

    def test_the_users_params_file_replaces_the_tune(self, tmp_path: Path) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text("amcl:\n  ros__parameters:\n    alpha1: 0.2\n", encoding="utf-8")
        cfg = ProjectConfig(
            robot={"model": "turtlebot3_waffle"}, navigation={"nav2_params": params}
        )
        assert resolve_costmap_robot_radius(cfg, _WAFFLE, "gazebo") is None

    def test_no_profile_or_no_overlay_gives_none(self) -> None:
        assert resolve_costmap_robot_radius(None, None, "gazebo") is None
        bare = RobotProfile(model_name="bare")
        assert resolve_costmap_robot_radius(None, bare, "gazebo") is None

    def test_an_overlay_without_a_radius_gives_none(self, tmp_path: Path) -> None:
        overlay = tmp_path / "overlay.yaml"
        overlay.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      footprint: '[[0.3, 0.2], [0.3, -0.2], [-0.3, -0.2], [-0.3, 0.2]]'\n",
            encoding="utf-8",
        )
        profile = RobotProfile(model_name="polygon", nav2_params_overlay=overlay)
        assert resolve_costmap_robot_radius(None, profile, "gazebo") is None

    def test_an_unreadable_overlay_gives_none(self, tmp_path: Path) -> None:
        profile = RobotProfile(model_name="gone", nav2_params_overlay=tmp_path / "missing.yaml")
        assert resolve_costmap_robot_radius(None, profile, "gazebo") is None


class TestResolveRobotTopSpeed:
    def test_config_value_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _never(*_a, **_k):
            raise AssertionError("params must not be read when the config names the cap")

        monkeypatch.setattr(_profile_mod, "load_effective_nav2_params", _never)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle", "top_speed_mps": 1.5})
        assert resolve_robot_top_speed(cfg, _WAFFLE, "gazebo") == (1.5, "config")

    def test_derived_from_effective_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            _profile_mod,
            "load_effective_nav2_params",
            lambda p, o, d: _controller_params("nav2_mppi_controller::MPPIController", vx_max=0.5),
        )
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle"})
        assert resolve_robot_top_speed(cfg, _WAFFLE, "gazebo") == (0.5, "nav2_params")

    def test_a_leading_slash_controller_block_is_read(self, tmp_path: Path) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            "/controller_server:\n  ros__parameters:\n    FollowPath:\n"
            "      plugin: nav2_mppi_controller::MPPIController\n      vx_max: 0.5\n",
            encoding="utf-8",
        )
        cfg = ProjectConfig(
            robot={"model": "turtlebot3_waffle"}, navigation={"nav2_params": params}
        )
        assert resolve_robot_top_speed(cfg, _WAFFLE, "gazebo") == (0.5, "nav2_params")

    def test_profile_when_stock_params_unresolvable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_profile_mod, "load_effective_nav2_params", lambda p, o, d: None)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle"})
        assert resolve_robot_top_speed(cfg, _WAFFLE, "gazebo") == (0.26, "profile")

    def test_unknown_when_nothing_names_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_profile_mod, "load_effective_nav2_params", lambda p, o, d: None)
        assert resolve_robot_top_speed(None, None, "gazebo") == (None, None)
        assert resolve_robot_top_speed(
            ProjectConfig(robot={"model": "custom", "urdf_path": "r.urdf"}), None, "gazebo"
        ) == (None, None)

    @staticmethod
    def _bake_cap(monkeypatch: pytest.MonkeyPatch, *, vx_max: float, pro: bool = True) -> None:
        monkeypatch.setattr(
            _profile_mod,
            "load_effective_nav2_params",
            lambda p, o, d: _controller_params(
                "nav2_mppi_controller::MPPIController", vx_max=vx_max
            ),
        )
        monkeypatch.setattr(
            _profile_mod,
            "_get_isaac_bake_speed_cap",
            lambda: (lambda top: top if top is not None else 0.5) if pro else None,
        )

    def test_the_isaac_bake_cap_counts_when_it_is_lower(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=1.0)
        cfg = ProjectConfig(robot={"model": "custom", "urdf_path": "r.urdf"})
        assert resolve_robot_top_speed(cfg, None, "isaac") == (0.5, "isaac_bake_cap")

    def test_a_lower_nav2_top_speed_stands_under_the_bake_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=0.3)
        cfg = ProjectConfig(robot={"model": "custom", "urdf_path": "r.urdf"})
        assert resolve_robot_top_speed(cfg, None, "isaac") == (0.3, "nav2_params")

    def test_the_configured_top_speed_is_the_bakes_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=1.0)
        cfg = ProjectConfig(robot={"model": "custom", "urdf_path": "r.urdf", "top_speed_mps": 1.2})
        assert resolve_robot_top_speed(cfg, None, "isaac") == (1.2, "config")

    @pytest.mark.parametrize(
        ("robot", "engine", "pro"),
        [
            ({"model": "custom", "urdf_path": "r.urdf", "isaac_usd_path": "r.usd"}, "isaac", True),
            ({"model": "custom", "urdf_path": "r.urdf"}, "gazebo", True),
            ({"model": "custom", "urdf_path": "r.urdf"}, "isaac", False),
        ],
    )
    def test_no_bake_cap_without_a_run_time_bake(
        self, monkeypatch: pytest.MonkeyPatch, robot: dict, engine: str, pro: bool
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=1.0, pro=pro)
        cfg = ProjectConfig(robot=robot)
        assert resolve_robot_top_speed(cfg, None, engine) == (1.0, "nav2_params")

    @staticmethod
    def _asset_profile(cap: float | None) -> RobotProfile:
        return RobotProfile(
            model_name="turtlebot3_waffle",
            isaac_asset=IsaacAssetConfig(usd_url_or_path="/w.usd", drive_speed_cap_mps=cap),
        )

    def test_the_drive_cap_of_a_shipped_asset_counts_on_isaac_when_it_is_lower(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=0.5)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle"})
        assert resolve_robot_top_speed(cfg, self._asset_profile(0.26), "isaac") == (
            0.26,
            "isaac_bake_cap",
        )

    def test_a_nav2_top_speed_at_the_drive_cap_stands(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=0.26)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle"})
        assert resolve_robot_top_speed(cfg, self._asset_profile(0.26), "isaac") == (
            0.26,
            "nav2_params",
        )

    def test_the_configured_top_speed_stands_over_the_drive_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=0.5)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle", "top_speed_mps": 0.4})
        assert resolve_robot_top_speed(cfg, self._asset_profile(0.26), "isaac") == (0.4, "config")

    @pytest.mark.parametrize(("cap", "engine"), [(None, "isaac"), (0.26, "gazebo")])
    def test_no_drive_cap_off_isaac_or_without_one(
        self, monkeypatch: pytest.MonkeyPatch, cap: float | None, engine: str
    ) -> None:
        self._bake_cap(monkeypatch, vx_max=0.5)
        cfg = ProjectConfig(robot={"model": "turtlebot3_waffle"})
        assert resolve_robot_top_speed(cfg, self._asset_profile(cap), engine) == (
            0.5,
            "nav2_params",
        )

    def test_user_params_file_is_read_verbatim(self, tmp_path: Path) -> None:
        params_file = tmp_path / "nav2_params.yaml"
        params_file.write_text(
            "controller_server:\n  ros__parameters:\n    controller_plugins: [FollowPath]\n"
            "    FollowPath:\n      plugin: nav2_regulated_pure_pursuit_controller::"
            "RegulatedPurePursuitController\n      desired_linear_vel: 0.8\n",
            encoding="utf-8",
        )
        cfg = ProjectConfig(
            robot={"model": "custom", "urdf_path": "r.urdf"},
            navigation={"nav2_params": str(params_file)},
        )
        assert resolve_robot_top_speed(cfg, None, "gazebo") == (0.8, "nav2_params")

    def test_unreadable_params_file_falls_through(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        cfg = ProjectConfig(
            robot={"model": "turtlebot3_waffle"},
            navigation={"nav2_params": str(tmp_path / "missing.yaml")},
        )
        with caplog.at_level("WARNING", logger="simsentry.robot_profile"):
            assert resolve_robot_top_speed(cfg, _WAFFLE, "gazebo") == (0.26, "profile")
        assert any("top-speed derivation" in r.message for r in caplog.records)

    def test_overlay_and_release_selected_per_engine(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[tuple] = []

        def _capture(params_path, overlay_path, distro):
            seen.append((params_path, overlay_path, distro))
            return None

        monkeypatch.setattr(_profile_mod, "load_effective_nav2_params", _capture)
        profile = RobotProfile(
            model_name="dual",
            nav2_params_overlay=Path("/gz.yaml"),
            isaac_nav2_params_overlay=Path("/isaac.yaml"),
        )
        resolve_robot_top_speed(None, profile, "gazebo")
        resolve_robot_top_speed(None, profile, "isaac")
        assert seen == [
            (None, Path("/gz.yaml"), "humble"),
            (None, Path("/isaac.yaml"), "jazzy"),
        ]

    @staticmethod
    def _only_humble_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        stock = tmp_path / "humble_nav2_params.yaml"
        stock.write_text(
            "controller_server:\n  ros__parameters:\n    controller_plugins: [FollowPath]\n"
            "    FollowPath:\n      plugin: dwb_core::DWBLocalPlanner\n"
            "      max_vel_x: 0.26\n      max_speed_xy: 0.26\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            "simsentry.adapters.nav2._release_nav2_default_params",
            lambda distro: stock if distro == "humble" else None,
        )
        monkeypatch.setattr("simsentry.adapters.nav2._resolve_nav2_default_params", lambda: stock)

    def test_gazebo_reads_humbles_stock_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._only_humble_installed(monkeypatch, tmp_path)
        profile = RobotProfile(model_name="both", top_speed_mps=0.5)
        assert resolve_robot_top_speed(None, profile, "gazebo") == (0.26, "nav2_params")

    def test_isaac_without_jazzy_takes_the_profile_not_humbles_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._only_humble_installed(monkeypatch, tmp_path)
        profile = RobotProfile(model_name="isaac_only", top_speed_mps=0.5)
        assert resolve_robot_top_speed(None, profile, "isaac") == (0.5, "profile")

    def test_nav2_overlay_for_falls_back_without_isaac_overlay(self) -> None:
        profile = RobotProfile(model_name="one", nav2_params_overlay=Path("/gz.yaml"))
        assert profile.nav2_overlay_for("isaac") == Path("/gz.yaml")
        assert RobotProfile(model_name="bare").nav2_overlay_for("gazebo") is None


_USD_OUTLINE = RobotOutline(footprint=_SQUARE, footprint_source=OUTLINE_SOURCE_USD)


class TestResolveRobotOutline:
    """The USD measurement counts only where a run would read the USD."""

    def test_isaac_usd_robot_takes_the_passed_measurement(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(
            robot=RobotConfig(model="custom", isaac_usd_path="/robots/r.usd"), engine="isaac"
        )
        outline = resolve_robot_outline(cfg, usd_outline=_USD_OUTLINE)
        assert outline is not None
        assert outline.footprint_source == OUTLINE_SOURCE_USD

    def test_isaac_usd_robot_without_a_measurement_has_no_outline(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(
            robot=RobotConfig(model="custom", isaac_usd_path="/robots/r.usd"), engine="isaac"
        )
        assert resolve_robot_outline(cfg) is None

    def test_gazebo_engine_ignores_the_usd_measurement(self, tmp_path: Path) -> None:
        cfg = ProjectConfig(robot=RobotConfig(model="custom", isaac_usd_path="/robots/r.usd"))
        cfg._config_dir = tmp_path
        assert resolve_robot_outline(cfg, usd_outline=_USD_OUTLINE) is None

    def test_config_footprint_wins_over_the_measurement(self) -> None:
        small = [(0.1, 0.1), (0.1, -0.1), (-0.1, -0.1), (-0.1, 0.1)]
        cfg = ProjectConfig(
            robot=RobotConfig(model="custom", isaac_usd_path="/robots/r.usd", footprint=small),
            engine="isaac",
        )
        outline = resolve_robot_outline(cfg, usd_outline=_USD_OUTLINE)
        assert outline is not None
        assert outline.footprint_source == OUTLINE_SOURCE_CONFIG
        assert outline.extent_m() == pytest.approx((0.2, 0.2))

    def test_builtin_model_keeps_its_profile_outline(self) -> None:
        cfg = ProjectConfig(robot=RobotConfig(model="turtlebot3_waffle"), engine="isaac")
        outline = resolve_robot_outline(cfg, usd_outline=_USD_OUTLINE)
        assert outline is not None
        assert outline.footprint_source == OUTLINE_SOURCE_PROFILE
