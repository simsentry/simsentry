# SPDX-License-Identifier: MIT
"""Tests for the static BYOS configuration lint behind ``simsentry doctor``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from simsentry.cli import main
from simsentry.collision_mesh import MissingMeshError, UnreadableMeshError
from simsentry.config import load_config
from simsentry.doctor import (
    DiffDriveFacts,
    DoctorReport,
    inspect_nav2_frames,
    parse_sdf_diff_drive,
    parse_urdf_facts,
    run_doctor,
)
from simsentry.robot_profile import materialize_custom_profile

FIXTURES_DIR = Path(__file__).parent / "fixtures"
DIFFBOT_URDF = FIXTURES_DIR / "robots" / "test_diffbot.urdf"
DIFFBOT_NAV2_PARAMS = FIXTURES_DIR / "nav2_params_diffbot.yaml"

_DEFAULT_LINKS = (
    "base_footprint",
    "base_link",
    "left_wheel_link",
    "right_wheel_link",
    "lidar_link",
)


def _diff_drive_block(
    *,
    ros_children: str = "",
    left_joint: str = "left_wheel_joint",
    right_joint: str = "right_wheel_joint",
    wheel_diameter: str | None = "0.20",
    max_wheel_acceleration: str | None = "1.0",
    extra: str = "",
) -> str:
    parts = []
    if ros_children:
        parts.append(f"<ros>{ros_children}</ros>")
    parts.append(f"<left_joint>{left_joint}</left_joint>")
    parts.append(f"<right_joint>{right_joint}</right_joint>")
    if wheel_diameter is not None:
        parts.append(f"<wheel_diameter>{wheel_diameter}</wheel_diameter>")
    if max_wheel_acceleration is not None:
        parts.append(f"<max_wheel_acceleration>{max_wheel_acceleration}</max_wheel_acceleration>")
    if extra:
        parts.append(extra)
    body = "\n      ".join(parts)
    return (
        "  <gazebo>\n"
        '    <plugin name="diff_drive" filename="libgazebo_ros_diff_drive.so">\n'
        f"      {body}\n"
        "    </plugin>\n"
        "  </gazebo>\n"
    )


def _lidar_block(
    *,
    remapping: str | None = "~/out:=scan",
    remap_tag: str = "remapping",
    output_type: str | None = "sensor_msgs/LaserScan",
    min_range: str | None = "0.12",
    include_plugin: bool = True,
) -> str:
    if min_range is not None:
        range_block = f"<range><min>{min_range}</min><max>12.0</max></range>"
    else:
        range_block = "<range><max>12.0</max></range>"
    plugin = ""
    if include_plugin:
        ros = f"<ros><{remap_tag}>{remapping}</{remap_tag}></ros>" if remapping else "<ros></ros>"
        out = f"<output_type>{output_type}</output_type>" if output_type else ""
        plugin = (
            '      <plugin name="scan_plugin" filename="libgazebo_ros_ray_sensor.so">\n'
            f"        {ros}\n"
            f"        {out}\n"
            "      </plugin>\n"
        )
    return (
        '  <gazebo reference="lidar_link">\n'
        '    <sensor type="ray" name="front_lidar">\n'
        f"      <ray>{range_block}</ray>\n"
        f"{plugin}"
        "    </sensor>\n"
        "  </gazebo>\n"
    )


_BASE_LINK_COLLISION = (
    '  <link name="base_link">\n'
    '    <collision><origin xyz="0 0 0.1"/>'
    '<geometry><box size="0.4 0.3 0.2"/></geometry></collision>\n'
    "  </link>"
)


def _urdf(*blocks: str, links: tuple[str, ...] = _DEFAULT_LINKS) -> str:
    link_xml = "\n".join(
        _BASE_LINK_COLLISION if name == "base_link" else f'  <link name="{name}"/>'
        for name in links
    )
    joints = (
        '  <joint name="left_wheel_joint" type="continuous">\n'
        '    <parent link="base_link"/><child link="left_wheel_link"/>\n'
        '    <axis xyz="0 1 0"/>\n'
        "  </joint>\n"
        '  <joint name="right_wheel_joint" type="continuous">\n'
        '    <parent link="base_link"/><child link="right_wheel_link"/>\n'
        '    <axis xyz="0 1 0"/>\n'
        "  </joint>\n"
    )
    if "base_footprint" in links and "base_link" in links:
        joints += (
            '  <joint name="base_joint" type="fixed">\n'
            '    <parent link="base_footprint"/><child link="base_link"/>\n'
            '    <origin xyz="0 0 0.05"/>\n'
            "  </joint>\n"
        )
    if "lidar_link" in links and "base_link" in links:
        joints += (
            '  <joint name="lidar_joint" type="fixed">\n'
            '    <parent link="base_link"/><child link="lidar_link"/>\n'
            '    <origin xyz="0.15 0 0.2"/>\n'
            "  </joint>\n"
        )
    return (
        '<?xml version="1.0"?>\n'
        '<robot name="lint_bot">\n'
        f"{link_xml}\n"
        f"{joints}"
        f"{''.join(blocks)}"
        "</robot>\n"
    )


def _clean_urdf() -> str:
    return _urdf(_diff_drive_block(), _lidar_block())


def _collisionless_urdf() -> str:
    return re.sub(r"<collision>.*?</collision>", "", _clean_urdf(), flags=re.DOTALL)


def _mesh_body_urdf(filename: str) -> str:
    return _clean_urdf().replace('<box size="0.4 0.3 0.2"/>', f'<mesh filename="{filename}"/>')


def _dae_file(path: Path) -> None:
    """Write an empty DAE file, which Gazebo finds and SimSentry does not read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _mesh_sdf(link: str, uri: str) -> str:
    return (
        f'<sdf version="1.7"><model name="m"><link name="{link}"><collision name="c">'
        f"<geometry><mesh><uri>{uri}</uri></mesh></geometry></collision></link></model></sdf>"
    )


_FOOTPRINT = "[[0.2, 0.15], [0.2, -0.15], [-0.2, -0.15], [-0.2, 0.15]]"


def _urdf_with_mast(*, top_z: float, mast_x: float = 0.4, min_range: str | None = "0.12") -> str:
    """A robot carrying one extra 0.1 m box, with the lidar at x 0.15, z 0.2 in base_link."""
    mast = (
        '  <link name="mast_link">\n'
        '    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>\n'
        "  </link>\n"
        '  <joint name="mast_joint" type="fixed">\n'
        '    <parent link="base_link"/><child link="mast_link"/>\n'
        f'    <origin xyz="{mast_x} 0 {top_z - 0.05}"/>\n'
        "  </joint>\n"
    )
    return _urdf(mast, _diff_drive_block(), _lidar_block(min_range=min_range))


def _write_project(
    tmp_path: Path,
    *,
    urdf_text: str | None = None,
    urdf_path: str | None = None,
    nav2_text: str | None = None,
    nav2_path: str | None = None,
    model: str = "custom",
    robot_extra: str = "",
    engine: str | None = None,
) -> Path:
    lines = ["robot:", f"  model: {model}"]
    if robot_extra:
        lines.extend(robot_extra.splitlines())
    if urdf_text is not None:
        target = tmp_path / "robot.urdf"
        target.write_text(urdf_text, encoding="utf-8")
        lines.append(f"  urdf_path: {target.name}")
    elif urdf_path is not None:
        lines.append(f"  urdf_path: {urdf_path}")
    if nav2_text is not None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text(nav2_text, encoding="utf-8")
        lines.extend(["navigation:", f"  nav2_params: {params.name}"])
    elif nav2_path is not None:
        lines.extend(["navigation:", f"  nav2_params: {nav2_path}"])
    if engine is not None:
        lines.append(f"engine: {engine}")
    config_file = tmp_path / "simsentry.yaml"
    config_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_file


def _report(tmp_path: Path, **kwargs) -> DoctorReport:
    config_file = _write_project(tmp_path, **kwargs)
    return run_doctor(load_config(config_path=config_file))


def _checks(report: DoctorReport, level: str | None = None) -> set[str]:
    return {f.check for f in report.findings if level is None or f.level == level}


def _messages(report: DoctorReport, check: str) -> list[str]:
    return [f.message for f in report.findings if f.check == check]


class TestParseUrdfFacts:
    """URDF fact extraction against the committed diffbot fixture."""

    def test_diffbot_fixture_facts(self) -> None:
        facts = parse_urdf_facts(DIFFBOT_URDF)

        assert "base_link" in facts.link_names
        assert "base_footprint" in facts.link_names
        assert "left_wheel_joint" in facts.joint_names
        assert "right_wheel_joint" in facts.joint_names

        dd = facts.diff_drive
        assert dd is not None
        assert dd.left_joints == ["left_wheel_joint"]
        assert dd.right_joints == ["right_wheel_joint"]
        assert dd.wheel_diameter_m == pytest.approx(0.20)
        assert dd.wheel_separation_m == pytest.approx(0.30)
        assert dd.max_wheel_acceleration == pytest.approx(1.0)
        assert dd.max_wheel_torque == pytest.approx(50.0)
        assert dd.publish_odom is True
        assert dd.publish_odom_tf is True
        assert dd.command_topic == "cmd_vel"
        assert dd.odometry_topic == "odom"
        assert dd.robot_base_frame == "base_footprint"
        assert dd.linear_accel_cap_mps2 == pytest.approx(1.0)

        assert len(facts.ray_sensors) == 1
        lidar = facts.ray_sensors[0]
        assert lidar.sensor_name == "lidar_sensor"
        assert lidar.has_ros_plugin is True
        assert lidar.lands_on_scan() is True
        assert lidar.output_type == "sensor_msgs/LaserScan"
        assert lidar.min_range_m == pytest.approx(0.12)

    def test_joint_types_and_the_joints_gz_keeps(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text(
            _clean_urdf().replace(
                "</robot>",
                '  <gazebo reference="lidar_joint">\n'
                "    <preserveFixedJoint>true</preserveFixedJoint>\n"
                "  </gazebo>\n"
                "</robot>",
            ),
            encoding="utf-8",
        )
        facts = parse_urdf_facts(urdf)

        by_name = {joint.name: joint for joint in facts.joints}
        assert by_name["left_wheel_joint"].joint_type == "continuous"
        assert by_name["lidar_joint"].joint_type == "fixed"
        assert facts.unmerged_fixed_joints == ["lidar_joint"]

    @pytest.mark.parametrize("key", ["preserveFixedJoint", "disableFixedJointLumping"])
    @pytest.mark.parametrize("value", ["true", "True", "yes", "1"])
    def test_either_lumping_option_in_any_truthy_spelling_keeps_the_joint(
        self, tmp_path: Path, key: str, value: str
    ) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text(
            _clean_urdf().replace(
                "</robot>",
                f'  <gazebo reference="lidar_joint">\n'
                f"    <{key}>{value}</{key}>\n"
                "  </gazebo>\n"
                "</robot>",
            ),
            encoding="utf-8",
        )
        assert parse_urdf_facts(urdf).unmerged_fixed_joints == ["lidar_joint"]

    def test_a_lumping_option_that_is_off_is_not_collected(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text(
            _clean_urdf().replace(
                "</robot>",
                '  <gazebo reference="lidar_joint">\n'
                "    <disableFixedJointLumping>false</disableFixedJointLumping>\n"
                "  </gazebo>\n"
                "</robot>",
            ),
            encoding="utf-8",
        )
        assert parse_urdf_facts(urdf).unmerged_fixed_joints == []

    def test_unparseable_xml_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "robot.urdf"
        bad.write_text("<robot><link", encoding="utf-8")
        with pytest.raises(ValueError, match="could not parse"):
            parse_urdf_facts(bad)

    def test_the_odometry_source_is_read_as_written(self, tmp_path: Path) -> None:
        urdf = tmp_path / "robot.urdf"
        urdf.write_text(
            _urdf(_diff_drive_block(extra="<odometry_source> 0 </odometry_source>")),
            encoding="utf-8",
        )
        dd = parse_urdf_facts(urdf).diff_drive
        assert dd is not None
        assert dd.odometry_source == "0"

    def test_the_diffbot_fixture_states_no_odometry_source(self) -> None:
        dd = parse_urdf_facts(DIFFBOT_URDF).diff_drive
        assert dd is not None
        assert dd.odometry_source is None

    def test_non_robot_root_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "robot.urdf"
        bad.write_text("<sdf></sdf>", encoding="utf-8")
        with pytest.raises(ValueError, match="expected <robot>"):
            parse_urdf_facts(bad)


class TestUrdfChecks:
    """URDF-side lint checks on synthetic robots."""

    def test_clean_urdf_no_errors_or_warnings(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf())
        assert _checks(report, "error") == set()
        assert _checks(report, "warning") == set()

    def test_namespace_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(ros_children="<namespace>/demo</namespace>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-namespace" in _checks(report, "warning")
        assert "/demo/odom" in _messages(report, "diff-drive-namespace")[0]

    def test_cmd_vel_remap_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(ros_children="<remapping>cmd_vel:=cmd_demo</remapping>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-remapping" in _checks(report, "warning")

    def test_argument_cmd_vel_remap_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(ros_children="<argument>cmd_vel:=cmd_demo</argument>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-remapping" in _checks(report, "warning")

    def test_identity_remap_not_flagged(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(ros_children="<remapping>odom:=/odom</remapping>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-remapping" not in _checks(report)

    def test_nonstandard_command_topic_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(extra="<command_topic>drive/cmd</command_topic>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-topics" in _checks(report, "warning")

    def test_publish_odom_false_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(extra="<publish_odom>false</publish_odom>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-publish-odom" in _checks(report, "warning")

    def test_publish_odom_tf_false_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(extra="<publish_odom_tf>false</publish_odom_tf>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-odom-tf" in _checks(report, "warning")

    def test_missing_wheel_joint_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(left_joint="phantom_joint"), _lidar_block())
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-joints" in _checks(report, "warning")
        assert "phantom_joint" in _messages(report, "diff-drive-joints")[0]

    def test_missing_diff_drive_warns(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_urdf(_lidar_block()))
        assert "diff-drive-missing" in _checks(report, "warning")

    def test_robot_base_frame_not_a_link_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(extra="<robot_base_frame>chassis</robot_base_frame>"),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-base-frame" in _checks(report, "warning")

    def test_accel_cap_reported(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf())
        assert "diff-drive-accel-cap" in _checks(report, "info")
        assert "rim acceleration to 1 m/s^2" in _messages(report, "diff-drive-accel-cap")[0]

    def test_accel_cap_is_the_plugin_value_whatever_the_wheel_size(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(wheel_diameter="0.066"), _lidar_block())
        report = _report(tmp_path, urdf_text=urdf)
        assert "rim acceleration to 1 m/s^2" in _messages(report, "diff-drive-accel-cap")[0]

    def test_a_zero_accel_cap_is_no_limit(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(max_wheel_acceleration="0"), _lidar_block())
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-accel-cap" not in _checks(report)

    def test_accel_cap_absent_when_not_derivable(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(max_wheel_acceleration=None), _lidar_block())
        report = _report(tmp_path, urdf_text=urdf)
        assert "diff-drive-accel-cap" not in _checks(report)

    def test_no_lidar_warns(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_urdf(_diff_drive_block()))
        assert "lidar-missing" in _checks(report, "warning")

    def test_lidar_without_plugin_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(), _lidar_block(include_plugin=False))
        report = _report(tmp_path, urdf_text=urdf)
        assert "lidar-plugin-missing" in _checks(report, "warning")

    def test_missing_scan_remap_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(), _lidar_block(remapping=None))
        report = _report(tmp_path, urdf_text=urdf)
        assert "lidar-scan-remap" in _checks(report, "warning")

    def test_argument_scan_remap_not_flagged(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(), _lidar_block(remap_tag="argument"))
        report = _report(tmp_path, urdf_text=urdf)
        assert "lidar-scan-remap" not in _checks(report)

    def test_missing_output_type_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(), _lidar_block(output_type=None))
        report = _report(tmp_path, urdf_text=urdf)
        assert "lidar-output-type" in _checks(report, "warning")
        assert "PointCloud2" in _messages(report, "lidar-output-type")[0]

    def test_wrong_output_type_warns(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(),
            _lidar_block(output_type="sensor_msgs/PointCloud2"),
        )
        report = _report(tmp_path, urdf_text=urdf)
        assert "lidar-output-type" in _checks(report, "warning")

    def test_min_range_reported(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf())
        assert "lidar-min-range" in _checks(report, "info")
        assert "0.12" in _messages(report, "lidar-min-range")[0]

    def test_a_shape_in_the_scan_plane_is_named(self, tmp_path: Path) -> None:
        """A mast ahead of the lidar at scan height is a permanent return."""
        report = _report(tmp_path, urdf_text=_urdf_with_mast(top_z=0.25))
        assert "lidar-sees-own-body" in _checks(report, "warning")
        message = _messages(report, "lidar-sees-own-body")[0]
        assert "mast_link" in message
        assert "crosses the scan plane" in message
        assert "0.200 m" in message
        assert "Nav2's costmap marks an obstacle on the robot itself." in message

    def test_a_shape_under_the_scan_plane_is_named_with_its_gap(self, tmp_path: Path) -> None:
        """The robot pitches, so a shape just under the plane still returns."""
        report = _report(tmp_path, urdf_text=_urdf_with_mast(top_z=0.185))
        message = _messages(report, "lidar-sees-own-body")[0]
        assert "15 mm under the scan plane" in message
        assert "crosses the scan plane" not in message

    def test_a_shape_well_under_the_scan_plane_is_not_named(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_urdf_with_mast(top_z=0.15))
        assert "lidar-sees-own-body" not in _checks(report)

    def test_a_shape_inside_the_sensor_min_range_is_not_named(self, tmp_path: Path) -> None:
        """A return nearer than min_range is outside the scan's valid range."""
        report = _report(tmp_path, urdf_text=_urdf_with_mast(top_z=0.25, mast_x=0.25))
        assert "lidar-sees-own-body" not in _checks(report)

    def test_a_sensor_without_a_min_range_names_every_shape_in_the_plane(
        self, tmp_path: Path
    ) -> None:
        report = _report(tmp_path, urdf_text=_urdf_with_mast(top_z=0.25, min_range=None))
        message = _messages(report, "lidar-sees-own-body")[0]
        assert "declares no min_range" in message

    def test_missing_base_footprint_warns_without_nav2_params(self, tmp_path: Path) -> None:
        links = tuple(n for n in _DEFAULT_LINKS if n != "base_footprint")
        urdf = _urdf(_diff_drive_block(), _lidar_block(), links=links)
        report = _report(tmp_path, urdf_text=urdf)
        assert "urdf-frame-links" in _checks(report, "warning")
        assert "base_footprint" in _messages(report, "urdf-frame-links")[0]

    def test_frame_links_check_suppressed_with_nav2_params(self, tmp_path: Path) -> None:
        links = tuple(n for n in _DEFAULT_LINKS if n != "base_footprint")
        urdf = _urdf(_diff_drive_block(), _lidar_block(), links=links)
        nav2 = "bt_navigator:\n  ros__parameters:\n    robot_base_frame: base_link\n"
        report = _report(tmp_path, urdf_text=urdf, nav2_text=nav2)
        assert "urdf-frame-links" not in _checks(report)
        assert "nav2-frame-link" not in _checks(report)

    def test_xacro_urdf_errors(self, tmp_path: Path) -> None:
        urdf = '<robot name="x"><link name="${prefix}_base"/></robot>'
        report = _report(tmp_path, urdf_text=urdf)
        assert "urdf-xacro" in _checks(report, "error")
        assert "xacro" in _messages(report, "urdf-xacro")[0]

    def test_urdf_path_unset_errors(self, tmp_path: Path) -> None:
        report = _report(tmp_path)
        assert "urdf-missing" in _checks(report, "error")

    def test_urdf_file_absent_errors(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_path="ghost.urdf")
        assert "urdf-missing" in _checks(report, "error")

    def test_builtin_model_skips_urdf_checks(self, tmp_path: Path) -> None:
        report = _report(tmp_path, model="turtlebot3_waffle")
        assert _checks(report) == {"config-robot-builtin", "robot-outline"}
        assert "your own robot (model: custom)" in _messages(report, "config-robot-builtin")[0]
        assert report.urdf_path is None
        assert "from profile" in _messages(report, "robot-outline")[0]


class TestExcludeLinksCheck:
    """``contact_exclude_links`` against the links gz sdf -p keeps."""

    def _exclude(self, name: str) -> str:
        return f"  contact_exclude_links:\n    - {name}\n"

    def test_fixed_joint_child_warns_and_names_the_parent(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_text=_clean_urdf(),
            robot_extra=self._exclude("lidar_link"),
            engine="gazebo",
        )
        [message] = _messages(report, "urdf-exclude-links")
        assert "lidar_link (joint lidar_joint, into base_link)" in message
        assert "preserveFixedJoint" in message
        assert "Excluding base_link instead also stops the parent's own contacts" in message
        assert _checks(report, "warning") == {"urdf-exclude-links"}

    def test_a_preserved_joint_is_silent(self, tmp_path: Path) -> None:
        urdf = _clean_urdf().replace(
            "</robot>",
            '  <gazebo reference="lidar_joint">\n'
            "    <preserveFixedJoint>true</preserveFixedJoint>\n"
            "  </gazebo>\n"
            "</robot>",
        )
        report = _report(
            tmp_path, urdf_text=urdf, robot_extra=self._exclude("lidar_link"), engine="gazebo"
        )
        assert _messages(report, "urdf-exclude-links") == []

    def test_a_link_on_a_moving_joint_is_silent(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_text=_clean_urdf(),
            robot_extra=self._exclude("left_wheel_link"),
            engine="gazebo",
        )
        assert _messages(report, "urdf-exclude-links") == []

    def test_no_exclusions_is_silent(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), engine="gazebo")
        assert _messages(report, "urdf-exclude-links") == []

    _BUMPER = (
        '  <link name="bumper_link"/>\n'
        '  <joint name="bumper_joint" type="fixed">\n'
        '    <parent link="base_link"/><child link="bumper_link"/>\n'
        '    <origin xyz="0.2 0 0.05"/>\n'
        "  </joint>\n"
    )

    def test_the_isaac_bake_folds_a_massless_fixed_link(self, tmp_path: Path) -> None:
        """On Isaac the URDF importer, not gz sdf -p, decides which links stay."""
        urdf = _clean_urdf().replace("</robot>", self._BUMPER + "</robot>")
        report = _report(
            tmp_path, urdf_text=urdf, robot_extra=self._exclude("bumper_link"), engine="isaac"
        )

        [message] = _messages(report, "urdf-exclude-links")
        assert "bumper_link (into base_link)" in message
        assert "Give the link an <inertial> to keep it." in message
        assert "preserveFixedJoint" not in message

    def test_the_isaac_bake_keeps_a_link_with_an_inertial(self, tmp_path: Path) -> None:
        bumper = self._BUMPER.replace(
            '<link name="bumper_link"/>',
            '<link name="bumper_link"><inertial><mass value="0.1"/>'
            '<inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>'
            "</inertial></link>",
        )
        urdf = _clean_urdf().replace("</robot>", bumper + "</robot>")
        report = _report(
            tmp_path, urdf_text=urdf, robot_extra=self._exclude("bumper_link"), engine="isaac"
        )

        assert _messages(report, "urdf-exclude-links") == []

    @pytest.mark.parametrize("link", ["lidar_link", "base_link"])
    def test_the_isaac_bake_keeps_the_lidar_and_the_chassis(
        self, tmp_path: Path, link: str
    ) -> None:
        report = _report(
            tmp_path, urdf_text=_clean_urdf(), robot_extra=self._exclude(link), engine="isaac"
        )

        assert _messages(report, "urdf-exclude-links") == []

    def test_the_isaac_bake_keeps_a_caster(self, tmp_path: Path) -> None:
        wheel = (
            '<link name="{name}"><collision><origin rpy="1.5708 0 0"/>'
            '<geometry><cylinder radius="0.05" length="0.02"/>'
            "</geometry></collision></link>"
        )
        caster = (
            '  <link name="caster_link"><collision><geometry><sphere radius="0.05"/>'
            "</geometry></collision></link>\n"
            '  <joint name="caster_joint" type="fixed">\n'
            '    <parent link="base_link"/><child link="caster_link"/>\n'
            '    <origin xyz="-0.15 0 0"/>\n'
            "  </joint>\n"
        )
        urdf = (
            _clean_urdf()
            .replace('<link name="left_wheel_link"/>', wheel.format(name="left_wheel_link"))
            .replace('<link name="right_wheel_link"/>', wheel.format(name="right_wheel_link"))
            .replace("</robot>", caster + "</robot>")
        )
        report = _report(
            tmp_path, urdf_text=urdf, robot_extra=self._exclude("caster_link"), engine="isaac"
        )

        assert _messages(report, "urdf-exclude-links") == []

    def test_isaac_with_a_usd_leaves_the_list_to_the_usd_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import simsentry.doctor as doctor_mod

        monkeypatch.setattr(doctor_mod, "inspect_usd_contract", lambda config: None)
        urdf = _clean_urdf().replace("</robot>", self._BUMPER + "</robot>")
        report = _report(
            tmp_path,
            urdf_text=urdf,
            robot_extra=self._exclude("bumper_link") + "  isaac_usd_path: robot.usd\n",
            engine="isaac",
        )

        assert _messages(report, "urdf-exclude-links") == []


class TestIsaacBakeDiffDrive:
    """On Isaac's ``robot.urdf_path`` path the bake reads the wheels from the diff-drive block."""

    def test_a_missing_block_is_an_error_the_run_refuses(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_urdf(_lidar_block()), engine="isaac")

        [message] = _messages(report, "diff-drive-missing")
        assert "diff-drive-missing" in _checks(report, "error")
        assert "bakes robot.urdf_path into a USD" in message
        assert "--wheel-joints, --wheel-radius and --wheel-separation" in message

    def test_a_missing_block_is_a_warning_on_gazebo(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_urdf(_lidar_block()), engine="gazebo")

        assert "diff-drive-missing" in _checks(report, "warning")

    def test_a_block_without_the_wheel_values_is_an_error(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), engine="isaac")

        [message] = _messages(report, "diff-drive-missing")
        assert "diff-drive-missing" in _checks(report, "error")
        assert "The block lacks a wheel_separation above 0, so the run refuses" in message

    def test_the_last_missing_wheel_value_is_joined_with_and(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(wheel_diameter=None), _lidar_block())
        report = _report(tmp_path, urdf_text=urdf, engine="isaac")

        [message] = _messages(report, "diff-drive-missing")
        assert (
            "The block lacks a wheel_diameter above 0 and a wheel_separation above 0, "
            "so the run refuses"
        ) in message

    def test_an_unknown_wheel_joint_is_an_error_the_run_refuses(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(
                left_joint="phantom_joint", extra="<wheel_separation>0.3</wheel_separation>"
            ),
            _lidar_block(),
        )
        report = _report(tmp_path, urdf_text=urdf, engine="isaac")

        [message] = _messages(report, "diff-drive-joints")
        assert "diff-drive-joints" in _checks(report, "error")
        assert "['phantom_joint']" in message
        assert "so it refuses the robot" in message
        assert "The plugin cannot drive" not in message

    def test_a_complete_block_passes(self, tmp_path: Path) -> None:
        urdf = _urdf(
            _diff_drive_block(extra="<wheel_separation>0.3</wheel_separation>"), _lidar_block()
        )
        report = _report(tmp_path, urdf_text=urdf, engine="isaac")

        assert _messages(report, "diff-drive-missing") == []

    def test_the_gazebo_plugin_settings_are_not_read(self, tmp_path: Path) -> None:
        block = _diff_drive_block(
            ros_children="<namespace>/robot</namespace><remapping>cmd_vel:=cmd</remapping>",
            extra=(
                "<wheel_separation>0.3</wheel_separation>"
                "<publish_odom>false</publish_odom><publish_odom_tf>false</publish_odom_tf>"
                "<robot_base_frame>chassis</robot_base_frame>"
            ),
        )
        urdf = _urdf(block, _lidar_block())
        (tmp_path / "g").mkdir()
        (tmp_path / "i").mkdir()
        gazebo = _checks(_report(tmp_path / "g", urdf_text=urdf, engine="gazebo"), "warning")
        isaac = _checks(_report(tmp_path / "i", urdf_text=urdf, engine="isaac"))

        gazebo_only = {
            "diff-drive-namespace",
            "diff-drive-remapping",
            "diff-drive-publish-odom",
            "diff-drive-odom-tf",
            "diff-drive-base-frame",
        }
        assert gazebo_only <= gazebo
        assert not gazebo_only & isaac
        assert "diff-drive-accel-cap" in isaac


class TestMapYamlFilename:
    """On Humble (Gazebo) nav2_bringup fills the map path only into a key the file holds."""

    _MAP = "map_server:\n  ros__parameters:\n    yaml_filename: ''\n"

    def test_a_file_without_the_key_is_an_error(self, tmp_path: Path) -> None:
        nav2 = "amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2, engine="gazebo")

        [message] = _messages(report, "nav2-map-yaml")
        assert "nav2-map-yaml" in _checks(report, "error")
        assert "Nav2 aborts its bringup" in message

    @pytest.mark.parametrize(
        "nav2",
        [
            "map_server:\n  ros__parameters:\n    yaml_filename: ''\n",
            "/map_server:\n  ros__parameters:\n    yaml_filename: map.yaml\n",
            "/**:\n  ros__parameters:\n    yaml_filename: ''\n",
        ],
    )
    def test_a_key_that_reaches_map_server_passes(self, tmp_path: Path, nav2: str) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2, engine="gazebo")

        assert _messages(report, "nav2-map-yaml") == []

    def test_another_nodes_key_does_not_count(self, tmp_path: Path) -> None:
        nav2 = "amcl:\n  ros__parameters:\n    yaml_filename: map.yaml\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2, engine="gazebo")

        assert "nav2-map-yaml" in _checks(report, "error")

    def test_jazzy_passes_the_map_whatever_the_file_holds(self, tmp_path: Path) -> None:
        nav2 = "amcl:\n  ros__parameters:\n    base_frame_id: base_link\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2, engine="isaac")

        assert _messages(report, "nav2-map-yaml") == []


class TestDiffDriveOdometry:
    """Whether the plugin publishes the robot's world pose on ``/odom``."""

    @pytest.mark.parametrize("source", [None, "1", " 1 "])
    def test_the_world_source_and_its_default(self, source: str | None) -> None:
        assert DiffDriveFacts(odometry_source=source).publishes_world_odometry is True

    @pytest.mark.parametrize("source", ["0", "2", "world", ""])
    def test_every_other_value(self, source: str) -> None:
        assert DiffDriveFacts(odometry_source=source).publishes_world_odometry is False


class TestParseSdfDiffDrive:
    """The diff drive a robot SDF's model runs."""

    def _sdf(self, tmp_path: Path, model_children: str, *, bare_model: bool = False) -> Path:
        model = f'<model name="r"><link name="base_footprint"/>{model_children}</model>'
        path = tmp_path / "robot.sdf"
        path.write_text(model if bare_model else f'<sdf version="1.7">{model}</sdf>')
        return path

    def test_reads_the_model_plugin(self, tmp_path: Path) -> None:
        sdf = self._sdf(
            tmp_path,
            '<plugin name="dd" filename="libgazebo_ros_diff_drive.so">'
            "<left_joint>l</left_joint><odometry_source>0</odometry_source></plugin>",
        )
        dd = parse_sdf_diff_drive(sdf)
        assert dd is not None
        assert dd.left_joints == ["l"]
        assert dd.odometry_source == "0"

    def test_a_model_root_is_read_too(self, tmp_path: Path) -> None:
        sdf = self._sdf(
            tmp_path,
            '<plugin name="dd" filename="libgazebo_ros_diff_drive.so"/>',
            bare_model=True,
        )
        assert parse_sdf_diff_drive(sdf) == DiffDriveFacts()

    def test_no_diff_drive_is_none(self, tmp_path: Path) -> None:
        sdf = self._sdf(tmp_path, '<plugin name="p3d" filename="libgazebo_ros_p3d.so"/>')
        assert parse_sdf_diff_drive(sdf) is None

    def test_no_model_raises(self, tmp_path: Path) -> None:
        sdf = tmp_path / "world.sdf"
        sdf.write_text('<sdf version="1.7"><world name="w"/></sdf>')
        with pytest.raises(ValueError, match="no <model>"):
            parse_sdf_diff_drive(sdf)

    def test_an_unreadable_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="could not parse SDF"):
            parse_sdf_diff_drive(tmp_path / "missing.sdf")


class TestOdometrySourceCheck:
    """``diff-drive-odometry-source`` says what the zone gates read."""

    def _report(self, tmp_path: Path, source: str | None, engine: str = "gazebo") -> DoctorReport:
        extra = "" if source is None else f"<odometry_source>{source}</odometry_source>"
        return _report(
            tmp_path,
            urdf_text=_urdf(_diff_drive_block(extra=extra), _lidar_block()),
            engine=engine,
        )

    def test_wheel_odometry_is_named_with_what_the_run_does(self, tmp_path: Path) -> None:
        report = self._report(tmp_path, "0")
        [finding] = [f for f in report.findings if f.check == "diff-drive-odometry-source"]
        assert finding.level == "info"
        assert "odometry_source 0" in finding.message
        assert "[ground-truth]" in finding.message

    @pytest.mark.parametrize("source", ["2", "world"])
    def test_a_value_the_plugin_does_not_read_warns(self, tmp_path: Path, source: str) -> None:
        report = self._report(tmp_path, source)
        [finding] = [f for f in report.findings if f.check == "diff-drive-odometry-source"]
        assert finding.level == "warning"
        assert f"odometry_source '{source}'" in finding.message
        assert "Set 0 or 1" in finding.message

    @pytest.mark.parametrize("source", [None, "1"])
    def test_the_world_source_is_silent(self, tmp_path: Path, source: str | None) -> None:
        assert _messages(self._report(tmp_path, source), "diff-drive-odometry-source") == []

    def test_isaac_reads_no_gazebo_plugin(self, tmp_path: Path) -> None:
        report = self._report(tmp_path, "0", engine="isaac")
        assert _messages(report, "diff-drive-odometry-source") == []


class TestWheelTorqueCheck:
    """``diff-drive-wheel-torque`` names a drive plugin that gives the wheels no torque."""

    def _report(self, tmp_path: Path, torque: str | None, engine: str = "gazebo") -> DoctorReport:
        extra = "" if torque is None else f"<max_wheel_torque>{torque}</max_wheel_torque>"
        return _report(
            tmp_path,
            urdf_text=_urdf(_diff_drive_block(extra=extra), _lidar_block()),
            engine=engine,
        )

    @pytest.mark.parametrize("torque", ["0", "0.0", "-1"])
    def test_no_torque_warns(self, tmp_path: Path, torque: str) -> None:
        report = self._report(tmp_path, torque)
        [finding] = [f for f in report.findings if f.check == "diff-drive-wheel-torque"]
        assert finding.level == "warning"
        assert f"max_wheel_torque {float(torque):g}" in finding.message
        assert "cannot drive" in finding.message
        assert "Set it above 0" in finding.message

    @pytest.mark.parametrize("torque", [None, "5", "0.01"])
    def test_a_torque_above_zero_is_silent(self, tmp_path: Path, torque: str | None) -> None:
        assert _messages(self._report(tmp_path, torque), "diff-drive-wheel-torque") == []

    def test_isaac_reads_no_gazebo_plugin(self, tmp_path: Path) -> None:
        report = self._report(tmp_path, "0", engine="isaac")
        assert _messages(report, "diff-drive-wheel-torque") == []


class TestRobotOutlineFindings:
    """The resolved outline is reported; what cannot be derived is named."""

    def test_clean_urdf_reports_derived_outline(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf())
        message = _messages(report, "robot-outline")[0]
        assert "0.40 x 0.30 m" in message
        assert "bounding radius 0.25 m" in message
        assert "footprint from urdf" in message
        assert "lidar at (0.150, 0.000) m" in message
        assert "frame 'lidar_link'" in message
        assert "robot-scan-offset-unknown" not in _checks(report)

    def test_a_urdf_without_collisions_warns_outline_unknown(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_collisionless_urdf())
        assert "robot-outline-unknown" in _checks(report, "warning")
        assert "The URDF has no collision shape" in _messages(report, "robot-outline-unknown")[0]
        assert "robot.footprint" in _messages(report, "robot-outline-unknown")[0]
        assert "robot-outline" not in _checks(report)

    def test_an_stl_body_is_measured(self, tmp_path: Path, write_box_stl) -> None:
        write_box_stl(tmp_path / "meshes" / "body.stl", (0.4, 0.3, 0.2))
        report = _report(tmp_path, urdf_text=_mesh_body_urdf("meshes/body.stl"))
        assert "0.40 x 0.30 m" in _messages(report, "robot-outline")[0]
        assert "robot-mesh-unreadable" not in _checks(report)

    def test_an_unreadable_mesh_is_an_error(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "body.dae")
        report = _report(tmp_path, urdf_text=_mesh_body_urdf("meshes/body.dae"))
        assert "robot-mesh-unreadable" in _checks(report, "error")
        (message,) = _messages(report, "robot-mesh-unreadable")
        assert message.count("link 'base_link' uses meshes/body.dae") == 1
        assert "Set robot.footprint and robot.spawn_z_offset in simsentry.yaml" in message
        assert "robot-outline-unknown" not in _checks(report)
        assert "robot-outline" not in _checks(report)

    def test_a_configured_footprint_leaves_the_spawn_height(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "body.dae")
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.dae"),
            robot_extra=f"  footprint: {_FOOTPRINT}\n",
        )
        (message,) = _messages(report, "robot-mesh-unreadable")
        assert message.startswith("SimSentry cannot measure the robot's Gazebo spawn height")
        assert "Set robot.spawn_z_offset in simsentry.yaml" in message
        assert "footprint from config" in _messages(report, "robot-outline")[0]
        assert "lidar at (0.150, 0.000) m" in _messages(report, "robot-outline")[0]

    def test_a_configured_spawn_offset_leaves_the_footprint(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "body.dae")
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.dae"),
            robot_extra="  spawn_z_offset: 0.05\n",
        )
        (message,) = _messages(report, "robot-mesh-unreadable")
        assert "Set robot.footprint in simsentry.yaml" in message

    def test_both_fields_set_need_no_mesh(self, tmp_path: Path) -> None:
        _dae_file(tmp_path / "meshes" / "body.dae")
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.dae"),
            robot_extra=f"  footprint: {_FOOTPRINT}\n  spawn_z_offset: 0.05\n",
        )
        assert "robot-mesh-unreadable" not in _checks(report)

    def test_a_mesh_named_by_url_is_an_error_whatever_is_set(self, tmp_path: Path) -> None:
        url = "https://fuel.example.com/1.0/a/models/part/1/files/meshes/body.stl"
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf(url),
            robot_extra=f"  footprint: {_FOOTPRINT}\n  spawn_z_offset: 0.05\n",
        )
        assert "robot-url-reference" in _checks(report, "error")
        (message,) = _messages(report, "robot-url-reference")
        assert message.startswith(
            f"The robot references a file by URL: link 'base_link' uses {url}."
        )

    def test_a_url_is_reported_in_place_of_the_mesh_checks(self, tmp_path: Path) -> None:
        """A run refuses the URL first, so the settings the mesh check names would not help."""
        report = _report(
            tmp_path, urdf_text=_mesh_body_urdf("https://fuel.example.com/meshes/body.dae")
        )
        assert "robot-url-reference" in _checks(report, "error")
        assert "robot-mesh-unreadable" not in _checks(report)
        assert "robot-mesh-missing" not in _checks(report)

    def test_a_hand_authored_sdf_is_read_for_its_own_urls(
        self, tmp_path: Path, write_box_stl
    ) -> None:
        write_box_stl(tmp_path / "meshes" / "body.stl", (0.4, 0.3, 0.2))
        url = "https://fuel.example.com/1.0/a/models/part"
        (tmp_path / "robot.sdf").write_text(
            f'<sdf version="1.7"><model name="m"><include><uri>{url}</uri></include></model></sdf>',
            encoding="utf-8",
        )
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.stl"),
            robot_extra="  sdf_path: robot.sdf\n",
        )
        (message,) = _messages(report, "robot-url-reference")
        assert f"an include uses {url}" in message
        assert "not as an include of a local copy" in message

    def test_isaac_reads_no_url(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("https://fuel.example.com/meshes/body.stl"),
            engine="isaac",
        )
        assert "robot-url-reference" not in _checks(report)

    def test_a_hand_authored_sdf_names_its_own_meshes(self, tmp_path: Path, write_box_stl) -> None:
        write_box_stl(tmp_path / "meshes" / "body.stl", (0.4, 0.3, 0.2))
        _dae_file(tmp_path / "meshes" / "chassis.dae")
        (tmp_path / "robot.sdf").write_text(
            _mesh_sdf("chassis", "meshes/chassis.dae"), encoding="utf-8"
        )
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.stl"),
            robot_extra="  sdf_path: robot.sdf\n",
        )
        (message,) = _messages(report, "robot-mesh-unreadable")
        assert "link 'chassis' uses meshes/chassis.dae" in message
        assert "base_link" not in message
        assert "Set robot.spawn_z_offset in simsentry.yaml" in message
        assert "0.40 x 0.30 m" in _messages(report, "robot-outline")[0]

    @pytest.mark.parametrize("footprint", [None, _FOOTPRINT])
    @pytest.mark.parametrize("spawn_z_offset", [None, 0.05])
    @pytest.mark.parametrize(
        ("urdf_mesh", "sdf_mesh", "gazebo_finds"),
        [
            ("meshes/body.dae", "meshes/body.dae", True),
            ("meshes/gone.dae", "meshes/gone.dae", False),
            ("package://robot/meshes/body.stl", "model://robot/meshes/body.stl", False),
        ],
    )
    def test_doctor_names_what_the_run_refuses(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        write_box_stl,
        footprint: str | None,
        spawn_z_offset: float | None,
        urdf_mesh: str,
        sdf_mesh: str,
        gazebo_finds: bool,
    ) -> None:
        # The package's mesh is found under AMENT_PREFIX_PATH only, where Gazebo does not look.
        write_box_stl(tmp_path / "install/share/robot/meshes/body.stl", (0.4, 0.3, 0.2))
        _dae_file(tmp_path / "meshes" / "body.dae")
        monkeypatch.setenv("GAZEBO_RESOURCE_PATH", str(tmp_path / "resources"))
        monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path / "install"))
        monkeypatch.setenv("GAZEBO_MODEL_PATH", str(tmp_path / "models"))
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        extra = f"  footprint: {footprint}\n" if footprint is not None else ""
        if spawn_z_offset is not None:
            extra += f"  spawn_z_offset: {spawn_z_offset}\n"
        config_file = _write_project(
            tmp_path, urdf_text=_mesh_body_urdf(urdf_mesh), robot_extra=extra
        )
        converted = tmp_path / "converted.sdf"
        converted.write_text(_mesh_sdf("base_link", sdf_mesh), encoding="utf-8")
        monkeypatch.setattr(
            "simsentry.adapters.gazebo.urdf_to_sdf", lambda _urdf, output_dir=None: converted
        )
        config = load_config(config_path=config_file)
        refused: dict[str, list[str]] = {"robot-mesh-unreadable": [], "robot-mesh-missing": []}
        try:
            materialize_custom_profile(config, engine="gazebo")
        except UnreadableMeshError as exc:
            refused["robot-mesh-unreadable"] = [str(exc)]
        except MissingMeshError as exc:
            refused["robot-mesh-missing"] = [str(exc)]
        report = run_doctor(config)
        assert {check: _messages(report, check) for check in refused} == refused
        # No setting replaces a collision Gazebo cannot find.
        assert bool(refused["robot-mesh-missing"]) == (not gazebo_finds)

    def test_config_footprint_replaces_derived(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_text=_clean_urdf(),
            robot_extra="  footprint: [[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]",
        )
        message = _messages(report, "robot-outline")[0]
        assert "1.00 x 1.00 m" in message
        assert "footprint from config" in message
        assert "lidar at (0.150, 0.000) m" in message

    def test_missing_lidar_warns_scan_offset_unknown(self, tmp_path: Path) -> None:
        links = ("base_footprint", "base_link", "left_wheel_link", "right_wheel_link")
        report = _report(tmp_path, urdf_text=_urdf(_diff_drive_block(), links=links))
        assert "robot-scan-offset-unknown" in _checks(report, "warning")
        assert "lidar origin unknown" in _messages(report, "robot-outline")[0]

    def test_config_scan_offset_fills_missing_lidar(self, tmp_path: Path) -> None:
        links = ("base_footprint", "base_link", "left_wheel_link", "right_wheel_link")
        report = _report(
            tmp_path,
            urdf_text=_urdf(_diff_drive_block(), links=links),
            robot_extra="  scan_offset: {x: 0.1, y: 0.0, yaw: 3.1416}",
        )
        assert "robot-scan-offset-unknown" not in _checks(report)
        assert "yaw 3.14 rad (from config)" in _messages(report, "robot-outline")[0]


class TestNav2ParamsChecks:
    """Nav2 params sweep and URDF cross-checks."""

    def test_fixture_pair_flags_accel_mismatch(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_path=str(DIFFBOT_URDF),
            nav2_path=str(DIFFBOT_NAV2_PARAMS),
        )
        assert _checks(report, "error") == set()
        assert _checks(report, "warning") == {"nav2-accel-cap", "lidar-sees-own-body"}
        message = _messages(report, "nav2-accel-cap")[0]
        assert "2.5" in message
        assert "exceeds the 1 m/s^2 linear cap" in message
        assert "FollowPath" in message

    def test_fixture_pair_surfaces_geometry_values(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            urdf_path=str(DIFFBOT_URDF),
            nav2_path=str(DIFFBOT_NAV2_PARAMS),
        )
        assert len(_messages(report, "nav2-robot-radius")) == 2
        assert len(_messages(report, "nav2-max-vel")) == 1

    def test_foreign_plugin_flagged(self, tmp_path: Path) -> None:
        nav2 = (
            "controller_server:\n"
            "  ros__parameters:\n"
            '    controller_plugins: ["FollowPath"]\n'
            "    FollowPath:\n"
            '      plugin: "neo_local_planner2::NeoLocalPlanner"\n'
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-foreign-plugin" in _checks(report, "warning")
        message = _messages(report, "nav2-foreign-plugin")[0]
        assert "neo_local_planner2::NeoLocalPlanner" in message
        assert "controller_server.ros__parameters.FollowPath" in message

    def test_stock_plugins_not_flagged(self, tmp_path: Path) -> None:
        nav2 = (
            "planner_server:\n"
            "  ros__parameters:\n"
            "    GridBased:\n"
            '      plugin: "nav2_navfn_planner/NavfnPlanner"\n'
            "controller_server:\n"
            "  ros__parameters:\n"
            "    FollowPath:\n"
            '      plugin: "dwb_core::DWBLocalPlanner"\n'
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-foreign-plugin" not in _checks(report)

    def test_accel_within_cap_not_flagged(self, tmp_path: Path) -> None:
        nav2 = "controller_server:\n  ros__parameters:\n    FollowPath:\n      acc_lim_x: 0.8\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-accel-cap" not in _checks(report)

    def test_accel_check_skipped_without_urdf_cap(self, tmp_path: Path) -> None:
        urdf = _urdf(_diff_drive_block(max_wheel_acceleration=None), _lidar_block())
        nav2 = "controller_server:\n  ros__parameters:\n    FollowPath:\n      acc_lim_x: 2.5\n"
        report = _report(tmp_path, urdf_text=urdf, nav2_text=nav2)
        assert "nav2-accel-cap" not in _checks(report)

    def test_frame_not_a_link_warns(self, tmp_path: Path) -> None:
        nav2 = "amcl:\n  ros__parameters:\n    base_frame_id: ghost_frame\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-frame-link" in _checks(report, "warning")
        assert "ghost_frame" in _messages(report, "nav2-frame-link")[0]

    def test_frame_matching_link_not_flagged(self, tmp_path: Path) -> None:
        nav2 = "bt_navigator:\n  ros__parameters:\n    robot_base_frame: base_link\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-frame-link" not in _checks(report)

    def test_nav2_params_missing_file_errors(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_path="ghost.yaml")
        assert "nav2-params-missing" in _checks(report, "error")

    def test_nav2_params_invalid_yaml_errors(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text="foo: [1, 2\n")
        assert "nav2-params-parse" in _checks(report, "error")

    def test_nav2_params_node_name_ros_refuses_errors(self, tmp_path: Path) -> None:
        nav2 = "/local_costmap:\n  /local_costmap:\n    ros__parameters:\n      width: 3\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "'/local_costmap//local_costmap'" in _messages(report, "nav2-params-parse")[0]

    def test_nav2_params_block_under_a_namespace_errors_and_ends_the_nav2_checks(
        self, tmp_path: Path
    ) -> None:
        nav2 = (
            "/robot1/map_server:\n  ros__parameters:\n    yaml_filename: map.yaml\n"
            "/robot1/local_costmap/local_costmap:\n  ros__parameters:\n    robot_radius: 0.25\n"
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        [message] = _messages(report, "nav2-params-parse")
        assert (
            "'/robot1/local_costmap/local_costmap' names '/local_costmap/local_costmap'" in message
        )
        assert not message.startswith("Could not parse")
        assert "nav2-map-yaml" not in _checks(report)
        assert "nav2-robot-radius" not in _checks(report)

    def test_nav2_params_non_mapping_errors(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text="- a\n- b\n")
        assert "nav2-params-parse" in _checks(report, "error")

    def test_defaults_info_when_nav2_params_unset(self, tmp_path: Path) -> None:
        report = _report(tmp_path, urdf_text=_clean_urdf())
        assert "nav2-params-defaults" in _checks(report, "info")

    def test_radius_below_outline_warns(self, tmp_path: Path) -> None:
        nav2 = "local_costmap:\n  local_costmap:\n    ros__parameters:\n      robot_radius: 0.10\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-robot-radius-small" in _checks(report, "warning")
        message = _messages(report, "nav2-robot-radius-small")[0]
        assert message.startswith("local_costmap.local_costmap.ros__parameters.robot_radius = 0.1")
        assert "0.250 m" in message
        assert "nav2-robot-radius" not in _checks(report)

    def test_radius_at_outline_is_info(self, tmp_path: Path) -> None:
        nav2 = "local_costmap:\n  local_costmap:\n    ros__parameters:\n      robot_radius: 0.25\n"
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-robot-radius-small" not in _checks(report)
        assert "at or above" in _messages(report, "nav2-robot-radius")[0]

    def test_radius_nudge_without_outline(self, tmp_path: Path) -> None:
        urdf = _collisionless_urdf()
        nav2 = "local_costmap:\n  local_costmap:\n    ros__parameters:\n      robot_radius: 0.05\n"
        report = _report(tmp_path, urdf_text=urdf, nav2_text=nav2)
        assert "nav2-robot-radius-small" not in _checks(report)
        assert "check it encloses" in _messages(report, "nav2-robot-radius")[0]

    def test_footprint_not_enclosing_outline_warns(self, tmp_path: Path) -> None:
        nav2 = (
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            '      footprint: "[[0.1, 0.1], [0.1, -0.1], [-0.1, -0.1], [-0.1, 0.1]]"\n'
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-footprint-small" in _checks(report, "warning")
        message = _messages(report, "nav2-footprint-small")[0]
        assert "does not enclose the robot outline" in message
        assert "nav2-footprint" not in _checks(report)

    def test_footprint_enclosing_outline_is_info(self, tmp_path: Path) -> None:
        nav2 = (
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            '      footprint: "[[0.25, 0.2], [0.25, -0.2], [-0.25, -0.2], [-0.25, 0.2]]"\n'
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-footprint-small" not in _checks(report)
        assert (
            "encloses the robot outline (0.40 x 0.30 m)" in _messages(report, "nav2-footprint")[0]
        )

    def test_footprint_beside_radius_skips_radius_check(self, tmp_path: Path) -> None:
        nav2 = (
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      robot_radius: 0.05\n"
            '      footprint: "[[0.25, 0.2], [0.25, -0.2], [-0.25, -0.2], [-0.25, 0.2]]"\n'
        )
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "nav2-footprint-wins" in _checks(report, "info")
        assert "nav2-robot-radius-small" not in _checks(report)
        assert "nav2-robot-radius" not in _checks(report)

    def test_malformed_footprint_keeps_nudge(self, tmp_path: Path) -> None:
        nav2 = 'global_costmap:\n  global_costmap:\n    ros__parameters:\n      footprint: "0.3"\n'
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=nav2)
        assert "check the polygon" in _messages(report, "nav2-footprint")[0]
        assert "nav2-footprint-small" not in _checks(report)

    def test_builtin_profile_outline_cross_checks_radius(self, tmp_path: Path) -> None:
        nav2 = "local_costmap:\n  local_costmap:\n    ros__parameters:\n      robot_radius: 0.15\n"
        report = _report(tmp_path, model="turtlebot3_waffle", nav2_text=nav2)
        assert "nav2-robot-radius-small" in _checks(report, "warning")
        assert "0.238 m" in _messages(report, "nav2-robot-radius-small")[0]

    def test_foreign_plugin_checked_for_builtin_robot(self, tmp_path: Path) -> None:
        nav2 = (
            "controller_server:\n"
            "  ros__parameters:\n"
            "    FollowPath:\n"
            '      plugin: "neo_local_planner2::NeoLocalPlanner"\n'
        )
        report = _report(tmp_path, model="turtlebot3_waffle", nav2_text=nav2)
        assert "nav2-foreign-plugin" in _checks(report, "warning")
        assert "config-robot-builtin" in _checks(report, "info")


class TestNav2BaseFrame:
    """The Isaac path cross-checks the user's Nav2 frames against robot.base_frame.

    The robot publishes odometry to robot.base_frame, so a Nav2 node
    configured with another frame looks up a transform nothing publishes.
    """

    _MISMATCHED = (
        "amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n"
        "collision_monitor:\n  ros__parameters:\n    base_frame_id: base_footprint\n"
        "bt_navigator:\n  ros__parameters:\n    robot_base_frame: base_link\n"
    )
    _AGREED = (
        "amcl:\n  ros__parameters:\n    base_frame_id: base_link\n"
        "bt_navigator:\n  ros__parameters:\n    robot_base_frame: base_link\n"
    )

    def test_mismatch_warns_once_per_node(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path, engine="isaac", urdf_text=_clean_urdf(), nav2_text=self._MISMATCHED
        )

        messages = _messages(report, "nav2-base-frame")
        assert len(messages) == 2
        assert "nav2-base-frame" in _checks(report, "warning")
        assert any(m.startswith("amcl.ros__parameters.base_frame_id:") for m in messages)
        assert any(
            m.startswith("collision_monitor.ros__parameters.base_frame_id:") for m in messages
        )
        assert all("'base_footprint' is not robot.base_frame 'base_link'" in m for m in messages)

    def test_agreeing_frames_report_one_info(self, tmp_path: Path) -> None:
        report = _report(tmp_path, engine="isaac", urdf_text=_clean_urdf(), nav2_text=self._AGREED)

        assert "nav2-base-frame" not in _checks(report, "warning")
        assert "nav2-base-frame" in _checks(report, "info")
        assert "'base_link' (2 entries)" in _messages(report, "nav2-base-frame")[0]

    def test_gazebo_engine_skips_the_check(self, tmp_path: Path) -> None:
        """Gazebo derives its frames from the URDF, which nav2-frame-link covers."""
        report = _report(tmp_path, urdf_text=_clean_urdf(), nav2_text=self._MISMATCHED)

        assert "nav2-base-frame" not in _checks(report)

    def test_base_frame_setting_moves_the_target(self, tmp_path: Path) -> None:
        report = _report(
            tmp_path,
            engine="isaac",
            urdf_text=_clean_urdf(),
            nav2_text=self._MISMATCHED,
            robot_extra="  base_frame: base_footprint\n",
        )

        messages = _messages(report, "nav2-base-frame")
        assert len(messages) == 1
        assert messages[0].startswith("bt_navigator.ros__parameters.robot_base_frame:")
        assert "'base_link' is not robot.base_frame 'base_footprint'" in messages[0]

    @pytest.mark.parametrize(
        ("node_block", "effect"),
        [
            (
                "amcl:\n  ros__parameters:\n    base_frame_id: chassis\n",
                "Nav2 aborts its bringup. Under --parallel N above 1 the run's setup budget",
            ),
            (
                "local_costmap:\n  local_costmap:\n    ros__parameters:\n"
                "      robot_base_frame: chassis\n",
                "The run sets that key to at least the sim time at Nav2's launch plus 20 s. "
                "Under --parallel N above 1 the run's setup budget can run out first.",
            ),
            (
                "/global_costmap:\n  global_costmap:\n    ros__parameters:\n"
                "      robot_base_frame: chassis\n",
                "The run sets that key to at least the sim time at Nav2's launch plus 20 s. "
                "Under --parallel N above 1 the run's setup budget can run out first.",
            ),
            (
                "/local_costmap/local_costmap:\n  ros__parameters:\n"
                "    robot_base_frame: chassis\n",
                "The run sets that key to at least the sim time at Nav2's launch plus 20 s. "
                "Under --parallel N above 1 the run's setup budget can run out first.",
            ),
            (
                "bt_navigator:\n  ros__parameters:\n    robot_base_frame: chassis\n",
                "Nav2 starts, then aborts every goal as it arrives.",
            ),
            (
                "behavior_server:\n  ros__parameters:\n    robot_base_frame: chassis\n",
                "a recovery behavior such as spin or backup fails when it runs.",
            ),
            (
                "collision_monitor:\n  ros__parameters:\n    base_frame_id: chassis\n",
                "the collision monitor stops the robot on every cycle",
            ),
        ],
    )
    def test_each_node_names_what_the_mismatch_does(
        self, tmp_path: Path, node_block: str, effect: str
    ) -> None:
        report = _report(tmp_path, engine="isaac", urdf_text=_clean_urdf(), nav2_text=node_block)

        [message] = _messages(report, "nav2-base-frame")
        assert effect in message
        assert message.endswith("Set this key and robot.base_frame to the same frame.")
        if "amcl" not in node_block:
            assert "AMCL" not in message

    def test_a_node_it_does_not_know_gets_no_effect(self, tmp_path: Path) -> None:
        nav2 = "my_node:\n  ros__parameters:\n    robot_base_frame: chassis\n"
        report = _report(tmp_path, engine="isaac", urdf_text=_clean_urdf(), nav2_text=nav2)

        [message] = _messages(report, "nav2-base-frame")
        assert message.endswith(
            "so this node looks up a transform nothing publishes. Set this key and "
            "robot.base_frame to the same frame."
        )

    def test_report_carries_the_params_file(self, tmp_path: Path) -> None:
        config_file = _write_project(
            tmp_path, engine="isaac", urdf_text=_clean_urdf(), nav2_text=self._MISMATCHED
        )

        report = inspect_nav2_frames(load_config(config_path=config_file))

        assert report is not None
        assert report.params_path == tmp_path / "nav2_params.yaml"
        assert report.count_level("warning") == 2

    def test_no_report_without_isaac_or_params(self, tmp_path: Path) -> None:
        gazebo = _write_project(tmp_path, urdf_text=_clean_urdf(), nav2_text=self._MISMATCHED)
        assert inspect_nav2_frames(load_config(config_path=gazebo)) is None

        no_params = _write_project(tmp_path, engine="isaac", urdf_text=_clean_urdf())
        assert inspect_nav2_frames(load_config(config_path=no_params)) is None

        missing = _write_project(tmp_path, engine="isaac", nav2_path="ghost.yaml")
        assert inspect_nav2_frames(load_config(config_path=missing)) is None


class TestDoctorCli:
    """CLI surface: exit codes and output."""

    def test_no_config_found_exits_1(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SIMSENTRY_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor"])
        assert result.exit_code == 1
        assert "No simsentry.yaml" in result.output

    def test_missing_config_path_exits_1(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(tmp_path / "ghost.yaml")])
        assert result.exit_code == 1
        assert "Config error" in result.output

    def test_findings_are_advisory_exit_0(self, tmp_path: Path) -> None:
        urdf = '<robot name="x"><link name="${prefix}_base"/></robot>'
        config_file = _write_project(tmp_path, urdf_text=urdf)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0
        assert "urdf-xacro" in result.output
        assert "never gates" in result.output

    def test_clean_custom_setup_exit_0(self, tmp_path: Path) -> None:
        config_file = _write_project(tmp_path, urdf_text=_clean_urdf())
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0
        assert "diff-drive-accel-cap" in result.output

    def test_builtin_model_exit_0(self, tmp_path: Path) -> None:
        config_file = _write_project(tmp_path, model="turtlebot3_waffle")
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0
        assert "config-robot-builtin" in result.output

    def test_usd_robot_gets_the_frame_check_without_engine_in_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A robot described by a USD alone runs on Isaac only, so doctor checks it there."""
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        config_file = _write_project(
            tmp_path,
            robot_extra=_USD_ROBOT_EXTRA,
            nav2_text="amcl:\n  ros__parameters:\n    base_frame_id: base_link\n",
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0, result.output
        assert "Engine: isaac, the only engine custom runs on." in result.output
        assert "nav2-base-frame" in result.output

    def test_urdf_robot_keeps_the_config_engine(self, tmp_path: Path) -> None:
        config_file = _write_project(
            tmp_path,
            urdf_text=_clean_urdf(),
            nav2_text="amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n",
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0, result.output
        assert "Engine:" not in result.output
        assert "nav2-base-frame" not in result.output


from simsentry.doctor import (  # noqa: E402
    DoctorFinding,
    UsdContractReport,
    inspect_usd_contract,
)
from simsentry.robot_outline import OUTLINE_SOURCE_USD, RobotOutline  # noqa: E402

_USD_OUTLINE = RobotOutline(
    footprint=[(0.3, 0.2), (0.3, -0.2), (-0.3, -0.2), (-0.3, 0.2)],
    footprint_source=OUTLINE_SOURCE_USD,
)
_USD_ROBOT_EXTRA = "  isaac_usd_path: robot.usda\n  base_frame: base_footprint\n"


def _fake_inspector(findings: list[DoctorFinding], outline: RobotOutline | None = None):
    calls: list[tuple] = []

    def inspector(usd_ref: str, base_frame: str, *, exclude_links):
        calls.append((usd_ref, base_frame, list(exclude_links)))
        return UsdContractReport(usd_ref=usd_ref, findings=findings, outline=outline)

    return inspector, calls


class TestUsdContract:
    """A custom Isaac robot's USD is checked through the Pro hook; findings join the report."""

    def test_no_isaac_usd_means_no_report(self, tmp_path: Path) -> None:
        urdf_only = load_config(config_path=_write_project(tmp_path, urdf_text=_clean_urdf()))
        assert inspect_usd_contract(urdf_only) is None
        builtin = load_config(config_path=_write_project(tmp_path, model="turtlebot3_waffle"))
        assert inspect_usd_contract(builtin) is None

    def test_usd_only_robot_reports_the_contract_instead_of_urdf_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        finding = DoctorFinding(
            check="usd-chassis-prim", level="error", message="no base_footprint"
        )
        inspector, calls = _fake_inspector([finding], _USD_OUTLINE)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        report = _report(
            tmp_path,
            robot_extra=_USD_ROBOT_EXTRA + "  contact_exclude_links: [wheel_l]\n",
        )
        assert "urdf-missing" not in _checks(report)
        assert "usd-chassis-prim" in _checks(report, "error")
        assert report.usd_path == str(tmp_path / "robot.usda")
        assert report.urdf_path is None
        assert calls == [(str(tmp_path / "robot.usda"), "base_footprint", ["wheel_l"])]
        assert "from usd" in _messages(report, "robot-outline")[0]
        assert "robot-scan-offset-unknown" not in _checks(report)

    def test_without_pro_one_info_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        report = _report(tmp_path, robot_extra=_USD_ROBOT_EXTRA)
        assert "usd-lint-unavailable" in _checks(report, "info")
        assert "simsentry-pro" in _messages(report, "usd-lint-unavailable")[0]
        assert "urdf-missing" not in _checks(report)
        assert "robot-outline-unknown" not in _checks(report)

    def test_gazebo_urdf_without_outline_still_warns_when_the_usd_has_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inspector, _calls = _fake_inspector([], None)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        report = _report(tmp_path, urdf_text=_collisionless_urdf(), robot_extra=_USD_ROBOT_EXTRA)
        assert "robot-outline-unknown" in _checks(report, "warning")
        assert "robot-outline" not in _checks(report)

    def test_gazebo_urdf_without_outline_still_warns_without_pro(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        report = _report(tmp_path, urdf_text=_collisionless_urdf(), robot_extra=_USD_ROBOT_EXTRA)
        assert "usd-lint-unavailable" in _checks(report, "info")
        assert "robot-outline-unknown" in _checks(report, "warning")

    def test_gazebo_reports_an_unreadable_urdf_mesh_beside_a_usd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        _dae_file(tmp_path / "meshes" / "body.dae")
        report = _report(
            tmp_path,
            urdf_text=_mesh_body_urdf("meshes/body.dae"),
            robot_extra=_USD_ROBOT_EXTRA,
        )
        assert "robot-mesh-unreadable" in _checks(report, "error")

    def test_isaac_with_a_usd_does_not_read_the_urdf_meshes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inspector, _calls = _fake_inspector([], _USD_OUTLINE)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        report = _report(
            tmp_path,
            engine="isaac",
            urdf_text=_mesh_body_urdf("meshes/body.dae"),
            robot_extra=_USD_ROBOT_EXTRA,
        )
        assert "robot-mesh-unreadable" not in _checks(report)
        assert "from usd" in _messages(report, "robot-outline")[0]

    def test_isaac_without_a_usd_reads_the_urdf_meshes(self, tmp_path: Path) -> None:
        report = _report(tmp_path, engine="isaac", urdf_text=_mesh_body_urdf("meshes/body.dae"))
        (message,) = _messages(report, "robot-mesh-unreadable")
        assert "Set robot.footprint in simsentry.yaml" in message

    def test_isaac_leaves_a_missing_usd_outline_to_the_usd_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = DoctorFinding(check="usd-outline", level="warning", message="not measured")
        inspector, _calls = _fake_inspector([missing], None)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        report = _report(
            tmp_path, engine="isaac", urdf_text=_clean_urdf(), robot_extra=_USD_ROBOT_EXTRA
        )
        assert "usd-outline" in _checks(report, "warning")
        assert "robot-outline-unknown" not in _checks(report)
        assert "robot-scan-offset-unknown" not in _checks(report)

    def test_usd_outline_feeds_the_costmap_cross_check_on_isaac(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inspector, _calls = _fake_inspector([], _USD_OUTLINE)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n      robot_radius: 0.1\n",
            encoding="utf-8",
        )
        config_file = tmp_path / "simsentry.yaml"
        config_file.write_text(
            "robot:\n  model: custom\n" + _USD_ROBOT_EXTRA + "navigation:\n"
            f"  nav2_params: {params.name}\nengine: isaac\n",
            encoding="utf-8",
        )
        report = run_doctor(load_config(config_path=config_file))
        assert "nav2-robot-radius-small" in _checks(report, "warning")

    def test_urdf_outline_wins_on_gazebo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inspector, _calls = _fake_inspector([], _USD_OUTLINE)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        report = _report(tmp_path, urdf_text=_clean_urdf(), robot_extra=_USD_ROBOT_EXTRA)
        assert "from urdf" in _messages(report, "robot-outline")[0]
        assert report.urdf_path is not None
        assert report.usd_path is not None

    def test_doctor_cli_prints_the_usd_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        finding = DoctorFinding(check="usd-odom", level="info", message="publishes /odom")
        inspector, _calls = _fake_inspector([finding], _USD_OUTLINE)
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: inspector)
        config_file = _write_project(tmp_path, robot_extra=_USD_ROBOT_EXTRA)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["doctor", "--config", str(config_file)])
        assert result.exit_code == 0, result.output
        assert "Isaac USD   :" in result.output
        assert "usd-odom" in result.output
        assert "urdf-missing" not in result.output


def _axis_urdf(
    *,
    left_axis: str = "0 1 0",
    right_axis: str = "0 1 0",
    left_y: float = 0.2,
    right_y: float = -0.2,
    left_rpy: str = "0 0 0",
    right_rpy: str = "0 0 0",
    left_joint: str = "left_wheel_joint",
    right_joint: str = "right_wheel_joint",
    through_bogie: bool = False,
) -> str:
    """Build a minimal diff-drive URDF whose wheel geometry the test controls."""
    parent = "bogie_link" if through_bogie else "base_link"
    bogie = ""
    if through_bogie:
        bogie = (
            '  <link name="bogie_link"/>\n'
            '  <joint name="bogie_joint" type="fixed">\n'
            '    <parent link="base_link"/><child link="bogie_link"/>\n'
            '    <origin xyz="0 0 0.05" rpy="0 0 1.5708"/>\n'
            "  </joint>\n"
        )
    wheels = ""
    for name, child, y, axis, rpy in (
        (left_joint, "left_wheel_link", left_y, left_axis, left_rpy),
        (right_joint, "right_wheel_link", right_y, right_axis, right_rpy),
    ):
        wheels += (
            f'  <joint name="{name}" type="continuous">\n'
            f'    <parent link="{parent}"/><child link="{child}"/>\n'
            f'    <origin xyz="0 {y} 0" rpy="{rpy}"/>\n'
            f'    <axis xyz="{axis}"/>\n'
            "  </joint>\n"
        )
    return (
        '<?xml version="1.0"?>\n'
        '<robot name="axisbot">\n'
        '  <link name="base_link"/>\n'
        '  <link name="left_wheel_link"/>\n'
        '  <link name="right_wheel_link"/>\n'
        f"{bogie}{wheels}"
        f"{_diff_drive_block(left_joint=left_joint, right_joint=right_joint)}"
        "</robot>\n"
    )


def _axis_checks(tmp_path: Path, urdf_text: str) -> list[str]:
    """Return the drive-axis check ids the lint reports for *urdf_text*."""
    from simsentry.doctor import _check_drive_axes

    path = tmp_path / "axisbot.urdf"
    path.write_text(urdf_text, encoding="utf-8")
    return [f.check for f in _check_drive_axes(parse_urdf_facts(path))]


class TestDriveAxes:
    """The drive wheels must roll the way the plugin commands them.

    The plugin sends one sign of wheel speed to both sides, and ROS places
    ``+x`` forward with ``+y`` left, so a positive command turns a wheel about
    ``+y`` and drives the robot forward. These are the geometric ways a URDF
    breaks that, each of which otherwise surfaces only as a spent navigation
    budget and a ``goal_reached`` failure that blames the planner.
    """

    def test_a_correct_diff_drive_is_silent(self, tmp_path: Path) -> None:
        assert _axis_checks(tmp_path, _axis_urdf()) == []

    def test_opposed_axes_are_named(self, tmp_path: Path) -> None:
        """One axis flipped: the same command turns the wheels against each
        other, so the robot spins in place instead of driving."""
        checks = _axis_checks(tmp_path, _axis_urdf(right_axis="0 -1 0"))
        assert "diff-drive-axis-opposed" in checks

    def test_both_axes_inverted_are_named(self, tmp_path: Path) -> None:
        """Both axes flipped: a forward command drives the robot backwards and
        odometry integrates the same inverted sign."""
        checks = _axis_checks(tmp_path, _axis_urdf(left_axis="0 -1 0", right_axis="0 -1 0"))
        assert "diff-drive-axis-inverted" in checks
        assert "diff-drive-axis-opposed" not in checks

    def test_a_canted_axis_is_named(self, tmp_path: Path) -> None:
        """An axis along x does not roll the robot along x."""
        checks = _axis_checks(tmp_path, _axis_urdf(left_axis="1 0 0", right_axis="1 0 0"))
        assert "diff-drive-axis-cant" in checks

    def test_swapped_sides_are_named(self, tmp_path: Path) -> None:
        """left_joint on the robot's right: every angular command steers the
        opposite way."""
        checks = _axis_checks(tmp_path, _axis_urdf(left_y=-0.2, right_y=0.2))
        assert "diff-drive-side-swapped" in checks

    def test_a_rotated_joint_origin_is_composed_not_flagged(self, tmp_path: Path) -> None:
        """A wheel whose own frame is rolled a quarter turn, with a local z
        axis, rotates about +y in the base frame and is correct."""
        urdf = _axis_urdf(
            left_axis="0 0 1",
            right_axis="0 0 1",
            left_rpy="-1.5708 0 0",
            right_rpy="-1.5708 0 0",
        )
        assert _axis_checks(tmp_path, urdf) == []

    def test_an_intermediate_rotated_link_is_composed(self, tmp_path: Path) -> None:
        """The wheels hang off a link yawed a quarter turn, so their local +y
        is the base frame's -x: canted, and named as such rather than missed."""
        checks = _axis_checks(tmp_path, _axis_urdf(through_bogie=True))
        assert "diff-drive-axis-cant" in checks

    def test_no_axis_element_is_the_urdf_default(self, tmp_path: Path) -> None:
        """A joint with no <axis> rotates about URDF's default (1, 0, 0), which
        is canted for a wheel under an unrotated origin."""
        urdf = _axis_urdf().replace('    <axis xyz="0 1 0"/>\n', "")
        assert "<axis" not in urdf
        assert "diff-drive-axis-cant" in _axis_checks(tmp_path, urdf)

    def test_no_diff_drive_plugin_is_not_judged(self, tmp_path: Path) -> None:
        urdf = _axis_urdf().replace(
            _diff_drive_block(left_joint="left_wheel_joint", right_joint="right_wheel_joint"),
            "",
        )
        assert _axis_checks(tmp_path, urdf) == []
