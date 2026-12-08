# SPDX-License-Identifier: MIT
"""Tests for the record of what Nav2 reported about a drive."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from simsentry.eval.nav2_log import (
    FROZEN_FOOTPRINT_MIN_LINES,
    FROZEN_PLAN_MIN_LINES,
    FROZEN_TRANSFORM_MIN_LINES,
    MAX_DRIVE_LOG_LINES,
    FrozenTransform,
    HeartbeatLoss,
    LaunchException,
    Nav2DriveRecord,
    Nav2LogLine,
    ProcessDeath,
    find_frozen_transform,
    find_goal_succeeded_wall_s,
    describe_launch_end,
    find_heartbeat_loss,
    find_launch_exception,
    find_process_death,
    find_server_timeout_end,
    find_stale_input_lines,
    first_error_line,
    collision_monitor_activated,
    read_nav2_drive,
    resource_failure_line,
)

_BEGIN = (
    "[component_container_isolated-1] [INFO] [1726912340.100000000] [bt_navigator]: "
    "Begin navigating from current location (0.00, 0.00) to (14.10, 0.00)"
)


def _line(level: str, node: str, message: str, stamp: str = "1726912345.123456789") -> str:
    return f"[component_container_isolated-1] [{level}] [{stamp}] [{node}]: {message}"


def _write_log(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "nav2_container.log"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _texts(record: Nav2DriveRecord) -> list[str]:
    return [line.text for line in record.log_lines]


class TestDriveLogLines:
    def test_only_lines_after_the_goal_started_are_read(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("WARN", "amcl", "AMCL cannot publish a pose or update the transform"),
            _BEGIN,
            _line("ERROR", "controller_server", "Failed to make progress"),
        )
        record = read_nav2_drive(log, "")
        assert _texts(record) == ["controller_server: Failed to make progress"]

    def test_info_lines_are_left_out(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("INFO", "controller_server", "Received a goal, begin computing control effort."),
            _line("WARN", "behavior_server", "Collision Ahead - Exiting Spin"),
            _line("FATAL", "planner_server", "Lost the costmap"),
        )
        assert _texts(read_nav2_drive(log, "")) == [
            "behavior_server: Collision Ahead - Exiting Spin",
            "planner_server: Lost the costmap",
        ]

    def test_terminal_color_codes_are_stripped(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            f"\x1b[32m{_BEGIN}\x1b[0m",
            f"\x1b[31m{_line('ERROR', 'controller_server', 'Failed to make progress')}\x1b[0m",
        )
        assert _texts(read_nav2_drive(log, "")) == ["controller_server: Failed to make progress"]

    @pytest.mark.parametrize(
        ("node", "message"),
        [
            ("bt_navigator", "Goal failed"),
            ("controller_server", "[follow_path] [ActionServer] Aborting handle."),
            (
                "planner_server",
                "Planner loop missed its desired rate of 20.0000 Hz. Current loop rate is 3.1 Hz",
            ),
            ("controller_server", "Control loop missed its desired rate of 20.0000Hz"),
            ("BehaviorTreeEngine", "Behavior Tree tick rate 100.00 was exceeded!"),
            (
                "controller_server",
                "No goal checker was specified in parameter 'current_goal_checker'. Server "
                "will use only plugin loaded general_goal_checker . This warning will appear once.",
            ),
            (
                "controller_server",
                "No progress checker was specified in parameter 'current_progress_checker'.",
            ),
            ("tf_help", "Data time: 400s 166000000ns, Transform time: 430s 565000000ns"),
            (
                "global_costmap.global_costmap",
                "SpeedFilter: New filter mask arrived from /speed_filter_mask topic. "
                "Updating old filter mask.",
            ),
        ],
    )
    def test_lines_that_never_say_why_are_left_out(
        self, tmp_path: Path, node: str, message: str
    ) -> None:
        log = _write_log(tmp_path, _BEGIN, _line("WARN", node, message))
        assert read_nav2_drive(log, "").log_lines == []

    def test_a_packed_env_node_name_does_not_hide_a_noise_line(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", "env_0.controller_server", "No goal checker was specified."),
            _line("ERROR", "env_0.controller_server", "Failed to make progress"),
        )
        assert _texts(read_nav2_drive(log, "")) == [
            "env_0.controller_server: Failed to make progress"
        ]

    def test_a_goal_failed_line_with_more_text_is_kept(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, _line("ERROR", "planner", "Goal failed validation"))
        assert _texts(read_nav2_drive(log, "")) == ["planner: Goal failed validation"]

    def test_lines_that_differ_in_numbers_count_as_one(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line(
                "WARN", "planner_server", "GridBased: failed to create plan with tolerance 0.50."
            ),
            _line(
                "WARN", "planner_server", "GridBased: failed to create plan with tolerance 0.25."
            ),
            _line(
                "WARN", "planner_server", "GridBased: failed to create plan with tolerance 0.50."
            ),
        )
        record = read_nav2_drive(log, "")
        assert record.log_lines == [
            Nav2LogLine(
                text="planner_server: GridBased: failed to create plan with tolerance 0.50.",
                count=3,
            )
        ]

    def test_the_same_message_from_two_nodes_is_two_lines(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("ERROR", "DWBLocalPlanner", "No valid trajectories out of 43! "),
            _line("ERROR", "controller_server", "No valid trajectories out of 43! "),
        )
        assert _texts(read_nav2_drive(log, "")) == [
            "DWBLocalPlanner: No valid trajectories out of 43!",
            "controller_server: No valid trajectories out of 43!",
        ]

    def test_lines_keep_the_order_first_logged(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("ERROR", "controller_server", "Failed to make progress"),
            _line("WARN", "behavior_server", "Collision Ahead - Exiting Spin"),
            _line("ERROR", "behavior_server", "spin failed"),
            _line("ERROR", "controller_server", "Failed to make progress"),
        )
        record = read_nav2_drive(log, "")
        assert record.describe_lines() == [
            "controller_server: Failed to make progress (2 times)",
            "behavior_server: Collision Ahead - Exiting Spin",
            "behavior_server: spin failed",
        ]

    def test_lines_past_the_limit_are_counted(self, tmp_path: Path) -> None:
        extra = 2
        lines = [
            _line("WARN", f"node_{chr(ord('a') + i)}", "something went wrong")
            for i in range(MAX_DRIVE_LOG_LINES + extra)
        ]
        record = read_nav2_drive(_write_log(tmp_path, _BEGIN, *lines), "")
        assert len(record.log_lines) == MAX_DRIVE_LOG_LINES
        assert record.lines_left_out == extra
        assert record.describe_lines()[-1] == "2 more distinct lines are in the log"

    def test_one_line_past_the_limit_is_named_in_the_singular(self) -> None:
        record = Nav2DriveRecord(lines_left_out=1)
        assert record.describe_left_out() == "1 more distinct line is in the log"

    def test_a_line_from_a_plugin_that_prints_unbounded_text_is_cut(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, _line("WARN", "plugin", "x" * 1000))
        (line,) = read_nav2_drive(log, "").log_lines
        assert len(line.text) == 300

    def test_a_missing_log_reads_no_lines(self, tmp_path: Path) -> None:
        record = read_nav2_drive(tmp_path / "nav2_container.log", "")
        assert record == Nav2DriveRecord()

    def test_a_log_that_shows_no_goal_started_reads_no_lines(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _line("ERROR", "controller_server", "Failed to make progress"))
        assert read_nav2_drive(log, "").log_lines == []


class TestResultError:
    _JAZZY_SUCCESS = (
        "Goal accepted with ID: 37d2adff3af1404e914002a089e8a588\n\n"
        "Result:\n    error_code: 0\nerror_msg: ''\n\n"
        "Goal finished with status: SUCCEEDED\n"
    )

    def test_a_jazzy_success_records_no_error(self, tmp_path: Path) -> None:
        record = read_nav2_drive(tmp_path / "missing.log", self._JAZZY_SUCCESS)
        assert record.error_code == 0
        assert record.error_msg == ""
        assert record.describe_result() is None

    def test_a_jazzy_abort_records_the_code_and_message(self, tmp_path: Path) -> None:
        output = (
            "Result:\n    error_code: 105\nerror_msg: 'Failed to make progress'\n\n"
            "Goal finished with status: ABORTED\n"
        )
        record = read_nav2_drive(tmp_path / "missing.log", output)
        assert (record.error_code, record.error_msg) == (105, "Failed to make progress")
        assert record.describe_result() == (
            "Nav2's result: error code 105 (Failed to make progress)"
        )

    def test_a_quoted_message_is_read_as_its_text(self, tmp_path: Path) -> None:
        output = 'Result:\n    error_code: 204\nerror_msg: "Goal is off the map: (500, 500)"\n'
        record = read_nav2_drive(tmp_path / "missing.log", output)
        assert record.error_msg == "Goal is off the map: (500, 500)"

    def test_a_code_with_no_message_prints_the_code(self) -> None:
        assert Nav2DriveRecord(error_code=206).describe_result() == (
            "Nav2's result: error code 206"
        )

    def test_a_humble_result_holds_no_error(self, tmp_path: Path) -> None:
        output = "Result:\n    result: {}\n\nGoal finished with status: ABORTED\n"
        record = read_nav2_drive(tmp_path / "missing.log", output)
        assert (record.error_code, record.error_msg) == (None, None)

    def test_output_with_no_result_holds_no_error(self, tmp_path: Path) -> None:
        record = read_nav2_drive(tmp_path / "missing.log", "Goal accepted with ID: 1\n")
        assert (record.error_code, record.error_msg) == (None, None)


class TestFirstErrorLine:
    def test_the_lifecycle_exception_line_gives_way_to_its_text(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("INFO", "map_server", "Configuring"),
            _line("ERROR", "map_server", "Caught exception in callback for transition 10"),
            _line(
                "ERROR",
                "map_server",
                "Original error: parameter 'yaml_filename' is not initialized",
            ),
            _line(
                "FATAL",
                "map_server",
                "Lifecycle node map_server does not have error state implemented",
            ),
            _line(
                "ERROR", "controller_server", "Original error: No critics defined for FollowPath"
            ),
        )
        assert first_error_line(log) == (
            "map_server: Original error: parameter 'yaml_filename' is not initialized"
        )

    def test_a_warning_is_not_an_error(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("WARN", "amcl", "AMCL cannot publish a pose or update the transform"),
            _line("FATAL", "controller_server", "Failed to create controller. Exception: x"),
        )
        assert first_error_line(log) == (
            "controller_server: Failed to create controller. Exception: x"
        )

    def test_color_codes_are_removed(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            "\x1b[31m"
            + _line("ERROR", "bt_navigator", "Error loading XML file: bt.xml")
            + "\x1b[0m",
        )
        assert first_error_line(log) == "bt_navigator: Error loading XML file: bt.xml"

    def test_a_launch_line_without_a_stamp_is_not_nav2s(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            "[ERROR] [component_container_isolated-1]: process has died [pid 4, exit code -11]",
        )
        assert first_error_line(log) is None

    def test_a_missing_log_has_no_error(self, tmp_path: Path) -> None:
        assert first_error_line(tmp_path / "missing.log") is None


_ABORT = "Failed to bring up all requested nodes. Aborting bringup."


class TestResourceFailureLine:
    def test_a_thread_that_could_not_start_is_found(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line(
                "ERROR",
                "global_costmap.global_costmap",
                "Caught exception in callback for transition 10",
            ),
            _line(
                "ERROR",
                "global_costmap.global_costmap",
                "Original error: Resource temporarily unavailable",
            ),
            _line("ERROR", "lifecycle_manager_navigation", _ABORT),
        )
        assert resource_failure_line(log) == (
            "global_costmap.global_costmap: Original error: Resource temporarily unavailable"
        )

    @pytest.mark.parametrize(
        "text",
        ["Cannot allocate memory", "Too many open files", "std::bad_alloc"],
    )
    def test_each_limit_text_is_found(self, tmp_path: Path, text: str) -> None:
        log = _write_log(
            tmp_path,
            _line("ERROR", "amcl", f"Original error: {text}"),
            _line("ERROR", "lifecycle_manager_localization", _ABORT),
        )
        assert resource_failure_line(log) == f"amcl: Original error: {text}"

    def test_an_input_error_is_not_a_limit(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line(
                "ERROR",
                "map_server",
                "Original error: parameter 'yaml_filename' is not initialized",
            ),
            _line("ERROR", "lifecycle_manager_localization", _ABORT),
        )
        assert resource_failure_line(log) is None

    def test_a_limit_logged_after_the_abort_does_not_count(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("ERROR", "bt_navigator", "Exception when loading BT: Node not recognized"),
            _line("ERROR", "lifecycle_manager_navigation", _ABORT),
            _line("ERROR", "controller_server", "Original error: Resource temporarily unavailable"),
        )
        assert resource_failure_line(log) is None

    def test_a_warning_does_not_count(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("WARN", "amcl", "Resource temporarily unavailable"),
            _line("ERROR", "lifecycle_manager_localization", _ABORT),
        )
        assert resource_failure_line(log) is None

    def test_a_missing_log_has_no_limit(self, tmp_path: Path) -> None:
        assert resource_failure_line(tmp_path / "missing.log") is None


def _stale(data_s: int, transform_s: int, transform_ns: int = 263000000) -> tuple[str, str]:
    return (
        _line("ERROR", "tf_help", "Transform data too old when converting from map to odom"),
        _line(
            "ERROR",
            "tf_help",
            f"Data time: {data_s}s 300000000ns, Transform time: {transform_s}s {transform_ns}ns",
        ),
    )


def _stale_lines(count: int, transform_s: int, first_data_s: int = 62) -> list[str]:
    return [line for i in range(count) for line in _stale(first_data_s + i, transform_s)]


class TestFindFrozenTransform:
    def test_a_stamp_named_by_enough_lines_is_frozen(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, *_stale_lines(FROZEN_TRANSFORM_MIN_LINES, 61))
        assert find_frozen_transform(log) == FrozenTransform(
            shape="stale_transform",
            line="Transform data too old when converting from map to odom",
            stamp_s=61.263,
            count=FROZEN_TRANSFORM_MIN_LINES,
        )

    def test_fewer_lines_are_a_buffer_that_fell_behind(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, *_stale_lines(FROZEN_TRANSFORM_MIN_LINES - 1, 61))
        assert find_frozen_transform(log) is None

    def test_a_stamp_that_moves_on_is_counted_apart(self, tmp_path: Path) -> None:
        half = FROZEN_TRANSFORM_MIN_LINES // 2 + 1
        log = _write_log(tmp_path, _BEGIN, *_stale_lines(half, 61), *_stale_lines(half, 70))
        assert find_frozen_transform(log) is None

    def test_the_stamp_with_the_most_lines_is_returned(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            *_stale_lines(3, 40),
            *_stale_lines(FROZEN_TRANSFORM_MIN_LINES + 5, 61),
        )
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.stamp_s == pytest.approx(61.263)
        assert frozen.count == FROZEN_TRANSFORM_MIN_LINES + 5

    def test_lines_before_the_goal_started_are_not_read(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, *_stale_lines(FROZEN_TRANSFORM_MIN_LINES, 61), _BEGIN)
        assert find_frozen_transform(log) is None

    def test_a_stamp_line_without_its_stale_line_is_not_counted(self, tmp_path: Path) -> None:
        stamps = [_stale(62 + i, 61)[1] for i in range(FROZEN_TRANSFORM_MIN_LINES)]
        log = _write_log(tmp_path, _BEGIN, *stamps)
        assert find_frozen_transform(log) is None

    def test_color_codes_are_removed(self, tmp_path: Path) -> None:
        colored = [
            f"\x1b[31m{line}\x1b[0m" for line in _stale_lines(FROZEN_TRANSFORM_MIN_LINES, 61)
        ]
        log = _write_log(tmp_path, _BEGIN, *colored)
        assert find_frozen_transform(log) is not None

    def test_a_missing_log_has_no_frozen_transform(self, tmp_path: Path) -> None:
        assert find_frozen_transform(tmp_path / "missing.log") is None


def _footprint_lookup(requested_s: str, earliest_s: str = "25.168000") -> tuple[str, str]:
    return (
        _line(
            "ERROR",
            "transformPoseInTargetFrame",
            "Extrapolation Error looking up target frame: Lookup would require extrapolation "
            f"into the past.  Requested time {requested_s} but the earliest data is at time "
            f"{earliest_s}, when looking up transform from frame [base_link] to frame [odom]",
        ),
        _line("ERROR", "behavior_server", "Current footprint not available."),
    )


class TestFrozenFootprint:
    def test_footprint_lookups_against_one_stamp_are_frozen(self, tmp_path: Path) -> None:
        lines = [
            line
            for i in range(FROZEN_FOOTPRINT_MIN_LINES)
            for line in _footprint_lookup("21.968000", f"{25 + i}.168000")
        ]
        log = _write_log(tmp_path, _BEGIN, *lines)
        assert find_frozen_transform(log) == FrozenTransform(
            shape="stale_footprint",
            line="Current footprint not available",
            stamp_s=21.968,
            count=FROZEN_FOOTPRINT_MIN_LINES,
        )

    def test_one_footprint_lookup_is_not_enough(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, *_footprint_lookup("21.968000"))
        assert find_frozen_transform(log) is None

    def test_footprint_stamps_that_move_on_are_counted_apart(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path, _BEGIN, *_footprint_lookup("21.968000"), *_footprint_lookup("40.100000")
        )
        assert find_frozen_transform(log) is None

    def test_a_lookup_without_the_footprint_line_is_not_counted(self, tmp_path: Path) -> None:
        lookups = [_footprint_lookup("21.968000")[0] for _ in range(FROZEN_FOOTPRINT_MIN_LINES)]
        log = _write_log(tmp_path, _BEGIN, *lookups)
        assert find_frozen_transform(log) is None

    def test_the_stale_transform_lines_win_when_both_qualify(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            *_footprint_lookup("21.968000"),
            *_footprint_lookup("21.968000"),
            *_stale_lines(FROZEN_TRANSFORM_MIN_LINES, 61),
        )
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.line == "Transform data too old when converting from map to odom"


def _plan_far(count: int, level: str = "WARN", node: str = "controller_server") -> list[str]:
    return [_line(level, node, "Resulting plan has 0 poses in it.") for _ in range(count)]


class TestFrozenPlan:
    def test_enough_lines_with_no_plan_pose_near_the_robot_are_frozen(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, *_plan_far(FROZEN_PLAN_MIN_LINES))
        assert find_frozen_transform(log) == FrozenTransform(
            shape="plan_far_from_robot",
            line="Resulting plan has 0 poses in it",
            stamp_s=None,
            count=FROZEN_PLAN_MIN_LINES,
        )

    def test_fewer_lines_are_not_enough(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _BEGIN, *_plan_far(FROZEN_PLAN_MIN_LINES - 1))
        assert find_frozen_transform(log) is None

    def test_lines_before_the_goal_started_are_not_read(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, *_plan_far(FROZEN_PLAN_MIN_LINES), _BEGIN)
        assert find_frozen_transform(log) is None

    def test_both_levels_are_counted(self, tmp_path: Path) -> None:
        half = FROZEN_PLAN_MIN_LINES // 2
        log = _write_log(
            tmp_path,
            _BEGIN,
            *_plan_far(half, level="WARN"),
            *_plan_far(FROZEN_PLAN_MIN_LINES - half, level="ERROR"),
        )
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.count == FROZEN_PLAN_MIN_LINES

    def test_a_namespaced_controller_with_color_codes_is_read(self, tmp_path: Path) -> None:
        lines = [
            f"\x1b[33m{line}\x1b[0m"
            for line in _plan_far(FROZEN_PLAN_MIN_LINES, node="robot1.controller_server")
        ]
        log = _write_log(tmp_path, _BEGIN, *lines)
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.shape == "plan_far_from_robot"

    def test_a_stale_stamp_wins_over_more_plan_lines(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            *_plan_far(FROZEN_PLAN_MIN_LINES * 4),
            *_stale_lines(FROZEN_TRANSFORM_MIN_LINES, 61),
        )
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.shape == "stale_transform"
        assert frozen.stamp_s == pytest.approx(61.263)

    def test_a_footprint_stamp_wins_over_plan_lines(self, tmp_path: Path) -> None:
        lookups = [
            line
            for _ in range(FROZEN_FOOTPRINT_MIN_LINES)
            for line in _footprint_lookup("21.968000")
        ]
        log = _write_log(tmp_path, _BEGIN, *lookups, *_plan_far(FROZEN_PLAN_MIN_LINES))
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.shape == "stale_footprint"

    def test_stale_lines_too_few_to_count_leave_the_plan_lines(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            *_stale_lines(FROZEN_TRANSFORM_MIN_LINES - 1, 61),
            *_plan_far(FROZEN_PLAN_MIN_LINES),
        )
        frozen = find_frozen_transform(log)
        assert frozen is not None
        assert frozen.shape == "plan_far_from_robot"


_BT = "bt_navigator_navigate_to_pose_rclcpp_node"
_ACK = "Timed out while waiting for action server to acknowledge goal request for follow_path"
_CLEAR = (
    "Node timed out while executing service call to global_costmap/clear_entirely_global_costmap."
)
_TREE_END = (
    _line("WARN", "bt_navigator", "[navigate_to_pose] [ActionServer] Aborting handle."),
    _line("ERROR", "bt_navigator", "Goal failed"),
)


class TestFindServerTimeoutEnd:
    def test_jazzys_tree_ends_at_the_timeout_line(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", _BT, _ACK),
            _line("ERROR", _BT, "Failed to get result for follow_path in node halt!"),
            *_TREE_END,
        )
        assert find_server_timeout_end(log) == f"{_BT}: {_ACK}"

    def test_a_cleared_costmap_that_missed_the_window_ends_it(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line(
                "WARN", "planner_server", "GridBased: failed to create plan with tolerance 0.50."
            ),
            _line(
                "WARN", "planner_server", "[compute_path_to_pose] [ActionServer] Aborting handle."
            ),
            _line("WARN", _BT, _CLEAR),
            *_TREE_END,
        )
        assert find_server_timeout_end(log) == f"{_BT}: {_CLEAR}"

    def test_a_server_abort_after_the_line_is_the_cause(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", _BT, _ACK),
            _line("ERROR", "controller_server", "Controller patience exceeded"),
            _line("WARN", "controller_server", "[follow_path] [ActionServer] Aborting handle."),
            *_TREE_END,
        )
        assert find_server_timeout_end(log) is None

    def test_a_warning_from_another_thread_does_not_count(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", _BT, _ACK),
            _line("WARN", "tf_help", "Transform data too old when converting from map to odom"),
            *_TREE_END,
        )
        assert find_server_timeout_end(log) == f"{_BT}: {_ACK}"

    def test_an_absorbed_line_is_no_end(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", _BT, _ACK),
            _line("INFO", "bt_navigator", "Goal succeeded"),
        )
        assert find_server_timeout_end(log) is None

    def test_a_packed_envs_own_abort_echo_does_not_count(self, tmp_path: Path) -> None:
        bt_client = f"env_0.{_BT}"
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("WARN", bt_client, _ACK),
            _line(
                "WARN", "env_0.bt_navigator", "[navigate_to_pose] [ActionServer] Aborting handle."
            ),
            _line("ERROR", "env_0.bt_navigator", "Goal failed"),
        )
        assert find_server_timeout_end(log) == f"{bt_client}: {_ACK}"

    def test_a_log_with_no_goal_started_or_missing_is_none(self, tmp_path: Path) -> None:
        assert find_server_timeout_end(_write_log(tmp_path, _line("WARN", _BT, _ACK))) is None
        assert find_server_timeout_end(tmp_path / "missing.log") is None


class TestDescribeFrozenTransform:
    def test_a_stale_transform_names_its_stamp(self) -> None:
        frozen = FrozenTransform(
            shape="stale_transform",
            line="Transform data too old when converting from map to odom",
            stamp_s=61.263,
            count=30,
        )
        assert frozen.describe() == (
            "a transform Nav2 reads stopped updating at sim time 61.3 s. Nav2 logged "
            "'Transform data too old when converting from map to odom' 30 times against that stamp"
        )

    def test_a_stale_footprint_names_its_stamp(self) -> None:
        frozen = FrozenTransform(
            shape="stale_footprint",
            line="Current footprint not available",
            stamp_s=21.968,
            count=2,
        )
        assert frozen.describe() == (
            "the robot footprint Nav2 reads stopped updating at sim time 22.0 s. Nav2 logged "
            "'Current footprint not available' 2 times against that stamp"
        )

    def test_plans_far_from_the_robot_name_no_stamp(self) -> None:
        frozen = FrozenTransform(
            shape="plan_far_from_robot",
            line="Resulting plan has 0 poses in it",
            stamp_s=None,
            count=409,
        )
        text = frozen.describe()
        assert text.startswith("Nav2's plans stopped passing near the robot, ")
        assert text.endswith("Nav2 logged 'Resulting plan has 0 poses in it' 409 times")
        assert "sim time" not in text

    @pytest.mark.parametrize(
        ("shape", "line", "stamp_s"),
        [
            ("stale_transform", "Transform data too old when converting from map to odom", 61.3),
            ("stale_footprint", "Current footprint not available", 22.0),
            ("plan_far_from_robot", "Resulting plan has 0 poses in it", None),
        ],
    )
    def test_no_shape_names_a_costmap(self, shape: str, line: str, stamp_s: float | None) -> None:
        frozen = FrozenTransform.model_validate(
            {"shape": shape, "line": line, "stamp_s": stamp_s, "count": 12}
        )
        assert "costmap" not in frozen.describe()

    @pytest.mark.parametrize(
        ("shape", "stamp_s"),
        [
            ("stale_transform", None),
            ("stale_footprint", None),
            ("plan_far_from_robot", 61.3),
        ],
    )
    def test_a_stamp_is_set_exactly_when_the_shape_names_one(
        self, shape: str, stamp_s: float | None
    ) -> None:
        with pytest.raises(ValidationError, match="stamp_s is set exactly when"):
            FrozenTransform.model_validate(
                {"shape": shape, "line": "line", "stamp_s": stamp_s, "count": 12}
            )


_LOCALIZATION_MANAGER = "lifecycle_manager_localization"
_NAVIGATION_MANAGER = "lifecycle_manager_navigation"


def _heartbeat_lost(node: str, timeout_ms: int = 4000) -> str:
    return (
        f"CRITICAL FAILURE: SERVER {node} IS DOWN after not receiving a heartbeat for "
        f"{timeout_ms} ms. Shutting down related nodes."
    )


class TestFindHeartbeatLoss:
    def test_the_first_loss_is_returned_with_the_count_of_all(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("INFO", _LOCALIZATION_MANAGER, "Have not received a heartbeat from map_server."),
            _line("ERROR", _LOCALIZATION_MANAGER, _heartbeat_lost("map_server")),
            _line("ERROR", _NAVIGATION_MANAGER, _heartbeat_lost("controller_server")),
        )
        loss = find_heartbeat_loss(log)
        assert loss == HeartbeatLoss(
            manager=_LOCALIZATION_MANAGER,
            node="map_server",
            timeout_ms=4000,
            count=2,
            line=f"{_LOCALIZATION_MANAGER}: {_heartbeat_lost('map_server')}",
            wall_s=1726912345.123456789,
        )

    def test_the_goal_result_before_the_loss_is_kept_with_its_stamp(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("ERROR", "bt_navigator", "Goal failed", stamp="1726912306.500000000"),
            _line("ERROR", _NAVIGATION_MANAGER, _heartbeat_lost("controller_server")),
            _line("INFO", "bt_navigator", "Goal succeeded", stamp="1726912399.0"),
        )
        loss = find_heartbeat_loss(log)
        assert (loss.goal_result, loss.goal_result_wall_s) == ("failed", 1726912306.5)
        assert loss.wall_s == pytest.approx(1726912345.123456789)

    def test_a_namespaced_navigator_s_result_is_kept(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("INFO", "env_0.bt_navigator", "Goal succeeded", stamp="1726912306.500000000"),
            _line("ERROR", _NAVIGATION_MANAGER, _heartbeat_lost("controller_server")),
        )
        assert find_heartbeat_loss(log).goal_result == "succeeded"

    def test_a_result_after_the_loss_is_not_kept(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("ERROR", _NAVIGATION_MANAGER, _heartbeat_lost("controller_server")),
            _line("ERROR", "bt_navigator", "Goal failed", stamp="1726912399.0"),
        )
        assert find_heartbeat_loss(log).goal_result is None

    def test_a_loss_before_any_goal_counts(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path, _line("ERROR", _NAVIGATION_MANAGER, _heartbeat_lost("amcl", 6000))
        )
        loss = find_heartbeat_loss(log)
        assert loss is not None
        assert (loss.node, loss.timeout_ms, loss.count) == ("amcl", 6000, 1)

    def test_a_packed_envs_manager_keeps_its_namespace(self, tmp_path: Path) -> None:
        manager = f"env_1.{_NAVIGATION_MANAGER}"
        log = _write_log(
            tmp_path, _BEGIN, _line("ERROR", manager, _heartbeat_lost("collision_monitor"))
        )
        loss = find_heartbeat_loss(log)
        assert loss is not None
        assert loss.manager == manager
        assert loss.line.startswith(f"{manager}: CRITICAL FAILURE: SERVER collision_monitor")

    def test_a_log_without_the_line_or_missing_is_none(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line(
                "ERROR",
                _NAVIGATION_MANAGER,
                "Failed to bring up all requested nodes. Aborting bringup.",
            ),
            _line("WARN", "controller_server", "[follow_path] [ActionServer] Aborting handle."),
        )
        assert find_heartbeat_loss(log) is None
        assert find_heartbeat_loss(tmp_path / "missing.log") is None

    def test_describe_names_the_node_the_wait_and_the_count(self) -> None:
        one = HeartbeatLoss(
            manager=_NAVIGATION_MANAGER,
            node="bt_navigator",
            timeout_ms=4000,
            count=1,
            line="x",
            wall_s=0.0,
        )
        assert one.describe() == (
            "Nav2's lifecycle manager received no heartbeat from bt_navigator for 4000 ms and "
            "shut down every node it manages"
        )
        three = one.model_copy(update={"count": 3})
        assert three.describe().endswith(", the first of 3 heartbeat losses in the log")


_MAGICK_ABORT = '[component_container_isolated-1] Magick: abort due to signal 11 (SIGSEGV) "Segmentation Fault"...'


def _died(pid: int, exit_code: int, tag: str = "component_container_isolated-1") -> str:
    return (
        f"[ERROR] [{tag}]: process has died [pid {pid}, exit code {exit_code}, cmd "
        "'/opt/ros/humble/lib/rclcpp_components/component_container_isolated --ros-args "
        "--log-level info --ros-args -r __node:=nav2_container --params-file "
        "/tmp/launch_params_6yh83f7h --params-file /tmp/launch_params_2mpp1w0t -r /tf:=tf "
        "-r /tf_static:=tf_static']."
    )


class TestFindProcessDeath:
    """launch's death line names the container's signal, and the Magick line before it the fault."""

    def test_a_bringup_crash_names_the_abort_and_the_caught_fault(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line(
                "INFO",
                "planner_server",
                "Planner Server has GridBased  planners available.",
                stamp="1791669782.260241051",
            ),
            _MAGICK_ABORT,
            _died(319121, -6),
        )
        death = find_process_death(log)
        assert death == ProcessDeath(
            process="component_container_isolated",
            pid=319121,
            exit_code=-6,
            caught_signal="SIGSEGV",
        )
        assert death.describe("during the bringup") == (
            "component_container_isolated (pid 319121) died of signal SIGABRT (exit code -6) "
            "during the bringup after GraphicsMagick's process-wide signal handler caught "
            "SIGSEGV in a thread it does not name"
        )

    def test_a_death_line_is_read_through_color_codes(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _MAGICK_ABORT, "\x1b[1;31m" + _died(37794, -6) + "\x1b[0m")
        death = find_process_death(log)
        assert death is not None
        assert (death.pid, death.exit_code, death.caught_signal) == (37794, -6, "SIGSEGV")

    def test_a_killed_container_names_its_signal_alone(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _died(39319, -9))
        death = find_process_death(log)
        assert death is not None
        assert death.caught_signal is None
        assert death.describe("8 s after goal dispatch") == (
            "component_container_isolated (pid 39319) died of signal SIGKILL (exit code -9) "
            "8 s after goal dispatch"
        )
        assert death.describe() == (
            "component_container_isolated (pid 39319) died of signal SIGKILL (exit code -9)"
        )

    def test_a_nonzero_exit_is_not_a_signal(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _died(4, 1))
        death = find_process_death(log)
        assert death is not None
        assert death.describe("during the bringup") == (
            "component_container_isolated (pid 4) exited with code 1 during the bringup"
        )

    def test_another_processs_magick_line_is_not_paired(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            '[map_server-2] Magick: abort due to signal 11 (SIGSEGV) "Segmentation Fault"...',
            _died(5, -6),
        )
        death = find_process_death(log)
        assert death is not None
        assert death.caught_signal is None

    def test_a_nodes_own_error_line_is_not_a_death(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("ERROR", "bt_navigator", "Error loading XML file: bt.xml"),
            _line("ERROR", "lifecycle_manager_navigation", "process has died, said nobody"),
        )
        assert find_process_death(log) is None

    def test_a_missing_or_quiet_log_has_no_death(self, tmp_path: Path) -> None:
        assert find_process_death(tmp_path / "missing.log") is None
        assert find_process_death(_write_log(tmp_path, _BEGIN)) is None


class TestStaleInputLines:
    def test_each_stack_report_is_read_with_its_wall_stamp(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line(
                "WARN",
                "collision_monitor",
                "[scan]: Latest source and current collision monitor node timestamps differ on "
                "1.033333 seconds. Ignoring the source.",
                stamp="1792105084.465902114",
            ),
            _line(
                "WARN",
                "collision_monitor",
                "Robot to stop due to invalid source. Either due to data not published yet, or "
                "to lack of new data received within the sensor timeout, or if impossible to "
                "transform data to base frame",
                stamp="1792105084.466009557",
            ),
            _line(
                "ERROR",
                "tf_help",
                "Transform data too old when converting from odom to map",
                stamp="1792940787.450965113",
            ),
            _line("WARN", "controller_server", "Failed to make progress"),
        )

        lines = find_stale_input_lines(log)

        assert [line.wall_s for line in lines] == pytest.approx(
            [1792105084.465902114, 1792105084.466009557, 1792940787.450965113]
        )
        assert lines[0].text.startswith("collision_monitor: [scan]: Latest source")
        assert lines[2].text == "tf_help: Transform data too old when converting from odom to map"

    def test_a_missing_log_holds_none(self, tmp_path: Path) -> None:
        assert find_stale_input_lines(tmp_path / "nav2_container.log") == []


class TestFindGoalSucceededWallS:
    def test_the_navigators_success_line_gives_its_wall_stamp(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _BEGIN,
            _line("INFO", "controller_server", "Reached the goal!", stamp="1794676807.635496746"),
            _line("INFO", "bt_navigator", "Goal succeeded", stamp="1794676807.737152451"),
        )

        assert find_goal_succeeded_wall_s(log) == pytest.approx(1794676807.737152451)

    def test_the_last_success_line_counts(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("INFO", "bt_navigator", "Goal succeeded", stamp="1794676700.5"),
            _BEGIN,
            _line("INFO", "bt_navigator", "Goal succeeded", stamp="1794676807.7"),
        )

        assert find_goal_succeeded_wall_s(log) == pytest.approx(1794676807.7)

    def test_a_namespaced_navigator_is_read(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path, _line("INFO", "env_2.bt_navigator", "Goal succeeded", stamp="1794676807.7")
        )

        assert find_goal_succeeded_wall_s(log) == pytest.approx(1794676807.7)

    @pytest.mark.parametrize(
        "line",
        [
            _line("INFO", "controller_server", "Reached the goal!"),
            _line("INFO", "controller_server", "Goal succeeded"),
            _line("WARN", "bt_navigator", "Goal failed"),
            _line("INFO", "bt_navigator", "Goal succeeded after a recovery"),
        ],
    )
    def test_another_line_gives_none(self, tmp_path: Path, line: str) -> None:
        assert find_goal_succeeded_wall_s(_write_log(tmp_path, _BEGIN, line)) is None

    def test_a_missing_log_gives_none(self, tmp_path: Path) -> None:
        assert find_goal_succeeded_wall_s(tmp_path / "nav2_container.log") is None


class TestCollisionMonitorActivated:
    def test_the_monitors_own_activating_line_counts(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            "[component_container_isolated-1] [INFO] [1792105009.930326389] "
            "[lifecycle_manager_navigation]: \x1b[34m\x1b[1mActivating collision_monitor\x1b[0m\x1b[0m",
            "[component_container_isolated-1] [INFO] [1792105009.930687964] "
            "[collision_monitor]: Activating",
        )
        assert collision_monitor_activated(log) is True

    def test_a_log_with_no_monitor_does_not(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            "[component_container_isolated-1] [INFO] [1792105007.454884620] "
            "[controller_server]: Activating",
        )
        assert collision_monitor_activated(log) is False


_LAUNCH_EXCEPTION = (
    "[ERROR] [launch]: Caught exception in launch (see debug for traceback): "
    "argument of type 'NoneType' is not iterable"
)
_LOADED_AMCL = (
    "[INFO] [launch_ros.actions.load_composable_nodes]: Loaded node '/amcl' in container "
    "'/nav2_container'"
)
_ESCALATIONS = (
    "[INFO] [component_container_isolated-1]: sending signal 'SIGINT' to "
    "process[component_container_isolated-1]",
    "[ERROR] [component_container_isolated-1]: process[component_container_isolated-1] failed "
    "to terminate '5' seconds after receiving 'SIGINT', escalating to 'SIGTERM'",
    "[ERROR] [component_container_isolated-1]: process[component_container_isolated-1] failed "
    "to terminate '10.0' seconds after receiving 'SIGTERM', escalating to 'SIGKILL'",
)


class TestLaunchException:
    """launch's line for the exception that ended it is read, and ordered with any death line."""

    @pytest.mark.parametrize("pid", [1123, 8633])
    def test_an_exception_while_nodes_load_is_named_before_the_kill(
        self, tmp_path: Path, pid: int
    ) -> None:
        """The lines of the two recorded launches that ended on this exception."""
        log = _write_log(tmp_path, _LOADED_AMCL, _LAUNCH_EXCEPTION, *_ESCALATIONS, _died(pid, -9))

        assert find_launch_exception(log) == LaunchException(
            text="argument of type 'NoneType' is not iterable", after_process_death=False
        )
        assert describe_launch_end(log, "exited with code 1", "during the bringup") == (
            "the ros2 launch process that starts Nav2 raised an exception during the bringup, "
            "shut down and exited with code 1. After the exception, Nav2's container "
            f"component_container_isolated (pid {pid}) died of signal SIGKILL (exit code -9). The "
            "launch's exception: argument of type 'NoneType' is not iterable"
        )

    def test_an_exception_with_no_death_line_stands_alone(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _LAUNCH_EXCEPTION)

        assert describe_launch_end(log, "exited with code 1 64 s after goal dispatch") == (
            "the ros2 launch process that starts Nav2 raised an exception, shut down and "
            "exited with code 1 64 s after goal dispatch. The launch's exception: argument of "
            "type 'NoneType' is not iterable"
        )

    def test_an_exception_after_the_containers_death_comes_second(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _died(4, -11), _LAUNCH_EXCEPTION)

        raised = find_launch_exception(log)
        assert raised is not None
        assert raised.after_process_death is True
        assert describe_launch_end(log, "exited with code 1", "during the bringup") == (
            "Nav2's container component_container_isolated (pid 4) died of signal SIGSEGV "
            "(exit code -11) during the bringup, and the launch exited with code 1. After the "
            "container exited, the ros2 launch process raised an exception: argument of type "
            "'NoneType' is not iterable"
        )

    def test_a_death_with_no_exception_reads_as_the_death(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, _died(39319, -9))

        assert find_launch_exception(log) is None
        assert describe_launch_end(log, "exited with code 0", "during the bringup") == (
            "Nav2's container component_container_isolated (pid 39319) died of signal SIGKILL "
            "(exit code -9) during the bringup, and the launch exited with code 0"
        )

    def test_a_missing_nav2_bringup_is_named_by_the_exception(self, tmp_path: Path) -> None:
        """The line a launch logs on a host with no nav2_bringup in its ament index."""
        log = _write_log(
            tmp_path,
            "[ERROR] [launch]: Caught exception in launch (see debug for traceback): "
            "\"package 'nav2_bringup' not found, searching: ['/opt/ros/humble']\"",
        )

        assert describe_launch_end(log, "exited with code 1", "during the bringup") == (
            "the ros2 launch process that starts Nav2 raised an exception during the bringup, "
            "shut down and exited with code 1. The launch's exception: "
            "\"package 'nav2_bringup' not found, searching: ['/opt/ros/humble']\""
        )

    def test_an_exception_line_is_read_through_color_codes(self, tmp_path: Path) -> None:
        log = _write_log(tmp_path, "\x1b[1;31m" + _LAUNCH_EXCEPTION + "\x1b[0m")
        raised = find_launch_exception(log)
        assert raised is not None
        assert raised.text == "argument of type 'NoneType' is not iterable"

    def test_a_nodes_line_with_the_same_words_is_not_launchs(self, tmp_path: Path) -> None:
        log = _write_log(
            tmp_path,
            _line("ERROR", "launch", "Caught exception in launch (see debug for traceback): x"),
        )
        assert find_launch_exception(log) is None

    def test_a_missing_or_quiet_log_has_no_launch_end(self, tmp_path: Path) -> None:
        assert find_launch_exception(tmp_path / "missing.log") is None
        assert describe_launch_end(tmp_path / "missing.log", "exited with code 1") is None
        assert describe_launch_end(_write_log(tmp_path, _BEGIN), "exited with code 1") is None
