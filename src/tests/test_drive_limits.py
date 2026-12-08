# SPDX-License-Identifier: MIT
"""Tests for the turn floor against Nav2's first turn step (``drive_limits``)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml

from simsentry.adapters.drive_preflight import DriveProbeRecord, FirstTurnStep, YawResponse
from simsentry.drive_limits import (
    check_first_turn_steps,
    explain_drive_limit,
    find_turn_step_conflict,
    first_turn_steps,
)
from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
from simsentry.runner import ScenarioResult


def _controller(plugin: str, **params: object) -> dict:
    return {
        "controller_server": {
            "ros__parameters": {
                "controller_plugins": ["FollowPath"],
                "FollowPath": {"plugin": plugin, **params},
            }
        }
    }


def _record(floor: float | None, *, complete: bool = True, **updates: object) -> DriveProbeRecord:
    rates = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    probed = rates if floor is None else rates[: rates.index(floor) + 1]
    return DriveProbeRecord(
        baseline_window_s=(10.0, 12.0),
        idle_drift_mps=0.0,
        idle_yaw_drift_radps=0.0,
        forward_command_mps=0.1,
        yaw_steps=[YawResponse(commanded_radps=r) for r in probed],
        yaw_floor_radps=floor,
        yaw_probe_complete=complete,
        **updates,
    )


class TestFirstTurnSteps:
    def test_mppi_on_jazzy_caps_at_az_max_times_model_dt(self) -> None:
        steps, notes = first_turn_steps(
            _controller("nav2_mppi_controller::MPPIController", az_max=2.5), "jazzy"
        )
        assert notes == []
        assert steps == [
            FirstTurnStep(
                node="controller_server FollowPath",
                plugin="nav2_mppi_controller::MPPIController",
                step_radps=0.125,
                formula="az_max 2.5 × model_dt 0.05",
            )
        ]

    def test_mppi_stock_values_apply_when_unset(self) -> None:
        steps, _ = first_turn_steps(_controller("nav2_mppi_controller::MPPIController"), "jazzy")
        assert steps[0].step_radps == pytest.approx(0.175)

    def test_mppi_on_humble_has_no_step(self) -> None:
        assert first_turn_steps(_controller("nav2_mppi_controller::MPPIController"), "humble") == (
            [],
            [],
        )

    def test_open_loop_mppi_has_no_step(self) -> None:
        params = _controller("nav2_mppi_controller::MPPIController", open_loop=True)
        assert first_turn_steps(params, "jazzy") == ([], [])

    def test_mppi_without_a_distro_is_noted(self) -> None:
        steps, notes = first_turn_steps(_controller("nav2_mppi_controller::MPPIController"), None)
        assert steps == []
        assert notes == [
            "controller_server FollowPath: ROS_DISTRO is unset, so MPPI's first turn step is unknown"
        ]

    def test_regulated_pure_pursuit_uses_the_controller_frequency(self) -> None:
        params = _controller(
            "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
            max_angular_accel=2.0,
        )
        params["controller_server"]["ros__parameters"]["controller_frequency"] = 10.0
        steps, _ = first_turn_steps(params, "humble")
        assert steps[0].step_radps == pytest.approx(0.2)
        assert steps[0].formula == "max_angular_accel 2 / controller_frequency 10"

    def test_a_controller_frequency_set_in_a_wildcard_block_is_read(self) -> None:
        params = _controller(
            "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
            max_angular_accel=2.0,
        )
        params["**"] = {"ros__parameters": {"controller_frequency": 10.0}}
        steps, _ = first_turn_steps(params, "humble")
        assert steps[0].formula == "max_angular_accel 2 / controller_frequency 10"

    def test_regulated_pure_pursuit_without_rotate_to_heading_has_no_step(self) -> None:
        params = _controller(
            "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
            use_rotate_to_heading=False,
        )
        assert first_turn_steps(params, "jazzy") == ([], [])

    def test_rotation_shim_adds_its_own_step_and_its_primary_controllers(self) -> None:
        params = _controller(
            "nav2_rotation_shim_controller::RotationShimController",
            primary_controller="nav2_mppi_controller::MPPIController",
        )
        steps, _ = first_turn_steps(params, "jazzy")
        assert [s.step_radps for s in steps] == [pytest.approx(0.16), pytest.approx(0.175)]

    def test_open_loop_rotation_shim_leaves_only_its_primary(self) -> None:
        params = _controller(
            "nav2_rotation_shim_controller::RotationShimController",
            closed_loop=False,
            primary_controller="dwb_core::DWBLocalPlanner",
        )
        assert first_turn_steps(params, "jazzy") == ([], [])

    def test_dwb_has_no_step_and_no_note(self) -> None:
        assert first_turn_steps(_controller("dwb_core::DWBLocalPlanner"), "humble") == ([], [])

    def test_unknown_plugin_is_noted(self) -> None:
        steps, notes = first_turn_steps(_controller("acme::Controller"), "jazzy")
        assert steps == []
        assert notes == [
            "controller_server FollowPath: no first turn step is known for acme::Controller, "
            "so it was not compared"
        ]

    def test_closed_loop_velocity_smoother_adds_a_step(self) -> None:
        params = {
            "velocity_smoother": {
                "ros__parameters": {
                    "feedback": "CLOSED_LOOP",
                    "max_accel": [2.5, 0.0, 2.0],
                    "smoothing_frequency": 20.0,
                }
            }
        }
        steps, _ = first_turn_steps(params, "jazzy")
        assert steps == [
            FirstTurnStep(
                node="velocity_smoother",
                plugin="velocity_smoother",
                step_radps=0.1,
                formula="max_accel[2] 2 / smoothing_frequency 20",
            )
        ]

    def test_open_loop_velocity_smoother_has_no_step(self) -> None:
        params = {"velocity_smoother": {"ros__parameters": {"feedback": "OPEN_LOOP"}}}
        assert first_turn_steps(params, "jazzy") == ([], [])


_MPPI_STEP = FirstTurnStep(
    node="controller_server FollowPath",
    plugin="nav2_mppi_controller::MPPIController",
    step_radps=0.125,
    formula="az_max 2.5 × model_dt 0.05",
)


class TestFindTurnStepConflict:
    def test_floor_above_the_step_names_the_bracket_and_the_parameters(self) -> None:
        conflict = find_turn_step_conflict(_record(0.15), [_MPPI_STEP])
        assert conflict == (
            "the robot did not turn in place at 0.10 rad/s and turned at 0.15 rad/s, but "
            "controller_server FollowPath limits its first turn from rest to 0.125 rad/s "
            "(az_max 2.5 × model_dt 0.05): a turn from rest can stall below the robot's minimum turn rate"
        )

    def test_floor_below_the_step_is_no_conflict(self) -> None:
        assert find_turn_step_conflict(_record(0.10), [_MPPI_STEP]) is None

    def test_no_turn_at_any_rate_conflicts_with_every_step(self) -> None:
        conflict = find_turn_step_conflict(_record(None), [_MPPI_STEP])
        assert conflict is not None
        assert "no in-place turn at any probed rate up to 0.50 rad/s" in conflict

    def test_the_smallest_step_below_the_floor_is_named(self) -> None:
        smoother = _MPPI_STEP.model_copy(update={"node": "velocity_smoother", "step_radps": 0.1})
        conflict = find_turn_step_conflict(_record(0.15), [_MPPI_STEP, smoother])
        assert conflict is not None
        assert "velocity_smoother limits its first turn from rest to 0.100 rad/s" in conflict

    def test_lowest_probed_rate_says_so(self) -> None:
        step = _MPPI_STEP.model_copy(update={"step_radps": 0.04})
        conflict = find_turn_step_conflict(_record(0.05), [step])
        assert conflict is not None
        assert "turned in place at 0.05 rad/s, the slowest rate probed" in conflict

    def test_incomplete_turn_probe_is_no_conflict(self) -> None:
        assert find_turn_step_conflict(_record(None, complete=False), [_MPPI_STEP]) is None


class TestCheckFirstTurnSteps:
    def _params(self, tmp_path: Path, az_max: float) -> Path:
        path = tmp_path / "nav2_params.yaml"
        path.write_text(
            yaml.safe_dump(_controller("nav2_mppi_controller::MPPIController", az_max=az_max)),
            encoding="utf-8",
        )
        return path

    def test_conflict_is_recorded_and_warned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("ROS_DISTRO", "jazzy")
        with caplog.at_level(logging.WARNING, logger="simsentry.drive_limits"):
            record = check_first_turn_steps(
                _record(0.15), self._params(tmp_path, 2.5), label="wh_nav_adv_019"
            )
        assert record is not None
        assert record.first_turn_steps == [_MPPI_STEP]
        assert record.turn_step_conflict is not None
        assert "[wh_nav_adv_019] the robot did not turn in place" in caplog.text

    def test_no_conflict_records_the_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ROS_DISTRO", "jazzy")
        record = check_first_turn_steps(_record(0.15), self._params(tmp_path, 3.5), label="s")
        assert record is not None
        assert record.first_turn_steps[0].step_radps == pytest.approx(0.175)
        assert record.turn_step_conflict is None

    def test_missing_params_copy_is_noted(self, tmp_path: Path) -> None:
        record = check_first_turn_steps(_record(0.15), tmp_path / "absent.yaml", label="s")
        assert record is not None
        assert record.first_turn_step_notes == ["no copy of the launched Nav2 parameters to read"]

    def test_no_record_stays_none(self, tmp_path: Path) -> None:
        assert check_first_turn_steps(None, tmp_path / "absent.yaml", label="s") is None


def _result(status: str, *, goal_failed: bool, conflict: str | None) -> ScenarioResult:
    verdict = GateVerdict(
        gate_name="goal_reached",
        status=GateStatus.FAILED if goal_failed else GateStatus.PASSED,
        expected="true",
        actual="false" if goal_failed else "true",
        message="m",
    )
    gates = GateResults(
        verdicts=[verdict],
        all_passed=not goal_failed,
        passed=0 if goal_failed else 1,
        failed=1 if goal_failed else 0,
        summary="s",
    )
    return ScenarioResult(
        seed_id="wh_nav_adv_019",
        status=status,  # type: ignore[arg-type]
        gate_evaluation=gates,
        drive_probe=_record(0.15, turn_step_conflict=conflict),
    )


class TestExplainDriveLimit:
    def test_timeout_with_a_conflict_is_explained(self) -> None:
        result = _result("timeout", goal_failed=False, conflict="the robot did not turn")
        assert explain_drive_limit(result) == "the robot did not turn"

    def test_missed_goal_with_a_conflict_is_explained(self) -> None:
        result = _result("failed", goal_failed=True, conflict="the robot did not turn")
        assert explain_drive_limit(result) == "the robot did not turn"

    def test_a_pass_is_not_explained(self) -> None:
        assert explain_drive_limit(_result("passed", goal_failed=False, conflict="x")) is None

    def test_a_failure_on_another_gate_is_not_explained(self) -> None:
        assert explain_drive_limit(_result("failed", goal_failed=False, conflict="x")) is None

    def test_no_conflict_is_not_explained(self) -> None:
        assert explain_drive_limit(_result("timeout", goal_failed=True, conflict=None)) is None
