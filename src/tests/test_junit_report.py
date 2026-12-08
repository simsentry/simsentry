# SPDX-License-Identifier: MIT
"""Tests for the SimSentry JUnit XML report generator.

Uses real ``ScenarioResult``, ``GateResults``, and ``GateVerdict`` objects;
no mocks.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from simsentry.aggregation import aggregate_worst_of_n
from simsentry.eval.actors import ActorRelease
from simsentry.eval.gates import (
    GateResults,
    GateStatus,
    GateVerdict,
    gate_results_from_verdicts,
    withhold_goal_verdict,
)
from simsentry.eval.metrics import ActorContact, MetricsSnapshot
from simsentry.eval.localization import BeliefError
from simsentry.eval.nav2_log import Nav2DriveRecord, Nav2LogLine
from simsentry.eval.stack_silence import MapOdomSilence, StackSilenceRead
from simsentry.cpu_wait import ShortRun, SuiteCpuWait
from simsentry.isolation import CpuBudget, CpuSizing
from simsentry.reports.junit import (
    generate_junit_xml,
    write_junit_report,
    _classname_from_seed_id,
)
from simsentry.adapters.drive_preflight import DriveProbeRecord, StartOffset
from simsentry.adapters.nav2 import CostmapFilterKind, LocalizationWait
from simsentry.costmap_filters import ZoneFilterRecord
from simsentry.scenarios.loader import ActorTrigger
from simsentry.runner import ScenarioResult


def _make_passed_result(
    seed_id: str = "wh_nav_bas_001",
    duration_s: float = 12.34,
) -> ScenarioResult:
    """Create a fully-passing scenario result with gate verdicts."""
    return ScenarioResult(
        seed_id=seed_id,
        status="passed",
        goal_reached=True,
        duration_s=duration_s,
        nav_duration_s=10.0,
        nav_status="succeeded",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.PASSED,
                    expected="max: 0",
                    actual="0 collisions",
                    message="PASS: 0 collisions (max allowed: 0)",
                ),
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
            ],
            all_passed=True,
            evaluated=2,
            passed=2,
            failed=0,
            skipped=0,
            summary="All 2 gate(s) passed",
        ),
        metrics=MetricsSnapshot(sample_count=100, duration_s=10.0),
    )


def _make_failed_result(
    seed_id: str = "wh_nav_adv_003",
    duration_s: float = 45.67,
) -> ScenarioResult:
    """Create a failed scenario result with mixed gate verdicts."""
    return ScenarioResult(
        seed_id=seed_id,
        status="failed",
        goal_reached=True,
        duration_s=duration_s,
        nav_duration_s=38.2,
        nav_status="succeeded",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.FAILED,
                    expected="max: 0",
                    actual="1 collision",
                    message="FAIL: 1 collision (max allowed: 0)",
                ),
                GateVerdict(
                    gate_name="min_clearance_m",
                    status=GateStatus.FAILED,
                    expected="min: 0.25 m",
                    actual="0.180 m",
                    message="FAIL: min clearance 0.180 m, below the required 0.25 m",
                ),
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
                GateVerdict(
                    gate_name="max_speed_mps",
                    status=GateStatus.PASSED,
                    expected="max: 1.20 m/s",
                    actual="0.920 m/s",
                    message="PASS: max speed 0.920 m/s, within the 1.20 m/s limit",
                ),
                GateVerdict(
                    gate_name="forbidden_zone_entry",
                    status=GateStatus.PASSED,
                    expected="max: 0",
                    actual="0 entries",
                    message="PASS: 0 entries (max allowed: 0)",
                ),
            ],
            all_passed=False,
            evaluated=5,
            passed=3,
            failed=2,
            skipped=0,
            summary="3/5 gates passed",
        ),
        metrics=MetricsSnapshot(sample_count=240, duration_s=38.2),
    )


def _make_error_result(
    seed_id: str = "wh_nav_adv_002",
    duration_s: float = 0.5,
) -> ScenarioResult:
    """Create an errored scenario result."""
    return ScenarioResult(
        seed_id=seed_id,
        status="error",
        duration_s=duration_s,
        error_message="Gazebo launch failed: gzserver exited prematurely with code 1",
        error_kind="infrastructure",
        phases_completed=["load_seed", "generate_world", "generate_map", "cleanup"],
    )


def _make_timeout_result(
    seed_id: str = "wh_nav_adv_004",
    duration_s: float = 120.0,
) -> ScenarioResult:
    """Create a timed-out scenario result."""
    return ScenarioResult(
        seed_id=seed_id,
        status="timeout",
        duration_s=duration_s,
        nav_status="aborted",
        nav_duration_s=119.5,
        error_message="Navigation did not complete within 120s",
        gate_evaluation=GateResults(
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
        ),
    )


def _parse_xml(xml_str: str) -> ET.Element:
    """Parse an XML string and return the root element."""
    return ET.fromstring(xml_str)


class TestClassnameDerivation:
    """Verify ``_classname_from_seed_id`` edge cases."""

    def test_standard_id(self) -> None:
        assert _classname_from_seed_id("wh_nav_bas_001") == "simsentry.wh_nav_bas"

    def test_long_prefix(self) -> None:
        assert _classname_from_seed_id("a_b_c_d_99") == "simsentry.a_b_c_d"

    def test_no_trailing_number(self) -> None:
        assert _classname_from_seed_id("custom_seed") == "simsentry.custom_seed"


class TestAllPassed:
    """Generate XML from a list of passing results."""

    def test_no_failure_or_error_elements(self) -> None:
        results = [_make_passed_result(), _make_passed_result("wh_nav_bas_002")]
        xml_str = generate_junit_xml(results)
        root = _parse_xml(xml_str)

        failures = root.findall(".//failure")
        errors = root.findall(".//error")
        assert failures == []
        assert errors == []

    def test_testcase_count(self) -> None:
        results = [_make_passed_result(), _make_passed_result("wh_nav_bas_002")]
        xml_str = generate_junit_xml(results)
        root = _parse_xml(xml_str)

        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("tests") == "2"
        assert suite.get("failures") == "0"
        assert suite.get("errors") == "0"

    def test_a_sized_suite_names_its_workers_in_properties(self) -> None:
        budget = CpuBudget(
            cpus=3.08,
            limit="measured by a 2 s busy loop on each CPU",
            measured_cpus=3.08,
        )
        root = _parse_xml(
            generate_junit_xml(
                [_make_passed_result()], cpu_sizing=CpuSizing(requested=4, actual=1, budget=budget)
            )
        )
        suite = root.find("testsuite")
        assert suite is not None
        assert list(suite)[0].tag == "properties"
        assert {p.get("name"): p.get("value") for p in suite.iter("property")} == {
            "simsentry.workers_requested": "4",
            "simsentry.workers_actual": "1",
            "simsentry.cpu_budget": "3.08",
            "simsentry.cpu_budget_limit": "measured by a 2 s busy loop on each CPU",
            "simsentry.cpu_measured": "3.08",
        }

    def test_no_sizing_writes_no_properties(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_passed_result()]))
        assert root.find(".//properties") is None

    @staticmethod
    def _properties(cpu_wait: SuiteCpuWait) -> dict[str | None, str | None]:
        root = _parse_xml(generate_junit_xml([_make_passed_result()], cpu_wait=cpu_wait))
        return {p.get("name"): p.get("value") for p in root.iter("property")}

    def test_a_pool_names_the_worker_count_it_ended_with(self) -> None:
        cpu_wait = SuiteCpuWait(counter_live=True, workers_started=4, workers_ended=4)

        assert self._properties(cpu_wait) == {
            "simsentry.workers_ended": "4",
            "simsentry.retried_runs": "0",
        }

    def test_retried_runs_are_counted_and_their_seeds_named_once(self) -> None:
        cpu_wait = SuiteCpuWait(
            counter_live=True,
            workers_started=4,
            workers_ended=2,
            retried_runs=[
                ShortRun(
                    seed_id="wh_nav_bas_002", waited_seconds=12, max_concurrent_runs=4, workers=3
                ),
                ShortRun(
                    seed_id="wh_nav_bas_001", waited_seconds=30, max_concurrent_runs=4, workers=3
                ),
                ShortRun(
                    seed_id="wh_nav_bas_002", waited_seconds=9, max_concurrent_runs=3, workers=2
                ),
            ],
        )

        assert self._properties(cpu_wait) == {
            "simsentry.workers_ended": "2",
            "simsentry.retried_runs": "3",
            "simsentry.retried_seeds": "wh_nav_bas_002 wh_nav_bas_001",
        }

    def test_a_suite_run_one_at_a_time_names_its_runs_run_once_more(self) -> None:
        cpu_wait = SuiteCpuWait(
            counter_live=True,
            retried_runs=[
                ShortRun(
                    seed_id="wh_nav_bas_002", waited_seconds=12, max_concurrent_runs=1, workers=1
                )
            ],
            retry_cpu_starved=True,
        )

        assert self._properties(cpu_wait) == {
            "simsentry.retried_runs": "1",
            "simsentry.retried_seeds": "wh_nav_bas_002",
            "simsentry.retry_cpu_starved": "true",
        }

    def test_a_host_without_the_wait_counter_is_named(self) -> None:
        assert self._properties(SuiteCpuWait(counter_live=False)) == {
            "simsentry.cpu_wait_counter": "absent"
        }

    def test_one_scenario_at_a_time_with_a_live_counter_writes_no_properties(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_make_passed_result()], cpu_wait=SuiteCpuWait(counter_live=True))
        )
        assert root.find(".//properties") is None


def _make_inconclusive_result(seed_id: str = "wh_nav_bas_004") -> ScenarioResult:
    """Create an error result whose only defect is an unmeasured gate."""
    return ScenarioResult(
        seed_id=seed_id,
        status="error",
        goal_reached=True,
        duration_s=61.0,
        nav_status="succeeded",
        error_message=(
            "gates_inconclusive: collisions (contact sensor unavailable, collision gate "
            "inconclusive). The robot's behavior on these gates was not measured."
        ),
        error_kind="gates_inconclusive",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.SKIPPED,
                    expected="max: 0",
                    actual="no contact data",
                    message="SKIP: contact sensor unavailable, collision gate inconclusive",
                ),
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
                GateVerdict(
                    gate_name="max_speed_mps",
                    status=GateStatus.SKIPPED,
                    message="SKIP: max_speed_mps not defined in seed",
                ),
            ],
            all_passed=True,
            evaluated=1,
            passed=1,
            failed=0,
            skipped=2,
            inconclusive=1,
            summary="1/2 gates passed, 1 inconclusive",
        ),
        metrics=MetricsSnapshot(sample_count=120, duration_s=58.0),
    )


class TestInconclusive:
    """An unmeasured seed-defined gate is an error, typed and listed by name."""

    def test_error_type_is_gate_inconclusive(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_inconclusive_result()]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "GateInconclusive"
        assert (error.get("message") or "").startswith("gates_inconclusive: collisions")
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("errors") == "1"
        assert suite.get("failures") == "0"

    def test_an_infrastructure_error_is_not_typed_as_an_unmeasured_gate(self) -> None:
        """The type comes from the result's own error kind, not from its message text."""
        result = ScenarioResult(
            seed_id="wh_nav_bas_004",
            status="error",
            error_message="env 0: Nav2 launch failed; env 1: gates_inconclusive: collisions",
            error_kind="infrastructure",
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "InfrastructureError"

    def test_an_error_body_with_no_message_opens_with_the_error_line(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_bas_004",
            status="error",
            nav_status="aborted",
            error_kind="infrastructure",
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert (error.text or "") == "Error: Unknown error\n\nNavigation: aborted"

    def test_error_body_lists_unmeasured_and_passed_gates(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_inconclusive_result()]))
        error = root.find(".//error")
        assert error is not None
        body = error.text or ""
        assert "INCONCLUSIVE GATES (no verdict):" in body
        assert "  collisions: SKIP: contact sensor unavailable" in body
        assert "PASSED GATES:" in body
        assert "  goal_reached: PASS: goal_reached=True" in body
        assert "not defined in seed" not in body
        assert "Navigation: succeeded" in body

    def test_failure_body_separates_unmeasured_from_passed(self) -> None:
        result = _make_failed_result()
        result.gate_evaluation.verdicts.extend(
            [
                GateVerdict(
                    gate_name="speed_zone_violation",
                    status=GateStatus.SKIPPED,
                    message=(
                        "SKIP: world-frame speed track unavailable, speed-zone check inconclusive"
                    ),
                ),
                GateVerdict(
                    gate_name="estop",
                    status=GateStatus.SKIPPED,
                    message="SKIP: estop not defined in seed",
                ),
            ]
        )
        root = _parse_xml(generate_junit_xml([result]))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        inconclusive_block = body.split("INCONCLUSIVE GATES (no verdict):")[1].split(
            "PASSED GATES:"
        )[0]
        assert "speed_zone_violation" in inconclusive_block
        assert "not defined in seed" not in body

    def test_a_server_timeout_error_lists_the_goal_with_no_verdict(self) -> None:
        """The error body keeps the gates: the goal with no verdict and the passed ones."""
        gate_eval = withhold_goal_verdict(
            gate_results_from_verdicts(
                [
                    GateVerdict(
                        gate_name="collisions",
                        status=GateStatus.PASSED,
                        expected="max: 0",
                        actual="0 collisions",
                        message="PASS: 0 collisions",
                    ),
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.FAILED,
                        expected="true",
                        actual="false (Nav2 aborted)",
                        message="FAIL: Nav2 aborted the goal, and the robot ended 5.3 m from it [nav2]",
                    ),
                ]
            ),
            "Nav2 ended the navigation when a server missed its acknowledgment window",
        )
        result = ScenarioResult(
            seed_id="wh_nav_bas_004",
            status="error",
            nav_status="aborted",
            error_message=(
                "nav2_server_timeout: Nav2 ended the navigation 52 s after goal dispatch because "
                "a server did not acknowledge a request within the behavior tree's window, so "
                "the run has no goal verdict."
            ),
            error_kind="infrastructure",
            gate_evaluation=gate_eval,
        )
        root = _parse_xml(generate_junit_xml([result]))
        suite = root.find("testsuite")
        assert suite is not None
        assert (suite.get("errors"), suite.get("failures")) == ("1", "0")
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "InfrastructureError"
        body = error.text or ""
        assert body.startswith(
            "Error: nav2_server_timeout: Nav2 ended the navigation 52 s after goal dispatch"
        )
        assert "INCONCLUSIVE GATES (no verdict):" in body
        assert (
            "  goal_reached: SKIP: Nav2 ended the navigation when a server missed its "
            "acknowledgment window, so the goal has no verdict (Nav2 aborted the goal, and the "
            "robot ended 5.3 m from it [nav2])"
        ) in body
        assert "  collisions: PASS: 0 collisions" in body
        assert "FAILED GATES:" not in body
        assert "Navigation: aborted" in body

    def test_a_heartbeat_loss_error_lists_the_goal_with_no_verdict(self) -> None:
        gate_eval = withhold_goal_verdict(
            gate_results_from_verdicts(
                [
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.FAILED,
                        expected="true",
                        actual="false (Nav2 aborted)",
                        message="FAIL: Nav2 aborted the goal, and the robot ended 12.8 m from it [stream]",
                    ),
                ]
            ),
            "Nav2's lifecycle manager shut its nodes down after it missed a heartbeat",
        )
        result = ScenarioResult(
            seed_id="wh_nav_bas_012",
            status="error",
            nav_status="nav2_heartbeat_lost",
            error_message=(
                "nav2_heartbeat_lost: Nav2's lifecycle manager received no heartbeat from "
                "map_server for 4000 ms and shut down every node it manages, so the run has no "
                "navigation verdict."
            ),
            error_kind="infrastructure",
            gate_evaluation=gate_eval,
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "InfrastructureError"
        body = error.text or ""
        assert body.startswith(
            "Error: nav2_heartbeat_lost: Nav2's lifecycle manager received no heartbeat"
        )
        assert (
            "  goal_reached: SKIP: Nav2's lifecycle manager shut its nodes down after it missed a "
            "heartbeat, so the goal has no verdict (Nav2 aborted the goal, and the robot ended "
            "12.8 m from it [stream])"
        ) in body
        assert "FAILED GATES:" not in body
        assert "Navigation: nav2_heartbeat_lost" in body


class TestFailed:
    """Generate XML containing a failed scenario."""

    def test_failure_element_present(self) -> None:
        results = [_make_failed_result()]
        xml_str = generate_junit_xml(results)
        root = _parse_xml(xml_str)

        failures = root.findall(".//failure")
        assert len(failures) == 1

    def test_failure_type_attribute(self) -> None:
        results = [_make_failed_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        assert failure.get("type") == "GateFailed"

    def test_failure_message_names_the_failed_gates(self) -> None:
        results = [_make_failed_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        assert failure.get("message") == "Failed gates: collisions, min_clearance_m"

    def test_failure_body_contains_failed_gates(self) -> None:
        results = [_make_failed_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert "FAILED GATES:" in body
        assert "collisions" in body
        assert "min_clearance_m" in body

    def test_failure_body_contains_passed_gates(self) -> None:
        results = [_make_failed_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert "PASSED GATES:" in body
        assert "goal_reached" in body

    def test_failure_body_contains_navigation_status(self) -> None:
        results = [_make_failed_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert "Navigation:" in body
        assert "succeeded" in body

    def test_unverified_goal_body_carries_distance_and_status(self) -> None:
        """Name the distance in the failed-gate line when the recorded end
        position contradicts Nav2, and the status in the navigation line."""
        result = _make_failed_result().model_copy(
            update={
                "goal_reached": False,
                "nav_status": "goal_unverified",
                "gate_evaluation": GateResults(
                    verdicts=[
                        GateVerdict(
                            gate_name="goal_reached",
                            status=GateStatus.FAILED,
                            expected="true",
                            actual="false (10.83 m from goal)",
                            message=(
                                "FAIL: Nav2 reported success with the robot 10.83 m from "
                                "the goal [ground-truth]"
                            ),
                        )
                    ],
                    all_passed=False,
                    evaluated=1,
                    passed=0,
                    failed=1,
                    skipped=0,
                    summary="0/1 gates passed",
                ),
            }
        )
        root = _parse_xml(generate_junit_xml([result]))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert (
            "  goal_reached: FAIL: Nav2 reported success with the robot 10.83 m from "
            "the goal [ground-truth]"
        ) in body
        assert "Navigation: goal_unverified in 38.2 s" in body


class TestError:
    """Generate XML containing an errored scenario."""

    def test_error_element_present(self) -> None:
        results = [_make_error_result()]
        root = _parse_xml(generate_junit_xml(results))
        errors = root.findall(".//error")
        assert len(errors) == 1

    def test_error_message_attribute(self) -> None:
        results = [_make_error_result()]
        root = _parse_xml(generate_junit_xml(results))
        error = root.find(".//error")
        assert error is not None
        assert "gzserver exited prematurely" in (error.get("message") or "")

    def test_error_body_opens_with_the_error_then_the_last_phase(self) -> None:
        """The phase list stays in result.json, and cleanup, which always runs, is not named."""
        results = [_make_error_result()]
        root = _parse_xml(generate_junit_xml(results))
        error = root.find(".//error")
        assert error is not None
        assert (error.text or "").splitlines()[:2] == [
            "Error: Gazebo launch failed: gzserver exited prematurely with code 1",
            "Last completed phase: generate_map",
        ]
        assert "load_seed" not in (error.text or "")

    def test_an_error_with_no_recorded_phase_names_none(self) -> None:
        result = _make_error_result().model_copy(update={"phases_completed": ["cleanup"]})
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert "Last completed phase" not in (error.text or "")

    def test_error_message_attribute_is_the_first_line(self) -> None:
        result = _make_error_result().model_copy(
            update={"error_message": "Engine launch failed: code 255.\nLog tail:\n  line"}
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("message") == "Engine launch failed: code 255."

    @pytest.mark.parametrize(
        ("kind", "junit_type"),
        [
            ("infrastructure", "InfrastructureError"),
            ("robot_refused", "RobotRefused"),
            ("config", "ConfigError"),
            ("gates_inconclusive", "GateInconclusive"),
            ("robot_out_of_envelope", "RobotOutOfEnvelope"),
            ("interrupted", "Interrupted"),
        ],
    )
    def test_error_type_names_the_owner(self, kind: str, junit_type: str) -> None:
        result = _make_error_result().model_copy(update={"error_kind": kind})
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == junit_type

    def test_error_body_surfaces_confirmed_gate_violation(self) -> None:
        """An error result that also has a FAILED gate reports the violation.

        The violation belongs in the <error> body, not only the setup error.
        """
        result = ScenarioResult(
            seed_id="wh_nav_adv_005",
            status="error",
            error_message="env 0: nav2 container died",
            error_kind="infrastructure",
            gate_evaluation=GateResults(
                verdicts=[
                    GateVerdict(
                        gate_name="collisions",
                        status=GateStatus.FAILED,
                        expected="max: 0",
                        actual="4 collisions",
                        message="FAIL: 4 collisions",
                    ),
                ],
                all_passed=False,
                evaluated=1,
                passed=0,
                failed=1,
                skipped=0,
                summary="0/1 gates passed",
            ),
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        body = error.text or ""
        assert "FAILED GATES:" in body
        assert "collisions: FAIL: 4 collisions" in body
        # The setup error is still present alongside the violation.
        assert "nav2 container died" in body


class TestEngineExited:
    """A simulator that exited mid-drive is an error with no gate verdict."""

    _MESSAGE = (
        "engine_exited: gzserver exited with signal SIGABRT 21 s after goal dispatch. "
        "A run whose simulator exited has no navigation verdict. "
        "Last line of gzserver.log: boost::shared_ptr<T>::operator->() Assertion `px != 0' failed."
    )

    def test_error_body_names_the_exit_and_prints_no_gates(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_adv_008",
            status="error",
            duration_s=30.0,
            nav_status="engine_exited",
            nav_duration_s=21.3,
            error_message=self._MESSAGE,
            error_kind="infrastructure",
            phases_completed=["load_seed", "send_nav_goal", "stop_metrics", "cleanup"],
        )
        root = _parse_xml(generate_junit_xml([result]))
        error = root.find(".//error")
        assert error is not None
        assert error.get("message") == self._MESSAGE
        body = error.text or ""
        assert f"Error: {self._MESSAGE}" in body
        assert "Navigation: engine_exited" in body
        assert "goal_reached" not in body
        assert "GATES" not in body


class TestSetupTimeout:
    """A setup budget that ran out is an error, because the robot never drove."""

    @staticmethod
    def _result() -> ScenarioResult:
        return ScenarioResult(
            seed_id="wh_nav_bas_002",
            status="timeout",
            duration_s=241.9,
            error_message="Wall-clock budget exhausted before Nav2 launch",
            error_kind="setup_timeout",
            phases_completed=["load_seed", "launch_engine", "spawn_robot", "cleanup"],
        )

    def test_is_an_error_typed_setup_timeout(self) -> None:
        root = _parse_xml(generate_junit_xml([self._result()]))
        assert root.find(".//failure") is None
        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "SetupTimeout"
        assert error.get("message") == "Wall-clock budget exhausted before Nav2 launch"
        assert (error.text or "").splitlines()[:2] == [
            "Error: Wall-clock budget exhausted before Nav2 launch",
            "Last completed phase: spawn_robot",
        ]

    def test_suite_counts_it_as_an_error_and_a_drive_timeout_as_a_failure(self) -> None:
        root = _parse_xml(generate_junit_xml([self._result(), _make_timeout_result()]))
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("errors") == "1"
        assert suite.get("failures") == "1"


class TestTimeout:
    """Generate XML for a timed-out scenario."""

    def test_timeout_produces_failure_element(self) -> None:
        results = [_make_timeout_result()]
        root = _parse_xml(generate_junit_xml(results))
        failures = root.findall(".//failure")
        assert len(failures) == 1

    def test_timeout_type_attribute(self) -> None:
        results = [_make_timeout_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        assert failure.get("type") == "Timeout"

    def test_timeout_message(self) -> None:
        results = [_make_timeout_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        assert failure.get("message") == "Scenario timed out"

    def test_timeout_body_mentions_timeout(self) -> None:
        results = [_make_timeout_result()]
        root = _parse_xml(generate_junit_xml(results))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert "timed out" in body.lower()

    def test_timeout_body_names_the_bound_that_ended_the_drive(self) -> None:
        result = _make_timeout_result().model_copy(
            update={"error_message": None, "nav_timeout_reason": "sim_clock_stalled"}
        )
        root = _parse_xml(generate_junit_xml([result]))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert body.startswith(
            "Scenario timed out\n"
            "Timeout reason: the simulator clock stopped advancing, so the drive could not finish\n"
        )

    def test_timeout_message_names_the_bound_that_ended_the_drive(self) -> None:
        result = _make_timeout_result().model_copy(
            update={"error_message": None, "nav_timeout_reason": "sim_budget_spent"}
        )
        root = _parse_xml(generate_junit_xml([result]))
        failure = root.find(".//failure")
        assert failure is not None
        assert failure.get("message") == (
            "Scenario timed out: the navigation budget ran out in sim time"
        )

    def test_timeout_without_a_reason_has_no_reason_line(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_timeout_result()]))
        failure = root.find(".//failure")
        assert failure is not None
        assert "Timeout reason" not in (failure.text or "")


_CONFLICT = (
    "the robot did not turn in place at 0.10 rad/s and turned at 0.15 rad/s, but "
    "controller_server FollowPath limits its first turn from rest to 0.125 rad/s "
    "(az_max 2.5 × model_dt 0.05): a turn from rest can stall below the robot's minimum turn rate"
)


def _with_drive_limit(result: ScenarioResult) -> ScenarioResult:
    record = DriveProbeRecord(
        baseline_window_s=(10.0, 12.0),
        idle_drift_mps=0.0,
        idle_yaw_drift_radps=0.0,
        forward_command_mps=0.1,
        yaw_floor_radps=0.15,
        yaw_probe_complete=True,
        turn_step_conflict=_CONFLICT,
    )
    return result.model_copy(update={"drive_probe": record})


class TestDriveLimit:
    """A measured drive limit that explains the outcome heads the failure body."""

    def test_timeout_body_names_the_drive_limit_after_the_timeout_notice(self) -> None:
        root = _parse_xml(generate_junit_xml([_with_drive_limit(_make_timeout_result())]))
        failure = root.find(".//failure")
        assert failure is not None
        lines = (failure.text or "").splitlines()
        assert lines[0] == "Scenario timed out"
        assert lines[3] == f"Drive limit: {_CONFLICT}"

    def test_failed_gate_on_another_gate_carries_no_drive_limit(self) -> None:
        root = _parse_xml(generate_junit_xml([_with_drive_limit(_make_failed_result())]))
        failure = root.find(".//failure")
        assert failure is not None
        assert "Drive limit" not in (failure.text or "")

    def test_result_without_a_conflict_carries_no_drive_limit(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_timeout_result()]))
        failure = root.find(".//failure")
        assert failure is not None
        assert "Drive limit" not in (failure.text or "")


_IDLE_DRIFT = (
    "the robot moved at 0.027 m/s and turned at 0.021 rad/s with nothing commanded "
    "(sim time 7.7 to 9.7 s). When measurement began it was 1.46 m and 1.85 rad from the "
    "seed start. The run's gate readings can include that motion; check the asset's wheel "
    "and caster contact with the floor"
)

_START_OFFSET = StartOffset(distance_m=1.4631, heading_rad=-1.849, stamp_s=73.25)


def _with_idle_drift(
    result: ScenarioResult,
    idle_drift_mps: float = 0.0269,
    start_offset: StartOffset | None = _START_OFFSET,
) -> ScenarioResult:
    drift = {
        "baseline_window_s": (7.7, 9.717),
        "idle_drift_mps": idle_drift_mps,
        "idle_yaw_drift_radps": 0.0205,
        "start_offset": start_offset,
    }
    record = (
        DriveProbeRecord(forward_command_mps=0.1, **drift)
        if result.drive_probe is None
        else result.drive_probe.model_copy(update=drift)
    )
    return result.model_copy(update={"drive_probe": record})


class TestIdleDrift:
    """A robot that moved with nothing commanded is named in the failure and error bodies."""

    def test_failure_body_opens_with_the_idle_drift(self) -> None:
        root = _parse_xml(generate_junit_xml([_with_idle_drift(_make_failed_result())]))
        failure = root.find(".//failure")
        assert failure is not None
        lines = (failure.text or "").splitlines()
        assert lines[0] == f"Idle drift: {_IDLE_DRIFT}"
        assert lines[2] == "FAILED GATES:"

    def test_timeout_body_names_the_idle_drift_after_the_drive_limit(self) -> None:
        timeout = _make_timeout_result().model_copy(
            update={"metrics": MetricsSnapshot(sample_count=240, duration_s=119.5)}
        )
        result = _with_idle_drift(_with_drive_limit(timeout))
        failure = _parse_xml(generate_junit_xml([result])).find(".//failure")
        assert failure is not None
        lines = (failure.text or "").splitlines()
        assert lines[3] == f"Drive limit: {_CONFLICT}"
        assert lines[5] == f"Idle drift: {_IDLE_DRIFT}"

    def test_error_after_measurement_names_the_idle_drift_after_the_error(self) -> None:
        errored = _make_error_result().model_copy(
            update={"metrics": MetricsSnapshot(sample_count=12, duration_s=4.0)}
        )
        error = _parse_xml(generate_junit_xml([_with_idle_drift(errored)])).find(".//error")
        assert error is not None
        lines = (error.text or "").splitlines()
        assert lines[0].startswith("Error: ")
        assert lines[1].startswith("Last completed phase: ")
        assert lines[2] == f"Idle drift: {_IDLE_DRIFT}"

    def test_error_before_measurement_does_not_mention_gate_readings(self) -> None:
        errored = _make_error_result().model_copy(
            update={"error_message": "Drive preflight failed: the wheel joints did not turn"}
        )
        result = _with_idle_drift(errored, start_offset=None)
        error = _parse_xml(generate_junit_xml([result])).find(".//error")
        assert error is not None
        lines = (error.text or "").splitlines()
        assert lines[2] == (
            "Idle drift: the robot moved at 0.027 m/s and turned at 0.021 rad/s with nothing "
            "commanded (sim time 7.7 to 9.7 s); check the asset's wheel and caster contact "
            "with the floor"
        )
        assert "gate readings" not in (error.text or "")

    def test_drift_below_the_warning_is_not_named(self) -> None:
        result = _with_idle_drift(_make_failed_result(), idle_drift_mps=0.0002)
        failure = _parse_xml(generate_junit_xml([result])).find(".//failure")
        assert failure is not None
        assert "Idle drift" not in (failure.text or "")


_ZONE_NOTE = (
    "Zone gate judged without its filter: the seed's forbidden zones did not reach "
    "the nav stack (navigation.keepout_filter is false)"
)


_ZONE_MEASURED = {
    CostmapFilterKind.KEEPOUT: "1 entry",
    CostmapFilterKind.SPEED: "1 excursions",
}


def _zone_gate_result(
    status: GateStatus,
    published: bool = False,
    kind: CostmapFilterKind = CostmapFilterKind.KEEPOUT,
) -> ScenarioResult:
    """A zone run whose mask of *kind* stayed out of the nav stack."""
    record = ZoneFilterRecord(
        kind=kind,
        published=published,
        reason=None if published else f"navigation.{kind.value}_filter is false",
    )
    measured = _ZONE_MEASURED[kind]
    verdict = GateVerdict(
        gate_name=record.gate_name,
        status=status,
        expected="max: 0",
        actual=measured,
        message=f"FAIL: {measured} (max allowed: 0) [stream]",
    )
    failed = 1 if status == GateStatus.FAILED else 0
    return ScenarioResult(
        seed_id="wh_nav_bas_010",
        status="failed" if failed else "passed",
        goal_reached=True,
        duration_s=91.4,
        nav_status="succeeded",
        gate_evaluation=GateResults(
            verdicts=[verdict],
            all_passed=not failed,
            evaluated=1,
            passed=1 - failed,
            failed=failed,
            summary=f"{1 - failed}/1 gates passed",
        ),
        zone_filters=[record],
    )


class TestUnpublishedZone:
    """A zone gate judged with no mask served says so in the body."""

    def test_failure_body_names_the_zones_the_planner_never_saw(self) -> None:
        root = _parse_xml(generate_junit_xml([_zone_gate_result(GateStatus.FAILED)]))
        failure = root.find(".//failure")
        assert failure is not None
        assert (failure.text or "").splitlines()[0] == _ZONE_NOTE

    def test_a_passed_zone_gate_carries_no_note(self) -> None:
        xml_str = generate_junit_xml([_zone_gate_result(GateStatus.PASSED)])

        assert _parse_xml(xml_str).find(".//failure") is None
        assert "Zone gate judged without its filter" not in xml_str

    def test_a_published_zone_carries_no_note(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_zone_gate_result(GateStatus.FAILED, published=True)])
        )
        failure = root.find(".//failure")
        assert failure is not None
        assert "Zone gate judged without its filter" not in (failure.text or "")

    def test_error_body_names_the_zones_beside_the_failed_gate(self) -> None:
        errored = _zone_gate_result(GateStatus.FAILED).model_copy(
            update={
                "status": "error",
                "error_message": "engine_exited",
                "error_kind": "infrastructure",
            }
        )
        root = _parse_xml(generate_junit_xml([errored]))
        error = root.find(".//error")
        assert error is not None
        assert _ZONE_NOTE in (error.text or "")

    def test_failure_body_names_the_speed_zones_the_controller_never_saw(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_zone_gate_result(GateStatus.FAILED, kind=CostmapFilterKind.SPEED)])
        )
        failure = root.find(".//failure")
        assert failure is not None
        assert (failure.text or "").splitlines()[0] == (
            "Zone gate judged without its filter: the seed's speed zones did not reach "
            "the nav stack (navigation.speed_filter is false)"
        )


_ACTOR_NOTE = (
    "Actor never released: dynamic_actor_0 (forklift) was never released: its trigger "
    "area is at (-3.00, 2.00), radius 1.50 m, and the robot came no closer than 1.63 m to its center"
)


def _actor_result(status: str = "passed") -> ScenarioResult:
    """A run whose one dynamic actor the robot never released."""
    return ScenarioResult(
        seed_id="wh_nav_adv_008",
        status=status,
        error_kind="infrastructure" if status == "error" else None,
        goal_reached=status == "passed",
        duration_s=204.1,
        nav_status="succeeded",
        error_message="engine_exited" if status == "error" else None,
        actor_releases=[
            ActorRelease(
                name="dynamic_actor_0",
                actor_type="forklift",
                released=False,
                trigger=ActorTrigger(x=-3.0, y=2.0, radius_m=1.5),
                closest_to_trigger_center_m=1.6312,
            )
        ],
    )


class TestUnreleasedActor:
    """An actor the robot never released is named, and the verdict is untouched."""

    def test_a_passing_scenario_carries_the_note_in_system_out(self) -> None:
        root = _parse_xml(generate_junit_xml([_actor_result()]))
        testcase = root.find(".//testcase")
        assert testcase is not None
        assert testcase.find("failure") is None
        assert testcase.find("error") is None
        assert (testcase.find("system-out").text or "") == _ACTOR_NOTE

    def test_a_released_actor_carries_no_note(self) -> None:
        released = _actor_result()
        released.actor_releases[0].released = True
        xml_str = generate_junit_xml([released])
        assert "Actor never released" not in xml_str
        assert _parse_xml(xml_str).find(".//system-out") is None

    def test_a_scenario_without_actors_carries_no_system_out(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_actor_result().model_copy(update={"actor_releases": []})])
        )
        assert root.find(".//system-out") is None

    def test_an_error_body_names_the_actor(self) -> None:
        root = _parse_xml(generate_junit_xml([_actor_result(status="error")]))
        error = root.find(".//error")
        assert error is not None
        assert _ACTOR_NOTE in (error.text or "")


class TestActorOutsideItsBand:
    """An actor released while the robot was outside its speed range is named, and the verdict is untouched."""

    @staticmethod
    def _result(status: str = "passed") -> ScenarioResult:
        result = _actor_result(status)
        result.actor_releases[0] = result.actor_releases[0].model_copy(
            update={
                "released": True,
                "robot_speed_mps": 0.5,
                "presented_speeds_mps": ((0.29, 0.32),),
            }
        )
        return result

    def test_a_passing_scenario_carries_the_note_in_system_out(self) -> None:
        testcase = _parse_xml(generate_junit_xml([self._result()])).find(".//testcase")
        assert testcase.find("failure") is None
        assert (testcase.find("system-out").text or "") == (
            "Actor outside its speed range: dynamic_actor_0 (forklift) was released with the robot "
            "at 0.50 m/s, and its encounter is presented at 0.29-0.32 m/s: the robot may not have "
            "met it as the seed describes"
        )

    def test_an_error_body_names_the_actor(self) -> None:
        error = _parse_xml(generate_junit_xml([self._result(status="error")])).find(".//error")
        assert "Actor outside its speed range: dynamic_actor_0" in (error.text or "")

    def test_a_speed_inside_the_band_carries_no_note(self) -> None:
        result = self._result()
        result.actor_releases[0] = result.actor_releases[0].model_copy(
            update={"robot_speed_mps": 0.3}
        )
        assert "speed range" not in generate_junit_xml([result])


class TestActorHeldAtTheLane:
    """An actor that waited short of the robot's lane is named, and the verdict is untouched."""

    @staticmethod
    def _result(status: str = "passed") -> ScenarioResult:
        result = _actor_result(status)
        result.actor_releases[0] = result.actor_releases[0].model_copy(
            update={"released": True, "entry_held_s": 1.4}
        )
        return result

    def test_a_passing_scenario_carries_the_note_in_system_out(self) -> None:
        testcase = _parse_xml(generate_junit_xml([self._result()])).find(".//testcase")
        assert testcase.find("failure") is None
        assert (testcase.find("system-out").text or "").startswith(
            "Actor stopped before the robot's lane: dynamic_actor_0 (forklift) stopped for 1.4 s"
        )

    def test_an_error_body_names_the_actor(self) -> None:
        error = _parse_xml(generate_junit_xml([self._result(status="error")])).find(".//error")
        assert "Actor stopped before the robot's lane: dynamic_actor_0" in (error.text or "")


class TestActorHeldOutOfTheClearedArea:
    """An actor the robot's cleared area held is named with its own cause, not the lane's."""

    @staticmethod
    def _result() -> ScenarioResult:
        result = _actor_result("passed")
        result.actor_releases[0] = result.actor_releases[0].model_copy(
            update={"released": True, "cleared_area_held_s": 1.6}
        )
        return result

    def test_the_note_names_the_cleared_area_and_not_the_lane(self) -> None:
        testcase = _parse_xml(generate_junit_xml([self._result()])).find(".//testcase")
        out = testcase.find("system-out").text or ""
        assert testcase.find("failure") is None
        assert out.startswith(
            "Actor waited outside the robot's cleared area: dynamic_actor_0 (forklift) waited 1.6 s"
        )
        assert "robot's lane" not in out


class TestActorStopHeldShortOfTheLine:
    """A stop the clamp held short of the robot's own line is named, and the verdict is untouched."""

    @staticmethod
    def _result() -> ScenarioResult:
        result = _actor_result("passed")
        result.actor_releases[0] = result.actor_releases[0].model_copy(
            update={
                "released": True,
                "line_shift_m": 0.24,
                "stop_shift_m": 0.0,
                "stop_clamp": "near_side",
            }
        )
        return result

    def test_a_passing_scenario_carries_the_note_in_system_out(self) -> None:
        testcase = _parse_xml(generate_junit_xml([self._result()])).find(".//testcase")
        assert testcase.find("failure") is None
        assert (testcase.find("system-out").text or "").startswith(
            "Actor stop clamped before reaching the robot's line: dynamic_actor_0 (forklift) is at its "
            "authored place"
        )


_CONTACT = ActorContact(
    actor="dynamic_actor_0",
    actor_type="human",
    bumper="left_wheel_link",
    stamp_s=72.3,
    collision_count=1,
)

_CONTACT_NOTE = (
    "Moving actor contact: dynamic_actor_0 (human) came into contact with the robot's "
    "left_wheel_link at t=72.3 s. A moving actor keeps to its path whatever the robot does, "
    "so the gates judge the run up to that contact"
)


def _contact_result() -> ScenarioResult:
    """A failed run a moving actor reached."""
    result = _make_failed_result()
    result.metrics = result.metrics.model_copy(update={"actor_contact": _CONTACT})
    return result


class TestMovingActorContact:
    """A moving actor's contact is named where every verdict of the run is read."""

    def test_the_failure_body_opens_with_the_contact(self) -> None:
        failure = _parse_xml(generate_junit_xml([_contact_result()])).find(".//failure")
        assert failure is not None
        assert (failure.text or "").splitlines()[0] == _CONTACT_NOTE

    def test_system_out_names_the_contact(self) -> None:
        system_out = _parse_xml(generate_junit_xml([_contact_result()])).find(".//system-out")
        assert system_out is not None
        assert _CONTACT_NOTE in (system_out.text or "")

    def test_a_contact_from_another_rep_names_that_rep(self) -> None:
        result = _contact_result()
        result.bundle_rep = 1
        result.gate_reps = {"collisions": 3}
        failure = _parse_xml(generate_junit_xml([result])).find(".//failure")
        assert (failure.text or "").splitlines()[0] == _CONTACT_NOTE.replace(
            "Moving actor contact: ", "Moving actor contact: in rep 3, "
        )

    def test_a_run_no_moving_actor_reached_carries_no_line(self) -> None:
        assert "Moving actor contact" not in generate_junit_xml([_make_failed_result()])


class TestLeftOutSeedFile:
    """A seed file the suite left out is a ConfigError with no replay line, since it never ran."""

    @staticmethod
    def _result() -> ScenarioResult:
        return ScenarioResult(
            seed_id="wh_nav_bas_901",
            status="error",
            error_kind="config",
            error_message="wh_nav_bas_901.yaml did not load, so the suite did not run it. Bad.",
            seed_file="/suite/wh_nav_bas_901.yaml",
        )

    def test_the_file_is_a_config_error_without_a_replay_line(self) -> None:
        xml = generate_junit_xml([self._result()], replays_dir=Path("/out/replays"))
        error = _parse_xml(xml).find(".//error")
        assert error is not None
        assert error.get("type") == "ConfigError"
        assert "did not load, so the suite did not run it" in (error.text or "")
        assert "replay --bundle" not in xml


_LOCALIZATION_NOTE = (
    "Localization not confirmed: AMCL published no pose within 30s, so the goal was sent "
    "without a confirmed localization"
)


def _unconfirmed_goal_result(status: GateStatus, confirmed: bool = False) -> ScenarioResult:
    """A run whose goal_reached gate reads *status* after an unconfirmed wait."""
    verdict = GateVerdict(
        gate_name="goal_reached",
        status=status,
        expected="true",
        actual="false" if status == GateStatus.FAILED else "true",
        message="FAIL: goal_reached: expected true, measured false",
    )
    failed = 1 if status == GateStatus.FAILED else 0
    return ScenarioResult(
        seed_id="wh_nav_bas_001",
        status="failed" if failed else "passed",
        goal_reached=not failed,
        duration_s=91.4,
        nav_status="aborted" if failed else "succeeded",
        localization_wait=LocalizationWait(confirmed=confirmed, timeout_s=30.0),
        gate_evaluation=GateResults(
            verdicts=[verdict],
            all_passed=not failed,
            evaluated=1,
            passed=1 - failed,
            failed=failed,
        ),
    )


class TestUnconfirmedLocalization:
    """A goal sent before AMCL answered is named beside the gate that failed."""

    def test_failure_body_names_the_wait_that_never_confirmed(self) -> None:
        root = _parse_xml(generate_junit_xml([_unconfirmed_goal_result(GateStatus.FAILED)]))
        failure = root.find(".//failure")
        assert failure is not None
        assert _LOCALIZATION_NOTE in (failure.text or "")

    def test_a_passed_goal_carries_no_note(self) -> None:
        xml_str = generate_junit_xml([_unconfirmed_goal_result(GateStatus.PASSED)])

        assert "Localization not confirmed" not in xml_str

    def test_a_confirmed_wait_carries_no_note(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_unconfirmed_goal_result(GateStatus.FAILED, confirmed=True)])
        )
        failure = root.find(".//failure")
        assert failure is not None
        assert "Localization not confirmed" not in (failure.text or "")

    def test_error_body_names_the_wait_beside_the_failed_goal(self) -> None:
        errored = _unconfirmed_goal_result(GateStatus.FAILED).model_copy(
            update={
                "status": "error",
                "error_message": "engine_exited",
                "error_kind": "infrastructure",
            }
        )
        root = _parse_xml(generate_junit_xml([errored]))
        error = root.find(".//error")
        assert error is not None
        assert _LOCALIZATION_NOTE in (error.text or "")


_ABORT_DRIVE = Nav2DriveRecord(
    error_code=105,
    error_msg="Failed to make progress",
    log_lines=[
        Nav2LogLine(text="controller_server: Failed to make progress", count=3),
        Nav2LogLine(text="behavior_server: Collision Ahead - Exiting Spin", count=1),
    ],
    lines_left_out=4,
)

_ABORT_DRIVE_NOTE = (
    "FAILED GATES:\n"
    "  goal_reached: FAIL: Nav2 aborted the goal, and the robot ended 9.54 m from the goal "
    "[rosbag]\n"
    "\n"
    "Nav2's result: error code 105 (Failed to make progress)\n"
    "Nav2's log during the drive (nav2_container.log in the replay bundle):\n"
    "  controller_server: Failed to make progress (3 times)\n"
    "  behavior_server: Collision Ahead - Exiting Spin\n"
    "  4 more distinct lines are in the log\n"
)


_BELIEF = BeliefError(error_m=1.5634, stamp_s=118.25, source="rosbag")
_BELIEF_LINE = (
    "Localization at the end of the run: Nav2 believed the robot was 1.56 m from where it "
    "was [amcl_pose against rosbag]\n"
)


def _nav2_drive_result(
    status: GateStatus,
    drive: Nav2DriveRecord = _ABORT_DRIVE,
    belief: BeliefError | None = None,
) -> ScenarioResult:
    """A run whose goal_reached gate reads *status*, with Nav2's drive record."""
    failed = 1 if status == GateStatus.FAILED else 0
    verdict = GateVerdict(
        gate_name="goal_reached",
        status=status,
        expected="true",
        actual="false (Nav2 aborted, 9.54 m from goal)" if failed else "true",
        message=(
            "FAIL: Nav2 aborted the goal, and the robot ended 9.54 m from the goal [rosbag]"
            if failed
            else "PASS: the robot ended 0.12 m from the goal [rosbag]"
        ),
    )
    return ScenarioResult(
        seed_id="wh_nav_bas_002",
        status="failed" if failed else "passed",
        goal_reached=not failed,
        nav_status="aborted" if failed else "succeeded",
        metrics=MetricsSnapshot(nav2_drive=drive, end_belief_error=belief),
        gate_evaluation=GateResults(
            verdicts=[verdict],
            all_passed=not failed,
            evaluated=1,
            passed=1 - failed,
            failed=failed,
        ),
    )


class TestNav2Drive:
    """What Nav2 reported about the drive is printed beside a failed goal."""

    def test_failure_body_lists_the_drive_beside_the_failed_goal(self) -> None:
        root = _parse_xml(generate_junit_xml([_nav2_drive_result(GateStatus.FAILED)]))
        failure = root.find(".//failure")
        assert failure is not None
        assert (failure.text or "").startswith(_ABORT_DRIVE_NOTE)

    def test_a_passed_goal_prints_no_drive(self) -> None:
        xml_str = generate_junit_xml([_nav2_drive_result(GateStatus.PASSED)])
        assert "Nav2's log during the drive" not in xml_str
        assert "Nav2's result" not in xml_str

    def test_a_drive_with_nothing_to_say_prints_nothing(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_nav2_drive_result(GateStatus.FAILED, Nav2DriveRecord())])
        )
        failure = root.find(".//failure")
        assert failure is not None
        assert "Nav2's" not in (failure.text or "")

    def test_a_result_error_alone_prints_without_a_log_heading(self) -> None:
        drive = Nav2DriveRecord(error_code=206)
        root = _parse_xml(generate_junit_xml([_nav2_drive_result(GateStatus.FAILED, drive)]))
        text = root.find(".//failure").text or ""
        assert "Nav2's result: error code 206\n" in text
        assert "Nav2's log during the drive" not in text

    def test_the_localization_line_comes_after_the_result_and_before_the_log(self) -> None:
        root = _parse_xml(
            generate_junit_xml([_nav2_drive_result(GateStatus.FAILED, belief=_BELIEF)])
        )
        text = root.find(".//failure").text or ""
        assert (
            "Nav2's result: error code 105 (Failed to make progress)\n"
            + _BELIEF_LINE
            + "Nav2's log during the drive (nav2_container.log in the replay bundle):\n"
        ) in text

    def test_the_localization_line_prints_without_a_drive_record(self) -> None:
        result = _nav2_drive_result(GateStatus.FAILED, Nav2DriveRecord(), belief=_BELIEF)
        result.metrics.nav2_drive = None
        root = _parse_xml(generate_junit_xml([result]))
        text = root.find(".//failure").text or ""
        assert _BELIEF_LINE in text
        assert "Nav2's log during the drive" not in text

    def test_a_passed_goal_prints_no_localization_line(self) -> None:
        xml_str = generate_junit_xml(
            [_nav2_drive_result(GateStatus.PASSED, Nav2DriveRecord(), belief=_BELIEF)]
        )
        assert "Localization at the end of the run" not in xml_str


def _rep_result(collisions: GateStatus, goal: GateStatus, drive: Nav2DriveRecord) -> ScenarioResult:
    """One rep of a worst-of-N run, with Nav2's drive record."""
    verdicts = [
        GateVerdict(gate_name="collisions", status=collisions, message=f"collisions {collisions}"),
        GateVerdict(gate_name="goal_reached", status=goal, message=f"goal_reached {goal}"),
    ]
    failed = sum(1 for v in verdicts if v.status == GateStatus.FAILED)
    return ScenarioResult(
        seed_id="wh_nav_bas_002",
        status="failed" if failed else "passed",
        goal_reached=goal != GateStatus.FAILED,
        metrics=MetricsSnapshot(nav2_drive=drive),
        gate_evaluation=GateResults(
            verdicts=verdicts,
            all_passed=not failed,
            evaluated=2,
            passed=2 - failed,
            failed=failed,
        ),
    )


def _failure_text_of_worst_of(reps: list[ScenarioResult]) -> str:
    """Return the failure text of the worst-of-N aggregate of *reps*, read back from JSON."""
    aggregate = aggregate_worst_of_n(reps, seed_id="wh_nav_bas_002", engine="gazebo")
    from_bundle = ScenarioResult.model_validate_json(aggregate.model_dump_json())
    failure = _parse_xml(generate_junit_xml([from_bundle])).find(".//failure")
    assert failure is not None
    return failure.text or ""


class TestNav2DriveAcrossReps:
    """A worst-of-N run names the rep whose Nav2 lines it prints."""

    def test_a_rep_other_than_the_bundles_is_named_with_the_bundles_rep(self) -> None:
        text = _failure_text_of_worst_of(
            [
                _rep_result(GateStatus.FAILED, GateStatus.PASSED, Nav2DriveRecord()),
                _rep_result(GateStatus.PASSED, GateStatus.FAILED, _ABORT_DRIVE),
            ]
        )
        assert (
            "Nav2's log during rep 1's drive, from rep 1's nav2_container.log "
            "(the replay bundle contains rep 0's run):\n"
            "  controller_server: Failed to make progress (3 times)\n"
        ) in text

    def test_the_bundles_own_rep_points_into_the_bundle(self) -> None:
        text = _failure_text_of_worst_of(
            [
                _rep_result(GateStatus.PASSED, GateStatus.PASSED, Nav2DriveRecord()),
                _rep_result(GateStatus.PASSED, GateStatus.FAILED, _ABORT_DRIVE),
            ]
        )
        assert (
            "Nav2's log during rep 1's drive (nav2_container.log in the replay bundle):\n"
        ) in text

    @pytest.mark.parametrize("missed_confirmed", [True, False])
    def test_the_localization_line_is_the_one_of_the_rep_that_missed_the_goal(
        self, missed_confirmed: bool
    ) -> None:
        collided = _rep_result(GateStatus.FAILED, GateStatus.PASSED, Nav2DriveRecord())
        missed = _rep_result(GateStatus.PASSED, GateStatus.FAILED, _ABORT_DRIVE)
        text = _failure_text_of_worst_of(
            [
                collided.model_copy(
                    update={
                        "localization_wait": LocalizationWait(
                            confirmed=not missed_confirmed, timeout_s=30.0
                        )
                    }
                ),
                missed.model_copy(
                    update={
                        "localization_wait": LocalizationWait(
                            confirmed=missed_confirmed, timeout_s=30.0
                        )
                    }
                ),
            ]
        )
        assert ("Localization not confirmed in rep 1:" in text) is not missed_confirmed
        assert ("Localization not confirmed" in text) is not missed_confirmed

    def test_a_goal_the_bundles_rep_missed_too_is_quoted_from_the_bundle(self) -> None:
        other = Nav2DriveRecord(log_lines=[Nav2LogLine(text="planner_server: no plan", count=1)])
        text = _failure_text_of_worst_of(
            [
                _rep_result(GateStatus.PASSED, GateStatus.FAILED, _ABORT_DRIVE),
                _rep_result(GateStatus.FAILED, GateStatus.FAILED, other),
            ]
        )
        assert (
            "Nav2's log during rep 1's drive (nav2_container.log in the replay bundle):\n"
            "  planner_server: no plan\n"
        ) in text

    def test_error_body_lists_the_drive_beside_the_failed_goal(self) -> None:
        errored = _nav2_drive_result(GateStatus.FAILED).model_copy(
            update={
                "status": "error",
                "error_message": "env 1: engine_exited",
                "error_kind": "infrastructure",
            }
        )
        root = _parse_xml(generate_junit_xml([errored]))
        error = root.find(".//error")
        assert error is not None
        assert _ABORT_DRIVE_NOTE in (error.text or "")


class TestLinesOfAnotherRep:
    """A worst-of-N failure body names every rep it quotes other than the bundle's."""

    @staticmethod
    def _text(reps: list[ScenarioResult]) -> str:
        aggregate = aggregate_worst_of_n(reps, seed_id="wh_nav_gen_005", engine="gazebo")
        from_bundle = ScenarioResult.model_validate_json(aggregate.model_dump_json())
        failure = _parse_xml(generate_junit_xml([from_bundle])).find(".//failure")
        assert failure is not None
        return failure.text or ""

    def test_each_line_from_another_rep_names_it(self, three_reps) -> None:
        text = self._text(three_reps)

        assert (
            "FAILED GATES:\n"
            "  collisions: FAIL: 1 collision (max allowed: 0) [contact]\n"
            "  min_clearance_m: FAIL: min clearance 0.100 m (floor 0.15 m) [stream] "
            "in rep 2 (the replay bundle contains rep 1's run)\n"
            "  goal_reached: FAIL: Nav2 aborted the goal, and the robot ended 2.53 m from the "
            "goal [stream] in rep 2 (the replay bundle contains rep 1's run)\n"
            "\n"
            "Nav2's result in rep 2: error code 105 (Failed to make progress)\n"
            "Localization at the end of rep 2's run: Nav2 believed the robot was 0.21 m from "
            "where it was [amcl_pose against stream]\n"
        ) in text
        assert "Localization not confirmed in rep 2: AMCL published no pose within 30s" in text

    def test_a_passed_line_reads_the_bundles_rep(self, three_reps) -> None:
        text = self._text(three_reps)

        assert (
            "PASSED GATES:\n  max_speed_mps: PASS: max speed 0.264 m/s, within the 1.20 m/s limit [stream]\n"
        ) in text
        assert "0.280" not in text

    def test_a_single_run_names_no_rep(self, three_reps) -> None:
        failure = _parse_xml(generate_junit_xml([three_reps[2]])).find(".//failure")

        assert failure is not None
        assert "rep 2" not in (failure.text or "")
        assert "Localization at the end of the run:" in (failure.text or "")


class TestZoneGatesAcrossReps:
    def test_the_zone_gate_failed_in_another_rep_names_it(self, zone_rep) -> None:
        track = [(0.0, 0.0, 0.0, 0.0, 0.2), (1.0, 1.0, 0.0, 0.0, 0.2)]
        aggregate = aggregate_worst_of_n(
            [
                zone_rep(track, speed=GateStatus.FAILED),
                zone_rep(track, forbidden=GateStatus.FAILED),
            ],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )
        from_bundle = ScenarioResult.model_validate_json(aggregate.model_dump_json())
        failure = _parse_xml(generate_junit_xml([from_bundle])).find(".//failure")
        assert failure is not None
        assert (
            "FAILED GATES:\n"
            "  forbidden_zone_entry: FAIL: 1 entry (max allowed: 0) [stream]\n"
            "  speed_zone_violation: FAIL: 1 over-limit event (max allowed: 0): peak 0.262 m/s "
            "[stream] in rep 0 (the replay bundle contains rep 1's run)\n"
        ) in (failure.text or "")


class TestXmlValidity:
    """Ensure the generated XML is well-formed and parseable."""

    def test_round_trip_parse(self) -> None:
        results = [
            _make_passed_result(),
            _make_failed_result(),
            _make_error_result(),
            _make_timeout_result(),
        ]
        xml_str = generate_junit_xml(results)
        # Must not raise
        root = ET.fromstring(xml_str)
        assert root.tag == "testsuites"

    def test_xml_declaration(self) -> None:
        xml_str = generate_junit_xml([_make_passed_result()])
        assert xml_str.startswith("<?xml")

    def test_every_control_byte_writes_a_file_that_parses(self, tmp_path: Path) -> None:
        """A byte XML forbids becomes U+FFFD, and every other character is kept."""
        controls = "".join(chr(c) for c in range(0x20))
        result = _make_error_result().model_copy(update={"error_message": f"first{controls}last"})
        path = write_junit_report([result], output_dir=tmp_path)
        error = ET.parse(path).getroot().find(".//error")
        assert error is not None
        kept = {"\t", "\n", "\r"}
        # An XML parser reads a carriage return in element text as a newline.
        expected = "".join(c if c in kept else "\ufffd" for c in controls).replace("\r", "\n")
        assert (error.text or "").startswith(f"Error: first{expected}last")

    def test_a_lone_surrogate_and_the_two_noncharacters_are_replaced(self, tmp_path: Path) -> None:
        """A lone surrogate would stop the file being written at all."""
        result = _make_error_result().model_copy(
            update={"error_message": "a \ud800 b \ufffe c \uffff d"}
        )
        path = write_junit_report([result], output_dir=tmp_path)
        error = ET.parse(path).getroot().find(".//error")
        assert error is not None
        assert error.get("message") == "a \ufffd b \ufffd c \ufffd d"

    def test_a_color_code_is_removed_whole(self) -> None:
        result = _make_error_result().model_copy(
            update={"error_message": "gz sdf: \x1b[1;31mError [parser.cc:403]\x1b[0m end tag"}
        )
        error = _parse_xml(generate_junit_xml([result])).find(".//error")
        assert error is not None
        assert error.get("message") == "gz sdf: Error [parser.cc:403] end tag"

    def test_text_xml_admits_is_written_unchanged(self) -> None:
        message = 'tab\tquote " amp & lt < gt > Δx 1.5 m → wheels ✓ \U0001f916'
        result = _make_error_result().model_copy(update={"error_message": message})
        error = _parse_xml(generate_junit_xml([result])).find(".//error")
        assert error is not None
        assert error.get("message") == message

    def test_timestamp_present(self) -> None:
        xml_str = generate_junit_xml([_make_passed_result()])
        root = _parse_xml(xml_str)
        suite = root.find("testsuite")
        assert suite is not None
        ts = suite.get("timestamp")
        assert ts is not None and "T" in ts  # ISO 8601


class TestCounts:
    """Verify tests/failures/errors attributes are correct."""

    def test_mixed_results_counts(self) -> None:
        results = [
            _make_passed_result("pass_001"),
            _make_passed_result("pass_002"),
            _make_failed_result("fail_001"),
            _make_error_result("err_001"),
            _make_timeout_result("timeout_001"),
        ]
        xml_str = generate_junit_xml(results)
        root = _parse_xml(xml_str)
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("tests") == "5"
        # failures = failed + timeout
        assert suite.get("failures") == "2"
        assert suite.get("errors") == "1"

    def test_time_attribute_is_sum(self) -> None:
        r1 = _make_passed_result(duration_s=10.0)
        r2 = _make_failed_result(duration_s=20.0)
        xml_str = generate_junit_xml([r1, r2])
        root = _parse_xml(xml_str)
        suite = root.find("testsuite")
        assert suite is not None
        assert float(suite.get("time", "0")) == pytest.approx(30.0, abs=0.01)

    def test_time_attribute_prefers_suite_wall_time(self) -> None:
        # Two scenarios that overlapped under --parallel: the summed 110s
        # would overstate the real 61.25s span ~2x.
        r1 = _make_passed_result("wh_nav_bas_001", duration_s=50.0)
        r2 = _make_failed_result("wh_nav_bas_002", duration_s=60.0)
        xml_str = generate_junit_xml([r1, r2], suite_wall_time_s=61.25)
        root = _parse_xml(xml_str)
        suite = root.find("testsuite")
        assert suite is not None
        assert float(suite.get("time", "0")) == pytest.approx(61.25, abs=0.01)
        # Per-testcase times stay per-scenario.
        times = sorted(float(tc.get("time", "0")) for tc in suite.iter("testcase"))
        assert times == [
            pytest.approx(50.0, abs=0.01),
            pytest.approx(60.0, abs=0.01),
        ]


class TestFileWrite:
    """Test write_junit_report and generate_junit_xml output_path."""

    def test_generate_writes_file(self, tmp_path: Path) -> None:
        results = [_make_passed_result(), _make_failed_result()]
        out = tmp_path / "report.xml"
        xml_str = generate_junit_xml(results, output_path=out)
        assert out.exists()
        # File content should match returned string
        assert out.read_text(encoding="utf-8") == xml_str

    def test_generate_file_is_valid_xml(self, tmp_path: Path) -> None:
        out = tmp_path / "report.xml"
        generate_junit_xml([_make_error_result()], output_path=out)
        # Must not raise
        ET.parse(out)

    def test_write_junit_report_creates_dir(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "nested" / "reports"
        path = write_junit_report([_make_passed_result()], output_dir=out_dir)
        assert path.exists()
        assert path.name == "simsentry_results.xml"
        # Validate
        ET.parse(path)

    def test_write_junit_report_custom_filename(self, tmp_path: Path) -> None:
        path = write_junit_report(
            [_make_passed_result()],
            output_dir=tmp_path,
            filename="custom.xml",
        )
        assert path.name == "custom.xml"
        assert path.exists()

    def test_write_junit_report_forwards_suite_wall_time(self, tmp_path: Path) -> None:
        path = write_junit_report(
            [_make_passed_result(duration_s=50.0)],
            output_dir=tmp_path,
            suite_wall_time_s=12.5,
        )
        suite = ET.parse(path).getroot().find("testsuite")
        assert suite is not None
        assert float(suite.get("time", "0")) == pytest.approx(12.5, abs=0.01)


class TestSuiteName:
    """The suite_name parameter should appear in the XML."""

    def test_custom_suite_name(self) -> None:
        xml_str = generate_junit_xml([_make_passed_result()], suite_name="MyCustomSuite")
        root = _parse_xml(xml_str)
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("name") == "MyCustomSuite"


class TestEngineAttribute:
    """``ScenarioResult.engine`` appears as ``<testcase engine="...">``.

    CI dashboards use it to split verdicts by simulator.
    """

    def test_gazebo_default(self) -> None:
        result = _make_passed_result()
        # Default ``ScenarioResult.engine`` is "gazebo".
        assert result.engine == "gazebo"
        root = _parse_xml(generate_junit_xml([result]))
        tc = root.find(".//testcase")
        assert tc is not None
        assert tc.get("engine") == "gazebo"

    def test_isaac_round_trip(self) -> None:
        result = _make_passed_result()
        result.engine = "isaac"
        root = _parse_xml(generate_junit_xml([result]))
        tc = root.find(".//testcase")
        assert tc is not None
        assert tc.get("engine") == "isaac"

    def test_engine_attribute_on_every_status(self) -> None:
        """Failed, error, and timeout cases have the engine attribute too."""
        passed = _make_passed_result(seed_id="wh_nav_bas_001")
        failed = _make_failed_result(seed_id="wh_nav_adv_002")
        errored = _make_error_result(seed_id="wh_nav_adv_003")
        timed_out = _make_timeout_result(seed_id="wh_nav_adv_004")
        for r in (passed, failed, errored, timed_out):
            r.engine = "isaac"

        root = _parse_xml(generate_junit_xml([passed, failed, errored, timed_out]))
        cases = root.findall(".//testcase")
        assert len(cases) == 4
        for tc in cases:
            assert tc.get("engine") == "isaac"


class TestReplayCommand:
    """``replays_dir`` adds a one-command replay hint to the body.

    It also adds a ``<system-out>`` element to every non-passing testcase.
    The measured-vs-limit gate messages stay in the body.
    """

    _REPLAYS = Path("output/replays")

    def test_failure_body_contains_replay_command(self) -> None:
        root = _parse_xml(
            generate_junit_xml(
                [_make_failed_result(seed_id="wh_nav_adv_003")],
                replays_dir=self._REPLAYS,
            )
        )
        failure = root.find(".//failure")
        assert failure is not None
        assert "simsentry replay --bundle output/replays/wh_nav_adv_003" in (failure.text or "")

    def test_failure_body_preserves_measured_values(self) -> None:
        # The per-gate measured-vs-limit message must still be in the body.
        root = _parse_xml(generate_junit_xml([_make_failed_result()], replays_dir=self._REPLAYS))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        assert "0.180 m" in body
        assert "min clearance 0.180 m, below the required 0.25 m" in body

    def test_failed_gates_still_precede_replay_hint(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_failed_result()], replays_dir=self._REPLAYS))
        body = (root.find(".//failure").text) or ""
        assert body.index("FAILED GATES:") < body.index("simsentry replay")

    def test_system_out_present_on_failure(self) -> None:
        root = _parse_xml(
            generate_junit_xml(
                [_make_failed_result(seed_id="wh_nav_adv_003")],
                replays_dir=self._REPLAYS,
            )
        )
        tc = root.find(".//testcase")
        assert tc is not None
        system_out = tc.find("system-out")
        assert system_out is not None
        assert "simsentry replay --bundle output/replays/wh_nav_adv_003" in (system_out.text or "")

    def test_timeout_body_contains_replay_command(self) -> None:
        root = _parse_xml(
            generate_junit_xml(
                [_make_timeout_result(seed_id="wh_nav_adv_004")],
                replays_dir=self._REPLAYS,
            )
        )
        body = (root.find(".//failure").text) or ""
        assert "simsentry replay --bundle output/replays/wh_nav_adv_004" in body

    def test_error_body_contains_replay_command(self) -> None:
        root = _parse_xml(
            generate_junit_xml(
                [_make_error_result(seed_id="wh_nav_adv_002")],
                replays_dir=self._REPLAYS,
            )
        )
        error = root.find(".//error")
        assert error is not None
        assert "simsentry replay --bundle output/replays/wh_nav_adv_002" in (error.text or "")
        system_out = root.find(".//testcase").find("system-out")
        assert system_out is not None
        assert "wh_nav_adv_002" in (system_out.text or "")

    def test_no_replay_hint_without_replays_dir(self) -> None:
        # Programmatic render with no bundle dir: no replay line, no system-out.
        root = _parse_xml(
            generate_junit_xml(
                [
                    _make_failed_result(),
                    _make_error_result(),
                    _make_timeout_result(),
                ]
            )
        )
        assert root.findall(".//system-out") == []
        for el in root.iter():
            if el.tag in ("failure", "error"):
                assert "simsentry replay" not in (el.text or "")

    def test_passing_testcase_has_no_system_out(self) -> None:
        root = _parse_xml(generate_junit_xml([_make_passed_result()], replays_dir=self._REPLAYS))
        tc = root.find(".//testcase")
        assert tc is not None
        assert tc.find("system-out") is None

    def test_write_junit_report_forwards_replays_dir(self, tmp_path: Path) -> None:
        out = write_junit_report(
            [_make_failed_result(seed_id="wh_nav_adv_003")],
            output_dir=tmp_path,
            replays_dir=Path("output/replays"),
        )
        assert "simsentry replay --bundle output/replays/wh_nav_adv_003" in out.read_text(
            encoding="utf-8"
        )

    def test_timeout_no_gates_replay_block_placement(self) -> None:
        """A worst-of-N aggregate where every rep timed out has no gate
        evaluation, so the replay block appears exactly once, after the
        'Scenario timed out' header and the error line."""
        from simsentry.reports.junit import _format_failure_body

        result = ScenarioResult(
            seed_id="wh_nav_adv_006",
            status="timeout",
            duration_s=360.0,
            error_message="all reps exhausted the nav budget",
            gate_evaluation=None,
        )
        body = _format_failure_body(result, replays_dir=self._REPLAYS)
        lines = body.splitlines()
        assert lines[0] == "Scenario timed out"
        assert lines[1] == "all reps exhausted the nav budget"
        assert lines[2] == ""
        # The replay block appears exactly once, after the timeout header.
        assert body.count("Replay this scenario:") == 1
        assert body.count("simsentry replay --bundle") == 1
        assert body.index("Scenario timed out") < body.index("Replay this scenario:")


class TestSpeedZoneGateRendering:
    """The speed-zone gate renders by name through the generic verdict path."""

    _MESSAGE = (
        "FAIL: 1 over-limit event (max allowed: 0): 0.620 m/s, over the 0.15 m/s limit in zone 0 "
        "(pedestrian_crossing) at t=27.3 s; zone 0 (pedestrian_crossing) peak 0.620 m/s, over the 0.15 m/s limit [stream]"
    )

    def _result(self) -> ScenarioResult:
        return ScenarioResult(
            seed_id="wh_nav_bas_012",
            status="failed",
            goal_reached=True,
            duration_s=80.0,
            nav_status="succeeded",
            gate_evaluation=GateResults(
                verdicts=[
                    GateVerdict(
                        gate_name="speed_zone_violation",
                        status=GateStatus.FAILED,
                        expected="max: 0 (zone 0 pedestrian_crossing 0.15 m/s (site policy; seed 0.30))",
                        actual="1 event",
                        message=self._MESSAGE,
                    ),
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.PASSED,
                        expected="true",
                        actual="true",
                        message="PASS: goal_reached=True",
                    ),
                ],
                all_passed=False,
                evaluated=2,
                passed=1,
                failed=1,
                skipped=0,
                summary="1/2 gates passed",
            ),
        )

    def test_failed_zone_verdict_listed_by_name(self) -> None:
        root = _parse_xml(generate_junit_xml([self._result()]))
        failure = root.find(".//failure")
        assert failure is not None
        body = failure.text or ""
        failed_block = body.split("FAILED GATES:")[1].split("PASSED GATES:")[0]
        assert f"  speed_zone_violation: {self._MESSAGE}" in failed_block
        assert failure.get("message") == "Failed gates: speed_zone_violation"


class TestOutOfEnvelope:
    """A robot too wide for the seed is its own error type, not a setup failure."""

    def test_error_type_names_the_robot(self) -> None:
        result = ScenarioResult(
            seed_id="wh_nav_bas_004",
            status="error",
            error_message=(
                "robot_out_of_envelope: no start-to-goal route at this robot's "
                "1.08 m planning radius. The layout admits up to 0.85 m, a robot "
                "whose outline fits in a 1.62 m circle"
            ),
            error_kind="robot_out_of_envelope",
        )

        root = _parse_xml(generate_junit_xml([result]))

        error = root.find(".//error")
        assert error is not None
        assert error.get("type") == "RobotOutOfEnvelope"
        assert (error.get("message") or "").startswith("robot_out_of_envelope:")
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.get("errors") == "1"
        assert suite.get("failures") == "0"


def _localizer_silent_result(status: str = "passed") -> ScenarioResult:
    """A run whose localizer published no map to odom transform for 2.2 s."""
    return ScenarioResult(
        seed_id="wh_nav_bas_004",
        status=status,
        goal_reached=status == "passed",
        duration_s=98.3,
        nav_status="succeeded",
        stack_silences=StackSilenceRead(
            map_odom=MapOdomSilence(
                start_s=72.0,
                unstamped_from_s=72.0,
                end_s=74.2,
                scans=21,
                other_tf_of_peak=0.83,
                dispatch_s=60.0,
            )
        ),
    )


class TestLocalizerSilence:
    """A pass that stands after a localizer silence carries a line naming the silence."""

    def test_a_passing_scenario_carries_the_line_in_system_out(self) -> None:
        testcase = _parse_xml(generate_junit_xml([_localizer_silent_result()])).find(".//testcase")
        assert (testcase.find("system-out").text or "") == (
            "Localizer silent: The map to odom transform was not stamped for 2.20 s of sim time "
            "from t=72.00 s (+12.0 s from goal dispatch), while 21 scans were stamped in that time "
            "and the other /tf messages stamped in that time were at 83% of their rate in the run's "
            "busiest second. "
            "The gates use ground-truth positions from the simulator, so the run still passes."
        )

    def test_a_failed_scenario_carries_no_such_line(self) -> None:
        xml_str = generate_junit_xml([_localizer_silent_result(status="failed")])
        assert "Localizer silent" not in xml_str


class TestRepeatedStart:
    """A run whose engine was started a second time carries a line naming it."""

    _TEXT = "Isaac Sim did not load its world within 300 s of its first start, so it was restarted."

    def test_a_passing_scenario_carries_the_line_in_system_out(self) -> None:
        result = _make_passed_result()
        result.restart_reason = self._TEXT

        testcase = _parse_xml(generate_junit_xml([result])).find(".//testcase")

        assert (testcase.find("system-out").text or "") == f"Restarted: {self._TEXT}"

    def test_a_first_start_that_ran_carries_no_such_line(self) -> None:
        assert "Restarted" not in generate_junit_xml([_make_passed_result()])
