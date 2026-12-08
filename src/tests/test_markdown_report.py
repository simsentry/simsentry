# SPDX-License-Identifier: MIT
"""Tests for the markdown run summary reporter.

Covers the PR-facing layout: headline, metadata line, failed-gate table,
error and timeout section, skipped-gate notes, and collapsed passes. Also
covers deterministic output and byte-identical regeneration from replay
bundles, through ``emit_reports`` and the ``report`` CLI.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from simsentry.aggregation import aggregate_worst_of_n
from simsentry.cli import main
from simsentry.eval.actors import ActorRelease
from simsentry.eval.gates import (
    GOAL_NOT_CROSS_CHECKED,
    GateResults,
    GateStatus,
    GateVerdict,
    evaluate_gates,
    gate_results_from_verdicts,
    withhold_goal_verdict,
)
from simsentry.eval.metrics import ActorContact, MetricsSnapshot
from simsentry.eval.localization import BeliefError
from simsentry.eval.nav2_log import Nav2DriveRecord, Nav2LogLine
from simsentry.eval.stack_silence import MapOdomSilence, StackSilenceRead
from simsentry.cpu_wait import ShortRun, SuiteCpuWait
from simsentry.isolation import CpuBudget, CpuSizing
from simsentry.reports.generate import MARKDOWN, emit_reports
from simsentry.reports.markdown import (
    error_detail,
    format_wall_time,
    generate_markdown_summary,
    write_markdown_summary,
)
from simsentry.reports.replay import (
    load_suite_cpu_sizing,
    load_suite_cpu_wait,
    write_suite_run_sidecar,
)
from simsentry.adapters.nav2 import CostmapFilterKind, LocalizationWait
from simsentry.costmap_filters import ZoneFilterRecord
from simsentry.scenarios.loader import ActorTrigger
from simsentry.adapters.drive_preflight import DriveProbeRecord, StartOffset
from simsentry.runner import ErrorKind, ScenarioResult
from simsentry.scenarios.loader import GateConfig

_STAMP = "2026-04-18T09:00:00+00:00"


def _passed_verdict() -> GateVerdict:
    return GateVerdict(
        gate_name="goal_reached",
        status=GateStatus.PASSED,
        expected="true",
        actual="true",
        message="PASS: goal_reached=True",
    )


def _make_passed_result(
    seed_id: str = "wh_nav_bas_001",
    duration_s: float = 62.13,
    engine: str = "gazebo",
    robot_model: str | None = "turtlebot3_waffle",
    extra_verdicts: list[GateVerdict] | None = None,
) -> ScenarioResult:
    verdicts = [_passed_verdict(), *(extra_verdicts or [])]
    skipped = sum(1 for v in verdicts if v.status == GateStatus.SKIPPED)
    passed = len(verdicts) - skipped
    return ScenarioResult(
        seed_id=seed_id,
        status="passed",
        goal_reached=True,
        duration_s=duration_s,
        nav_status="succeeded",
        gate_evaluation=GateResults(
            verdicts=verdicts,
            all_passed=True,
            evaluated=passed,
            passed=passed,
            failed=0,
            skipped=skipped,
            summary=f"All {passed} gate(s) passed",
        ),
        metrics=MetricsSnapshot(
            collision_count=0, forbidden_zone_entries=0, sample_count=100, duration_s=60.0
        ),
        suite_started_at=_STAMP,
        engine=engine,  # type: ignore[arg-type]
        robot_model=robot_model,
    )


def _make_failed_result(
    seed_id: str = "wh_nav_bas_003",
    duration_s: float = 84.21,
    engine: str = "gazebo",
) -> ScenarioResult:
    return ScenarioResult(
        seed_id=seed_id,
        status="failed",
        goal_reached=True,
        duration_s=duration_s,
        nav_status="succeeded",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="max_speed_mps",
                    status=GateStatus.FAILED,
                    expected="max: 0.25 m/s",
                    actual="0.31 m/s",
                    message="FAIL: max speed 0.31 m/s, over the 0.25 m/s limit",
                ),
                _passed_verdict(),
            ],
            all_passed=False,
            evaluated=2,
            passed=1,
            failed=1,
            skipped=0,
            summary="1/2 gates passed",
        ),
        suite_started_at=_STAMP,
        engine=engine,  # type: ignore[arg-type]
        robot_model="turtlebot3_waffle",
    )


def _make_error_result(
    seed_id: str = "wh_nav_bas_007",
    status: str = "error",
    error_message: str | None = "nav_goal_handshake_lost: goal accepted but no result",
    error_kind: ErrorKind | None = None,
) -> ScenarioResult:
    if status == "error" and error_kind is None:
        error_kind = "infrastructure"
    return ScenarioResult(
        seed_id=seed_id,
        status=status,  # type: ignore[arg-type]
        duration_s=45.02,
        error_message=error_message,
        error_kind=error_kind,
        suite_started_at=_STAMP,
        robot_model="turtlebot3_waffle",
    )


def _skipped_collisions_verdict() -> GateVerdict:
    return GateVerdict(
        gate_name="collisions",
        status=GateStatus.SKIPPED,
        message="SKIP: contact sensor unavailable, collision gate inconclusive",
    )


class TestFormatWallTime:
    """Whole seconds under a minute, minutes and seconds from there."""

    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (0.0, "0s"),
            (45.4, "45s"),
            (59.4, "59s"),
            (59.6, "1m 0s"),
            (192.9, "3m 13s"),
            (3665.9, "61m 6s"),
        ],
    )
    def test_format(self, seconds: float, expected: str) -> None:
        assert format_wall_time(seconds) == expected


class TestHeadlineAndMetadata:
    def test_all_green_headline_and_substance_line(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result("wh_nav_bas_001"), _make_passed_result("wh_nav_bas_002")]
        )
        assert "## SimSentry: all 2 scenarios passed" in doc
        assert "2 gate checks passed | 0 collisions | 0 zone entries" in doc

    def test_one_scenario_all_green_headline_has_no_all(self) -> None:
        doc = generate_markdown_summary([_make_passed_result("wh_nav_bas_001")])
        assert "## SimSentry: 1 scenario passed" in doc.splitlines()

    def test_mixed_headline_counts_failure_kinds(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_passed_result("wh_nav_bas_001"),
                _make_failed_result("wh_nav_bas_003"),
                _make_error_result("wh_nav_bas_007", status="error"),
                _make_error_result("wh_nav_bas_008", status="timeout", error_message=None),
            ]
        )
        assert "## SimSentry: 1 of 4 scenarios passed (1 failed, 1 error, 1 timeout)" in doc

    def test_headline_counts_a_scenario_with_two_failed_gates_once(self) -> None:
        failed = _make_failed_result("wh_nav_bas_003")
        assert failed.gate_evaluation is not None
        collision = GateVerdict(
            gate_name="collisions",
            status=GateStatus.FAILED,
            expected="max: 0",
            actual="2",
            message="FAIL: 2 collisions > limit 0",
        )
        failed.gate_evaluation.verdicts.append(collision)
        doc = generate_markdown_summary([_make_passed_result("wh_nav_bas_001"), failed])
        assert "## SimSentry: 1 of 2 scenarios passed (1 failed)" in doc
        assert "| wh_nav_bas_003 | max_speed_mps |" in doc
        assert "|  | collisions |" in doc

    def test_metadata_line_carries_robot_engine_suites_and_wall_time(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result()],
            suite_wall_time_s=412.61,
            suites=["starter", "limits"],
        )
        assert "turtlebot3_waffle | gazebo | starter+limits | 6m 53s wall time" in doc

    def test_mixed_engines_join_in_metadata_line(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_passed_result("wh_nav_bas_001", engine="gazebo"),
                _make_failed_result("wh_nav_bas_003", engine="isaac"),
            ]
        )
        assert "gazebo+isaac" in doc

    def test_omitted_suites_and_wall_time_leave_no_trace(self) -> None:
        doc = generate_markdown_summary([_make_passed_result()])
        assert "wall time" not in doc
        assert "starter" not in doc
        assert "Workers:" not in doc

    def test_a_lowered_suite_names_both_counts_and_the_budget(self) -> None:
        budget = CpuBudget(
            cpus=3.08,
            limit="measured by a 2 s busy loop on each CPU",
            measured_cpus=3.08,
        )
        doc = generate_markdown_summary(
            [_make_passed_result()], cpu_sizing=CpuSizing(requested=4, actual=1, budget=budget)
        )
        assert (
            "Workers: 1 instead of the requested 4, because the run has 3.08 usable CPUs (measured "
            "by a 2 s busy loop on each CPU) and each worker needs 2. The CPU probe measured 3.08 CPUs."
        ) in doc

    def test_a_suite_that_fits_names_its_workers_and_the_reading(self) -> None:
        budget = CpuBudget(cpus=8, limit="its CPU affinity", measured_cpus=7.94)
        doc = generate_markdown_summary(
            [_make_passed_result()], cpu_sizing=CpuSizing(requested=4, actual=4, budget=budget)
        )
        assert (
            "Workers: 4, on 8 usable CPUs (its CPU affinity). The CPU probe measured 7.94 CPUs."
            in doc
        )

    @staticmethod
    def _lowered_twice() -> SuiteCpuWait:
        return SuiteCpuWait(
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

    def test_retried_runs_are_named_on_the_workers_line_and_each_lowered_count_below_it(
        self,
    ) -> None:
        budget = CpuBudget(cpus=8, limit="its CPU affinity", measured_cpus=7.94)
        doc = generate_markdown_summary(
            [_make_passed_result()],
            cpu_sizing=CpuSizing(requested=4, actual=4, budget=budget),
            cpu_wait=self._lowered_twice(),
        )

        assert (
            "Workers: 4, on 8 usable CPUs (its CPU affinity). The CPU probe measured 7.94 CPUs. 3 runs "
            "were CPU-starved while other runs were running and were retried. The suite ended with "
            "2 workers.\n\n- wh_nav_bas_002 was CPU-starved while 3 other runs were running (12 of "
            "60 seconds in which a lower-priority thread waited 0.5 s or more for a CPU). It is "
            "retried, and the suite continues with 3 workers.\n- wh_nav_bas_002 was CPU-starved "
            "while 2 other runs were running (9 of 60 seconds in which a lower-priority thread "
            "waited 0.5 s or more for a CPU). It is retried, and the suite continues with 2 "
            "workers.\n\n"
        ) in doc

    def test_retried_runs_without_a_sizing_get_their_own_workers_line(self) -> None:
        doc = generate_markdown_summary([_make_passed_result()], cpu_wait=self._lowered_twice())

        assert (
            "Workers: 3 runs were CPU-starved while other runs were running and were retried. The "
            "suite ended with 2 workers.\n\n- wh_nav_bas_002 was CPU-starved"
        ) in doc

    def test_a_suite_run_one_at_a_time_names_each_run_run_once_more(self) -> None:
        cpu_wait = SuiteCpuWait(
            counter_live=True,
            retried_runs=[
                ShortRun(
                    seed_id="wh_nav_bas_002", waited_seconds=12, max_concurrent_runs=1, workers=1
                )
            ],
        )

        doc = generate_markdown_summary([_make_passed_result()], cpu_wait=cpu_wait)

        assert (
            "CPU waits: 1 run was CPU-starved while no other run was running and was retried after "
            "the suite's other runs.\n\n- wh_nav_bas_002 was CPU-starved while no other run of the "
            "suite was running (12 of 60 seconds in which a lower-priority thread waited 0.5 s or "
            "more for a CPU). It is retried after the suite's other runs.\n\n"
        ) in doc

    def test_a_quiet_suite_adds_nothing(self) -> None:
        budget = CpuBudget(cpus=8, limit="its CPU affinity", measured_cpus=7.94)
        sizing = CpuSizing(requested=4, actual=4, budget=budget)
        quiet = SuiteCpuWait(counter_live=True, workers_started=4, workers_ended=4)

        assert generate_markdown_summary(
            [_make_passed_result()], cpu_sizing=sizing, cpu_wait=quiet
        ) == generate_markdown_summary([_make_passed_result()], cpu_sizing=sizing)

    def test_a_host_without_the_wait_counter_is_named(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result()], cpu_wait=SuiteCpuWait(counter_live=False)
        )

        assert (
            "CPU waits: This host does not report how long a thread waits for a CPU (no working "
            "/proc/<pid>/schedstat), so the suite cannot detect CPU starvation. It runs with the "
            "requested worker count.\n"
        ) in doc

    def test_the_suite_record_keeps_what_the_suite_read_of_its_waits(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, None, 1.0, cpu_wait=self._lowered_twice())

        assert load_suite_cpu_wait(tmp_path / "replays") == self._lowered_twice()

    def test_the_suite_record_keeps_the_sizing(self, tmp_path: Path) -> None:
        budget = CpuBudget(cpus=8, limit="its CPU affinity", measured_cpus=7.94)
        write_suite_run_sidecar(
            tmp_path, None, 10.0, cpu_sizing=CpuSizing(requested=4, actual=4, budget=budget)
        )
        assert load_suite_cpu_sizing(tmp_path / "replays") == CpuSizing(
            requested=4, actual=4, budget=budget
        )

    def test_empty_results(self) -> None:
        assert "## SimSentry: no scenario results" in generate_markdown_summary([])

    def test_no_emoji(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result(), _make_failed_result(), _make_error_result()],
            replays_dir=Path("output/replays"),
            suite_wall_time_s=100.0,
            suites=["starter"],
        )
        assert all(ord(ch) < 0x2000 for ch in doc)


class TestFailedSection:
    def test_failed_table_row_and_replay_hint(self) -> None:
        doc = generate_markdown_summary(
            [_make_failed_result("wh_nav_bas_003")],
            replays_dir=Path("output/replays"),
        )
        assert "### Failed scenarios" in doc
        assert "| Scenario | Gate | Measured | Limit | Duration |" in doc
        assert "| wh_nav_bas_003 | max_speed_mps | 0.31 m/s | max: 0.25 m/s | 84.2 s |" in doc
        assert f"simsentry replay --bundle {Path('output/replays') / 'wh_nav_bas_003'}" in doc
        assert "`replay-bundles` artifact" in doc
        assert (
            "The GitLab template keeps the report directory's path in the job's artifacts." in doc
        )

    def test_second_failed_gate_row_leaves_scenario_and_duration_blank(self) -> None:
        failed = _make_failed_result("wh_nav_bas_003")
        assert failed.gate_evaluation is not None
        failed.gate_evaluation.verdicts.append(
            GateVerdict(
                gate_name="collisions",
                status=GateStatus.FAILED,
                expected="max: 0",
                actual="2",
                message="FAIL: 2 collisions (max allowed: 0)",
            )
        )
        doc = generate_markdown_summary([failed, _make_failed_result("wh_nav_bas_005")])
        assert (
            "| wh_nav_bas_003 | max_speed_mps | 0.31 m/s | max: 0.25 m/s | 84.2 s |\n"
            "|  | collisions | 2 | max: 0 |  |\n"
            "| wh_nav_bas_005 | max_speed_mps | 0.31 m/s | max: 0.25 m/s | 84.2 s |"
        ) in doc

    def test_passed_gate_never_appears_as_failed_row(self) -> None:
        doc = generate_markdown_summary([_make_failed_result()])
        assert "| wh_nav_bas_003 | goal_reached" not in doc

    def test_unverified_goal_row_carries_the_ground_truth_distance(self) -> None:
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
                            actual="false (10.8 m from goal)",
                            message=(
                                "FAIL: Nav2 reported success, ground truth 10.8 m from the goal "
                                "[ground-truth]"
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
        doc = generate_markdown_summary([result])
        assert "| wh_nav_bas_003 | goal_reached | false (10.8 m from goal) | true | 84.2 s |" in doc

    def test_no_replays_dir_omits_replay_hint(self) -> None:
        doc = generate_markdown_summary([_make_failed_result()])
        assert "simsentry replay" not in doc
        assert "`replay-bundles` artifact" not in doc

    def test_failed_without_gate_evaluation_gets_placeholder_row(self) -> None:
        result = _make_failed_result()
        result = result.model_copy(update={"gate_evaluation": None})
        doc = generate_markdown_summary([result])
        assert "| wh_nav_bas_003 | (not recorded) |" in doc


class TestErrorsSection:
    def test_error_row_carries_named_message(self) -> None:
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_007")],
            replays_dir=Path("output/replays"),
        )
        assert "### Errors and timeouts" in doc
        assert (
            "| wh_nav_bas_007 | error | nav_goal_handshake_lost: goal accepted but no result |"
            in doc
        )
        assert f"simsentry replay --bundle {Path('output/replays') / 'wh_nav_bas_007'}" in doc
        assert "`replay-bundles` artifact" in doc

    def test_a_long_first_line_is_cut_at_a_word_and_given_whole_below(self) -> None:
        words = " ".join(f"word{i:03d}" for i in range(60))
        message = f"Drive preflight failed: {words}"
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_007", error_message=message)]
        )
        row = next(line for line in doc.splitlines() if line.startswith("| wh_nav_bas_007"))
        cell = row.split(" | ")[2]
        assert cell.endswith(" ...")
        assert len(cell) <= 204
        assert message.startswith(cell.removesuffix(" ..."))
        assert "<summary>1 full error message</summary>" in doc
        assert f"wh_nav_bas_007:\n\n```\n{message}\n```" in doc

    def test_a_multiline_message_puts_its_first_line_in_the_row(self) -> None:
        message = "Engine launch failed: code 255.\nLog tail:\n  [Err] shared_ptr<T> | failed"
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_007", error_message=message)]
        )
        assert "| wh_nav_bas_007 | error | Engine launch failed: code 255. | 45.0 s |" in doc
        assert f"```\n{message}\n```" in doc

    def test_a_message_the_row_holds_whole_gets_no_block(self) -> None:
        doc = generate_markdown_summary([_make_error_result("wh_nav_bas_007")])
        assert "<details>" not in doc

    def test_a_backtick_run_in_the_message_gets_a_longer_fence(self) -> None:
        message = "Nav2 launch failed.\nLog tail:\n  ```yaml\n  x: 1"
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_007", error_message=message)]
        )
        assert f"````\n{message}\n````" in doc

    def test_the_replay_sentence_follows_the_replay_commands_and_the_block_follows_it(
        self,
    ) -> None:
        message = "Engine launch failed: code 255.\nLog tail:\n  [Err] bind failed"
        replays = Path("output/replays")
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_007", error_message=message)],
            replays_dir=replays,
        )
        commands = f"```\nsimsentry replay --bundle {replays / 'wh_nav_bas_007'}\n```"
        assert f"{commands}\n\nThe bundles are in `replays/` under the report directory." in doc
        assert doc.index("`replay-bundles` artifact") < doc.index("<details>")

    def test_with_a_failed_gate_the_block_follows_the_errors_replay_commands(self) -> None:
        message = "Engine launch failed: code 255.\nLog tail:\n  [Err] bind failed"
        replays = Path("output/replays")
        doc = generate_markdown_summary(
            [
                _make_failed_result("wh_nav_bas_003"),
                _make_error_result("wh_nav_bas_007", error_message=message),
            ],
            replays_dir=replays,
        )
        commands = f"```\nsimsentry replay --bundle {replays / 'wh_nav_bas_007'}\n```"
        assert f"{commands}\n\n<details>\n<summary>1 full error message</summary>" in doc
        assert doc.index("`replay-bundles` artifact") < doc.index("### Errors and timeouts")

    def test_timeout_without_message_uses_fallback(self) -> None:
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_bas_008", status="timeout", error_message=None)]
        )
        assert "| wh_nav_bas_008 | timeout | Scenario timed out |" in doc

    def test_timeout_names_the_bound_that_ended_the_drive(self) -> None:
        result = _make_error_result("wh_nav_bas_008", status="timeout", error_message=None)
        result = result.model_copy(update={"nav_timeout_reason": "sim_budget_spent"})
        doc = generate_markdown_summary([result])
        assert (
            "| wh_nav_bas_008 | timeout | Scenario timed out: the navigation budget ran out "
            "in sim time |" in doc
        )

    def test_engine_exit_keeps_its_log_line_intact(self) -> None:
        message = (
            "engine_exited: gzserver exited with signal SIGABRT 21 s after goal dispatch. "
            "Last line of gzserver.log: boost::shared_ptr<T>::operator->() | failed."
        )
        doc = generate_markdown_summary(
            [_make_error_result("wh_nav_adv_008", error_message=message)]
        )
        assert (
            "| wh_nav_adv_008 | error | engine_exited: gzserver exited with signal SIGABRT 21 s "
            "after goal dispatch. Last line of gzserver.log: "
            "boost::shared_ptr\\<T>::operator->() \\| failed. |" in doc
        )

    def test_failed_gates_riding_on_error_surface(self) -> None:
        errored = _make_error_result("wh_nav_bas_009")
        errored = errored.model_copy(
            update={"gate_evaluation": _make_failed_result().gate_evaluation}
        )
        doc = generate_markdown_summary([errored])
        assert (
            "wh_nav_bas_009 also failed gates: "
            "max_speed_mps (measured 0.31 m/s, limit max: 0.25 m/s)" in doc
        )

    def test_artifact_pointer_appears_once_with_failures_and_errors(self) -> None:
        doc = generate_markdown_summary(
            [_make_failed_result(), _make_error_result()],
            replays_dir=Path("output/replays"),
        )
        assert doc.count("`replay-bundles` artifact") == 1

    @pytest.mark.parametrize(
        ("engines", "gazebo", "isaac"),
        [(["gazebo"], True, False), (["isaac"], False, True), (["gazebo", "isaac"], True, True)],
    )
    def test_artifact_pointer_names_what_replays_each_engine(
        self, engines: list[str], gazebo: bool, isaac: bool
    ) -> None:
        results = [
            _make_error_result(f"wh_nav_bas_00{i}").model_copy(update={"engine": engine})
            for i, engine in enumerate(engines)
        ]
        doc = generate_markdown_summary(results, replays_dir=Path("output/replays"))
        assert (
            "SimSentry Docker image, or on a host with simsentry, ROS 2 Humble" in doc
        ) is gazebo
        assert (
            "One whose seed has dynamic actors also needs simsentry-pro and a valid license" in doc
        ) is gazebo
        assert ("Isaac Sim host with simsentry-pro and a valid license" in doc) is isaac


class TestErrorDetail:
    """The text an error or timeout is summarized by, shared with the terminal."""

    @pytest.mark.parametrize(
        ("status", "error_message", "reason", "expected"),
        [
            ("error", "Engine launch failed: code 255.\nLog tail:", None, None),
            ("timeout", "Wall-clock budget exhausted before Nav2 launch", None, None),
            (
                "timeout",
                None,
                "sim_budget_spent",
                "Scenario timed out: the navigation budget ran out in sim time",
            ),
            ("timeout", None, None, "Scenario timed out"),
            ("error", None, None, "Unknown error"),
        ],
    )
    def test_message_first_else_the_timeout_reason(
        self,
        status: str,
        error_message: str | None,
        reason: str | None,
        expected: str | None,
    ) -> None:
        result = _make_error_result(status=status, error_message=error_message)
        result = result.model_copy(update={"nav_timeout_reason": reason})

        assert error_detail(result) == (expected if expected is not None else error_message)


_INCONCLUSIVE_MESSAGE = (
    "gates_inconclusive: collisions (contact sensor unavailable, collision gate "
    "inconclusive). The robot's behavior on these gates was not measured."
)


class TestInconclusiveScenarios:
    def test_headline_counts_inconclusive_apart_from_errors(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_passed_result(),
                _make_error_result(
                    "wh_nav_bas_004",
                    error_message=_INCONCLUSIVE_MESSAGE,
                    error_kind="gates_inconclusive",
                ),
                _make_error_result(),
            ]
        )
        assert doc.startswith(
            "## SimSentry: 1 of 3 scenarios passed (1 inconclusive scenario, 1 error)"
        )

    def test_a_server_timeout_error_is_an_error_row_with_a_skipped_goal_note(self) -> None:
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
        result = _make_error_result(
            "wh_nav_bas_004",
            error_message=(
                "nav2_server_timeout: Nav2 ended the navigation 52 s after goal dispatch because "
                "a server did not acknowledge a request within the behavior tree's window, so "
                "the run has no goal verdict."
            ),
        ).model_copy(update={"nav_status": "aborted", "gate_evaluation": gate_eval})

        doc = generate_markdown_summary([result])

        headline = doc.splitlines()[0]
        assert headline.endswith("(1 error)")
        assert "inconclusive" not in headline
        assert "| wh_nav_bas_004 | error | nav2_server_timeout: Nav2 ended the navigation" in doc
        assert (
            "goal_reached has no verdict in 1 scenario (wh_nav_bas_004): Nav2 ended the navigation when a "
            "server missed its acknowledgment window, so the goal has no verdict (Nav2 aborted "
            "the goal, and the robot ended 5.3 m from it [nav2])"
        ) in doc
        assert "also failed gates" not in doc

    def test_a_heartbeat_loss_error_is_an_error_row_with_a_skipped_goal_note(self) -> None:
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
        result = _make_error_result(
            "wh_nav_bas_012",
            error_message=(
                "nav2_heartbeat_lost: Nav2's lifecycle manager received no heartbeat from "
                "map_server for 4000 ms and shut down every node it manages, so the run has no "
                "navigation verdict."
            ),
        ).model_copy(update={"nav_status": "nav2_heartbeat_lost", "gate_evaluation": gate_eval})

        doc = generate_markdown_summary([result])

        assert doc.splitlines()[0].endswith("(1 error)")
        assert "| wh_nav_bas_012 | error | nav2_heartbeat_lost: Nav2's lifecycle manager" in doc
        assert (
            "goal_reached has no verdict in 1 scenario (wh_nav_bas_012): Nav2's lifecycle manager shut its "
            "nodes down after it missed a heartbeat, so the goal has no verdict"
        ) in doc

    def test_errors_table_labels_the_inconclusive_row(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_error_result(
                    "wh_nav_bas_004",
                    error_message=_INCONCLUSIVE_MESSAGE,
                    error_kind="gates_inconclusive",
                )
            ]
        )
        assert "| wh_nav_bas_004 | inconclusive | gates_inconclusive: collisions" in doc


class TestDriveLimitNotes:
    _CONFLICT = "the robot did not turn in place at 0.10 rad/s and turned at 0.15 rad/s"

    def _record(self, conflict: str | None) -> DriveProbeRecord:
        return DriveProbeRecord(
            baseline_window_s=(10.0, 12.0),
            idle_drift_mps=0.0,
            idle_yaw_drift_radps=0.0,
            forward_command_mps=0.1,
            yaw_floor_radps=0.15,
            yaw_probe_complete=True,
            turn_step_conflict=conflict,
        )

    def test_timeout_with_a_conflict_gets_a_note(self) -> None:
        result = _make_error_result("wh_nav_adv_019", status="timeout").model_copy(
            update={"drive_probe": self._record(self._CONFLICT)}
        )
        doc = generate_markdown_summary([result])
        assert (
            f"wh_nav_adv_019 timed out, and a measured drive limit can explain it: {self._CONFLICT}"
            in doc
        )

    def test_failure_on_another_gate_gets_no_note(self) -> None:
        result = _make_failed_result().model_copy(
            update={"drive_probe": self._record(self._CONFLICT)}
        )
        assert "measured drive limit" not in generate_markdown_summary([result])

    def test_no_conflict_gets_no_note(self) -> None:
        result = _make_error_result("wh_nav_adv_019", status="timeout").model_copy(
            update={"drive_probe": self._record(None)}
        )
        assert "measured drive limit" not in generate_markdown_summary([result])


class TestIdleDriftNotes:
    _TEXT = (
        "the robot moved at 0.027 m/s and turned at 0.021 rad/s with nothing commanded "
        "(sim time 7.7 to 9.7 s). When measurement began it was 1.46 m and 1.85 rad from "
        "the seed start. The run's gate readings can include that motion; check the asset's "
        "wheel and caster contact with the floor"
    )

    def _record(self, idle_drift_mps: float) -> DriveProbeRecord:
        return DriveProbeRecord(
            baseline_window_s=(7.7, 9.717),
            idle_drift_mps=idle_drift_mps,
            idle_yaw_drift_radps=-0.0205,
            forward_command_mps=0.1,
            start_offset=StartOffset(distance_m=1.4631, heading_rad=1.849, stamp_s=73.25),
        )

    def test_failed_scenario_gets_a_note(self) -> None:
        result = _make_failed_result().model_copy(
            update={
                "drive_probe": self._record(0.0269),
                "metrics": MetricsSnapshot(sample_count=100, duration_s=60.0),
            }
        )
        assert f"{result.seed_id}: {self._TEXT}" in generate_markdown_summary([result])

    def test_passed_scenario_gets_a_note(self) -> None:
        result = _make_passed_result().model_copy(update={"drive_probe": self._record(0.0269)})
        assert f"{result.seed_id}: {self._TEXT}" in generate_markdown_summary([result])

    def test_error_before_measurement_note_does_not_mention_gate_readings(self) -> None:
        record = self._record(0.0269).model_copy(update={"start_offset": None})
        result = _make_error_result(
            error_message="Drive preflight failed: the wheel joints did not turn"
        ).model_copy(update={"drive_probe": record})
        summary = generate_markdown_summary([result])
        assert (
            f"{result.seed_id}: the robot moved at 0.027 m/s and turned at 0.021 rad/s with "
            "nothing commanded (sim time 7.7 to 9.7 s); check the asset's wheel and caster "
            "contact with the floor"
        ) in summary
        assert "gate readings" not in summary

    def test_drift_below_the_warning_gets_no_note(self) -> None:
        result = _make_failed_result().model_copy(update={"drive_probe": self._record(0.0004)})
        assert "with nothing commanded" not in generate_markdown_summary([result])


class TestUnverifiedGoalNotes:
    _NOTE = (
        "1 goal_reached pass on Nav2's report alone (wh_nav_bas_001): the run recorded no end "
        "position to check it against"
    )

    @pytest.mark.parametrize(
        "reason",
        [
            "no world-frame track was recorded",
            "the world-frame track ended 47 s before the run did",
        ],
    )
    def test_goal_pass_on_nav2_alone_is_noted(self, reason: str) -> None:
        result = _make_passed_result()
        result.gate_evaluation.verdicts[
            0
        ].message = f"PASS: Nav2 reported success; {reason}, {GOAL_NOT_CROSS_CHECKED} [nav2]"
        assert self._NOTE in generate_markdown_summary([result])

    def test_cross_checked_pass_renders_no_note(self) -> None:
        assert "Nav2's report alone" not in generate_markdown_summary([_make_passed_result()])


class TestLocalizationNotes:
    """A goal sent before AMCL answered is named in the summary."""

    def test_an_unconfirmed_wait_is_named(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_001")
        result.nav_duration_s = 62.4
        result.localization_wait = LocalizationWait(confirmed=False, timeout_s=30.0)

        doc = generate_markdown_summary([result])

        assert (
            "wh_nav_bas_001: AMCL published no pose within 30s, so the goal was sent "
            "without a confirmed localization"
        ) in doc

    def test_a_confirmed_wait_renders_no_note(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_001")
        result.nav_duration_s = 62.4
        result.localization_wait = LocalizationWait(confirmed=True, timeout_s=30.0)

        assert "AMCL published no pose" not in generate_markdown_summary([result])

    def test_a_run_without_a_wait_renders_no_note(self) -> None:
        assert "AMCL published no pose" not in generate_markdown_summary(
            [_make_passed_result(seed_id="wh_nav_bas_001")]
        )

    def test_a_setup_timeout_that_sent_no_goal_renders_no_note(self) -> None:
        """The setup budget ran out after the wait, so no goal was sent without a pose."""
        result = _make_error_result(
            "wh_nav_bas_001",
            status="timeout",
            error_message="Wall-clock budget exhausted before navigation goal",
            error_kind="setup_timeout",
        )
        result.localization_wait = LocalizationWait(confirmed=False, timeout_s=4.0)

        assert "AMCL published no pose" not in generate_markdown_summary([result])

    def test_a_run_that_ended_before_the_goal_was_sent_renders_no_note(self) -> None:
        """An actor driver that exits before the drive leaves a nav status and no goal."""
        result = _make_error_result(
            "wh_nav_adv_002",
            error_message="actor_driver_exited: the actor driver exited with code 1",
        )
        result.nav_status = "actor_driver_exited"
        result.localization_wait = LocalizationWait(confirmed=False, timeout_s=30.0)

        assert "AMCL published no pose" not in generate_markdown_summary([result])


class TestUnreleasedActorNotes:
    """An actor the robot's route never released is named, and no verdict moves."""

    @staticmethod
    def _release(released: bool) -> ActorRelease:
        return ActorRelease(
            name="dynamic_actor_0",
            actor_type="forklift",
            released=released,
            trigger=ActorTrigger(x=-3.0, y=2.0, radius_m=1.5),
            closest_to_trigger_center_m=1.6312,
        )

    def test_an_unreleased_actor_is_named_with_its_area(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_008")
        result.actor_releases = [self._release(released=False)]

        doc = generate_markdown_summary([result])

        assert (
            "wh_nav_adv_008: dynamic_actor_0 (forklift) was never released: its trigger "
            "area is at (-3.00, 2.00), radius 1.50 m, and the robot came no closer than "
            "1.63 m to its center"
        ) in doc

    def test_a_released_actor_renders_no_note(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_008")
        result.actor_releases = [self._release(released=True)]

        assert "was never released" not in generate_markdown_summary([result])

    def test_a_run_without_actors_renders_no_note(self) -> None:
        assert "was never released" not in generate_markdown_summary([_make_passed_result()])

    def test_an_actor_released_outside_its_band_is_named(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_004")
        result.actor_releases = [
            self._release(released=True).model_copy(
                update={"robot_speed_mps": 0.5, "presented_speeds_mps": ((0.29, 0.32),)}
            )
        ]

        assert (
            "wh_nav_adv_004: dynamic_actor_0 (forklift) was released with the robot at 0.50 m/s, "
            "and its encounter is presented at 0.29-0.32 m/s"
        ) in generate_markdown_summary([result])

    def test_an_actor_held_at_the_lane_is_named(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_018")
        result.actor_releases = [
            self._release(released=True).model_copy(update={"entry_held_s": 1.4})
        ]

        assert (
            "wh_nav_adv_018: dynamic_actor_0 (forklift) stopped for 1.4 s before the robot's lane"
        ) in generate_markdown_summary([result])

    def test_an_actor_held_out_of_the_cleared_area_is_named_without_the_lane(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_008")
        result.actor_releases = [
            self._release(released=True).model_copy(update={"cleared_area_held_s": 1.6})
        ]

        summary = generate_markdown_summary([result])
        assert (
            "wh_nav_adv_008: dynamic_actor_0 (forklift) waited 1.6 s, because its next step "
            "would have ended inside the robot's cleared area"
        ) in summary
        assert "before the robot's lane" not in summary

    def test_a_stop_held_short_of_the_robot_s_line_is_named(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_adv_013")
        result.actor_releases = [
            self._release(released=True).model_copy(
                update={"line_shift_m": -0.3, "stop_shift_m": -0.2, "stop_clamp": "end"}
            )
        ]

        assert (
            "wh_nav_adv_013: dynamic_actor_0 (forklift) is 0.20 m along its track from its "
            "authored place, where the robot's own line met its track 0.30 m short of the "
            "route's crossing"
        ) in generate_markdown_summary([result])


class TestActorContactNotes:
    """A run a moving actor reached says where its judged part ends."""

    def test_the_contact_is_named_with_the_seed(self) -> None:
        result = _make_failed_result(seed_id="wh_nav_adv_004")
        result.metrics = MetricsSnapshot(
            actor_contact=ActorContact(
                actor="dynamic_actor_0",
                actor_type="human",
                bumper="left_wheel_link",
                stamp_s=72.3,
                collision_count=1,
            )
        )
        assert (
            "wh_nav_adv_004: dynamic_actor_0 (human) came into contact with the robot's "
            "left_wheel_link at t=72.3 s. A moving actor keeps to its path whatever the robot "
            "does, so the gates judge the run up to that contact"
        ) in generate_markdown_summary([result])

    def test_a_run_without_a_contact_renders_no_note(self) -> None:
        assert "came into contact" not in generate_markdown_summary([_make_passed_result()])


class TestLeftOutSeedFileRow:
    """A seed file the suite left out is an error row with no replay line."""

    def test_the_row_names_the_file_and_no_replay(self, tmp_path: Path) -> None:
        left_out = _make_error_result(
            "wh_nav_bas_901",
            error_message="wh_nav_bas_901.yaml did not load, so the suite did not run it. Bad.",
        )
        left_out.error_kind = "config"
        left_out.seed_file = "/suite/wh_nav_bas_901.yaml"
        doc = generate_markdown_summary([left_out], replays_dir=tmp_path / "replays")
        assert "| wh_nav_bas_901 | error | wh_nav_bas_901.yaml did not load" in doc
        assert "replay --bundle" not in doc
        assert "Self-contained bundles" not in doc


class TestUnpublishedZoneNotes:
    """A zone the nav stack was never told about is named, with the gate that judged it."""

    @staticmethod
    def _zone_verdict(status: GateStatus) -> GateVerdict:
        return GateVerdict(
            gate_name="forbidden_zone_entry",
            status=status,
            expected="max: 0",
            actual="1 entry",
            message="FAIL: 1 entry (max allowed: 0) [stream]",
        )

    @staticmethod
    def _opted_out(
        kind: CostmapFilterKind = CostmapFilterKind.KEEPOUT,
    ) -> ZoneFilterRecord:
        return ZoneFilterRecord(
            kind=kind,
            published=False,
            reason=f"navigation.{kind.value}_filter is false",
        )

    def test_an_unpublished_zone_names_the_gate_that_judged_it(self) -> None:
        result = _make_passed_result(
            seed_id="wh_nav_bas_010", extra_verdicts=[self._zone_verdict(GateStatus.PASSED)]
        )
        result.zone_filters = [self._opted_out()]

        doc = generate_markdown_summary([result])

        assert (
            "wh_nav_bas_010: the seed's forbidden zones did not reach the nav stack "
            "(navigation.keepout_filter is false), and forbidden_zone_entry was judged anyway"
        ) in doc

    def test_a_gate_the_seed_never_set_is_not_claimed_as_judged(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_010")
        result.zone_filters = [self._opted_out()]

        doc = generate_markdown_summary([result])

        assert "the seed's forbidden zones did not reach the nav stack" in doc
        assert "was judged anyway" not in doc

    def test_a_published_zone_renders_no_note(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_010")
        result.zone_filters = [ZoneFilterRecord(kind=CostmapFilterKind.KEEPOUT, published=True)]

        assert "did not reach the nav stack" not in generate_markdown_summary([result])

    def test_a_run_without_zones_renders_no_note(self) -> None:
        assert "did not reach the nav stack" not in generate_markdown_summary(
            [_make_passed_result()]
        )

    def test_an_unpublished_speed_zone_names_the_speed_gate(self) -> None:
        verdict = GateVerdict(
            gate_name="speed_zone_violation",
            status=GateStatus.PASSED,
            expected="max: 0",
            actual="0 excursions",
            message="PASS: 0 over-limit events [stream]",
        )
        result = _make_passed_result(seed_id="wh_nav_bas_012", extra_verdicts=[verdict])
        result.zone_filters = [self._opted_out(CostmapFilterKind.SPEED)]

        doc = generate_markdown_summary([result])

        assert (
            "wh_nav_bas_012: the seed's speed zones did not reach the nav stack "
            "(navigation.speed_filter is false), and speed_zone_violation was judged anyway"
        ) in doc


class TestSkippedNotes:
    def test_skipped_gate_note_names_gate_seed_and_reason(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result(extra_verdicts=[_skipped_collisions_verdict()])]
        )
        assert (
            "collisions has no verdict in 1 scenario (wh_nav_bas_001): "
            "contact sensor unavailable, collision gate inconclusive" in doc
        )

    def test_same_skip_reason_groups_across_scenarios(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_passed_result(
                    "wh_nav_bas_001", extra_verdicts=[_skipped_collisions_verdict()]
                ),
                _make_passed_result(
                    "wh_nav_bas_002", extra_verdicts=[_skipped_collisions_verdict()]
                ),
            ]
        )
        assert "collisions has no verdict in 2 scenarios (wh_nav_bas_001, wh_nav_bas_002):" in doc

    def test_unconfigured_gate_skip_renders_no_note(self) -> None:
        unconfigured = GateVerdict(
            gate_name="max_speed_mps",
            status=GateStatus.SKIPPED,
            message="SKIP: max_speed_mps not defined in seed",
        )
        doc = generate_markdown_summary(
            [_make_passed_result(extra_verdicts=[unconfigured, _skipped_collisions_verdict()])]
        )
        assert "not defined in seed" not in doc
        assert "collisions has no verdict in 1 scenario (wh_nav_bas_001):" in doc

    def test_real_gate_evaluation_of_sparse_seed_renders_no_notes(self) -> None:
        """A seed that sets one gate leaves the others unconfigured.

        evaluate_gates emits a skip verdict for each of them, and none of
        those may appear as a note.
        """
        evaluation = evaluate_gates(
            MetricsSnapshot(goal_reached=True, sample_count=100, duration_s=60.0),
            GateConfig(goal_reached=True),
        )
        result = _make_passed_result().model_copy(update={"gate_evaluation": evaluation})
        doc = generate_markdown_summary([result])
        assert "not defined in seed" not in doc
        assert "skipped" not in doc


class TestPassedDetails:
    def test_passes_collapse_into_details(self) -> None:
        doc = generate_markdown_summary(
            [_make_passed_result("wh_nav_bas_001"), _make_passed_result("wh_nav_bas_002")]
        )
        assert "<details>" in doc
        assert "<summary>2 passed scenarios</summary>" in doc
        assert "| wh_nav_bas_001 | 1 | 62.1 s |" in doc

    def test_failed_scenarios_stay_out_of_details(self) -> None:
        doc = generate_markdown_summary([_make_passed_result(), _make_failed_result()])
        details = doc.split("<details>")[1]
        assert "wh_nav_bas_003" not in details


class TestDeterminism:
    def test_input_order_does_not_change_bytes(self) -> None:
        results = [
            _make_passed_result("wh_nav_bas_001"),
            _make_failed_result("wh_nav_bas_003"),
            _make_error_result("wh_nav_bas_007"),
        ]
        kwargs = dict(
            replays_dir=Path("output/replays"), suite_wall_time_s=101.5, suites=["starter"]
        )
        forward = generate_markdown_summary(results, **kwargs)
        reversed_order = generate_markdown_summary(list(reversed(results)), **kwargs)
        assert forward == reversed_order

    def test_repeat_invocations_identical(self) -> None:
        results = [_make_passed_result(), _make_failed_result()]
        assert generate_markdown_summary(results) == generate_markdown_summary(results)


_BELIEF = BeliefError(error_m=1.5634, stamp_s=118.25, source="rosbag")


def _missed_goal_result(
    seed_id: str = "wh_nav_bas_002",
    drive: Nav2DriveRecord | None = None,
    belief: BeliefError | None = None,
) -> ScenarioResult:
    """A run whose goal_reached gate failed after Nav2 aborted the goal."""
    if drive is None:
        drive = Nav2DriveRecord(
            error_code=105,
            error_msg="Failed to make progress",
            log_lines=[
                Nav2LogLine(text="controller_server: Failed to make progress", count=3),
                Nav2LogLine(text="planner_server: plan for `goal` failed", count=1),
            ],
            lines_left_out=1,
        )
    return ScenarioResult(
        seed_id=seed_id,
        status="failed",
        duration_s=125.5,
        nav_status="aborted",
        metrics=MetricsSnapshot(
            nav_reported_status="aborted", nav2_drive=drive, end_belief_error=belief
        ),
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.FAILED,
                    expected="true",
                    actual="false (Nav2 aborted, 9.54 m from goal)",
                    message=(
                        "FAIL: Nav2 aborted the goal, and the robot ended 9.54 m from the "
                        "goal [rosbag]"
                    ),
                )
            ],
            all_passed=False,
            evaluated=1,
            passed=0,
            failed=1,
        ),
        suite_started_at=_STAMP,
        robot_model="turtlebot3_waffle",
    )


class TestNav2DriveNotes:
    """What Nav2 reported is listed for every scenario that missed its goal."""

    def test_a_missed_goal_lists_the_drive(self) -> None:
        doc = generate_markdown_summary([_missed_goal_result()])

        assert (
            "wh_nav_bas_002 missed its goal. Nav2's result: error code 105 (Failed to make "
            "progress). Nav2's log during the drive (nav2_container.log in its replay "
            "bundle):\n"
            "\n"
            "- `controller_server: Failed to make progress (3 times)`\n"
            "- `` planner_server: plan for `goal` failed ``\n"
            "- 1 more distinct line is in the log\n"
        ) in doc

    def test_the_localization_sentence_comes_before_the_log(self) -> None:
        doc = generate_markdown_summary([_missed_goal_result(belief=_BELIEF)])

        assert (
            "wh_nav_bas_002 missed its goal. Nav2's result: error code 105 (Failed to make "
            "progress). Localization at the end of the run: Nav2 believed the robot was 1.56 m "
            "from where it was [amcl_pose against rosbag]. Nav2's log during the drive "
            "(nav2_container.log in its replay bundle):\n"
        ) in doc

    def test_a_localization_reading_alone_renders_the_note(self) -> None:
        doc = generate_markdown_summary(
            [_missed_goal_result(drive=Nav2DriveRecord(), belief=_BELIEF)]
        )
        assert (
            "wh_nav_bas_002 missed its goal. Localization at the end of the run: Nav2 believed "
            "the robot was 1.56 m from where it was [amcl_pose against rosbag].\n"
        ) in doc

    def test_the_measured_cell_names_what_nav2_reported(self) -> None:
        doc = generate_markdown_summary([_missed_goal_result()])
        assert "| goal_reached | false (Nav2 aborted, 9.54 m from goal) | true |" in doc

    def test_a_drive_with_nothing_to_say_renders_no_note(self) -> None:
        doc = generate_markdown_summary([_missed_goal_result(drive=Nav2DriveRecord())])
        assert "missed its goal" not in doc

    def test_a_result_error_alone_renders_without_a_list(self) -> None:
        doc = generate_markdown_summary(
            [_missed_goal_result(drive=Nav2DriveRecord(error_code=206))]
        )
        assert "wh_nav_bas_002 missed its goal. Nav2's result: error code 206.\n" in doc
        assert "Nav2's log during the drive" not in doc

    def test_a_passed_goal_renders_no_note(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_001")
        result.metrics = MetricsSnapshot(
            nav2_drive=Nav2DriveRecord(
                log_lines=[Nav2LogLine(text="controller_server: Failed to make progress", count=1)]
            )
        )
        assert "Nav2's log during the drive" not in generate_markdown_summary([result])

    def test_a_passed_goal_renders_no_localization_sentence(self) -> None:
        result = _make_passed_result(seed_id="wh_nav_bas_001")
        result.metrics = MetricsSnapshot(end_belief_error=_BELIEF)
        assert "Localization at the end of the run" not in generate_markdown_summary([result])

    def test_a_worst_of_n_run_names_the_rep_whose_lines_follow(self) -> None:
        collided = _make_failed_result(seed_id="wh_nav_bas_002").model_copy(
            update={"metrics": MetricsSnapshot()}
        )
        aggregate = aggregate_worst_of_n(
            [collided, _missed_goal_result()], seed_id="wh_nav_bas_002", engine="gazebo"
        )
        doc = generate_markdown_summary([aggregate])
        assert (
            "Nav2's log during rep 1's drive, from rep 1's nav2_container.log "
            "(its replay bundle contains rep 0's run):\n"
        ) in doc

    def test_a_worst_of_n_run_on_the_bundles_rep_points_into_its_bundle(self) -> None:
        aggregate = aggregate_worst_of_n(
            [_make_passed_result(seed_id="wh_nav_bas_002"), _missed_goal_result()],
            seed_id="wh_nav_bas_002",
            engine="gazebo",
        )
        doc = generate_markdown_summary([aggregate])
        assert (
            "Nav2's log during rep 1's drive (nav2_container.log in its replay bundle):\n"
        ) in doc


def _summary_of_worst_of(reps: list[ScenarioResult]) -> str:
    """Return the summary of the worst-of-N aggregate of *reps*, read back from JSON."""
    aggregate = aggregate_worst_of_n(reps, seed_id=reps[0].seed_id, engine="gazebo")
    return generate_markdown_summary(
        [ScenarioResult.model_validate_json(aggregate.model_dump_json())]
    )


class TestLinesOfAnotherRep:
    """A worst-of-N summary names every rep it quotes other than the bundle's."""

    def test_each_line_from_another_rep_names_it(self, three_reps) -> None:
        doc = _summary_of_worst_of(three_reps)

        assert (
            "| wh_nav_gen_005 | collisions | 1 collision | max: 0 | 0.0 s |\n"
            "|  | min_clearance_m | 0.100 m in rep 2 (the replay bundle contains "
            "rep 1's run) | min: 0.15 m |  |\n"
            "|  | goal_reached | false (Nav2 aborted, 2.53 m from goal) in rep 2 "
            "(the replay bundle contains rep 1's run) | true |  |\n"
        ) in doc
        assert (
            "wh_nav_gen_005 missed its goal. Nav2's result in rep 2: error code 105 (Failed to "
            "make progress). Localization at the end of rep 2's run: Nav2 believed the robot "
            "was 0.21 m from where it was [amcl_pose against stream].\n"
        ) in doc
        assert "wh_nav_gen_005 in rep 2: AMCL published no pose within 30s" in doc

    def test_a_passed_line_reads_the_bundles_rep(self, three_reps) -> None:
        checked, collided, _ = three_reps
        on_report_alone = GateVerdict(
            gate_name="goal_reached",
            status=GateStatus.PASSED,
            message=f"PASS: goal_reached=True on Nav2's report alone ({GOAL_NOT_CROSS_CHECKED})",
        )
        verdicts = [
            on_report_alone if v.gate_name == "goal_reached" else v
            for v in collided.gate_evaluation.verdicts
        ]
        collided = collided.model_copy(
            update={
                "gate_evaluation": collided.gate_evaluation.model_copy(
                    update={"verdicts": verdicts}
                )
            }
        )

        doc = _summary_of_worst_of([checked, collided])

        assert "1 goal_reached pass on Nav2's report alone (wh_nav_gen_005)" in doc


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
        doc = generate_markdown_summary(
            [ScenarioResult.model_validate_json(aggregate.model_dump_json())]
        )
        assert (
            "| wh_nav_bas_931 | forbidden_zone_entry | 1 entry | max: 0 | 0.0 s |\n"
            "|  | speed_zone_violation | 1 events in rep 0 (the replay bundle "
            "contains rep 1's run) | max: 0 |  |\n"
        ) in doc


def _write_bundle(output_dir: Path, result: ScenarioResult) -> None:
    bundle = output_dir / "replays" / result.seed_id
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")


class TestRegenerationParity:
    def test_run_written_summary_matches_regenerated(self, tmp_path: Path) -> None:
        """A run's summary, written from in-memory results, must be
        byte-identical to the one ``emit_reports`` regenerates from the
        bundles and sidecar on disk."""
        results = [
            _make_failed_result("wh_nav_bas_003"),
            _make_passed_result("wh_nav_bas_001"),
            _missed_goal_result("wh_nav_bas_002", belief=_BELIEF),
            _make_error_result(
                "wh_nav_bas_007",
                error_message="Nav2 launch failed: nodes not active.\nLog tail:\n  ` a | b <c>",
            ),
        ]
        for r in results:
            _write_bundle(tmp_path, r)
        write_suite_run_sidecar(tmp_path, _STAMP, 61.25, suites=["starter", "limits"])

        run_written = write_markdown_summary(
            results,
            tmp_path,
            replays_dir=tmp_path / "replays",
            suite_wall_time_s=61.25,
            suites=["starter", "limits"],
        ).read_text(encoding="utf-8")

        (tmp_path / "summary.md").unlink()
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={MARKDOWN},
            include_all_replays=True,
        )
        regenerated = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert run_written == regenerated
        assert "- `controller_server: Failed to make progress (3 times)`" in regenerated
        assert "Nav2 believed the robot was 1.56 m from where it was" in regenerated
        assert "<summary>1 full error message</summary>" in regenerated

    def test_cli_report_format_markdown_regenerates(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_failed_result("wh_nav_bas_003"))
        write_suite_run_sidecar(tmp_path, _STAMP, 30.0, suites=["starter"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["report", "--input", str(tmp_path), "--format", "markdown"])

        assert result.exit_code == 0, result.output
        summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert "wh_nav_bas_003" in summary
        assert "starter" in summary
        assert f"simsentry replay --bundle {tmp_path / 'replays' / 'wh_nav_bas_003'}" in summary

    def test_cli_report_format_markdown_respects_output_flag(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        explicit = tmp_path / "custom_dir" / "my-summary.md"
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "report",
                "--input",
                str(tmp_path),
                "--format",
                "markdown",
                "--output",
                str(explicit),
            ],
        )

        assert result.exit_code == 0, result.output
        assert explicit.is_file()
        assert not (tmp_path / "summary.md").exists()


class TestUnreachableNotes:
    """The collapsed pass block names the speed gates the robot was not expected to trip."""

    _NOTE = "max_speed_mps limit 1.20 m/s is above the robot's 0.26 m/s top speed"

    def _unreachable(self, seed_id: str = "wh_nav_bas_003", entries: list[str] | None = None):
        return _make_passed_result(seed_id).model_copy(
            update={
                "unreachable_gates": entries if entries is not None else [self._NOTE],
                "robot_top_speed_mps": 0.26,
            }
        )

    def test_note_sits_inside_the_details_block(self) -> None:
        doc = generate_markdown_summary(
            [self._unreachable(), _make_passed_result("wh_nav_bas_001")]
        )
        details = doc.split("<details>")[1].split("</details>")[0]
        assert (
            f"- wh_nav_bas_003: not expected to trip on turtlebot3_waffle: {self._NOTE}" in details
        )
        assert "wh_nav_bas_001: not expected to trip" not in details
        # The table stays intact above the note, separated by a blank line.
        assert (
            "| wh_nav_bas_003 | 1 | 62.1 s |\n\n- wh_nav_bas_003: not expected to trip" in details
        )

    def test_no_note_without_unreachable_gates(self) -> None:
        doc = generate_markdown_summary([_make_passed_result()])
        assert "expected to trip" not in doc

    def test_entries_joined_on_one_line(self) -> None:
        second = "speed_zone_violation zone 0 (pedestrian_crossing) limit 0.30 m/s is above the robot's 0.26 m/s top speed"
        doc = generate_markdown_summary([self._unreachable(entries=[self._NOTE, second])])
        assert f"not expected to trip on turtlebot3_waffle: {self._NOTE}; {second}" in doc

    def test_unknown_robot_wording(self) -> None:
        result = self._unreachable().model_copy(update={"robot_model": None})
        assert "not expected to trip on this robot:" in generate_markdown_summary([result])

    def test_deterministic(self) -> None:
        results = [self._unreachable(), _make_passed_result("wh_nav_bas_001")]
        assert generate_markdown_summary(results) == generate_markdown_summary(results)


_OUT_OF_ENVELOPE_MESSAGE = (
    "robot_out_of_envelope: no start-to-goal route at this robot's 1.08 m planning "
    "radius. The layout admits up to 0.85 m, a robot whose outline fits in a 1.62 m circle"
)


class TestOutOfEnvelopeScenarios:
    def test_headline_counts_the_robot_apart_from_errors(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_passed_result(),
                _make_error_result(
                    "wh_nav_bas_004",
                    error_message=_OUT_OF_ENVELOPE_MESSAGE,
                    error_kind="robot_out_of_envelope",
                ),
                _make_error_result(),
            ]
        )
        assert doc.startswith(
            "## SimSentry: 1 of 3 scenarios passed (1 scenario the robot is too wide for, 1 error)"
        )

    def test_errors_table_labels_the_row(self) -> None:
        doc = generate_markdown_summary(
            [
                _make_error_result(
                    "wh_nav_bas_004",
                    error_message=_OUT_OF_ENVELOPE_MESSAGE,
                    error_kind="robot_out_of_envelope",
                )
            ]
        )
        assert "| wh_nav_bas_004 | robot too wide |" in doc
        assert "robot_out_of_envelope" in doc


class TestLocalizerSilenceNote:
    """A pass that stands after a localizer silence carries a line naming the silence."""

    @staticmethod
    def _result(status: str) -> ScenarioResult:
        return ScenarioResult(
            seed_id="wh_nav_bas_004",
            status=status,
            goal_reached=status == "passed",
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

    def test_a_pass_names_the_silence(self) -> None:
        summary = generate_markdown_summary([self._result("passed")])
        assert (
            "wh_nav_bas_004: The map to odom transform was not stamped for 2.20 s of sim time"
            in summary
        )

    def test_a_failed_run_carries_no_such_line(self) -> None:
        assert "map to odom" not in generate_markdown_summary([self._result("failed")])


class TestRepeatedStart:
    """The summary names each scenario whose engine was started a second time."""

    _TEXT = "Isaac Sim did not load its world within 300 s of its first start, so it was restarted."

    def test_a_restart_reason_is_named_with_its_seed(self) -> None:
        result = _make_passed_result()
        result.restart_reason = self._TEXT

        summary = generate_markdown_summary([result])

        assert f"{result.seed_id}: {self._TEXT}" in summary

    def test_a_first_start_that_ran_adds_no_line(self) -> None:
        assert "restarted" not in generate_markdown_summary([_make_passed_result()])
