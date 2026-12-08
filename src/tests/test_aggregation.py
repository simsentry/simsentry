# SPDX-License-Identifier: MIT
"""Worst-of-N reduction + determinism check for N concurrent env results."""

from __future__ import annotations

import pytest

from simsentry.adapters.drive_preflight import DriveProbeRecord
from simsentry.adapters.nav2 import LocalizationWait
from simsentry.aggregation import (
    aggregate_worst_of_n,
    compare_env_determinism,
    quoted_rep,
)
from simsentry.eval.gates import (
    GATE_NOT_IN_SEED,
    GateResults,
    GateStatus,
    GateVerdict,
    gate_results_from_verdicts,
    inconclusive_gates,
)
from simsentry.eval.localization import BeliefError
from simsentry.eval.metrics import MetricsSnapshot, SourceCoverage
from simsentry.eval.nav2_log import Nav2DriveRecord, Nav2LogLine
from simsentry.eval.world_clearance import GapBound
from simsentry.runner import ErrorKind, ScenarioResult

P = GateStatus.PASSED
F = GateStatus.FAILED
S = GateStatus.SKIPPED


def _gate_results(gates: list[tuple[str, GateStatus]]) -> GateResults:
    verdicts = [GateVerdict(gate_name=n, status=s, message=f"{n}:{s.value}") for n, s in gates]
    failed = sum(1 for _, s in gates if s == F)
    return GateResults(
        verdicts=verdicts,
        all_passed=failed == 0,
        evaluated=sum(1 for _, s in gates if s != S),
        passed=sum(1 for _, s in gates if s == P),
        failed=failed,
        skipped=sum(1 for _, s in gates if s == S),
        summary="x",
    )


def _result(
    status: str,
    *,
    goal: bool = True,
    gates: list[tuple[str, GateStatus]] | None = None,
    metrics: MetricsSnapshot | None = None,
    nav_status: str | None = None,
    duration: float = 10.0,
    error: str | None = None,
    error_kind: ErrorKind | None = None,
    robot_model: str | None = None,
    scan_source: str | None = None,
) -> ScenarioResult:
    if status == "error" and error_kind is None:
        error_kind = "infrastructure"
    return ScenarioResult(
        seed_id="s1",
        status=status,  # type: ignore[arg-type]
        goal_reached=goal,
        duration_s=duration,
        nav_status=nav_status,
        error_message=error,
        error_kind=error_kind,
        gate_evaluation=_gate_results(gates) if gates is not None else None,
        metrics=metrics,
        engine="isaac",
        robot_model=robot_model,
        scan_source=scan_source,  # type: ignore[arg-type]
    )


class TestAggregateWorstOfN:
    def test_all_pass_aggregates_to_pass(self) -> None:
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]) for _ in range(3)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "passed"
        assert agg.goal_reached is True
        assert agg.gate_evaluation.all_passed is True
        assert {v.gate_name: v.status for v in agg.gate_evaluation.verdicts} == {
            "collisions": P,
            "goal_reached": P,
        }

    def test_one_collision_fail_fails_the_aggregate(self) -> None:
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
            _result("failed", gates=[("collisions", F), ("goal_reached", P)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "failed"
        assert agg.gate_evaluation.all_passed is False
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        # The collision propagates. The gate no env failed stays passed.
        assert verdicts["collisions"] == F
        assert verdicts["goal_reached"] == P

    def test_goal_reached_only_when_every_env_reaches(self) -> None:
        per_env = [
            _result("passed", goal=True, gates=[("goal_reached", P)]),
            _result("timeout", goal=False, gates=[("goal_reached", F)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.goal_reached is False

    @pytest.mark.parametrize(
        "statuses, expected",
        [
            (["passed", "passed"], "passed"),
            (["passed", "timeout"], "timeout"),
            (["timeout", "failed"], "failed"),
            (["failed", "error"], "error"),
            (["passed", "error"], "error"),
        ],
    )
    def test_status_is_most_severe(self, statuses, expected) -> None:
        per_env = [_result(s, gates=[("goal_reached", P)]) for s in statuses]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == expected

    def test_errored_env_skips_gates_it_could_not_evaluate(self) -> None:
        """An env that errored before gate evaluation marks every gate SKIPPED.

        That holds even for gates the other envs passed. Unverified is not a
        pass, so the aggregate never reads as a silent pass.
        """
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
            _result("error", goal=False, gates=None, error="nav2 crashed"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        assert verdicts["collisions"] == S
        assert verdicts["goal_reached"] == S
        assert "nav2 crashed" in agg.error_message

    def test_each_rep_error_is_named_by_its_rep(self) -> None:
        per_env = [
            _result("error", goal=False, gates=None, error="env 1: nav2 crashed"),
            _result("passed", gates=[("collisions", P)]),
            _result("error", goal=False, gates=None, error="env 1: goal client died"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_message == (
            "rep 0: env 1: nav2 crashed; rep 2: env 1: goal client died. "
            "The replay bundle contains rep 0's run."
        )

    def test_a_rep_error_outside_the_bundle_names_the_bundles_rep(self) -> None:
        """A rep's text that points into the replay bundle is read against another rep's files."""
        per_env = [
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
            _result(
                "error",
                gates=[("collisions", S), ("goal_reached", P)],
                error="gates_inconclusive: collisions. Read contacts.log.gz.",
                error_kind="gates_inconclusive",
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_message == (
            "rep 0: nav2_exited: container died; "
            "rep 1: gates_inconclusive: collisions. Read contacts.log.gz. "
            "The replay bundle contains rep 0's run."
        )

    def test_errors_all_from_the_bundles_rep_need_no_note(self) -> None:
        per_env = [
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_message == "rep 0: nav2_exited: container died"

    def test_one_rep_keeps_its_error_as_written(self) -> None:
        per_env = [_result("error", goal=False, gates=None, error="env 1: nav2 crashed")]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_message == "env 1: nav2 crashed"

    def test_real_collision_survives_another_env_erroring(self) -> None:
        """A collision in one env still fails the gate even when another env
        errored before producing any gate verdict."""
        per_env = [
            _result("failed", gates=[("collisions", F), ("goal_reached", P)]),
            _result("error", gates=None, error="boom"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        assert verdicts["collisions"] == F
        assert agg.gate_evaluation.all_passed is False

    def test_all_envs_errored_gives_no_gate_evaluation(self) -> None:
        per_env = [_result("error", gates=None) for _ in range(2)]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.gate_evaluation is None

    def test_empty_env_list_is_error(self) -> None:
        agg = aggregate_worst_of_n([], seed_id="s7", engine="isaac")
        assert agg.status == "error"
        assert agg.seed_id == "s7"
        assert "no env results" in agg.error_message

    def test_duration_is_max_and_metrics_from_worst_env(self) -> None:
        m_pass = MetricsSnapshot(collision_count=0)
        m_fail = MetricsSnapshot(collision_count=3)
        per_env = [
            _result(
                "passed",
                gates=[("collisions", P)],
                metrics=m_pass,
                duration=12.0,
                nav_status="succeeded",
            ),
            _result(
                "failed",
                gates=[("collisions", F)],
                metrics=m_fail,
                duration=40.0,
                nav_status="aborted",
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        # Envs run concurrently, so wall-clock is the slowest env, not the sum.
        assert agg.duration_s == 40.0
        # The reported metrics and nav status come from the env that decided
        # the verdict.
        assert agg.metrics.collision_count == 3
        assert agg.nav_status == "aborted"

    def test_gate_failure_outranks_erroring_env(self) -> None:
        """A confirmed gate FAILURE forces the aggregate to 'failed'.

        That holds even when another env errored, which severity alone would
        report as 'error'. The reported metrics come from the env that failed
        the gate, not from the env that errored.
        """
        per_env = [
            _result("error", goal=False, gates=None, error="nav2 container died"),
            _result(
                "failed",
                gates=[("collisions", F)],
                metrics=MetricsSnapshot(collision_count=4),
                nav_status="succeeded",
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "failed"
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        assert verdicts["collisions"] == F
        # Evidence comes from the env that owns the violation, not the erroring
        # env (whose metrics are None).
        assert agg.metrics is not None and agg.metrics.collision_count == 4
        assert agg.nav_status == "succeeded"
        # The other env's error is still recorded for context.
        assert "nav2 container died" in agg.error_message

    def test_two_failed_envs_metrics_match_failing_gate(self) -> None:
        """Report the metrics of the env that failed the first gate.

        With two different envs failing, collisions comes first in gate order,
        so collision_count agrees with the collisions verdict instead of
        contradicting it.
        """
        env_goal = _result(
            "failed",
            goal=False,
            gates=[("collisions", P), ("goal_reached", F)],
            metrics=MetricsSnapshot(collision_count=0, sample_count=210),
            nav_status="aborted",
        )
        env_coll = _result(
            "failed",
            goal=True,
            gates=[("collisions", F), ("goal_reached", P)],
            metrics=MetricsSnapshot(collision_count=5, sample_count=180),
            nav_status="succeeded",
        )
        agg = aggregate_worst_of_n([env_goal, env_coll], seed_id="s1", engine="isaac")
        assert agg.status == "failed"
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        assert verdicts["collisions"] == F
        assert verdicts["goal_reached"] == F
        # collisions is first in gate order, so the env that failed it supplies
        # the reported metrics: 5, not the other env's 0.
        assert agg.metrics.collision_count == 5
        assert agg.nav_status == "succeeded"

    def test_second_failed_gate_metric_matches_its_failing_env(self) -> None:
        """Take each failed gate's metric from the env that failed that gate.

        Two gates fail in different envs. The reported metrics start from the
        env that failed collisions, the first gate in order. The second failed
        gate's field is then replaced from the env that failed it, so
        max_speed_mps reads 1.4 (the violation), never 0.2.
        """
        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("max_speed_mps", P)],
            metrics=MetricsSnapshot(collision_count=5, max_speed_mps=0.2),
            nav_status="succeeded",
        )
        env_speed = _result(
            "failed",
            gates=[("collisions", P), ("max_speed_mps", F)],
            metrics=MetricsSnapshot(collision_count=0, max_speed_mps=1.4),
            nav_status="succeeded",
        )
        agg = aggregate_worst_of_n([env_coll, env_speed], seed_id="s1", engine="isaac")
        verdicts = {v.gate_name: v.status for v in agg.gate_evaluation.verdicts}
        assert verdicts["collisions"] == F
        assert verdicts["max_speed_mps"] == F
        assert agg.metrics.collision_count == 5
        assert agg.metrics.max_speed_mps == pytest.approx(1.4)

    def test_failed_goal_carries_the_failing_envs_end_position(self) -> None:
        """The goal verdict's distance, and what Nav2 reported and believed, are the failing env's.

        The headline snapshot starts from the env that failed collisions, the
        first gate in order, which reached its goal.
        """
        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("goal_reached", P)],
            metrics=MetricsSnapshot(
                collision_count=4,
                goal_reached=True,
                nav_reported_status="succeeded",
                end_distance_to_goal_m=0.12,
                end_pose=(1.0, 2.0, 0.0),
                nav2_drive=Nav2DriveRecord(),
                end_belief_error=BeliefError(error_m=0.04, stamp_s=80.0, source="ground-truth"),
            ),
        )
        env_goal = _result(
            "failed",
            goal=False,
            gates=[("collisions", P), ("goal_reached", F)],
            metrics=MetricsSnapshot(
                collision_count=0,
                goal_reached=False,
                nav_reported_status="aborted",
                end_distance_to_goal_m=3.4,
                end_pose=(5.0, 2.0, 1.0),
                end_pose_instant="nav2_result",
                goal_tolerance_m=0.35,
                goal_tolerance_source="general_goal_checker's xy_goal_tolerance",
                nav2_drive=Nav2DriveRecord(
                    log_lines=[
                        Nav2LogLine(text="controller_server: Failed to make progress", count=3)
                    ]
                ),
                end_belief_error=BeliefError(error_m=1.56, stamp_s=95.0, source="ground-truth"),
            ),
        )
        agg = aggregate_worst_of_n([env_coll, env_goal], seed_id="s1", engine="isaac")
        assert agg.metrics.collision_count == 4
        assert agg.metrics.goal_reached is False
        assert agg.metrics.nav_reported_status == "aborted"
        assert agg.metrics.end_distance_to_goal_m == pytest.approx(3.4)
        assert agg.metrics.end_pose == (5.0, 2.0, 1.0)
        assert agg.metrics.end_pose_instant == "nav2_result"
        assert agg.metrics.goal_tolerance_m == 0.35
        assert agg.metrics.goal_tolerance_source == "general_goal_checker's xy_goal_tolerance"
        assert agg.metrics.nav2_drive.describe_lines() == [
            "controller_server: Failed to make progress (3 times)"
        ]
        assert agg.metrics.end_belief_error.error_m == pytest.approx(1.56)

    def test_failed_gate_metric_uses_failing_envs_rosbag_value(self) -> None:
        """Use the failing env's effective value, which prefers rosbag.

        The same value is copied into the aggregate's rosbag metrics, so both
        sources a reader might check agree with the verdict.
        """
        from simsentry.eval.metrics import RosbagMetrics

        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("max_speed_mps", P)],
            metrics=MetricsSnapshot(
                collision_count=3,
                max_speed_mps=0.2,
                rosbag_metrics=RosbagMetrics(max_speed_mps=0.21),
            ),
        )
        env_speed = _result(
            "failed",
            gates=[("collisions", P), ("max_speed_mps", F)],
            metrics=MetricsSnapshot(
                collision_count=0,
                max_speed_mps=1.4,
                rosbag_metrics=RosbagMetrics(max_speed_mps=1.5),
            ),
        )
        agg = aggregate_worst_of_n([env_coll, env_speed], seed_id="s1", engine="isaac")
        # The failing env's effective value is its rosbag reading (1.5).
        assert agg.metrics.max_speed_mps == pytest.approx(1.5)
        assert agg.metrics.rosbag_metrics.max_speed_mps == pytest.approx(1.5)
        # The first failed gate's field still comes from its own env.
        assert agg.metrics.collision_count == 3

    def test_ceiling_failure_sources_series_from_the_failing_env(self) -> None:
        """The ceiling verdict is judged on a timed series, so the series is copied with it.

        A bag's samples count from its own first stamp, and the aggregate
        keeps the base bag's. The copied bag samples therefore shift by the
        difference and name the same instants the verdict does.
        """
        from simsentry.eval.metrics import RosbagMetrics

        failing_series = [(40.0, 1.4), (40.5, 1.4)]
        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("max_speed_mps", P)],
            metrics=MetricsSnapshot(
                collision_count=3,
                max_speed_mps=0.2,
                speed_samples=[(10.0, 0.2)],
                rosbag_metrics=RosbagMetrics(
                    max_speed_mps=0.21, first_stamp_s=100.0, speed_samples=[(0.0, 0.21)]
                ),
            ),
        )
        env_speed = _result(
            "failed",
            gates=[("collisions", P), ("max_speed_mps", F)],
            metrics=MetricsSnapshot(
                collision_count=0,
                max_speed_mps=1.4,
                speed_samples=failing_series,
                rosbag_metrics=RosbagMetrics(
                    max_speed_mps=1.5,
                    first_stamp_s=103.0,
                    speed_samples=[(0.0, 1.5), (0.5, 1.5)],
                ),
            ),
        )
        agg = aggregate_worst_of_n([env_coll, env_speed], seed_id="s1", engine="isaac")
        assert agg.metrics.speed_samples == failing_series
        assert agg.metrics.rosbag_metrics.first_stamp_s == pytest.approx(100.0)
        assert agg.metrics.rosbag_metrics.speed_samples == [(3.0, 1.5), (3.5, 1.5)]

    def test_failed_min_clearance_overridden_from_failing_env(self) -> None:
        """The failing env's world clearance reading, its body and instant, replace the rep's."""
        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("min_clearance_m", P)],
            metrics=MetricsSnapshot(
                collision_count=2,
                min_clearance_m=0.50,
                min_clearance_stamp_s=12.0,
                clearance_body="rack_0",
                clearance_source="ground-truth",
                clearance_samples=[(12.0, 0.5)],
                min_lidar_range_m=0.70,
            ),
        )
        env_clear = _result(
            "failed",
            gates=[("collisions", P), ("min_clearance_m", F)],
            metrics=MetricsSnapshot(
                collision_count=0,
                min_clearance_m=0.04,
                min_clearance_stamp_s=31.5,
                clearance_body="dynamic_actor_0 (robot)",
                clearance_source="ground-truth",
                clearance_samples=[(31.0, 0.2), (31.5, 0.04)],
                clearance_gap=GapBound(bound_m=0.02, start_s=31.0, end_s=31.5, body="rack_0"),
                min_lidar_range_m=0.24,
            ),
        )
        agg = aggregate_worst_of_n([env_coll, env_clear], seed_id="s1", engine="isaac")
        assert agg.metrics.min_clearance_m == pytest.approx(0.04)
        assert agg.metrics.min_clearance_stamp_s == pytest.approx(31.5)
        assert agg.metrics.clearance_body == "dynamic_actor_0 (robot)"
        assert agg.metrics.clearance_samples == [(31.0, 0.2), (31.5, 0.04)]
        assert agg.metrics.clearance_gap == GapBound(
            bound_m=0.02, start_s=31.0, end_s=31.5, body="rack_0"
        )
        assert agg.metrics.min_lidar_range_m == pytest.approx(0.70)
        assert agg.metrics.collision_count == 2

    def test_a_failed_collision_gate_carries_its_actor_contact(self) -> None:
        from simsentry.eval.metrics import ActorContact

        contact = ActorContact(
            actor="dynamic_actor_0",
            actor_type="human",
            bumper="left_wheel_link",
            stamp_s=72.3,
            collision_count=1,
        )
        env_goal = _result(
            "failed",
            goal=False,
            gates=[("collisions", P), ("goal_reached", F)],
            metrics=MetricsSnapshot(collision_count=0),
            nav_status="aborted",
        )
        env_coll = _result(
            "failed",
            gates=[("collisions", F), ("goal_reached", P)],
            metrics=MetricsSnapshot(collision_count=1, actor_contact=contact),
        )
        agg = aggregate_worst_of_n([env_goal, env_coll], seed_id="s1", engine="isaac")
        assert agg.metrics.collision_count == 1
        assert agg.metrics.actor_contact == contact

    def test_aggregate_carries_robot_model(self) -> None:
        per_env = [
            _result(
                "passed",
                gates=[("goal_reached", P)],
                robot_model="turtlebot3_burger",
            )
            for _ in range(2)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.robot_model == "turtlebot3_burger"

    def test_aggregate_carries_scan_source(self) -> None:
        per_env = [
            _result("passed", gates=[("goal_reached", P)], scan_source="laser_scan")
            for _ in range(2)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.scan_source == "laser_scan"

    def test_aggregate_carries_the_domain_of_the_env_that_failed(self) -> None:
        clean = _result("passed", gates=[("goal_reached", P)]).model_copy(
            update={"ros_domain_id": 70}
        )
        failed = _result("failed", goal=False, gates=[("goal_reached", F)]).model_copy(
            update={"ros_domain_id": 71}
        )
        agg = aggregate_worst_of_n([clean, failed], seed_id="s1", engine="isaac")
        assert agg.ros_domain_id == 71

    def test_aggregate_carries_the_bundle_reps_scan_band(self) -> None:
        """The band the bundle's rep flattened its /scan from is the aggregate's, so the
        bundle's metadata records it under --reps too."""
        from simsentry.adapters.isaac import ScanBand

        def band(lidar: float) -> ScanBand:
            return ScanBand(
                min_height_m=0.05 - lidar,
                max_height_m=0.05,
                lidar_height_m=lidar,
                body_top_m=0.657,
                chassis_tilt_deg=0.2,
                lidar_frame="XT_32_10hz",
                frame="XT_32_10hz_level",
            )

        per_env = [
            _result("passed", gates=[("goal_reached", P)], scan_source="point_cloud").model_copy(
                update={"scan_band": band(0.83)}
            ),
            _result("failed", gates=[("collisions", F)], scan_source="point_cloud").model_copy(
                update={"scan_band": band(0.84)}
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.bundle_rep == 1
        assert agg.scan_band == band(0.84)

    def test_aggregate_carries_the_drive_probe_of_the_env_that_failed(self) -> None:
        def record(drift: float) -> DriveProbeRecord:
            return DriveProbeRecord(
                baseline_window_s=(0.0, 2.0),
                idle_drift_mps=drift,
                idle_yaw_drift_radps=0.0,
                forward_command_mps=0.1,
            )

        clean = _result("passed", gates=[("goal_reached", P)]).model_copy(
            update={"drive_probe": record(0.001)}
        )
        failed = _result("failed", goal=False, gates=[("goal_reached", F)]).model_copy(
            update={"drive_probe": record(0.04)}
        )
        agg = aggregate_worst_of_n([clean, failed], seed_id="s1", engine="isaac")
        assert agg.drive_probe == record(0.04)

    def test_all_skipped_aggregate_summary(self) -> None:
        """Say so in the summary when every gate is SKIPPED in every env.

        The aggregate must never read as a verified pass.
        """
        per_env = [
            _result("passed", gates=[("collisions", S), ("goal_reached", S)]) for _ in range(2)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.gate_evaluation.summary == "0/2 gates passed, 2 inconclusive"
        assert agg.gate_evaluation.evaluated == 0
        assert agg.gate_evaluation.inconclusive == 2
        assert agg.gate_evaluation.failed == 0
        assert agg.gate_evaluation.all_passed is True

    def test_inconclusive_env_makes_the_aggregate_an_error(self) -> None:
        """One env that could not measure a gate is an error, not a pass."""
        per_env = [
            _result(
                "error",
                gates=[("collisions", S), ("goal_reached", P)],
                error="gates_inconclusive: collisions (contact sensor unavailable)",
                error_kind="gates_inconclusive",
            ),
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert "gates_inconclusive" in agg.error_message
        assert agg.error_kind == "gates_inconclusive"
        assert {v.gate_name: v.status for v in agg.gate_evaluation.verdicts} == {
            "collisions": S,
            "goal_reached": P,
        }
        assert agg.gate_evaluation.inconclusive == 1

    def test_a_setup_crash_beside_an_inconclusive_env_is_not_inconclusive(self) -> None:
        """A crash is the more serious defect, so it owns how the aggregate reports.

        The joined error message holds both envs' text, so the label cannot be
        read off the message.
        """
        per_env = [
            _result("error", gates=None, error="Nav2 launch failed: container died"),
            _result(
                "error",
                gates=[("collisions", S), ("goal_reached", P)],
                error="gates_inconclusive: collisions (contact sensor unavailable)",
                error_kind="gates_inconclusive",
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.error_kind == "infrastructure"
        assert "gates_inconclusive" in agg.error_message
        assert "Nav2 launch failed" in agg.error_message

    def test_a_passing_aggregate_is_never_inconclusive(self) -> None:
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]) for _ in range(2)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_kind is None

    def test_tie_representative_is_first_env_failing_the_gate(self) -> None:
        """Break a tie by taking the first env that failed the gate.

        Two envs fail the same gate, and the reported metrics and nav status
        come from the earlier one.
        """
        env0 = _result(
            "failed",
            gates=[("collisions", F)],
            metrics=MetricsSnapshot(collision_count=2),
            nav_status="aborted",
            duration=15.0,
        )
        env1 = _result(
            "failed",
            gates=[("collisions", F)],
            metrics=MetricsSnapshot(collision_count=7),
            nav_status="succeeded",
            duration=20.0,
        )
        agg = aggregate_worst_of_n([env0, env1], seed_id="s1", engine="isaac")
        assert agg.status == "failed"
        assert agg.metrics.collision_count == 2  # first failing env
        assert agg.nav_status == "aborted"
        assert agg.duration_s == 20.0  # still the slowest env

    def test_representative_env_supplies_the_whole_nav_record(self) -> None:
        """The sim-time nav fields come from the same env as the wall-clock one.

        A dispatch anchor from one env beside another env's drive would put
        the aggregate's timeline on an instant no env ever drove.
        """
        env0 = _result("passed", gates=[("collisions", P)], nav_status="succeeded").model_copy(
            update={
                "nav_duration_s": 11.0,
                "nav_dispatch_sim_s": 40.5,
                "nav_sim_duration_s": 9.5,
            }
        )
        env1 = _result(
            "timeout",
            gates=[("collisions", F)],
            metrics=MetricsSnapshot(collision_count=1),
            nav_status="timeout",
        ).model_copy(
            update={
                "nav_duration_s": 30.0,
                "nav_dispatch_sim_s": 41.0,
                "nav_sim_duration_s": 25.0,
                "nav_timeout_reason": "sim_budget_spent",
            }
        )
        agg = aggregate_worst_of_n([env0, env1], seed_id="s1", engine="isaac")
        assert agg.nav_duration_s == 30.0
        assert agg.nav_dispatch_sim_s == 41.0
        assert agg.nav_sim_duration_s == 25.0
        assert agg.nav_timeout_reason == "sim_budget_spent"

    def test_engine_stamped(self) -> None:
        per_env = [_result("passed", gates=[("goal_reached", P)])]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.engine == "isaac"


class TestRepRecords:
    """A worst-of-N result records which rep each part of its report came from."""

    def test_the_bundles_rep_and_each_gates_rep_are_recorded(self) -> None:
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
            _result("failed", gates=[("collisions", F), ("goal_reached", P)]),
            _result("failed", goal=False, gates=[("collisions", F), ("goal_reached", F)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.bundle_rep == 1
        assert agg.gate_reps == {"collisions": 1, "goal_reached": 2}

    def test_the_records_survive_the_bundles_result_json(self) -> None:
        per_env = [
            _result("failed", gates=[("collisions", F), ("goal_reached", P)]),
            _result("failed", goal=False, gates=[("collisions", P), ("goal_reached", F)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        reread = ScenarioResult.model_validate_json(agg.model_dump_json())
        assert (reread.bundle_rep, reread.gate_reps) == (0, {"collisions": 0, "goal_reached": 1})

    def test_one_rep_records_no_rep(self) -> None:
        agg = aggregate_worst_of_n(
            [_result("failed", gates=[("collisions", F)])], seed_id="s1", engine="isaac"
        )
        assert agg.bundle_rep is None
        assert agg.gate_reps == {}

    def test_a_gate_a_rep_never_evaluated_is_recorded_under_that_rep(self) -> None:
        per_env = [
            _result("passed", gates=[("collisions", P), ("goal_reached", P)]),
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.gate_reps == {"collisions": 1, "goal_reached": 1}

    def test_the_phases_are_the_bundles_reps(self) -> None:
        passed = _result("passed", gates=[("collisions", P), ("goal_reached", P)])
        errored = _result("error", goal=False, gates=None, error="nav2_exited: container died")
        per_env = [
            passed.model_copy(update={"phases_completed": ["launch_nav2", "collect_result"]}),
            errored.model_copy(update={"phases_completed": ["launch_nav2", "send_nav_goal"]}),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.bundle_rep == 1
        assert agg.phases_completed == ["launch_nav2", "send_nav_goal"]

    def test_one_rep_keeps_its_phases(self) -> None:
        one = _result("passed", gates=[("collisions", P)]).model_copy(
            update={"phases_completed": ["bridge_preflight", "collect_result", "cleanup"]}
        )
        agg = aggregate_worst_of_n([one], seed_id="s1", engine="isaac")
        assert agg.phases_completed == ["bridge_preflight", "collect_result", "cleanup"]


def _rep_gates(rep: int, gates: list[tuple[str, GateStatus]]) -> GateResults:
    """Gate results whose texts name *rep*, so a test can see which rep a verdict came from."""
    return _gate_results(gates).model_copy(
        update={
            "verdicts": [
                GateVerdict(
                    gate_name=n, status=s, actual=f"r{rep} {n}", message=f"{s.value}: r{rep} {n}"
                )
                for n, s in gates
            ]
        }
    )


def _run_of_rep(rep: int, status: str, gates: list[tuple[str, GateStatus]]) -> ScenarioResult:
    return _result(status, goal=("goal_reached", F) not in gates).model_copy(
        update={"gate_evaluation": _rep_gates(rep, gates)}
    )


class TestEachVerdictsRep:
    """A verdict comes from the bundle's rep when it can, and names any other rep."""

    def test_a_passed_gate_is_the_bundles_reps_verdict(self, three_reps) -> None:
        agg = aggregate_worst_of_n(three_reps, seed_id="wh_nav_gen_005", engine="gazebo")

        verdicts = {v.gate_name: v for v in agg.gate_evaluation.verdicts}
        assert agg.bundle_rep == 1
        assert agg.gate_reps["max_speed_mps"] == 1
        assert verdicts["max_speed_mps"].message == (
            "PASS: max speed 0.264 m/s, within the 1.20 m/s limit [stream]"
        )
        assert agg.metrics.max_speed_mps == 0.264

    def test_a_failed_gate_from_another_rep_names_it_and_the_bundles_rep(self, three_reps) -> None:
        agg = aggregate_worst_of_n(three_reps, seed_id="wh_nav_gen_005", engine="gazebo")

        goal = next(v for v in agg.gate_evaluation.verdicts if v.gate_name == "goal_reached")
        assert goal.actual == (
            "false (Nav2 aborted, 2.53 m from goal) in rep 2 (the replay bundle contains rep 1's run)"
        )
        assert goal.message == (
            "FAIL: Nav2 aborted the goal, and the robot ended 2.53 m from the goal [stream] "
            "in rep 2 (the replay bundle contains rep 1's run)"
        )

    def test_the_bundles_own_failure_names_no_rep(self, three_reps) -> None:
        agg = aggregate_worst_of_n(three_reps, seed_id="wh_nav_gen_005", engine="gazebo")

        collisions = agg.gate_evaluation.verdicts[0]
        assert collisions.message == "FAIL: 1 collision (max allowed: 0) [contact]"

    def test_a_gate_the_bundles_rep_failed_too_is_its_own(self) -> None:
        per_env = [
            _run_of_rep(0, "failed", [("collisions", P), ("goal_reached", F)]),
            _run_of_rep(1, "failed", [("collisions", F), ("goal_reached", F)]),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        assert agg.bundle_rep == 1
        assert agg.gate_reps == {"collisions": 1, "goal_reached": 1}
        assert agg.gate_evaluation.verdicts[1].message == "failed: r1 goal_reached"

    def test_a_skip_from_another_rep_names_it(self) -> None:
        per_env = [
            _run_of_rep(0, "failed", [("collisions", F), ("min_clearance_m", P)]),
            _run_of_rep(1, "error", [("collisions", P), ("min_clearance_m", S)]).model_copy(
                update={"error_kind": "gates_inconclusive"}
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        clearance = agg.gate_evaluation.verdicts[1]
        assert clearance.status == S
        assert clearance.actual == (
            "r1 min_clearance_m in rep 1 (the replay bundle contains rep 0's run)"
        )

    def test_a_gate_another_rep_never_evaluated_names_that_rep(self) -> None:
        per_env = [
            _run_of_rep(0, "failed", [("collisions", F), ("goal_reached", P)]),
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        goal = agg.gate_evaluation.verdicts[1]
        assert (goal.status, goal.actual) == (S, "")
        assert goal.message == (
            "SKIP: gate not evaluated in rep 1 (the replay bundle contains rep 0's run)"
        )

    def test_a_gate_the_bundles_rep_never_evaluated_names_no_rep(self) -> None:
        per_env = [
            _run_of_rep(0, "passed", [("collisions", P)]),
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        assert agg.bundle_rep == 1
        assert agg.gate_evaluation.verdicts[0].message == "SKIP: gate not evaluated"

    def test_a_skip_another_rep_measured_comes_before_the_bundles_missing_one(self) -> None:
        per_env = [
            _result("error", goal=False, gates=None, error="nav2_exited: container died"),
            _run_of_rep(1, "error", [("collisions", P), ("min_clearance_m", S)]).model_copy(
                update={"error_kind": "gates_inconclusive"}
            ),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        assert agg.bundle_rep == 0
        assert [v.message for v in agg.gate_evaluation.verdicts] == [
            "SKIP: gate not evaluated",
            "skipped: r1 min_clearance_m in rep 1 (the replay bundle contains rep 0's run)",
        ]

    def test_a_gate_the_seed_leaves_out_stays_unrequested(self) -> None:
        left_out = f"SKIP: forbidden_zone_entry {GATE_NOT_IN_SEED}"
        gates = gate_results_from_verdicts(
            [
                GateVerdict(gate_name="collisions", status=P, message="PASS: 0 collisions"),
                GateVerdict(gate_name="forbidden_zone_entry", status=S, message=left_out),
                GateVerdict(gate_name="goal_reached", status=P, message="PASS: goal reached"),
            ]
        )
        per_env = [
            _result("passed").model_copy(update={"gate_evaluation": gates}),
            _result("error", goal=False, error="interrupted", error_kind="interrupted"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="gazebo")

        assert agg.bundle_rep == 1
        assert agg.gate_evaluation.verdicts[1].message == left_out
        assert [v.gate_name for v in inconclusive_gates(agg.gate_evaluation)] == [
            "collisions",
            "goal_reached",
        ]
        assert agg.gate_evaluation.summary == "0/2 gates passed, 2 inconclusive"

    def test_one_rep_names_no_rep(self) -> None:
        one = _run_of_rep(0, "failed", [("collisions", F), ("goal_reached", P)])
        agg = aggregate_worst_of_n([one], seed_id="s1", engine="gazebo")

        assert agg.gate_evaluation.verdicts == one.gate_evaluation.verdicts


class TestQuotedRep:
    """quoted_rep says which rep a failed gate's headline values come from."""

    def test_a_gate_failed_in_another_rep_is_that_rep(self, three_reps) -> None:
        agg = aggregate_worst_of_n(three_reps, seed_id="wh_nav_gen_005", engine="gazebo")

        assert quoted_rep(agg, "goal_reached") == 2
        assert quoted_rep(agg, "min_clearance_m") == 2

    @pytest.mark.parametrize("gate", ["collisions", "max_speed_mps", "forbidden_zone_entry"])
    def test_the_bundles_failure_a_pass_or_a_missing_gate_is_none(
        self, three_reps, gate: str
    ) -> None:
        agg = aggregate_worst_of_n(three_reps, seed_id="wh_nav_gen_005", engine="gazebo")

        assert quoted_rep(agg, gate) is None

    def test_a_single_run_is_none(self, three_reps) -> None:
        assert quoted_rep(three_reps[2], "goal_reached") is None

    def test_zone_gates_failed_in_different_reps_are_none(self, zone_rep) -> None:
        agg = aggregate_worst_of_n(
            [
                zone_rep(_CLEAN, collisions=F),
                zone_rep(_ENTERED_KEEPOUT, forbidden=F),
                zone_rep(_SPED_IN_ZONE, speed=F),
            ],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        assert quoted_rep(agg, "forbidden_zone_entry") is None
        assert quoted_rep(agg, "speed_zone_violation") is None

    def test_a_single_zone_gate_failed_in_another_rep_is_that_rep(self, zone_rep) -> None:
        agg = aggregate_worst_of_n(
            [zone_rep(_CLEAN, collisions=F), zone_rep(_SPED_IN_ZONE, speed=F)],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        assert quoted_rep(agg, "speed_zone_violation") == 1


def _with_wait(result: ScenarioResult, *, confirmed: bool) -> ScenarioResult:
    wait = LocalizationWait(confirmed=confirmed, timeout_s=30.0)
    return result.model_copy(update={"localization_wait": wait})


class TestLocalizationWait:
    """The aggregate reports the localization wait of the run that missed its goal."""

    @pytest.mark.parametrize("missed_confirmed", [True, False])
    def test_a_missed_goal_takes_the_wait_of_the_rep_that_missed_it(
        self, missed_confirmed: bool
    ) -> None:
        collided = _result("failed", gates=[("collisions", F), ("goal_reached", P)])
        missed = _result("failed", goal=False, gates=[("collisions", P), ("goal_reached", F)])
        agg = aggregate_worst_of_n(
            [
                _with_wait(collided, confirmed=not missed_confirmed),
                _with_wait(missed, confirmed=missed_confirmed),
            ],
            seed_id="s1",
            engine="isaac",
        )
        assert agg.bundle_rep == 0
        assert agg.localization_wait is not None
        assert agg.localization_wait.confirmed is missed_confirmed

    def test_a_reached_goal_keeps_the_bundles_wait(self) -> None:
        clean = _result("passed", gates=[("collisions", P), ("goal_reached", P)])
        collided = _result("failed", gates=[("collisions", F), ("goal_reached", P)])
        agg = aggregate_worst_of_n(
            [_with_wait(clean, confirmed=True), _with_wait(collided, confirmed=False)],
            seed_id="s1",
            engine="isaac",
        )
        assert agg.bundle_rep == 1
        assert agg.localization_wait is not None
        assert agg.localization_wait.confirmed is False


class TestCompareEnvDeterminism:
    def test_unanimous_when_all_envs_match(self) -> None:
        per_env = [_result("passed", gates=[("collisions", P)]) for _ in range(3)]
        report = compare_env_determinism(per_env, seed_id="s1")
        assert report.unanimous is True
        assert report.drift == {}
        assert report.n_results == 3

    def test_drift_flags_diverging_verdicts(self) -> None:
        per_env = [
            _result("passed", goal=True, gates=[("collisions", P)]),
            _result("failed", goal=True, gates=[("collisions", F)]),
        ]
        report = compare_env_determinism(per_env, seed_id="s1")
        assert report.unanimous is False
        assert report.drift["overall"] == ["failed", "passed"]
        assert report.drift["gates"]["collisions"] == ["failed", "passed"]

    def test_single_env_is_vacuously_unanimous(self) -> None:
        report = compare_env_determinism(
            [_result("passed", gates=[("collisions", P)])], seed_id="s1"
        )
        assert report.unanimous is True

    def test_empty_is_vacuously_unanimous(self) -> None:
        report = compare_env_determinism([], seed_id="s1")
        assert report.unanimous is True
        assert report.n_results == 0


from simsentry.eval.gates import SitePolicy  # noqa: E402
from simsentry.eval.metrics import RosbagMetrics  # noqa: E402


class TestSitePolicyAggregation:
    def test_aggregate_carries_policy_fields_from_representative(self) -> None:
        policy = SitePolicy(speed_limit_mps=1.5)
        envs = [
            _result("passed", gates=[("goal_reached", P)]).model_copy(
                update={
                    "site_policy": policy,
                    "robot_top_speed_mps": 0.5,
                    "unreachable_gates": [
                        "max_speed_mps limit 1.50 m/s is above the robot's 0.50 m/s top speed"
                    ],
                }
            )
            for _ in range(2)
        ]
        agg = aggregate_worst_of_n(envs, seed_id="s1", engine="isaac")
        assert agg.site_policy == policy
        assert agg.robot_top_speed_mps == 0.5
        assert agg.unreachable_gates == [
            "max_speed_mps limit 1.50 m/s is above the robot's 0.50 m/s top speed"
        ]

    def test_aggregate_carries_the_zone_records_of_the_representative(self) -> None:
        from simsentry.adapters.nav2 import CostmapFilterKind
        from simsentry.costmap_filters import ZoneFilterRecord

        record = ZoneFilterRecord(
            kind=CostmapFilterKind.KEEPOUT,
            published=False,
            reason="navigation.keepout_filter is false",
        )
        envs = [
            _result("passed", gates=[("goal_reached", P)]).model_copy(
                update={"zone_filters": [record]}
            )
            for _ in range(2)
        ]

        agg = aggregate_worst_of_n(envs, seed_id="s1", engine="isaac")

        assert agg.zone_filters == [record]

    def test_aggregate_carries_the_actor_releases_of_the_representative(self) -> None:
        from simsentry.eval.actors import ActorRelease
        from simsentry.scenarios.loader import ActorTrigger

        release = ActorRelease(
            name="dynamic_actor_0",
            actor_type="forklift",
            released=False,
            trigger=ActorTrigger(x=-3.0, y=2.0, radius_m=1.5),
            closest_to_trigger_center_m=1.63,
        )
        envs = [
            _result("passed", gates=[("goal_reached", P)]).model_copy(
                update={"actor_releases": [release]}
            )
            for _ in range(2)
        ]

        agg = aggregate_worst_of_n(envs, seed_id="s1", engine="isaac")

        assert agg.actor_releases == [release]

    def test_aggregate_carries_the_owned_exits_of_the_representative(self) -> None:
        from simsentry.owned_processes import OwnedExit

        owned = OwnedExit(
            name="pointcloud_to_laserscan",
            pid=4321,
            status="signal SIGKILL",
            role="ends_drive",
            consequence="Nav2's /scan comes from it.",
            seen_sim_s=37.7,
            after_dispatch_s=1.5,
        )
        env = _result("error", error_kind="infrastructure").model_copy(
            update={"owned_process_exits": [owned]}
        )

        agg = aggregate_worst_of_n([env], seed_id="s1", engine="isaac")

        assert agg.owned_process_exits == [owned]

    def test_aggregate_carries_the_localization_wait_of_the_representative(self) -> None:
        from simsentry.adapters.nav2 import LocalizationWait

        wait = LocalizationWait(confirmed=False, timeout_s=30.0)
        envs = [
            _result("passed", gates=[("goal_reached", P)]).model_copy(
                update={"localization_wait": wait}
            )
            for _ in range(2)
        ]

        agg = aggregate_worst_of_n(envs, seed_id="s1", engine="isaac")

        assert agg.localization_wait == wait

    def test_zone_failure_sources_tracks_from_the_failing_env(self) -> None:
        base_track = [(0.0, 0.0, 0.0, 0.0, 0.1)]
        failing_track = [(0.0, 0.0, -7.0, 0.0, 0.62)]
        failing_gt = [(0.0, 0.0, -7.0, 0.0, 0.63)]
        failing_bag = [(0.0, 0.0, -7.0, 0.0, 0.61)]
        env0 = _result(
            "failed",
            gates=[("collisions", F), ("speed_zone_violation", P)],
            metrics=MetricsSnapshot(
                collision_count=1,
                speed_track=base_track,
                rosbag_metrics=RosbagMetrics(speed_track=base_track),
            ),
        )
        env1 = _result(
            "failed",
            gates=[("collisions", P), ("speed_zone_violation", F)],
            metrics=MetricsSnapshot(
                collision_count=0,
                speed_track=failing_track,
                ground_truth_speed_track=failing_gt,
                ground_truth_coverage=SourceCoverage(
                    samples=1, first_stamp_s=0.0, last_stamp_s=0.0
                ),
                rosbag_metrics=RosbagMetrics(speed_track=failing_bag),
            ),
        )
        agg = aggregate_worst_of_n([env0, env1], seed_id="s1", engine="isaac")
        assert agg.metrics is not None
        # env0 supplies the base metrics because it failed the first gate in
        # order. The zone gate's evidence comes from env1, which failed it.
        assert agg.metrics.collision_count == 1
        assert agg.metrics.speed_track == failing_track
        assert agg.metrics.ground_truth_speed_track == failing_gt
        assert agg.metrics.ground_truth_coverage == SourceCoverage(
            samples=1, first_stamp_s=0.0, last_stamp_s=0.0
        )
        assert agg.metrics.rosbag_metrics is not None
        assert agg.metrics.rosbag_metrics.speed_track == failing_bag


_ENTERED_KEEPOUT = [(0.0, -6.0, 0.0, 0.0, 0.2), (1.0, -5.0, 0.0, 0.0, 0.2)]
_SPED_IN_ZONE = [(0.0, 3.0, -2.1, 0.0, 0.26), (1.0, 4.0, -2.1, 0.0, 0.26)]
_CLEAN = [(0.0, 3.0, 2.1, 0.0, 0.1), (1.0, 4.0, 2.1, 0.0, 0.1)]


class TestZoneGatesFailedInDifferentReps:
    """Zone gates failed in different reps keep the bundle's zone fields, and another rep's is named."""

    @pytest.mark.parametrize("keepout_first", [True, False])
    def test_the_headline_keeps_the_bundles_zone_fields(
        self, zone_rep, keepout_first: bool
    ) -> None:
        keepout_off = zone_rep(_ENTERED_KEEPOUT, forbidden=F, bag_track=_ENTERED_KEEPOUT)
        speed_off = zone_rep(_SPED_IN_ZONE, speed=F, bag_track=_SPED_IN_ZONE)
        reps = [keepout_off, speed_off] if keepout_first else [speed_off, keepout_off]

        agg = aggregate_worst_of_n(reps, seed_id="wh_nav_bas_931", engine="gazebo")

        assert reps[agg.bundle_rep] is keepout_off
        assert agg.metrics == keepout_off.metrics

    def test_the_zone_verdict_of_another_rep_names_it(self, zone_rep) -> None:
        agg = aggregate_worst_of_n(
            [zone_rep(_SPED_IN_ZONE, speed=F), zone_rep(_ENTERED_KEEPOUT, forbidden=F)],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        verdicts = {v.gate_name: v for v in agg.gate_evaluation.verdicts}
        assert agg.bundle_rep == 1
        assert verdicts["forbidden_zone_entry"].actual == "1 entry"
        assert verdicts["forbidden_zone_entry"].message == (
            "FAIL: 1 entry (max allowed: 0) [stream]"
        )
        assert verdicts["speed_zone_violation"].actual == (
            "1 events in rep 0 (the replay bundle contains rep 1's run)"
        )
        assert verdicts["speed_zone_violation"].message == (
            "FAIL: 1 over-limit event (max allowed: 0): peak 0.262 m/s [stream] "
            "in rep 0 (the replay bundle contains rep 1's run)"
        )
        assert verdicts["collisions"].message == ("PASS: 0 collisions (max allowed: 0) [contact]")

    def test_a_bundle_rep_that_failed_neither_zone_gate_keeps_its_own(self, zone_rep) -> None:
        collided = zone_rep(_CLEAN, collisions=F)
        agg = aggregate_worst_of_n(
            [collided, zone_rep(_ENTERED_KEEPOUT, forbidden=F), zone_rep(_SPED_IN_ZONE, speed=F)],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        verdicts = {v.gate_name: v for v in agg.gate_evaluation.verdicts}
        assert agg.bundle_rep == 0
        assert agg.metrics == collided.metrics
        assert verdicts["forbidden_zone_entry"].actual == (
            "1 entry in rep 1 (the replay bundle contains rep 0's run)"
        )
        assert verdicts["speed_zone_violation"].actual == (
            "1 events in rep 2 (the replay bundle contains rep 0's run)"
        )

    def test_both_zone_gates_failed_in_one_other_rep_are_copied_and_named(self, zone_rep) -> None:
        both = zone_rep(_ENTERED_KEEPOUT, forbidden=F, speed=F)
        agg = aggregate_worst_of_n(
            [zone_rep(_CLEAN, collisions=F), both],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        verdicts = {v.gate_name: v for v in agg.gate_evaluation.verdicts}
        assert agg.bundle_rep == 0
        assert agg.metrics.speed_track == _ENTERED_KEEPOUT
        assert agg.metrics.forbidden_zone_entries == 1
        assert verdicts["forbidden_zone_entry"].actual == (
            "1 entry in rep 1 (the replay bundle contains rep 0's run)"
        )
        assert verdicts["speed_zone_violation"].actual == (
            "1 events in rep 1 (the replay bundle contains rep 0's run)"
        )

    def test_a_single_zone_gate_failed_in_another_rep_is_copied_and_named(self, zone_rep) -> None:
        sped = zone_rep(_SPED_IN_ZONE, speed=F)
        agg = aggregate_worst_of_n(
            [zone_rep(_CLEAN, collisions=F), sped],
            seed_id="wh_nav_bas_931",
            engine="gazebo",
        )

        verdicts = {v.gate_name: v for v in agg.gate_evaluation.verdicts}
        assert agg.metrics.speed_track == _SPED_IN_ZONE
        assert verdicts["speed_zone_violation"].message == (
            "FAIL: 1 over-limit event (max allowed: 0): peak 0.262 m/s [stream] "
            "in rep 1 (the replay bundle contains rep 0's run)"
        )


class TestOutOfEnvelopeAggregate:
    def test_every_env_out_of_envelope_labels_the_aggregate(self) -> None:
        """The robot is the same in every env, so the whole seed is out of envelope."""
        per_env = [
            _result("error", error="no route", error_kind="robot_out_of_envelope"),
            _result("error", error="no route", error_kind="robot_out_of_envelope"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.error_kind == "robot_out_of_envelope"


class TestAggregateErrorKind:
    @pytest.mark.parametrize(
        ("kinds", "expected"),
        [
            (["infrastructure", "robot_refused"], "robot_refused"),
            (["robot_out_of_envelope", "infrastructure"], "robot_out_of_envelope"),
            (["infrastructure", "config"], "config"),
            (["gates_inconclusive", "config"], "config"),
            (["gates_inconclusive", "gates_inconclusive"], "gates_inconclusive"),
            (["interrupted", "interrupted"], "interrupted"),
            (["interrupted", "infrastructure"], "infrastructure"),
        ],
    )
    def test_a_fault_of_the_robot_names_an_aggregate_of_mixed_errors(
        self, kinds: list[ErrorKind], expected: ErrorKind
    ) -> None:
        per_env = [_result("error", error=f"env error {k}", error_kind=k) for k in kinds]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.error_kind == expected

    def test_a_passing_env_does_not_change_an_error_kind(self) -> None:
        per_env = [
            _result("passed", gates=[("goal_reached", P)]),
            _result("error", error="Robot spawn failed", error_kind="robot_refused"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.error_kind == "robot_refused"

    def test_every_env_out_of_setup_budget_is_a_setup_timeout(self) -> None:
        per_env = [
            _result("timeout", error="Wall-clock budget exhausted", error_kind="setup_timeout")
            for _ in range(2)
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "timeout"
        assert agg.error_kind == "setup_timeout"

    def test_a_drive_timeout_beside_a_setup_timeout_is_a_drive_timeout(self) -> None:
        """A drive that ran out of time is a verdict about the robot, which the report keeps."""
        per_env = [
            _result("timeout", error="Wall-clock budget exhausted", error_kind="setup_timeout"),
            _result("timeout", goal=False, gates=None, nav_status="timeout"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "timeout"
        assert agg.error_kind is None

    def test_an_error_beside_a_setup_timeout_names_the_error(self) -> None:
        per_env = [
            _result("timeout", error="Wall-clock budget exhausted", error_kind="setup_timeout"),
            _result("error", error="engine_exited: gzserver exited"),
        ]
        agg = aggregate_worst_of_n(per_env, seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.error_kind == "infrastructure"

    def test_no_env_results_is_an_infrastructure_error(self) -> None:
        agg = aggregate_worst_of_n([], seed_id="s1", engine="isaac")
        assert agg.status == "error"
        assert agg.error_kind == "infrastructure"


class TestRepeatedStart:
    """The aggregate names a repeated engine start of any of its runs."""

    def test_one_run_with_a_restart_reason_marks_the_aggregate(self) -> None:
        repeated = _result("passed", gates=[("collisions", P)])
        repeated.restart_reason = "The engine was restarted."
        per_env = [_result("passed", gates=[("collisions", P)]), repeated]

        aggregate = aggregate_worst_of_n(per_env, seed_id="wh_nav_adv_001", engine="isaac")

        assert aggregate.restart_reason == "The engine was restarted."

    def test_runs_on_their_first_start_leave_it_unset(self) -> None:
        per_env = [_result("passed", gates=[("collisions", P)]) for _ in range(2)]

        aggregate = aggregate_worst_of_n(per_env, seed_id="wh_nav_adv_001", engine="isaac")

        assert aggregate.restart_reason is None
