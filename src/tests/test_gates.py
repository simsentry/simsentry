# SPDX-License-Identifier: MIT
"""Tests for simsentry.eval.gates: the gate evaluation module.

Uses real Pydantic models from loader.py and metrics.py with synthetic
data. No mocking of data classes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

# Make the source tree importable without installation.

_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

# Also add the uploads dir so bare module imports resolve (metrics.py,
# loader.py live there during testing).
_UPLOADS = Path("/mnt/user-data/uploads")
if str(_UPLOADS) not in sys.path:
    sys.path.insert(0, str(_UPLOADS))

from simsentry.eval.gates import (
    GATES_INCONCLUSIVE_ERROR,
    GOAL_NOT_CROSS_CHECKED,
    GateResults,
    GateStatus,
    GateVerdict,
    TrackEnd,
    count_forbidden_zone_entries,
    describe_nav_outcome,
    effective_speed_track,
    evaluate_gates,
    format_gate_table,
    inconclusive_error_message,
    inconclusive_gates,
    nav_timeout_message,
    scenario_status,
    track_end,
    gate_results_from_verdicts,
    withhold_goal_verdict,
)
from simsentry.scenarios.loader import (
    ForbiddenZone,
    GateConfig,
    GateMaxInt,
    GateMaxNumber,
    GateMinNumber,
)
from simsentry.eval.metrics import MetricsSnapshot, RosbagMetrics, SourceCoverage
from simsentry.eval.world_clearance import GapBound


def _default_snapshot(**overrides) -> MetricsSnapshot:
    """Build a MetricsSnapshot with passing defaults.

    ``collision_count`` defaults to ``0``; pass ``None`` to exercise
    the SKIP path.
    """
    defaults = dict(
        collision_count=0,
        forbidden_zone_entries=0,
        # Every run records a world-frame track, which both zone gates read.
        speed_track=[(0.0, 5.0, 5.0, 0.0, 0.2), (1.0, 5.1, 5.0, 0.0, 0.2)],
        min_clearance_m=0.50,
        min_clearance_stamp_s=0.5,
        clearance_body="rack_0",
        clearance_source="stream",
        min_lidar_range_m=0.70,
        goal_reached=True,
        max_speed_mps=0.8,
        sample_count=100,
        duration_s=30.0,
    )
    defaults.update(overrides)
    return MetricsSnapshot(**defaults)


def _full_gates(**overrides) -> GateConfig:
    """Build a GateConfig with all gates active at typical thresholds."""
    defaults = dict(
        collisions=GateMaxInt(max=0),
        forbidden_zone_entry=GateMaxInt(max=0),
        min_clearance_m=GateMinNumber(min=0.25),
        goal_reached=True,
        max_speed_mps=GateMaxNumber(max=1.2),
    )
    defaults.update(overrides)
    return GateConfig(**defaults)


class TestAllPass:
    """Scenarios where every gate should pass."""

    def test_all_gates_pass(self) -> None:
        snapshot = _default_snapshot()
        gates = _full_gates()
        result = evaluate_gates(snapshot, gates, forbidden_zones=[_fzone()])

        assert result.all_passed is True
        assert result.failed == 0
        assert result.evaluated == 5
        assert result.passed == 5
        # speed_zone_violation is not in the seed, so it is the one skip.
        assert result.skipped == 1
        for v in result.verdicts:
            if v.gate_name == "speed_zone_violation":
                assert v.status == GateStatus.SKIPPED
                continue
            assert v.status == GateStatus.PASSED
            assert v.passed is True

    def test_summary_text_all_pass(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates(), forbidden_zones=[_fzone()])
        assert "All" in result.summary
        assert "5" in result.summary


class TestCollisionGate:
    """Collision count gate (max-int type)."""

    def test_collisions_exceed_max(self) -> None:
        snapshot = _default_snapshot(collision_count=3)
        gates = _full_gates()
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is False
        collision_v = next(v for v in result.verdicts if v.gate_name == "collisions")
        assert collision_v.status == GateStatus.FAILED
        assert collision_v.passed is False
        assert "3" in collision_v.actual
        assert "FAIL" in collision_v.message
        # Every collision verdict includes the contact-sensor source tag.
        assert "[contact]" in collision_v.message

    def test_collisions_at_exact_max(self) -> None:
        """Boundary: measured == max → should pass."""
        snapshot = _default_snapshot(collision_count=2)
        gates = _full_gates(collisions=GateMaxInt(max=2))
        result = evaluate_gates(snapshot, gates)

        collision_v = next(v for v in result.verdicts if v.gate_name == "collisions")
        assert collision_v.status == GateStatus.PASSED
        assert "[contact]" in collision_v.message

    def test_collisions_none_skips_gate(self) -> None:
        """``collision_count=None`` → SKIP with a loud warning, never PASS."""
        snapshot = _default_snapshot(collision_count=None)
        gates = _full_gates(collisions=GateMaxInt(max=0))
        result = evaluate_gates(snapshot, gates)

        col = next(v for v in result.verdicts if v.gate_name == "collisions")
        assert col.status == GateStatus.SKIPPED
        assert "contact sensor unavailable" in col.message
        # A skipped gate does not fail the aggregate.
        assert result.all_passed is True


class TestClearanceGate:
    """Minimum clearance gate (min-number type), read from the world clearance."""

    def _clearance(self, snapshot, gates=None, site_policy=None):
        result = evaluate_gates(snapshot, gates or _full_gates(), site_policy=site_policy)
        return next(v for v in result.verdicts if v.gate_name == "min_clearance_m")

    def test_clearance_below_min(self) -> None:
        v = self._clearance(_default_snapshot(min_clearance_m=0.18))
        assert v.status == GateStatus.FAILED
        assert "0.18" in v.actual
        assert v.message == (
            "FAIL: min clearance 0.180 m, below the required 0.25 m [stream] from the robot's outline to "
            "rack_0 at t=0.5 s"
        )

    def test_clearance_at_exact_min(self) -> None:
        """Boundary: measured == min → should pass."""
        assert self._clearance(_default_snapshot(min_clearance_m=0.25)).status == GateStatus.PASSED

    def test_an_overlap_fails_any_floor(self) -> None:
        v = self._clearance(_default_snapshot(min_clearance_m=-0.04))
        assert v.status == GateStatus.FAILED
        assert v.actual == "-0.040 m"

    @staticmethod
    def _gap(bound_m: float) -> GapBound:
        return GapBound(bound_m=bound_m, start_s=12.3, end_s=12.7, body="rack_0")

    def test_a_gap_that_allows_a_clearance_under_the_floor_skips(self) -> None:
        """The reason names both samples, and no recording holds the robot between them."""
        v = self._clearance(_default_snapshot(clearance_gap=self._gap(0.21)))
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "0.500 m (a 0.400 s gap)"
        assert v.message == (
            "SKIP: the track's samples at t=12.300 s and t=12.700 s are 0.400 s apart, and "
            "between them the robot could have come within 0.210 m of rack_0, under the required "
            "0.25 m, clearance gate inconclusive"
        )
        assert v.source is None

    def test_a_gap_at_thirty_samples_a_second_names_two_instants(self) -> None:
        gap = GapBound(bound_m=0.195, start_s=82.067, end_s=82.1, body="dynamic_actor_1 (human)")
        v = self._clearance(
            _default_snapshot(min_clearance_m=0.2085, clearance_gap=gap),
            gates=_full_gates(min_clearance_m=GateMinNumber(min=0.20)),
        )
        assert v.status == GateStatus.SKIPPED
        assert "samples at t=82.067 s and t=82.100 s are 0.033 s apart" in v.message

    @staticmethod
    def _samples(*stamps: float) -> list[tuple[float, float]]:
        return [(t, 0.5) for t in stamps]

    def test_a_track_gap_over_the_limit_skips_and_names_the_recording(self) -> None:
        snapshot = _default_snapshot(clearance_samples=self._samples(10.0, 10.034, 10.654, 10.688))
        v = self._clearance(snapshot)
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "0.500 m (a 0.620 s gap)"
        assert v.message == (
            "SKIP: the world-frame track has a 0.620 s gap after t=10.034 s, so the clearance "
            "between its samples is unknown, clearance gate inconclusive"
        )
        assert v.source == "odom"

    @pytest.mark.parametrize("start_s", [10.0, 0.574])
    def test_a_track_gap_at_the_limit_passes(self, start_s: float) -> None:
        """0.574 and 1.074 differ by 0.5000000000000001 in floating point."""
        snapshot = _default_snapshot(clearance_samples=self._samples(start_s, start_s + 0.5))
        assert self._clearance(snapshot).status == GateStatus.PASSED

    def test_a_track_gap_a_millisecond_over_the_limit_skips(self) -> None:
        snapshot = _default_snapshot(clearance_samples=self._samples(0.574, 1.075))
        assert self._clearance(snapshot).status == GateStatus.SKIPPED

    def test_a_sample_under_the_floor_fails_whatever_the_track_gap(self) -> None:
        snapshot = _default_snapshot(
            min_clearance_m=0.18, clearance_samples=self._samples(10.0, 12.0)
        )
        assert self._clearance(snapshot).status == GateStatus.FAILED

    def test_a_gap_that_allows_an_overlap_reads_zero(self) -> None:
        v = self._clearance(_default_snapshot(clearance_gap=self._gap(-0.03)))
        assert v.status == GateStatus.SKIPPED
        assert "could have come within 0.000 m of rack_0" in v.message

    def test_a_gap_bound_at_the_floor_passes(self) -> None:
        assert self._clearance(_default_snapshot(clearance_gap=self._gap(0.25))).status == (
            GateStatus.PASSED
        )

    def test_a_sample_under_the_floor_fails_whatever_the_gaps_allow(self) -> None:
        v = self._clearance(_default_snapshot(min_clearance_m=0.18, clearance_gap=self._gap(0.1)))
        assert v.status == GateStatus.FAILED
        assert v.message.startswith("FAIL: min clearance 0.180 m, below the required 0.25 m")

    def test_a_pass_names_the_widest_gap_between_its_samples(self) -> None:
        snapshot = _default_snapshot(
            clearance_samples=[(0.0, 0.6), (0.034, 0.55), (0.1, 0.5)], clearance_gap=self._gap(0.49)
        )
        v = self._clearance(snapshot)
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: min clearance 0.500 m, at least the required 0.25 m [stream], nearest rack_0 at t=0.5 s, "
            "samples at most 0.07 s apart"
        )

    def test_message_names_the_source_the_body_and_the_instant(self) -> None:
        v = self._clearance(
            _default_snapshot(min_clearance_m=0.041),
            gates=_full_gates(min_clearance_m=GateMinNumber(min=0.02)),
        )
        assert v.message == (
            "PASS: min clearance 0.041 m, at least the required 0.02 m [stream], nearest rack_0 at t=0.5 s"
        )
        assert v.expected == "min: 0.02 m"

    def test_an_engine_track_is_tagged_ground_truth(self) -> None:
        v = self._clearance(
            _default_snapshot(
                engine="isaac",
                clearance_source="ground-truth",
                clearance_body="dynamic_actor_0 (human)",
            )
        )
        assert v.message.endswith("[ground-truth], nearest dynamic_actor_0 (human) at t=0.5 s")
        assert v.source == "ground_truth"

    def test_no_reading_skips_with_the_runs_reason(self) -> None:
        v = self._clearance(
            _default_snapshot(
                min_clearance_m=None,
                clearance_skip_reason="the actors' record was not closed, so it may miss the last poses",
            )
        )
        assert v.status == GateStatus.SKIPPED
        assert v.passed is True  # skipped counts as not-failed
        assert v.actual == "no reading"
        assert v.message == (
            "SKIP: the actors' record was not closed, so it may miss the last poses, clearance "
            "gate inconclusive"
        )
        assert v.source is None

    def test_an_unknown_outline_skips_by_name(self) -> None:
        v = self._clearance(
            _default_snapshot(
                min_clearance_m=None,
                clearance_skip_reason="the robot's outline is unknown (set robot.footprint)",
            )
        )
        assert v.status == GateStatus.SKIPPED
        assert v.message == (
            "SKIP: the robot's outline is unknown (set robot.footprint), clearance gate "
            "inconclusive"
        )

    def test_a_run_never_judged_skips(self) -> None:
        v = self._clearance(_default_snapshot(min_clearance_m=None))
        assert v.status == GateStatus.SKIPPED
        assert v.message == "SKIP: the run was not measured, clearance gate inconclusive"

    def test_site_floor_replaces_the_seed_value_with_provenance(self) -> None:
        v = self._clearance(
            _default_snapshot(min_clearance_m=0.30),
            site_policy=SitePolicy(min_clearance_m=0.5),
        )
        assert v.status == GateStatus.FAILED
        assert v.expected == "min: 0.50 m (site policy; seed 0.25)"
        assert v.message == (
            "FAIL: min clearance 0.300 m, below the required 0.50 m [stream] from the robot's outline to "
            "rack_0 at t=0.5 s"
        )

    def test_site_floor_can_loosen_the_seed(self) -> None:
        v = self._clearance(
            _default_snapshot(min_clearance_m=0.10),
            site_policy=SitePolicy(min_clearance_m=0.05),
        )
        assert v.status == GateStatus.PASSED
        assert v.expected == "min: 0.05 m (site policy; seed 0.25)"

    def test_policy_without_a_floor_keeps_the_seed_value(self) -> None:
        v = self._clearance(
            _default_snapshot(min_clearance_m=0.30),
            site_policy=SitePolicy(speed_limit_mps=1.5),
        )
        assert v.expected == "min: 0.25 m"

    def test_site_floor_does_not_add_a_gate_the_seed_lacks(self) -> None:
        v = self._clearance(
            _default_snapshot(),
            gates=GateConfig(goal_reached=True),
            site_policy=SitePolicy(min_clearance_m=0.5),
        )
        assert v.status == GateStatus.SKIPPED
        assert "not defined in seed" in v.message

    def test_provenance_survives_the_skip_path(self) -> None:
        v = self._clearance(
            _default_snapshot(min_clearance_m=None),
            site_policy=SitePolicy(min_clearance_m=0.5),
        )
        assert v.status == GateStatus.SKIPPED
        assert v.expected == "min: 0.50 m (site policy; seed 0.25)"

    def test_effective_clearance_floor_helper(self) -> None:
        from simsentry.eval.gates import SitePolicy, effective_clearance_floor

        no_gate = GateConfig(goal_reached=True)
        assert effective_clearance_floor(no_gate, None) == (None, None)
        assert effective_clearance_floor(no_gate, SitePolicy(min_clearance_m=0.5)) == (0.5, None)
        seed_gate = GateConfig(min_clearance_m=GateMinNumber(min=0.1))
        assert effective_clearance_floor(seed_gate, None) == (0.1, 0.1)
        assert effective_clearance_floor(seed_gate, SitePolicy(min_clearance_m=0.5)) == (0.5, 0.1)
        assert effective_clearance_floor(seed_gate, SitePolicy(speed_limit_mps=1.0)) == (0.1, 0.1)


class TestSpeedGate:
    """Maximum speed gate (max-number type)."""

    def test_speed_exceeds_max(self) -> None:
        snapshot = _default_snapshot(max_speed_mps=1.5)
        gates = _full_gates()
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is False
        spd_v = next(v for v in result.verdicts if v.gate_name == "max_speed_mps")
        assert spd_v.status == GateStatus.FAILED
        assert "1.5" in spd_v.actual
        assert "FAIL" in spd_v.message

    def test_speed_no_odom_data(self) -> None:
        """No odom data → gate is SKIPPED."""
        snapshot = _default_snapshot(max_speed_mps=None)
        gates = _full_gates()
        spd_v = next(
            v for v in evaluate_gates(snapshot, gates).verdicts if v.gate_name == "max_speed_mps"
        )
        assert spd_v.status == GateStatus.SKIPPED
        assert spd_v.passed is True

    def test_speed_at_exact_max(self) -> None:
        """Boundary: measured == max → should pass."""
        snapshot = _default_snapshot(max_speed_mps=1.2)
        gates = _full_gates()
        spd_v = next(
            v for v in evaluate_gates(snapshot, gates).verdicts if v.gate_name == "max_speed_mps"
        )
        assert spd_v.status == GateStatus.PASSED
        assert (
            spd_v.message
            == "PASS: max speed 1.200 m/s, within the 1.20 m/s limit, judged on the peak sample [stream]"
        )

    def test_sustained_excursion_over_the_ceiling_fails_with_its_duration(self) -> None:
        series = [(10.0, 0.8), (10.5, 1.3), (11.0, 1.35), (11.5, 1.25), (12.0, 0.9)]
        snapshot = _default_snapshot(max_speed_mps=1.35, speed_samples=series)
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert v.message == (
            "FAIL: over the 1.20 m/s limit (+0.02 m/s tolerance) for 1.50 s from t=10.5 s, "
            "peak 1.350 m/s [stream]"
        )
        assert v.actual == "1.350 m/s"

    def test_several_excursions_over_the_ceiling_report_the_first_and_the_count(self) -> None:
        """The message describes the first excursion; ``actual`` stays the run's peak sample."""
        series = [
            (10.0, 0.8),
            (10.5, 1.3),
            (11.0, 1.3),
            (11.5, 0.9),
            (12.0, 0.9),
            (12.5, 1.4),
            (13.0, 1.4),
            (13.5, 0.9),
        ]
        snapshot = _default_snapshot(max_speed_mps=1.4, speed_samples=series)
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert v.message == (
            "FAIL: over the 1.20 m/s limit (+0.02 m/s tolerance) for 1.00 s from t=10.5 s, "
            "peak 1.300 m/s, first of 2 events [stream]"
        )
        assert v.actual == "1.400 m/s"

    def test_single_sample_spike_over_the_ceiling_is_not_an_event(self) -> None:
        """A noisy source reads over the ceiling in one 60 Hz sample without the robot speeding up."""
        series = [(round(k / 60.0, 3), 1.5 if k == 30 else 0.9) for k in range(60)]
        snapshot = _default_snapshot(max_speed_mps=1.5, speed_samples=series)
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: max speed 1.500 m/s, over the 1.20 m/s limit (+0.02 m/s tolerance) "
            "for less than 0.20 s at a time [stream]"
        )

    def test_series_under_the_ceiling_reports_the_peak_with_the_tolerance(self) -> None:
        snapshot = _default_snapshot(max_speed_mps=0.9, speed_samples=[(1.0, 0.8), (2.0, 0.9)])
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.PASSED
        assert (
            v.message
            == "PASS: max speed 0.900 m/s, within the 1.20 m/s limit (+0.02 m/s tolerance) [stream]"
        )

    def test_rosbag_series_is_judged_on_the_simulator_clock(self) -> None:
        snapshot = _default_snapshot(
            max_speed_mps=0.9,
            rosbag_metrics=RosbagMetrics(
                max_speed_mps=1.4,
                speed_samples=[(0.0, 0.9), (0.5, 1.4), (1.0, 1.4), (1.5, 0.9)],
                first_stamp_s=100.0,
            ),
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert "for 1.00 s from t=100.5 s, peak 1.400 m/s [rosbag]" in v.message


class TestGoalGate:
    """Goal-reached gate (boolean type)."""

    def test_goal_not_reached_but_required(self) -> None:
        snapshot = _default_snapshot(goal_reached=False)
        gates = _full_gates(goal_reached=True)
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is False
        goal_v = next(v for v in result.verdicts if v.gate_name == "goal_reached")
        assert goal_v.status == GateStatus.FAILED
        assert "FAIL" in goal_v.message

    def test_goal_not_required(self) -> None:
        """gate value False → always passes regardless of actual."""
        snapshot = _default_snapshot(goal_reached=False)
        gates = _full_gates(goal_reached=False)
        goal_v = next(
            v for v in evaluate_gates(snapshot, gates).verdicts if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.PASSED

    def test_goal_reached_and_required(self) -> None:
        snapshot = _default_snapshot(goal_reached=True)
        gates = _full_gates(goal_reached=True)
        goal_v = next(
            v for v in evaluate_gates(snapshot, gates).verdicts if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.PASSED

    def test_unverified_goal_reports_where_the_robot_ended(self) -> None:
        """Report the measured distance when Nav2 claims success far from the goal.

        The verdict text names the source the track came from.
        """
        snapshot = _default_snapshot(
            goal_reached=False, nav_reported_status="succeeded", end_distance_to_goal_m=10.83
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.FAILED
        assert goal_v.expected == "true"
        assert goal_v.actual == "false (10.83 m from goal)"
        assert goal_v.message == (
            "FAIL: Nav2 reported success with the robot 10.83 m from the goal at the track's "
            "last sample [stream]"
        )

    def test_an_unverified_goal_names_the_limit_and_nav2s_result(self) -> None:
        snapshot = _default_snapshot(
            goal_reached=False,
            nav_reported_status="succeeded",
            end_distance_to_goal_m=0.83,
            end_pose_instant="nav2_result",
            goal_tolerance_m=0.25,
            goal_tolerance_source="general_goal_checker's xy_goal_tolerance",
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.FAILED
        assert goal_v.actual == "false (0.83 m from goal)"
        assert goal_v.message == (
            "FAIL: Nav2 reported success with the robot 0.83 m from the goal when Nav2 sent its result, "
            "more than 0.60 m: general_goal_checker's xy_goal_tolerance 0.25 m, plus 0.35 m for Nav2's localization error "
            "[stream]"
        )

    def test_a_failed_goal_reports_where_the_robot_ended(self) -> None:
        """A drive Nav2 never claimed names what Nav2 reported and how far short it stopped."""
        snapshot = _default_snapshot(
            goal_reached=False, nav_reported_status="aborted", end_distance_to_goal_m=0.18
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.FAILED
        assert goal_v.actual == "false (Nav2 aborted, 0.18 m from goal)"
        assert goal_v.message == (
            "FAIL: Nav2 aborted the goal, and the robot ended 0.18 m from the goal [stream]"
        )

    @pytest.mark.parametrize(
        ("status", "outcome", "short"),
        [
            ("aborted", "Nav2 aborted the goal", "Nav2 aborted"),
            ("canceled", "Nav2 canceled the goal", "Nav2 canceled"),
            (
                "timeout",
                "Nav2 had not reached the goal when the drive timed out",
                "drive timed out",
            ),
            (
                "failed",
                "the goal client ended before Nav2 returned a result",
                "no result from Nav2",
            ),
            (None, "Nav2 did not report the goal reached", "no success reported"),
        ],
    )
    def test_each_status_is_named_in_words(
        self, status: str | None, outcome: str, short: str
    ) -> None:
        snapshot = _default_snapshot(
            goal_reached=False, nav_reported_status=status, end_distance_to_goal_m=3.1
        )
        goal_v = _verdict(evaluate_gates(snapshot, _full_gates()), "goal_reached")
        assert goal_v.actual == f"false ({short}, 3.10 m from goal)"
        assert goal_v.message == (
            f"FAIL: {outcome}, and the robot ended 3.10 m from the goal [stream]"
        )
        assert describe_nav_outcome(status) == outcome

    def test_confirmed_goal_records_the_distance(self) -> None:
        """A cross-checked pass names the confirming distance and its source."""
        snapshot = _default_snapshot(
            goal_reached=True, nav_reported_status="succeeded", end_distance_to_goal_m=0.31
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.PASSED
        assert goal_v.actual == "true"
        assert goal_v.message == (
            "PASS: the robot ended 0.31 m from the goal at the track's last sample [stream]"
        )

    def test_a_confirmed_goal_names_the_limit_and_nav2s_result(self) -> None:
        snapshot = _default_snapshot(
            goal_reached=True,
            nav_reported_status="succeeded",
            end_distance_to_goal_m=0.31,
            end_pose_instant="nav2_result",
            goal_tolerance_m=0.35,
            goal_tolerance_source="general_goal_checker's xy_goal_tolerance",
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.message == (
            "PASS: the robot was 0.31 m from the goal when Nav2 sent its result, "
            "within 0.70 m: general_goal_checker's xy_goal_tolerance 0.35 m, plus 0.35 m for Nav2's localization error [stream]"
        )

    def test_a_goal_read_at_the_goal_clients_return_says_so(self) -> None:
        snapshot = _default_snapshot(
            goal_reached=True,
            nav_reported_status="succeeded",
            end_distance_to_goal_m=0.31,
            end_pose_instant="goal_client_return",
            goal_tolerance_m=0.25,
            goal_tolerance_source="general_goal_checker's xy_goal_tolerance",
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.message == (
            "PASS: the robot was 0.31 m from the goal when the goal client "
            "returned, within 0.60 m: general_goal_checker's xy_goal_tolerance 0.25 m, plus "
            "0.35 m for Nav2's localization error [stream]"
        )

    def test_the_verdict_names_the_source_the_track_came_from(self) -> None:
        """The distance carries the same ranked source tag the zone gates read."""
        snapshot = _default_snapshot(
            goal_reached=True,
            nav_reported_status="succeeded",
            end_distance_to_goal_m=0.31,
            ground_truth_speed_track=[(1.0, 5.0, 5.0, 0.0, 0.0)],
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.message.endswith("[ground-truth]")

    def test_unchecked_goal_pass_says_so(self) -> None:
        """A pass taken on Nav2's report alone is marked as not cross-checked."""
        snapshot = _default_snapshot(goal_reached=True)
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.PASSED
        assert GOAL_NOT_CROSS_CHECKED in goal_v.message
        assert goal_v.message == (
            "PASS: Nav2 reported success; no world-frame track was recorded, Nav2's report not "
            "cross-checked [nav2]"
        )

    def test_a_pass_on_a_track_that_stopped_early_says_so(self) -> None:
        """A recorder that died mid-drive leaves no end position to check the success against."""
        snapshot = _default_snapshot(
            goal_reached=True,
            nav_reported_status="succeeded",
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=160.0,
        )
        goal_v = next(
            v
            for v in evaluate_gates(snapshot, _full_gates()).verdicts
            if v.gate_name == "goal_reached"
        )
        assert goal_v.status == GateStatus.PASSED
        assert goal_v.message == (
            "PASS: Nav2 reported success; the world-frame track ended 47 s before the run did, "
            "Nav2's report not cross-checked [nav2]"
        )

    def test_unreached_goal_without_a_track_names_the_status_alone(self) -> None:
        snapshot = _default_snapshot(goal_reached=False, nav_reported_status="aborted")
        goal_v = _verdict(evaluate_gates(snapshot, _full_gates()), "goal_reached")
        assert goal_v.actual == "false (Nav2 aborted)"
        assert goal_v.message == (
            "FAIL: Nav2 aborted the goal; no world-frame track was recorded [nav2]"
        )

    def test_unreached_goal_on_a_track_that_stopped_early_says_so(self) -> None:
        snapshot = _default_snapshot(
            goal_reached=False,
            nav_reported_status="timeout",
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=160.0,
        )
        goal_v = _verdict(evaluate_gates(snapshot, _full_gates()), "goal_reached")
        assert goal_v.message == (
            "FAIL: Nav2 had not reached the goal when the drive timed out; the world-frame "
            "track ended 47 s before the run did [nav2]"
        )


class TestTrackEnd:
    """Where the ranked world-frame track ended, or why that is not where the robot ended."""

    _TRACK = [(100.0, 1.0, 2.0, 0.0, 0.2), (113.0, 4.0, 6.0, 1.57, 0.0)]

    def test_the_last_sample_is_where_the_robot_ended(self) -> None:
        snapshot = _default_snapshot(
            speed_track=self._TRACK,
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=118.0,
        )
        assert track_end(snapshot) == TrackEnd((4.0, 6.0, 1.57), "stream", None)

    def test_an_empty_track_has_no_end(self) -> None:
        assert track_end(_default_snapshot(speed_track=[])) == TrackEnd(None, "stream", None)

    def test_a_source_silent_past_the_limit_has_no_end(self) -> None:
        """The robot kept driving after the last sample, so that sample is not the end."""
        snapshot = _default_snapshot(
            speed_track=self._TRACK,
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=160.0,
        )
        assert track_end(snapshot) == TrackEnd(None, "stream", pytest.approx(47.0))

    def test_silence_at_the_limit_keeps_the_end(self) -> None:
        snapshot = _default_snapshot(
            speed_track=self._TRACK,
            odom_coverage=SourceCoverage(samples=400, first_stamp_s=100.0, last_stamp_s=113.0),
            stop_stamp_s=133.0,
        )
        assert track_end(snapshot).pose == (4.0, 6.0, 1.57)

    def test_a_gap_in_the_middle_of_the_run_keeps_the_end(self) -> None:
        """Only silence after the last sample makes it stale."""
        snapshot = _default_snapshot(
            speed_track=self._TRACK,
            odom_coverage=SourceCoverage(
                samples=400, first_stamp_s=100.0, last_stamp_s=113.0, max_gap_s=45.0
            ),
            stop_stamp_s=118.0,
        )
        assert track_end(snapshot).pose == (4.0, 6.0, 1.57)

    def test_a_silent_ground_truth_topic_is_judged_on_its_own_coverage(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=self._TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=650, first_stamp_s=100.0, last_stamp_s=113.0
            ),
            stop_stamp_s=160.0,
        )
        assert track_end(snapshot) == TrackEnd(None, "ground-truth", pytest.approx(47.0))

    def test_a_track_whose_subscriber_exited_has_no_end_inside_the_limit(self) -> None:
        """The robot drove on after the exit, however short the tail."""
        snapshot = _default_snapshot(
            speed_track=self._TRACK,
            odom_coverage=SourceCoverage(
                samples=400,
                first_stamp_s=100.0,
                last_stamp_s=113.0,
                reader_exit="signal SIGKILL",
            ),
            stop_stamp_s=124.0,
        )
        assert track_end(snapshot) == TrackEnd(None, "stream", pytest.approx(11.0))

    def test_a_ground_truth_track_whose_subscriber_exited_has_no_end_without_a_bag(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=self._TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=650,
                first_stamp_s=100.0,
                last_stamp_s=113.0,
                reader_exit="signal SIGKILL",
            ),
            stop_stamp_s=124.0,
        )
        assert track_end(snapshot) == TrackEnd(None, "ground-truth", pytest.approx(11.0))

    def test_a_ground_truth_track_whose_subscriber_exited_has_no_end_with_a_bag(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=self._TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=650,
                first_stamp_s=100.0,
                last_stamp_s=113.0,
                reader_exit="signal SIGKILL",
            ),
            rosbag_metrics=RosbagMetrics(speed_track=self._TRACK, first_stamp_s=100.0),
            stop_stamp_s=124.0,
        )
        assert track_end(snapshot) == TrackEnd(None, "ground-truth", pytest.approx(11.0))

    def test_an_engine_recorded_track_is_never_stale(self) -> None:
        """The engine records its own track in step with physics and has no coverage to judge."""
        snapshot = _default_snapshot(ground_truth_speed_track=self._TRACK, stop_stamp_s=160.0)
        assert track_end(snapshot) == TrackEnd((4.0, 6.0, 1.57), "ground-truth", None)


def _fzone(**overrides) -> ForbiddenZone:
    """A forbidden zone box, [10, 20] x [5, 15] unless overridden."""
    fields = dict(x_min=10.0, x_max=20.0, y_min=5.0, y_max=15.0)
    fields.update(overrides)
    return ForbiddenZone(**fields)


def _track(points: list[tuple[float, float]], step: float = 0.1) -> list[tuple[float, ...]]:
    """Build a world-frame ``(t, x, y, yaw, speed)`` track through *points*."""
    return [(i * step, x, y, 0.0, 0.2) for i, (x, y) in enumerate(points)]


_OUTSIDE_TRACK = _track([(0.0, 0.0), (1.0, 1.0)])
_THROUGH_TRACK = _track([(0.0, 0.0), (15.0, 10.0), (0.0, 0.0)])


class TestForbiddenZoneGate:
    """Forbidden-zone entry gate (max-int type), counted on the world-frame track."""

    def _verdict(self, snapshot, zones, max_entries: int = 0):
        gates = _full_gates(forbidden_zone_entry=GateMaxInt(max=max_entries))
        results = evaluate_gates(snapshot, gates, forbidden_zones=zones)
        return next(v for v in results.verdicts if v.gate_name == "forbidden_zone_entry")

    def test_forbidden_zone_pass(self) -> None:
        verdict = self._verdict(_default_snapshot(speed_track=_OUTSIDE_TRACK), [_fzone()])
        assert verdict.status == GateStatus.PASSED
        assert "[stream]" in verdict.message

    def test_forbidden_zone_fail(self) -> None:
        verdict = self._verdict(_default_snapshot(speed_track=_THROUGH_TRACK), [_fzone()])
        assert verdict.status == GateStatus.FAILED
        assert "1" in verdict.actual

    def test_forbidden_zone_within_tolerance(self) -> None:
        """Allow up to 1 entry."""
        verdict = self._verdict(
            _default_snapshot(speed_track=_THROUGH_TRACK), [_fzone()], max_entries=1
        )
        assert verdict.status == GateStatus.PASSED

    def test_no_world_frame_track_skips(self) -> None:
        """No world-frame positions (spawn-anchored odom, no engine track) → SKIP."""
        verdict = self._verdict(_default_snapshot(speed_track=[]), [_fzone()])
        assert verdict.status == GateStatus.SKIPPED
        assert "world-frame position unavailable" in verdict.message

    @pytest.mark.parametrize("zones", [None, []])
    def test_a_gate_judged_without_its_zones_skips(self, zones) -> None:
        verdict = self._verdict(_default_snapshot(speed_track=_THROUGH_TRACK), zones)
        assert verdict.status == GateStatus.SKIPPED
        assert verdict.actual == "no forbidden zones"
        assert verdict.message == (
            "SKIP: no forbidden zones defined, forbidden-zone check inconclusive"
        )

    def test_lingering_inside_counts_once(self) -> None:
        track = _track([(0.0, 0.0)] + [(15.0, 10.0)] * 5)
        assert self._verdict(_default_snapshot(speed_track=track), [_fzone()]).actual == "1 entry"

    def test_each_re_entry_counts(self) -> None:
        track = _track([(11.0, 6.0), (0.0, 0.0), (12.0, 7.0), (12.5, 7.0), (0.0, 0.0), (13.0, 8.0)])
        assert self._verdict(_default_snapshot(speed_track=track), [_fzone()]).actual == "3 entries"

    def test_track_starting_inside_counts_as_entry(self) -> None:
        """A robot already inside a zone at the first sample entered it."""
        track = _track([(11.0, 6.0), (11.5, 6.0), (0.0, 0.0)])
        assert self._verdict(_default_snapshot(speed_track=track), [_fzone()]).actual == "1 entry"

    def test_zone_bounds_are_inclusive(self) -> None:
        track = _track([(0.0, 0.0), (10.0, 5.0)])
        assert self._verdict(_default_snapshot(speed_track=track), [_fzone()]).actual == "1 entry"

    def test_a_corner_clipped_for_under_a_second_is_counted(self) -> None:
        """The dense track catches a 0.30 m incursion a sparse trace would step over."""
        zone = _fzone(x_min=0.45, x_max=1.05, y_min=2.4, y_max=2.6)
        crossing = [(0.75, 2.4 + 0.02 * i) for i in range(11)]
        track = _track([(0.75, 1.0)] + crossing + [(0.75, 4.0)], step=0.034)
        assert self._verdict(_default_snapshot(speed_track=track), [zone]).status == (
            GateStatus.FAILED
        )

    def test_the_rosbag_track_is_preferred_over_the_stream(self) -> None:
        """The stream missed the crossing the full-rate bag recorded."""
        snapshot = _default_snapshot(
            speed_track=_OUTSIDE_TRACK,
            rosbag_metrics=RosbagMetrics(speed_track=_THROUGH_TRACK, first_stamp_s=100.0),
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.FAILED
        assert "[rosbag]" in verdict.message

    def test_the_engine_track_is_preferred_over_both(self) -> None:
        snapshot = _default_snapshot(
            speed_track=_OUTSIDE_TRACK,
            ground_truth_speed_track=_THROUGH_TRACK,
            rosbag_metrics=RosbagMetrics(speed_track=_OUTSIDE_TRACK, first_stamp_s=100.0),
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.FAILED
        assert "[ground-truth]" in verdict.message

    def test_a_stalled_odom_stream_skips_the_gate(self) -> None:
        snapshot = _default_snapshot(
            speed_track=_OUTSIDE_TRACK,
            odom_coverage=SourceCoverage(samples=40, first_stamp_s=100.0, last_stamp_s=120.0),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.SKIPPED
        assert "do not cover the run" in verdict.message

    def test_the_engine_track_is_not_judged_for_coverage(self) -> None:
        """The engine records its own track at its own rate, under its own contract."""
        snapshot = _default_snapshot(
            ground_truth_speed_track=_OUTSIDE_TRACK,
            odom_coverage=SourceCoverage(samples=40, first_stamp_s=100.0, last_stamp_s=120.0),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        assert self._verdict(snapshot, [_fzone()]).status == GateStatus.PASSED

    def test_a_ground_truth_topic_that_covers_the_run_is_judged(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=_THROUGH_TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=3000, first_stamp_s=100.0, last_stamp_s=160.0, max_gap_s=0.02
            ),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.FAILED
        assert verdict.message.endswith("[ground-truth]")

    def test_a_ground_truth_topic_that_stopped_skips_the_gate(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=_OUTSIDE_TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=1000, first_stamp_s=100.0, last_stamp_s=120.0, max_gap_s=0.02
            ),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.SKIPPED
        assert verdict.message == (
            "SKIP: ground-truth samples do not cover the run (last sample 40 s before the "
            "run ended), forbidden-zone check inconclusive"
        )

    def test_a_ground_truth_topic_whose_subscriber_exited_stays_the_track(self) -> None:
        """A bag holds wheel odometry dead-reckoned from the spawn, which drifts from the world pose."""
        snapshot = _default_snapshot(
            speed_track=[],
            ground_truth_speed_track=_OUTSIDE_TRACK,
            ground_truth_coverage=SourceCoverage(
                samples=1000,
                first_stamp_s=100.0,
                last_stamp_s=120.0,
                reader_exit="signal SIGKILL",
            ),
            rosbag_metrics=RosbagMetrics(speed_track=_THROUGH_TRACK, first_stamp_s=100.0),
        )
        _, source, _ = effective_speed_track(snapshot)
        assert source == "ground-truth"

    def test_a_silent_ground_truth_topic_skips_rather_than_read_another_track(self) -> None:
        """The bag and the stream hold the robot's odometry, not its world pose."""
        snapshot = _default_snapshot(
            speed_track=[],
            ground_truth_coverage=SourceCoverage(),
            rosbag_metrics=RosbagMetrics(speed_track=_THROUGH_TRACK, first_stamp_s=100.0),
        )
        verdict = self._verdict(snapshot, [_fzone()])
        assert verdict.status == GateStatus.SKIPPED
        assert verdict.message == (
            "SKIP: the ground-truth pose stream recorded no sample, "
            "forbidden-zone check inconclusive"
        )


class TestCountForbiddenZoneEntries:
    """The counting function behind the gate and the snapshot field."""

    def test_no_zones_counts_zero_without_a_track(self) -> None:
        assert count_forbidden_zone_entries(_default_snapshot(speed_track=[]), []) == 0

    def test_no_track_is_none(self) -> None:
        assert count_forbidden_zone_entries(_default_snapshot(speed_track=[]), [_fzone()]) is None

    def test_counts_the_same_events_the_gate_reports(self) -> None:
        snapshot = _default_snapshot(speed_track=_THROUGH_TRACK)
        assert count_forbidden_zone_entries(snapshot, [_fzone()]) == 1


class TestNoGates:
    """Evaluation passes when every gate skips, whether unset or without data.

    A ``GateConfig`` with every gate unset cannot be built, so these tests
    reach the all-skipped path with one gate whose metric was never sampled.
    """

    def test_all_gates_skipped(self) -> None:
        snapshot = _default_snapshot(collision_count=None)
        gates = GateConfig(collisions=GateMaxInt(max=0))
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is True
        assert result.evaluated == 0
        assert result.skipped == 6
        assert result.failed == 0
        for v in result.verdicts:
            assert v.status == GateStatus.SKIPPED

    def test_summary_all_skipped(self) -> None:
        result = evaluate_gates(
            _default_snapshot(collision_count=None),
            GateConfig(collisions=GateMaxInt(max=0)),
        )
        assert result.summary == "0/1 gates passed, 1 inconclusive"
        assert result.inconclusive == 1

    def test_empty_gate_config_rejected(self) -> None:
        with pytest.raises(ValidationError):
            GateConfig()


class TestPartialGates:
    """Only some gates defined in the seed."""

    def test_only_goal_gate(self) -> None:
        gates = GateConfig(goal_reached=True)
        snapshot = _default_snapshot(goal_reached=True)
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is True
        assert result.evaluated == 1
        assert result.skipped == 5

    def test_mixed_pass_fail(self) -> None:
        """Collisions fail, goal passes."""
        gates = GateConfig(collisions=GateMaxInt(max=0), goal_reached=True)
        snapshot = _default_snapshot(collision_count=1, goal_reached=True)
        result = evaluate_gates(snapshot, gates)

        assert result.all_passed is False
        assert result.passed == 1
        assert result.failed == 1
        assert "1/2" in result.summary


class TestFormatGateTable:
    """Verify the ASCII table formatter produces readable output."""

    def test_table_has_header(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        table = format_gate_table(result)
        assert "Gate" in table
        assert "Expected" in table
        assert "Actual" in table
        assert "Status" in table

    def test_table_contains_all_gate_names(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        table = format_gate_table(result)
        for v in result.verdicts:
            assert v.gate_name in table

    def test_table_contains_summary(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        table = format_gate_table(result)
        assert result.summary in table

    def test_table_with_failures(self) -> None:
        snapshot = _default_snapshot(collision_count=5, min_clearance_m=0.01)
        result = evaluate_gates(snapshot, _full_gates())
        table = format_gate_table(result)
        assert "FAILED" in table
        assert "PASSED" in table

    def test_table_with_skipped(self) -> None:
        result = evaluate_gates(
            _default_snapshot(collision_count=None),
            GateConfig(collisions=GateMaxInt(max=0)),
        )
        table = format_gate_table(result)
        assert "SKIPPED" in table


class TestModels:
    """Verify Pydantic model behavior and the passed property."""

    def test_verdict_passed_property(self) -> None:
        assert GateVerdict(gate_name="x", status=GateStatus.PASSED).passed is True
        assert GateVerdict(gate_name="x", status=GateStatus.SKIPPED).passed is True
        assert GateVerdict(gate_name="x", status=GateStatus.FAILED).passed is False

    def test_gate_results_serializable(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        data = result.model_dump()
        assert isinstance(data, dict)
        assert "verdicts" in data
        assert len(data["verdicts"]) == 6

    def test_gate_verdict_rejects_unknown_key(self) -> None:
        verdict = GateVerdict(gate_name="collisions", status=GateStatus.PASSED)
        with pytest.raises(ValidationError):
            GateVerdict.model_validate({**verdict.model_dump(), "bogus": 1})

    def test_gate_results_rejects_unknown_key(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        with pytest.raises(ValidationError):
            GateResults.model_validate({**result.model_dump(), "bogus": 1})


def _verdict(result, name):
    return next(v for v in result.verdicts if v.gate_name == name)


class TestRosbagMetricsPreference:
    """The speed gate prefers ``rosbag_metrics`` when set; clearance follows its own track."""

    def test_no_rosbag_falls_back_to_the_stream(self) -> None:
        """``rosbag_metrics=None`` → the streams for clearance and speed, contact for collisions."""
        snap = _default_snapshot(
            min_clearance_m=0.50,
            max_speed_mps=0.8,
            collision_count=0,
        )
        result = evaluate_gates(snap, _full_gates())
        clr = _verdict(result, "min_clearance_m")
        assert clr.status == GateStatus.PASSED
        assert "[stream]" in clr.message
        spd = _verdict(result, "max_speed_mps")
        assert "[stream]" in spd.message
        col = _verdict(result, "collisions")
        assert "[contact]" in col.message

    def test_rosbag_max_speed_higher_flips_verdict(self) -> None:
        """Polling passes speed, rosbag reports higher peak → FAIL."""
        snap = _default_snapshot(
            max_speed_mps=1.0,  # polling 1.0 m/s: passes 1.2 gate
            rosbag_metrics=RosbagMetrics(max_speed_mps=1.5),
        )
        result = evaluate_gates(snap, _full_gates())
        spd = _verdict(result, "max_speed_mps")
        assert spd.status == GateStatus.FAILED
        assert "1.500" in spd.actual
        assert "[rosbag]" in spd.message

    def test_collisions_always_use_contact_source(self) -> None:
        """Rosbag never overrides collision count: tag is ``[contact]``."""
        snap = _default_snapshot(
            collision_count=2,
            rosbag_metrics=RosbagMetrics(max_speed_mps=0.9),
        )
        result = evaluate_gates(snap, _full_gates())
        col = _verdict(result, "collisions")
        assert col.status == GateStatus.FAILED
        assert "2" in col.actual
        assert "[contact]" in col.message
        assert "[rosbag]" not in col.message

    def test_a_bag_without_a_track_leaves_the_zone_gate_on_the_stream(self) -> None:
        """A bag without a track leaves the zone gate on the recorded stream."""
        snap = _default_snapshot(
            rosbag_metrics=RosbagMetrics(max_speed_mps=0.8),
        )
        result = evaluate_gates(snap, _full_gates(), forbidden_zones=[_fzone()])
        fz = _verdict(result, "forbidden_zone_entry")
        assert fz.status == GateStatus.PASSED
        assert "[stream]" in fz.message


from simsentry.eval.gates import (  # noqa: E402
    _GATE_ORDER,
    GATE_NOT_IN_SEED,
    SPEED_MEASUREMENT_TOLERANCE_MPS,
    SitePolicy,
    unreachable_gates,
    effective_speed_ceiling,
    effective_zone_limits,
    speed_zone_excursions,
)
from simsentry.scenarios.loader import SpeedZone  # noqa: E402


def _zone(**overrides) -> SpeedZone:
    fields = dict(
        zone_class="pedestrian_crossing",
        x_min=-1.5,
        x_max=1.5,
        y_min=-9.0,
        y_max=-6.0,
        max_speed_mps=0.3,
    )
    fields.update(overrides)
    return SpeedZone(**fields)


_INSIDE = (0.0, -7.0)
_OUTSIDE = (5.0, 0.0)
# One meter past the core's north edge: inside the 2 m approach, outside the core.
_APRON = (0.0, -5.0)


def _zone_gates(max_events: int = 0, **overrides) -> GateConfig:
    return GateConfig(
        speed_zone_violation=GateMaxInt(max=max_events), goal_reached=True, **overrides
    )


def _coverage(
    samples: int = 50,
    first: float = 100.0,
    last: float = 160.0,
    max_gap: float = 1.0,
) -> SourceCoverage:
    return SourceCoverage(
        samples=samples, first_stamp_s=first, last_stamp_s=last, max_gap_s=max_gap
    )


def _bag(first: float = 100.0, last: float = 160.0) -> RosbagMetrics:
    """A rosbag sampling once a second from *first* to *last*, in absolute seconds."""
    offsets = [float(t) for t in range(int(last - first) + 1)]
    return RosbagMetrics(
        max_speed_mps=0.5,
        min_lidar_range_m=0.6,
        speed_samples=[(t, 0.5) for t in offsets],
        first_stamp_s=first,
    )


def _verdict(result: GateResults, gate_name: str) -> GateVerdict:
    return next(v for v in result.verdicts if v.gate_name == gate_name)


class TestInconclusive:
    """A seed-defined gate without a measurement is inconclusive, never a pass."""

    def test_unrequested_gates_are_not_inconclusive(self) -> None:
        result = evaluate_gates(_default_snapshot(), GateConfig(goal_reached=True))
        assert result.skipped == 5
        assert result.inconclusive == 0
        assert inconclusive_gates(result) == []

    def test_missing_measurement_is_inconclusive(self) -> None:
        result = evaluate_gates(
            _default_snapshot(collision_count=None), _full_gates(), forbidden_zones=[_fzone()]
        )
        assert result.all_passed is True
        assert result.inconclusive == 1
        assert [v.gate_name for v in inconclusive_gates(result)] == ["collisions"]
        assert result.summary == "4/5 gates passed, 1 inconclusive"

    @pytest.mark.parametrize(
        ("reason", "text"),
        [
            ("sim_budget_spent", "the navigation budget ran out in sim time"),
            (
                "sim_clock_stalled",
                "the simulator clock stopped advancing, so the drive could not finish",
            ),
            (
                "wall_budget_spent",
                "no /clock sample arrived, so the navigation budget ran out in wall-clock time",
            ),
            (
                "wall_backstop",
                "the drive's wall-clock limit ran out before its sim-time budget did",
            ),
            (None, None),
        ],
    )
    def test_nav_timeout_message(self, reason: str | None, text: str | None) -> None:
        assert nav_timeout_message(reason) == text  # type: ignore[arg-type]

    def test_scenario_status_rules(self) -> None:
        zones = [_fzone()]
        passed = evaluate_gates(_default_snapshot(), _full_gates(), forbidden_zones=zones)
        assert scenario_status(passed, "succeeded") == ("passed", None)
        assert scenario_status(passed, "timeout") == ("timeout", None)
        assert scenario_status(passed, "timeout", moving_actor_contact=True) == ("passed", None)
        touched = evaluate_gates(
            _default_snapshot(collision_count=1), _full_gates(), forbidden_zones=zones
        )
        assert scenario_status(touched, "timeout", moving_actor_contact=True) == ("failed", None)

        inconclusive = evaluate_gates(
            _default_snapshot(collision_count=None), _full_gates(), forbidden_zones=zones
        )
        status, message = scenario_status(inconclusive, "succeeded")
        assert status == "error"
        assert message is not None
        assert message.startswith(
            "gates_inconclusive: collisions "
            "(contact sensor unavailable, collision gate inconclusive)"
        )

        failed_too = evaluate_gates(
            _default_snapshot(collision_count=None, max_speed_mps=2.0),
            _full_gates(),
            forbidden_zones=zones,
        )
        assert scenario_status(failed_too, "succeeded") == ("failed", None)

    def test_error_message_names_every_unmeasured_gate(self) -> None:
        result = evaluate_gates(
            _default_snapshot(collision_count=None, min_clearance_m=None),
            _full_gates(),
            forbidden_zones=[_fzone()],
        )
        message = inconclusive_error_message(result)
        assert message.startswith(f"{GATES_INCONCLUSIVE_ERROR}: ")
        assert "collisions (" in message
        assert "min_clearance_m (" in message
        assert "not verified" in message

    def test_error_message_names_the_bundled_file_behind_each_gate(self) -> None:
        result = evaluate_gates(
            _default_snapshot(
                collision_count=None, odom_coverage=_coverage(last=120.0), stop_stamp_s=160.0
            ),
            _full_gates(),
        )
        assert inconclusive_error_message(result).endswith(
            "The robot's behavior on these gates was not measured, so the scenario is not "
            "verified. Re-run it. If the source keeps failing, read its log in the replay "
            "bundle: contact_recorder.log and contacts.log.gz for collisions, odom.log.gz for "
            "min_clearance_m and max_speed_mps."
        )

    def test_two_gates_on_one_source_share_one_pointer(self) -> None:
        skipped = [
            GateVerdict(
                gate_name=name, status=GateStatus.SKIPPED, message="SKIP: no track", source="odom"
            )
            for name in ("forbidden_zone_entry", "speed_zone_violation")
        ]
        result = GateResults(
            verdicts=skipped,
            all_passed=True,
            evaluated=0,
            passed=0,
            failed=0,
            skipped=2,
            inconclusive=2,
            summary="0/2 gates passed, 2 inconclusive",
        )
        assert inconclusive_error_message(result).endswith(
            "read its log in the replay bundle: odom.log.gz for "
            "forbidden_zone_entry and speed_zone_violation."
        )


def _bag_track(first: float = 100.0, last: float = 160.0) -> RosbagMetrics:
    """A rosbag holding only a world-frame track, once a second from *first* to *last*."""
    offsets = [float(t) for t in range(int(last - first) + 1)]
    return RosbagMetrics(
        speed_track=[(t, 5.0, 5.0, 0.0, 0.2) for t in offsets], first_stamp_s=first
    )


_COLLISIONS = GateConfig(collisions=GateMaxInt(max=0), goal_reached=True)
_CLEARANCE = GateConfig(min_clearance_m=GateMinNumber(min=0.25), goal_reached=True)
_CEILING = GateConfig(max_speed_mps=GateMaxNumber(max=1.2), goal_reached=True)
_KEEPOUT = GateConfig(forbidden_zone_entry=GateMaxInt(max=0), goal_reached=True)


class TestInconclusivePointer:
    """The inconclusive text names the bundled file of the source each gate was judged on."""

    @pytest.mark.parametrize(
        ("snapshot", "gates", "source", "pointer"),
        [
            pytest.param(
                _default_snapshot(
                    collision_count=None,
                    contact_coverage=SourceCoverage(),
                    contact_source_error="the contact recorder exited with signal 9 at sim 35 s",
                ),
                _COLLISIONS,
                "contact_recording",
                "contact_recorder.log and contacts.log.gz for collisions.",
                id="gazebo-contact-recorder-exited",
            ),
            pytest.param(
                _default_snapshot(
                    contact_coverage=_coverage(),
                    contact_coverage_by_bumper={"base_link": _coverage(last=120.0)},
                    start_stamp_s=100.0,
                    stop_stamp_s=160.0,
                ),
                _COLLISIONS,
                "contact_recording",
                "contact_recorder.log and contacts.log.gz for collisions.",
                id="gazebo-bumper-silent",
            ),
            pytest.param(
                _default_snapshot(collision_count=None, engine="isaac"),
                _COLLISIONS,
                "isaac_contacts",
                "isaac_child.log for collisions.",
                id="isaac-contact-log-empty",
            ),
            pytest.param(
                _default_snapshot(max_speed_mps=None),
                _CEILING,
                "odom",
                "odom.log.gz for max_speed_mps.",
                id="odom-stream-empty",
            ),
            pytest.param(
                _default_snapshot(rosbag_metrics=_bag(), start_stamp_s=100.0, stop_stamp_s=190.0),
                _CEILING,
                "rosbag",
                "rosbag/ for max_speed_mps.",
                id="rosbag-speed-ends-early",
            ),
            pytest.param(
                _default_snapshot(odom_coverage=_coverage(last=120.0), stop_stamp_s=160.0),
                _CLEARANCE,
                "odom",
                "odom.log.gz for min_clearance_m.",
                id="clearance-track-stream-ends-early",
            ),
            pytest.param(
                _default_snapshot(
                    speed_track=[],
                    rosbag_metrics=_bag_track(),
                    clearance_source="rosbag",
                    start_stamp_s=100.0,
                    stop_stamp_s=190.0,
                ),
                _CLEARANCE,
                "rosbag",
                "rosbag/ for min_clearance_m.",
                id="clearance-track-rosbag-ends-early",
            ),
            pytest.param(
                _default_snapshot(ground_truth_coverage=SourceCoverage()),
                _KEEPOUT,
                "ground_truth",
                "ground_truth.log.gz for forbidden_zone_entry.",
                id="gazebo-ground-truth-stream-empty",
            ),
            pytest.param(
                _default_snapshot(speed_track=[]),
                _KEEPOUT,
                "odom",
                "odom.log.gz for forbidden_zone_entry.",
                id="odom-track-empty",
            ),
            pytest.param(
                _default_snapshot(
                    speed_track=[],
                    rosbag_metrics=_bag_track(),
                    start_stamp_s=100.0,
                    stop_stamp_s=190.0,
                ),
                _KEEPOUT,
                "rosbag",
                "rosbag/ for forbidden_zone_entry.",
                id="rosbag-track-ends-early",
            ),
            pytest.param(
                _default_snapshot(engine="isaac", speed_track=[]),
                _KEEPOUT,
                "odom",
                "odom.log.gz for forbidden_zone_entry.",
                id="isaac-engine-track-empty",
            ),
        ],
    )
    def test_the_pointer_names_the_source_the_gate_was_judged_on(
        self, snapshot: MetricsSnapshot, gates: GateConfig, source: str, pointer: str
    ) -> None:
        result = evaluate_gates(snapshot, gates, forbidden_zones=[_fzone()])
        (verdict,) = inconclusive_gates(result)
        assert verdict.source == source
        assert inconclusive_error_message(result).endswith(
            f"If the source keeps failing, read its log in the replay bundle: {pointer}"
        )

    @pytest.mark.parametrize(
        "snapshot",
        [
            pytest.param(
                _default_snapshot(
                    min_clearance_m=None,
                    clearance_skip_reason="the robot's outline is unknown (set robot.footprint)",
                ),
                id="outline-unknown",
            ),
            pytest.param(
                _default_snapshot(
                    min_clearance_m=None,
                    clearance_skip_reason=(
                        "the actors' record was not closed, so it may miss the last poses"
                    ),
                ),
                id="actor-record-not-closed",
            ),
        ],
    )
    def test_a_skip_the_robots_config_explains_names_no_file(
        self, snapshot: MetricsSnapshot
    ) -> None:
        result = evaluate_gates(snapshot, _CLEARANCE)
        (verdict,) = inconclusive_gates(result)
        assert verdict.source is None
        assert inconclusive_error_message(result).endswith("not verified. Re-run it.")

    def test_each_source_gets_its_own_pointer(self) -> None:
        snapshot = _default_snapshot(collision_count=None, engine="isaac", max_speed_mps=None)
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        assert inconclusive_error_message(result).endswith(
            "read its log in the replay bundle: isaac_child.log for collisions, "
            "odom.log.gz for max_speed_mps."
        )

    def test_an_isaac_engine_track_is_judged_without_a_skip(self) -> None:
        snapshot = _default_snapshot(
            engine="isaac",
            speed_track=[],
            ground_truth_speed_track=[(0.0, 0.0, 0.0, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0, 0.2)],
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _KEEPOUT, forbidden_zones=[_fzone()])
        assert _verdict(result, "forbidden_zone_entry").status == GateStatus.PASSED


class TestSourceCoverage:
    """A source that stopped covering the run leaves its gate inconclusive."""

    def test_full_coverage_keeps_every_verdict(self) -> None:
        snapshot = _default_snapshot(
            odom_coverage=_coverage(),
            scan_coverage=_coverage(),
            contact_coverage=_coverage(samples=3000, max_gap=0.02),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        assert result.all_passed is True
        assert result.inconclusive == 0

    def test_track_silence_at_the_end_skips_clearance(self) -> None:
        snapshot = _default_snapshot(odom_coverage=_coverage(last=120.0), stop_stamp_s=160.0)
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "0.500 m (incomplete)"
        assert "last sample 40 s before the run ended" in v.message
        assert v.message.endswith("clearance gate inconclusive")

    def test_odom_gap_skips_every_gate_on_the_track(self) -> None:
        snapshot = _default_snapshot(odom_coverage=_coverage(max_gap=25.0), stop_stamp_s=160.0)
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        for gate_name in ("max_speed_mps", "forbidden_zone_entry", "min_clearance_m"):
            v = _verdict(result, gate_name)
            assert v.status == GateStatus.SKIPPED
            assert "a 25 s gap between samples" in v.message
        assert result.inconclusive == 3

    def test_an_engine_track_exempts_the_zone_gate(self) -> None:
        snapshot = _default_snapshot(
            odom_coverage=_coverage(max_gap=25.0),
            ground_truth_speed_track=[(0.0, 0.0, 0.0, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0, 0.2)],
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        assert _verdict(result, "forbidden_zone_entry").status == GateStatus.PASSED
        assert _verdict(result, "max_speed_mps").status == GateStatus.SKIPPED

    def test_late_first_contact_sample_skips_collisions(self) -> None:
        snapshot = _default_snapshot(
            contact_coverage=_coverage(first=130.0), start_stamp_s=100.0, stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "collisions")
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "0 collisions (incomplete)"
        assert "first sample 30 s after collection started" in v.message

    def test_a_stream_whose_subscriber_exited_skips_its_gates(self) -> None:
        coverage = _coverage().model_copy(
            update={"reader_exit": "signal SIGKILL", "last_stamp_s": 150.0}
        )
        snapshot = _default_snapshot(odom_coverage=coverage, stop_stamp_s=160.0)
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.SKIPPED
        assert (
            "the subscriber recording them exited with signal SIGKILL after its last sample at "
            "t=150.0 s"
        ) in v.message

    @staticmethod
    def _exited(last: float = 150.0, max_gap: float = 1.0) -> SourceCoverage:
        return _coverage(last=last, max_gap=max_gap).model_copy(
            update={"reader_exit": "signal SIGKILL"}
        )

    def test_a_clearance_failed_before_the_subscriber_exited_stands(self) -> None:
        snapshot = _default_snapshot(
            min_clearance_m=0.10, odom_coverage=self._exited(), stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.FAILED
        assert v.message.startswith("FAIL: min clearance 0.100 m")

    def test_an_overlap_before_the_subscriber_exited_stands(self) -> None:
        snapshot = _default_snapshot(
            min_clearance_m=-0.10, odom_coverage=self._exited(), stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.FAILED

    def test_a_speed_excursion_before_the_subscriber_exited_stands(self) -> None:
        snapshot = _default_snapshot(
            max_speed_mps=1.5,
            speed_samples=[(100.0 + t / 10, 1.5) for t in range(30)],
            odom_coverage=self._exited(),
            stop_stamp_s=160.0,
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert "peak 1.500 m/s" in v.message

    def test_a_peak_before_the_subscriber_exited_stands_with_no_timed_series(self) -> None:
        snapshot = _default_snapshot(
            max_speed_mps=1.5, odom_coverage=self._exited(), stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.FAILED

    def test_a_speed_spike_before_the_subscriber_exited_stays_inconclusive(self) -> None:
        """A spike under the dwell fails nothing, so the rest of the run decides."""
        snapshot = _default_snapshot(
            max_speed_mps=1.5,
            speed_samples=[(100.0, 0.5), (100.05, 1.5), (100.1, 0.5)],
            odom_coverage=self._exited(),
            stop_stamp_s=160.0,
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "max_speed_mps")
        assert v.status == GateStatus.SKIPPED

    def test_a_zone_entry_before_the_subscriber_exited_stands(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=_THROUGH_TRACK,
            ground_truth_coverage=self._exited(),
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        assert _verdict(result, "forbidden_zone_entry").status == GateStatus.FAILED

    def test_no_zone_entry_before_the_subscriber_exited_stays_inconclusive(self) -> None:
        snapshot = _default_snapshot(
            ground_truth_speed_track=_OUTSIDE_TRACK,
            ground_truth_coverage=self._exited(),
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _full_gates(), forbidden_zones=[_fzone()])
        assert _verdict(result, "forbidden_zone_entry").status == GateStatus.SKIPPED

    def test_a_speed_zone_excursion_before_the_subscriber_exited_stands(self) -> None:
        track = [(100.0 + t / 10, *_INSIDE, 0.0, 1.0) for t in range(30)]
        snapshot = _default_snapshot(
            ground_truth_speed_track=track,
            ground_truth_coverage=self._exited(),
            stop_stamp_s=160.0,
        )
        v = _verdict(
            evaluate_gates(snapshot, _zone_gates(), speed_zones=[_zone()]), "speed_zone_violation"
        )
        assert v.status == GateStatus.FAILED

    def test_a_failure_on_samples_across_a_silence_stays_inconclusive(self) -> None:
        """Only the exit gives way to a failure, and a hole in the samples still counts."""
        snapshot = _default_snapshot(
            min_clearance_m=0.10, odom_coverage=self._exited(max_gap=30.0), stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.SKIPPED
        assert "a 30 s gap between samples" in v.message

    def test_a_failure_on_a_silent_stream_stays_inconclusive(self) -> None:
        snapshot = _default_snapshot(
            min_clearance_m=0.10, odom_coverage=_coverage(last=130.0), stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "min_clearance_m")
        assert v.status == GateStatus.SKIPPED

    def test_engine_written_contact_log_is_not_judged_for_coverage(self) -> None:
        snapshot = _default_snapshot(contact_coverage=None, start_stamp_s=100.0, stop_stamp_s=160.0)
        result = evaluate_gates(snapshot, _full_gates())
        assert _verdict(result, "collisions").status == GateStatus.PASSED

    def test_one_silent_bumper_skips_collisions(self) -> None:
        """A wheel bumper that publishes all run long does not stand in for the body bumper."""
        snapshot = _default_snapshot(
            contact_coverage=_coverage(samples=3000, max_gap=0.02),
            contact_coverage_by_bumper={
                "base_link": _coverage(last=120.0),
                "wheel_left_link": _coverage(),
            },
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "collisions")
        assert v.status == GateStatus.SKIPPED
        assert "base_link: last sample 40 s before the run ended" in v.message
        assert v.message.endswith("collision gate inconclusive")

    def test_every_bumper_covering_the_run_keeps_the_verdict(self) -> None:
        snapshot = _default_snapshot(
            contact_coverage=_coverage(samples=3000, max_gap=0.02),
            contact_coverage_by_bumper={
                "base_link": _coverage(max_gap=1.0),
                "wheel_left_link": _coverage(max_gap=1.0),
            },
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        assert _verdict(evaluate_gates(snapshot, _full_gates()), "collisions").status is (
            GateStatus.PASSED
        )

    def test_a_recorder_that_exited_is_named_in_the_verdict(self) -> None:
        """The crash is SimSentry's recorder, so the text must not blame the robot."""
        snapshot = _default_snapshot(
            collision_count=None,
            contact_coverage=None,
            contact_source_error="the contact recorder exited with signal SIGSEGV at sim 98 s",
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _full_gates())
        v = _verdict(result, "collisions")
        assert v.status == GateStatus.SKIPPED
        assert v.message == (
            "SKIP: the contact recorder exited with signal SIGSEGV at sim 98 s, "
            "collision gate inconclusive"
        )
        assert "signal SIGSEGV at sim 98 s" in inconclusive_error_message(result)

    def test_a_recorder_that_fell_behind_skips_with_its_count(self) -> None:
        """The contacts it recorded are real, but the ones it lost are not measured."""
        snapshot = _default_snapshot(
            collision_count=2,
            contact_coverage=_coverage(),
            contact_source_error=(
                "the contact recorder's last message is 6.1 s before the run ended"
            ),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "collisions")
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "2 collisions (incomplete)"
        assert v.message == (
            "SKIP: the contact recorder's last message is 6.1 s before the run ended, "
            "collision gate inconclusive"
        )

    def test_a_silence_past_the_limit_is_named_before_the_recording_check(self) -> None:
        """A quiet bumper is also a recording gap, but the silence is the reading."""
        snapshot = _default_snapshot(
            collision_count=1,
            contact_coverage=_coverage(samples=3000, max_gap=0.02),
            contact_coverage_by_bumper={
                "base_link": _coverage(),
                "caster_back_left_link": _coverage(max_gap=25.0),
            },
            contact_source_error=(
                "the contact recording contains no message from caster_back_left_link "
                "between sim 120.00 and 145.00 s"
            ),
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "collisions")
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "1 collision (incomplete)"
        assert v.message == (
            "SKIP: contact stream does not cover the run "
            "(caster_back_left_link: a 25 s gap between samples), collision gate inconclusive"
        )

    @pytest.mark.parametrize(
        ("count", "max_allowed", "tag", "noted"),
        [(0, 0, "PASS", True), (2, 0, "FAIL", False), (2, 1, "FAIL", True), (1, 1, "PASS", True)],
    )
    def test_the_note_on_what_the_recording_was_not_checked_for(
        self, count: int, max_allowed: int, tag: str, noted: bool
    ) -> None:
        unchecked = (
            "no bumper touches the floor at every physics step, so the run detects lost contact "
            "messages that span less than 0.10 s only when the recorder's queue overflowed"
        )
        snapshot = _default_snapshot(
            collision_count=count,
            contact_coverage=_coverage(),
            contact_recording_unchecked=unchecked,
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
        )
        gates = _full_gates(collisions=GateMaxInt(max=max_allowed))
        v = _verdict(evaluate_gates(snapshot, gates), "collisions")
        note = f"; {unchecked}" if noted else ""
        counted = "1 collision" if count == 1 else f"{count} collisions"
        assert v.message == f"{tag}: {counted} (max allowed: {max_allowed}) [contact]{note}"

    def test_a_missing_contact_sensor_keeps_its_own_text(self) -> None:
        snapshot = _default_snapshot(
            collision_count=None, contact_coverage=None, start_stamp_s=100.0, stop_stamp_s=160.0
        )
        v = _verdict(evaluate_gates(snapshot, _full_gates()), "collisions")
        assert v.status == GateStatus.SKIPPED
        assert v.message == "SKIP: contact sensor unavailable, collision gate inconclusive"

    def test_run_end_falls_back_to_the_latest_sample_of_any_source(self) -> None:
        snapshot = _default_snapshot(
            odom_coverage=_coverage(last=120.0), scan_coverage=_coverage(last=160.0)
        )
        result = evaluate_gates(snapshot, _full_gates())
        assert _verdict(result, "min_clearance_m").status == GateStatus.SKIPPED
        assert _verdict(result, "max_speed_mps").status == GateStatus.SKIPPED

    def test_silence_within_the_limit_is_not_a_gap(self) -> None:
        snapshot = _default_snapshot(
            odom_coverage=_coverage(last=145.0, max_gap=15.0), stop_stamp_s=160.0
        )
        result = evaluate_gates(snapshot, _full_gates())
        assert _verdict(result, "min_clearance_m").status == GateStatus.PASSED

    def test_rosbag_source_is_not_judged_on_the_poll(self) -> None:
        """A bag that covers the run stands whatever the poll behind it did."""
        bag = _bag().model_copy(update={"speed_track": _bag_track().speed_track})
        snapshot = _default_snapshot(
            scan_coverage=_coverage(last=120.0),
            odom_coverage=_coverage(last=120.0),
            stop_stamp_s=160.0,
            rosbag_metrics=bag,
            clearance_source="rosbag",
        )
        result = evaluate_gates(snapshot, _full_gates())
        clearance = _verdict(result, "min_clearance_m")
        assert clearance.status == GateStatus.PASSED
        assert clearance.message.endswith("[rosbag], nearest rack_0 at t=0.5 s")
        assert _verdict(result, "max_speed_mps").status == GateStatus.PASSED

    def test_a_bag_series_led_by_the_stream_names_where_the_bag_starts(self) -> None:
        bag = _bag().model_copy(
            update={"speed_track": _bag_track().speed_track, "stream_heads": {"odom": 100.3}}
        )
        snapshot = _default_snapshot(
            scan_coverage=_coverage(last=160.0),
            odom_coverage=_coverage(last=160.0),
            stop_stamp_s=160.0,
            rosbag_metrics=bag,
            clearance_source="rosbag",
        )
        result = evaluate_gates(snapshot, _full_gates())
        clearance = _verdict(result, "min_clearance_m")
        assert clearance.message.endswith(
            "[rosbag from t=100.3 s, stream before], nearest rack_0 at t=0.5 s"
        )
        speed = _verdict(result, "max_speed_mps")
        assert speed.message.endswith("[rosbag from t=100.3 s, stream before]")
        assert _verdict(result, "collisions").message.endswith("[contact]")

    def test_a_bag_that_stopped_early_makes_its_gates_inconclusive(self) -> None:
        snapshot = _default_snapshot(
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
            rosbag_metrics=_bag(last=120.0).model_copy(
                update={"speed_track": _bag_track(last=120.0).speed_track}
            ),
            clearance_source="rosbag",
        )
        result = evaluate_gates(snapshot, _full_gates())
        clearance = _verdict(result, "min_clearance_m")
        assert clearance.status == GateStatus.SKIPPED
        assert "rosbag samples do not cover the run" in clearance.message
        assert "last sample 40 s before the run ended" in clearance.message
        speed = _verdict(result, "max_speed_mps")
        assert speed.status == GateStatus.SKIPPED
        assert "rosbag samples do not cover the run" in speed.message

    def test_a_gap_inside_the_bag_makes_its_gates_inconclusive(self) -> None:
        snapshot = _default_snapshot(
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
            rosbag_metrics=RosbagMetrics(
                max_speed_mps=0.5,
                speed_samples=[(0.0, 0.5), (34.0, 0.5), (60.0, 0.5)],
                first_stamp_s=100.0,
            ),
        )
        result = evaluate_gates(snapshot, _full_gates())
        speed = _verdict(result, "max_speed_mps")
        assert speed.status == GateStatus.SKIPPED
        assert "a 34 s gap between samples" in speed.message
        assert speed.actual == "0.500 m/s (incomplete)"

    def test_a_bag_speed_track_that_stopped_early_skips_the_zone_gate(self) -> None:
        snapshot = _default_snapshot(
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
            rosbag_metrics=RosbagMetrics(
                speed_track=[(0.0, *_OUTSIDE, 0.0, 0.1), (20.0, *_OUTSIDE, 0.0, 0.1)],
                first_stamp_s=100.0,
            ),
        )
        result = evaluate_gates(snapshot, _zone_gates(), speed_zones=[_zone()])
        v = _verdict(result, "speed_zone_violation")
        assert v.status == GateStatus.SKIPPED
        assert "rosbag samples do not cover the run" in v.message

    def test_the_engine_ground_truth_track_is_not_judged(self) -> None:
        """The engine records it at its own rate under its own contract."""
        snapshot = _default_snapshot(
            start_stamp_s=100.0,
            stop_stamp_s=160.0,
            ground_truth_speed_track=[(100.0, *_OUTSIDE, 0.0, 0.1), (110.0, *_OUTSIDE, 0.0, 0.1)],
        )
        result = evaluate_gates(snapshot, _zone_gates(), speed_zones=[_zone()])
        v = _verdict(result, "speed_zone_violation")
        assert v.status == GateStatus.PASSED
        assert v.message.endswith("[ground-truth]")

    def test_speed_zone_gate_follows_odom_coverage(self) -> None:
        snapshot = _default_snapshot(
            speed_track=[(100.0, *_OUTSIDE, 0.0, 0.1), (120.0, *_OUTSIDE, 0.0, 0.1)],
            odom_coverage=_coverage(last=120.0),
            stop_stamp_s=160.0,
        )
        result = evaluate_gates(snapshot, _zone_gates(), speed_zones=[_zone()])
        v = _verdict(result, "speed_zone_violation")
        assert v.status == GateStatus.SKIPPED
        assert "last sample 40 s before the run ended" in v.message
        assert v.message.endswith("speed-zone check inconclusive")

    def test_incomplete_coverage_makes_the_scenario_an_error(self) -> None:
        snapshot = _default_snapshot(odom_coverage=_coverage(last=120.0), stop_stamp_s=160.0)
        status, message = scenario_status(evaluate_gates(snapshot, _full_gates()), "succeeded")
        assert status == "error"
        assert message is not None
        assert "min_clearance_m (odom samples do not cover the run" in message


class TestGateOrder:
    def test_speed_zone_violation_follows_forbidden_zone_entry(self) -> None:
        assert _GATE_ORDER == [
            "collisions",
            "forbidden_zone_entry",
            "speed_zone_violation",
            "min_clearance_m",
            "goal_reached",
            "max_speed_mps",
        ]

    def test_verdicts_follow_gate_order(self) -> None:
        result = evaluate_gates(_default_snapshot(), _full_gates())
        assert [v.gate_name for v in result.verdicts] == _GATE_ORDER


class TestMaxSpeedVerdictPinned:
    """The ``max_speed_mps`` verdict line is quoted verbatim in shipped docs.

    The limits seed's failure line must stay byte-identical whether or not a
    site policy is set.
    """

    def test_limits_seed_failure_line_byte_identical(self) -> None:
        snap = _default_snapshot(max_speed_mps=0.260)
        result = evaluate_gates(snap, GateConfig(max_speed_mps=GateMaxNumber(max=0.18)))
        v = _verdict(result, "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert (
            v.message
            == "FAIL: max speed 0.260 m/s, over the 0.18 m/s limit, judged on the peak sample [stream]"
        )
        assert v.expected == "max: 0.18 m/s"
        assert v.actual == "0.260 m/s"

    def test_pass_line_unchanged(self) -> None:
        snap = _default_snapshot(max_speed_mps=0.248)
        result = evaluate_gates(snap, _full_gates(max_speed_mps=GateMaxNumber(max=0.3)))
        v = _verdict(result, "max_speed_mps")
        assert (
            v.message
            == "PASS: max speed 0.248 m/s, within the 0.30 m/s limit, judged on the peak sample [stream]"
        )
        assert v.expected == "max: 0.30 m/s"


class TestSitePolicyCeiling:
    def test_site_ceiling_replaces_seed_value_with_provenance(self) -> None:
        snap = _default_snapshot(max_speed_mps=0.8)
        policy = SitePolicy(speed_limit_mps=1.5)
        result = evaluate_gates(
            snap, _full_gates(max_speed_mps=GateMaxNumber(max=0.3)), site_policy=policy
        )
        v = _verdict(result, "max_speed_mps")
        assert v.status == GateStatus.PASSED
        assert v.expected == "max: 1.50 m/s (site policy; seed 0.30)"
        assert (
            v.message
            == "PASS: max speed 0.800 m/s, within the 1.50 m/s limit, judged on the peak sample [stream]"
        )

    def test_site_ceiling_can_tighten_the_seed(self) -> None:
        snap = _default_snapshot(max_speed_mps=0.8)
        result = evaluate_gates(
            snap,
            _full_gates(max_speed_mps=GateMaxNumber(max=1.2)),
            site_policy=SitePolicy(speed_limit_mps=0.5),
        )
        v = _verdict(result, "max_speed_mps")
        assert v.status == GateStatus.FAILED
        assert (
            v.message
            == "FAIL: max speed 0.800 m/s, over the 0.50 m/s limit, judged on the peak sample [stream]"
        )
        assert v.expected == "max: 0.50 m/s (site policy; seed 1.20)"

    def test_policy_without_ceiling_keeps_seed_value(self) -> None:
        snap = _default_snapshot(max_speed_mps=0.2)
        result = evaluate_gates(
            snap,
            _full_gates(max_speed_mps=GateMaxNumber(max=0.3)),
            site_policy=SitePolicy(speed_zone_limits_mps={"ramp": 0.5}),
        )
        v = _verdict(result, "max_speed_mps")
        assert v.expected == "max: 0.30 m/s"

    def test_site_ceiling_does_not_add_a_gate_the_seed_lacks(self) -> None:
        result = evaluate_gates(
            _default_snapshot(),
            GateConfig(goal_reached=True),
            site_policy=SitePolicy(speed_limit_mps=0.1),
        )
        v = _verdict(result, "max_speed_mps")
        assert v.status == GateStatus.SKIPPED
        assert GATE_NOT_IN_SEED in v.message

    def test_provenance_survives_the_skip_path(self) -> None:
        result = evaluate_gates(
            _default_snapshot(max_speed_mps=None),
            _full_gates(max_speed_mps=GateMaxNumber(max=0.3)),
            site_policy=SitePolicy(speed_limit_mps=1.5),
        )
        v = _verdict(result, "max_speed_mps")
        assert v.status == GateStatus.SKIPPED
        assert v.expected == "max: 1.50 m/s (site policy; seed 0.30)"

    def test_effective_speed_ceiling_helper(self) -> None:
        no_gate = GateConfig(goal_reached=True)
        assert effective_speed_ceiling(no_gate, None) == (None, None)
        assert effective_speed_ceiling(no_gate, SitePolicy(speed_limit_mps=1.5)) == (1.5, None)
        seed_gate = GateConfig(max_speed_mps=GateMaxNumber(max=0.3))
        assert effective_speed_ceiling(seed_gate, None) == (0.3, 0.3)
        assert effective_speed_ceiling(seed_gate, SitePolicy(speed_limit_mps=1.5)) == (1.5, 0.3)


class TestSpeedZoneGate:
    _ZONES = [_zone()]

    def _eval(
        self,
        track,
        gates=None,
        zones=None,
        site_policy=None,
        top_speed=0.5,
        source=None,
        served=True,
        **snapshot_overrides,
    ):
        snap = _default_snapshot(speed_track=track, **snapshot_overrides)
        result = evaluate_gates(
            snap,
            gates or _zone_gates(),
            speed_zones=self._ZONES if zones is None else zones,
            site_policy=site_policy,
            robot_top_speed_mps=top_speed,
            robot_top_speed_source=source,
            speed_mask_served=served,
        )
        return _verdict(result, "speed_zone_violation")

    def test_zone_line_is_plain_when_the_mask_slows_the_robot(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)], top_speed=0.29)
        assert v.expected == "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"

    def test_zone_line_names_an_undrawn_mask(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)], top_speed=0.2)
        assert v.expected == (
            "max: 0 (zone 0 pedestrian_crossing 0.30 m/s (not in Nav2's speed filter mask, because the mask would limit it to 0.28 m/s, at or above the robot's 0.20 m/s top speed))"
        )

    def test_zone_line_names_a_mask_drawn_with_the_top_speed_unknown(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)], top_speed=None)
        assert v.expected == (
            "max: 0 (zone 0 pedestrian_crossing 0.30 m/s (in Nav2's speed filter mask with the robot's top speed unknown))"
        )

    def test_zone_line_names_the_top_speed_source_of_an_undrawn_mask(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2)], top_speed=0.26, source="config")
        assert v.expected == (
            "max: 0 (zone 0 pedestrian_crossing 0.30 m/s (not in Nav2's speed filter mask, because the mask would limit it to 0.28 m/s, at or above the robot's 0.26 m/s top speed (from robot.top_speed_mps in simsentry.yaml)))"
        )

    def test_zone_line_has_no_mask_note_when_no_speed_mask_was_served(self) -> None:
        """An opted-out or user-configured speed filter leaves SimSentry's mask unserved."""
        track = [(1.0, *_INSIDE, 0.0, 0.2)]
        plain = "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"
        assert self._eval(track, top_speed=None, served=False).expected == plain
        assert self._eval(track, top_speed=0.26, source="config", served=False).expected == plain

    def test_evaluate_gates_names_no_mask_unless_told_it_was_served(self) -> None:
        snap = _default_snapshot(speed_track=[(1.0, *_INSIDE, 0.0, 0.2)])
        result = evaluate_gates(
            snap, _zone_gates(), speed_zones=self._ZONES, robot_top_speed_mps=0.26
        )
        v = _verdict(result, "speed_zone_violation")
        assert v.expected == "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"

    def test_fail_line_repeats_the_mask_note_of_the_zone_it_names(self) -> None:
        held = 0.40
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, held), (2.0, *_INSIDE, 0.0, held)],
            top_speed=0.26,
            source="config",
        )
        assert v.status == GateStatus.FAILED
        assert (
            "for 1.00 s from t=1.0 s in zone 0 (pedestrian_crossing; not in Nav2's speed filter mask, because the mask would limit it to 0.28 m/s, at or above the robot's 0.26 m/s top speed (from robot.top_speed_mps in simsentry.yaml)), peak 0.400 m/s"
            in v.message
        )

    def test_fail_line_names_a_mask_drawn_with_the_top_speed_unknown(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.4), (2.0, *_INSIDE, 0.0, 0.4)], top_speed=None)
        assert v.status == GateStatus.FAILED
        assert (
            "in zone 0 (pedestrian_crossing; in Nav2's speed filter mask with the robot's top speed unknown)"
            in v.message
        )

    def test_zone_line_keeps_the_site_provenance_before_the_mask_note(self) -> None:
        policy = SitePolicy(speed_zone_limits_mps={"pedestrian_crossing": 0.15})
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.1)], site_policy=policy, top_speed=0.1)
        assert v.expected == (
            "max: 0 (zone 0 pedestrian_crossing 0.15 m/s (site policy; seed 0.30; "
            "not in Nav2's speed filter mask, because the mask would limit it to 0.12 m/s, at or above the robot's 0.10 m/s top speed))"
        )

    def test_not_in_seed_skips(self) -> None:
        result = evaluate_gates(_default_snapshot(), GateConfig(goal_reached=True))
        v = _verdict(result, "speed_zone_violation")
        assert v.status == GateStatus.SKIPPED
        assert GATE_NOT_IN_SEED in v.message

    def test_pass_lists_zone_peak(self) -> None:
        v = self._eval(
            [
                (0.0, *_OUTSIDE, 0.0, 0.6),
                (1.0, *_INSIDE, 0.0, 0.148),
                (2.0, 0.5, -7.5, 0.0, 0.12),
                (3.0, *_OUTSIDE, 0.0, 0.7),
            ]
        )
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: 0 over-limit events; zone 0 (pedestrian_crossing) peak 0.148 m/s, within the 0.30 m/s limit (+0.02 m/s tolerance) [stream]"
        )
        assert v.expected == "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"
        assert v.actual == "0 events"

    def test_speed_inside_the_measurement_tolerance_is_not_an_event(self) -> None:
        """Odom twist jitters about 0.02 m/s around the commanded speed.

        A reading inside that band is measurement noise, not a real
        over-speed, however long it is held.
        """
        held = 0.30 + SPEED_MEASUREMENT_TOLERANCE_MPS
        v = self._eval([(1.0, *_INSIDE, 0.0, held), (2.0, *_INSIDE, 0.0, held)])
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: 0 over-limit events; zone 0 (pedestrian_crossing) peak 0.320 m/s, within the 0.30 m/s limit (+0.02 m/s tolerance) [stream]"
        )

    def test_speed_past_the_measurement_tolerance_is_an_event(self) -> None:
        held = 0.30 + SPEED_MEASUREMENT_TOLERANCE_MPS + 0.001
        v = self._eval([(1.0, *_INSIDE, 0.0, held), (2.0, *_INSIDE, 0.0, held)])
        assert v.status == GateStatus.FAILED
        assert (
            "over the 0.30 m/s limit (+0.02 m/s tolerance) for 1.00 s from t=1.0 s in zone 0 (pedestrian_crossing), peak 0.321 m/s"
            in v.message
        )

    def test_blip_shorter_than_the_dwell_is_not_an_event(self) -> None:
        """A noisy source reads over the limit in single samples without the robot speeding up."""
        track = [(0.00, *_INSIDE, 0.0, 0.25), (0.05, *_INSIDE, 0.0, 0.42)]
        track += [(0.10, *_INSIDE, 0.0, 0.25), (0.15, *_INSIDE, 0.0, 0.41)]
        track += [(0.20, *_INSIDE, 0.0, 0.24)]
        v = self._eval(track)
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: 0 over-limit events; zone 0 (pedestrian_crossing) peak 0.420 m/s, over the 0.30 m/s limit (+0.02 m/s tolerance) for less than 0.20 s at a time [stream]"
        )

    def test_excursion_exactly_the_dwell_long_counts_on_any_stamp_grid(self) -> None:
        """Two decimal stamps 0.200 s apart can subtract to just under the dwell."""
        for start in (26.363, 79.998, 289.949, 396.697):
            track = [(round(start + k * 0.05, 3), *_INSIDE, 0.0, 0.5) for k in range(5)]
            assert self._eval(track).status == GateStatus.FAILED, start

    def test_dipping_back_to_the_limit_restarts_the_dwell(self) -> None:
        """Falling to the limit ends an excursion; staying above it does not."""
        rippling = [(t / 100.0, *_INSIDE, 0.0, 0.5 if t % 2 else 0.29) for t in range(40)]
        assert self._eval(rippling).status == GateStatus.PASSED
        riding = [(t / 100.0, *_INSIDE, 0.0, 0.5 if t % 2 else 0.31) for t in range(40)]
        assert self._eval(riding).status == GateStatus.FAILED

    def test_over_limit_inside_core_fails_with_first_event(self) -> None:
        v = self._eval(
            [
                (0.0, *_OUTSIDE, 0.0, 0.6),
                (27.3, *_INSIDE, 0.0, 0.62),
                (28.0, 0.2, -7.2, 0.0, 0.64),
                (30.0, *_OUTSIDE, 0.0, 0.7),
            ]
        )
        assert v.status == GateStatus.FAILED
        assert v.message == (
            "FAIL: 1 over-limit event (max allowed: 0): over the 0.30 m/s limit (+0.02 m/s tolerance) for 2.70 s from t=27.3 s in zone 0 "
            "(pedestrian_crossing), peak 0.640 m/s; zone 0 (pedestrian_crossing) peak "
            "0.640 m/s, over the 0.30 m/s limit (+0.02 m/s tolerance) [stream]"
        )
        assert v.actual == "1 event"

    def test_lingering_over_limit_counts_once(self) -> None:
        v = self._eval([(t, *_INSIDE, 0.0, 0.5) for t in range(5)])
        assert v.status == GateStatus.FAILED
        assert v.message.startswith("FAIL: 1 over-limit event ")

    def test_each_re_entry_counts_again(self) -> None:
        v = self._eval(
            [
                (0.0, *_INSIDE, 0.0, 0.5),
                (0.5, *_INSIDE, 0.0, 0.5),
                (1.0, *_OUTSIDE, 0.0, 0.5),
                (2.0, *_INSIDE, 0.0, 0.5),
                (2.5, *_INSIDE, 0.0, 0.5),
                (3.0, *_INSIDE, 0.0, 0.1),
                (4.0, *_INSIDE, 0.0, 0.5),
                (4.5, *_INSIDE, 0.0, 0.5),
            ]
        )
        assert v.status == GateStatus.FAILED
        assert v.message.startswith("FAIL: 3 over-limit events (max allowed: 0)")
        assert v.actual == "3 events"

    def test_speed_outside_the_core_never_counts(self) -> None:
        v = self._eval([(0.0, *_OUTSIDE, 0.0, 1.5), (1.0, *_APRON, 0.0, 1.4)])
        assert v.status == GateStatus.PASSED
        assert v.message == (
            "PASS: 0 over-limit events; zone 0 (pedestrian_crossing) not entered [stream]"
        )

    def test_max_allows_that_many_events(self) -> None:
        v = self._eval(
            [(0.0, *_OUTSIDE, 0.0, 0.1), (1.0, *_INSIDE, 0.0, 0.5), (1.5, *_INSIDE, 0.0, 0.5)],
            gates=_zone_gates(1),
        )
        assert v.status == GateStatus.PASSED
        assert v.message.startswith(
            "PASS: 1 over-limit event (max allowed: 1): over the 0.30 m/s limit (+0.02 m/s tolerance) for 0.50 s from t=1.0 s in zone 0 (pedestrian_crossing), peak 0.500 m/s"
        )

    def test_site_zone_limit_replaces_seed_value(self) -> None:
        policy = SitePolicy(speed_zone_limits_mps={"pedestrian_crossing": 0.15})
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)], site_policy=policy)
        assert v.status == GateStatus.FAILED
        assert v.expected == (
            "max: 0 (zone 0 pedestrian_crossing 0.15 m/s (site policy; seed 0.30))"
        )
        assert "0.200 m/s, over the 0.15 m/s limit" in v.message

    def test_other_class_limit_leaves_zone_untouched(self) -> None:
        policy = SitePolicy(speed_zone_limits_mps={"ramp": 0.15})
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)], site_policy=policy)
        assert v.status == GateStatus.PASSED
        assert v.expected == "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"

    def test_run_ceiling_binds_below_the_zone_limit(self) -> None:
        gates = _zone_gates(max_speed_mps=GateMaxNumber(max=0.18))
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.25), (2.0, *_INSIDE, 0.0, 0.25)], gates=gates)
        assert v.status == GateStatus.FAILED
        assert (
            v.expected == "max: 0 (zone 0 pedestrian_crossing 0.18 m/s (run-wide limit; zone 0.30))"
        )

    def test_site_ceiling_binds_below_the_zone_limit(self) -> None:
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, 0.2), (2.0, *_INSIDE, 0.0, 0.2)],
            site_policy=SitePolicy(speed_limit_mps=0.1),
        )
        assert v.status == GateStatus.FAILED
        assert "0.10 m/s (run-wide limit; zone 0.30)" in v.expected

    def test_overlapping_zones_take_the_lower_limit(self) -> None:
        zones = [_zone(zone_class="blind_corner", max_speed_mps=0.5), _zone(max_speed_mps=0.3)]
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.4), (2.0, *_INSIDE, 0.0, 0.4)], zones=zones)
        assert v.status == GateStatus.FAILED
        assert (
            "over the 0.30 m/s limit (+0.02 m/s tolerance) for 1.00 s from t=1.0 s "
            "in zone 1 (pedestrian_crossing), peak 0.400 m/s" in v.message
        )
        assert "zone 0 (blind_corner) peak 0.400 m/s, within the 0.50 m/s limit" in v.message
        assert "zone 1 (pedestrian_crossing) peak 0.400 m/s, over the 0.30 m/s limit" in v.message

    def test_a_silent_ground_truth_topic_skips_the_speed_zone_gate(self) -> None:
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, 0.5), (2.0, *_INSIDE, 0.0, 0.5)],
            ground_truth_coverage=SourceCoverage(),
        )
        assert v.status == GateStatus.SKIPPED
        assert v.message == (
            "SKIP: the ground-truth pose stream recorded no sample, speed-zone check inconclusive"
        )

    def test_ground_truth_track_outranks_rosbag_and_stream(self) -> None:
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, 0.1), (2.0, *_INSIDE, 0.0, 0.1)],
            ground_truth_speed_track=[(1.0, *_INSIDE, 0.0, 0.5), (2.0, *_INSIDE, 0.0, 0.5)],
            rosbag_metrics=RosbagMetrics(
                speed_track=[(1.0, *_INSIDE, 0.0, 0.1), (2.0, *_INSIDE, 0.0, 0.1)]
            ),
        )
        assert v.status == GateStatus.FAILED
        assert v.message.endswith("[ground-truth]")

    def test_rosbag_track_outranks_stream(self) -> None:
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, 0.5), (2.0, *_INSIDE, 0.0, 0.5)],
            rosbag_metrics=RosbagMetrics(
                speed_track=[(1.0, *_INSIDE, 0.0, 0.1), (2.0, *_INSIDE, 0.0, 0.1)]
            ),
        )
        assert v.status == GateStatus.PASSED
        assert v.message.endswith("[rosbag]")

    def test_rosbag_sample_times_are_shifted_onto_the_simulator_clock(self) -> None:
        """A bag counts from its own first stamp; the verdict must not."""
        v = self._eval(
            [],
            rosbag_metrics=RosbagMetrics(
                speed_track=[(1.5, *_INSIDE, 0.0, 0.5), (2.5, *_INSIDE, 0.0, 0.5)],
                first_stamp_s=120.0,
            ),
        )
        assert v.status == GateStatus.FAILED
        assert "from t=121.5 s" in v.message

    def test_rosbag_track_without_a_first_stamp_keeps_its_own_times(self) -> None:
        v = self._eval(
            [],
            rosbag_metrics=RosbagMetrics(
                speed_track=[(1.5, *_INSIDE, 0.0, 0.5), (2.5, *_INSIDE, 0.0, 0.5)]
            ),
        )
        assert v.status == GateStatus.FAILED
        assert "from t=1.5 s" in v.message

    def test_empty_rosbag_track_falls_back_to_the_stream(self) -> None:
        v = self._eval(
            [(1.0, *_INSIDE, 0.0, 0.5), (2.0, *_INSIDE, 0.0, 0.5)],
            rosbag_metrics=RosbagMetrics(),
        )
        assert v.status == GateStatus.FAILED
        assert v.message.endswith("[stream]")

    def test_skips_without_a_world_frame_track(self) -> None:
        v = self._eval([])
        assert v.status == GateStatus.SKIPPED
        assert v.expected == "max: 0 (zone 0 pedestrian_crossing 0.30 m/s)"
        assert v.actual == "no world-frame speed data"
        assert v.message == (
            "SKIP: world-frame speed track unavailable, speed-zone check inconclusive"
        )

    def test_skips_without_zones(self) -> None:
        v = self._eval([(1.0, *_INSIDE, 0.0, 0.5)], zones=[])
        assert v.status == GateStatus.SKIPPED
        assert v.actual == "no speed zones"

    def test_a_zone_is_drawn_only_when_its_command_is_below_the_top_speed(self) -> None:
        zones = [_zone(), _zone(zone_class="dock", max_speed_mps=0.5)]
        gates = _zone_gates()
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, 0.26)] == [False, False]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, 0.28)] == [False, False]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, 0.29)] == [True, False]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, 0.48)] == [True, False]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, 0.5)] == [True, True]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None, None)] == [True, True]
        assert [z.drawn for z in effective_zone_limits(zones, gates, None)] == [True, True]

    def test_an_unserved_mask_still_decides_drawn_but_carries_no_note(self) -> None:
        limits = effective_zone_limits([_zone()], _zone_gates(), None, 0.26, mask_served=False)
        assert [(z.drawn, z.mask_note) for z in limits] == [(False, None)]
        assert limits[0].description == "zone 0 pedestrian_crossing 0.30 m/s"

    def test_excursion_helper_reports_spans_and_peaks(self) -> None:
        zones = [_zone(), _zone(zone_class="dock", x_min=10, x_max=12, y_min=0, y_max=2)]
        limits = effective_zone_limits(zones, _zone_gates(), None)
        excursions, peaks = speed_zone_excursions(
            [
                (0.0, *_INSIDE, 0.0, 0.2),
                (1.0, *_INSIDE, 0.0, 0.35),
                (1.5, *_INSIDE, 0.0, 0.4),
                (2.0, *_OUTSIDE, 0.0, 0.9),
            ],
            zones,
            limits,
        )
        assert excursions == [(1.0, 2.0, 0.4, 0)]
        assert peaks == {0: 0.4}


class TestUnreachableGates:
    _CEILING = GateConfig(max_speed_mps=GateMaxNumber(max=1.2))

    def test_unknown_top_speed_yields_nothing(self) -> None:
        assert unreachable_gates(self._CEILING, None, None) == []

    def test_ceiling_above_top_speed_is_unreachable(self) -> None:
        assert unreachable_gates(self._CEILING, None, 0.26) == [
            "max_speed_mps limit 1.20 m/s is above the robot's 0.26 m/s top speed"
        ]

    def test_ceiling_below_top_speed_is_live(self) -> None:
        gates = GateConfig(max_speed_mps=GateMaxNumber(max=0.18))
        assert unreachable_gates(gates, None, 0.26) == []

    def test_equal_limit_is_unreachable(self) -> None:
        gates = GateConfig(max_speed_mps=GateMaxNumber(max=0.26))
        assert unreachable_gates(gates, None, 0.26) == [
            "max_speed_mps limit 0.26 m/s equals the robot's 0.26 m/s top speed"
        ]

    def test_ceiling_less_than_the_tolerance_under_top_speed_is_unreachable(self) -> None:
        """The burger's 0.22 m/s is not expected to trip a 0.20 ceiling: a gate counts speed above 0.22."""
        gates = GateConfig(max_speed_mps=GateMaxNumber(max=0.20))
        assert unreachable_gates(gates, None, 0.22) == [
            "max_speed_mps limit 0.20 m/s plus the 0.02 m/s tolerance reaches the robot's 0.22 m/s top speed"
        ]

    def test_ceiling_more_than_the_tolerance_under_top_speed_is_live(self) -> None:
        gates = GateConfig(max_speed_mps=GateMaxNumber(max=0.19))
        assert unreachable_gates(gates, None, 0.22) == []

    def test_zone_less_than_the_tolerance_under_top_speed_is_unreachable(self) -> None:
        zones = [_zone(max_speed_mps=0.25), _zone(zone_class="blind_corner", max_speed_mps=0.23)]
        assert unreachable_gates(_zone_gates(), zones, 0.26) == [
            "speed_zone_violation zone 0 (pedestrian_crossing) limit 0.25 m/s plus the 0.02 m/s tolerance reaches the robot's 0.26 m/s top speed"
        ]

    def test_site_ceiling_applies(self) -> None:
        gates = GateConfig(max_speed_mps=GateMaxNumber(max=0.18))
        assert unreachable_gates(gates, None, 0.26, SitePolicy(speed_limit_mps=1.5)) == [
            "max_speed_mps limit 1.50 m/s is above the robot's 0.26 m/s top speed"
        ]

    def test_zone_entries_listed_per_unreachable_zone(self) -> None:
        zones = [_zone(), _zone(zone_class="blind_corner", max_speed_mps=0.15)]
        assert unreachable_gates(_zone_gates(), zones, 0.26) == [
            "speed_zone_violation zone 0 (pedestrian_crossing) limit 0.30 m/s is above the robot's 0.26 m/s top speed"
        ]

    def test_a_zone_the_waffle_is_not_expected_to_trip_still_fails(self) -> None:
        """The waffle can read 0.335 m/s against its 0.26 m/s command, so a listed zone still runs."""
        assert unreachable_gates(_zone_gates(), [_zone()], 0.26) == [
            "speed_zone_violation zone 0 (pedestrian_crossing) limit 0.30 m/s is above the robot's 0.26 m/s top speed"
        ]
        track = [(1.0 + k * 0.05, *_INSIDE, 0.0, 0.335) for k in range(9)]
        snapshot = _default_snapshot(speed_track=track)
        result = evaluate_gates(snapshot, _zone_gates(), speed_zones=[_zone()])
        assert _verdict(result, "speed_zone_violation").status == GateStatus.FAILED

    def test_site_zone_limit_can_wake_a_zone(self) -> None:
        policy = SitePolicy(speed_zone_limits_mps={"pedestrian_crossing": 0.15})
        assert unreachable_gates(_zone_gates(), [_zone()], 0.26, policy) == []

    def test_zones_without_the_gate_report_nothing(self) -> None:
        gates = GateConfig(goal_reached=True)
        assert unreachable_gates(gates, [_zone()], 0.26) == []


class TestWithholdGoalVerdict:
    @staticmethod
    def _results(goal: GateStatus) -> GateResults:
        return gate_results_from_verdicts(
            [
                GateVerdict(gate_name="collisions", status=GateStatus.PASSED, message="PASS"),
                GateVerdict(
                    gate_name="goal_reached",
                    status=goal,
                    expected="true",
                    actual="false (Nav2 aborted)",
                    message="FAIL: Nav2 aborted the goal; no world-frame track was recorded [nav2]",
                ),
            ]
        )

    def test_a_failed_goal_becomes_inconclusive_and_the_rest_stays(self) -> None:
        results = withhold_goal_verdict(self._results(GateStatus.FAILED), "Nav2 ended it")
        assert results.all_passed is True
        assert results.inconclusive == 1
        assert results.verdicts[0].status == GateStatus.PASSED
        assert results.verdicts[1].status == GateStatus.SKIPPED
        assert results.verdicts[1].message == (
            "SKIP: Nav2 ended it, so the goal has no verdict "
            "(Nav2 aborted the goal; no world-frame track was recorded [nav2])"
        )

    def test_a_goal_that_did_not_fail_is_left_alone(self) -> None:
        results = self._results(GateStatus.PASSED)
        assert withhold_goal_verdict(results, "Nav2 ended it") == results

    def test_a_passed_goal_is_withheld_when_asked(self) -> None:
        results = withhold_goal_verdict(
            self._results(GateStatus.PASSED), "stack_input_silent ended the drive", passed_too=True
        )
        assert results.verdicts[1].status == GateStatus.SKIPPED
        assert results.verdicts[1].message.startswith(
            "SKIP: stack_input_silent ended the drive, so the goal has no verdict ("
        )
