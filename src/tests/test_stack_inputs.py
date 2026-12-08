# SPDX-License-Identifier: MIT
"""Tests for the navigation stack's input limits and the silences it reported."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from simsentry.eval.metrics import MetricsSnapshot, SourceCoverage, StreamArrival
from simsentry.eval.nav2_log import StaleInputLine
from simsentry.eval.stack_inputs import (
    STACK_INPUT_SILENT_STATUS,
    StackInputLimits,
    amcl_reads_scan,
    find_stale_input_gap,
    read_stack_input_limits,
    stream_silences,
    wall_to_sim,
)

_ACTIVE_MONITOR = (
    "[component_container_isolated-1] [INFO] [1792105009.930687964] [collision_monitor]: Activating"
)


def _write(tmp_path: Path, params: dict, *log_lines: str) -> tuple[Path, Path]:
    params_path = tmp_path / "nav2_params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")
    log_path = tmp_path / "nav2_container.log"
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return params_path, log_path


def _jazzy_params(**monitor: object) -> dict:
    block = {
        "transform_tolerance": 0.2,
        "source_timeout": 1.0,
        "observation_sources": ["scan"],
        "scan": {"type": "scan", "topic": "scan"},
    }
    block.update(monitor)
    return {
        "amcl": {"ros__parameters": {"transform_tolerance": 1.0}},
        "collision_monitor": {"ros__parameters": block},
    }


class TestReadStackInputLimits:
    def test_the_stock_jazzy_monitor_sets_both_limits(self, tmp_path: Path) -> None:
        paths = _write(tmp_path, _jazzy_params(), _ACTIVE_MONITOR)
        assert read_stack_input_limits(*paths) == StackInputLimits(scan_s=1.0, odom_s=0.2)

    def test_a_monitor_that_never_became_active_does_not_count(self, tmp_path: Path) -> None:
        paths = _write(tmp_path, _jazzy_params())
        assert read_stack_input_limits(*paths) == StackInputLimits(scan_s=1.0, odom_s=1.0)

    def test_a_source_timeout_of_its_own_wins_over_the_nodes(self, tmp_path: Path) -> None:
        params = _jazzy_params(scan={"type": "scan", "topic": "/scan", "source_timeout": 0.5})
        paths = _write(tmp_path, params, _ACTIVE_MONITOR)
        assert read_stack_input_limits(*paths).scan_s == 0.5

    @pytest.mark.parametrize(
        "source",
        [
            {"type": "scan", "topic": "scan", "enabled": False, "source_timeout": 0.3},
            {"type": "scan", "topic": "scan", "source_timeout": 0.0},
            {"type": "scan", "topic": "front_scan", "source_timeout": 0.3},
            {"type": "pointcloud", "topic": "scan", "source_timeout": 0.3},
        ],
    )
    def test_a_source_that_does_not_watch_scan_is_left_out(
        self, tmp_path: Path, source: dict
    ) -> None:
        paths = _write(tmp_path, _jazzy_params(scan=source), _ACTIVE_MONITOR)
        assert read_stack_input_limits(*paths).scan_s == 1.0

    def test_unset_keys_take_the_node_defaults(self, tmp_path: Path) -> None:
        params = {"collision_monitor": {"ros__parameters": {"observation_sources": ["scan"]}}}
        paths = _write(tmp_path, params, _ACTIVE_MONITOR)
        assert read_stack_input_limits(*paths) == StackInputLimits(scan_s=1.0, odom_s=0.1)


class TestAmclReadsScan:
    @pytest.mark.parametrize("topic", ["scan", "/scan"])
    def test_the_topic_named_in_the_file(self, tmp_path: Path, topic: str) -> None:
        params_path, _ = _write(tmp_path, {"amcl": {"ros__parameters": {"scan_topic": topic}}})
        assert amcl_reads_scan(params_path) is True

    def test_the_default_when_the_file_names_none(self, tmp_path: Path) -> None:
        params_path, _ = _write(tmp_path, {"amcl": {"ros__parameters": {"alpha1": 0.2}}})
        assert amcl_reads_scan(params_path) is True

    def test_another_topic(self, tmp_path: Path) -> None:
        params_path, _ = _write(
            tmp_path, {"amcl": {"ros__parameters": {"scan_topic": "/front/scan"}}}
        )
        assert amcl_reads_scan(params_path) is False


class TestWallToSim:
    def test_a_wall_time_between_two_pairs_is_interpolated(self) -> None:
        assert wall_to_sim([(100.0, 10.0), (101.0, 10.5)])(100.5) == pytest.approx(10.25)

    def test_a_wall_time_on_a_pair_reads_its_sim_time(self) -> None:
        assert wall_to_sim([(100.0, 10.0), (101.0, 10.5)])(101.0) == 10.5

    @pytest.mark.parametrize("wall_s", [99.9, 101.1])
    def test_a_wall_time_outside_the_pairs_has_no_sim_time(self, wall_s: float) -> None:
        assert wall_to_sim([(100.0, 10.0), (101.0, 10.5)])(wall_s) is None


# One wall second per sim second, sim 47.0 at wall 1000.0.
_PAIRS = [(1000.0 + t, 47.0 + t) for t in range(0, 100)]
_TO_SIM = wall_to_sim(_PAIRS)
_WALL_AT_SIM_0 = 953.0


def _stamped(*stamps_s: float) -> list[StreamArrival]:
    """Messages the echo printed no receive time for."""
    return [StreamArrival(None, stamp_s) for stamp_s in stamps_s]


def _received(*arrivals: tuple[float, float]) -> list[StreamArrival]:
    """Messages as ``(sim time received, stamp)``."""
    return [StreamArrival(_WALL_AT_SIM_0 + sim_s, stamp_s) for sim_s, stamp_s in arrivals]


def _steady(start_s: float, end_s: float) -> list[tuple[float, float]]:
    """A 10 Hz stream received as it was stamped."""
    stamps = [round(start_s + i / 10, 3) for i in range(round((end_s - start_s) * 10) + 1)]
    return [(stamp_s, stamp_s) for stamp_s in stamps]


class TestStreamSilences:
    def test_a_stamp_step_over_the_limit_is_a_silence_without_receive_times(self) -> None:
        arrivals = _stamped(116.27, 116.37, 116.47, 117.5, 117.6)
        assert stream_silences(arrivals, 1.0, _TO_SIM, 47.0, None) == [(116.47, 117.5, False)]

    def test_a_stamp_that_steps_back_opens_no_silence(self) -> None:
        arrivals = _stamped(116.47, 116.4, 117.3)
        assert stream_silences(arrivals, 1.0, _TO_SIM, 47.0, None) == []

    def test_a_stall_the_relay_sent_late_under_old_stamps_is_a_silence(self) -> None:
        # Nothing reached the subscriber from 60.93 to 62.37, then four queued scans at once.
        resent = [(62.37, 61.77), (62.371, 61.87), (62.372, 61.97), (62.373, 62.07)]
        arrivals = _received(*_steady(60.03, 60.93), *resent, (62.47, 62.47))
        assert max(b.stamp_s - a.stamp_s for a, b in zip(arrivals, arrivals[1:])) < 1.0

        silences = stream_silences(arrivals, 1.0, _TO_SIM, 47.0, None)

        assert silences == [(60.93, pytest.approx(62.37), False)]

    def test_a_silence_that_ended_before_dispatch_is_not_counted(self) -> None:
        arrivals = _received((60.0, 60.0), (61.5, 61.5))
        assert stream_silences(arrivals, 1.0, _TO_SIM, 62.0, None) == []

    def test_a_receive_time_outside_the_clock_is_placed_at_the_stamp(self) -> None:
        arrivals = [StreamArrival(10.0, 116.47), StreamArrival(20.0, 117.5)]
        assert stream_silences(arrivals, 1.0, _TO_SIM, 47.0, None) == [(116.47, 117.5, False)]

    def test_the_tail_counts_only_messages_that_arrived_by_the_navigation_end(self) -> None:
        # The queued scans arrive after the goal aborted at 62.0.
        resent = [(62.6, 61.77), (62.601, 61.87)]
        arrivals = _received(*_steady(60.03, 60.93), *resent)

        silences = stream_silences(arrivals, 1.0, _TO_SIM, 47.0, 62.0)

        assert (60.93, 62.0, True) in silences

    def test_the_tail_under_the_limit_is_not_a_silence(self) -> None:
        arrivals = _received(*_steady(60.03, 61.23))
        assert stream_silences(arrivals, 1.0, _TO_SIM, 47.0, 62.0) == []

    def test_no_navigation_end_checks_no_tail(self) -> None:
        arrivals = _received(*_steady(60.03, 60.93))
        assert stream_silences(arrivals, 1.0, _TO_SIM, 47.0, None) == []


def _snapshot() -> MetricsSnapshot:
    return MetricsSnapshot(
        scan_coverage=SourceCoverage(
            samples=900, first_stamp_s=40.0, last_stamp_s=140.0, silence_limit_s=1.0
        ),
        odom_coverage=SourceCoverage(
            samples=900, first_stamp_s=40.0, last_stamp_s=140.0, silence_limit_s=0.2
        ),
        stop_stamp_s=140.1,
    )


def _scan(*stamps_s: float) -> dict[str, list[StreamArrival]]:
    return {"/scan": _received(*((s, s) for s in stamps_s))}


_STOP_LINE = StaleInputLine(
    wall_s=1070.5,
    text="collision_monitor: Robot to stop due to invalid source.",
)


class TestFindStaleInputGap:
    def test_a_silence_the_stack_reported_inside_it_is_found(self) -> None:
        gap = find_stale_input_gap(
            _snapshot(), _scan(116.37, 116.47, 117.5), [_STOP_LINE], _PAIRS, 47.0, 140.0
        )

        assert gap is not None
        assert (gap.stream, gap.start_s, gap.limit_s) == ("/scan", 116.47, 1.0)
        assert gap.end_s == pytest.approx(117.5)
        assert not gap.to_navigation_end
        assert gap.describe().startswith(
            f"{STACK_INPUT_SILENT_STATUS}: the newest /scan message SimSentry's subscriber held "
            "was stamped t=116.47 s until t=117.50 s (1.03 s,"
        )
        assert _STOP_LINE.text in gap.describe()

    def test_a_silence_with_no_line_inside_it_is_not(self) -> None:
        early = _STOP_LINE.model_copy(update={"wall_s": 1060.0})
        assert (
            find_stale_input_gap(_snapshot(), _scan(116.47, 117.5), [early], _PAIRS, 47.0, 140.0)
            is None
        )

    def test_a_line_with_no_silence_over_the_limit_is_not(self) -> None:
        assert (
            find_stale_input_gap(
                _snapshot(), _scan(116.47, 117.3), [_STOP_LINE], _PAIRS, 47.0, 140.0
            )
            is None
        )

    def test_a_stream_with_no_limit_is_not_checked(self) -> None:
        snapshot = _snapshot()
        snapshot.scan_coverage.silence_limit_s = None
        assert (
            find_stale_input_gap(snapshot, _scan(116.47, 117.5), [_STOP_LINE], _PAIRS, 47.0, 140.0)
            is None
        )

    def test_a_silence_to_the_navigation_end_the_stack_reported_is_found(self) -> None:
        gap = find_stale_input_gap(
            _snapshot(), _scan(116.37, 116.47), [_STOP_LINE], _PAIRS, 47.0, 118.0
        )

        assert gap is not None
        assert (gap.stream, gap.start_s, gap.end_s, gap.to_navigation_end) == (
            "/scan",
            116.47,
            118.0,
            True,
        )
        assert "stamped t=116.47 s until the navigation's end at t=118.00 s (1.53 s," in (
            gap.describe()
        )

    def test_no_navigation_end_checks_no_silence_after_the_last_message(self) -> None:
        assert (
            find_stale_input_gap(_snapshot(), _scan(116.47), [_STOP_LINE], _PAIRS, 47.0, None)
            is None
        )

    def test_the_earliest_reported_silence_is_returned(self) -> None:
        later_line = _STOP_LINE.model_copy(update={"wall_s": 1080.5})
        gap = find_stale_input_gap(
            _snapshot(),
            _scan(116.47, 117.5, 126.0, 128.0),
            [later_line, _STOP_LINE],
            _PAIRS,
            47.0,
            140.0,
        )
        assert gap is not None and gap.start_s == 116.47
