# SPDX-License-Identifier: MIT
"""Recorded Gazebo drive probe runs, one per failure mode, judged again from their samples.

Each fixture under ``fixtures/drive_probe/`` holds one real run's drive probe
record and the odometry samples inside its windows, cut from the run's replay
bundle with ``tools/drive_probe_fixture.py``. The tests recompute the probe's
measurements from those samples with the pure evaluators, and check that the
run ended on a verdict that names the failure mode rather than on a navigation
verdict.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from simsentry.adapters.drive_preflight import (
    GAZEBO_DRIVE_HINTS,
    DriveProbeRecord,
    DriveState,
    OdomSample,
    classify_no_motion,
    displacement,
    evaluate_drive_motion,
    evaluate_turn_level,
    measure_idle_drift,
    measure_turn_rate,
    net_displacement,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "drive_probe"

# Fixture name, the run's status, and the phrase its verdict names.
_CASES = [
    ("gazebo_inverted", "error", "the robot drives opposite to its commands"),
    ("gazebo_unwired", "error", "the wheel joints did not turn"),
    ("gazebo_held", "error", "the robot is held in place, not unwired"),
    ("gazebo_drift_decides", "error", "The robot's own motion is as large as its response"),
    ("gazebo_healthy", "passed", None),
]


def _load(name: str) -> tuple[dict, DriveProbeRecord, list[OdomSample]]:
    raw = json.loads((_FIXTURES / name / "record.json").read_text(encoding="utf-8"))
    record = DriveProbeRecord.model_validate(raw["drive_probe"])
    with open(_FIXTURES / name / "odom.csv", encoding="utf-8") as fh:
        samples = [OdomSample(*(float(v) for v in row.values())) for row in csv.DictReader(fh)]
    return raw, record, samples


def _within(samples: list[OdomSample], window: tuple[float, float]) -> list[OdomSample]:
    return [s for s in samples if window[0] <= s.t <= window[1]]


def _nearest(samples: list[OdomSample], t: float) -> OdomSample:
    return min(samples, key=lambda s: abs(s.t - t))


@pytest.mark.parametrize(("name", "status", "phrase"), _CASES)
class TestRecordedGazeboRuns:
    def test_idle_drift_is_measured_again_from_the_samples(
        self, name: str, status: str, phrase: str | None
    ) -> None:
        _, record, samples = _load(name)
        drift = measure_idle_drift(_within(samples, record.baseline_window_s))
        assert drift is not None
        assert drift.speed_mps == pytest.approx(record.idle_drift_mps, abs=1e-3)
        assert drift.yaw_rate_radps == pytest.approx(record.idle_yaw_drift_radps, abs=1e-3)

    def test_forward_displacement_is_measured_again_from_the_samples(
        self, name: str, status: str, phrase: str | None
    ) -> None:
        _, record, samples = _load(name)
        drift = measure_idle_drift(_within(samples, record.baseline_window_s))
        assert drift is not None and record.forward_window_s is not None
        forward, _ = net_displacement(
            _nearest(samples, record.forward_window_s[0]),
            _nearest(samples, record.forward_window_s[1]),
            drift,
        )
        assert forward == pytest.approx(record.forward_moved_m, abs=2e-3)

    def test_the_verdict_names_the_failure_mode(
        self, name: str, status: str, phrase: str | None
    ) -> None:
        raw, record, samples = _load(name)
        assert raw["status"] == status
        drift = measure_idle_drift(_within(samples, record.baseline_window_s))
        assert drift is not None and record.forward_window_s is not None
        reference = _nearest(samples, record.forward_window_s[0])
        end = _nearest(samples, record.forward_window_s[1])
        net = net_displacement(reference, end, drift)
        outcome = evaluate_drive_motion(net, displacement(reference, end), hints=GAZEBO_DRIVE_HINTS)
        if outcome is None:
            outcome = classify_no_motion(
                net.forward, record.drive_state or DriveState(), hints=GAZEBO_DRIVE_HINTS
            )
        if phrase is None:
            assert outcome.ok
            assert raw["error_message"] is None
            return
        assert not outcome.ok
        assert phrase in outcome.message
        assert raw["error_message"].startswith("Drive preflight failed: ")
        assert phrase in raw["error_message"]

    def test_turn_rates_are_measured_again_and_name_the_floor(
        self, name: str, status: str, phrase: str | None
    ) -> None:
        _, record, samples = _load(name)
        for step in record.yaw_steps:
            for rate, window in (
                (step.ccw_radps, step.ccw_window_s),
                (step.cw_radps, step.cw_window_s),
            ):
                assert rate is not None and window is not None
                measured = measure_turn_rate(_within(samples, window), record.idle_yaw_drift_radps)
                assert measured == pytest.approx(rate, abs=2e-3)
        if record.yaw_floor_radps is not None:
            last = record.yaw_steps[-1]
            assert last.commanded_radps == record.yaw_floor_radps
            assert evaluate_turn_level(last.ccw_radps, last.cw_radps) == "turned"
