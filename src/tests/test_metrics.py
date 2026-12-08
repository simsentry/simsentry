# SPDX-License-Identifier: MIT
"""Tests for simsentry.eval.metrics.

Every test runs without ROS 2: all subprocess calls are mocked.
"""

from __future__ import annotations

import io
import logging
import math
import sqlite3
import struct
import subprocess
import threading
import time
from typing import Sequence
from unittest.mock import MagicMock, patch

import pytest

# The package may not be installed, so add the source tree to sys.path and
# import from there.
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from simsentry.adapters.clock import received_timestamp_s
from simsentry.adapters.ros2_graph import DISCOVERY_SPIN_S
from simsentry.eval.contact_bag import ContactBagError, ContactMessage
from simsentry.eval.metrics import (
    CONTACT_MERGE_WINDOW_S,
    ActorContact,
    CONTACT_RECORDER_LOG_NAME,
    ContactGap,
    CONTACTS_LOG_NAME,
    GROUND_TRUTH_LOG_NAME,
    LOW_SCAN_LOG_NAME,
    ODOM_LOG_NAME,
    SCAN_LOG_NAME,
    MetricsCollector,
    MetricsSnapshot,
    RosbagMetrics,
    ScanLine,
    StreamArrival,
    _ContactBagRecorder,
    _StackTopicRecorder,
    _CoverageTracker,
    TopicStreamReader,
    _contact_document,
    _parse_contacts_log,
    _parse_contacts_sample,
    _check_recording,
    _LostMessageCounter,
    _message_gap,
    _recorded_message,
    _RecordedMessage,
    collect_metrics_during_nav,
    lost_by_sequence_numbers,
    lost_by_stamp_steps,
    parse_contact_stream,
    parse_odom_document,
    parse_scan_line,
    contact_collision_stamps,
    splice_stream_heads,
)
from simsentry.eval.scan_range import nearest_valid_range_m
from simsentry.eval.stack_inputs import StackInputLimits
from simsentry.eval.stack_silence import StackFrames
from simsentry.eval.series import round_track_sample
from simsentry.eval.world_clearance import GapBound
from simsentry.robot_outline import LowScan, RobotOutline, ScanOffset

# A 0.4 m square body centered on base_link with the lidar at its center.
_SQUARE = [(0.2, 0.2), (-0.2, 0.2), (-0.2, -0.2), (0.2, -0.2)]
_SQUARE_OUTLINE = RobotOutline(
    footprint=_SQUARE,
    footprint_source="config",
    scan_offset=ScanOffset(x=0.0, y=0.0, yaw=0.0, frame="base_scan"),
    scan_offset_source="config",
)
_SQUARE_OUTLINE_NO_LIDAR = RobotOutline(footprint=_SQUARE, footprint_source="config")


class _FakeAdapter:
    """Minimal :class:`~simsentry.adapters.isaac.EngineAdapter` stand-in."""

    def __init__(
        self,
        engine_name: str = "gazebo",
        speed_track: list[tuple[float, float, float, float]] | None = None,
        uses_ros2_daemon: bool = True,
    ) -> None:
        self.engine_name = engine_name
        self.uses_ros2_daemon = uses_ros2_daemon
        self._speed_track = speed_track
        self.drain_calls = 0

    @property
    def provides_ground_truth_speed_track(self) -> bool:
        return self._speed_track is not None

    def drain_ground_truth_speed_track(self) -> list[tuple[float, float, float, float]]:
        self.drain_calls += 1
        track = list(self._speed_track or [])
        self._speed_track = [] if self._speed_track is not None else None
        return track


SAMPLE_ODOM_YAML = """\
header:
  stamp:
    sec: 100
    nanosec: 500000000
  frame_id: odom
child_frame_id: base_footprint
pose:
  pose:
    position:
      x: 2.34
      y: -1.56
      z: 0.0
    orientation:
      x: 0.0
      y: 0.0
      z: 0.707
      w: 0.707
  covariance: []
twist:
  twist:
    linear:
      x: 0.15
      y: 0.01
      z: 0.0
    angular:
      x: 0.0
      y: 0.0
      z: 0.02
  covariance: []
---
"""

SAMPLE_ODOM_FAST_YAML = """\
header:
  stamp:
    sec: 101
    nanosec: 0
  frame_id: odom
child_frame_id: base_footprint
pose:
  pose:
    position:
      x: 3.0
      y: -1.0
      z: 0.0
    orientation:
      x: 0.0
      y: 0.0
      z: 0.0
      w: 1.0
  covariance: []
twist:
  twist:
    linear:
      x: 1.50
      y: 0.20
      z: 0.0
    angular:
      x: 0.0
      y: 0.0
      z: 0.0
  covariance: []
---
"""


def _scan_line(
    sec: int,
    nanosec: int,
    ranges: Sequence[float],
    intensities: Sequence[float] = (),
    range_min: float = 0.12,
    angles: tuple[float, float, float] = (-3.14, 3.14, 0.0175),
    received_s: float | None = None,
    sequence: int | str = 7,
    frame_id: str = "base_scan",
) -> str:
    """One LaserScan as ``ros2 topic echo --csv`` prints it, after its message info when *received_s* is given."""
    info = ""
    if received_s is not None:
        info = f"{round(received_s * 1e9) - 50000},{round(received_s * 1e9)},{sequence},None,"
    scalars = (
        f"{sec},{nanosec},{frame_id},{angles[0]},{angles[1]},{angles[2]},0.0,0.0,{range_min},3.5"
    )
    values = ",".join(str(value) for value in (*ranges, *intensities))
    # The echo prints an empty array as one empty field.
    return f"{info}{scalars},{values}{'' if intensities else ','}\n"


SAMPLE_SCAN_LINE = _scan_line(100, 500000000, (0.45, 0.32, math.inf, 0.0, 1.20, 0.28))
SAMPLE_SCAN_CLOSE_LINE = _scan_line(101, 0, (0.03, 0.04, math.inf, 0.0, 1.20, 0.28), range_min=0.02)

SCAN_STREAM_FIXTURES = Path(__file__).parent / "fixtures" / "scan_streams"


def _stream_side_effect(
    odom: str | Sequence[str] = "",
    scan: str | Sequence[str] = "",
    ground_truth: str | Sequence[str] = "",
    low_scan: str | Sequence[str] = "",
):
    """Return a ``popen_session_leader`` side effect that fills the stream logs.

    Each reader hands its open log file as ``stdout``, so writing canned
    documents there is what a live ``ros2 topic echo`` would have done. A
    single document stands for a steady run and is written three times;
    pass a sequence to vary the samples. An empty string leaves that
    topic silent. A scan is one line and takes no separator.
    """
    odom_docs = _documents(odom)
    scan_docs = _documents(scan)
    ground_truth_docs = _documents(ground_truth)
    low_scan_docs = _documents(low_scan)

    def _side_effect(cmd, stdout=None, **kwargs):
        topic = cmd[3]
        if "ground_truth" in topic:
            docs = ground_truth_docs
        elif "scan_low" in topic:
            docs = low_scan_docs
        elif "odom" in topic:
            docs = odom_docs
        elif "scan" in topic:
            docs = scan_docs
        else:
            docs = []
        if stdout is not None and docs:
            separated = docs if docs is scan_docs else [_as_document(doc) for doc in docs]
            stdout.write("".join(separated))
            stdout.flush()
        return _FakePopen()

    return _side_effect


def _documents(canned: str | Sequence[str]) -> list[str]:
    if isinstance(canned, str):
        return [canned] * 3 if canned else []
    return list(canned)


def _as_document(text: str) -> str:
    """Append the ``---`` separator ``ros2 topic echo`` writes after each message."""
    return text if text.endswith("---\n") else f"{text}---\n"


def _message_info(received_s: float) -> str:
    """The info ``ros2 topic echo --include-message-info`` prints before a message, received at *received_s*."""
    return (
        "publication_sequence_number: 7\n"
        f"received_timestamp: {round(received_s * 1e9)}\n"
        "reception_sequence_number: null\n"
        f"source_timestamp: {round(received_s * 1e9) - 50000}\n"
    )


@pytest.fixture(autouse=True)
def _no_real_process_teardown():
    """Keep a fake stream reader's teardown away from a real process group."""
    with patch("simsentry.eval.metrics.terminate_process_group"):
        yield


class TestSourceCoverageCollection:
    """The collector records how much of the run each source's samples span."""

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_snapshot_records_coverage_and_clock_stamps(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        clock = iter([50.0, 75.0])
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            sim_clock=lambda: next(clock),
            work_dir=tmp_path,
        )
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        assert snap.start_stamp_s == 50.0
        assert snap.stop_stamp_s == 75.0
        assert snap.odom_coverage.samples >= 1
        assert snap.odom_coverage.first_stamp_s == pytest.approx(100.5)
        assert snap.odom_coverage.last_stamp_s == pytest.approx(100.5)
        assert snap.scan_coverage.samples >= 1
        assert snap.scan_coverage.last_stamp_s == pytest.approx(100.5)
        assert snap.contact_coverage is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_scan_with_nothing_in_range_still_counts_as_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """An empty-handed lidar answered; only a silent one is a coverage gap."""
        empty_scan = _scan_line(100, 500000000, (math.inf, math.inf, 0.0))
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, empty_scan)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        assert snap.scan_coverage.samples >= 1
        assert snap.scan_coverage.last_stamp_s == pytest.approx(100.5)
        assert snap.min_clearance_m is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_no_sim_clock_leaves_the_stamps_unset(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.start_stamp_s is None
        assert snap.stop_stamp_s is None

    def test_tracker_measures_gaps_and_ignores_backward_steps(self) -> None:
        tracker = _CoverageTracker()
        for stamp in (10.0, 11.0, 10.98, 41.0, None, 42.0):
            tracker.add(stamp)
        coverage = tracker.snapshot()
        assert coverage.samples == 6
        assert coverage.first_stamp_s == 10.0
        assert coverage.last_stamp_s == 42.0
        assert coverage.max_gap_s == pytest.approx(30.0)

    def test_tracker_with_one_sample_has_no_gap(self) -> None:
        tracker = _CoverageTracker()
        tracker.add(5.0)
        coverage = tracker.snapshot()
        assert coverage.samples == 1
        assert coverage.first_stamp_s == coverage.last_stamp_s == 5.0
        assert coverage.max_gap_s is None


class TestMetricsSnapshot:
    """Verify Pydantic model defaults and field types."""

    def test_defaults(self) -> None:
        snap = MetricsSnapshot()
        # Defaults to None so the gate SKIPs if the contact poller never ran.
        assert snap.collision_count is None
        # The gate counts for itself; the field is set after navigation.
        assert snap.forbidden_zone_entries is None
        assert snap.min_clearance_m is None
        assert snap.min_clearance_stamp_s is None
        assert snap.goal_reached is False
        assert snap.nav_reported_status is None
        assert snap.nav2_drive is None
        assert snap.end_belief_error is None
        assert snap.end_distance_to_goal_m is None
        assert snap.end_pose is None
        assert snap.max_speed_mps is None
        assert snap.sample_count == 0
        assert snap.duration_s == 0.0
        assert snap.speed_track == []
        assert snap.rosbag_metrics is None
        assert snap.engine == "gazebo"

    def test_end_distance_round_trip(self) -> None:
        snap = MetricsSnapshot(goal_reached=False, end_distance_to_goal_m=5.98)
        restored = MetricsSnapshot(**snap.model_dump())
        assert restored.end_distance_to_goal_m == 5.98

    def test_custom_values(self) -> None:
        snap = MetricsSnapshot(
            collision_count=2,
            min_clearance_m=0.15,
            max_speed_mps=1.1,
            sample_count=42,
            duration_s=10.5,
            goal_reached=True,
            speed_track=[(0.5, 1.0, 2.0, 0.0, 1.1)],
        )
        assert snap.collision_count == 2
        assert snap.min_clearance_m == 0.15
        assert snap.max_speed_mps == 1.1
        assert snap.sample_count == 42
        assert snap.goal_reached is True
        assert snap.speed_track == [(0.5, 1.0, 2.0, 0.0, 1.1)]

    def test_serialization_round_trip(self) -> None:
        snap = MetricsSnapshot(collision_count=1, min_clearance_m=0.3)
        data = snap.model_dump()
        restored = MetricsSnapshot(**data)
        assert restored == snap

    def test_clearance_fields_default_unset_and_round_trip(self) -> None:
        assert MetricsSnapshot().min_lidar_range_m is None
        assert MetricsSnapshot().clearance_skip_reason is None
        snap = MetricsSnapshot(
            min_clearance_m=0.05,
            min_clearance_stamp_s=12.5,
            clearance_body="dynamic_actor_0 (human)",
            clearance_source="ground-truth",
            clearance_samples=[(12.0, 0.4), (12.5, 0.05)],
            clearance_gap=GapBound(bound_m=0.04, start_s=12.0, end_s=12.5, body="rack_0"),
            min_lidar_range_m=0.25,
        )
        assert MetricsSnapshot(**snap.model_dump()) == snap
        assert MetricsSnapshot().clearance_gap is None
        rb = RosbagMetrics(min_lidar_range_m=0.3)
        assert RosbagMetrics(**rb.model_dump()) == rb

    def test_rosbag_metrics_hydration(self) -> None:
        """``rosbag_metrics`` accepts a nested ``RosbagMetrics`` instance."""
        rb = RosbagMetrics(max_speed_mps=1.4, min_lidar_range_m=0.22)
        snap = MetricsSnapshot(max_speed_mps=1.1, rosbag_metrics=rb)
        assert snap.rosbag_metrics is not None
        assert snap.rosbag_metrics.max_speed_mps == 1.4
        assert snap.rosbag_metrics.min_lidar_range_m == 0.22
        # The polling values are kept alongside the rosbag values.
        assert snap.max_speed_mps == 1.1

    def test_engine_round_trip(self) -> None:
        """``engine`` survives JSON serialization in both literal values."""
        for engine in ("gazebo", "isaac"):
            snap = MetricsSnapshot(engine=engine)
            restored = MetricsSnapshot(**snap.model_dump())
            assert restored.engine == engine

    def test_invalid_engine_rejected(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            MetricsSnapshot(engine="bogus")  # type: ignore[arg-type]

    def test_rejects_unknown_key(self) -> None:
        from pydantic import ValidationError

        snap = MetricsSnapshot(collision_count=1, min_clearance_m=0.3)
        with pytest.raises(ValidationError):
            MetricsSnapshot.model_validate({**snap.model_dump(), "bogus": 1})

    def test_rosbag_metrics_round_trip(self) -> None:
        """Serializing and re-parsing preserves the nested rosbag metrics."""
        rb = RosbagMetrics(
            max_speed_mps=0.9,
            min_lidar_range_m=0.31,
            speed_samples=[(0.0, 0.2), (1.0, 0.9)],
            message_counts={"/odom": 30, "/scan": 20},
            bag_duration_s=1.5,
        )
        snap = MetricsSnapshot(rosbag_metrics=rb)
        restored = MetricsSnapshot(**snap.model_dump())
        assert restored.rosbag_metrics is not None
        assert restored.rosbag_metrics == rb


class TestRosbagMetricsModel:
    """Defaults, validation, and strictness of the Pro rosbag metrics."""

    def test_defaults_are_empty(self) -> None:
        rb = RosbagMetrics()
        assert rb.max_speed_mps is None
        assert rb.min_lidar_range_m is None
        assert rb.speed_samples == []
        assert rb.message_counts == {}
        assert rb.bag_duration_s == 0.0

    def test_collision_count_field_rejected(self) -> None:
        """Rosbag does not track collisions, so ``extra='forbid'`` rejects the field."""
        with pytest.raises(Exception):
            RosbagMetrics(collision_count=1)  # type: ignore[call-arg]

    def test_full_population(self) -> None:
        rb = RosbagMetrics(
            max_speed_mps=1.2,
            min_lidar_range_m=0.4,
            speed_samples=[(0.0, 0.0), (0.5, 1.2)],
            message_counts={"/odom": 50, "/scan": 30},
            bag_duration_s=10.0,
        )
        assert rb.max_speed_mps == 1.2
        assert rb.min_lidar_range_m == 0.4
        assert len(rb.speed_samples) == 2
        assert rb.message_counts["/odom"] == 50

    def test_extra_forbid(self) -> None:
        """``extra='forbid'`` rejects unknown keys, like every other model here."""
        with pytest.raises(Exception):
            RosbagMetrics(unexpected_field=1)  # type: ignore[call-arg]

    def test_none_floats_allowed(self) -> None:
        """Missing topics in the bag produce ``None`` floats rather than 0."""
        rb = RosbagMetrics(max_speed_mps=None, min_lidar_range_m=None)
        assert rb.max_speed_mps is None
        assert rb.min_lidar_range_m is None


class TestOdomParsing:
    """Verify ``parse_odom_document`` extracts (t, x, y, yaw, speed) from one echo document."""

    def test_normal_odom(self) -> None:
        result = parse_odom_document(SAMPLE_ODOM_YAML)
        assert result is not None
        t, x, y, yaw, speed = result
        assert t == pytest.approx(100.5)
        assert x == pytest.approx(2.34)
        assert y == pytest.approx(-1.56)
        # The fixture's quaternion is a quarter turn about z.
        assert yaw == pytest.approx(math.pi / 2, abs=1e-3)
        # speed = sqrt(0.15² + 0.01²)
        expected_speed = (0.15**2 + 0.01**2) ** 0.5
        assert speed == round(expected_speed, 4)

    def test_fast_odom(self) -> None:
        result = parse_odom_document(SAMPLE_ODOM_FAST_YAML)
        assert result is not None
        _, _, _, _, speed = result
        expected = (1.50**2 + 0.20**2) ** 0.5
        assert speed == round(expected, 4)

    def test_samples_are_rounded_to_series_precision(self) -> None:
        """Positions, yaw and speed round to four decimals, the stamp to three."""
        result = parse_odom_document(SAMPLE_ODOM_FAST_YAML)
        assert result is not None
        assert result == round_track_sample(*result)

    def test_odom_without_a_stamp_is_dropped(self) -> None:
        """A sample that cannot be placed on the sim clock is no sample."""
        unstamped = SAMPLE_ODOM_YAML.split("  frame_id: odom\n", 1)[1]
        assert parse_odom_document(unstamped) is None

    def test_odom_unparseable(self) -> None:
        assert parse_odom_document("garbage output\n") is None

    def test_empty_document_is_dropped(self) -> None:
        assert parse_odom_document("") is None


_BUMPER_STREAM = (
    "header:\n  stamp:\n    sec: 12\n    nanosec: 500000000\n  frame_id: wheel_left_link\n"
    "states:\n"
    "- info: 'Debug:  i: (1/1)     my_geom: [robot::wheel_left_link::collision]'\n"
    "  collision1_name: robot::wheel_left_link::collision\n"
    "  collision2_name: ground_plane::link::collision\n"
    "  wrenches:\n  - force:\n      x: -0.1\n      y: 0.0\n      z: 10.6\n"
    "    torque:\n      x: 0.0\n      y: 0.0\n      z: 0.0\n"
    "  total_wrench:\n    force:\n      x: -0.1\n      y: 0.0\n      z: 10.6\n"
    "    torque:\n      x: 0.0\n      y: 0.0\n      z: 0.0\n"
    "  contact_positions:\n  - x: -17.9\n    y: 2.1\n    z: 0.0\n"
    "  contact_normals:\n  - x: 0.0\n    y: 0.0\n    z: 1.0\n"
    "  depths:\n  - 0.002\n"
    "---\n"
    "header:\n  stamp:\n    sec: 13\n    nanosec: 0\n  frame_id: base_link\n"
    "states:\n"
    "- info: 'Debug:  i: (1/1)     my_geom: [robot::base_link::collision]'\n"
    "  collision1_name: robot::base_link::collision\n"
    "  collision2_name: pallet_7::link::collision\n"
    "  wrenches:\n  - force:\n      x: 3.0\n      y: 0.0\n      z: 0.0\n"
    "    torque:\n      x: 0.0\n      y: 0.0\n      z: 0.0\n"
    "  contact_positions:\n  - x: 1.0\n    y: 2.0\n    z: 0.1\n"
    "  depths:\n  - 0.01\n"
    "---\n"
    "header:\n  stamp:\n    sec: 14\n    nanosec: 0\n  frame_id: base_link\nstates: []\n---\n"
)


class TestContactDocument:
    """The contact log the bag is read into parses the way the echo's own output does."""

    _MESSAGES = (
        ContactMessage(
            12,
            500_000_000,
            "wheel_left_link",
            (("robot::wheel_left_link::collision", "ground_plane::link::collision"),),
        ),
        ContactMessage(
            13, 0, "base_link", (("robot::base_link::collision", "pallet_7::link::collision"),)
        ),
        ContactMessage(14, 0, "base_link", ()),
    )

    def test_the_written_log_parses_to_the_echo_summary(self) -> None:
        written = "".join(_contact_document(m) for m in self._MESSAGES)
        assert parse_contact_stream(io.StringIO(written)) == parse_contact_stream(
            io.StringIO(_BUMPER_STREAM)
        )

    def test_a_document_holds_the_lines_the_parser_reads(self) -> None:
        assert _contact_document(self._MESSAGES[1]) == (
            "header:\n  stamp:\n    sec: 13\n    nanosec: 0\n  frame_id: base_link\n"
            "states:\n"
            "- collision1_name: robot::base_link::collision\n"
            "  collision2_name: pallet_7::link::collision\n"
            "---\n"
        )

    def test_an_empty_name_is_not_read_as_the_next_line(self) -> None:
        """A bare empty value would let the parser take the next key for the name."""
        message = ContactMessage(13, 0, "", (("", "ground_plane::link::collision"),))
        sample = _parse_contacts_sample(_contact_document(message))
        assert sample is not None
        assert sample.frame == "''"
        assert sample.in_contact is False


def _contacts_doc(frame: str, sec: int, *, floor: bool = True, empty: bool = False) -> str:
    """One contacts document, reduced to the lines the parser reads."""
    header = f"header:\n  stamp:\n    sec: {sec}\n    nanosec: 0\n  frame_id: {frame}\n"
    if empty:
        return header + "states: []\n---\n"
    other = "ground_plane::link::collision" if floor else "rack_3::link::collision"
    return (
        header
        + f"states:\n  collision1_name: robot::{frame}::collision\n  collision2_name: {other}\n---\n"
    )


class TestPerBumperGaps:
    """Every message of every bumper is recorded, so every silence is a gap."""

    def test_silence_between_two_floor_messages_is_a_gap(self) -> None:
        stream = _contacts_doc("wheel_left_link", 10) + _contacts_doc("wheel_left_link", 50)
        summary = parse_contact_stream(io.StringIO(stream))
        assert summary is not None
        assert summary.coverage_by_bumper["wheel_left_link"].max_gap_s == 40.0

    def test_silence_after_a_contact_is_a_gap(self) -> None:
        stream = _contacts_doc("base_link", 10, floor=False) + _contacts_doc(
            "base_link", 50, empty=True
        )
        summary = parse_contact_stream(io.StringIO(stream))
        assert summary is not None
        assert summary.coverage_by_bumper["base_link"].max_gap_s == 40.0

    def test_one_bumper_publishing_does_not_hide_another_bumpers_silence(self) -> None:
        stream = (
            _contacts_doc("caster_back_left_link", 10)
            + "".join(_contacts_doc("base_link", sec, empty=True) for sec in range(10, 51))
            + _contacts_doc("caster_back_left_link", 50)
        )
        summary = parse_contact_stream(io.StringIO(stream))
        assert summary is not None
        assert summary.coverage.max_gap_s == 1.0
        assert summary.coverage_by_bumper["caster_back_left_link"].max_gap_s == 40.0


class TestScanLine:
    """One ``ros2 topic echo --csv`` line of a LaserScan gives its stamp, its ranges and its message info."""

    def test_a_scan_with_no_intensities_ends_in_an_empty_field(self) -> None:
        scan = parse_scan_line(SAMPLE_SCAN_LINE, message_info=False)
        assert scan == ScanLine(
            100_500_000_000, None, None, "base_scan", 0.12, [0.45, 0.32, math.inf, 0.0, 1.2, 0.28]
        )

    def test_the_first_half_is_the_ranges_when_the_scan_has_intensities(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6, 0.7), (47.0, 48.0, 49.0), angles=(0.0, 0.2, 0.1))
        assert parse_scan_line(line, message_info=False).ranges == [0.5, 0.6, 0.7]

    def test_an_angle_max_one_step_past_the_last_ray_counts_the_same_rays(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6, 0.7), (47.0, 48.0, 49.0), angles=(0.0, 0.3, 0.1))
        assert parse_scan_line(line, message_info=False).ranges == [0.5, 0.6, 0.7]

    def test_a_clockwise_scan_with_intensities_gives_its_ranges(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6, 0.7), (47.0, 48.0, 49.0), angles=(0.2, 0.0, -0.1))
        assert parse_scan_line(line, message_info=False).ranges == [0.5, 0.6, 0.7]

    def test_ranges_that_cannot_be_told_from_the_intensities_keep_the_message(self) -> None:
        """Intensities of another length than the ranges cannot be told from them."""
        line = _scan_line(7, 250000000, [0.5] * 8, (47.0, 48.0), angles=(0.0, 0.7, 0.1))
        scan = parse_scan_line(line, message_info=False)
        assert scan.stamp_ns == 7_250_000_000
        assert scan.ranges is None

    def test_intensities_three_longer_than_the_ranges_give_no_ranges(self) -> None:
        line = _scan_line(7, 0, [2.0] * 6, [0.5] * 9, angles=(0.0, 0.6, 0.1))
        assert parse_scan_line(line, message_info=False).ranges is None

    def test_intensities_two_longer_than_the_ranges_split_one_value_late(self) -> None:
        """With ``angle_max`` one step past the last ray, the half fits the angles and holds an intensity."""
        line = _scan_line(7, 0, [2.0] * 6, [0.5] * 8, angles=(0.0, 0.6, 0.1))
        assert parse_scan_line(line, message_info=False).ranges == [2.0] * 6 + [0.5]

    @pytest.mark.parametrize("angle_max", [0.5, 0.6], ids=["last ray", "one step past"])
    def test_intensities_two_shorter_than_the_ranges_split_one_value_early(
        self, angle_max: float
    ) -> None:
        """With either ``angle_max``, the half fits the angles and leaves out the last ray."""
        line = _scan_line(7, 0, [2.0] * 5 + [0.3], [47.0] * 4, angles=(0.0, angle_max, 0.1))
        assert parse_scan_line(line, message_info=False).ranges == [2.0] * 5

    def test_intensities_four_shorter_than_the_ranges_split_two_values_early(self) -> None:
        """With ``angle_max`` the last ray's angle, the half fits the angles and leaves out two rays."""
        line = _scan_line(7, 0, [2.0] * 6 + [0.3, 0.3], [47.0] * 4, angles=(0.0, 0.7, 0.1))
        assert parse_scan_line(line, message_info=False).ranges == [2.0] * 6

    def test_no_intensities_needs_no_angles(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6, 0.7), angles=(0.0, 0.0, 0.0))
        assert parse_scan_line(line, message_info=False).ranges == [0.5, 0.6, 0.7]

    def test_intensities_with_a_zero_angle_step_give_no_ranges(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6), (47.0, 48.0), angles=(0.0, 0.0, 0.0))
        assert parse_scan_line(line, message_info=False).ranges is None

    def test_two_empty_arrays_give_no_ray(self) -> None:
        assert parse_scan_line(_scan_line(7, 0, ()), message_info=False).ranges == []

    def test_the_message_info_gives_the_receive_time_and_the_sequence_number(self) -> None:
        line = _scan_line(100, 500000000, (0.45, 0.28), received_s=1000.25, sequence=41)
        scan = parse_scan_line(line, message_info=True)
        assert scan.received_s == pytest.approx(1000.25)
        assert scan.sequence == 41
        assert scan.stamp_ns == 100_500_000_000
        assert scan.ranges == [0.45, 0.28]

    def test_a_sequence_number_the_echo_does_not_print_is_none(self) -> None:
        line = _scan_line(100, 0, (0.45,), received_s=1000.25, sequence="None")
        assert parse_scan_line(line, message_info=True).sequence is None

    def test_an_unreadable_range_is_nan_and_keeps_its_place(self) -> None:
        line = _scan_line(7, 0, (0.5, 0.6, 0.7)).replace("0.6", "...")
        ranges = parse_scan_line(line, message_info=False).ranges
        assert ranges[0] == 0.5 and math.isnan(ranges[1]) and ranges[2] == 0.7

    @pytest.mark.parametrize(
        "line",
        [
            "2026-11-15 18:20:59.123 [RTPS_TRANSPORT_SHM Error] Failed init_port\n",
            "100,500000000,base_scan,-3.14\n",
            "100,500000000,base_scan,-3.14,3.14,x,0.0,0.0,0.12,3.5,0.45,\n",
            "\n",
        ],
    )
    def test_a_line_that_is_no_scan_is_none(self, line: str) -> None:
        assert parse_scan_line(line, message_info=False) is None

    def test_a_line_with_no_message_info_is_none_where_the_info_is_expected(self) -> None:
        assert parse_scan_line(SAMPLE_SCAN_LINE, message_info=True) is None

    def test_jazzy_echo_output_reads_whole(self) -> None:
        """The echo's own lines on Jazzy: 360 ranges, no intensities, ``angle_max`` one step past the last ray."""
        lines = (SCAN_STREAM_FIXTURES / "jazzy.log").read_text(encoding="utf-8").splitlines()
        scans = [parse_scan_line(line, message_info=True) for line in lines if line[:1].isdigit()]
        assert [scan.sequence for scan in scans] == [1, 2, 3]
        assert [scan.stamp_ns for scan in scans] == [
            100_000_000_000,
            100_033_333_333,
            100_066_666_666,
        ]
        assert {len(scan.ranges) for scan in scans} == {360}
        assert scans[0].received_s == pytest.approx(1794766868.864319)
        assert nearest_valid_range_m(scans[0].ranges, scans[0].range_min) == 0.30839094519615173
        assert sum(1 for value in scans[0].ranges if math.isinf(value)) == 14

    def test_humble_echo_output_reads_whole(self) -> None:
        """The echo's own lines on Humble: 360 ranges and 360 intensities, ``angle_max`` the last ray's angle."""
        lines = (SCAN_STREAM_FIXTURES / "humble.log").read_text(encoding="utf-8").splitlines()
        scans = [parse_scan_line(line, message_info=False) for line in lines]
        assert [scan.stamp_ns for scan in scans] == [
            100_000_000_000,
            100_200_000_000,
            100_400_000_000,
        ]
        assert {len(scan.ranges) for scan in scans} == {360}
        assert {scan.sequence for scan in scans} == {None}
        assert nearest_valid_range_m(scans[0].ranges, scans[0].range_min) == 0.30839094519615173


class TestLostMessageCounts:
    """The messages a stream did not record, by sequence number and by stamp step."""

    def test_sequence_numbers_count_every_skipped_number(self) -> None:
        assert lost_by_sequence_numbers([432, 433, 435, 438, 439]) == 3

    def test_whole_sequence_numbers_count_nothing(self) -> None:
        assert lost_by_sequence_numbers([5, 6, 7]) == 0

    @pytest.mark.parametrize(
        "sequences",
        [[], [5], [5, None, 7], [5, 6, 6], [5, 9, 2, 3]],
        ids=["none", "one", "a missing number", "a repeated number", "two publishers"],
    )
    def test_sequence_numbers_that_cannot_be_counted_give_none(self, sequences: list) -> None:
        assert lost_by_sequence_numbers(sequences) is None

    def test_stamp_steps_count_the_whole_steps_a_long_step_skipped(self) -> None:
        period = 33_333_333
        stamps = [k * period for k in (0, 1, 2, 3, 5, 6, 9, 10)]
        assert lost_by_stamp_steps(stamps) == 3

    def test_even_stamp_steps_count_nothing(self) -> None:
        assert lost_by_stamp_steps([k * 200_000_000 for k in range(20)]) == 0

    def test_the_usual_step_holds_when_most_messages_are_lost(self) -> None:
        """A subscriber far behind records its first messages in a row and then every fourth."""
        period = 10_000_000
        kept = [0, 1, 2, 3, 4, *range(8, 400, 4)]
        assert lost_by_stamp_steps([k * period for k in kept]) == 396 + 1 - len(kept)

    def test_stamps_that_vary_by_a_few_percent_share_one_usual_step(self) -> None:
        steps_ms = [196, 200, 204, 198, 200, 400, 197, 203]
        stamps = [0]
        for step in steps_ms:
            stamps.append(stamps[-1] + step * 1_000_000)
        assert lost_by_stamp_steps(stamps) == 1

    def test_one_short_step_is_not_the_usual_step(self) -> None:
        stamps = [0, 100, 200, 250, 350, 450, 550]
        assert lost_by_stamp_steps(stamps) == 0

    def test_a_backward_stamp_is_no_step(self) -> None:
        assert lost_by_stamp_steps([0, 100, 200, 150, 300, 400]) == 0

    @pytest.mark.parametrize("stamps", [[], [0], [0, 100], [0, 100, 300], [0, 100, 300, 700]])
    def test_fewer_than_three_equal_steps_give_none(self, stamps: list[int]) -> None:
        assert lost_by_stamp_steps(stamps) is None

    @staticmethod
    def _two_publishers(
        frames: tuple[str, str], sequences: bool
    ) -> tuple[_LostMessageCounter, list[int]]:
        """Two 10 Hz publishers 30 ms apart, 50 scans each and none lost."""
        counter = _LostMessageCounter()
        stamps = []
        for number in range(50):
            for offset_ns, frame_id in zip((0, 30_000_000), frames):
                stamps.append(number * 100_000_000 + offset_ns)
                counter.add(stamps[-1], number + 1 if sequences else None, frame_id)
        return counter, stamps

    def test_sequence_numbers_that_do_not_rise_give_no_count(self) -> None:
        counter, stamps = self._two_publishers(("base_scan", "base_scan"), sequences=True)
        assert lost_by_stamp_steps(stamps) == 49
        assert counter.count() == (None, None)

    def test_scans_of_two_frames_give_no_count(self) -> None:
        counter, _ = self._two_publishers(("front_laser", "rear_laser"), sequences=False)
        assert counter.count() == (None, None)

    def test_two_publishers_of_one_frame_read_as_losses_without_sequence_numbers(self) -> None:
        """The stamps cannot tell them from one lidar that lost every other scan."""
        counter, _ = self._two_publishers(("base_scan", "base_scan"), sequences=False)
        assert counter.count() == (49, "stamps")

    def test_one_frame_and_rising_numbers_count_from_the_numbers(self) -> None:
        counter = _LostMessageCounter()
        for sequence in (11, 12, 14):
            counter.add(sequence * 100_000_000, sequence, "base_scan")
        assert counter.count() == (1, "sequence_numbers")


class TestScanStreamReading:
    """The collector's reading of the ``/scan`` stream: the raw minimum, the coverage and the lost messages."""

    @staticmethod
    def _collector(tmp_path: Path, distro: str = "humble") -> MetricsCollector:
        return MetricsCollector(
            adapter=_FakeAdapter(), work_dir=tmp_path, env={"ROS_DISTRO": distro}
        )

    def test_a_scan_gives_its_stamp_and_its_nearest_valid_range(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents([SAMPLE_SCAN_LINE])
        snap = collector.stop()
        assert snap.min_lidar_range_m == pytest.approx(0.28)
        assert snap.scan_coverage.samples == 1
        assert snap.scan_coverage.first_stamp_s == pytest.approx(100.5)

    def test_readings_below_range_min_are_left_out(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents([_scan_line(100, 0, (0.05, 0.30, math.inf, 0.0))])
        assert collector.stop().min_lidar_range_m == pytest.approx(0.30)

    def test_a_scan_with_nothing_in_range_is_coverage_without_a_range(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents([_scan_line(100, 0, (0.0, math.inf, 0.05))])
        snap = collector.stop()
        assert snap.min_lidar_range_m is None
        assert snap.scan_coverage.samples == 1

    def test_a_scan_with_no_readable_ranges_counts_as_a_message_and_is_named(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        collector = self._collector(tmp_path)
        unreadable = _scan_line(100, 0, [0.5] * 8, (47.0, 48.0), angles=(0.0, 0.7, 0.1))
        collector._record_scan_documents([unreadable, SAMPLE_SCAN_LINE])
        with caplog.at_level(logging.WARNING):
            snap = collector.stop()
        assert snap.scan_coverage.samples == 2
        assert snap.min_lidar_range_m == pytest.approx(0.28)
        assert any(
            "1 of 2 /scan messages gave no lidar minimum" in record.message
            for record in caplog.records
        )

    def test_a_line_that_is_no_scan_is_no_sample(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents(["100,500000000,base_scan\n"])
        assert collector.stop().scan_coverage.samples == 0

    def test_on_jazzy_the_lost_messages_come_from_the_sequence_numbers(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        collector = self._collector(tmp_path, "jazzy")
        lines = [
            _scan_line(
                100, tick * 100_000_000, (0.45,), received_s=1000.0 + tick, sequence=sequence
            )
            for tick, sequence in enumerate((11, 12, 14, 17))
        ]
        collector._record_scan_documents(lines)
        with caplog.at_level(logging.WARNING):
            coverage = collector.stop().scan_coverage
        assert coverage.samples == 4
        assert coverage.lost_messages == 3
        assert coverage.lost_messages_source == "sequence_numbers"
        assert any(
            "3 /scan messages are missing between the 4 recorded, counted from the publisher's "
            "sequence numbers" in record.message
            for record in caplog.records
        )

    def test_on_humble_the_lost_messages_come_from_the_stamp_steps(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        collector = self._collector(tmp_path)
        lines = [
            _scan_line(100 + tick // 5, tick % 5 * 200_000_000, (0.45,))
            for tick in (0, 1, 2, 3, 5, 6)
        ]
        collector._record_scan_documents(lines)
        with caplog.at_level(logging.WARNING):
            coverage = collector.stop().scan_coverage
        assert coverage.lost_messages == 1
        assert coverage.lost_messages_source == "stamps"
        assert any(
            "1 /scan message is missing between the 6 recorded, counted from the steps between "
            "their stamps" in record.message
            for record in caplog.records
        )

    def test_a_stream_that_kept_every_message_counts_none_lost_and_warns_of_nothing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents(
            [_scan_line(100 + tick // 5, tick % 5 * 200_000_000, (0.45,)) for tick in range(8)]
        )
        with caplog.at_level(logging.WARNING):
            coverage = collector.stop().scan_coverage
        assert coverage.lost_messages == 0
        assert not [record for record in caplog.records if "Scan stream" in record.message]

    def test_scans_of_two_frames_leave_the_count_unset(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents(
            [
                _scan_line(100 + tick // 5, tick % 5 * 200_000_000, (0.45,), frame_id=frame_id)
                for tick in (0, 1, 2, 3, 5, 6)
                for frame_id in ("front_laser", "rear_laser")
            ]
        )
        coverage = collector.stop().scan_coverage
        assert coverage.samples == 12
        assert coverage.lost_messages is None
        assert coverage.lost_messages_source is None

    def test_too_few_scans_leave_the_count_unset(self, tmp_path: Path) -> None:
        collector = self._collector(tmp_path)
        collector._record_scan_documents([SAMPLE_SCAN_LINE])
        coverage = collector.stop().scan_coverage
        assert coverage.lost_messages is None
        assert coverage.lost_messages_source is None

    def test_the_other_sources_count_no_lost_messages(self, tmp_path: Path) -> None:
        snap = self._collector(tmp_path).stop()
        assert snap.odom_coverage.lost_messages is None


# Empty ``states: []`` echo: no contact on this link.
SAMPLE_CONTACTS_EMPTY = """\
header:
  stamp:
    sec: 123
    nanosec: 456789000
  frame_id: base_link
states: []
---
"""


# Wheel resting on the ground plane should classify as not-in-contact.
SAMPLE_CONTACTS_GROUND_ONLY = """\
header:
  stamp:
    sec: 123
    nanosec: 500000000
  frame_id: wheel_left_link
states:
- info: collision between wheel_left_link and ground_plane
  collision1_name: turtlebot3_waffle::wheel_left_link::collision
  collision2_name: ground_plane::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
---
"""


# Body link hitting a wall: single non-ground contact.
SAMPLE_CONTACTS_BODY_WALL = """\
header:
  stamp:
    sec: 124
    nanosec: 0
  frame_id: base_link
states:
- info: collision between base_link and close_wall
  collision1_name: turtlebot3_waffle::base_link::base_collision
  collision2_name: close_wall::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
---
"""


# Mixed ground + wall contacts in one echo classifies as in-contact.
SAMPLE_CONTACTS_MIXED = """\
header:
  stamp:
    sec: 124
    nanosec: 500000000
  frame_id: base_link
states:
- info: ground contact
  collision1_name: turtlebot3_waffle::base_link::base_collision
  collision2_name: ground_plane::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
- info: wall contact
  collision1_name: turtlebot3_waffle::base_link::base_collision
  collision2_name: close_wall::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
---
"""


# Left wheel touching a non-ground body (the actor cylinder reaches the
# floor so wheels pick it up alongside any ground contact).
SAMPLE_CONTACTS_WHEEL_LEFT_WALL = """\
header:
  stamp:
    sec: 125
    nanosec: 0
  frame_id: wheel_left_link
states:
- info: collision between wheel_left and close_wall
  collision1_name: turtlebot3_waffle::wheel_left_link::collision
  collision2_name: close_wall::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
---
"""


# Right wheel touching a non-ground body.
SAMPLE_CONTACTS_WHEEL_RIGHT_WALL = """\
header:
  stamp:
    sec: 125
    nanosec: 500000000
  frame_id: wheel_right_link
states:
- info: collision between wheel_right and close_wall
  collision1_name: turtlebot3_waffle::wheel_right_link::collision
  collision2_name: close_wall::link::collision
  wrenches: []
  total_wrench: {}
  contact_positions: []
  contact_normals: []
  depths: []
---
"""


_LOW_SCAN = LowScan(
    topic="/scan_low",
    origin=ScanOffset(x=0.1, y=0.0, yaw=0.0, frame="low_lidar"),
)


class TestLowScan:
    """A robot's low scan is streamed beside ``/scan`` for its coverage."""

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_on_jazzy_the_low_scan_streams_csv_lines_with_their_info(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(
            SAMPLE_ODOM_YAML,
            "",
            low_scan=[
                _scan_line(
                    100,
                    600000000,
                    (2.0, 2.0, 0.12, 2.0),
                    intensities=(0.0, 0.0, 0.0, 0.0),
                    angles=(-math.pi, math.pi / 2, math.pi / 2),
                    received_s=1000.25,
                    frame_id="low_lidar",
                ),
                "A message was lost!!!\n\ttotal count change:1\n",
            ],
        )
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            poll_interval_s=0.01,
            low_scan=_LOW_SCAN,
            env={"ROS_DISTRO": "jazzy"},
        )
        assert c._low_scan_stream is not None
        assert c._low_scan_stream.log_path == tmp_path / LOW_SCAN_LOG_NAME
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        low_cmd = next(
            call.args[0] for call in mock_popen.call_args_list if call.args[0][3] == "/scan_low"
        )
        assert low_cmd[-3:] == ["--full-length", "--csv", "--include-message-info"]
        assert snap.low_scan_coverage is not None
        assert snap.low_scan_coverage.samples == 1
        assert snap.low_scan_coverage.first_stamp_s == pytest.approx(100.6)

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_low_scan_sets_no_lidar_minimum(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """Its rays behind the lidar read the robot's own body."""
        mock_popen.side_effect = _stream_side_effect(
            SAMPLE_ODOM_YAML,
            SAMPLE_SCAN_LINE,
            low_scan=_scan_line(100, 600000000, (0.05, 2.0, 1.0, 2.0), frame_id="low_lidar"),
        )
        c = MetricsCollector(
            adapter=_FakeAdapter(), work_dir=tmp_path, poll_interval_s=0.01, low_scan=_LOW_SCAN
        )
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        assert snap.low_scan_coverage is not None
        assert snap.low_scan_coverage.samples >= 1
        assert snap.min_lidar_range_m == pytest.approx(0.28)

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_low_scan_that_publishes_nothing_has_empty_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(
            adapter=_FakeAdapter(), work_dir=tmp_path, poll_interval_s=0.01, low_scan=_LOW_SCAN
        )
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        assert snap.low_scan_coverage is not None
        assert snap.low_scan_coverage.samples == 0

    def test_the_low_scan_coverage_counts_its_lost_messages(self, tmp_path: Path) -> None:
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            low_scan=_LOW_SCAN,
            env={"ROS_DISTRO": "jazzy"},
        )
        c._record_low_scan_documents(
            [
                _scan_line(
                    100,
                    tick * 100_000_000,
                    (2.0,),
                    received_s=1000.0 + tick,
                    sequence=sequence,
                    frame_id="low_lidar",
                )
                for tick, sequence in enumerate((11, 12, 14, 17))
            ]
        )
        coverage = c.stop().low_scan_coverage
        assert coverage is not None
        assert coverage.samples == 4
        assert coverage.lost_messages == 3
        assert coverage.lost_messages_source == "sequence_numbers"

    def test_a_robot_without_one_streams_no_low_scan(self, tmp_path: Path) -> None:
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path)
        assert c._low_scan_stream is None
        assert c.stop().low_scan_coverage is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_reader_exits_name_an_exited_low_scan_reader(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        def _side_effect(cmd, stdout=None, **kwargs):
            if cmd[3] == _LOW_SCAN.topic:
                stdout.write(_DAEMON_FAULT_TRACEBACK)
                stdout.flush()
                return _FailedPopen()
            return _FakePopen()

        mock_popen.side_effect = _side_effect
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            poll_interval_s=0.01,
            low_scan=_LOW_SCAN,
        )
        c.start()
        try:
            assert c.reader_exits(["/odom", "/scan", _LOW_SCAN.topic]) == [
                f'the {_LOW_SCAN.topic} subscriber exited with code 1 after printing "{_DAEMON_FAULT}"'
            ]
        finally:
            c.stop()

    @patch("simsentry.eval.metrics.PublisherQosLookup")
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_without_the_daemon_the_low_scan_looks_its_topic_up_too(
        self, mock_popen: MagicMock, mock_lookup: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect()
        mock_lookup.return_value.echo_flags.return_value = ()
        c = MetricsCollector(
            adapter=_FakeAdapter(uses_ros2_daemon=False),
            work_dir=tmp_path,
            low_scan=_LOW_SCAN,
        )
        c.prepare_streams()
        c.start()
        c.stop()

        assert [call.args[0] for call in mock_lookup.call_args_list] == [
            "/odom",
            "/scan",
            _LOW_SCAN.topic,
        ]
        low_cmd = next(
            call.args[0] for call in mock_popen.call_args_list if call.args[0][3] == _LOW_SCAN.topic
        )
        assert "--no-daemon" in low_cmd
        assert "--csv" in low_cmd


class TestContactsParser:
    """Module-level ``_parse_contacts_sample`` regex parser."""

    def test_empty_states(self) -> None:
        """``states: []`` is a bumper touching nothing."""
        result = _parse_contacts_sample(SAMPLE_CONTACTS_EMPTY)
        assert result == ("base_link", False, ())

    def test_non_empty_all_ground(self) -> None:
        """All collision names reference ground_plane → not in contact."""
        result = _parse_contacts_sample(SAMPLE_CONTACTS_GROUND_ONLY)
        assert result == (
            "wheel_left_link",
            False,
            ("turtlebot3_waffle::wheel_left_link::collision",),
        )

    def test_non_empty_body_wall(self) -> None:
        """A non-ground collision2_name flips in_contact to True."""
        result = _parse_contacts_sample(SAMPLE_CONTACTS_BODY_WALL)
        assert result == (
            "base_link",
            True,
            ("turtlebot3_waffle::base_link::base_collision", "close_wall::link::collision"),
        )

    def test_mixed_one_ground_one_wall(self) -> None:
        """Mixed ground + wall contacts → True (any non-ground counts)."""
        result = _parse_contacts_sample(SAMPLE_CONTACTS_MIXED)
        assert result.in_contact
        assert "close_wall::link::collision" in result.names
        assert not any("ground_plane" in name for name in result.names)

    def test_missing_frame_id(self) -> None:
        """No ``frame_id`` line → None (malformed)."""
        assert _parse_contacts_sample("states: []\n---\n") is None

    def test_missing_states_block(self) -> None:
        """Neither ``states: []`` nor any collision name → None."""
        result = _parse_contacts_sample("header:\n  frame_id: base_link\n---\n")
        assert result is None


def _write_contacts_log(path: Path, *docs: str) -> Path:
    """Write a recorded ``ros2 topic echo`` log from canned YAML samples.

    Each canned sample already ends in a ``---`` line, so concatenating
    them produces the same on-disk format the recorder writes.
    """
    path.write_text("".join(docs), encoding="utf-8")
    return path


class _FakePopen:
    """Drop-in for the ``subprocess.Popen`` a stream reader or the contact recorder launches.

    Records the constructor args so tests can inspect ``cmd`` and ``env``,
    and provides a no-op ``terminate``/``wait`` lifecycle.
    """

    def __init__(self, *args, **kwargs) -> None:  # noqa: ARG002
        self.pid = 12345
        self._terminated = False

    def poll(self) -> int | None:
        return 0 if self._terminated else None

    def terminate(self) -> None:
        self._terminated = True

    def kill(self) -> None:
        self._terminated = True

    def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
        self._terminated = True
        return 0


class TestParseContactsLog:
    """Walk a canned ``contacts.log`` with ``_parse_contacts_log``."""

    def test_missing_log_returns_none(self, tmp_path: Path) -> None:
        """No file on disk → SKIP semantics."""
        assert _parse_contacts_log(tmp_path / "missing.log") is None

    def test_empty_log_returns_none(self, tmp_path: Path) -> None:
        """A zero-byte log produces no parseable sample → SKIP."""
        log = tmp_path / "empty.log"
        log.write_text("", encoding="utf-8")
        assert _parse_contacts_log(log) is None

    def test_single_body_contact_counts_one(self, tmp_path: Path) -> None:
        """A clear → contact transition on base_link increments once."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
        )
        assert _parse_contacts_log(log) == 1

    def test_leave_and_reenter_counts_twice(self, tmp_path: Path) -> None:
        """Two distinct contact windows on the same frame count twice."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
        )
        assert _parse_contacts_log(log) == 2

    def test_collisions_carry_the_sample_stamp(self, tmp_path: Path) -> None:
        """Each collision is placed on the sim clock by the stamp of the sample that started it."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_MIXED,
        )
        with open(log, encoding="utf-8") as fh:
            assert contact_collision_stamps(fh) == [124.0, 124.5]

    def test_no_parseable_sample_yields_no_collisions(self) -> None:
        assert contact_collision_stamps(["garbage\n", "---\n"]) is None
        assert contact_collision_stamps(SAMPLE_CONTACTS_EMPTY.splitlines(keepends=True)) == []

    def test_sustained_contact_counts_once(self, tmp_path: Path) -> None:
        """Multiple consecutive contact samples on one frame = 1 transition."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
            SAMPLE_CONTACTS_BODY_WALL,
            SAMPLE_CONTACTS_BODY_WALL,
        )
        assert _parse_contacts_log(log) == 1

    def test_wheels_always_ground_contribute_nothing(self, tmp_path: Path) -> None:
        """Wheel/caster bumpers reporting ground only must not transition."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_GROUND_ONLY,
            SAMPLE_CONTACTS_GROUND_ONLY,
            SAMPLE_CONTACTS_GROUND_ONLY,
        )
        # Real samples, none were collisions → 0 (not None).
        assert _parse_contacts_log(log) == 0

    def test_interleaved_wheel_ground_and_body_contact_counts_once(self, tmp_path: Path) -> None:
        """Wheel ground samples must not flip the aggregate counter.

        The aggregate is ``any(state_by_frame.values())``, so as long as
        every wheel sample is False (ground-only → not in contact), only
        the one base_link transition from False → True increments the
        counter.
        """
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_GROUND_ONLY,  # wheel_left_link, False
            SAMPLE_CONTACTS_EMPTY,  # base_link,       False
            SAMPLE_CONTACTS_GROUND_ONLY,  # wheel_left_link, False
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (transition)
            SAMPLE_CONTACTS_GROUND_ONLY,  # wheel_left_link, False
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (no event)
        )
        assert _parse_contacts_log(log) == 1

    def test_multi_bumper_single_event_counts_once(self, tmp_path: Path) -> None:
        """Three bumpers transitioning in a row = one physical impact.

        A head-on collision engages base_link plus both wheels almost
        simultaneously. With aggregate counting the first transition
        increments once; the subsequent wheel transitions leave the
        aggregate ``True`` → no double count.
        """
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (+1)
            SAMPLE_CONTACTS_WHEEL_LEFT_WALL,  # wheel_left_link, True
            SAMPLE_CONTACTS_WHEEL_RIGHT_WALL,  # wheel_right_link, True
        )
        assert _parse_contacts_log(log) == 1

    def test_flicker_on_one_bumper_while_another_holds_counts_once(self, tmp_path: Path) -> None:
        """Wheel flicker during a push is suppressed by the other bumper.

        base_link stays engaged through a wheel clear → contact cycle,
        so the aggregate never drops to False and no new event fires.
        """
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (+1)
            SAMPLE_CONTACTS_WHEEL_LEFT_WALL,  # wheel_left_link, True
            SAMPLE_CONTACTS_GROUND_ONLY,  # wheel_left_link, False (flicker)
            SAMPLE_CONTACTS_WHEEL_LEFT_WALL,  # wheel_left_link, True (re-engage)
        )
        assert _parse_contacts_log(log) == 1

    def test_full_release_then_new_event_counts_twice(self, tmp_path: Path) -> None:
        """A second collision counts only after every engaged bumper has released."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (+1)
            SAMPLE_CONTACTS_WHEEL_LEFT_WALL,  # wheel_left_link, True (same event)
            SAMPLE_CONTACTS_EMPTY,  # base_link,       False
            SAMPLE_CONTACTS_GROUND_ONLY,  # wheel_left_link, False (all clear)
            SAMPLE_CONTACTS_BODY_WALL,  # base_link,       True (+1, new event)
        )
        assert _parse_contacts_log(log) == 2

    def test_mixed_one_ground_one_wall_counts(self, tmp_path: Path) -> None:
        """A sample with both ground and non-ground contacts counts as a collision."""
        log = _write_contacts_log(
            tmp_path / "contacts.log",
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_MIXED,
        )
        assert _parse_contacts_log(log) == 1

    def test_partial_trailing_document_is_ignored(self, tmp_path: Path) -> None:
        """A subprocess killed mid-write leaves no trailing ``---``.

        The parser should silently drop the unterminated document
        rather than crash.
        """
        log = tmp_path / "contacts.log"
        log.write_text(
            SAMPLE_CONTACTS_BODY_WALL  # complete doc → counts
            + "header:\n  frame_id: base_link\nstates: []\n",  # partial, no ---
            encoding="utf-8",
        )
        assert _parse_contacts_log(log) == 1


_RACK = ("base_link::base_link_collision", "rack::link::collision")
_FLOOR = ("wheel_left_link::collision", "ground_plane::link::collision")


def _contact_stream(*samples: tuple[float, str, bool]) -> list[str]:
    """Return a contact log of ``(stamp_s, frame, touching)`` samples, line by line."""
    documents = []
    for stamp_s, frame, touching in samples:
        stamp_ns = round(stamp_s * 1e9)
        pairs = (_RACK,) if touching else ()
        message = ContactMessage(stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000, frame, pairs)
        documents.append(_contact_document(message))
    return "".join(documents).splitlines(keepends=True)


def _held_contact(frame: str, start_s: float, end_s: float) -> list[tuple[float, str, bool]]:
    """Return one bumper's samples every 0.02 s, in contact from *start_s* to *end_s*."""
    steps = round((end_s - start_s) / 0.02)
    return [(round(start_s + i * 0.02, 3), frame, True) for i in range(steps + 1)]


class TestContactMergeWindow:
    """A bumper that reads clear briefly inside a held contact continues its collision."""

    def test_one_clear_message_inside_a_held_contact_counts_once(self) -> None:
        stream = _contact_stream(
            (10.00, "base_link", False),
            *_held_contact("base_link", 10.02, 10.50),
            (10.52, "base_link", False),
            *_held_contact("base_link", 10.54, 11.00),
            (11.02, "base_link", False),
        )
        assert contact_collision_stamps(stream) == [10.02]

    @pytest.mark.parametrize(
        ("gap_s", "collisions"),
        [(CONTACT_MERGE_WINDOW_S - 0.02, 1), (CONTACT_MERGE_WINDOW_S + 0.02, 2)],
    )
    def test_the_window_decides_whether_a_gap_starts_a_new_collision(
        self, gap_s: float, collisions: int
    ) -> None:
        release_s = 10.52
        stream = _contact_stream(
            *_held_contact("base_link", 10.02, 10.50),
            (release_s, "base_link", False),
            (round(release_s + gap_s, 3), "base_link", True),
        )
        assert len(contact_collision_stamps(stream)) == collisions

    def test_a_long_hold_with_many_short_gaps_counts_once(self) -> None:
        samples: list[tuple[float, str, bool]] = []
        for second in range(20):
            samples.extend(_held_contact("base_link", 10.0 + second, 10.9 + second))
            samples.append((round(10.92 + second, 3), "base_link", False))
            samples.append((round(10.96 + second, 3), "base_link", False))
        assert contact_collision_stamps(_contact_stream(*samples)) == [10.0]

    def test_another_bumper_touching_during_the_gap_starts_a_new_collision(self) -> None:
        stream = _contact_stream(
            *_held_contact("base_link", 10.00, 10.50),
            (10.52, "base_link", False),
            (10.56, "wheel_left_link", True),
            (10.58, "base_link", True),
        )
        assert contact_collision_stamps(stream) == [10.0, 10.56]

    def test_a_floor_contact_neither_holds_nor_releases_a_collision(self) -> None:
        documents = _contact_stream(
            *_held_contact("base_link", 10.00, 10.20),
            (10.22, "base_link", False),
        )
        floor = ContactMessage(10, 240_000_000, "wheel_left_link", (_FLOOR,))
        documents += _contact_document(floor).splitlines(keepends=True)
        documents += _contact_stream((10.26, "base_link", True))
        assert contact_collision_stamps(documents) == [10.0]

    def test_a_sample_without_a_stamp_starts_a_collision(self) -> None:
        unstamped_clear = "header:\n  frame_id: base_link\nstates: []\n---\n"
        unstamped_contact = SAMPLE_CONTACTS_BODY_WALL.replace(
            "  stamp:\n    sec: 124\n    nanosec: 0\n", ""
        )
        assert "stamp" not in unstamped_contact
        stream = (unstamped_contact + unstamped_clear + unstamped_contact).splitlines(keepends=True)
        assert contact_collision_stamps(stream) == [None, None]

    def test_a_release_without_a_stamp_is_not_merged_against_an_earlier_one(self) -> None:
        unstamped_clear = "header:\n  frame_id: base_link\nstates: []\n---\n"
        stream = (
            _contact_stream((10.00, "base_link", True), (10.02, "base_link", False))
            + _contact_stream((12.00, "base_link", True))
            + unstamped_clear.splitlines(keepends=True)
            + _contact_stream((12.02, "base_link", True))
        )
        assert contact_collision_stamps(stream) == [10.0, 12.0, 12.02]


_ACTOR = ("base_link::base_link_collision", "dynamic_actor_0::link::collision")
_MOVING = {"dynamic_actor_0": "human"}


def _partner_stream(*samples: tuple[float, str, tuple[tuple[str, str], ...]]) -> list[str]:
    """Return a contact log of ``(stamp_s, frame, pairs)`` samples, line by line."""
    documents = []
    for stamp_s, frame, pairs in samples:
        stamp_ns = round(stamp_s * 1e9)
        message = ContactMessage(stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000, frame, pairs)
        documents.append(_contact_document(message))
    return "".join(documents).splitlines(keepends=True)


class TestActorContact:
    """The first document that names a moving actor is where the judged run ends."""

    def test_the_first_document_naming_a_moving_actor_is_its_contact(self) -> None:
        stream = _partner_stream(
            (10.00, "base_link", ()),
            (10.02, "base_link", (_RACK,)),
            (10.04, "base_link", ()),
            (12.00, "base_link", ()),
            (12.02, "wheel_left_link", (_ACTOR,)),
            (12.04, "wheel_left_link", (_ACTOR,)),
            (12.06, "base_link", (_ACTOR,)),
        )
        contact = parse_contact_stream(stream, _MOVING).actor_contact
        assert (contact.actor, contact.actor_type, contact.bumper) == (
            "dynamic_actor_0",
            "human",
            "wheel_left_link",
        )
        assert contact.stamp_s == pytest.approx(12.02)
        assert contact.last_clear_stamp_s is None
        assert contact.collision_count == 2

    def test_a_model_that_is_not_a_moving_actor_is_no_actor_contact(self) -> None:
        stream = _partner_stream(
            (10.00, "base_link", (_ACTOR,)),
            (10.02, "base_link", (("base_link::c", "dynamic_actor_1::link::collision"),)),
        )
        assert parse_contact_stream(stream, {"dynamic_actor_1": "robot"}).actor_contact.stamp_s == (
            pytest.approx(10.02)
        )
        assert parse_contact_stream(stream).actor_contact is None
        assert parse_contact_stream(stream, {}).actor_contact is None

    def test_a_contact_that_continues_a_collision_adds_none(self) -> None:
        stream = _partner_stream(
            (10.00, "base_link", (_RACK,)),
            (10.02, "base_link", (_RACK, _ACTOR)),
            (10.04, "base_link", ()),
            (11.00, "base_link", (_RACK,)),
        )
        summary = parse_contact_stream(stream, _MOVING)
        assert summary.collision_count == 2
        assert summary.actor_contact.collision_count == 1

    def test_a_log_of_every_message_keeps_the_bumpers_last_clear_message(self) -> None:
        stream = _partner_stream(
            (10.00, "wheel_left_link", ()),
            (10.01, "base_link", ()),
            (10.02, "wheel_left_link", ()),
            (10.03, "base_link", (_ACTOR,)),
        )
        every = parse_contact_stream(stream, _MOVING, holds_every_message=True)
        assert every.actor_contact.last_clear_stamp_s == pytest.approx(10.01)
        changes = parse_contact_stream(stream, _MOVING)
        assert changes.actor_contact.last_clear_stamp_s is None

    def test_a_document_without_a_stamp_is_passed_over(self) -> None:
        unstamped = SAMPLE_CONTACTS_BODY_WALL.replace(
            "  stamp:\n    sec: 124\n    nanosec: 0\n", ""
        ).replace("close_wall::link::collision", "dynamic_actor_0")
        assert "stamp" not in unstamped
        stream = unstamped.splitlines(keepends=True) + _partner_stream(
            (130.0, "base_link", (_ACTOR,))
        )
        assert parse_contact_stream(stream, _MOVING).actor_contact.stamp_s == pytest.approx(130.0)

    def test_an_isaac_partner_is_the_actor_name_itself(self) -> None:
        stream = _partner_stream(
            (41.0, "chassis_link", (("chassis_link", "physx_contact"),)),
            (
                42.0,
                "chassis_link",
                (("chassis_link", "dynamic_actor_0"), ("chassis_link", "physx_contact")),
            ),
        )
        assert parse_contact_stream(stream, _MOVING).actor_contact.stamp_s == pytest.approx(42.0)


class TestActorContactPrecedes:
    """Which samples come before a moving actor's contact."""

    def test_a_sample_at_the_contacts_own_millisecond_is_the_contacts(self) -> None:
        contact = ActorContact(
            actor="dynamic_actor_0",
            actor_type="human",
            bumper="left_wheel_link",
            stamp_s=72.300003771,
            collision_count=1,
        )
        assert contact.precedes(72.267)
        assert not contact.precedes(72.3)
        assert not contact.precedes(72.333)

    def test_on_a_log_of_every_message_the_last_clear_message_bounds_the_samples(self) -> None:
        contact = ActorContact(
            actor="dynamic_actor_0",
            actor_type="forklift",
            bumper="wheel_right_link",
            stamp_s=144.766,
            last_clear_stamp_s=144.746,
            collision_count=1,
        )
        assert contact.precedes(144.746)
        assert not contact.precedes(144.747)
        assert not contact.precedes(144.766)

    def test_the_description_names_the_actor_its_type_the_link_and_the_instant(self) -> None:
        contact = ActorContact(
            actor="dynamic_actor_0",
            actor_type="human",
            bumper="left_wheel_link",
            stamp_s=72.3,
            collision_count=1,
        )
        assert contact.describe() == (
            "dynamic_actor_0 (human) came into contact with the robot's left_wheel_link at "
            "t=72.3 s. A moving actor keeps to its path whatever the robot does, so the gates "
            "judge the run up to that contact"
        )


class TestTopicStreamReader:
    """Document splitting and lifecycle of the shared topic stream reader.

    The subprocess launch is mocked; the file I/O path is real, so the
    incremental parse is exercised end to end.
    """

    @staticmethod
    def _reader(tmp_path: Path, **kwargs) -> TopicStreamReader:
        return TopicStreamReader(
            "/odom",
            "nav_msgs/msg/Odometry",
            tmp_path / ODOM_LOG_NAME,
            label="Odometry stream",
            consequence="speed and zone gates will SKIP",
            **kwargs,
        )

    def _started(self, tmp_path: Path, **kwargs) -> TopicStreamReader:
        reader = self._reader(tmp_path, **kwargs)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            reader.start()
        return reader

    def test_no_documents_before_anything_is_written(self, tmp_path: Path) -> None:
        assert self._started(tmp_path).drain() == []

    def test_each_separator_completes_one_document(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\nb: 2\n---\n")
        assert reader.drain() == ["a: 1\n", "b: 2\n"]

    def test_a_document_is_returned_once(self, tmp_path: Path) -> None:
        """Each byte is read once, so a second drain sees only new content."""
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\n")
        assert reader.drain() == ["a: 1\n"]
        assert reader.drain() == []
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("b: 2\n---\n")
        assert reader.drain() == ["b: 2\n"]

    def test_a_document_split_across_reads_parses_once_complete(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\nb: 2")
        assert reader.drain() == []
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("3\n---\n")
        assert reader.drain() == ["a: 1\nb: 23\n"]

    def test_a_torn_trailing_document_is_not_returned(self, tmp_path: Path) -> None:
        """A subscriber killed mid-message must not yield a half-parsed sample."""
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\nb: 2\n")
        assert reader.drain() == ["a: 1\n"]

    def test_stop_returns_what_the_subscriber_wrote_last(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\n")
        assert reader.stop() == ["a: 1\n"]

    def test_stop_is_idempotent(self, tmp_path: Path) -> None:
        """A second stop must not reopen the log and re-return every document."""
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\n")
        assert reader.stop() == ["a: 1\n"]
        assert reader.stop() == []

    def test_a_drain_after_stop_returns_nothing(self, tmp_path: Path) -> None:
        """A collector thread still reading after the stop must not read the log from its start."""
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("a: 1\n---\n")
        assert reader.stop() == ["a: 1\n"]
        assert reader.drain() == []

    def test_a_launcher_failure_leaves_the_reader_inert(self, tmp_path: Path) -> None:
        """No subscriber means no data, whatever the log file holds."""
        reader = self._reader(tmp_path)
        with patch(
            "simsentry.eval.metrics.popen_session_leader",
            side_effect=FileNotFoundError("ros2 not found"),
        ):
            reader.start()
        (tmp_path / ODOM_LOG_NAME).write_text("a: 1\n---\n", encoding="utf-8")
        assert reader.drain() == []
        assert reader.stop() == []

    def test_launch_failure_names_the_consequence(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        reader = self._reader(tmp_path)
        with (
            caplog.at_level(logging.WARNING),
            patch(
                "simsentry.eval.metrics.popen_session_leader",
                side_effect=FileNotFoundError("ros2 not found"),
            ),
        ):
            reader.start()
        assert any("speed and zone gates will SKIP" in r.message for r in caplog.records)

    def test_stderr_shares_the_log_by_default(self, tmp_path: Path) -> None:
        """A subscriber that dies at startup leaves its traceback on disk."""
        reader = self._reader(tmp_path)
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as mock_popen:
            reader.start()
        assert mock_popen.call_args.kwargs["stderr"] is subprocess.STDOUT

    def test_stop_unread_ends_the_subscriber_and_reads_nothing(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        fake = _FakePopen()
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=fake),
            patch("simsentry.eval.metrics.terminate_process_group") as mock_term,
        ):
            reader.start()
            with open(reader.log_path, "a", encoding="utf-8") as fh:
                fh.write("a: 1\n---\n")
            with patch.object(reader, "_read_new_documents") as read:
                reader.stop_unread()
        read.assert_not_called()
        assert mock_term.call_args.args[0] is fake
        assert reader.drain() == []
        assert reader.stop() == []

    def test_stop_terminates_a_live_subscriber(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        fake = _FakePopen()
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=fake),
            patch("simsentry.eval.metrics.terminate_process_group") as mock_term,
        ):
            reader.start()
            reader.stop()
        assert mock_term.call_args.args[0] is fake

    def test_stop_does_not_signal_a_subscriber_that_already_exited(self, tmp_path: Path) -> None:
        class _ExitedPopen(_FakePopen):
            def poll(self) -> int | None:
                return 3

        reader = self._reader(tmp_path)
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=_ExitedPopen()),
            patch("simsentry.eval.metrics.terminate_process_group") as mock_term,
        ):
            reader.start()
            reader.stop()
        mock_term.assert_not_called()

    def test_an_exited_subscriber_names_its_exit_and_its_last_line(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FailedPopen()):
            reader.start()
        (tmp_path / ODOM_LOG_NAME).write_text(_DAEMON_FAULT_TRACEBACK, encoding="utf-8")
        assert (
            reader.exit_reason()
            == f'the /odom subscriber exited with code 1 after printing "{_DAEMON_FAULT}"'
        )

    def test_an_exited_subscriber_that_printed_nothing_says_so(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FailedPopen()):
            reader.start()
        assert reader.exit_reason() == "the /odom subscriber exited with code 1 and printed nothing"

    def test_a_running_subscriber_has_no_exit_reason(self, tmp_path: Path) -> None:
        assert self._started(tmp_path).exit_reason() is None

    def test_a_subscriber_the_stop_ended_has_no_exit_reason(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()),
            patch("simsentry.eval.metrics.terminate_process_group") as mock_term,
        ):
            mock_term.side_effect = lambda proc, **_: proc.terminate()
            reader.start()
            reader.stop()
        assert reader.exit_reason() is None

    def test_a_subscriber_that_never_launched_has_no_exit_reason(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path)
        with patch(
            "simsentry.eval.metrics.popen_session_leader",
            side_effect=FileNotFoundError("ros2 not found"),
        ):
            reader.start()
        assert reader.exit_reason() is None

    def test_receive_times_ask_the_echo_for_each_messages_info(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path, extra_args=("--no-arr",), receive_times=True)
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as mock_popen:
            reader.start()
        assert mock_popen.call_args.args[0][-2:] == ["--no-arr", "--include-message-info"]

    def test_with_the_daemon_the_echo_takes_no_flag_of_its_own(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path, extra_args=("--no-arr",))
        with (
            patch(
                "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
            ) as mock_popen,
            patch("simsentry.eval.metrics.PublisherQosLookup") as mock_lookup,
        ):
            reader.prepare()
            reader.start()
        assert mock_popen.call_args.args[0] == [
            "ros2",
            "topic",
            "echo",
            "/odom",
            "nav_msgs/msg/Odometry",
            "--no-arr",
        ]
        mock_lookup.assert_not_called()

    def test_without_the_daemon_the_echo_subscribes_with_the_looked_up_qos(
        self, tmp_path: Path
    ) -> None:
        env = {"ROS_DOMAIN_ID": "52", "PATH": "/opt/ros/bin"}
        with (
            patch(
                "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
            ) as mock_popen,
            patch("simsentry.eval.metrics.PublisherQosLookup") as mock_lookup,
        ):
            mock_lookup.return_value.echo_flags.return_value = (
                "--qos-reliability",
                "reliable",
                "--qos-durability",
                "volatile",
            )
            reader = self._reader(tmp_path, extra_args=("--no-arr",), env=env, use_daemon=False)
            reader.start()
        mock_lookup.assert_called_once_with("/odom", env)
        assert mock_popen.call_args.args[0] == [
            "ros2",
            "topic",
            "echo",
            "/odom",
            "nav_msgs/msg/Odometry",
            "--no-arr",
            "--no-daemon",
            "--qos-reliability",
            "reliable",
            "--qos-durability",
            "volatile",
        ]

    def test_a_lookup_without_an_answer_leaves_the_echo_the_lookups_discovery_time(
        self, tmp_path: Path
    ) -> None:
        with (
            patch(
                "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
            ) as mock_popen,
            patch("simsentry.adapters.ros2_graph.subprocess.Popen", side_effect=OSError("ros2")),
        ):
            reader = self._reader(tmp_path, use_daemon=False)
            reader.start()
        assert mock_popen.call_args.args[0][-3:] == [
            "--no-daemon",
            "--spin-time",
            str(DISCOVERY_SPIN_S),
        ]

    def test_prepare_starts_the_lookup_and_waits_only_when_asked(self, tmp_path: Path) -> None:
        with patch("simsentry.eval.metrics.PublisherQosLookup") as mock_lookup:
            reader = self._reader(tmp_path, use_daemon=False)
            reader.prepare()
            mock_lookup.return_value.start.assert_called_once_with()
            mock_lookup.return_value.echo_flags.assert_not_called()
            reader.prepare(wait=True)
            mock_lookup.return_value.echo_flags.assert_called_once_with()

    def test_stop_ends_a_lookup_that_never_served_a_start(self, tmp_path: Path) -> None:
        with patch("simsentry.eval.metrics.PublisherQosLookup") as mock_lookup:
            reader = self._reader(tmp_path, use_daemon=False)
            reader.prepare()
            reader.stop()
        mock_lookup.return_value.close.assert_called_once_with()

    def test_a_messages_info_opens_its_messages_document(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path, receive_times=True)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write(_message_info(1000.25) + "---\na: 1\n---\n" + _message_info(1000.5))
        assert reader.drain() == [_message_info(1000.25) + "a: 1\n"]
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write("---\nb: 2\n---\n")
        assert reader.drain() == [_message_info(1000.5) + "b: 2\n"]
        assert received_timestamp_s(_message_info(1000.5) + "b: 2\n") == 1000.5

    def test_without_receive_times_an_info_shaped_document_is_its_own(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write(_message_info(1000.25) + "---\na: 1\n---\n")
        assert reader.drain() == [_message_info(1000.25), "a: 1\n"]

    def test_csv_asks_the_echo_for_its_csv_form_before_the_info(self, tmp_path: Path) -> None:
        reader = self._reader(tmp_path, extra_args=("--full-length",), receive_times=True, csv=True)
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as mock_popen:
            reader.start()
        assert mock_popen.call_args.args[0][-3:] == [
            "--full-length",
            "--csv",
            "--include-message-info",
        ]

    def test_in_csv_form_each_data_line_is_one_document(self, tmp_path: Path) -> None:
        reader = self._started(tmp_path, receive_times=True, csv=True)
        first = _scan_line(100, 0, (0.12, 0.5), received_s=1000.25)
        second = _scan_line(100, 100000000, (0.5, 0.6), received_s=1000.5)
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write(
                "[WARN] [1794420885.580530792] [rcl]: ROS_LOCALHOST_ONLY is deprecated\n"
                + first
                + "A message was lost!!!\n\ttotal count change:1\n"
                + second[:40]
            )
        assert reader.drain() == [first]
        with open(reader.log_path, "a", encoding="utf-8") as fh:
            fh.write(second[40:])
        assert reader.drain() == [second]
        assert reader.stop() == []


class TestStreamedCollection:
    """The collector accumulates every message a stream carries."""

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_every_streamed_message_is_a_sample(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """The rate follows the publisher, not the thread's read interval."""
        mock_popen.side_effect = _stream_side_effect(odom=[SAMPLE_ODOM_YAML] * 7)
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path, poll_interval_s=30.0)
        c.start()
        snap = c.stop()
        assert snap.odom_coverage.samples == 7
        assert len(snap.speed_track) == 7

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_coverage_gaps_come_from_the_message_stamps(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """A silence between two published messages is the gap, not a slow read."""
        late = SAMPLE_ODOM_YAML.replace("sec: 100", "sec: 130")
        mock_popen.side_effect = _stream_side_effect(odom=[SAMPLE_ODOM_YAML, late])
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path, poll_interval_s=30.0)
        c.start()
        snap = c.stop()
        assert snap.odom_coverage.max_gap_s == pytest.approx(30.0)

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_odom_stream_drops_arrays_and_the_scan_stream_keeps_them(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """``ranges`` is the array the clearance reduction parses."""
        mock_popen.side_effect = _stream_side_effect()
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path)
        c.start()
        c.stop()
        commands = {call.args[0][3]: call.args[0] for call in mock_popen.call_args_list}
        assert "--no-arr" in commands["/odom"]
        assert "--no-arr" not in commands["/scan"]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_scan_stream_asks_for_every_ray(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """``ros2 topic echo`` truncates an array after 128 elements by default.

        A 360-ray scan would lose two thirds of its field of view, and the
        clearance gate would read a distance the robot does not have.
        """
        mock_popen.side_effect = _stream_side_effect()
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path)
        c.start()
        c.stop()
        commands = {call.args[0][3]: call.args[0] for call in mock_popen.call_args_list}
        assert "--full-length" in commands["/scan"]

    @patch("simsentry.eval.metrics.PublisherQosLookup")
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_without_the_daemon_every_stream_looks_its_topic_up_before_the_start_stamp(
        self, mock_popen: MagicMock, mock_lookup: MagicMock, tmp_path: Path
    ) -> None:
        """A lookup that is still running holds the start, not the first sample."""
        order: list[str] = []
        mock_popen.side_effect = _stream_side_effect()
        mock_lookup.return_value.start.side_effect = lambda: order.append("lookup starts")
        mock_lookup.return_value.echo_flags.side_effect = lambda: order.append("lookup ends") or ()

        def sim_clock() -> float:
            order.append("start stamp")
            return 10.0

        c = MetricsCollector(
            adapter=_FakeAdapter(uses_ros2_daemon=False),
            work_dir=tmp_path,
            ground_truth_topic="/simsentry/ground_truth",
            sim_clock=sim_clock,
        )
        c.prepare_streams()
        assert order == ["lookup starts"] * 3
        c.start()
        c.stop()

        assert [call.args[0] for call in mock_lookup.call_args_list] == [
            "/odom",
            "/scan",
            "/simsentry/ground_truth",
        ]
        assert order[: order.index("start stamp")].count("lookup ends") == 3
        for call in mock_popen.call_args_list:
            assert "--no-daemon" in call.args[0]

    @pytest.mark.parametrize(
        ("distro", "scan_flags"),
        [
            ("humble", ["--full-length", "--csv"]),
            ("jazzy", ["--full-length", "--csv", "--include-message-info"]),
        ],
    )
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_scan_stream_asks_for_csv_lines_and_the_odom_stream_does_not(
        self, mock_popen: MagicMock, tmp_path: Path, distro: str, scan_flags: list[str]
    ) -> None:
        """The echo formats a scan as CSV in a fraction of the time its YAML form takes."""
        mock_popen.side_effect = _stream_side_effect()
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path, env={"ROS_DISTRO": distro})
        c.start()
        c.stop()
        commands = {call.args[0][3]: call.args[0] for call in mock_popen.call_args_list}
        assert commands["/scan"][-len(scan_flags) :] == scan_flags
        assert "--csv" not in commands["/odom"]


def _bumper_messages(
    frame: str,
    start_s: float,
    end_s: float,
    period_s: float = 0.02,
    dropped: "set[int] | None" = None,
    pairs: "tuple[tuple[str, str], ...]" = (),
) -> list[ContactMessage]:
    """Return the messages one bumper publishes every *period_s* from *start_s* to *end_s*.

    *dropped* holds the indexes of messages the recorder did not keep. Each
    message is received at its stamp.
    """
    start_ns = round(start_s * 1e9)
    period_ns = round(period_s * 1e9)
    count = round((end_s - start_s) / period_s) + 1
    messages = []
    for index in range(count):
        if dropped and index in dropped:
            continue
        stamp_ns = start_ns + index * period_ns
        messages.append(
            ContactMessage(
                stamp_ns // 1_000_000_000,
                stamp_ns % 1_000_000_000,
                frame,
                pairs,
                received_ns=stamp_ns,
            )
        )
    return messages


_FLOOR_PAIR = ("robot::wheel_left_link::collision", "ground_plane::link::collision")


def _resting_wheel(
    frame: str,
    start_s: float,
    end_s: float,
    skipped: "set[int] | None" = None,
    dropped: "set[int] | None" = None,
) -> list[ContactMessage]:
    """Return a wheel on the floor that publishes every 0.02 s with a state per physics step.

    *skipped* holds the indexes of updates the sensor skips, whose steps go
    out in its next message. *dropped* holds the indexes of messages the
    recorder did not keep. Each message is received at its stamp.
    """
    start_ms = round(start_s * 1000)
    count = round((end_s - start_s) / 0.02) + 1
    first_ms = start_ms - 19
    messages = []
    for index in range(count):
        if skipped and index in skipped:
            continue
        stamp_ms = start_ms + index * 20
        steps = tuple(ms / 1000 for ms in range(first_ms, stamp_ms + 1))
        first_ms = stamp_ms + 1
        if dropped and index in dropped:
            continue
        messages.append(
            ContactMessage(
                stamp_ms // 1000,
                stamp_ms % 1000 * 1_000_000,
                frame,
                (_FLOOR_PAIR,),
                (steps,),
                stamp_ms * 1_000_000,
            )
        )
    return messages


def _recorded(messages: list[ContactMessage]) -> dict[str, list[_RecordedMessage]]:
    by_bumper: dict[str, list[_RecordedMessage]] = {}
    for message in messages:
        by_bumper.setdefault(message.frame, []).append(_recorded_message(message))
    return by_bumper


def _delayed(
    messages: list[ContactMessage], after_s: float, delay_s: float
) -> list[ContactMessage]:
    """Return *messages* with those stamped after *after_s* received *delay_s* later."""
    delay_ns = round(delay_s * 1e9)
    return [
        m._replace(received_ns=m.received_ns + delay_ns) if m.stamp_s > after_s else m
        for m in messages
    ]


_WALL = (("robot::base_link::collision", "rack_3::link::collision"),)

_NO_STEADY_BUMPER = (
    "no bumper touches the floor at every physics step, so the run detects lost contact "
    "messages that span less than 0.10 s only when the recorder's queue overflowed"
)


class TestSensorGap:
    """Which losses the recording check marks as a contact sensor that sent no message over more steps than it keeps."""

    def test_a_step_longer_than_the_store_beside_a_whole_resting_wheel_is_a_sensor_gap(
        self,
    ) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0) + _bumper_messages(
            "base_link", 10.0, 40.0, dropped=set(range(500, 510))
        )
        failure, _, gap = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None and "contains no message from base_link" in failure
        assert gap == ContactGap(
            bumper="base_link",
            from_stamp_s=19.98,
            to_stamp_s=20.2,
            steps=220,
            kept_steps=100,
            from_received_s=19.98,
            to_received_s=20.2,
        )

    def test_dropped_steps_are_a_sensor_gap(self) -> None:
        before = _bumper_messages("caster", 10.0, 20.0, pairs=_WALL)
        before = [m._replace(pair_times=((m.stamp_s,),)) for m in before]
        late = ContactMessage(
            20,
            120_000_000,
            "caster",
            _WALL,
            (tuple(ms / 1000 for ms in range(20020, 20120, 3)),),
            20_120_000_000,
        )
        after = _bumper_messages("caster", 20.14, 40.0, pairs=_WALL)
        after = [m._replace(pair_times=((m.stamp_s,),)) for m in after]
        failure, _, gap = _check_recording(_recorded([*before, late, *after]), 10.0, 40.0)
        assert failure is not None and "dropped physics steps" in failure
        assert gap is not None
        assert (gap.bumper, gap.from_stamp_s, gap.to_stamp_s, gap.steps) == (
            "caster",
            20.0,
            20.12,
            120,
        )

    def test_a_long_step_with_no_bumper_on_the_floor_is_not_a_sensor_gap(self) -> None:
        """With no resting bumper nothing shows whether the messages were lost on their way."""
        messages = _bumper_messages("base_link", 10.0, 40.0, dropped=set(range(500, 510)))
        failure, unchecked, gap = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None and "contains no message from base_link" in failure
        assert unchecked == _NO_STEADY_BUMPER
        assert gap is None

    def test_a_long_step_while_a_resting_wheel_lost_messages_is_not_a_sensor_gap(self) -> None:
        """The wheel's next message holds only its own steps, so the messages were lost on their way."""
        messages = _resting_wheel(
            "wheel_left_link", 10.0, 40.0, dropped=set(range(500, 510))
        ) + _bumper_messages("base_link", 10.0, 40.0, dropped=set(range(500, 510)))
        failure, unchecked, gap = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None and unchecked is None
        assert gap is None

    def test_a_long_step_while_the_recorder_paused_is_not_a_sensor_gap(self) -> None:
        earlier = _RecordedMessage(15.041, 1792936763127772221, None, None, 0, False)
        later = _RecordedMessage(16.383, 1792936764569255571, None, None, 0, False)
        received = [1792936763127772221, 1792936763128837657, 1792936764569255571]
        loss = _message_gap("base_link", earlier, later, 0.02, False, received, _SIX_BUMPER_FILL_NS)
        assert loss is not None and "while its recorder took no message" in loss.reason
        assert loss.sensor_gap is None

    def test_a_message_lost_before_the_recorder_is_not_a_sensor_gap(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, dropped={500})
        failure, _, gap = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None and "lost wheel_left_link's messages" in failure
        assert gap is None

    def test_a_late_first_message_and_an_early_end_are_not_sensor_gaps(self) -> None:
        late = _resting_wheel("wheel_left_link", 10.0, 40.0) + _bumper_messages(
            "base_link", 12.0, 40.0
        )
        assert _check_recording(_recorded(late), 10.0, 40.0)[2] is None
        early = _resting_wheel("wheel_left_link", 10.0, 94.0)
        assert _check_recording(_recorded(early), 10.0, 100.0)[2] is None

    def test_the_earliest_loss_gives_the_gap(self) -> None:
        messages = (
            _resting_wheel("wheel_left_link", 10.0, 40.0)
            + _bumper_messages("base_link", 10.0, 40.0, dropped=set(range(500, 510)))
            + _bumper_messages("base_scan", 10.0, 40.0, dropped=set(range(300, 310)))
        )
        _, _, gap = _check_recording(_recorded(messages), 10.0, 40.0)
        assert gap is not None and gap.bumper == "base_scan"


class TestRecordedMessage:
    """What one message tells the recording check."""

    def test_a_wheel_with_a_floor_state_at_every_step_is_on_the_floor(self) -> None:
        recorded = _recorded_message(_resting_wheel("wheel_left_link", 10.0, 10.0)[0])
        assert recorded.on_floor
        assert (recorded.first_step_s, recorded.last_step_s, recorded.steps) == (9.981, 10.0, 20)

    def test_a_step_missing_inside_a_message_is_not_on_the_floor(self) -> None:
        message = ContactMessage(10, 0, "caster", (_FLOOR_PAIR,), ((9.981, 9.982, 9.990),))
        assert not _recorded_message(message).on_floor

    def test_a_step_that_names_only_an_obstacle_is_not_on_the_floor(self) -> None:
        message = ContactMessage(
            10, 0, "wheel_left_link", (_FLOOR_PAIR, _WALL[0]), ((9.998, 9.999), (10.0,))
        )
        recorded = _recorded_message(message)
        assert not recorded.on_floor
        assert recorded.steps == 3

    def test_a_message_with_no_step_is_not_on_the_floor(self) -> None:
        recorded = _recorded_message(ContactMessage(10, 0, "wheel_left_link", ()))
        assert not recorded.on_floor
        assert (recorded.first_step_s, recorded.steps) == (None, 0)


class TestRecordingCheck:
    """What the recording does not hold of the run, judged from the messages it holds."""

    def test_a_recording_that_holds_every_step_passes(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0) + _bumper_messages(
            "base_link", 9.99, 40.01
        )
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, None, None)

    def test_skipped_updates_carry_their_steps_and_pass(self) -> None:
        """A loaded host skips updates, and the next message holds their steps."""
        skipped = set(range(5, 1501, 10))
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, skipped=skipped) + (
            _bumper_messages("base_link", 10.0, 40.0, dropped=skipped)
        )
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, None, None)

    def test_a_lost_message_on_a_resting_wheel_is_named(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, dropped={500})
        assert _check_recording(_recorded(messages), 10.0, 40.0)[:2] == (
            "the contact recording lost wheel_left_link's messages between sim 19.98 and 20.02 s "
            "before its recorder took them: the recorder's longest pause there was 0.04 s, and "
            "its queue of 400 takes 8.0 s to fill",
            None,
        )

    def test_a_lost_message_after_a_skipped_update_is_named(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, skipped={500}, dropped={501})
        failure, _, _ = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None
        assert failure.startswith(
            "the contact recording lost wheel_left_link's messages between sim 19.98 and 20.04 s "
            "before its recorder took them: the recorder's longest pause there was 0.06 s"
        )

    def test_a_full_queue_on_a_resting_wheel_is_named_as_the_recorders_overflow(self) -> None:
        messages = _delayed(
            _resting_wheel("wheel_left_link", 10.0, 40.0, dropped={500, 501}), 20.0, 9.0
        )
        failure, _, _ = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure == (
            "the contact recorder took no message for 9.1 s, so its queue of 400 overflowed "
            "and lost wheel_left_link's messages between sim 19.98 and 20.04 s"
        )

    def test_the_earliest_loss_is_named(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, dropped={900}) + (
            _resting_wheel("wheel_right_link", 10.0, 40.0, dropped={300})
        )
        failure, _, _ = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None
        assert "wheel_right_link's messages between sim 15.98" in failure

    def test_a_full_store_is_named_as_gazebo_dropping_steps(self) -> None:
        """The sensor keeps 100 physics steps between two updates and drops the older ones."""
        before = _resting_wheel("wheel_left_link", 10.0, 20.0)
        late = ContactMessage(
            20,
            150_000_000,
            "wheel_left_link",
            (_FLOOR_PAIR,),
            (tuple(ms / 1000 for ms in range(20051, 20151)),),
            20_150_000_000,
        )
        after = _resting_wheel("wheel_left_link", 20.17, 40.0)
        failure, _, _ = _check_recording(_recorded([*before, late, *after]), 10.0, 40.0)
        assert failure == (
            "Gazebo's contact sensor on wheel_left_link dropped physics steps between sim 20.00 "
            "and 20.15 s, because 150 steps passed between two of its updates and it buffers 100"
        )

    def test_a_pause_that_fills_the_recorders_queue_is_named_on_any_bumper(self) -> None:
        """One bumper at 50 a second fills a queue of 400 in 8 s."""
        messages = _delayed(
            _bumper_messages("base_link", 10.0, 40.0, dropped={500, 501}), 20.0, 9.0
        )
        assert _check_recording(_recorded(messages), 10.0, 40.0)[:2] == (
            "the contact recorder took no message for 9.1 s, so its queue of 400 overflowed "
            "and lost base_link's messages between sim 19.98 and 20.04 s",
            _NO_STEADY_BUMPER,
        )

    def test_a_pause_shorter_than_the_queue_is_no_loss(self) -> None:
        messages = _delayed(_bumper_messages("base_link", 10.0, 40.0, dropped={500}), 19.99, 1.0)
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, _NO_STEADY_BUMPER, None)

    def test_a_step_longer_than_the_store_is_named_on_any_bumper(self) -> None:
        messages = _bumper_messages("base_link", 10.0, 40.0, dropped=set(range(500, 510)))
        assert _check_recording(_recorded(messages), 10.0, 40.0)[:2] == (
            "the contact recording contains no message from base_link between sim 19.98 and 20.20 s",
            _NO_STEADY_BUMPER,
        )

    def test_a_message_that_reaches_back_the_store_is_named_as_gazebo_dropping_steps(
        self,
    ) -> None:
        """A caster names only the steps it touches, so its late message holds fewer than 100."""
        before = _bumper_messages("caster", 10.0, 20.0, pairs=_WALL)
        before = [m._replace(pair_times=((m.stamp_s,),)) for m in before]
        late = ContactMessage(
            20,
            120_000_000,
            "caster",
            _WALL,
            (tuple(ms / 1000 for ms in range(20020, 20120, 3)),),
            20_120_000_000,
        )
        after = _bumper_messages("caster", 20.14, 40.0, pairs=_WALL)
        after = [m._replace(pair_times=((m.stamp_s,),)) for m in after]
        failure, _, _ = _check_recording(_recorded([*before, late, *after]), 10.0, 40.0)
        assert failure == (
            "Gazebo's contact sensor on caster dropped physics steps between sim 20.00 and "
            "20.12 s, because 120 steps passed between two of its updates and it buffers 100"
        )

    def test_a_long_step_while_the_recorder_took_other_messages_names_no_cause(self) -> None:
        """Shared memory can drop messages before a recorder that keeps taking others."""
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0) + _bumper_messages(
            "base_link", 10.0, 40.0, dropped=set(range(500, 510))
        )
        assert _check_recording(_recorded(messages), 10.0, 40.0)[:2] == (
            "the contact recording contains no message from base_link between sim 19.98 and 20.20 s",
            None,
        )

    def test_a_long_loss_across_a_full_queue_on_a_resting_wheel_adds_the_pause(self) -> None:
        """A 9.0 s pause lets a queue of 400 that fills in 8 s drop 1 s, not 2 s."""
        messages = _delayed(
            _resting_wheel("wheel_left_link", 10.0, 40.0, dropped=set(range(500, 600))),
            20.0,
            7.0,
        )
        failure, _, _ = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure == (
            "the contact recording lost wheel_left_link's messages between sim 19.98 and "
            "22.00 s, while its recorder took no message for 9.0 s"
        )

    def test_a_short_step_the_full_queue_cannot_explain_is_not_seen_off_the_floor(self) -> None:
        """A 1.35 s pause past a 1.333 s fill drops 0.017 s, and the step lost 0.04 s or none."""
        earlier = _RecordedMessage(10.0, 1_000_000_000, None, None, 0, False)
        later = _RecordedMessage(10.08, 2_350_000_000, None, None, 0, False)
        received = [1_000_000_000, 2_350_000_000]
        assert (
            _message_gap("base_link", earlier, later, 0.02, False, received, _SIX_BUMPER_FILL_NS)
            is None
        )

    def test_a_short_loss_with_no_bumper_on_the_floor_is_not_seen_and_says_so(self) -> None:
        messages = _bumper_messages("base_link", 10.0, 40.0, dropped={500})
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, _NO_STEADY_BUMPER, None)

    def test_a_lifted_wheel_is_no_loss(self) -> None:
        """A wheel off the floor sends empty messages, and its next one starts where it lands."""
        lifted = _resting_wheel("wheel_left_link", 10.0, 40.0, skipped={501})
        lifted[500] = lifted[500]._replace(pairs=(), pair_times=())
        messages = lifted + _resting_wheel("wheel_right_link", 10.0, 40.0)
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, None, None)

    def test_a_bumper_whose_first_message_is_after_the_start_is_named(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0) + _bumper_messages(
            "base_link", 12.0, 40.0
        )
        assert _check_recording(_recorded(messages), 10.0, 40.0)[:2] == (
            "the contact recording's first message from base_link is 2.0 s after the run started",
            None,
        )

    def test_a_loss_before_the_start_is_not_judged(self) -> None:
        messages = _resting_wheel("wheel_left_link", 5.0, 40.0, dropped={50})
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, None, None)

    def test_a_loss_after_the_stop_is_not_judged(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 42.0, dropped={1550})
        assert _check_recording(_recorded(messages), 10.0, 40.0) == (None, None, None)

    def test_a_loss_across_the_start_is_judged(self) -> None:
        messages = _resting_wheel("wheel_left_link", 5.0, 40.0, dropped={250})
        failure, _, _ = _check_recording(_recorded(messages), 10.0, 40.0)
        assert failure is not None
        assert failure.startswith(
            "the contact recording lost wheel_left_link's messages between sim 9.98 and 10.02 s"
        )

    def test_a_sensor_at_a_rate_of_its_own_is_read_at_that_rate(self) -> None:
        messages = _bumper_messages("bumper_front", 10.0, 40.0, period_s=0.1)
        assert _check_recording(_recorded(messages), 10.0, 40.0)[0] is None

    def test_a_recorder_that_ends_early_names_its_lag(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 94.0)
        assert _check_recording(_recorded(messages), 10.0, 100.0)[:2] == (
            "the contact recorder's last message is 6.0 s before the run ended",
            None,
        )

    def test_a_lag_at_the_bound_is_inside_it(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 99.5)
        assert _check_recording(_recorded(messages), 10.0, 100.0) == (None, None, None)

    def test_no_stamps_leave_the_start_and_the_lag_unjudged(self) -> None:
        messages = _bumper_messages("base_link", 12.0, 50.0)
        assert _check_recording(_recorded(messages), None, None)[0] is None

    def test_a_bumper_with_one_message_has_no_period_to_judge(self) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 20.0) + [
            ContactMessage(10, 0, "base_link", ())
        ]
        assert _check_recording(_recorded(messages), 10.0, 20.0) == (None, None, None)


# Six bumpers at one message per 20 ms fill a queue of 400 in 1.333 s.
_SIX_BUMPER_FILL_NS = 1_333_333_333


class TestMessageGapOnRecordedRuns:
    """The loss named for gaps taken from recorded runs with a reader stopped on purpose.

    Each case keeps the recorder's receive times around the loss down to its longest pause.
    """

    def test_a_loss_while_the_recorder_took_others_is_not_named_as_gazebo(self) -> None:
        """Nine wheel messages lost in transport; the next one holds only its own 20 steps."""
        earlier = _RecordedMessage(93.646, 1792936539458161131, 93.626, 93.645, 20, True)
        later = _RecordedMessage(93.846, 1792936539743409022, 93.826, 93.845, 20, True)
        received = [
            1792936539458161131,
            1792936539528708835,
            1792936539548870943,
            1792936539743409022,
        ]
        loss = _message_gap(
            "wheel_right_link", earlier, later, 0.02, False, received, _SIX_BUMPER_FILL_NS
        )
        assert loss is not None and loss.reason == (
            "the contact recording contains no message from wheel_right_link between sim 93.65 and 93.85 s"
        )

    def test_a_reset_reader_port_is_not_named_as_the_queue_overflow(self) -> None:
        """Every reader stopped 1.4 s, and the recorder's port lost its 396 queued messages."""
        earlier = _RecordedMessage(15.041, 1792936763127772221, None, None, 0, False)
        later = _RecordedMessage(16.383, 1792936764569255571, None, None, 0, False)
        received = [1792936763127772221, 1792936763128837657, 1792936764569255571]
        loss = _message_gap("base_link", earlier, later, 0.02, False, received, _SIX_BUMPER_FILL_NS)
        assert loss is not None and loss.reason == (
            "the contact recording contains no message from base_link between sim 15.04 and "
            "16.38 s, while its recorder took no message for 1.4 s"
        )

    def test_a_segment_loss_during_a_pause_is_not_named_as_the_queue_overflow(self) -> None:
        """A 1.1 s loss in a 1.40 s pause, where a full queue drops at most 0.07 s."""
        earlier = _RecordedMessage(14.7, 1792936904323882038, 14.692, 14.699, 8, True)
        later = _RecordedMessage(15.8, 1792936905748123115, 15.781, 15.8, 9, False)
        received = [
            1792936904323882038,
            1792936904344252727,
            1792936905747512519,
            1792936905748123115,
        ]
        loss = _message_gap(
            "caster_back_left_link", earlier, later, 0.02, False, received, _SIX_BUMPER_FILL_NS
        )
        assert loss is not None and loss.reason == (
            "the contact recording contains no message from caster_back_left_link between sim "
            "14.70 and 15.80 s, while its recorder took no message for 1.4 s"
        )


class TestContactBagRecorder:
    """Lifecycle of ``_ContactBagRecorder``.

    The launch, the signals and the bag read are mocked. The contact log is
    written and parsed for real, so the recorder is exercised end to end.
    """

    _TOPIC = "/simsentry/contacts"

    def _run(
        self,
        tmp_path: Path,
        messages: "list[ContactMessage] | Exception",
        stop_stamp_s: "float | None" = 40.0,
        exit_code: "int | None" = None,
        start_stamp_s: "float | None" = None,
    ) -> "tuple[_ContactBagRecorder, object, MagicMock, MagicMock]":
        class _Popen(_FakePopen):
            def poll(self) -> int | None:
                return exit_code

        def _read(bag_dir: Path):
            if isinstance(messages, Exception):
                raise messages
            yield from messages

        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=_Popen()),
            patch("simsentry.eval.metrics.interrupt_process_group") as mock_int,
            patch("simsentry.eval.metrics.terminate_process_group") as mock_term,
            patch("simsentry.eval.metrics.read_contact_bag", side_effect=_read),
        ):
            recorder.start()
            (tmp_path / "contacts_bag").mkdir(exist_ok=True)
            summary = recorder.stop(start_stamp_s, stop_stamp_s)
        return recorder, summary, mock_int, mock_term

    def test_the_collector_stops_unread_without_waiting_for_its_thread(
        self, tmp_path: Path
    ) -> None:
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), contacts_topic=self._TOPIC)
        c._thread = MagicMock()
        c._stack_recorder = MagicMock(spec=_StackTopicRecorder)
        with (
            patch.object(TopicStreamReader, "stop_unread", autospec=True) as streams,
            patch.object(_ContactBagRecorder, "stop_unread", autospec=True) as recorder,
        ):
            c.stop_unread()
        assert {call.args[0] for call in streams.call_args_list} == {c._odom_stream, c._scan_stream}
        recorder.assert_called_once_with(c._contact_recorder)
        c._stack_recorder.stop_unread.assert_called_once_with()
        c._thread.join.assert_not_called()
        assert c._stop_event.is_set()

    def test_topic_none_leaves_count_none(self, tmp_path: Path) -> None:
        """``contacts_topic=None`` → MetricsCollector builds no recorder."""
        c = MetricsCollector(adapter=_FakeAdapter(), poll_interval_s=0.01, work_dir=tmp_path)
        assert c._contact_recorder is None
        assert c._contact_collision_count is None

    def test_streams_are_written_into_the_work_dir(self, tmp_path: Path) -> None:
        """Every recorded stream lands beside the others, ready for the bundle."""
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), contacts_topic=self._TOPIC)
        assert c._odom_stream.log_path == tmp_path / ODOM_LOG_NAME
        assert c._scan_stream.log_path == tmp_path / SCAN_LOG_NAME
        assert c._contact_recorder is not None
        assert c._contact_recorder.log_path == tmp_path / CONTACTS_LOG_NAME

    def test_start_launches_ros2_bag_record_into_the_work_dir(self, tmp_path: Path) -> None:
        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as mock_popen:
            recorder.start()
        assert mock_popen.call_args.args[0] == [
            "ros2",
            "bag",
            "record",
            "-o",
            str(tmp_path / "contacts_bag"),
            "-s",
            "sqlite3",
            "--qos-profile-overrides-path",
            str(tmp_path / "contact_recorder_qos.yaml"),
            self._TOPIC,
        ]
        assert mock_popen.call_args.kwargs["stdout"] is recorder._recorder_log_fh
        assert mock_popen.call_args.kwargs["stderr"] is subprocess.STDOUT
        assert (tmp_path / CONTACT_RECORDER_LOG_NAME).is_file()

    def test_the_recorder_queues_400_messages_of_the_topic(self, tmp_path: Path) -> None:
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            _ContactBagRecorder(self._TOPIC, tmp_path).start()
        assert (tmp_path / "contact_recorder_qos.yaml").read_text() == (
            "/simsentry/contacts:\n"
            "  history: keep_last\n"
            "  depth: 400\n"
            "  reliability: reliable\n"
            "  durability: volatile\n"
        )

    def test_the_recorder_runs_in_the_collectors_environment(self, tmp_path: Path) -> None:
        env = {"ROS_DOMAIN_ID": "72", "PATH": "/opt/ros/bin"}
        c = MetricsCollector(
            adapter=_FakeAdapter(), work_dir=tmp_path, contacts_topic=self._TOPIC, env=env
        )
        assert c._contact_recorder is not None
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as mock_popen:
            c._contact_recorder.start()
        assert mock_popen.call_args.kwargs["env"] == env
        assert mock_popen.call_args.kwargs["env"] is not env

    def test_start_clears_what_an_earlier_run_left(self, tmp_path: Path) -> None:
        """``ros2 bag record -o`` refuses a folder that exists, and an old log is not this run's."""
        (tmp_path / "contacts_bag").mkdir()
        (tmp_path / "contacts_bag" / "old_0.db3").write_bytes(b"old")
        (tmp_path / CONTACTS_LOG_NAME).write_text(SAMPLE_CONTACTS_BODY_WALL, encoding="utf-8")
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            _ContactBagRecorder(self._TOPIC, tmp_path).start()
        assert not (tmp_path / "contacts_bag").exists()
        assert not (tmp_path / CONTACTS_LOG_NAME).exists()

    def test_a_launch_failure_leaves_the_recorder_inert(self, tmp_path: Path) -> None:
        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        with patch(
            "simsentry.eval.metrics.popen_session_leader",
            side_effect=FileNotFoundError("ros2 not found"),
        ):
            recorder.start()
        assert recorder._proc is None
        assert recorder._recorder_log_fh is None
        assert recorder.stop(None, 40.0) is None
        assert recorder.failure is None

    def test_a_work_dir_that_cannot_be_written_leaves_the_recorder_inert(
        self, tmp_path: Path
    ) -> None:
        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        with patch("builtins.open", side_effect=OSError("read-only filesystem")):
            recorder.start()
        assert recorder._proc is None
        assert recorder.stop(None, 40.0) is None

    def test_stop_interrupts_the_recorder_so_it_writes_its_bag(self, tmp_path: Path) -> None:
        _, _, mock_int, mock_term = self._run(tmp_path, [])
        mock_int.assert_called_once()
        mock_term.assert_not_called()

    def test_stop_unread_kills_the_recorder_and_removes_its_bag_unread(
        self, tmp_path: Path
    ) -> None:
        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        fake = _FakePopen()
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=fake),
            patch("simsentry.eval.metrics.kill_process_group") as mock_kill,
            patch("simsentry.eval.metrics.interrupt_process_group") as mock_int,
            patch("simsentry.eval.metrics.read_contact_bag") as mock_read,
        ):
            recorder.start()
            (tmp_path / "contacts_bag").mkdir()
            recorder.stop_unread()
        assert mock_kill.call_args.args[0] is fake
        mock_int.assert_not_called()
        mock_read.assert_not_called()
        assert not (tmp_path / "contacts_bag").exists()
        assert recorder.stop(None, 40.0) is None

    def test_stop_unread_after_a_stop_a_signal_cut_reads_the_bag_no_more(
        self, tmp_path: Path
    ) -> None:
        """Phase 15's stop is not deferred, so a signal can end it inside the bag's read."""
        reads: list[Path] = []

        def _read(bag_dir: Path):
            reads.append(bag_dir)
            yield from _bumper_messages("base_link", 10.0, 11.0)
            raise KeyboardInterrupt("SIGTERM")

        recorder = _ContactBagRecorder(self._TOPIC, tmp_path)
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()),
            patch("simsentry.eval.metrics.interrupt_process_group"),
            patch("simsentry.eval.metrics.kill_process_group"),
            patch("simsentry.eval.metrics.read_contact_bag", side_effect=_read),
        ):
            recorder.start()
            (tmp_path / "contacts_bag").mkdir()
            with pytest.raises(KeyboardInterrupt):
                recorder.stop(None, 40.0)
            recorder.stop_unread()
        assert len(reads) == 1
        assert not (tmp_path / "contacts_bag").exists()
        assert not (tmp_path / CONTACTS_LOG_NAME).exists()

    def test_stop_reads_the_bag_into_the_contact_log(self, tmp_path: Path) -> None:
        messages = _bumper_messages("base_link", 10.0, 40.0)
        messages[500] = messages[500]._replace(pairs=_WALL)
        recorder, summary, _, _ = self._run(tmp_path, messages)
        assert summary is not None
        assert summary.collision_count == 1
        assert summary.collision_stamps == [pytest.approx(20.0)]
        assert summary.coverage_by_bumper["base_link"].samples == 1501
        assert recorder.failure is None
        assert parse_contact_stream(io.StringIO((tmp_path / CONTACTS_LOG_NAME).read_text())) == (
            summary
        )

    def test_the_contact_log_holds_the_run_from_its_start(self, tmp_path: Path) -> None:
        """A contact before the start is setup, so the log and the count leave it out."""
        messages = _bumper_messages("base_link", 5.0, 40.0)
        messages[100] = messages[100]._replace(pairs=_WALL)
        messages[750] = messages[750]._replace(pairs=_WALL)
        recorder, summary, _, _ = self._run(tmp_path, messages, start_stamp_s=10.0)
        assert summary is not None
        assert summary.collision_stamps == [pytest.approx(20.0)]
        assert summary.coverage_by_bumper["base_link"].first_stamp_s == pytest.approx(10.0)
        assert recorder.failure is None
        assert recorder.unchecked == _NO_STEADY_BUMPER

    def test_a_recording_that_starts_after_the_run_names_its_lead(self, tmp_path: Path) -> None:
        recorder, summary, _, _ = self._run(
            tmp_path, _bumper_messages("base_link", 11.5, 40.0), start_stamp_s=10.0
        )
        assert summary is not None
        assert recorder.failure == (
            "the contact recording's first message from base_link is 1.5 s after the run started"
        )

    def test_a_recording_that_lost_steps_keeps_its_count(self, tmp_path: Path) -> None:
        messages = _resting_wheel("wheel_left_link", 10.0, 40.0, dropped={500}) + _bumper_messages(
            "base_link", 10.0, 40.0, pairs=_WALL
        )
        recorder, summary, _, _ = self._run(tmp_path, messages, start_stamp_s=10.0)
        assert summary is not None
        assert summary.collision_count == 1
        assert recorder.failure == (
            "the contact recording lost wheel_left_link's messages between sim 19.98 and 20.02 s "
            "before its recorder took them: the recorder's longest pause there was 0.02 s, and "
            "its queue of 400 takes 4.0 s to fill"
        )
        assert recorder.unchecked is None

    def test_a_bag_read_whole_is_removed(self, tmp_path: Path) -> None:
        self._run(tmp_path, _bumper_messages("base_link", 10.0, 40.0))
        assert not (tmp_path / "contacts_bag").exists()

    def test_a_bag_with_no_message_yields_none(self, tmp_path: Path) -> None:
        recorder, summary, _, _ = self._run(tmp_path, [])
        assert summary is None
        assert recorder.failure is None
        assert not (tmp_path / "contacts_bag").exists()

    def test_an_unreadable_bag_names_the_reason(self, tmp_path: Path) -> None:
        recorder, summary, _, _ = self._run(
            tmp_path, ContactBagError("contacts_bag_0.db3 cannot be read (file is not a database)")
        )
        assert summary is None
        assert recorder.failure == (
            "the contact recorder's bag could not be read "
            "(contacts_bag_0.db3 cannot be read (file is not a database))"
        )
        assert not (tmp_path / "contacts_bag").exists()

    def test_a_recorder_that_fell_behind_keeps_its_count(self, tmp_path: Path) -> None:
        """The contacts it did record are real, so the report shows them beside the reason."""
        messages = _bumper_messages("base_link", 10.0, 34.0, pairs=_WALL)
        recorder, summary, _, _ = self._run(tmp_path, messages, stop_stamp_s=40.0)
        assert summary is not None
        assert summary.collision_count == 1
        assert recorder.failure == (
            "the contact recorder's last message is 6.0 s before the run ended"
        )
        assert not (tmp_path / "contacts_bag").exists()

    def test_a_recorder_that_exited_early_yields_none(self, tmp_path: Path) -> None:
        """A recorder that died mid-run left a partial bag: no count, not a low one."""
        recorder, summary, mock_int, mock_term = self._run(
            tmp_path, _bumper_messages("base_link", 100.0, 123.0), exit_code=1
        )
        assert summary is None
        mock_int.assert_not_called()
        mock_term.assert_called_once()
        assert recorder.failure == "the contact recorder exited with code 1 at sim 123 s"
        assert not (tmp_path / "contacts_bag").exists()

    def test_a_recorder_killed_before_its_first_message_names_the_signal(
        self, tmp_path: Path
    ) -> None:
        recorder, summary, _, _ = self._run(tmp_path, [], exit_code=-11)
        assert summary is None
        assert recorder.failure == (
            "the contact recorder exited with signal SIGSEGV before its first message"
        )

    def test_a_recorder_that_exited_leaving_no_readable_bag_says_so(self, tmp_path: Path) -> None:
        recorder, _, _, _ = self._run(
            tmp_path, ContactBagError("contacts_bag contains no .db3 file"), exit_code=1
        )
        assert (
            recorder.failure == "the contact recorder exited with code 1 and left no readable bag"
        )

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_collector_records_the_contact_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        streams = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        mock_popen.side_effect = lambda cmd, **kwargs: (
            _FakePopen() if cmd[1] == "bag" else streams(cmd, **kwargs)
        )
        messages = _bumper_messages("base_link", 10.0, 20.0)
        messages[100] = messages[100]._replace(pairs=_WALL)
        clock = iter([10.0, 20.0])
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            contacts_topic=self._TOPIC,
            work_dir=tmp_path,
            poll_interval_s=0.01,
            sim_clock=lambda: next(clock),
        )
        with (
            patch("simsentry.eval.metrics.interrupt_process_group"),
            patch("simsentry.eval.metrics.terminate_process_group"),
            patch("simsentry.eval.metrics.read_contact_bag", return_value=iter(messages)),
        ):
            c.start()
            snap = c.stop()
        assert snap.collision_count == 1
        assert snap.contact_coverage is not None
        assert snap.contact_coverage.samples == 501
        assert sorted(snap.contact_coverage_by_bumper) == ["base_link"]
        assert snap.contact_source_error is None
        assert snap.contact_recording_unchecked == _NO_STEADY_BUMPER
        assert snap.actor_contact is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_recorded_actor_contact_ends_after_the_bumpers_last_clear_message(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        streams = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        mock_popen.side_effect = lambda cmd, **kwargs: (
            _FakePopen() if cmd[1] == "bag" else streams(cmd, **kwargs)
        )
        messages = _bumper_messages("base_link", 10.0, 20.0)
        actor = (("robot::base_link::collision", "dynamic_actor_0::link::collision"),)
        for index in range(100, 110):
            messages[index] = messages[index]._replace(pairs=actor)
        clock = iter([10.0, 20.0])
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            contacts_topic=self._TOPIC,
            work_dir=tmp_path,
            poll_interval_s=0.01,
            sim_clock=lambda: next(clock),
            moving_actors={"dynamic_actor_0": "forklift"},
        )
        with (
            patch("simsentry.eval.metrics.interrupt_process_group"),
            patch("simsentry.eval.metrics.terminate_process_group"),
            patch("simsentry.eval.metrics.read_contact_bag", return_value=iter(messages)),
        ):
            c.start()
            snap = c.stop()
        contact = snap.actor_contact
        assert (contact.actor, contact.actor_type, contact.bumper) == (
            "dynamic_actor_0",
            "forklift",
            "base_link",
        )
        assert contact.stamp_s == pytest.approx(12.0)
        assert contact.last_clear_stamp_s == pytest.approx(11.98)
        assert contact.collision_count == 1

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_contact_recorder_can_start_ahead_of_the_collector(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        streams = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        mock_popen.side_effect = lambda cmd, **kwargs: (
            _FakePopen() if cmd[1] == "bag" else streams(cmd, **kwargs)
        )
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            contacts_topic=self._TOPIC,
            work_dir=tmp_path,
            poll_interval_s=0.01,
        )
        c.start_contact_recording()
        launched = [call.args[0][1] for call in mock_popen.call_args_list]
        assert launched == ["bag"]
        with (
            patch("simsentry.eval.metrics.interrupt_process_group"),
            patch("simsentry.eval.metrics.terminate_process_group"),
            patch("simsentry.eval.metrics.read_contact_bag", return_value=iter([])),
        ):
            c.start()
            c.stop()
        launched = [call.args[0][1] for call in mock_popen.call_args_list]
        assert launched.count("bag") == 1
        assert launched.count("topic") == 2

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_collector_carries_the_shortfall_to_the_snapshot(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        streams = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        mock_popen.side_effect = lambda cmd, **kwargs: (
            _FakePopen() if cmd[1] == "bag" else streams(cmd, **kwargs)
        )
        clock = iter([10.0, 30.0])
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            contacts_topic=self._TOPIC,
            work_dir=tmp_path,
            poll_interval_s=0.01,
            sim_clock=lambda: next(clock),
        )
        with (
            patch("simsentry.eval.metrics.interrupt_process_group"),
            patch("simsentry.eval.metrics.terminate_process_group"),
            patch(
                "simsentry.eval.metrics.read_contact_bag",
                return_value=iter(_bumper_messages("base_link", 10.0, 20.0)),
            ),
        ):
            c.start()
            snap = c.stop()
        assert snap.collision_count == 0
        assert snap.contact_source_error == (
            "the contact recorder's last message is 10.0 s before the run ended"
        )

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_collector_carries_the_recorder_exit_to_the_snapshot(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """A recorder that died mid-run reaches the verdict as its own failure."""

        class _SegfaultPopen(_FakePopen):
            def poll(self) -> int | None:
                return -11

        streams = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        mock_popen.side_effect = lambda cmd, **kwargs: (
            _SegfaultPopen() if cmd[1] == "bag" else streams(cmd, **kwargs)
        )
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            contacts_topic=self._TOPIC,
            work_dir=tmp_path,
            poll_interval_s=0.01,
        )
        with (
            patch("simsentry.eval.metrics.terminate_process_group"),
            patch(
                "simsentry.eval.metrics.read_contact_bag",
                return_value=iter(_bumper_messages("base_link", 100.0, 123.0)),
            ),
        ):
            c.start()
            snap = c.stop()
        assert snap.odom_coverage.samples > 0
        assert snap.collision_count is None
        assert snap.contact_source_error == (
            "the contact recorder exited with signal SIGSEGV at sim 123 s"
        )
        assert snap.contact_coverage_by_bumper == {}

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_log_path_collector_leaves_contact_coverage_none(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """An engine-written log holds baselines and transitions only, so no coverage."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        (tmp_path / CONTACTS_LOG_NAME).write_text(SAMPLE_CONTACTS_EMPTY, encoding="utf-8")
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            contacts_log_path=tmp_path / CONTACTS_LOG_NAME,
            poll_interval_s=0.01,
        )
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.collision_count == 0
        assert snap.contact_coverage is None
        assert snap.contact_coverage_by_bumper == {}


class TestContactsLogPathMode:
    """``contacts_log_path``: parse a ``contacts.log`` the engine has
    already written instead of recording a contacts topic stream.

    The Isaac PhysX recorder writes the log itself, so the collector starts
    no ``ros2 topic echo`` subprocess.
    """

    def test_no_contact_recorder_in_log_path_mode(self, tmp_path: Path) -> None:
        """A log-path collector never builds a ``_ContactBagRecorder``."""
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            contacts_log_path=tmp_path / CONTACTS_LOG_NAME,
        )
        assert c._contact_recorder is None
        assert c._contacts_log_path == tmp_path / CONTACTS_LOG_NAME

    def test_log_path_mode_needs_no_work_dir(self, tmp_path: Path) -> None:
        """Unlike contacts_topic, contacts_log_path does not require work_dir."""
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            contacts_log_path=tmp_path / CONTACTS_LOG_NAME,
        )
        assert c._contact_recorder is None

    def test_topic_and_log_path_together_rejected(self, tmp_path: Path) -> None:
        """contacts_topic + contacts_log_path is a configuration error."""
        with pytest.raises(ValueError, match="not both"):
            MetricsCollector(
                adapter=_FakeAdapter(),
                contacts_topic="/simsentry/contacts",
                contacts_log_path=tmp_path / CONTACTS_LOG_NAME,
                work_dir=tmp_path,
            )

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_parses_pre_recorded_log(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """A clear-to-contact transition in the log reaches the snapshot."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        log = _write_contacts_log(
            tmp_path / CONTACTS_LOG_NAME,
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL,
        )
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(), contacts_log_path=log, poll_interval_s=0.01
        )
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.collision_count == 1
        assert snap.collision_stamps == [pytest.approx(124.0)]
        assert snap.actor_contact is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_an_engine_log_names_the_actor_it_was_written_for(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        log = _write_contacts_log(
            tmp_path / CONTACTS_LOG_NAME,
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_BODY_WALL.replace("close_wall::link::collision", "dynamic_actor_1"),
        )
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            contacts_log_path=log,
            poll_interval_s=0.01,
            moving_actors={"dynamic_actor_1": "human"},
        )
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.collision_count == 1
        assert snap.actor_contact is not None
        assert snap.actor_contact.actor == "dynamic_actor_1"
        assert snap.actor_contact.stamp_s == pytest.approx(124.0)
        assert snap.actor_contact.last_clear_stamp_s is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_clean_log_reports_zero_not_none(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """A log with only ``states: []`` documents → 0, so the gate runs."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        log = _write_contacts_log(
            tmp_path / CONTACTS_LOG_NAME,
            SAMPLE_CONTACTS_EMPTY,
            SAMPLE_CONTACTS_EMPTY,
        )
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(), contacts_log_path=log, poll_interval_s=0.01
        )
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.collision_count == 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_missing_log_leaves_count_none(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """No log file on disk → collision_count None → gate SKIPs."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            contacts_log_path=tmp_path / "never_written.log",
            poll_interval_s=0.01,
        )
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.collision_count is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_log_path_mode_subscribes_to_no_contacts_topic(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """Log-path mode parses the file instead of recording a contacts stream."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        log = _write_contacts_log(tmp_path / CONTACTS_LOG_NAME, SAMPLE_CONTACTS_EMPTY)
        c = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            contacts_log_path=log,
            poll_interval_s=0.01,
        )
        c.start()
        c.stop()
        assert [call.args[0][3] for call in mock_popen.call_args_list] == ["/odom", "/scan"]


class TestMaxSpeedTracking:
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_peak_tracked(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """max_speed_mps should reflect the fastest sample in the stream."""
        mock_popen.side_effect = _stream_side_effect(
            odom=[SAMPLE_ODOM_YAML, SAMPLE_ODOM_YAML, SAMPLE_ODOM_FAST_YAML],
            scan=SAMPLE_SCAN_LINE,
        )

        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path, poll_interval_s=0.01)
        c.start()
        time.sleep(0.15)
        snap = c.stop()

        # The fast odom has speed ≈ sqrt(1.5² + 0.2²) ≈ 1.513
        assert snap.max_speed_mps is not None
        assert snap.max_speed_mps > 1.0


class TestLidarRangeTracking:
    @staticmethod
    def _scan_side_effect():
        """A stream that closes on an obstacle: 0.28 m twice, then 0.03 m."""
        return _stream_side_effect(
            odom=SAMPLE_ODOM_YAML,
            scan=[SAMPLE_SCAN_LINE, SAMPLE_SCAN_LINE, SAMPLE_SCAN_CLOSE_LINE],
        )

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_raw_minimum_follows_the_closest_return(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._scan_side_effect()

        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.15)
        snap = c.stop()

        assert snap.min_lidar_range_m == pytest.approx(0.03)
        assert snap.scan_coverage.samples == 3

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_clearance_is_left_to_the_runner(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """The runner measures clearance from the world after the drive, never from the scan."""
        mock_popen.side_effect = self._scan_side_effect()

        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.15)
        snap = c.stop()

        assert snap.min_clearance_m is None
        assert snap.clearance_samples == []
        assert snap.clearance_skip_reason is None


class TestCollectorLifecycle:
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_start_stop_returns_snapshot(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.10)
        snap = c.stop()

        assert isinstance(snap, MetricsSnapshot)
        assert snap.sample_count > 0
        assert snap.duration_s > 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_double_start_raises(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.05)
        c.start()
        try:
            with pytest.raises(RuntimeError, match="already running"):
                c.start()
        finally:
            c.stop()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_odom_track_populated(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.10)
        snap = c.stop()
        assert len(snap.speed_track) > 0
        assert snap.speed_track[0][1:3] == pytest.approx((2.34, -1.56))

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_topic_unavailable_graceful(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """A subscriber that cannot launch still leaves a clean snapshot."""
        mock_popen.side_effect = FileNotFoundError("ros2 not found")
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.08)
        snap = c.stop()
        assert snap.sample_count == 0
        assert snap.min_clearance_m is None
        assert snap.max_speed_mps is None


class TestStopWithTheThreadStillRunning:
    """A collector thread that outlives the join is left the only reader of the streams."""

    @staticmethod
    def _stop_while_the_thread_reduces(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **collector_kwargs
    ) -> tuple[int, float]:
        """Hold the collector thread in its first scan reduction, write two more scans, then stop.

        Returns:
            The most threads reading a scan at once, and the seconds
            ``stop()`` took.
        """
        monkeypatch.setattr("simsentry.eval.metrics._COLLECTOR_JOIN_TIMEOUT_S", 0.05)
        collector = MetricsCollector(
            adapter=_FakeAdapter(),
            work_dir=tmp_path,
            poll_interval_s=0.01,
            **collector_kwargs,
        )
        reduce = parse_scan_line
        inside = 0
        most_inside = 0
        count_lock = threading.Lock()
        thread_held = threading.Event()
        release = threading.Event()

        def counting_reduce(*args, **kwargs):
            nonlocal inside, most_inside
            with count_lock:
                inside += 1
                most_inside = max(most_inside, inside)
            try:
                if not thread_held.is_set() and threading.current_thread() is collector._thread:
                    thread_held.set()
                    release.wait(timeout=30.0)
                return reduce(*args, **kwargs)
            finally:
                with count_lock:
                    inside -= 1

        monkeypatch.setattr("simsentry.eval.metrics.parse_scan_line", counting_reduce)
        collector.start()
        try:
            assert thread_held.wait(timeout=5.0)
            with open(tmp_path / SCAN_LOG_NAME, "a", encoding="utf-8") as fh:
                fh.write(SAMPLE_SCAN_LINE * 2)
            started = time.monotonic()
            collector.stop()
            stop_s = time.monotonic() - started
            assert collector._thread.is_alive()
        finally:
            release.set()
            collector._thread.join(timeout=5.0)
        return most_inside, stop_s

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_scans_are_read_on_one_thread_at_a_time(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A second thread must not read a stream the poll thread may still be reading."""
        mock_popen.side_effect = _stream_side_effect(odom=SAMPLE_ODOM_YAML, scan=[SAMPLE_SCAN_LINE])

        with caplog.at_level(logging.WARNING):
            most_inside, stop_s = self._stop_while_the_thread_reduces(tmp_path, monkeypatch)

        assert most_inside == 1
        assert stop_s < 1.0
        assert any(
            "0 odometry and 2 scan documents at the end of the run are left unread" in r.message
            for r in caplog.records
        )

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_warning_counts_the_ground_truth_stream_too(
        self,
        mock_popen: MagicMock,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The held thread never reads the ground-truth stream, so its two documents are unread."""
        mock_popen.side_effect = _stream_side_effect(
            odom=SAMPLE_ODOM_YAML,
            scan=[SAMPLE_SCAN_LINE],
            ground_truth=[_ground_truth_doc(100, -9.4), _ground_truth_doc(101, -9.3)],
        )

        with caplog.at_level(logging.WARNING):
            self._stop_while_the_thread_reduces(
                tmp_path, monkeypatch, ground_truth_topic="/simsentry/ground_truth"
            )

        assert any(
            "0 odometry, 2 scan and 2 ground-truth documents at the end of the run are left "
            "unread" in r.message
            for r in caplog.records
        )


class TestCollectMetricsDuringNav:
    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_integration(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)

        def fake_nav(**kwargs) -> dict:
            time.sleep(0.08)
            return {"status": "succeeded", "duration_s": 0.08}

        nav_result, snap = collect_metrics_during_nav(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),  # type: ignore[arg-type]
            nav_callable=fake_nav,
            nav_args={"x": 1.0, "y": 0.0, "yaw": 0.0},
        )

        assert nav_result["status"] == "succeeded"
        assert isinstance(snap, MetricsSnapshot)
        assert snap.duration_s > 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_nav_failure_still_returns_metrics(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        """If nav_callable raises, metrics should still be collected."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)

        def failing_nav(**kwargs) -> dict:
            time.sleep(0.05)
            raise RuntimeError("Nav failed")

        with pytest.raises(RuntimeError, match="Nav failed"):
            collect_metrics_during_nav(
                work_dir=tmp_path,
                adapter=_FakeAdapter(),  # type: ignore[arg-type]
                nav_callable=failing_nav,
                nav_args={},
            )
        # The finally block in collect_metrics_during_nav calls stop(),
        # but the exception propagates. This test just ensures no hang.


class TestEngineStamping:
    """``MetricsSnapshot.engine`` is read from the adapter, not the runner."""

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_stamp_matches_adapter_engine_name(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        for engine in ("gazebo", "isaac"):
            adapter = _FakeAdapter(engine_name=engine)
            c = MetricsCollector(work_dir=tmp_path, adapter=adapter, poll_interval_s=0.01)
            c.start()
            time.sleep(0.05)
            snap = c.stop()
            assert snap.engine == engine


class TestStreamEnvironment:
    """The stream subscribers read the plain topics in the environment the collector is given."""

    @staticmethod
    def _launched_topics(mock_popen: MagicMock) -> list[str]:
        return [call.args[0][3] for call in mock_popen.call_args_list]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_topics_are_the_bare_names(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect()
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path)
        c.start()
        c.stop()
        assert self._launched_topics(mock_popen) == ["/odom", "/scan"]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_environment_reaches_every_stream(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect()
        env = {"ROS_DOMAIN_ID": "72", "PATH": "/opt/ros/bin"}
        c = MetricsCollector(adapter=_FakeAdapter(), work_dir=tmp_path, env=env)
        c.start()
        c.stop()
        assert self._launched_topics(mock_popen) == ["/odom", "/scan"]
        assert [call.kwargs["env"] for call in mock_popen.call_args_list] == [
            {**env, "PYTHONUNBUFFERED": "1"}
        ] * 2
        assert env == {"ROS_DOMAIN_ID": "72", "PATH": "/opt/ros/bin"}


class TestSpeedTrack:
    """World-frame ``(t, x, y, speed)`` samples for the speed-zone gate."""

    @staticmethod
    def _odom_and_scan():
        return _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)

    @staticmethod
    def _nothing():
        return _stream_side_effect()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_stream_fills_the_track_in_world_frame(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._odom_and_scan()
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.1)
        snap = c.stop()

        assert snap.speed_track
        assert len(snap.speed_track) == snap.odom_coverage.samples
        t, x, y, _, speed = snap.speed_track[0]
        assert (x, y) == pytest.approx((2.34, -1.56))
        assert speed == pytest.approx(snap.max_speed_mps)
        # The message header stamp, not the wall clock at the poll's return.
        assert t == pytest.approx(100.5)
        stamps = [s[0] for s in snap.speed_track]
        assert stamps == sorted(stamps)
        assert snap.speed_samples == [(s[0], s[4]) for s in snap.speed_track]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_spawn_anchored_odom_leaves_the_track_empty(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._odom_and_scan()
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01, world_frame_odom=False
        )
        c.start()
        time.sleep(0.1)
        snap = c.stop()

        assert snap.speed_track == []
        # The ceiling gate's series is frame-agnostic, so it is still filled.
        assert snap.speed_samples
        assert len(snap.speed_samples) == snap.odom_coverage.samples

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_adapter_track_drained_at_start_and_stop(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """Samples the engine recorded before start belong to setup and are discarded."""
        mock_popen.side_effect = self._nothing()
        adapter = _FakeAdapter(speed_track=[(0.0, 9.0, 9.0, 0.0, 0.9)])
        c = MetricsCollector(work_dir=tmp_path, adapter=adapter, poll_interval_s=0.01)
        c.start()
        assert adapter.drain_calls == 1
        adapter._speed_track.extend([(5.0, 1.0, 2.0, 0.0, 0.5), (5.1, 1.1, 2.0, 0.0, 0.6)])
        snap = c.stop()

        assert snap.ground_truth_speed_track == [
            (5.0, 1.0, 2.0, 0.0, 0.5),
            (5.1, 1.1, 2.0, 0.0, 0.6),
        ]
        assert adapter.drain_calls == 2

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_track_sample_after_the_stop_stamp_is_cut(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """The engine keeps recording while the streams stop, so the window ends at the stop stamp."""
        mock_popen.side_effect = self._nothing()
        clock = iter([4.0, 5.1])
        track = [(5.0, 1.0, 2.0, 0.0, 0.5), (5.1, 1.1, 2.0, 0.0, 0.6), (5.37, 1.2, 2.0, 0.0, 0.6)]
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            sim_clock=lambda: next(clock),
            speed_track_source=lambda: list(track),
        )
        c.start()
        snap = c.stop()

        assert snap.stop_stamp_s == 5.1
        assert snap.ground_truth_speed_track == track[:2]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_failing_pre_start_drain_does_not_block_start(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._nothing()
        calls: list[int] = []

        def _flaky() -> list[tuple[float, float, float, float]]:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("view not built yet")
            return [(1.0, 0.0, 0.0, 0.0, 0.1)]

        c = MetricsCollector(
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            speed_track_source=_flaky,
            work_dir=tmp_path,
        )
        c.start()
        snap = c.stop()

        assert snap.ground_truth_speed_track == [(1.0, 0.0, 0.0, 0.0, 0.1)]
        assert len(calls) == 2

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_no_track_when_the_adapter_provides_none(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._nothing()
        adapter = _FakeAdapter()
        c = MetricsCollector(work_dir=tmp_path, adapter=adapter, poll_interval_s=0.01)
        c.start()
        snap = c.stop()

        assert snap.ground_truth_speed_track == []
        assert adapter.drain_calls == 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_explicit_source_overrides_the_adapter(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._nothing()
        adapter = _FakeAdapter(speed_track=[(0.0, 9.0, 9.0, 9.0)])
        c = MetricsCollector(
            adapter=adapter,
            work_dir=tmp_path,
            poll_interval_s=0.01,
            speed_track_source=lambda: [(0.0, 1.0, 2.0, 0.0, 0.5)],
        )
        c.start()
        snap = c.stop()

        assert snap.ground_truth_speed_track == [(0.0, 1.0, 2.0, 0.0, 0.5)]
        assert adapter.drain_calls == 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_raising_source_warns_and_leaves_the_track_empty(
        self, mock_popen: MagicMock, caplog: pytest.LogCaptureFixture, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = self._nothing()

        def _boom():
            raise RuntimeError("view not built")

        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            speed_track_source=_boom,
        )
        c.start()
        with caplog.at_level("WARNING", logger="simsentry.eval.metrics"):
            snap = c.stop()

        assert snap.ground_truth_speed_track == []
        assert any("Ground-truth speed track unavailable" in r.message for r in caplog.records)

    def test_snapshot_fields_default_empty(self) -> None:
        snap = MetricsSnapshot()
        assert snap.speed_track == []
        assert snap.ground_truth_speed_track == []
        assert snap.ground_truth_coverage is None


def _ground_truth_doc(sec: int, x: float) -> str:
    """One world-frame pose document as the ground-truth publisher sends it."""
    return (
        SAMPLE_ODOM_YAML.replace("sec: 100", f"sec: {sec}")
        .replace("frame_id: odom", "frame_id: world")
        .replace("x: 2.34", f"x: {x}")
    )


class TestGroundTruthStream:
    """A ground-truth topic is streamed into the track both zone gates prefer."""

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_topic_fills_the_track_with_its_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(
            SAMPLE_ODOM_YAML,
            SAMPLE_SCAN_LINE,
            ground_truth=[_ground_truth_doc(100, -9.4), _ground_truth_doc(101, -9.3)],
        )
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            world_frame_odom=False,
            ground_truth_topic="/simsentry/ground_truth",
        )
        c.start()
        time.sleep(0.1)
        snap = c.stop()

        [odom, scan, ground_truth] = mock_popen.call_args_list
        assert ground_truth.args[0][3:6] == [
            "/simsentry/ground_truth",
            "nav_msgs/msg/Odometry",
            "--no-arr",
        ]
        assert (tmp_path / GROUND_TRUTH_LOG_NAME).is_file()
        assert [(t, x) for t, x, _, _, _ in snap.ground_truth_speed_track] == [
            (pytest.approx(100.5), pytest.approx(-9.4)),
            (pytest.approx(101.5), pytest.approx(-9.3)),
        ]
        assert snap.ground_truth_coverage is not None
        assert snap.ground_truth_coverage.samples == 2
        assert snap.ground_truth_coverage.first_stamp_s == pytest.approx(100.5)
        assert snap.ground_truth_coverage.last_stamp_s == pytest.approx(101.5)
        assert snap.speed_track == []

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_streamed_sample_after_the_stop_stamp_is_cut(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(
            SAMPLE_ODOM_YAML,
            SAMPLE_SCAN_LINE,
            ground_truth=[_ground_truth_doc(100, -9.4), _ground_truth_doc(101, -9.3)],
        )
        clock = iter([90.0, 101.0])
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            world_frame_odom=False,
            ground_truth_topic="/simsentry/ground_truth",
            sim_clock=lambda: next(clock),
        )
        c.start()
        time.sleep(0.1)
        snap = c.stop()

        assert [t for t, _, _, _, _ in snap.ground_truth_speed_track] == [pytest.approx(100.5)]
        assert snap.ground_truth_coverage is not None
        assert snap.ground_truth_coverage.last_stamp_s == pytest.approx(101.5)

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_silent_topic_leaves_an_empty_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML)
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            world_frame_odom=False,
            ground_truth_topic="/simsentry/ground_truth",
        )
        c.start()
        snap = c.stop()

        assert snap.ground_truth_speed_track == []
        assert snap.ground_truth_coverage is not None
        assert snap.ground_truth_coverage.samples == 0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_no_topic_records_no_coverage(self, mock_popen: MagicMock, tmp_path: Path) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        snap = c.stop()
        assert snap.ground_truth_coverage is None
        assert not (tmp_path / GROUND_TRUTH_LOG_NAME).exists()

    @pytest.mark.parametrize("from_adapter", [True, False])
    def test_a_topic_and_a_recorded_track_are_refused_together(
        self, tmp_path: Path, from_adapter: bool
    ) -> None:
        kwargs = {} if from_adapter else {"speed_track_source": lambda: []}
        adapter = _FakeAdapter(speed_track=[] if from_adapter else None)
        with pytest.raises(ValueError, match="not both"):
            MetricsCollector(
                work_dir=tmp_path,
                adapter=adapter,
                ground_truth_topic="/simsentry/ground_truth",
                **kwargs,
            )
        assert RosbagMetrics().speed_track == []


class _ExitedPopen(_FakePopen):
    """A subscriber that died before the run stopped it."""

    def poll(self) -> int | None:
        return -9


class _FailedPopen(_FakePopen):
    """A subscriber that exited with an error before the run stopped it."""

    def poll(self) -> int | None:
        return 1


_DAEMON_FAULT = "xmlrpc.client.Fault: <Fault 1: \"<class 'RuntimeError'>:!rclpy.ok()\">"

_DAEMON_FAULT_TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/opt/ros/humble/lib/python3.10/site-packages/ros2topic/verb/echo.py", line 146, '
    "in choose_qos\n"
    "    pubs_info = node.get_publishers_info_by_topic(args.topic_name)\n"
    '  File "/usr/lib/python3.10/xmlrpc/client.py", line 668, in close\n'
    "    raise Fault(**self._stack[0])\n"
    f"{_DAEMON_FAULT}\n"
    "\n"
)


def _odom_at(sec: int, nanosec: int = 0) -> str:
    return SAMPLE_ODOM_YAML.replace("sec: 100", f"sec: {sec}").replace(
        "nanosec: 500000000", f"nanosec: {nanosec}"
    )


class TestStackInputCoverage:
    """What the collector keeps for the stack-input checks and the start of the drive."""

    def test_the_tracker_keeps_each_stamped_arrival_in_order(self) -> None:
        tracker = _CoverageTracker(silence_limit_s=1.0)
        tracker.add(10.0, 1000.0)
        tracker.add(None, 1000.1)
        tracker.add(9.9)
        assert tracker.arrivals == [StreamArrival(1000.0, 10.0), StreamArrival(None, 9.9)]
        assert tracker.snapshot().silence_limit_s == 1.0

    def test_a_tracker_with_no_limit_keeps_no_arrival(self) -> None:
        tracker = _CoverageTracker()
        for stamp in (10.0, 40.0):
            tracker.add(stamp)
        assert tracker.arrivals == []

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_limits_given_at_start_reach_each_streams_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(
            [_odom_at(100), _odom_at(100, 100000000), _odom_at(101)], SAMPLE_SCAN_LINE
        )
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01, env={}
        )
        c.start(StackInputLimits(scan_s=1.0, odom_s=0.2))
        time.sleep(0.05)
        snap = c.stop()
        assert snap.odom_coverage.silence_limit_s == 0.2
        assert snap.scan_coverage.silence_limit_s == 1.0
        arrivals = c.stack_input_arrivals()
        assert [a.stamp_s for a in arrivals["/odom"]] == pytest.approx([100.0, 100.1, 101.0])
        assert {a.received_s for a in arrivals["/odom"] + arrivals["/scan"]} == {None}
        assert len(arrivals["/scan"]) == 3

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_on_jazzy_each_arrival_carries_its_receive_time(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(
            [
                _message_info(1000.0) + "---\n" + _odom_at(100),
                _message_info(1000.3) + "---\n" + _odom_at(101),
            ],
            [_scan_line(100, 500000000, (0.45, 0.28), received_s=1000.1)],
        )
        c = MetricsCollector(
            work_dir=tmp_path,
            adapter=_FakeAdapter(),
            poll_interval_s=0.01,
            env={"ROS_DISTRO": "jazzy"},
        )
        c.start(StackInputLimits(scan_s=1.0, odom_s=0.2))
        time.sleep(0.05)
        c.stop()
        assert all(
            call.args[0][-1] == "--include-message-info" for call in mock_popen.call_args_list
        )
        arrivals = c.stack_input_arrivals()
        assert arrivals["/odom"] == [
            StreamArrival(pytest.approx(1000.0), pytest.approx(100.0)),
            StreamArrival(pytest.approx(1000.3), pytest.approx(101.0)),
        ]
        assert [a.received_s for a in arrivals["/scan"]] == [pytest.approx(1000.1)]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_subscriber_that_exited_is_named_on_its_coverage(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        fill = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)

        def _side_effect(cmd, stdout=None, **kwargs):
            fill(cmd, stdout=stdout, **kwargs)
            return _ExitedPopen() if cmd[3] == "/scan" else _FakePopen()

        mock_popen.side_effect = _side_effect
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        time.sleep(0.03)
        snap = c.stop()
        assert snap.scan_coverage.reader_exit == "signal SIGKILL"
        assert snap.odom_coverage.reader_exit is None

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_reader_exits_name_each_exited_reader_of_the_topics_asked(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        def _side_effect(cmd, stdout=None, **kwargs):
            if cmd[3] == "/scan":
                stdout.write(_DAEMON_FAULT_TRACEBACK)
                stdout.flush()
                return _FailedPopen()
            return _FakePopen()

        mock_popen.side_effect = _side_effect
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            assert c.reader_exits(["/odom", "/scan"]) == [
                f'the /scan subscriber exited with code 1 after printing "{_DAEMON_FAULT}"'
            ]
            assert c.reader_exits(["/odom"]) == []
        finally:
            c.stop()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_wait_ends_once_every_stream_has_a_message(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            assert c.wait_for_first_samples(5.0).waiting == []
        finally:
            c.stop()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_wait_does_not_hold_for_the_low_scan(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        """No gate reads it, so its silence does not hold the goal."""
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01, low_scan=_LOW_SCAN
        )
        c.start()
        try:
            assert c.wait_for_first_samples(0.3).waiting == []
        finally:
            c.stop()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_wait_names_the_silent_streams_and_not_the_bag_at_its_end(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, "")
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            waiting = c.wait_for_first_samples(0.1, lambda: ["the rosbag's /scan"]).waiting
        finally:
            c.stop()
        assert waiting == ["/scan"]

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_bag_gets_time_and_never_counts_as_a_silent_stream(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        bag_checks: list[float] = []

        def bag_waiting() -> list[str]:
            bag_checks.append(time.monotonic())
            return ["the rosbag's /scan"]

        c.start()
        try:
            assert c.wait_for_first_samples(0.3, bag_waiting).waiting == []
        finally:
            c.stop()
        assert bag_checks[-1] - bag_checks[0] > 0.2

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_streams_that_start_inside_the_limit_start_no_control_reader(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        start_control = MagicMock()
        c.start()
        try:
            wait = c.wait_for_first_samples(5.0, start_control=start_control)
        finally:
            c.stop()
        assert wait.waiting == []
        start_control.assert_not_called()

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_stream_silent_at_the_limit_gets_the_limit_again_from_the_control_readers_message(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, "")
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        control = MagicMock()
        control.heard.return_value = True
        c.start()
        try:
            wait = c.wait_for_first_samples(0.1, start_control=lambda: control)
        finally:
            c.stop()
        assert wait.waiting == ["/scan"]
        assert wait.record.ended == "limit"
        assert wait.record.wall_s >= 0.2
        assert wait.record.control_heard_s is not None
        control.stop.assert_called_once_with()

    @patch("simsentry.eval.metrics.ClockControlReader")
    def test_the_clock_control_reader_runs_in_the_streams_environment(
        self, mock_reader: MagicMock, tmp_path: Path
    ) -> None:
        env = {"ROS_DOMAIN_ID": "85"}
        c = MetricsCollector(
            work_dir=tmp_path, adapter=_FakeAdapter(uses_ros2_daemon=False), env=env
        )
        assert c.start_clock_control() is mock_reader.return_value
        mock_reader.assert_called_once_with(env, use_daemon=False)

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_simulator_that_stands_still_holds_the_wait_past_its_limit(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, "")
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            wait = c.wait_for_first_samples(0.05, progress=_StandingSimulator(stopped_after_s=0.3))
        finally:
            c.stop()
        assert wait.waiting == ["/scan"]
        assert wait.record.ended == "simulator_stopped"
        assert wait.record.wall_s >= 0.3

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_bag_keeps_its_wall_limit_on_a_slow_simulator(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            wait = c.wait_for_first_samples(
                0.2,
                lambda: ["the rosbag's /scan"],
                progress=_SteppingSimulator(moves_after_s=0.0, rate=0.1),
            )
        finally:
            c.stop()
        assert wait.waiting == []
        assert wait.record.ended == "done"
        assert 0.2 <= wait.record.wall_s < 1.0

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_the_wait_holds_until_the_clock_has_moved(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            wait = c.wait_for_first_samples(5.0, progress=_SteppingSimulator(moves_after_s=0.4))
        finally:
            c.stop()
        assert wait.waiting == []
        assert wait.record.ended == "done"
        assert 0.4 <= wait.record.wall_s < 5.0
        assert wait.record.what == "the topic streams' first messages and a moving clock"

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_clock_that_never_moves_ends_the_wait_though_every_stream_started(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            wait = c.wait_for_first_samples(0.05, progress=_StandingSimulator(stopped_after_s=0.3))
        finally:
            c.stop()
        assert wait.waiting == []
        assert wait.record.ended == "simulator_stopped"

    @patch("simsentry.eval.metrics.popen_session_leader")
    def test_a_clock_that_cannot_be_read_does_not_hold_the_wait(
        self, mock_popen: MagicMock, tmp_path: Path
    ) -> None:
        mock_popen.side_effect = _stream_side_effect(SAMPLE_ODOM_YAML, SAMPLE_SCAN_LINE)
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter(), poll_interval_s=0.01)
        c.start()
        try:
            wait = c.wait_for_first_samples(5.0, progress=_UnreadSimulator())
        finally:
            c.stop()
        assert wait.waiting == []
        assert wait.record.ended == "done"
        assert wait.record.wall_s < 2.0


class _SteppingSimulator:
    """A simulator whose clock stands still at first and runs at a given rate from a given wall time on."""

    reader_name = "a test clock"

    def __init__(self, *, moves_after_s: float, rate: float = 1.0) -> None:
        self._started = time.monotonic()
        self._moves_after_s = moves_after_s
        self._rate = rate

    def sim_now_s(self) -> float:
        elapsed = time.monotonic() - self._started
        return 12.0 + self._rate * max(0.0, elapsed - self._moves_after_s)

    def stood_still_s(self) -> float:
        return 0.0


class _UnreadSimulator:
    """A simulator whose clock cannot be read."""

    reader_name = "a test clock"

    def sim_now_s(self) -> None:
        return None

    def stood_still_s(self) -> None:
        return None


class _StandingSimulator:
    """A simulator whose clock never moves and that reads as stopped from a given wall time on."""

    reader_name = "a test clock"

    def __init__(self, *, stopped_after_s: float) -> None:
        self._stopped_at = time.monotonic() + stopped_after_s

    def sim_now_s(self) -> float:
        return 12.0

    def stood_still_s(self) -> float:
        return 121.0 if time.monotonic() >= self._stopped_at else 0.5


class TestSpliceStreamHeads:
    def _bag(self, speed_t: float) -> RosbagMetrics:
        return RosbagMetrics(
            max_speed_mps=0.5,
            min_lidar_range_m=0.6,
            speed_samples=[(speed_t, 0.5)],
            speed_track=[(speed_t, 1.0, 2.0, 0.0, 0.5)],
            first_stamp_s=40.0,
        )

    def _snapshot(self) -> MetricsSnapshot:
        return MetricsSnapshot(
            speed_samples=[(39.5, 0.2), (40.8, 0.9), (41.3, 0.5)],
            speed_track=[(39.5, 0.9, 2.0, 0.0, 0.2), (40.8, 1.0, 2.0, 0.0, 0.9)],
        )

    def test_a_series_that_starts_by_dispatch_is_kept(self) -> None:
        bag = self._bag(0.5)
        assert splice_stream_heads(bag, self._snapshot(), 41.0) == (bag, [])

    def test_stream_samples_before_the_bag_count_below_zero(self) -> None:
        spliced, topics = splice_stream_heads(self._bag(1.2), self._snapshot(), 41.0)
        assert topics == ["/odom"]
        assert spliced.speed_samples == [(-0.5, 0.2), (0.8, 0.9), (1.2, 0.5)]
        assert spliced.speed_track == [
            (-0.5, 0.9, 2.0, 0.0, 0.2),
            (0.8, 1.0, 2.0, 0.0, 0.9),
            (1.2, 1.0, 2.0, 0.0, 0.5),
        ]
        assert spliced.max_speed_mps == 0.9
        assert spliced.stream_heads == {"odom": 41.2}
        assert spliced.first_stamp_s == 40.0


class TestStackTopicRecorder:
    """One recorder holds every topic the Nav2 silence checks read, and its bag is read at stop."""

    _FRAMES = StackFrames(
        global_frame="map", odom_frame="odom", transform_tolerance_s=1.0, broadcasts=True
    )

    @staticmethod
    def _bag(work_dir: Path) -> None:
        bag = work_dir / "stack_topics_bag"
        bag.mkdir()
        db = sqlite3.connect(bag / "stack_topics_bag_0.db3")
        db.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)")
        db.execute(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, "
            "timestamp INTEGER, data BLOB)"
        )
        db.execute("INSERT INTO topics VALUES (1, '/odom', 'nav_msgs/msg/Odometry')")
        odom = b"\x00\x01\x00\x00" + struct.pack("<iI", 61, 0) + struct.pack("<I", 5) + b"odom\x00"
        db.execute("INSERT INTO messages (topic_id, timestamp, data) VALUES (1, 7, ?)", (odom,))
        db.commit()
        db.close()

    def test_one_recorder_takes_all_four_topics_into_sqlite(self, tmp_path: Path) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with patch(
            "simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()
        ) as popen:
            recorder.start()

        cmd = popen.call_args.args[0]
        assert cmd[:3] == ["ros2", "bag", "record"]
        assert cmd[-8:] == [
            "-s",
            "sqlite3",
            "--qos-profile-overrides-path",
            str(tmp_path / "stack_topic_recorder_qos.yaml"),
            "/cmd_vel",
            "/tf",
            "/odom",
            "/scan",
        ]

    def test_the_recorder_asks_for_every_tf_and_cmd_vel_message(self, tmp_path: Path) -> None:
        """Keep-all on the two topics, and volatile so Nav2's ``/cmd_vel`` publisher is not refused."""
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            recorder.start()

        assert (tmp_path / "stack_topic_recorder_qos.yaml").read_text() == (
            "/tf:\n"
            "  history: keep_all\n"
            "  reliability: reliable\n"
            "  durability: volatile\n"
            "/cmd_vel:\n"
            "  history: keep_all\n"
            "  reliability: reliable\n"
            "  durability: volatile\n"
        )

    def test_stop_reads_the_bag_and_removes_it(self, tmp_path: Path) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            recorder.start()
        self._bag(tmp_path)
        with patch("simsentry.eval.metrics.interrupt_process_group"):
            record = recorder.stop()

        assert record is not None
        assert record.odom == [(7, 61.0)]
        assert recorder.unread is None
        assert not (tmp_path / "stack_topics_bag").exists()

    def test_a_recorder_that_left_no_bag_says_why(self, tmp_path: Path) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            recorder.start()
        with patch("simsentry.eval.metrics.interrupt_process_group"):
            assert recorder.stop() is None
        assert recorder.unread is not None
        assert recorder.unread.startswith(
            "the bag of the silence checks' recorder could not be read"
        )

    def test_stop_unread_kills_the_recorder_and_removes_its_bag_unread(
        self, tmp_path: Path
    ) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        fake = _FakePopen()
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=fake),
            patch("simsentry.eval.metrics.kill_process_group") as mock_kill,
            patch("simsentry.eval.metrics.interrupt_process_group") as mock_int,
            patch("simsentry.eval.metrics.read_stack_topic_bag") as mock_read,
        ):
            recorder.start()
            self._bag(tmp_path)
            recorder.stop_unread()
            assert recorder.stop() is None
        assert mock_kill.call_args.args[0] is fake
        mock_int.assert_not_called()
        mock_read.assert_not_called()
        assert not (tmp_path / "stack_topics_bag").exists()

    def test_a_running_recorder_names_what_its_bag_holds_none_of(self, tmp_path: Path) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            recorder.start()
        assert recorder.missing(61.0) == ["no /odom message", "no map to odom transform on /tf"]

        self._bag(tmp_path)
        assert recorder.missing(60.9) == [
            "no /odom message stamped at or before the newest /clock sample",
            "no map to odom transform on /tf",
        ]
        assert recorder.missing(61.0) == ["no map to odom transform on /tf"]

    def test_a_recorder_that_is_not_running_names_nothing(self, tmp_path: Path) -> None:
        recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        assert recorder.missing(61.0) == []

        fake = _FakePopen()
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=fake):
            recorder.start()
        fake.terminate()
        assert recorder.missing(61.0) == []

    def test_a_stack_that_publishes_no_transform_names_nothing(self, tmp_path: Path) -> None:
        frames = self._FRAMES.model_copy(update={"broadcasts": False})
        recorder = _StackTopicRecorder(tmp_path, frames)
        with patch("simsentry.eval.metrics.popen_session_leader", return_value=_FakePopen()):
            recorder.start()
        assert recorder.missing(61.0) == []

    def test_the_collector_passes_on_what_its_recorder_names(self, tmp_path: Path) -> None:
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter())
        assert c.stack_recorder_missing(61.0) == []

        c._stack_recorder = MagicMock(spec=_StackTopicRecorder)
        c._stack_recorder.missing.return_value = ["no /odom message"]
        assert c.stack_recorder_missing(61.0) == ["no /odom message"]
        c._stack_recorder.missing.assert_called_once_with(61.0)

    def test_the_collector_stops_the_recorder_unread(self, tmp_path: Path) -> None:
        c = MetricsCollector(work_dir=tmp_path, adapter=_FakeAdapter())
        c._stack_recorder = _StackTopicRecorder(tmp_path, self._FRAMES)
        with (
            patch.object(TopicStreamReader, "stop_unread", autospec=True),
            patch.object(_StackTopicRecorder, "stop_unread", autospec=True) as recorder,
        ):
            c.stop_unread()
        recorder.assert_called_once_with(c._stack_recorder)
