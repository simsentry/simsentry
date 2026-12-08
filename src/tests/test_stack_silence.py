# SPDX-License-Identifier: MIT
"""The Nav2 silence checks: the recorder's bag read without ROS 2, and each check's bounds."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

import pytest

from simsentry.eval.stack_inputs import read_stack_frames
from simsentry.eval.stack_silence import (
    CMD_VEL_SILENT_STATUS,
    MAP_ODOM_SILENT_STATUS,
    LiveBagReader,
    StackFrames,
    StackSilenceRead,
    StackTopicError,
    StackTopicRecord,
    map_odom_age_text,
    map_odom_under_tolerance,
    read_stack_silences,
    read_stack_topic_bag,
)

_FRAMES = StackFrames(
    global_frame="map", odom_frame="odom", transform_tolerance_s=1.0, broadcasts=True
)


class _Cdr:
    """Little-endian CDR, aligned from the end of the 4-byte encapsulation header."""

    def __init__(self) -> None:
        self.data = bytearray(b"\x00\x01\x00\x00")

    def _align(self, size: int) -> None:
        while (len(self.data) - 4) % size:
            self.data.append(0)

    def u32(self, value: int) -> "_Cdr":
        self._align(4)
        self.data += struct.pack("<I", value)
        return self

    def stamp(self, sec: int, nanosec: int) -> "_Cdr":
        self._align(4)
        self.data += struct.pack("<iI", sec, nanosec)
        return self

    def string(self, text: str) -> "_Cdr":
        raw = text.encode() + b"\x00"
        self.u32(len(raw))
        self.data += raw
        return self

    def doubles(self, *values: float) -> "_Cdr":
        self._align(8)
        self.data += struct.pack(f"<{len(values)}d", *values)
        return self


def _stamped(sec: int, nanosec: int, frame: str) -> _Cdr:
    return _Cdr().stamp(sec, nanosec).string(frame)


def _tf(*transforms: tuple[float, str, str]) -> bytes:
    cdr = _Cdr().u32(len(transforms))
    for stamp_s, parent, child in transforms:
        sec = int(stamp_s)
        cdr.stamp(sec, round((stamp_s - sec) * 1e9)).string(parent).string(child)
        cdr.doubles(0, 0, 0, 0, 0, 0, 1)
    return bytes(cdr.data)


def _write_bag(bag_dir: Path, topics: dict[str, str], messages: list[tuple[str, int, bytes]]):
    bag_dir.mkdir()
    db = sqlite3.connect(bag_dir / "bag_0.db3")
    db.execute("CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)")
    db.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, "
        "data BLOB)"
    )
    ids = {}
    for i, (name, topic_type) in enumerate(topics.items(), 1):
        db.execute("INSERT INTO topics VALUES (?, ?, ?)", (i, name, topic_type))
        ids[name] = i
    for name, received_ns, data in messages:
        db.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (ids[name], received_ns, data),
        )
    db.commit()
    db.close()


def _add_to_bag(bag_dir: Path, topic: str, received_ns: int, data: bytes) -> None:
    db = sqlite3.connect(bag_dir / "bag_0.db3")
    (topic_id,) = db.execute("SELECT id FROM topics WHERE name = ?", (topic,)).fetchone()
    db.execute(
        "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
        (topic_id, received_ns, data),
    )
    db.commit()
    db.close()


class TestReadStackTopicBag:
    def test_each_topic_is_decoded_from_its_cdr_bytes(self, tmp_path: Path) -> None:
        _write_bag(
            tmp_path / "bag",
            {
                "/odom": "nav_msgs/msg/Odometry",
                "/scan": "sensor_msgs/msg/LaserScan",
                "/cmd_vel": "geometry_msgs/msg/Twist",
                "/tf": "tf2_msgs/msg/TFMessage",
            },
            [
                ("/odom", 10, bytes(_stamped(61, 500_000_000, "odom").data)),
                ("/scan", 11, bytes(_stamped(61, 250_000_000, "base_scan").data)),
                ("/cmd_vel", 12, bytes(_Cdr().doubles(0.4, 0.1, 0.0, 0.0, 0.0, -0.3).data)),
                ("/tf", 13, _tf((61, "odom", "base_footprint"), (62, "map", "odom"))),
                ("/tf", 14, _tf((61, "base_link", "wheel_left_link"))),
            ],
        )

        record = read_stack_topic_bag(tmp_path / "bag", _FRAMES)

        assert record.odom == [(10, 61.5)]
        assert record.scan == [(11, 61.25)]
        assert record.cmd_vel == [(12, 0.4, 0.1, -0.3)]
        assert record.map_odom == [(13, 62.0)]
        assert record.other_tf_s == [61.0]

    def test_a_stamped_command_and_other_frame_names_are_read(self, tmp_path: Path) -> None:
        stamped = _stamped(61, 0, "base_link").doubles(0.2, 0.0, 0.0, 0.0, 0.0, 0.5)
        _write_bag(
            tmp_path / "bag",
            {"/cmd_vel": "geometry_msgs/msg/TwistStamped", "/tf": "tf2_msgs/msg/TFMessage"},
            [("/cmd_vel", 5, bytes(stamped.data)), ("/tf", 6, _tf((63, "world", "wheel_odom")))],
        )
        frames = _FRAMES.model_copy(update={"global_frame": "world", "odom_frame": "wheel_odom"})

        record = read_stack_topic_bag(tmp_path / "bag", frames)

        assert record.cmd_vel == [(5, 0.2, 0.0, 0.5)]
        assert record.map_odom == [(6, 63.0)]

    def test_a_scan_topic_of_another_type_is_not_read(self, tmp_path: Path) -> None:
        _write_bag(
            tmp_path / "bag",
            {"/odom": "nav_msgs/msg/Odometry", "/scan": "sensor_msgs/msg/PointCloud2"},
            [
                ("/odom", 10, bytes(_stamped(61, 500_000_000, "odom").data)),
                ("/scan", 11, bytes(_stamped(61, 250_000_000, "base_scan").data)),
            ],
        )

        record = read_stack_topic_bag(tmp_path / "bag", _FRAMES)

        assert record.scan == []
        assert record.odom == [(10, 61.5)]

    def test_a_folder_with_no_bag_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(StackTopicError, match="contains no .db3 file"):
            read_stack_topic_bag(tmp_path, _FRAMES)


class TestLiveBagReader:
    """The read of a bag its recorder is still writing."""

    _TOPICS = {"/odom": "nav_msgs/msg/Odometry", "/tf": "tf2_msgs/msg/TFMessage"}
    _ODOM = bytes(_stamped(61, 0, "odom").data)
    _NO_ODOM = "no /odom message"
    _LATE_ODOM = "no /odom message stamped at or before the newest /clock sample"
    _NO_TRANSFORM = "no map to odom transform on /tf"

    def test_a_folder_with_no_bag_holds_neither(self, tmp_path: Path) -> None:
        reader = LiveBagReader(tmp_path / "bag", _FRAMES)
        assert reader.missing(61.0) == [self._NO_ODOM, self._NO_TRANSFORM]

    def test_each_is_named_until_the_bag_holds_it(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        _write_bag(bag, self._TOPICS, [("/tf", 1, _tf((61.0, "odom", "base_footprint")))])
        reader = LiveBagReader(bag, _FRAMES)
        assert reader.missing(61.0) == [self._NO_ODOM, self._NO_TRANSFORM]

        _add_to_bag(bag, "/odom", 2, self._ODOM)
        assert reader.missing(61.0) == [self._NO_TRANSFORM]

        _add_to_bag(bag, "/tf", 3, _tf((61.0, "odom", "base_footprint"), (61.9, "map", "odom")))
        assert reader.missing(61.0) == []

    def test_the_transform_can_come_before_the_odometry(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        _write_bag(bag, self._TOPICS, [("/tf", 1, _tf((61.9, "map", "odom")))])
        reader = LiveBagReader(bag, _FRAMES)
        assert reader.missing(61.0) == [self._NO_ODOM]

        _add_to_bag(bag, "/odom", 2, self._ODOM)
        assert reader.missing(61.0) == []

    def test_the_first_odometry_message_is_named_until_the_clock_reaches_its_stamp(
        self, tmp_path: Path
    ) -> None:
        bag = tmp_path / "bag"
        messages = [("/odom", 1, self._ODOM), ("/tf", 2, _tf((61.9, "map", "odom")))]
        _write_bag(bag, self._TOPICS, messages)
        reader = LiveBagReader(bag, _FRAMES)
        assert reader.missing(60.9) == [self._LATE_ODOM]
        assert reader.missing(61.0) == []

    def test_the_first_odometry_message_is_the_first_one_received(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        messages = [
            ("/odom", 5, bytes(_stamped(61, 100_000_000, "odom").data)),
            ("/odom", 2, self._ODOM),
            ("/tf", 6, _tf((61.9, "map", "odom"))),
        ]
        _write_bag(bag, self._TOPICS, messages)
        assert LiveBagReader(bag, _FRAMES).missing(61.0) == []

    def test_with_no_clock_sample_any_odometry_message_counts(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        messages = [("/odom", 1, self._ODOM), ("/tf", 2, _tf((61.9, "map", "odom")))]
        _write_bag(bag, self._TOPICS, messages)
        assert LiveBagReader(bag, _FRAMES).missing(None) == []

    def test_the_transform_is_read_with_the_launched_frame_names(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        messages = [("/odom", 1, self._ODOM), ("/tf", 2, _tf((61.9, "map", "odom")))]
        _write_bag(bag, self._TOPICS, messages)
        frames = _FRAMES.model_copy(update={"global_frame": "site"})
        assert LiveBagReader(bag, frames).missing(61.0) == [self._NO_TRANSFORM]

    def test_the_read_takes_no_lock(self, tmp_path: Path) -> None:
        """A reader that asked for a lock would wait on the writer's and read nothing."""
        bag = tmp_path / "bag"
        messages = [("/odom", 1, self._ODOM), ("/tf", 2, _tf((61.9, "map", "odom")))]
        _write_bag(bag, self._TOPICS, messages)
        writer = sqlite3.connect(bag / "bag_0.db3", isolation_level=None)
        writer.execute("BEGIN EXCLUSIVE")
        try:
            assert LiveBagReader(bag, _FRAMES).missing(61.0) == []
        finally:
            writer.execute("ROLLBACK")
            writer.close()

    def test_a_file_that_cannot_be_read_holds_neither(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        bag.mkdir()
        (bag / "bag_0.db3").write_bytes(b"a page the recorder is writing")
        reader = LiveBagReader(bag, _FRAMES)
        assert reader.missing(61.0) == [self._NO_ODOM, self._NO_TRANSFORM]

    def test_a_message_that_cannot_be_decoded_is_passed_over(self, tmp_path: Path) -> None:
        bag = tmp_path / "bag"
        cut_short = b"\x00\x01\x00\x00" + struct.pack("<I", 3)
        messages = [
            ("/odom", 1, self._ODOM),
            ("/tf", 2, cut_short),
            ("/tf", 3, _tf((61.9, "map", "odom"))),
        ]
        _write_bag(bag, self._TOPICS, messages)
        reader = LiveBagReader(bag, _FRAMES)
        assert reader.missing(61.0) == [self._NO_TRANSFORM]
        assert reader.missing(61.0) == []


class TestReadStackFrames:
    def test_the_launched_amcl_keys_override_its_defaults(self, tmp_path: Path) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text(
            "amcl:\n  ros__parameters:\n    transform_tolerance: 0.5\n    tf_broadcast: false\n",
            encoding="utf-8",
        )
        assert read_stack_frames(params) == StackFrames(
            global_frame="map", odom_frame="odom", transform_tolerance_s=0.5, broadcasts=False
        )


def _ns(sim_s: float) -> int:
    return int((940.0 + sim_s) * 1e9)


def _record(**fields) -> StackTopicRecord:
    """Odometry every 0.03 s and scans every 0.1 s from sim 60 to 70, plus *fields*."""
    sims = [60.0 + i / 100 for i in range(1001)]
    base = {
        "frames": _FRAMES,
        "odom": [(_ns(t), t) for t in sims[::3]],
        "scan": [(_ns(t), t) for t in sims[::10]],
        "cmd_vel": [],
        "map_odom": [],
        "other_tf_s": sims[::2],
    }
    return StackTopicRecord(**{**base, **fields})


class TestCommandSilence:
    @pytest.mark.parametrize(
        ("gap_s", "fires"),
        [(0.45, False), (0.5, True), (0.9, True)],
    )
    def test_the_threshold_is_half_a_second_of_sim_time(self, gap_s: float, fires: bool) -> None:
        cmd = [(_ns(61.0), 0.3, 0.0, 0.0), (_ns(61.0 + gap_s), 0.3, 0.0, 0.0)]
        read = read_stack_silences(_record(cmd_vel=cmd), 60.0, 70.0)
        assert (read.cmd_vel is not None) is fires
        assert read.cmd_vel_largest_s == pytest.approx(gap_s)

    def test_a_turn_in_place_is_a_non_zero_command(self) -> None:
        cmd = [(_ns(61.0), 0.0, 0.0, 0.6), (_ns(62.0), 0.0, 0.0, 0.6)]
        silence = read_stack_silences(_record(cmd_vel=cmd), 60.0, 70.0).cmd_vel
        assert silence is not None
        assert silence.describe().startswith(
            f"{CMD_VEL_SILENT_STATUS}: /cmd_vel carried no message for 1.00 s of sim time after a "
            "non-zero command (+0.00 m/s, +0.60 rad/s), from t=61.00 s, 1.0 s after goal dispatch"
        )

    def test_a_gap_with_odometry_silent_too_is_the_readers_own(self) -> None:
        odom = [(_ns(60.0), 60.0), (_ns(61.0), 61.0), (_ns(61.5), 61.5), (_ns(63.0), 63.0)]
        cmd = [(_ns(61.0), 0.3, 0.0, 0.0), (_ns(63.0), 0.3, 0.0, 0.0)]
        assert read_stack_silences(_record(odom=odom, cmd_vel=cmd), 60.0, 70.0).cmd_vel is None

    def test_a_gap_ended_before_dispatch_or_begun_after_the_end_does_not_count(self) -> None:
        early = [(_ns(60.5), 0.3, 0.0, 0.0), (_ns(61.5), 0.3, 0.0, 0.0)]
        late = [(_ns(68.5), 0.3, 0.0, 0.0), (_ns(69.5), 0.3, 0.0, 0.0)]
        assert read_stack_silences(_record(cmd_vel=early), 62.0, 70.0).cmd_vel is None
        assert read_stack_silences(_record(cmd_vel=late), 60.0, 68.0).cmd_vel is None

    def test_fewer_than_two_odometry_messages_reads_nothing(self) -> None:
        read = read_stack_silences(_record(odom=[(_ns(60.0), 60.0)]), 60.0, 70.0)
        assert read.unread == "the recorder kept fewer than 2 /odom messages"


def _map_odom(gap: tuple[float, float]) -> list[tuple[int, float]]:
    """AMCL's transform every 0.2 s of scans, stamped one tolerance ahead, none inside *gap*."""
    sims = [60.0 + i / 5 for i in range(51)]
    return [(_ns(t), t + 1.0) for t in sims if not gap[0] < t < gap[1]]


def _stalled_map_odom(stall: tuple[float, float], answered_until: float) -> list[tuple[int, float]]:
    """AMCL's transforms around a stall that ends with the stall's first scans still queued.

    No transform arrives inside *stall*. At its end the ones computed from the scans up to
    *answered_until* arrive at once, and none is ever stamped from the scans after those.
    """
    sims = [60.0 + i / 5 for i in range(51)]
    on_time = [(_ns(t), t + 1.0) for t in sims if not stall[0] < t < stall[1]]
    late = [(_ns(stall[1]) - 1, t + 1.0) for t in sims if stall[0] < t <= answered_until]
    return sorted(on_time + late)


class TestMapOdomSilence:
    def test_a_silence_with_scans_and_other_transforms_arriving_fires(self) -> None:
        read = read_stack_silences(_record(map_odom=_map_odom((61.0, 63.0))), 60.0, 70.0)
        silence = read.map_odom
        assert silence is not None
        assert (silence.start_s, silence.end_s) == pytest.approx((61.0, 63.0))
        assert silence.unstamped_from_s == silence.start_s
        assert silence.scans == 19
        assert silence.describe().startswith(
            f"{MAP_ODOM_SILENT_STATUS}: the map to odom transform was not stamped for 2.00 s of "
            "sim time from t=61.00 s (+1.0 s from goal dispatch), while 19 scans were stamped in "
            "that time and the other /tf messages stamped in that time were at 99% of their rate in the "
            "run's busiest second. The localizer published no new position in that time,"
        )

    def test_a_gap_under_the_threshold_is_none(self) -> None:
        read = read_stack_silences(_record(map_odom=_map_odom((61.0, 62.4))), 60.0, 70.0)
        assert read.map_odom is None
        assert read.map_odom_largest_s == pytest.approx(1.4)

    def test_fewer_than_five_scans_is_none(self) -> None:
        scans = [(_ns(t), t) for t in (60.0, 61.5, 62.0, 62.5, 63.5)]
        record = _record(map_odom=_map_odom((61.0, 63.0)), scan=scans)
        assert read_stack_silences(record, 60.0, 70.0).map_odom is None

    def test_scans_count_by_their_stamps_when_they_arrive_late(self) -> None:
        scans = [(_ns(max(t, 63.0)), t) for t in (60.0 + i / 10 for i in range(101))]
        record = _record(map_odom=_map_odom((61.0, 63.0)), scan=scans)
        silence = read_stack_silences(record, 60.0, 70.0).map_odom
        assert silence is not None
        assert silence.scans == 19

    def test_a_stall_starts_at_the_newest_transform_held_before_its_queued_scans(self) -> None:
        record = _record(map_odom=_stalled_map_odom((61.0, 64.0), answered_until=62.0))
        silence = read_stack_silences(record, 60.0, 70.0).map_odom
        assert silence is not None
        assert (silence.start_s, silence.unstamped_from_s, silence.end_s) == pytest.approx(
            (61.0, 62.0, 64.0)
        )
        assert silence.scans == 29
        assert silence.describe() == (
            f"{MAP_ODOM_SILENT_STATUS}: the map to odom transform was late or not stamped for "
            "3.00 s of sim time from t=61.00 s (+1.0 s from goal dispatch), while 29 scans were "
            "stamped in that time and the other /tf messages stamped in that time were at 99% of their "
            "rate in the run's busiest second. The transforms of the first 1.00 s reached the "
            "recorder after a scan stamped later, and none is stamped for the other 2.00 s. The "
            "localizer's positions for that time came late or not at all, so a gate that failed "
            "after it is not the robot's verdict. The gates judge the run up to the silence, and "
            "the navigation has no goal verdict."
        )
        assert silence.describe_pass() == (
            "The map to odom transform was late or not stamped for 3.00 s of sim time from "
            "t=61.00 s (+1.0 s from goal dispatch), while 29 scans were stamped in that time and "
            "the other /tf messages stamped in that time were at 99% of their rate in the run's busiest "
            "second. The transforms of the first 1.00 s reached the recorder after a scan stamped "
            "later, and none is stamped for the other 2.00 s. The gates use ground-truth positions "
            "from the simulator, so the run still passes."
        )

    def test_a_stall_counts_when_the_time_with_no_stamp_is_under_the_threshold(self) -> None:
        record = _record(map_odom=_stalled_map_odom((61.0, 63.0), answered_until=62.2))
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.map_odom is not None
        assert (read.map_odom.start_s, read.map_odom.unstamped_from_s) == pytest.approx(
            (61.0, 62.2)
        )
        assert read.map_odom_largest_s == pytest.approx(2.0)

    def test_a_gap_with_fewer_than_five_scans_keeps_its_own_start(self) -> None:
        record = _record(map_odom=_stalled_map_odom((61.0, 63.0), answered_until=62.6))
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.map_odom is None
        assert read.map_odom_largest_s == pytest.approx(0.4)

    def test_transforms_that_all_arrive_late_are_no_silence(self) -> None:
        late = [(_ns(t + 2.0), t + 1.0) for t in (60.0 + i / 5 for i in range(51))]
        read = read_stack_silences(_record(map_odom=late), 60.0, 70.0)
        assert read.map_odom is None
        assert read.map_odom_largest_s == pytest.approx(0.2)

    def test_a_gap_whose_other_transforms_fell_under_half_their_peak_is_none(self) -> None:
        sims = [60.0 + i / 50 for i in range(501)]
        other = [t for i, t in enumerate(sims) if not 61.0 < t < 63.0 or i % 3 == 0]
        record = _record(map_odom=_map_odom((61.0, 63.0)), other_tf_s=other)
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.map_odom is None
        assert read.map_odom_largest_other_tf_of_peak == pytest.approx(1 / 3, abs=0.05)

    def test_other_transforms_received_in_one_late_burst_do_not_hide_a_silence(
        self, tmp_path: Path
    ) -> None:
        """The recorder takes two seconds of ``/odom``, ``/scan`` and ``/tf`` at once, after the silence."""

        def received(sim_s: float) -> int:
            return _ns(66.0) if 64.0 < sim_s < 66.0 else _ns(sim_s)

        sims = [60.0 + i / 100 for i in range(1001)]
        messages = [
            ("/odom", received(t), bytes(_stamped(int(t), round(t % 1 * 1e9), "odom").data))
            for t in sims[::3]
        ]
        messages += [
            ("/scan", received(t), bytes(_stamped(int(t), round(t % 1 * 1e9), "base_scan").data))
            for t in sims[::10]
        ]
        messages += [("/tf", received(t), _tf((t, "odom", "base_footprint"))) for t in sims[::2]]
        messages += [
            ("/tf", received(t), _tf((t + 1.0, "map", "odom")))
            for t in sims[::20]
            if not 61.0 < t < 63.0
        ]
        _write_bag(
            tmp_path / "bag",
            {
                "/odom": "nav_msgs/msg/Odometry",
                "/scan": "sensor_msgs/msg/LaserScan",
                "/tf": "tf2_msgs/msg/TFMessage",
            },
            sorted(messages, key=lambda message: message[1]),
        )

        read = read_stack_silences(read_stack_topic_bag(tmp_path / "bag", _FRAMES), 60.0, 70.0)

        assert read.map_odom is not None
        assert (read.map_odom.start_s, read.map_odom.end_s) == pytest.approx((61.0, 63.0))
        assert read.map_odom.other_tf_of_peak == pytest.approx(1.0, abs=0.05)

    def test_transforms_stamped_off_the_sim_clock_do_not_set_the_busiest_second(self) -> None:
        wall_stamped = [1_795_000_000.0 + i / 500 for i in range(400)]
        record = _record(
            map_odom=_map_odom((61.0, 63.0)),
            other_tf_s=[60.0 + i / 50 for i in range(501)] + wall_stamped,
        )
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.map_odom is not None
        assert read.map_odom.other_tf_of_peak == pytest.approx(1.0, abs=0.05)

    def test_a_gap_that_starts_before_dispatch_counts(self) -> None:
        read = read_stack_silences(_record(map_odom=_map_odom((61.0, 63.0))), 62.0, 70.0)
        assert read.map_odom is not None

    def test_a_stack_that_publishes_no_transform_is_not_read(self) -> None:
        frames = _FRAMES.model_copy(update={"broadcasts": False})
        record = _record(map_odom=_map_odom((61.0, 63.0)), frames=frames)
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.map_odom is None
        assert read.map_odom_largest_s is None


class TestMapOdomAge:
    _ODOM = [(_ns(t), t) for t in (61.0, 61.5, 62.0, 62.5, 63.0)]
    _CMD = [(_ns(61.1), 0.2, 0.0, 0.0)]

    def test_the_age_peaks_as_a_transform_arrives(self) -> None:
        map_odom = [(_ns(60.9), 61.8), (_ns(62.1), 62.4)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.6)
        assert read.map_odom_largest_age_s == pytest.approx(1.3)
        assert read.transform_tolerance_s == 1.0

    def test_a_late_older_transform_does_not_take_the_age_back(self) -> None:
        map_odom = [(_ns(60.9), 61.8), (_ns(61.2), 61.0)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 61.6)
        assert read.map_odom_largest_age_s == pytest.approx(0.8)

    def test_only_the_time_from_the_first_command_after_dispatch_to_the_end_counts(self) -> None:
        odom = [(_ns(t), t) for t in (60.0, 60.5, 61.0, 61.5, 62.0)]
        map_odom = [(_ns(59.9), 59.5), (_ns(60.6), 61.5)]
        cmd = [(_ns(60.1), 0.2, 0.0, 0.0), (_ns(60.7), 0.2, 0.0, 0.0)]
        record = _record(odom=odom, map_odom=map_odom, cmd_vel=cmd)
        read = read_stack_silences(record, 60.2, 61.7)
        assert read.map_odom_largest_age_s == pytest.approx(1.2)

    def test_the_age_is_read_where_the_recorder_kept_no_odometry(self) -> None:
        odom = [(_ns(t), t) for t in (61.0, 61.5, 63.0)]
        map_odom = [(_ns(60.9), 61.5), (_ns(61.2), 61.9), (_ns(62.8), 63.7)]
        record = _record(odom=odom, map_odom=map_odom, cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.9)
        assert read.map_odom_largest_age_s == pytest.approx(1.9)
        assert not map_odom_under_tolerance(read)

    def test_a_transform_received_after_the_last_odometry_does_not_count_before_the_end(
        self,
    ) -> None:
        odom = [(_ns(t), t) for t in (61.0, 61.5, 62.0)]
        map_odom = [(_ns(60.9), 61.9), (_ns(61.4), 62.3), (_ns(70.0), 70.9)]
        record = _record(odom=odom, map_odom=map_odom, cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.9)
        assert read.map_odom_largest_age_s == pytest.approx(1.6)

    def test_the_age_is_read_at_the_navigations_end(self) -> None:
        odom = [(_ns(t), t) for t in (61.0, 61.5, 63.0)]
        record = _record(odom=odom, map_odom=[(_ns(60.9), 62.0)], cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.6)
        assert read.map_odom_largest_age_s == pytest.approx(1.6)

    def test_no_command_after_dispatch_reads_no_age(self) -> None:
        map_odom = [(_ns(60.9), 61.8)]
        cmd = [(_ns(61.1), 0.2, 0.0, 0.0)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=cmd)
        assert read_stack_silences(record, 61.2, 62.6).map_odom_largest_age_s is None

    def test_no_transform_held_at_the_first_command_reads_no_age(self) -> None:
        record = _record(odom=self._ODOM, map_odom=[(_ns(62.8), 63.8)], cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.9)
        assert read.map_odom_largest_age_s is None
        assert not map_odom_under_tolerance(read)

    def test_no_transform_held_in_the_drive_reads_no_age(self) -> None:
        map_odom = [(_ns(62.8), 63.8)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=self._CMD)
        read = read_stack_silences(record, 61.0, 62.6)
        assert read.map_odom_largest_age_s is None
        assert read.transform_tolerance_s == 1.0

    def test_a_record_that_starts_after_dispatch_reads_no_age(self) -> None:
        """A command from before the first ``/odom`` message takes that message's sim time."""
        map_odom = [(_ns(60.8), 61.7)]
        cmd = [(_ns(60.9), 0.0, 0.0, 0.0), (_ns(61.2), 0.2, 0.0, 0.0)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=cmd)
        read = read_stack_silences(record, 60.95, 62.6)
        assert read.map_odom_largest_age_s is None
        assert not map_odom_under_tolerance(read)

    def test_a_record_that_starts_at_dispatch_reads_the_age(self) -> None:
        map_odom = [(_ns(60.8), 61.7)]
        cmd = [(_ns(60.9), 0.0, 0.0, 0.0), (_ns(61.2), 0.2, 0.0, 0.0)]
        record = _record(odom=self._ODOM, map_odom=map_odom, cmd_vel=cmd)
        read = read_stack_silences(record, 61.0, 62.6)
        assert read.map_odom_largest_age_s == pytest.approx(1.9)

    def test_a_stack_that_publishes_no_transform_reads_no_age(self) -> None:
        frames = _FRAMES.model_copy(update={"broadcasts": False})
        record = _record(
            odom=self._ODOM, map_odom=[(_ns(60.9), 61.8)], cmd_vel=self._CMD, frames=frames
        )
        read = read_stack_silences(record, 61.0, 70.0)
        assert (read.map_odom_largest_age_s, read.transform_tolerance_s) == (None, None)

    @pytest.mark.parametrize(
        ("read", "under"),
        [
            (StackSilenceRead(map_odom_largest_age_s=0.99, transform_tolerance_s=1.0), True),
            (StackSilenceRead(map_odom_largest_age_s=1.0, transform_tolerance_s=1.0), False),
            (
                StackSilenceRead(
                    map_odom_largest_age_s=0.3,
                    transform_tolerance_s=1.0,
                    unread="the recorder exited",
                ),
                False,
            ),
            (StackSilenceRead(transform_tolerance_s=1.0), False),
            (StackSilenceRead(map_odom_largest_age_s=0.3), False),
            (None, False),
        ],
    )
    def test_under_the_tolerance_needs_a_read_age_below_it(
        self, read: StackSilenceRead | None, under: bool
    ) -> None:
        assert map_odom_under_tolerance(read) is under

    def test_the_text_names_the_age_and_the_tolerance(self) -> None:
        read = StackSilenceRead(map_odom_largest_age_s=3.413, transform_tolerance_s=1.0)
        assert map_odom_age_text(read) == (
            "In the drive the localizer's map to odom transform was up to 3.41 s old, and AMCL's "
            "transform_tolerance is 1 s."
        )

    def test_the_text_says_when_no_age_was_read_and_what_was_not_read(self) -> None:
        unread = StackSilenceRead(unread="the recorder kept fewer than 2 /odom messages")
        assert map_odom_age_text(None) == (
            "No age of the localizer's map to odom transform was read in the drive."
        )
        assert map_odom_age_text(unread) == (
            "No age of the localizer's map to odom transform was read in the drive. The recorder "
            "kept fewer than 2 /odom messages."
        )


class TestUnread:
    _CMD = [(_ns(61.0), 0.3, 0.0, 0.0), (_ns(61.1), 0.3, 0.0, 0.0)]

    def test_a_record_with_both_topics_over_the_drive_reads_both_checks(self) -> None:
        record = _record(cmd_vel=self._CMD, map_odom=_map_odom((0.0, 0.0)))
        assert read_stack_silences(record, 60.0, 70.0).unread is None

    def test_no_command_over_the_drive_names_cmd_vel(self) -> None:
        before_dispatch = [(_ns(60.2), 0.0, 0.0, 0.0), (_ns(60.4), 0.0, 0.0, 0.0)]
        record = _record(cmd_vel=before_dispatch, map_odom=_map_odom((0.0, 0.0)))
        read = read_stack_silences(record, 61.0, 70.0)
        assert read.unread == (
            "the recorder kept no /cmd_vel message between goal dispatch and the navigation's end"
        )
        assert read.cmd_vel is None

    def test_no_transform_over_the_drive_names_tf(self) -> None:
        read = read_stack_silences(_record(cmd_vel=self._CMD), 60.0, 70.0)
        assert read.unread == (
            "the recorder kept no map to odom transform on /tf between goal dispatch and the "
            "navigation's end"
        )

    def test_neither_topic_names_both(self) -> None:
        assert read_stack_silences(_record(), 60.0, 70.0).unread == (
            "the recorder kept no /cmd_vel message and no map to odom transform on /tf between "
            "goal dispatch and the navigation's end"
        )

    def test_a_stack_that_publishes_no_transform_is_not_named_for_tf(self) -> None:
        frames = _FRAMES.model_copy(update={"broadcasts": False})
        read = read_stack_silences(
            _record(cmd_vel=self._CMD, frames=frames, other_tf_s=[]), 60.0, 70.0
        )
        assert read.unread is None

    def test_no_other_transform_over_the_drive_names_the_guard_input(self) -> None:
        record = _record(cmd_vel=self._CMD, map_odom=_map_odom((61.0, 63.0)), other_tf_s=[])
        read = read_stack_silences(record, 60.0, 70.0)
        assert read.unread == (
            "the recorder kept no other /tf message on the sim clock between goal dispatch and the "
            "navigation's end"
        )
        assert read.map_odom is None

    def test_other_transforms_off_the_sim_clock_name_the_guard_input(self) -> None:
        wall_stamped = [1.7e9 + i / 50 for i in range(500)]
        record = _record(cmd_vel=self._CMD, map_odom=_map_odom((0.0, 0.0)), other_tf_s=wall_stamped)
        assert read_stack_silences(record, 60.0, 70.0).unread == (
            "the recorder kept no other /tf message on the sim clock between goal dispatch and the "
            "navigation's end"
        )

    def test_a_record_with_no_tf_names_the_transform_once(self) -> None:
        assert read_stack_silences(_record(other_tf_s=[]), 60.0, 70.0).unread == (
            "the recorder kept no /cmd_vel message and no map to odom transform on /tf between "
            "goal dispatch and the navigation's end"
        )
