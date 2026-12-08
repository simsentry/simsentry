# SPDX-License-Identifier: MIT
"""Tests for simsentry.eval.contact_bag.

The encoder below writes ``gazebo_msgs/msg/ContactsState`` in the layout the
ROS 2 middleware sends. It reproduces four messages that ``ros2 bag record``
stored on ROS 2 Humble byte for byte (their SHA-256 digests are pinned), so the
reader is tested against the real layout, not against its own reading of it.
"""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from simsentry.eval.contact_bag import (
    CONTACTS_MESSAGE_TYPE,
    ContactBagError,
    ContactMessage,
    decode_contacts_state,
    read_contact_bag,
)
from simsentry.eval.metrics import CONTACTS_LOG_NAME, _ContactBagRecorder

_WHEEL = "turtlebot3_waffle::wheel_left_link::wheel_left_link_collision"
_FLOOR = "ground_plane::link::collision"
_BODY = "turtlebot3_waffle::base_link::base_link_fixed_joint_lump__base_collision_collision"
_RACK = "rack_3::link::collision"

# One state: (info, collision1_name, collision2_name, contact points).
_State = tuple[str, str, str, int]


class _CdrWriter:
    """Write little-endian CDR, padding each field to its size from the header's end."""

    def __init__(self, padding: bytes = b"\x00") -> None:
        self._data = bytearray(b"\x00\x01\x00\x00")
        self._padding = padding

    def _align(self, size: int) -> None:
        self._data += self._padding * ((4 - len(self._data)) % size)

    def int32(self, value: int) -> None:
        self._align(4)
        self._data += struct.pack("<i", value)

    def uint32(self, value: int) -> None:
        self._align(4)
        self._data += struct.pack("<I", value)

    def float64s(self, *values: float) -> None:
        self._align(8)
        self._data += struct.pack(f"<{len(values)}d", *values)

    def string(self, text: str) -> None:
        encoded = text.encode("utf-8") + b"\x00"
        self.uint32(len(encoded))
        self._data += encoded

    def result(self) -> bytes:
        return bytes(self._data)


def _encode(
    sec: int, nanosec: int, frame: str, states: list[_State], padding: bytes = b"\x00"
) -> bytes:
    """Encode a ``ContactsState`` with the field values the pinned messages were built from."""
    writer = _CdrWriter(padding)
    writer.int32(sec)
    writer.uint32(nanosec)
    writer.string(frame)
    writer.uint32(len(states))
    for info, first, second, points in states:
        writer.string(info)
        writer.string(first)
        writer.string(second)
        writer.uint32(points)
        for i in range(points):
            writer.float64s(i, 2, 3, 0.1, 0.2, i)
        writer.float64s(9, 8, 7, 6, 5, 4)
        writer.uint32(points)
        for i in range(points):
            writer.float64s(1.5, i, 0.1)
        writer.uint32(points)
        for _ in range(points):
            writer.float64s(0, 0, 1)
        writer.uint32(points)
        for i in range(points):
            writer.float64s(0.001 * (i + 1))
    return writer.result()


_EMPTY = _encode(12, 340_000_000, "base_link", [])
_ON_FLOOR = _encode(
    12,
    360_000_000,
    "wheel_left_link",
    [(f"Debug:  i:({i}/3)", _WHEEL, _FLOOR, 1 + i % 2) for i in range(3)],
)
_IN_CONTACT = _encode(
    13,
    20_000_000,
    "base_link",
    [("", _BODY, _RACK, 2), ("x", _RACK, _BODY, 0), ("", _BODY, _RACK, 1)],
)


def _info(index: int, count: int, first: str, second: str, time: str) -> str:
    """Return a state's info text as gazebo_ros writes it."""
    return (
        f"Debug:  i: ({index}/{count})     my_geom: [{first}]  other_geom: [{second}]"
        f"        time: [{time}]\n"
    )


_ODD_LENGTHS = _encode(
    -1,
    999_999_999,
    "caster_back_left_link",
    [("ab", "c", _FLOOR, 0), ("", "caster::c", "ground_plane::l::c", 3)],
)

# SHA-256 of the same four messages as `ros2 bag record` stored them on Humble.
_RECORDED_DIGESTS = {
    "empty": "92393b4c36c7ce877ef0088e65fa9e4d1e12ec8cd7cf2c67cb2be6040a456487",
    "on_floor": "5b9ec13dac7fb3bfa9da2cec08dd23f47575423371f07e461757b65c00df04c2",
    "in_contact": "750189b3efc8b2abb7c70f0110ed0e75a061338b1820503ce98910edcde9aacd",
    "odd_lengths": "e46d40ed0b5f2119b6663aa685772ecab959c4711a48efcb5bc8e7ada4586fd5",
}

# The storage schema `ros2 bag record -s sqlite3` writes on Humble.
_HUMBLE_SCHEMA = (
    "CREATE TABLE schema(schema_version INTEGER PRIMARY KEY,ros_distro TEXT NOT NULL)",
    "CREATE TABLE metadata(id INTEGER PRIMARY KEY,metadata_version INTEGER NOT NULL,"
    "metadata TEXT NOT NULL)",
    "CREATE TABLE topics(id INTEGER PRIMARY KEY,name TEXT NOT NULL,type TEXT NOT NULL,"
    "serialization_format TEXT NOT NULL,offered_qos_profiles TEXT NOT NULL)",
    "CREATE TABLE messages(id INTEGER PRIMARY KEY,topic_id INTEGER NOT NULL,"
    "timestamp INTEGER NOT NULL, data BLOB NOT NULL)",
    "CREATE INDEX timestamp_idx ON messages (timestamp ASC)",
)


def _write_bag(
    bag_dir: Path,
    rows: list[tuple[int, bytes]],
    message_type: str | None = CONTACTS_MESSAGE_TYPE,
) -> Path:
    """Write a one-topic bag of *rows*, each ``(receive timestamp ns, message bytes)``.

    A *message_type* of ``None`` writes no topic, the bag the recorder leaves
    when it never saw a publisher.
    """
    bag_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(bag_dir / f"{bag_dir.name}_0.db3")
    for statement in _HUMBLE_SCHEMA:
        connection.execute(statement)
    if message_type is not None:
        connection.execute(
            "INSERT INTO topics VALUES (1, '/simsentry/contacts', ?, 'cdr', '')", (message_type,)
        )
    connection.executemany(
        "INSERT INTO messages (topic_id, timestamp, data) VALUES (1, ?, ?)", rows
    )
    connection.commit()
    connection.close()
    return bag_dir


class TestEncoderMatchesTheRecorder:
    """The test encoder is the layout ROS 2 sends, so the decoder tests below are real."""

    @pytest.mark.parametrize(
        ("name", "data"),
        [
            ("empty", _EMPTY),
            ("on_floor", _ON_FLOOR),
            ("in_contact", _IN_CONTACT),
            ("odd_lengths", _ODD_LENGTHS),
        ],
    )
    def test_encoded_message_equals_the_recorded_one(self, name: str, data: bytes) -> None:
        assert hashlib.sha256(data).hexdigest() == _RECORDED_DIGESTS[name]


class TestDecodeContactsState:
    """One message's bytes reduce to its stamp, bumper and collision pairs."""

    def test_a_bumper_touching_nothing_has_no_pairs(self) -> None:
        assert decode_contacts_state(_EMPTY) == ContactMessage(12, 340_000_000, "base_link", ())

    def test_one_line_per_distinct_pair(self) -> None:
        """A resting wheel reports one state per physics step, all naming the same pair."""
        message = decode_contacts_state(_ON_FLOOR)
        assert message.frame == "wheel_left_link"
        assert message.pairs == ((_WHEEL, _FLOOR),)

    def test_pairs_keep_their_order_and_their_sides(self) -> None:
        message = decode_contacts_state(_IN_CONTACT)
        assert message.pairs == ((_BODY, _RACK), (_RACK, _BODY))
        assert message.stamp_s == pytest.approx(13.02)

    def test_each_pair_keeps_the_physics_steps_its_states_name(self) -> None:
        """gazebo_ros prints the nanoseconds unpadded, so ``3.1000000`` is 3.001 s."""
        times = ["3.0", "3.1000000", "3.2000000", "3.2000000"]
        states: list[_State] = [
            (_info(i + 1, 4, _WHEEL, _FLOOR, time), _WHEEL, _FLOOR, 1)
            for i, time in enumerate(times)
        ]
        states.append((_info(1, 1, _WHEEL, _RACK, "3.2000000"), _WHEEL, _RACK, 1))
        message = decode_contacts_state(_encode(3, 2_000_000, "wheel_left_link", states))
        assert message.pairs == ((_WHEEL, _FLOOR), (_WHEEL, _RACK))
        assert message.pair_times == ((3.0, 3.001, 3.002), (3.002,))

    def test_a_state_whose_info_names_no_time_adds_no_step(self) -> None:
        assert decode_contacts_state(_ON_FLOOR).pair_times == ((),)

    def test_a_negative_stamp_and_odd_lengths_decode(self) -> None:
        message = decode_contacts_state(_ODD_LENGTHS)
        assert (message.sec, message.nanosec) == (-1, 999_999_999)
        assert message.pairs == (("c", _FLOOR), ("caster::c", "ground_plane::l::c"))

    def test_padding_bytes_are_not_read(self) -> None:
        """The middleware does not always zero the padding between fields."""
        states: list[_State] = [("", "caster::c", "ground_plane::l::c", 3), ("ab", "c", _FLOOR, 0)]
        zeroed = _encode(5, 7, "caster_back_left_link", states)
        filled = _encode(5, 7, "caster_back_left_link", states, padding=b"\xaa")
        assert zeroed != filled
        assert decode_contacts_state(filled) == decode_contacts_state(zeroed)

    def test_bytes_after_the_last_field_are_allowed(self) -> None:
        assert decode_contacts_state(_EMPTY + b"\x00" * 8) == decode_contacts_state(_EMPTY)

    def test_a_message_cut_short_is_an_error(self) -> None:
        with pytest.raises(ContactBagError, match="ends before its fields do"):
            decode_contacts_state(_IN_CONTACT[:-9])

    def test_a_message_cut_inside_a_string_is_an_error(self) -> None:
        with pytest.raises(ContactBagError, match="ends before its fields do"):
            decode_contacts_state(_ON_FLOOR[:40])

    def test_big_endian_cdr_is_an_error(self) -> None:
        with pytest.raises(ContactBagError, match="not little-endian CDR"):
            decode_contacts_state(b"\x00\x00\x00\x00" + _EMPTY[4:])


class TestReadContactBag:
    """A bag written by ``ros2 bag record`` yields every message in the order received."""

    def test_messages_come_in_the_order_they_were_received(self, tmp_path: Path) -> None:
        bag = _write_bag(
            tmp_path / "contacts_bag",
            [(300, _IN_CONTACT), (100, _EMPTY), (200, _ON_FLOOR)],
        )
        frames = [(m.sec, m.frame) for m in read_contact_bag(bag)]
        assert frames == [(12, "base_link"), (12, "wheel_left_link"), (13, "base_link")]

    def test_each_message_carries_the_time_the_recorder_took_it(self, tmp_path: Path) -> None:
        bag = _write_bag(tmp_path / "contacts_bag", [(300, _IN_CONTACT), (100, _EMPTY)])
        assert [m.received_ns for m in read_contact_bag(bag)] == [100, 300]

    def test_a_folder_without_a_storage_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ContactBagError, match="contains no .db3 file"):
            list(read_contact_bag(tmp_path))

    def test_a_bag_with_no_topic_holds_no_message(self, tmp_path: Path) -> None:
        """The recorder adds the topic only once a publisher appears."""
        bag = _write_bag(tmp_path / "bag", [], message_type=None)
        assert list(read_contact_bag(bag)) == []

    def test_a_bag_of_another_message_type_is_an_error(self, tmp_path: Path) -> None:
        bag = _write_bag(tmp_path / "bag", [(1, _EMPTY)], message_type="nav_msgs/msg/Odometry")
        with pytest.raises(
            ContactBagError, match="contains no gazebo_msgs/msg/ContactsState topic"
        ):
            list(read_contact_bag(bag))

    def test_a_file_that_is_not_a_bag_is_an_error(self, tmp_path: Path) -> None:
        (tmp_path / "bag_0.db3").write_bytes(b"not a database" * 100)
        with pytest.raises(ContactBagError, match="bag_0.db3"):
            list(read_contact_bag(tmp_path))

    def test_an_undecodable_message_is_an_error(self, tmp_path: Path) -> None:
        bag = _write_bag(tmp_path / "bag", [(1, _EMPTY), (2, _IN_CONTACT[:20])])
        with pytest.raises(ContactBagError):
            list(read_contact_bag(bag))


class TestRecorderReadsABag:
    """A bag in the recorder's folder becomes the contact log and the gate's summary."""

    def test_a_bag_becomes_the_summary_the_gate_reads(self, tmp_path: Path) -> None:
        rows = []
        for step in range(1000):
            sec, nanosec = 10 + step // 50, step % 50 * 20_000_000
            states: list[_State] = [("", _BODY, _RACK, 1)] if 500 <= step < 505 else []
            rows.append((2 * step, _encode(sec, nanosec, "base_link", states)))
            rows.append(
                (2 * step + 1, _encode(sec, nanosec, "wheel_left_link", [("", _WHEEL, _FLOOR, 2)]))
            )
        recorder = _ContactBagRecorder("/simsentry/contacts", tmp_path)
        proc = MagicMock(pid=4321)
        proc.poll.return_value = None
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=proc),
            patch("simsentry.eval.metrics.interrupt_process_group"),
        ):
            recorder.start()
            _write_bag(tmp_path / "contacts_bag", rows)
            summary = recorder.stop(10.0, 29.98)
        assert recorder.failure is None
        assert summary is not None
        assert summary.collision_stamps == [pytest.approx(20.0)]
        assert sorted(summary.coverage_by_bumper) == ["base_link", "wheel_left_link"]
        assert summary.coverage_by_bumper["wheel_left_link"].samples == 1000
        assert summary.coverage_by_bumper["wheel_left_link"].max_gap_s == pytest.approx(0.02)
        assert (tmp_path / CONTACTS_LOG_NAME).is_file()
        assert not (tmp_path / "contacts_bag").exists()

    def test_a_sensor_that_never_published_is_no_contact_data(self, tmp_path: Path) -> None:
        """The gate names the missing sensor, not the recorder."""
        recorder = _ContactBagRecorder("/simsentry/contacts", tmp_path)
        proc = MagicMock(pid=4321)
        proc.poll.return_value = None
        with (
            patch("simsentry.eval.metrics.popen_session_leader", return_value=proc),
            patch("simsentry.eval.metrics.interrupt_process_group"),
        ):
            recorder.start()
            _write_bag(tmp_path / "contacts_bag", [], message_type=None)
            summary = recorder.stop(10.0, 29.98)
        assert summary is None
        assert recorder.failure is None
        assert not (tmp_path / "contacts_bag").exists()
