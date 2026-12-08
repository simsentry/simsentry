# SPDX-License-Identifier: MIT
"""Read a ``ros2 bag record`` bag of a contacts topic with the standard library.

The bag is rosbag2's ``sqlite3`` storage: one ``messages`` row per message,
its ``data`` the CDR bytes of a ``gazebo_msgs/msg/ContactsState``. Each
message is reduced to what the collision gate reads: its stamp, the bumper
that published it, the collision pairs its states name, the physics steps
those states came from and when the recorder took it.

The bag is read as a plain ``sqlite3`` file, so no ROS 2 Python module is
imported.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from pathlib import Path
from typing import Iterator, NamedTuple

CONTACTS_MESSAGE_TYPE: str = "gazebo_msgs/msg/ContactsState"

# Encapsulation id of plain CDR, little endian, the form every ROS 2 middleware
# writes on a little-endian host.
_CDR_LITTLE_ENDIAN: bytes = b"\x00\x01"

# CDR aligns each field to its own size, counted from the end of the 4-byte
# encapsulation header.
_ALIGNMENT_ORIGIN: int = 4

_STAMP = struct.Struct("<iI")
_UINT32 = struct.Struct("<I")
_WRENCH_BYTES: int = 48
_VECTOR3_BYTES: int = 24
_FLOAT64_BYTES: int = 8

# gazebo_ros prints nsec without zero padding, so the digits after the dot count nanoseconds.
_STEP_TIME = re.compile(rb"time: \[(-?\d+)\.(\d+)\]")


class ContactBagError(Exception):
    """The bag cannot be read as a bag of ``ContactsState`` messages."""


class ContactMessage(NamedTuple):
    """One recorded ``ContactsState`` message, reduced to what the collision gate reads.

    Attributes:
        sec: Header stamp, whole simulator seconds.
        nanosec: Header stamp, nanoseconds past ``sec``.
        frame: The bumper that published it (``header.frame_id``).
        pairs: Each distinct ``(collision1_name, collision2_name)`` its
            states name, in the order they first appear. Empty when the
            bumper touches nothing.
        pair_times: For each entry of ``pairs``, the distinct physics step
            times its states name, in simulator-clock seconds, sorted.
            Empty for a pair whose states name no time.
        received_ns: When the recorder took the message, in nanoseconds on
            the recorder's wall clock. ``None`` for a message that did not
            come from a bag.
    """

    sec: int
    nanosec: int
    frame: str
    pairs: tuple[tuple[str, str], ...]
    pair_times: tuple[tuple[float, ...], ...] = ()
    received_ns: int | None = None

    @property
    def stamp_s(self) -> float:
        return self.sec + self.nanosec / 1e9


def _align(offset: int, size: int) -> int:
    return offset + (_ALIGNMENT_ORIGIN - offset) % size


def _skip_sequence(data: bytes, offset: int, element_bytes: int) -> int:
    offset = _align(offset, 4)
    (count,) = _UINT32.unpack_from(data, offset)
    offset += 4
    if count:
        offset = _align(offset, _FLOAT64_BYTES) + count * element_bytes
    return offset


def decode_contacts_state(data: bytes, received_ns: int | None = None) -> ContactMessage:
    """Decode one CDR-serialized ``gazebo_msgs/msg/ContactsState``.

    Args:
        data: The message bytes as the bag stores them, encapsulation
            header included.
        received_ns: When the recorder took the message, or ``None``.

    Returns:
        The message reduced to its stamp, bumper, collision pairs, their
        physics step times and *received_ns*.

    Raises:
        ContactBagError: The bytes are not little-endian CDR or end before
            the message's fields do.
    """
    if data[:2] != _CDR_LITTLE_ENDIAN:
        raise ContactBagError(f"a message is not little-endian CDR (header {data[:4].hex()})")
    size = len(data)
    pairs: dict[tuple[bytes, bytes], set[float]] = {}
    try:
        sec, nanosec = _STAMP.unpack_from(data, _ALIGNMENT_ORIGIN)
        (length,) = _UINT32.unpack_from(data, 12)
        frame = data[16 : 16 + length - 1]
        offset = _align(16 + length, 4)
        (n_states,) = _UINT32.unpack_from(data, offset)
        offset += 4
        for _ in range(n_states):
            names = []
            # info, collision1_name, collision2_name
            for _field in range(3):
                offset = _align(offset, 4)
                (length,) = _UINT32.unpack_from(data, offset)
                offset += 4
                # The length counts the terminating NUL.
                names.append(data[offset : offset + length - 1])
                offset += length
            times = pairs.setdefault((names[1], names[2]), set())
            step = _STEP_TIME.search(names[0])
            if step is not None:
                times.add(int(step.group(1)) + int(step.group(2)) / 1e9)
            offset = _skip_sequence(data, offset, _WRENCH_BYTES)  # wrenches
            offset = _align(offset, _FLOAT64_BYTES) + _WRENCH_BYTES  # total_wrench
            offset = _skip_sequence(data, offset, _VECTOR3_BYTES)  # contact_positions
            offset = _skip_sequence(data, offset, _VECTOR3_BYTES)  # contact_normals
            offset = _skip_sequence(data, offset, _FLOAT64_BYTES)  # depths
        if offset > size:
            raise struct.error("fields run past the end of the message")
    except struct.error as exc:
        raise ContactBagError(f"a message ends before its fields do ({exc})") from exc
    return ContactMessage(
        sec,
        nanosec,
        frame.decode("utf-8", errors="replace"),
        tuple(
            (first.decode("utf-8", errors="replace"), second.decode("utf-8", errors="replace"))
            for first, second in pairs
        ),
        tuple(tuple(sorted(times)) for times in pairs.values()),
        received_ns,
    )


def read_contact_bag(bag_dir: Path) -> Iterator[ContactMessage]:
    """Yield every ``ContactsState`` message of a bag, in the order the recorder received them.

    Args:
        bag_dir: The folder ``ros2 bag record -o`` wrote.

    Returns:
        An iterator over the decoded messages.

    Raises:
        ContactBagError: The folder holds no ``sqlite3`` storage file, a
            file cannot be read or holds only topics of another type, or a
            message cannot be decoded.
    """
    db_paths = sorted(Path(bag_dir).glob("*.db3"))
    if not db_paths:
        raise ContactBagError(f"{bag_dir} contains no .db3 file")
    for db_path in db_paths:
        yield from _read_db(db_path)


def _read_db(db_path: Path) -> Iterator[ContactMessage]:
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise ContactBagError(f"{db_path.name} cannot be opened ({exc})") from exc
    try:
        topics = connection.execute("SELECT id, type FROM topics").fetchall()
        # The recorder adds a topic once it sees a publisher, so a sensor that
        # never published leaves no topic, not a broken bag.
        if not topics:
            return
        topic_ids = [
            topic_id for topic_id, topic_type in topics if topic_type == CONTACTS_MESSAGE_TYPE
        ]
        if not topic_ids:
            raise ContactBagError(f"{db_path.name} contains no {CONTACTS_MESSAGE_TYPE} topic")
        rows = connection.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id IN "
            f"({', '.join('?' for _ in topic_ids)}) ORDER BY timestamp, id",
            topic_ids,
        )
        for received_ns, data in rows:
            yield decode_contacts_state(bytes(data), received_ns)
    except sqlite3.Error as exc:
        raise ContactBagError(f"{db_path.name} cannot be read ({exc})") from exc
    finally:
        connection.close()
