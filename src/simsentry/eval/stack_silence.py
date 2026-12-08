# SPDX-License-Identifier: MIT
"""Find where the navigation stack fell silent while the simulator kept running.

Two silences are read from one recorder's bag of ``/cmd_vel``, ``/tf``,
``/odom`` and ``/scan``. Each counts only when the bag holds other messages
from that time, so a gap in which the recorder received nothing does not count:

- ``/cmd_vel`` silent after a non-zero command while ``/odom`` kept arriving.
- The ``map`` to ``odom`` transform not stamped while the recorder holds the
  scans and the other ``/tf`` messages stamped in that time.

The bag is read as a plain ``sqlite3`` file, so no ROS 2 Python module is
imported.
"""

from __future__ import annotations

import bisect
import itertools
import math
import sqlite3
import struct
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict


CMD_VEL_SILENT_STATUS: str = "nav2_cmd_vel_silent"
MAP_ODOM_SILENT_STATUS: str = "nav2_map_odom_silent"

CMD_VEL_TOPIC: str = "/cmd_vel"
TF_TOPIC: str = "/tf"
ODOM_TOPIC: str = "/odom"
SCAN_TOPIC: str = "/scan"
STACK_TOPICS: tuple[str, ...] = (CMD_VEL_TOPIC, TF_TOPIC, ODOM_TOPIC, SCAN_TOPIC)

# Sim seconds with no /cmd_vel message after a non-zero command, and the /odom
# messages that must arrive in that time. The longest normal gap on record is
# 0.368 s on Gazebo and 0.122 s on Isaac.
CMD_VEL_SILENCE_S: float = 0.5
CMD_VEL_SILENCE_ODOM_MIN: int = 3
# A command component at or under this is zero.
ZERO_COMMAND: float = 1e-4

# Sim seconds between two map to odom stamps, and the scans that must be stamped
# in that time. Above the transform_tolerance past which Nav2 cannot run and below
# the shortest recorded stop of the stack, 1.98 s.
MAP_ODOM_SILENCE_S: float = 1.5
MAP_ODOM_SILENCE_SCANS_MIN: int = 5
# A recorder that loses /tf loses the other transforms too, so a gap counts only while the
# other /tf messages stamped in it come to this fraction of their rate in the run's busiest
# second of sim time. Stamps, because a late burst of messages raises a rate by receive time.
OTHER_TF_OF_PEAK_MIN: float = 0.5

_ODOMETRY_TYPE = "nav_msgs/msg/Odometry"
_SCAN_TYPE = "sensor_msgs/msg/LaserScan"
_TWIST_TYPE = "geometry_msgs/msg/Twist"
_TWIST_STAMPED_TYPE = "geometry_msgs/msg/TwistStamped"
_TF_TYPE = "tf2_msgs/msg/TFMessage"

# CDR aligns each field to its own size, counted from the end of the 4-byte
# encapsulation header.
_ORIGIN = 4
_STAMP = struct.Struct("<iI")
_UINT32 = struct.Struct("<I")
_TWIST = struct.Struct("<6d")
_TRANSFORM_BYTES = 56


class StackTopicError(Exception):
    """The recorder's bag cannot be read."""


class StackFrames(BaseModel):
    """What the launched AMCL parameters say about the transform it publishes.

    Attributes:
        global_frame: AMCL's ``global_frame_id``.
        odom_frame: AMCL's ``odom_frame_id``.
        transform_tolerance_s: How far ahead of its scan AMCL stamps the transform.
        broadcasts: Whether AMCL publishes the transform (``tf_broadcast``).
    """

    model_config = ConfigDict(extra="forbid")

    global_frame: str
    odom_frame: str
    transform_tolerance_s: float
    broadcasts: bool


class StackTopicRecord(BaseModel):
    """The recorder's bag, reduced to what the two checks read.

    A receive time is when the recorder took the message, in wall-clock
    nanoseconds, and a stamp is in sim seconds. The messages are in the order
    the recorder took them.

    Attributes:
        frames: The AMCL keys the transform is read with.
        odom: Each ``/odom`` message's receive time and stamp in sim seconds.
        scan: Each ``/scan`` message's receive time and stamp in sim seconds.
        cmd_vel: Each ``/cmd_vel`` message's receive time, linear x and y
            and angular z.
        map_odom: Each ``/tf`` message that holds the ``map`` to ``odom``
            transform: its receive time and that transform's stamp.
        other_tf_s: Each other ``/tf`` message's stamp, read from its first
            transform.
    """

    model_config = ConfigDict(extra="forbid")

    frames: StackFrames
    odom: list[tuple[int, float]]
    scan: list[tuple[int, float]]
    cmd_vel: list[tuple[int, float, float, float]]
    map_odom: list[tuple[int, float]]
    other_tf_s: list[float]


def _align(offset: int, size: int) -> int:
    return offset + (_ORIGIN - offset) % size


def _string_end(data: bytes, offset: int) -> tuple[bytes, int]:
    """Return a CDR string at *offset* and the offset after it."""
    offset = _align(offset, 4)
    (length,) = _UINT32.unpack_from(data, offset)
    # The length counts the terminating NUL.
    return data[offset + 4 : offset + 3 + length], offset + 4 + length


def _stamp_s(data: bytes, offset: int) -> float:
    sec, nanosec = _STAMP.unpack_from(data, offset)
    return sec + nanosec / 1e9


def _twist(data: bytes, stamped: bool) -> tuple[float, float, float]:
    offset = _ORIGIN
    if stamped:
        _, offset = _string_end(data, _ORIGIN + 8)
    linear_x, linear_y, _, _, _, angular_z = _TWIST.unpack_from(data, _align(offset, 8))
    return linear_x, linear_y, angular_z


def _transform_stamps(data: bytes, frames: StackFrames) -> tuple[float | None, float | None]:
    """Return the stamps of the message's ``map`` to ``odom`` transform and of its first transform.

    Each is ``None`` when the message holds no such transform.
    """
    (count,) = _UINT32.unpack_from(data, _ORIGIN)
    offset = _ORIGIN + 4
    parent_name = frames.global_frame.encode()
    child_name = frames.odom_frame.encode()
    first: float | None = None
    for _ in range(count):
        stamp_at = _align(offset, 4)
        parent, offset = _string_end(data, stamp_at + 8)
        child, offset = _string_end(data, offset)
        offset = _align(offset, 8) + _TRANSFORM_BYTES
        if first is None:
            first = _stamp_s(data, stamp_at)
        if parent.lstrip(b"/") == parent_name and child.lstrip(b"/") == child_name:
            return _stamp_s(data, stamp_at), first
    return None, first


def read_stack_topic_bag(bag_dir: Path, frames: StackFrames) -> StackTopicRecord:
    """Read the recorder's bag into the record the checks read.

    Args:
        bag_dir: The folder ``ros2 bag record -o`` wrote.
        frames: The AMCL keys the transform is read with.

    Raises:
        StackTopicError: The folder holds no ``sqlite3`` storage file, a
            file cannot be read, or a message cannot be decoded.
    """
    db_paths = sorted(Path(bag_dir).glob("*.db3"))
    if not db_paths:
        raise StackTopicError(f"{bag_dir} contains no .db3 file")
    record = StackTopicRecord(
        frames=frames, odom=[], scan=[], cmd_vel=[], map_odom=[], other_tf_s=[]
    )
    for db_path in db_paths:
        _read_db(db_path, record)
    return record


def _read_db(db_path: Path, record: StackTopicRecord) -> None:
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise StackTopicError(f"{db_path.name} cannot be opened ({exc})") from exc
    try:
        topics = {
            topic_id: (name, topic_type)
            for topic_id, name, topic_type in connection.execute(
                "SELECT id, name, type FROM topics"
            )
        }
        rows = connection.execute(
            "SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp, id"
        )
        for topic_id, received_ns, raw in rows:
            name, topic_type = topics.get(topic_id, ("", ""))
            data = bytes(raw)
            if name == ODOM_TOPIC and topic_type == _ODOMETRY_TYPE:
                record.odom.append((received_ns, _stamp_s(data, _ORIGIN)))
            elif name == SCAN_TOPIC and topic_type == _SCAN_TYPE:
                record.scan.append((received_ns, _stamp_s(data, _ORIGIN)))
            elif name == CMD_VEL_TOPIC and topic_type in (_TWIST_TYPE, _TWIST_STAMPED_TYPE):
                record.cmd_vel.append(
                    (received_ns, *_twist(data, topic_type == _TWIST_STAMPED_TYPE))
                )
            elif name == TF_TOPIC and topic_type == _TF_TYPE:
                map_odom_stamp, first_stamp = _transform_stamps(data, record.frames)
                if map_odom_stamp is not None:
                    record.map_odom.append((received_ns, map_odom_stamp))
                elif first_stamp is not None:
                    record.other_tf_s.append(first_stamp)
    except (sqlite3.Error, struct.error) as exc:
        raise StackTopicError(f"{db_path.name} cannot be read ({exc})") from exc
    finally:
        connection.close()


class LiveBagReader:
    """Read a bag while its recorder writes it, for what the transform's age is read from."""

    def __init__(self, bag_dir: Path, frames: StackFrames) -> None:
        self._bag_dir = Path(bag_dir)
        self._frames = frames
        self._first_odom_s: float | None = None
        self._holds_map_odom = False
        self._tf_read_to = 0

    def missing(self, clock_s: float | None) -> list[str]:
        """Name what the bag does not hold yet for the transform's age.

        Args:
            clock_s: The simulator clock's newest sample. The bag's first
                ``/odom`` message must be stamped at or before it. ``None``
                accepts any ``/odom`` message.

        Returns:
            Empty once the bag holds such an ``/odom`` message and the
            ``map`` to ``odom`` transform. A read that fails counts as
            nothing read.
        """
        if self._first_odom_s is None or not self._holds_map_odom:
            try:
                self._read()
            except (sqlite3.Error, struct.error):
                # A read with no lock can meet a page the recorder is writing. The next read finds the rows.
                pass
        missing = []
        if self._first_odom_s is None:
            missing.append(f"no {ODOM_TOPIC} message")
        elif clock_s is not None and self._first_odom_s > clock_s:
            missing.append(f"no {ODOM_TOPIC} message stamped at or before the newest /clock sample")
        if not self._holds_map_odom:
            missing.append(f"no map to odom transform on {TF_TOPIC}")
        return missing

    def _read(self) -> None:
        db_paths = sorted(self._bag_dir.glob("*.db3"))
        if not db_paths:
            return
        # rosbag2's sqlite3 storage waits for no lock, so a reader's lock ends the recorder at its next write.
        connection = sqlite3.connect(
            f"file:{db_paths[0]}?mode=ro&nolock=1", uri=True, isolation_level=None
        )
        try:
            topic_ids = {
                (name, topic_type): topic_id
                for topic_id, name, topic_type in connection.execute(
                    "SELECT id, name, type FROM topics"
                )
            }
            odom_id = topic_ids.get((ODOM_TOPIC, _ODOMETRY_TYPE))
            first_odom = None
            if self._first_odom_s is None and odom_id is not None:
                first_odom = connection.execute(
                    "SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp, id LIMIT 1",
                    (odom_id,),
                ).fetchone()
            tf_id = topic_ids.get((TF_TOPIC, _TF_TYPE))
            rows = []
            if not self._holds_map_odom and tf_id is not None:
                rows = connection.execute(
                    "SELECT id, data FROM messages WHERE topic_id = ? AND id > ? ORDER BY id",
                    (tf_id, self._tf_read_to),
                ).fetchall()
        finally:
            connection.close()
        if first_odom is not None:
            self._first_odom_s = _stamp_s(bytes(first_odom[0]), _ORIGIN)
        for row_id, raw in rows:
            self._tf_read_to = row_id
            if _transform_stamps(bytes(raw), self._frames)[0] is not None:
                self._holds_map_odom = True
                return


class CommandSilence(BaseModel):
    """``/cmd_vel`` silent after a non-zero command while ``/odom`` kept arriving.

    Attributes:
        start_s: Sim time of the last command before the silence.
        end_s: Sim time of the next command.
        odom_messages: ``/odom`` messages that arrived in between.
        linear_mps: The last command's forward speed.
        angular_rps: The last command's turn rate.
        dispatch_s: Sim time the goal was sent at.
    """

    model_config = ConfigDict(extra="forbid")

    start_s: float
    end_s: float
    odom_messages: int
    linear_mps: float
    angular_rps: float
    dispatch_s: float

    def describe(self) -> str:
        """Return the error text, opening with :data:`CMD_VEL_SILENT_STATUS`."""
        return (
            f"{CMD_VEL_SILENT_STATUS}: /cmd_vel carried no message for "
            f"{self.end_s - self.start_s:.2f} s of sim time after a non-zero command "
            f"({self.linear_mps:+.2f} m/s, {self.angular_rps:+.2f} rad/s), from t="
            f"{self.start_s:.2f} s, {self.start_s - self.dispatch_s:.1f} s after goal dispatch, "
            f"while {self.odom_messages} /odom messages arrived. The navigation stack sent no "
            "command in that time, so a base with no command timeout kept driving on the last "
            "one. The gates judge the "
            "run up to the silence, and the navigation has no goal verdict."
        )


class MapOdomSilence(BaseModel):
    """The ``map`` to ``odom`` transform late or not stamped while scans and other ``/tf`` were stamped.

    Attributes:
        start_s: Sim time the silence starts at, as the scan a transform was
            computed from (its stamp less ``transform_tolerance``). That
            transform is the newest the recorder held when the first scan
            stamped after ``unstamped_from_s`` arrived.
        unstamped_from_s: The last transform before the time with none, timed
            the same way. It is ``start_s`` unless the transforms between the
            two arrived after that scan.
        end_s: The next transform, timed the same way.
        scans: ``/scan`` messages stamped between ``start_s`` and ``end_s``.
        other_tf_of_peak: The rate of the other ``/tf`` messages stamped in
            between, as a fraction of their rate in the run's busiest second
            of sim time.
        dispatch_s: Sim time the goal was sent at.
    """

    model_config = ConfigDict(extra="forbid")

    start_s: float
    unstamped_from_s: float
    end_s: float
    scans: int
    other_tf_of_peak: float
    dispatch_s: float

    def _late_s(self) -> float:
        return self.unstamped_from_s - self.start_s

    def _what(self) -> str:
        what = (
            f"the map to odom transform was {'late or ' if self._late_s() > 0 else ''}not stamped "
            f"for {self.end_s - self.start_s:.2f} s of sim time from t={self.start_s:.2f} s "
            f"({self.start_s - self.dispatch_s:+.1f} s from goal dispatch), while {self.scans} "
            "scans were stamped in that time and the other /tf messages stamped in that time "
            f"were at {self.other_tf_of_peak:.0%} of their rate in the run's busiest second"
        )
        if self._late_s() <= 0:
            return what
        return (
            f"{what}. The transforms of the first {self._late_s():.2f} s reached the recorder "
            "after a scan stamped later, and none is stamped for the other "
            f"{self.end_s - self.unstamped_from_s:.2f} s"
        )

    def describe(self) -> str:
        """Return the error text, opening with :data:`MAP_ODOM_SILENT_STATUS`."""
        positions = (
            "The localizer's positions for that time came late or not at all"
            if self._late_s() > 0
            else "The localizer published no new position in that time"
        )
        return (
            f"{MAP_ODOM_SILENT_STATUS}: {self._what()}. {positions}, so a gate that failed after "
            "it is not the robot's verdict. The gates judge the run up to the silence, and the "
            "navigation has no goal verdict."
        )

    def describe_pass(self) -> str:
        """Return the report line of a run that passed with this silence."""
        return (
            f"{self._what()[0].upper()}{self._what()[1:]}. The gates use ground-truth positions "
            "from the simulator, so the run still passes."
        )


class StackSilenceRead(BaseModel):
    """What the two checks read on one run.

    Attributes:
        cmd_vel_largest_s: The longest ``/cmd_vel`` gap after a non-zero
            command in the drive, in sim seconds, or ``None`` when none was read.
        map_odom_largest_s: The longest ``map`` to ``odom`` gap in the drive,
            timed as a silence is, or ``None``.
        map_odom_largest_other_tf_of_peak: The rate of the other ``/tf``
            messages stamped in that gap, as a fraction of their rate in the
            run's busiest second of sim time, or ``None``.
        cmd_vel: The first ``/cmd_vel`` silence, or ``None``.
        map_odom: The first ``map`` to ``odom`` silence, or ``None``.
        map_odom_largest_age_s: The oldest the ``map`` to ``odom`` transform
            was from the first ``/cmd_vel`` message after goal dispatch to the
            navigation's end. The age is read at each ``/odom`` message, at
            each transform's arrival and at the navigation's end: that sim
            time less the newest transform stamp the recorder held before it,
            plus ``transform_tolerance``. ``None`` when the drive holds no
            command, the record's first ``/odom`` message is stamped after
            goal dispatch, the recorder held no transform at the first
            command, or AMCL does not publish the transform.
        transform_tolerance_s: AMCL's ``transform_tolerance``, or ``None``
            when AMCL does not publish the transform.
        unread: What the checks could not read, or ``None`` when both read
            the run.
    """

    model_config = ConfigDict(extra="forbid")

    cmd_vel_largest_s: float | None = None
    map_odom_largest_s: float | None = None
    map_odom_largest_other_tf_of_peak: float | None = None
    cmd_vel: CommandSilence | None = None
    map_odom: MapOdomSilence | None = None
    map_odom_largest_age_s: float | None = None
    transform_tolerance_s: float | None = None
    unread: str | None = None


def map_odom_under_tolerance(read: StackSilenceRead | None) -> bool:
    """Return whether *read* shows the ``map`` to ``odom`` transform's age under ``transform_tolerance`` all through the drive.

    Args:
        read: What the checks read on one run, or ``None`` when the run sent
            no goal or read no clock.

    Returns:
        ``False`` when the checks could not read the run or read no age.
    """
    return (
        read is not None
        and read.unread is None
        and read.map_odom_largest_age_s is not None
        and read.transform_tolerance_s is not None
        and read.map_odom_largest_age_s < read.transform_tolerance_s
    )


def map_odom_age_text(read: StackSilenceRead | None) -> str:
    """Return the sentences on how old the ``map`` to ``odom`` transform was in the drive.

    Args:
        read: What the checks read on one run, or ``None`` when the run sent
            no goal or read no clock.

    Returns:
        The largest age and AMCL's ``transform_tolerance``, or that no age was
        read, followed by what the checks could not read.
    """
    if read is None or read.map_odom_largest_age_s is None or read.transform_tolerance_s is None:
        text = "No age of the localizer's map to odom transform was read in the drive."
    else:
        text = (
            "In the drive the localizer's map to odom transform was up to "
            f"{read.map_odom_largest_age_s:.2f} s old, and AMCL's transform_tolerance is "
            f"{read.transform_tolerance_s:g} s."
        )
    if read is not None and read.unread is not None:
        text += f" {read.unread[0].upper()}{read.unread[1:]}."
    return text


def _sim_at(odom: Sequence[tuple[int, float]]):
    received = [r for r, _ in odom]

    def at(received_ns: int) -> float:
        i = bisect.bisect_left(received, received_ns)
        if i <= 0:
            return odom[0][1]
        if i >= len(received):
            return odom[-1][1]
        (wall_a, sim_a), (wall_b, sim_b) = odom[i - 1], odom[i]
        share = (received_ns - wall_a) / (wall_b - wall_a) if wall_b > wall_a else 0.0
        return sim_a + share * (sim_b - sim_a)

    return at


def _between(times: Sequence[float], start: float, end: float) -> int:
    return bisect.bisect_left(times, end) - bisect.bisect_right(times, start)


def _newest_stamp_before(map_odom: Sequence[tuple[int, float]]):
    received = [r for r, _ in map_odom]
    newest = list(itertools.accumulate((stamp for _, stamp in map_odom), max))

    def before(received_ns: int) -> float | None:
        i = bisect.bisect_left(received, received_ns)
        return newest[i - 1] if i else None

    return before


def _peak_per_second(stamps_s: Sequence[float]) -> int:
    counts: dict[int, int] = {}
    for stamp in stamps_s:
        second = math.floor(stamp)
        counts[second] = counts.get(second, 0) + 1
    return max(counts.values(), default=0)


def _unread_topics(
    record: StackTopicRecord, sim_at, dispatch_s: float, end_s: float, other_s: Sequence[float]
) -> str | None:
    """Name each check's input the record holds no message of between dispatch and the end."""
    missing = []
    if not any(dispatch_s < sim_at(received) < end_s for received, *_ in record.cmd_vel):
        missing.append(f"no {CMD_VEL_TOPIC} message")
    tolerance = record.frames.transform_tolerance_s
    if record.frames.broadcasts:
        if not any(dispatch_s < stamp - tolerance < end_s for _, stamp in record.map_odom):
            missing.append(f"no map to odom transform on {TF_TOPIC}")
        elif not any(dispatch_s < stamp < end_s for stamp in other_s):
            missing.append(f"no other {TF_TOPIC} message on the sim clock")
    if not missing:
        return None
    return (
        f"the recorder kept {' and '.join(missing)} between goal dispatch and the navigation's end"
    )


def read_stack_silences(
    record: StackTopicRecord, dispatch_s: float, navigation_end_s: float | None
) -> StackSilenceRead:
    """Read both checks on a run's record.

    A gap counts when it ends after goal dispatch and starts before the
    navigation's end. A ``/cmd_vel`` gap opens on a non-zero command. A
    ``map`` to ``odom`` gap that holds the stamps of
    :data:`MAP_ODOM_SILENCE_SCANS_MIN` scans or more starts at the newest
    transform the recorder held when the first of them arrived. A check whose
    input the record holds no message of in that time is named in ``unread``.
    The transform's age is read from the first ``/cmd_vel`` message after
    goal dispatch to the navigation's end, at each ``/odom`` message, at each
    transform's arrival and at the navigation's end. A recorder that held no
    transform at the first command reads no age, and neither does a record
    whose first ``/odom`` message is stamped after goal dispatch.

    Args:
        record: The recorder's bag, reduced.
        dispatch_s: Sim time the goal was sent at.
        navigation_end_s: Sim time the navigation ended at, or ``None``
            when no clock was read.

    Returns:
        Each check's longest gap and its first silence, the transform's
        largest age, and what was not read.
    """
    if len(record.odom) < 2:
        return StackSilenceRead(unread="the recorder kept fewer than 2 /odom messages")
    sim_at = _sim_at(record.odom)
    end_s = float("inf") if navigation_end_s is None else navigation_end_s
    odom_ns = [r for r, _ in record.odom]
    # A stamp outside the /odom stamps is not on the sim clock the gaps are timed on.
    other_s = sorted(s for s in record.other_tf_s if record.odom[0][1] <= s <= record.odom[-1][1])
    read = StackSilenceRead(unread=_unread_topics(record, sim_at, dispatch_s, end_s, other_s))

    for (wall_a, vx, vy, wz), (wall_b, *_) in zip(record.cmd_vel, record.cmd_vel[1:]):
        if max(abs(vx), abs(vy), abs(wz)) <= ZERO_COMMAND:
            continue
        start, end = sim_at(wall_a), sim_at(wall_b)
        if end <= dispatch_s or start >= end_s:
            continue
        gap = end - start
        if read.cmd_vel_largest_s is None or gap > read.cmd_vel_largest_s:
            read.cmd_vel_largest_s = gap
        odoms = _between(odom_ns, wall_a, wall_b)
        if read.cmd_vel is None and gap >= CMD_VEL_SILENCE_S and odoms >= CMD_VEL_SILENCE_ODOM_MIN:
            read.cmd_vel = CommandSilence(
                start_s=start,
                end_s=end,
                odom_messages=odoms,
                linear_mps=vx,
                angular_rps=wz,
                dispatch_s=dispatch_s,
            )

    if not record.frames.broadcasts:
        return read
    tolerance = record.frames.transform_tolerance_s
    read.transform_tolerance_s = tolerance
    newest_before = _newest_stamp_before(record.map_odom)
    # Before the first command the robot stands still.
    commanded = next(
        (received for received, *_ in record.cmd_vel if sim_at(received) > dispatch_s), None
    )
    commanded_s = end_s if commanded is None else sim_at(commanded)
    # A message received before the record's first /odom message has no sim time of its own, so a
    # command sent before dispatch could count as the first one after it.
    starts_by_dispatch = record.odom[0][1] <= dispatch_s
    ages = []
    # Without a transform at the first command the age before the recorder's first is not known.
    if starts_by_dispatch and commanded is not None and newest_before(commanded) is not None:
        held_at_end = None
        for received, stamp in record.odom:
            held = newest_before(received)
            if held is not None and commanded_s < stamp < end_s:
                ages.append(stamp - held + tolerance)
        # The age peaks as each transform arrives, where the recorder may have kept no /odom.
        for received, stamp in record.map_odom:
            arrived_s = sim_at(received)
            # After the last /odom message the sim time of an arrival is not known.
            if received > record.odom[-1][0] or arrived_s >= end_s:
                continue
            held = newest_before(received)
            if held is not None and arrived_s > commanded_s:
                ages.append(arrived_s - held + tolerance)
            held_at_end = stamp if held_at_end is None else max(held_at_end, stamp)
        if navigation_end_s is not None and held_at_end is not None and commanded_s < end_s:
            ages.append(end_s - held_at_end + tolerance)
    read.map_odom_largest_age_s = max(ages, default=None)

    peak = _peak_per_second(other_s)
    scans = sorted((stamp, received) for received, stamp in record.scan)
    scan_s = [stamp for stamp, _ in scans]
    for (_, stamp_a), (_, stamp_b) in zip(record.map_odom, record.map_odom[1:]):
        unstamped_from, end = stamp_a - tolerance, stamp_b - tolerance
        start = unstamped_from
        unstamped = scans[bisect.bisect_right(scan_s, start) : bisect.bisect_left(scan_s, end)]
        if len(unstamped) >= MAP_ODOM_SILENCE_SCANS_MIN:
            # After a stall the localizer stamps its first transforms from scans of the stall's
            # start. Those must not shorten the silence.
            held = newest_before(min(received for _, received in unstamped))
            if held is not None:
                start = min(start, held - tolerance)
        if end <= dispatch_s or start >= end_s:
            continue
        gap = end - start
        of_peak = _between(other_s, start, end) / gap / peak if gap > 0 and peak else 0.0
        if read.map_odom_largest_s is None or gap > read.map_odom_largest_s:
            read.map_odom_largest_s = gap
            read.map_odom_largest_other_tf_of_peak = of_peak
        gap_scans = _between(scan_s, start, end)
        if (
            read.map_odom is None
            and gap >= MAP_ODOM_SILENCE_S
            and gap_scans >= MAP_ODOM_SILENCE_SCANS_MIN
            and of_peak >= OTHER_TF_OF_PEAK_MIN
        ):
            read.map_odom = MapOdomSilence(
                start_s=start,
                unstamped_from_s=unstamped_from,
                end_s=end,
                scans=gap_scans,
                other_tf_of_peak=of_peak,
                dispatch_s=dispatch_s,
            )
    return read
