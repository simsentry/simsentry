# SPDX-License-Identifier: MIT
"""Real-time metrics collection for SimSentry scenario evaluation.

Runs in the background during a Nav2 navigation scenario, streaming
``/odom`` and ``/scan`` into log files with one long-lived ``ros2 topic
echo`` each and accumulating telemetry for post-run gate evaluation. A
sample therefore costs a file read rather than the DDS discovery round a
fresh ``echo --once`` needs, so the sample rate follows the publisher's
instead of thinning out when several stacks share a host.

The ``/scan`` stream gives the raw lidar minimum and the scan's coverage.
The clearance gate does not read it: the runner measures clearance from
the robot's world-frame track against the world
(:mod:`simsentry.eval.world_clearance`) and writes it into the snapshot.

Collisions come from a contact stream of their own: either a
``gazebo_msgs/ContactsState`` topic recorded by ``ros2 bag record`` for
the whole run and read into ``<work_dir>/contacts.log`` at the stop
(``contacts_topic``, the Gazebo path) or a ``contacts.log`` the engine
wrote itself (``contacts_log_path``, the Isaac PhysX path). Both feed
:func:`parse_contact_stream`, which counts clear→contact transitions, so
one impact that trips several bumpers counts once. A bumper that reads
clear for less than :data:`CONTACT_MERGE_WINDOW_S` inside a held contact
does not start another. The parse also records the first document that
names one of the seed's moving actors (:class:`ActorContact`), which is
where the part of the run the gates judge ends. Missing contact data
leaves :attr:`MetricsSnapshot.collision_count` as ``None`` and the gate
SKIPs, never a silent pass. Every recorded stream also records how much
of the run its samples span (:class:`SourceCoverage`), and
:func:`coverage_from_stamps` builds the same reading for a Pro rosbag, so
a source that stopped answering mid-run is caught rather than passed on
partial data. The contact stream is read per bumper, because several
bumpers publish to one topic and a busy one hides another's silence. An
engine-written track (the Isaac contact log, the Isaac ground-truth speed
track) is not judged for coverage: the engine records it at its own rate
under its own contract.

ROS 2 interaction is subprocess-only, and the module imports nothing
from any engine adapter: the contacts topic name and log path are plain
kwargs.

Typical usage::

    nav_result, metrics = collect_metrics_during_nav(
        adapter=adapter,
        work_dir=work_dir,
        nav_callable=send_nav_goal,
        nav_args={"x": goal.x, "y": goal.y, "yaw": goal.yaw, "timeout_s": 60},
    )
"""

from __future__ import annotations

import bisect
import logging
import math
import re
import shutil
import statistics
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Literal, NamedTuple, Sequence

from pydantic import BaseModel, ConfigDict, Field

from simsentry.adapters.clock import (
    ECHO_MESSAGE_INFO_FLAG,
    ClockControlReader,
    echo_reports_receive_times,
    received_timestamp_s,
)
from simsentry.adapters.sim_wait import (
    ControlReader,
    SimProgress,
    SimWaitRecord,
    wait_on_simulator,
)
from simsentry.adapters.process_group import (
    exit_status_text,
    interrupt_process_group,
    kill_process_group,
    popen_session_leader,
    read_log_tail,
    subprocess_environment,
    terminate_process_group,
    topic_reader_exit_text,
)
from simsentry.adapters.ros2_graph import NO_DAEMON_FLAG, PublisherQosLookup
from simsentry.eval.scan_range import nearest_valid_range_m
from simsentry.eval.contact_bag import ContactBagError, ContactMessage, read_contact_bag
from simsentry.eval.localization import BeliefError
from simsentry.eval.nav2_log import Nav2DriveRecord
from simsentry.eval.series import STAMP_DECIMALS, round_track_sample
from simsentry.eval.world_clearance import GapBound
from simsentry.eval.stack_silence import (
    CMD_VEL_TOPIC,
    STACK_TOPICS,
    TF_TOPIC,
    LiveBagReader,
    StackFrames,
    StackTopicError,
    StackTopicRecord,
    read_stack_topic_bag,
)
from simsentry.worlds.generator import PHYSICS_STEP_S

if TYPE_CHECKING:
    from simsentry.adapters.isaac import EngineAdapter
    from simsentry.eval.stack_inputs import StackInputLimits
    from simsentry.robot_outline import LowScan

logger = logging.getLogger(__name__)


_ODOM_TOPIC = "/odom"
_ODOM_TYPE = "nav_msgs/msg/Odometry"
SCAN_TOPIC = "/scan"
_SCAN_TYPE = "sensor_msgs/msg/LaserScan"
_GROUND_MARKER = "ground_plane"

_CONTACT_BAG_DIR_NAME: str = "contacts_bag"
_STACK_TOPIC_BAG_DIR_NAME: str = "stack_topics_bag"

_COLLECTOR_JOIN_TIMEOUT_S: float = 5.0

# The most the recording's newest message may trail the end of the run. A bag
# recorder records past the end, so a longer lag means the recording does not
# hold the whole run. A lag inside the bound stays after the drive, because
# reading AMCL's pose takes over a second between the drive and the stop. An
# engine, Nav2 or actor-driver exit skips that read.
_CONTACT_RECORDER_LAG_LIMIT_S: float = 0.5
# Fast DDS's default max_samples_per_instance caps a reader's queue at 400.
_CONTACT_RECORDER_DEPTH: int = 400
# Gazebo's contact sensor keeps at most this many physics steps between two of its updates.
_CONTACT_SENSOR_STORE_STEPS: int = 100
# A step over this many periods between messages, or physics steps between states, skips one.
_CONTACT_STEP_SLACK: float = 1.5

CONTACT_MERGE_WINDOW_S: float = 0.25
"""Sim seconds a bumper may read clear inside one contact.

A bumper pressed against something reads clear for a few messages at a
time while it is held, and the robot has not moved away in a gap that
short. A bumper back in contact within this window of its own release
continues its collision.
"""


# header.stamp.{sec,nanosec}, the simulator clock at publication. ``header``
# is the only column-0 key of that name in an Odometry or ContactsState echo.
_RE_HEADER_STAMP = re.compile(
    r"^header:\s*\n\s+stamp:\s*\n\s+sec:\s*(-?\d+)\s*\n\s+nanosec:\s*(\d+)", re.MULTILINE
)

# Odom: twist.twist.linear.{x,y}
# The YAML nesting is:  twist:\n  twist:\n    linear:\n      x: <val>
_RE_TWIST_LIN_X = re.compile(
    r"twist:\s*\n\s+twist:\s*\n\s+linear:\s*\n\s+x:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_RE_TWIST_LIN_Y = re.compile(
    r"twist:\s*\n\s+twist:\s*\n\s+linear:\s*\n\s+x:\s*[^\n]+\n\s+y:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

# Odom: pose.pose.position.{x,y}
_RE_POSE_POS_X = re.compile(
    r"pose:\s*\n\s+pose:\s*\n\s+position:\s*\n\s+x:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_RE_POSE_POS_Y = re.compile(
    r"pose:\s*\n\s+pose:\s*\n\s+position:\s*\n\s+x:\s*[^\n]+\n\s+y:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)

_NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"

# Odom: pose.pose.orientation, the quaternion the robot's heading comes from.
# Anchored past the position block so it cannot match a covariance entry.
_RE_POSE_ORI = re.compile(
    r"pose:\s*\n\s+pose:\s*\n\s+position:\s*\n(?:\s+[xyz]:[^\n]*\n)+\s+orientation:\s*\n"
    rf"\s+x:\s*({_NUM})\s*\n\s+y:\s*({_NUM})\s*\n\s+z:\s*({_NUM})\s*\n\s+w:\s*({_NUM})"
)


def quaternion_yaw(x: float, y: float, z: float, w: float) -> float:
    """Return the yaw of a quaternion, in radians."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


ECHO_CSV_FLAG: str = "--csv"
"""The ``ros2 topic echo`` flag that prints each message as one line of comma-separated values."""

_CSV_INFO_FIELDS = 4
# The header's three fields and the scan's seven scalars come before the ranges.
_CSV_SCAN_SCALARS = 10
# Some lidars give the last ray's angle as ``angle_max`` and others the angle one step past it.
_RAY_COUNT_SLACK = 1.5

_USUAL_STEP_REPEATS = 3
_USUAL_STEP_TOLERANCE = 0.05
_LONG_STEP_FACTOR = 1.5

LostMessagesSource = Literal["sequence_numbers", "stamps"]
EndPoseInstant = Literal["nav2_result", "goal_client_return", "last_sample"]


class ScanLine(NamedTuple):
    """One ``sensor_msgs/msg/LaserScan`` as ``ros2 topic echo --csv`` prints it.

    Attributes:
        stamp_ns: The header stamp in simulator-clock nanoseconds.
        received_s: The wall-clock epoch seconds the echo received the
            message at, or ``None`` when the line carries no message info.
        sequence: The publisher's sequence number of the message, or
            ``None`` when the line carries none.
        frame_id: The header's frame.
        range_min: The sensor's declared minimum range.
        ranges: The ranges in ray order, or ``None`` when they cannot be
            told from the intensities.
    """

    stamp_ns: int
    received_s: float | None
    sequence: int | None
    frame_id: str
    range_min: float
    ranges: list[float] | None


def _csv_float(token: str) -> float:
    """Parse one printed float; an unreadable token is ``nan``, never dropped."""
    try:
        return float(token)
    except ValueError:
        return math.nan


def _scan_ranges(values: list[str], rays_from_angles: float) -> list[float] | None:
    """Return a scan line's ranges, or ``None`` when they cannot be told from its intensities.

    The echo prints the ranges and the intensities back to back with no
    lengths, and an empty array as one empty field.
    """
    if values and values[-1] == "":
        tokens = values[:-1]
    elif len(values) % 2 == 0 and abs(len(values) / 2 - rays_from_angles) <= _RAY_COUNT_SLACK:
        tokens = values[: len(values) // 2]
    else:
        return None
    return [_csv_float(token) for token in tokens if token]


def parse_scan_line(line: str, message_info: bool) -> ScanLine | None:
    """Parse one ``ros2 topic echo --csv`` line of a ``sensor_msgs/msg/LaserScan``.

    Args:
        line: The line as the echo printed it.
        message_info: Whether the echo printed the four message info
            fields (``--include-message-info``) before the message.

    Returns:
        The scan, or ``None`` when the line is not a scan message.
    """
    fields = line.strip().split(",")
    received_s = None
    sequence = None
    try:
        if message_info:
            received_s = int(fields[1]) / 1e9
            sequence = int(fields[2]) if fields[2].isdigit() else None
            fields = fields[_CSV_INFO_FIELDS:]
        if len(fields) < _CSV_SCAN_SCALARS:
            return None
        stamp_ns = int(fields[0]) * 1_000_000_000 + int(fields[1])
        angle_min, angle_max, angle_increment = (float(value) for value in fields[3:6])
        range_min = float(fields[8])
    except (IndexError, ValueError):
        return None
    rays = abs((angle_max - angle_min) / angle_increment) if angle_increment != 0.0 else math.nan
    return ScanLine(
        stamp_ns,
        received_s,
        sequence,
        fields[2],
        range_min,
        _scan_ranges(fields[_CSV_SCAN_SCALARS:], rays),
    )


def lost_by_sequence_numbers(sequences: Sequence[int | None]) -> int | None:
    """Return how many of a publisher's messages are missing between the first and last recorded.

    Args:
        sequences: Each recorded message's sequence number from its
            publisher, in the order the messages arrived.

    Returns:
        The count, or ``None`` with fewer than two messages, with a message
        that carries no number, or when the numbers do not rise from each
        message to the next, as with two publishers on one topic.
    """
    if len(sequences) < 2 or any(sequence is None for sequence in sequences):
        return None
    steps = [later - earlier for earlier, later in zip(sequences, sequences[1:])]
    if any(step < 1 for step in steps):
        return None
    return sum(steps) - len(steps)


def lost_by_stamp_steps(stamps_ns: Sequence[int]) -> int | None:
    """Return how many messages the stamps show missing between the first and last recorded.

    A message its publisher never sent counts like one the subscriber did
    not record.

    Args:
        stamps_ns: Each recorded message's header stamp in nanoseconds, in
            the order the messages arrived.

    Returns:
        The count, or ``None`` when no three steps share a length.
    """
    steps = sorted(
        later - earlier for earlier, later in zip(stamps_ns, stamps_ns[1:]) if later > earlier
    )
    # Not the median, because a subscriber far behind records mostly long steps.
    usual = next(
        (
            step
            for index, step in enumerate(steps[: len(steps) - _USUAL_STEP_REPEATS + 1])
            if steps[index + _USUAL_STEP_REPEATS - 1] <= step * (1.0 + _USUAL_STEP_TOLERANCE)
        ),
        None,
    )
    if usual is None:
        return None
    return sum(round(step / usual) - 1 for step in steps if step > _LONG_STEP_FACTOR * usual)


# ``frame_id`` is indented under ``header:`` so cannot anchor to line
# start; ContactsState has no ``child_frame_id`` so ``\b`` is enough.
_RE_CONTACTS_FRAME = re.compile(r"\bframe_id:\s*(\S+)")
_RE_CONTACTS_EMPTY = re.compile(r"^states:\s*\[\]\s*$", re.MULTILINE)
_RE_CONTACTS_COLLISION_NAMES = re.compile(
    r"collision[12]_name:\s*(\S+)",
)


class ContactSample(NamedTuple):
    """One parsed ``ContactsState`` document.

    Attributes:
        frame: The bumper that published it.
        in_contact: Whether it holds a contact with something other than
            the floor.
        names: Every collision name in its pairs except the floor's, in
            document order.
    """

    frame: str
    in_contact: bool
    names: tuple[str, ...] = ()


def _parse_contacts_sample(yaml_out: str) -> ContactSample | None:
    """Parse a ``ContactsState`` echo into a :class:`ContactSample`, or ``None``.

    ``None`` means "malformed or indeterminate (skip this sample)".
    """
    frame_m = _RE_CONTACTS_FRAME.search(yaml_out)
    if frame_m is None:
        return None
    frame = frame_m.group(1)
    if _RE_CONTACTS_EMPTY.search(yaml_out):
        return ContactSample(frame, False)
    names = _RE_CONTACTS_COLLISION_NAMES.findall(yaml_out)
    if not names or len(names) % 2 != 0:
        return None
    n_states = len(names) // 2
    ground_mentions = sum(1 for n in names if _GROUND_MARKER in n)
    return ContactSample(
        frame,
        ground_mentions < n_states,
        tuple(n for n in names if _GROUND_MARKER not in n),
    )


def contact_model_name(collision_name: str) -> str:
    """Return the model a contact's collision name belongs to.

    Gazebo names a collision ``<model>::<link>::<collision>``, and the
    Isaac contact log names an actor by its model name alone.

    Args:
        collision_name: A ``collision1_name`` or ``collision2_name`` value.

    Returns:
        The part before the first ``::``.
    """
    return collision_name.split("::", 1)[0]


class ActorContact(BaseModel):
    """The first contact between a moving actor and the robot.

    A moving actor follows its path whatever the robot does, and both
    engines move it as a body nothing pushes back. After this contact the
    engine can push the robot out of the actor's way.

    Attributes:
        actor: The actor's name in the engine and in the position log,
            e.g. ``"dynamic_actor_0"``.
        actor_type: The seed's actor type, e.g. ``"human"``.
        bumper: The robot link whose contact document first named it.
        stamp_s: That document's header stamp, in absolute simulator-clock
            seconds.
        last_clear_stamp_s: The same bumper's message before it, the last
            instant it reported no contact with the actor. Set only on a
            log that holds every message a bumper published. An engine
            log written on each change and read every physics step has
            the robot clear of the actor until the step of the document
            itself, so it leaves this ``None``.
        collision_count: The collisions that started up to and including
            this contact.
    """

    model_config = ConfigDict(extra="forbid")

    actor: str
    actor_type: str
    bumper: str
    stamp_s: float
    last_clear_stamp_s: float | None = None
    collision_count: int

    def precedes(self, t_s: float) -> bool:
        """Return whether a sample stamped *t_s* comes before this contact.

        Stamps compare at the precision every recorded series keeps, so a
        sample stamped at the contact's own instant is the contact's.

        Args:
            t_s: A sample stamp in absolute simulator-clock seconds.

        Returns:
            ``True`` for a sample from before the contact began.
        """
        t = round(t_s, STAMP_DECIMALS)
        if self.last_clear_stamp_s is not None:
            return t <= round(self.last_clear_stamp_s, STAMP_DECIMALS)
        return t < round(self.stamp_s, STAMP_DECIMALS)

    def describe(self) -> str:
        """Return the report line naming the contact and what the gates judged."""
        return (
            f"{self.actor} ({self.actor_type}) came into contact with the robot's "
            f"{self.bumper} at t={self.stamp_s:.1f} s. A moving actor keeps to its path "
            "whatever the robot does, so the gates judge the run up to that contact"
        )


def _yaml_scalar(text: str) -> str:
    # An empty value printed bare would let the parser read the next line's key.
    return text if text else "''"


def _contact_document(message: ContactMessage) -> str:
    """Return *message* as the ``ros2 topic echo`` document the contact parser reads.

    Args:
        message: One recorded message, reduced to its stamp, bumper and
            collision pairs.

    Returns:
        The document's header stamp, frame id and one collision name pair
        per distinct pair, ending in its ``---`` separator. It parses to
        the same frame, stamp and contact state as the message.
    """
    lines = [
        "header:",
        "  stamp:",
        f"    sec: {message.sec}",
        f"    nanosec: {message.nanosec}",
        f"  frame_id: {_yaml_scalar(message.frame)}",
    ]
    if message.pairs:
        lines.append("states:")
        for first, second in message.pairs:
            lines.append(f"- collision1_name: {_yaml_scalar(first)}")
            lines.append(f"  collision2_name: {_yaml_scalar(second)}")
    else:
        lines.append("states: []")
    lines.append(_DOCUMENT_SEPARATOR)
    return "\n".join(lines) + "\n"


CONTACTS_LOG_NAME: str = "contacts.log"
"""Filename of the recorded contacts stream inside ``work_dir``."""

CONTACT_RECORDER_LOG_NAME: str = "contact_recorder.log"
"""Filename of the contact recorder's own output inside ``work_dir``.

The recorder writes its messages to a bag, which the run reads into
:data:`CONTACTS_LOG_NAME` and does not bundle, so anything the recorder
says about itself needs a file of its own to survive into the bundle.
"""

STACK_TOPIC_RECORDER_LOG_NAME: str = "stack_topic_recorder.log"
"""Filename of the silence checks' recorder output inside ``work_dir``."""

_CONTACT_RECORDER_QOS_NAME: str = "contact_recorder_qos.yaml"
_STACK_TOPIC_RECORDER_QOS_NAME: str = "stack_topic_recorder_qos.yaml"

ODOM_LOG_NAME: str = "odom.log"
"""Filename of the recorded ``/odom`` stream inside ``work_dir``."""

SCAN_LOG_NAME: str = "scan.log"
"""Filename of the recorded ``/scan`` stream inside ``work_dir``."""

LOW_SCAN_LOG_NAME: str = "scan_low.log"
"""Filename of the recorded low scan stream inside ``work_dir``."""

GROUND_TRUTH_LOG_NAME: str = "ground_truth.log"
"""Filename of the recorded ground-truth pose stream inside ``work_dir``."""

ROSBAG_DIR_NAME: str = "rosbag"
"""Folder of a Pro rosbag recording inside ``work_dir``."""

ROSBAG_LOG_NAME: str = "rosbag.log"
"""Filename of the Pro rosbag recorder's output inside ``work_dir``."""

_DOCUMENT_SEPARATOR: str = "---"
# The keys of the message info ``ros2 topic echo --include-message-info`` prints.
_RE_MESSAGE_INFO_LINE = re.compile(
    r"^(publication_sequence_number|received_timestamp|reception_sequence_number|source_timestamp):"
)


class SourceCoverage(BaseModel):
    """How much of a run one telemetry source's samples span.

    Attributes:
        samples: Number of samples the source produced.
        first_stamp_s: Header stamp of the earliest sample, in absolute
            simulator-clock seconds; ``None`` when no sample carried one.
        last_stamp_s: Header stamp of the latest sample, likewise.
        max_gap_s: Longest silence between two consecutive stamped
            samples; ``None`` with fewer than two.
        silence_limit_s: The navigation stack's shortest timeout for this
            input, or ``None`` when the stack does not read it.
        reader_exit: How the subscriber that recorded the source exited
            before the run stopped it, or ``None`` when it ran to the stop.
        lost_messages: Messages missing between the first and the last
            sample, or ``None`` when the source's losses are not counted.
        lost_messages_source: Where the count comes from: the publisher's
            sequence numbers, or the steps between the samples' stamps,
            which also count a message its publisher never sent.
    """

    model_config = ConfigDict(extra="forbid")

    samples: int = 0
    first_stamp_s: float | None = None
    last_stamp_s: float | None = None
    max_gap_s: float | None = None
    silence_limit_s: float | None = None
    reader_exit: str | None = None
    lost_messages: int | None = None
    lost_messages_source: LostMessagesSource | None = None


class StreamArrival(NamedTuple):
    """One stamped message as SimSentry's subscriber received it.

    Attributes:
        received_s: Wall-clock epoch seconds the subscriber received it at,
            or ``None`` when the echo prints no receive times.
        stamp_s: Its header stamp in absolute simulator-clock seconds.
    """

    received_s: float | None
    stamp_s: float


class _CoverageTracker:
    """Accumulate a :class:`SourceCoverage` one sample at a time.

    A tracker with a silence limit also keeps every stamped sample's
    :class:`StreamArrival` for the stack-input check.
    """

    def __init__(self, silence_limit_s: float | None = None) -> None:
        self.samples = 0
        self.first_stamp_s: float | None = None
        self.last_stamp_s: float | None = None
        self.max_gap_s: float | None = None
        self.silence_limit_s = silence_limit_s
        self.arrivals: list[StreamArrival] = []

    def add(self, stamp_s: float | None, received_s: float | None = None) -> None:
        """Add one sample, received at wall-clock *received_s* when known."""
        self.samples += 1
        if stamp_s is None:
            return
        if self.silence_limit_s is not None:
            self.arrivals.append(StreamArrival(received_s, stamp_s))
        if self.first_stamp_s is None or stamp_s < self.first_stamp_s:
            self.first_stamp_s = stamp_s
        if self.last_stamp_s is None:
            self.last_stamp_s = stamp_s
            return
        # Several publishers interleave on one stream, so a stamp can
        # step back slightly; only forward steps are silences.
        if stamp_s > self.last_stamp_s:
            gap = stamp_s - self.last_stamp_s
            if self.max_gap_s is None or gap > self.max_gap_s:
                self.max_gap_s = gap
            self.last_stamp_s = stamp_s

    def snapshot(
        self,
        reader_exit: str | None = None,
        lost: "tuple[int | None, LostMessagesSource | None]" = (None, None),
    ) -> SourceCoverage:
        return SourceCoverage(
            samples=self.samples,
            first_stamp_s=self.first_stamp_s,
            last_stamp_s=self.last_stamp_s,
            max_gap_s=self.max_gap_s,
            silence_limit_s=self.silence_limit_s,
            reader_exit=reader_exit,
            lost_messages=lost[0],
            lost_messages_source=lost[1],
        )


class _LostMessageCounter:
    """Count the messages a stream's subscriber did not record between its first and last."""

    def __init__(self) -> None:
        self._stamps_ns: list[int] = []
        self._sequences: list[int | None] = []
        self._frames: set[str] = set()

    def add(self, stamp_ns: int, sequence: int | None, frame_id: str) -> None:
        """Add one recorded message, in the order it arrived."""
        self._stamps_ns.append(stamp_ns)
        self._sequences.append(sequence)
        self._frames.add(frame_id)

    def count(self) -> "tuple[int | None, LostMessagesSource | None]":
        """Return the count and where it comes from, or ``None`` twice when it cannot be counted."""
        # Two publishers' stamps interleave into steps the stamp count reads as losses.
        if len(self._frames) > 1:
            return None, None
        if self._sequences and None not in self._sequences:
            by_sequence = lost_by_sequence_numbers(self._sequences)
            return (None, None) if by_sequence is None else (by_sequence, "sequence_numbers")
        by_stamps = lost_by_stamp_steps(self._stamps_ns)
        return (None, None) if by_stamps is None else (by_stamps, "stamps")


def coverage_from_stamps(stamps: Iterable[float]) -> SourceCoverage:
    """Return the :class:`SourceCoverage` of an already-recorded sample stream.

    Args:
        stamps: Sample stamps in absolute simulator-clock seconds, in the
            order the source recorded them.

    Returns:
        The coverage of those stamps. An empty stream yields a coverage
        with no samples, which reads the same as a source that produced
        nothing at all.
    """
    tracker = _CoverageTracker()
    for stamp_s in stamps:
        tracker.add(stamp_s)
    return tracker.snapshot()


class ContactStreamSummary(NamedTuple):
    """What a recorded contact stream showed.

    Attributes:
        collision_stamps: One entry per collision, the header stamp of
            the sample that started it in simulator-clock seconds
            (``None`` for a sample without one).
        coverage: The span of every parsed sample in the stream.
        coverage_by_bumper: The same span per publishing frame, so one
            bumper's silence is not hidden by another bumper's samples.
        actor_contact: The first stamped document that named a moving
            actor, or ``None`` when none did.
    """

    collision_stamps: list[float | None]
    coverage: SourceCoverage
    coverage_by_bumper: dict[str, SourceCoverage]
    actor_contact: ActorContact | None = None

    @property
    def collision_count(self) -> int:
        return len(self.collision_stamps)


def _header_stamp_s(text: str) -> float | None:
    stamp_m = _RE_HEADER_STAMP.search(text)
    if stamp_m is None:
        return None
    return int(stamp_m.group(1)) + int(stamp_m.group(2)) / 1e9


def parse_odom_document(text: str) -> tuple[float, float, float, float, float] | None:
    """Parse one ``/odom`` echo document into ``(t_s, x, y, yaw, speed)``.

    Args:
        text: One ``nav_msgs/msg/Odometry`` document as ``ros2 topic
            echo`` prints it.

    Returns:
        The header stamp in simulator-clock seconds, the pose and the
        linear speed at the precision of :func:`round_track_sample`, or
        ``None`` when any field is missing. A message without a stamp
        cannot be placed on the sim clock, so it is no sample.
    """
    stamp_m = _RE_HEADER_STAMP.search(text)
    vx_m = _RE_TWIST_LIN_X.search(text)
    vy_m = _RE_TWIST_LIN_Y.search(text)
    px_m = _RE_POSE_POS_X.search(text)
    py_m = _RE_POSE_POS_Y.search(text)
    ori_m = _RE_POSE_ORI.search(text)
    if not all((stamp_m, vx_m, vy_m, px_m, py_m, ori_m)):
        return None

    stamp_s = int(stamp_m.group(1)) + int(stamp_m.group(2)) / 1e9  # type: ignore[union-attr]
    vx = float(vx_m.group(1))  # type: ignore[union-attr]
    vy = float(vy_m.group(1))  # type: ignore[union-attr]
    px = float(px_m.group(1))  # type: ignore[union-attr]
    py = float(py_m.group(1))  # type: ignore[union-attr]
    yaw = quaternion_yaw(*(float(g) for g in ori_m.groups()))  # type: ignore[union-attr]
    return round_track_sample(stamp_s, px, py, yaw, math.sqrt(vx * vx + vy * vy))


def parse_contact_stream(
    lines: Iterable[str],
    moving_actors: "Mapping[str, str] | None" = None,
    *,
    holds_every_message: bool = False,
) -> ContactStreamSummary | None:
    """Parse a contact log into its collisions, its coverage and its first moving-actor contact.

    A collision starts when the robot goes from no bumper touching
    anything but the floor to at least one bumper in contact, so one
    impact that trips several bumpers counts once. A bumper back in
    contact less than :data:`CONTACT_MERGE_WINDOW_S` after its own
    release continues its collision. A sample without a stamp always
    starts one.

    Args:
        lines: The contact log, in the form ``ros2 topic echo`` prints,
            line by line.
        moving_actors: The seed's moving actors, each name mapped to its
            type. A document naming one of them as a model is a contact
            with it. ``None`` looks for none.
        holds_every_message: Whether the log holds every message each
            bumper published, rather than one document per change.

    Returns:
        The stream summary, or ``None`` when the stream held no
        parseable document.
    """
    state_by_frame: dict[str, bool] = {}
    released_at_by_frame: dict[str, float] = {}
    last_stamp_by_frame: dict[str, float] = {}
    stamps: list[float | None] | None = None
    any_in_contact: bool = False
    actor_contact: ActorContact | None = None
    buffer: list[str] = []
    coverage = _CoverageTracker()
    coverage_by_frame: dict[str, _CoverageTracker] = {}
    for line in lines:
        if line.strip() != "---":
            buffer.append(line)
            continue
        if not buffer:
            continue
        text = "".join(buffer)
        buffer.clear()
        sample = _parse_contacts_sample(text)
        if sample is None:
            continue
        if stamps is None:
            stamps = []
        stamp_s = _header_stamp_s(text)
        coverage.add(stamp_s)
        frame, in_contact, names = sample
        coverage_by_frame.setdefault(frame, _CoverageTracker()).add(stamp_s)
        if state_by_frame.get(frame, False) and not in_contact:
            if stamp_s is None:
                released_at_by_frame.pop(frame, None)
            else:
                released_at_by_frame[frame] = stamp_s
        state_by_frame[frame] = in_contact
        new_aggregate = any(state_by_frame.values())
        if new_aggregate and not any_in_contact:
            released_at = released_at_by_frame.get(frame)
            resumes = (
                released_at is not None
                and stamp_s is not None
                and 0.0 <= stamp_s - released_at < CONTACT_MERGE_WINDOW_S
            )
            if not resumes:
                stamps.append(stamp_s)
        any_in_contact = new_aggregate
        if actor_contact is None and moving_actors and stamp_s is not None:
            actor = next((m for m in map(contact_model_name, names) if m in moving_actors), None)
            if actor is not None:
                actor_contact = ActorContact(
                    actor=actor,
                    actor_type=moving_actors[actor],
                    bumper=frame,
                    stamp_s=stamp_s,
                    last_clear_stamp_s=(
                        last_stamp_by_frame.get(frame) if holds_every_message else None
                    ),
                    collision_count=len(stamps),
                )
        if stamp_s is not None:
            last_stamp_by_frame[frame] = stamp_s
    if stamps is None:
        return None
    return ContactStreamSummary(
        stamps,
        coverage.snapshot(),
        {frame: tracker.snapshot() for frame, tracker in coverage_by_frame.items()},
        actor_contact,
    )


def contact_collision_stamps(lines: Iterable[str]) -> list[float | None] | None:
    """Return the stamp of every collision in a contact log.

    Args:
        lines: The contact log, in the form ``ros2 topic echo`` prints,
            line by line.

    Returns:
        One entry per collision as :func:`parse_contact_stream` counts
        them, the header stamp of the sample that started it in
        simulator-clock seconds (``None`` for a sample without one), or
        ``None`` when the stream held no parseable document.
    """
    summary = parse_contact_stream(lines)
    return None if summary is None else summary.collision_stamps


def _parse_contact_stream_log(
    log_path: Path,
    moving_actors: "Mapping[str, str] | None" = None,
    *,
    holds_every_message: bool = False,
) -> ContactStreamSummary | None:
    """Parse a recorded contact log, or return ``None`` when it is missing or unreadable.

    *moving_actors* and *holds_every_message* are passed on to
    :func:`parse_contact_stream`.
    """
    if not log_path.is_file():
        return None
    try:
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            return parse_contact_stream(fh, moving_actors, holds_every_message=holds_every_message)
    except OSError as exc:
        logger.warning(
            "Contact log read failed for %s (%s): collision gate will SKIP",
            log_path,
            exc,
        )
        return None


def _parse_contacts_log(log_path: Path) -> int | None:
    """Count the collisions in a recorded contact log, as :func:`parse_contact_stream` does.

    Returns:
        Collision count, or ``None`` if *log_path* is missing or
        contained no parseable document.
    """
    summary = _parse_contact_stream_log(log_path)
    return None if summary is None else summary.collision_count


class TopicStreamReader:
    """Stream one ROS 2 topic to a log file for as long as the run lasts.

    One long-lived ``ros2 topic echo`` per topic replaces a subprocess per
    sample, so the sample rate follows the publisher's rather than the cost
    of DDS discovery. A fresh ``echo --once`` needs a full discovery round,
    which takes tens of seconds on a host running several stacks at once.
    The echo separates messages with a ``---`` line, or prints each as one
    line in CSV form, and :meth:`drain` returns the documents completed
    since the previous call.

    Args:
        topic: Topic to subscribe to.
        message_type: Message type passed to ``ros2 topic echo``.
        log_path: File the stream is written to.
        label: Name this reader gives itself in its own log lines.
        consequence: What a launch failure costs the run, named in the
            warning so a reader knows which verdict it lost.
        extra_args: Further ``ros2 topic echo`` flags.
        env: The environment the echo runs in, which sets the ROS domain.
            ``None`` inherits this process's.
        receive_times: Whether the echo prints each message's info, its
            receive time included, as a document of its own before the
            message. The reader then returns the two as one document.
        csv: Whether the echo prints each message as one line of
            comma-separated values, its info fields first when
            *receive_times*. Each such line is one document, and the
            echo's other lines are skipped.
        use_daemon: Whether the echo may start the ros2 daemon and query it.
            ``False`` gives it a node of its own, and its QoS comes from
            one lookup of the topic's publishers.
    """

    def __init__(
        self,
        topic: str,
        message_type: str,
        log_path: Path,
        label: str,
        consequence: str,
        extra_args: tuple[str, ...] = (),
        env: "Mapping[str, str] | None" = None,
        receive_times: bool = False,
        csv: bool = False,
        use_daemon: bool = True,
    ) -> None:
        self._topic = topic
        self._message_type = message_type
        self._log_path = Path(log_path)
        self._label = label
        self._consequence = consequence
        flags = (*extra_args, ECHO_CSV_FLAG) if csv else tuple(extra_args)
        self._extra_args = (*flags, ECHO_MESSAGE_INFO_FLAG) if receive_times else flags
        self._receive_times = receive_times
        self._csv = csv
        self._env = env
        self._qos_lookup = None if use_daemon else PublisherQosLookup(topic, env)
        self._proc: subprocess.Popen | None = None
        self._log_fh = None
        self._read_fh = None
        self._partial_line = ""
        self._document_lines: list[str] = []
        self._stopped = False
        self._exit_text: str | None = None
        # drain() and stop() can run on different threads, and only one may read the log at a time.
        self._read_lock = threading.Lock()

    @property
    def log_path(self) -> Path:
        """Absolute path of the recorded log."""
        return self._log_path

    @property
    def topic(self) -> str:
        """The topic the subscriber reads."""
        return self._topic

    @property
    def exit_text(self) -> str | None:
        """How the subscriber ended before :meth:`stop`, e.g. ``"code 1"``, or ``None``."""
        return self._exit_text

    def exit_reason(self) -> str | None:
        """Return how the subscriber ended and the last line it printed.

        Returns:
            e.g. ``'the /odom reader exited with code 1 after printing "..."'``.
            ``None`` while it runs, when it never launched, and when
            :meth:`stop` ended it.
        """
        returncode = None if self._proc is None else self._proc.poll()
        if returncode is None or (self._stopped and self._exit_text is None):
            return None
        return topic_reader_exit_text(self._topic, returncode, read_log_tail(self._log_path, 5))

    def prepare(self, wait: bool = False) -> None:
        """Start the lookup of the topic's publishers ahead of :meth:`start`, when the reader needs one.

        Args:
            wait: Whether to return only once the lookup has ended.
        """
        if self._qos_lookup is None:
            return
        self._qos_lookup.start()
        if wait:
            self._qos_lookup.echo_flags()

    def start(self) -> None:
        """Open the log file and spawn the streaming subscriber.

        A reader with a node of its own first waits for the lookup of its
        topic's publishers to end.

        Non-fatal: a launch failure logs a warning naming the consequence
        and leaves the reader inert, so :meth:`drain` yields nothing.
        """
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self._log_path, "w", encoding="utf-8")
        except OSError as exc:
            logger.warning(
                "%s: could not open %s (%s): %s",
                self._label,
                self._log_path,
                exc,
                self._consequence,
            )
            self._log_fh = None
            return

        env = subprocess_environment(self._env)
        # Line-buffered so the log is readable while the run is still going.
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            "ros2",
            "topic",
            "echo",
            self._topic,
            self._message_type,
            *self._extra_args,
        ]
        if self._qos_lookup is not None:
            # The echo's own QoS choice follows what its node saw in its spin time, 0.5 s by default.
            cmd += [NO_DAEMON_FLAG, *self._qos_lookup.echo_flags()]
        try:
            # Session leader, registered like the other sim launches, so
            # the pool's parent backstop reaps a SIGKILL'd worker's
            # subscriber instead of leaking it as a reparented process.
            self._proc = popen_session_leader(
                cmd,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=env,
            )
        except (FileNotFoundError, OSError) as exc:
            logger.warning(
                "%s: could not launch ros2 topic echo (%s): %s",
                self._label,
                exc,
                self._consequence,
            )
            self._log_fh.close()
            self._log_fh = None
            self._proc = None
            return

        logger.info(
            "%s started (PID %d, topic=%s, log=%s)",
            self._label,
            self._proc.pid,
            self._topic,
            self._log_path,
        )

    def drain(self) -> list[str]:
        """Return the message documents completed since the previous call.

        Returns:
            One entry per whole message the subscriber has written,
            oldest first. Empty while the log holds nothing new, and
            always empty for a reader that never launched or has stopped.
        """
        with self._read_lock:
            if self._stopped:
                return []
            return self._read_new_documents()

    def _read_new_documents(self) -> list[str]:
        chunk = self._read_new_content()
        if not chunk:
            return []
        buffer = self._partial_line + chunk
        lines = buffer.split("\n")
        # The final element is an incomplete line (or "" after a newline).
        self._partial_line = lines.pop()
        if self._csv:
            return [f"{line}\n" for line in lines if line[:1].isdigit()]
        documents: list[str] = []
        for line in lines:
            if line.strip() == _DOCUMENT_SEPARATOR:
                if self._document_lines and not self._holds_message_info_only():
                    documents.append("\n".join(self._document_lines) + "\n")
                    self._document_lines = []
                continue
            self._document_lines.append(line)
        return documents

    def _holds_message_info_only(self) -> bool:
        """Return whether the document being read is a message's info, which opens its message's document."""
        return self._receive_times and all(
            _RE_MESSAGE_INFO_LINE.match(line) for line in self._document_lines if line.strip()
        )

    def stop(self) -> list[str]:
        """Terminate the subscriber, close the log, and drain what is left.

        Idempotent: a second call returns nothing rather than reopening the
        log and re-reading every document it already returned.

        Returns:
            The documents completed since the previous :meth:`drain`.
        """
        if not self._end_subscriber():
            return []
        remaining = self._read_new_documents()
        self._close_read_handle()
        return remaining

    def stop_unread(self) -> None:
        """Terminate the subscriber and close the log without reading what is left in it."""
        if self._end_subscriber():
            self._close_read_handle()

    def _end_subscriber(self) -> bool:
        """Terminate the subscriber and close the log it writes, on the first call only.

        Returns:
            Whether this call stopped the reader.
        """
        with self._read_lock:
            if self._stopped:
                return False
            self._stopped = True
        if self._qos_lookup is not None:
            self._qos_lookup.close()
        if self._proc is not None:
            returncode = self._proc.poll()
            if returncode is None:
                terminate_process_group(self._proc, name=self._label, kill_timeout=2.0)
            else:
                self._exit_text = exit_status_text(returncode)
                logger.warning(
                    "%s: ros2 topic echo exited with %s before the run stopped it. Its gates read "
                    "a rosbag that recorded the topic, or become inconclusive",
                    self._label,
                    self._exit_text,
                )
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None
        return True

    def _close_read_handle(self) -> None:
        if self._read_fh is not None:
            try:
                self._read_fh.close()
            except OSError:
                pass
            self._read_fh = None

    def _read_new_content(self) -> str:
        """Return log content written since the previous read, empty when there is none."""
        if self._proc is None:
            return ""
        if self._read_fh is None:
            if not self._log_path.is_file():
                return ""
            try:
                self._read_fh = open(self._log_path, "r", encoding="utf-8", errors="replace")
            except OSError:
                return ""
        try:
            return self._read_fh.read()
        except (OSError, ValueError):
            return ""


class _ContactBagRecorder:
    """Record the contacts topic with ``ros2 bag record`` and read the bag at :meth:`stop`.

    Each bumper publishes fifty messages a simulator second, and one
    resting on the floor sends up to 11 KB in a message. A Python
    subscriber that turns each one into objects falls behind on a slow
    core, so the recorder stores the bytes as received and the bag is
    decoded after the run.

    Attributes:
        failure: Why the recording does not cover the run, as the
            collision gate's SKIP reason: the recorder exited before the
            run ended, its bag could not be read, or the recording starts
            late, lost physics steps or ends early. ``None`` while it
            covers the run or never started.
        unchecked: What the recording could not be checked for on this
            robot, or ``None`` when every check ran.
    """

    def __init__(
        self,
        topic: str,
        work_dir: Path,
        env: "Mapping[str, str] | None" = None,
    ) -> None:
        self._topic = topic
        self._env = env
        work_dir = Path(work_dir)
        self._bag_dir = work_dir / _CONTACT_BAG_DIR_NAME
        self._log_path = work_dir / CONTACTS_LOG_NAME
        self._recorder_log_path = work_dir / CONTACT_RECORDER_LOG_NAME
        self._qos_path = work_dir / _CONTACT_RECORDER_QOS_NAME
        self._proc: subprocess.Popen | None = None
        self._recorder_log_fh = None
        self.failure: str | None = None
        self.unchecked: str | None = None
        self.sensor_gap: ContactGap | None = None

    @property
    def log_path(self) -> Path:
        """Path of the contact log the bag is read into."""
        return self._log_path

    def start(self) -> None:
        """Launch the recorder.

        Non-fatal: a launch failure logs a warning and leaves the recorder
        inert, so the collision gate SKIPs.
        """
        try:
            self._bag_dir.parent.mkdir(parents=True, exist_ok=True)
            # ``ros2 bag record -o`` refuses a folder that already exists.
            shutil.rmtree(self._bag_dir, ignore_errors=True)
            self._log_path.unlink(missing_ok=True)
            self._qos_path.write_text(_contact_recorder_qos(self._topic), encoding="utf-8")
            self._recorder_log_fh = open(self._recorder_log_path, "w", encoding="utf-8")
        except OSError as exc:
            logger.warning(
                "Contact recorder: could not prepare %s (%s): collision gate will SKIP",
                self._bag_dir.parent,
                exc,
            )
            return
        cmd = [
            "ros2",
            "bag",
            "record",
            "-o",
            str(self._bag_dir),
            "-s",
            "sqlite3",
            "--qos-profile-overrides-path",
            str(self._qos_path),
            self._topic,
        ]
        try:
            # Session leader, so the pool's parent reaps a SIGKILL'd worker's
            # recorder instead of leaking it as a reparented process.
            self._proc = popen_session_leader(
                cmd,
                stdout=self._recorder_log_fh,
                stderr=subprocess.STDOUT,
                env=subprocess_environment(self._env),
            )
        except OSError as exc:
            logger.warning(
                "Contact recorder: could not launch ros2 bag record (%s): collision gate will SKIP",
                exc,
            )
            self._close_recorder_log()
            return
        logger.info(
            "Contact recorder started (PID %d, topic=%s, bag=%s)",
            self._proc.pid,
            self._topic,
            self._bag_dir,
        )

    def stop(
        self,
        start_stamp_s: float | None,
        stop_stamp_s: float | None,
        moving_actors: "Mapping[str, str] | None" = None,
    ) -> ContactStreamSummary | None:
        """Stop the recorder, read its bag into the contact log and parse it.

        Args:
            start_stamp_s: Simulator-clock time the run started at. The
                contact log holds the messages from then on. ``None`` keeps
                every message and leaves the recording's start unjudged.
            stop_stamp_s: Simulator-clock time the run ended at. ``None``
                leaves the recorder's lag at the end unjudged.
            moving_actors: The seed's moving actors by name, with their
                types, whose first contact the summary records.

        Returns:
            The stream summary, or ``None`` when the recorder never ran,
            exited on its own before the run ended, left a bag that cannot
            be read, or recorded no message of the run. An early exit or an
            unreadable bag sets :attr:`failure`. A recording that starts
            late, lost physics steps or ends early returns its summary and
            sets :attr:`failure` too, so the count it did record stays in
            the report. The bag is removed once it is read.
        """
        if self._proc is None:
            return None
        exit_code = self._proc.poll()
        if exit_code is None:
            # SIGINT is what makes ros2 bag record write out its bag.
            interrupt_process_group(self._proc, name="Contact recorder")
        else:
            terminate_process_group(self._proc, name="Contact recorder")
        self._close_recorder_log()
        try:
            messages_by_bumper = self._write_contact_log(start_stamp_s)
        except (ContactBagError, OSError) as exc:
            messages_by_bumper = None
            read_error = str(exc)
        shutil.rmtree(self._bag_dir, ignore_errors=True)
        if exit_code is not None:
            self.failure = _recorder_exit_text(exit_code, messages_by_bumper)
            logger.warning(
                "%s, so its bag covers only part of the run: collision gate will SKIP",
                self.failure,
            )
            return None
        if messages_by_bumper is None:
            self.failure = f"the contact recorder's bag could not be read ({read_error})"
            logger.warning("%s: collision gate will SKIP", self.failure)
            return None
        if messages_by_bumper:
            self.failure, self.unchecked, self.sensor_gap = _check_recording(
                messages_by_bumper, start_stamp_s, stop_stamp_s
            )
        if self.failure is not None:
            logger.warning("%s: collision gate will SKIP", self.failure)
        return _parse_contact_stream_log(self._log_path, moving_actors, holds_every_message=True)

    def stop_unread(self) -> None:
        """Kill the recorder's group and remove its bag and contact log without reading them."""
        proc, self._proc = self._proc, None
        if proc is not None:
            kill_process_group(proc, name="Contact recorder")
        self._close_recorder_log()
        shutil.rmtree(self._bag_dir, ignore_errors=True)
        # A stop that a signal cut short can leave the contact log half written.
        self._log_path.unlink(missing_ok=True)

    def _write_contact_log(self, start_stamp_s: float | None) -> dict[str, list[_RecordedMessage]]:
        """Write the bag's messages from *start_stamp_s* on to the contact log.

        Args:
            start_stamp_s: Simulator-clock time the run started at, or
                ``None`` to write every message.

        Returns:
            Each bumper's messages, those from before the start included,
            in the order the recorder took them.

        Raises:
            ContactBagError: The bag cannot be read.
            OSError: The contact log cannot be written.
        """
        messages_by_bumper: dict[str, list[_RecordedMessage]] = {}
        with open(self._log_path, "w", encoding="utf-8") as fh:
            for message in read_contact_bag(self._bag_dir):
                if start_stamp_s is None or message.stamp_s >= start_stamp_s:
                    fh.write(_contact_document(message))
                messages_by_bumper.setdefault(message.frame, []).append(_recorded_message(message))
        return messages_by_bumper

    def _close_recorder_log(self) -> None:
        if self._recorder_log_fh is None:
            return
        try:
            self._recorder_log_fh.close()
        except OSError:
            pass
        self._recorder_log_fh = None


class _StackTopicRecorder:
    """Record the topics the Nav2 silence checks read with ``ros2 bag record``, and read the bag at :meth:`stop`.

    One recorder holds every topic, so a check can tell a gap in its topic
    from one in which the recorder received nothing.

    Attributes:
        unread: Why the record covers less than the run, or ``None``.
    """

    def __init__(
        self, work_dir: Path, frames: "StackFrames", env: "Mapping[str, str] | None" = None
    ) -> None:
        self._frames = frames
        self._env = env
        self._bag_dir = Path(work_dir) / _STACK_TOPIC_BAG_DIR_NAME
        self._log_path = Path(work_dir) / STACK_TOPIC_RECORDER_LOG_NAME
        self._qos_path = Path(work_dir) / _STACK_TOPIC_RECORDER_QOS_NAME
        self._proc: subprocess.Popen | None = None
        self._log_fh = None
        self._live_bag = LiveBagReader(self._bag_dir, frames)
        self.unread: str | None = None

    def start(self) -> None:
        """Launch the recorder. A launch failure logs a warning and leaves it inert."""
        try:
            # ``ros2 bag record -o`` refuses a folder that already exists.
            shutil.rmtree(self._bag_dir, ignore_errors=True)
            self._qos_path.write_text(recorder_qos_overrides(), encoding="utf-8")
            self._log_fh = open(self._log_path, "w", encoding="utf-8")
            self._proc = popen_session_leader(
                [
                    "ros2",
                    "bag",
                    "record",
                    "-o",
                    str(self._bag_dir),
                    "-s",
                    "sqlite3",
                    "--qos-profile-overrides-path",
                    str(self._qos_path),
                    *STACK_TOPICS,
                ],
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
                env=subprocess_environment(self._env),
            )
        except OSError as exc:
            self.unread = f"the silence checks' recorder could not start ({exc})"
            logger.warning("%s: the Nav2 silence checks read nothing", self.unread)
            self._close_log()
            return
        logger.info(
            "Silence checks' recorder started (PID %d, bag=%s)", self._proc.pid, self._bag_dir
        )

    def stop(self) -> "StackTopicRecord | None":
        """Stop the recorder and return its bag, reduced, or ``None`` when it holds nothing readable.

        The bag is removed once it is read. A recorder that exited before
        the run ended keeps what it recorded and sets :attr:`unread`.
        """
        if self._proc is None:
            return None
        exit_code = self._proc.poll()
        if exit_code is None:
            # SIGINT is what makes ros2 bag record write out its bag.
            interrupt_process_group(self._proc, name="Silence checks' recorder")
        else:
            terminate_process_group(self._proc, name="Silence checks' recorder")
            self.unread = f"the silence checks' recorder exited with {exit_status_text(exit_code)}"
        self._close_log()
        record: StackTopicRecord | None = None
        try:
            record = read_stack_topic_bag(self._bag_dir, self._frames)
        except (StackTopicError, OSError) as exc:
            self.unread = f"the bag of the silence checks' recorder could not be read ({exc})"
        shutil.rmtree(self._bag_dir, ignore_errors=True)
        if self.unread is not None:
            logger.warning("%s", self.unread)
        return record

    def stop_unread(self) -> None:
        """Kill the recorder's group and remove its bag without reading it."""
        proc, self._proc = self._proc, None
        if proc is not None:
            kill_process_group(proc, name="Silence checks' recorder")
        self._close_log()
        shutil.rmtree(self._bag_dir, ignore_errors=True)

    def missing(self, clock_s: float | None) -> list[str]:
        """Name what the bag of a running recorder does not hold yet for the transform's age.

        Args:
            clock_s: The simulator clock's newest sample. ``None`` accepts
                any ``/odom`` message.

        Returns:
            Empty once the bag holds an ``/odom`` message stamped at or before
            *clock_s* and the ``map`` to ``odom`` transform, and when the
            recorder is not running or AMCL does not publish the transform.
        """
        if self._proc is None or self._proc.poll() is not None or not self._frames.broadcasts:
            return []
        return self._live_bag.missing(clock_s)

    def _close_log(self) -> None:
        if self._log_fh is None:
            return
        try:
            self._log_fh.close()
        except OSError:
            pass
        self._log_fh = None


def _contact_recorder_qos(topic: str) -> str:
    """Return the ``--qos-profile-overrides-path`` file for the recorder's queue on *topic*."""
    # Every publisher on the topic is an injected gazebo_ros_bumper, whose writer is reliable.
    return (
        f"{topic}:\n"
        "  history: keep_last\n"
        f"  depth: {_CONTACT_RECORDER_DEPTH}\n"
        "  reliability: reliable\n"
        "  durability: volatile\n"
    )


def recorder_qos_overrides() -> str:
    """Return the ``--qos-profile-overrides-path`` file for a recorder of ``/tf`` and ``/cmd_vel``."""
    # A keep-last reader on Fast DDS 2.6 can lose room in its history for good, and on Humble a
    # request adapted to the drive probe's transient-local publisher refuses Nav2's volatile one.
    return "".join(
        f"{topic}:\n  history: keep_all\n  reliability: reliable\n  durability: volatile\n"
        for topic in (TF_TOPIC, CMD_VEL_TOPIC)
    )


def _recorder_exit_text(
    exit_code: int, messages_by_bumper: "dict[str, list[_RecordedMessage]] | None"
) -> str:
    """Name how the recorder ended and how far its bag reaches."""
    ended = exit_status_text(exit_code)
    stamps = [m.stamp_s for messages in (messages_by_bumper or {}).values() for m in messages]
    if stamps:
        reached = f"at sim {max(stamps):.0f} s"
    elif messages_by_bumper is None:
        reached = "and left no readable bag"
    else:
        reached = "before its first message"
    return f"the contact recorder exited with {ended} {reached}"


class ContactGap(BaseModel):
    """A span with more physics steps between two of a bumper's contact messages than Gazebo's contact sensor keeps.

    Attributes:
        bumper: The bumper both messages came from.
        from_stamp_s: The earlier message's header stamp, in simulator-clock seconds.
        to_stamp_s: The later message's header stamp.
        steps: Physics steps between the two stamps.
        kept_steps: How many physics steps the contact sensor keeps.
        from_received_s: When the recorder took the earlier message, in
            wall-clock epoch seconds, or ``None``.
        to_received_s: When it took the later one, likewise.
    """

    model_config = ConfigDict(extra="forbid")

    bumper: str
    from_stamp_s: float
    to_stamp_s: float
    steps: int
    kept_steps: int
    from_received_s: float | None = None
    to_received_s: float | None = None


class _RecordingLoss(NamedTuple):
    """What the recording check found missing.

    Attributes:
        reason: The loss as the collision gate's SKIP reason.
        sensor_gap: The span, when no message from the bumper covers more
            steps than its contact sensor keeps and the recorder did not
            pause there, else ``None``.
        full_store: Whether the message after the span holds or reaches back
            all the steps the sensor keeps, which only a contact sensor that
            sent no message leaves.
    """

    reason: str
    sensor_gap: ContactGap | None = None
    full_store: bool = False


class _RecordedMessage(NamedTuple):
    """One recorded contact message, reduced to what the recording check reads.

    Attributes:
        stamp_s: Header stamp, in simulator-clock seconds.
        received_ns: When the recorder took it, or ``None``.
        first_step_s: The earliest physics step its states name, or
            ``None`` when they name none.
        last_step_s: The latest physics step its states name, likewise.
        steps: How many distinct physics steps its states name.
        on_floor: Whether it names at least one step, every step it names
            holds a floor state, and no step between its first and its last
            is missing.
    """

    stamp_s: float
    received_ns: int | None
    first_step_s: float | None
    last_step_s: float | None
    steps: int
    on_floor: bool


def _recorded_message(message: ContactMessage) -> _RecordedMessage:
    """Reduce *message* to what the recording check reads."""
    steps: set[float] = set()
    floor_steps: set[float] = set()
    for (first, second), pair_times in zip(message.pairs, message.pair_times):
        steps.update(pair_times)
        if _GROUND_MARKER in first or _GROUND_MARKER in second:
            floor_steps.update(pair_times)
    ordered = sorted(steps)
    on_floor = (
        bool(ordered)
        and floor_steps == steps
        and all(
            later - earlier <= _CONTACT_STEP_SLACK * PHYSICS_STEP_S
            for earlier, later in zip(ordered, ordered[1:])
        )
    )
    return _RecordedMessage(
        message.stamp_s,
        message.received_ns,
        ordered[0] if ordered else None,
        ordered[-1] if ordered else None,
        len(ordered),
        on_floor,
    )


def _check_recording(
    messages_by_bumper: dict[str, list[_RecordedMessage]],
    start_stamp_s: float | None,
    stop_stamp_s: float | None,
) -> tuple[str | None, str | None, ContactGap | None]:
    """Name what the recording does not hold of the run, and what it could not be checked for.

    Args:
        messages_by_bumper: Each bumper's recorded messages, those from
            before the start included.
        start_stamp_s: Simulator-clock time the run started at, or ``None``.
        stop_stamp_s: Simulator-clock time the run ended at, or ``None``.

    Returns:
        The first of these that applies, as the collision gate's SKIP
        reason, else ``None``: a bumper whose first message is after the
        start, the earliest loss :func:`_message_gap` names, a newest
        message that trails the end of the run by more than
        :data:`_CONTACT_RECORDER_LAG_LIMIT_S`. Then, when no bumper touches
        the floor at every physics step, what the check could not see, else
        ``None``. Last, the span when the reason is a contact sensor that
        sent no message over more steps than it keeps, else ``None``. A span
        whose next message does not hold or reach back all the steps the
        sensor keeps counts only when a bumper
        touches the floor at every physics step and none lost a message there,
        because a message lost on its way to the recorder leaves the same
        span.
    """
    windows: dict[str, list[_RecordedMessage]] = {}
    periods: dict[str, float] = {}
    for bumper in sorted(messages_by_bumper):
        messages = sorted(messages_by_bumper[bumper], key=lambda m: m.stamp_s)
        if start_stamp_s is not None and messages[0].stamp_s > start_stamp_s:
            lead_s = messages[0].stamp_s - start_stamp_s
            return (
                f"the contact recording's first message from {bumper} is {lead_s:.1f} s "
                "after the run started",
                None,
                None,
            )
        window = _run_window(messages, start_stamp_s, stop_stamp_s)
        steps = [b.stamp_s - a.stamp_s for a, b in zip(window, window[1:]) if b.stamp_s > a.stamp_s]
        if steps:
            windows[bumper] = window
            periods[bumper] = statistics.median(steps)
    unchecked = None
    if windows and not any(all(m.on_floor for m in w) for w in windows.values()):
        unchecked = (
            "no bumper touches the floor at every physics step, so the run detects lost contact "
            "messages that span less than "
            f"{_CONTACT_SENSOR_STORE_STEPS * PHYSICS_STEP_S:.2f} s only when the recorder's queue "
            "overflowed"
        )
    received = sorted(
        m.received_ns for w in windows.values() for m in w if m.received_ns is not None
    )
    fill_ns = _CONTACT_RECORDER_DEPTH / sum(1 / p for p in periods.values()) * 1e9 if periods else 0
    losses = []
    for bumper, window in windows.items():
        steady = all(m.on_floor for m in window)
        for earlier, later in zip(window, window[1:]):
            loss = _message_gap(bumper, earlier, later, periods[bumper], steady, received, fill_ns)
            if loss is not None:
                losses.append((earlier.stamp_s, loss))
                break
    if losses:
        _, loss = min(losses, key=lambda found: (found[0], found[1].reason))
        gap = loss.sensor_gap
        if gap is not None and not loss.full_store:
            period_s = max(periods.values())
            lost_on_the_way = any(
                other.sensor_gap is None
                and gap.from_stamp_s - period_s <= stamp_s <= gap.to_stamp_s
                for stamp_s, other in losses
            )
            if unchecked is not None or lost_on_the_way:
                gap = None
        return loss.reason, unchecked, gap
    newest_s = max(m.stamp_s for messages in messages_by_bumper.values() for m in messages)
    if stop_stamp_s is not None:
        lag_s = stop_stamp_s - newest_s
        if lag_s > _CONTACT_RECORDER_LAG_LIMIT_S:
            return (
                f"the contact recorder's last message is {lag_s:.1f} s before the run ended",
                unchecked,
                None,
            )
    return None, unchecked, None


def _run_window(
    messages: list[_RecordedMessage], start_stamp_s: float | None, stop_stamp_s: float | None
) -> list[_RecordedMessage]:
    """Return the messages between the start and the stop, with one more at each end."""
    stamps = [m.stamp_s for m in messages]
    first = 0 if start_stamp_s is None else max(bisect.bisect_right(stamps, start_stamp_s) - 1, 0)
    last = len(messages) if stop_stamp_s is None else bisect.bisect_left(stamps, stop_stamp_s) + 1
    return messages[first:last]


def _message_gap(
    bumper: str,
    earlier: _RecordedMessage,
    later: _RecordedMessage,
    period_s: float,
    steady: bool,
    received: list[int],
    fill_ns: float,
) -> _RecordingLoss | None:
    """Name what the recording lost between two of a bumper's messages, or ``None``.

    Args:
        bumper: The bumper both messages came from.
        earlier: The earlier message.
        later: The next message the recording holds.
        period_s: The bumper's period.
        steady: Whether the bumper touches the floor at every physics step.
        received: Every recorded message's receive time, sorted.
        fill_ns: How long the recorder's queue takes to fill at the
            bumpers' rates, in nanoseconds.

    Returns:
        The loss, or ``None`` when the recording holds every step between
        the two messages or the loss cannot be told from a skipped update.
    """
    step_s = later.stamp_s - earlier.stamp_s
    if step_s <= _CONTACT_STEP_SLACK * period_s:
        return None
    sim_steps = round(step_s / PHYSICS_STEP_S)
    steps_missing = (
        steady
        and earlier.last_step_s is not None
        and later.first_step_s is not None
        and later.first_step_s - earlier.last_step_s > _CONTACT_STEP_SLACK * PHYSICS_STEP_S
    )
    span = f"between sim {earlier.stamp_s:.2f} and {later.stamp_s:.2f} s"
    store_drop = (
        f"Gazebo's contact sensor on {bumper} dropped physics steps {span}, because "
        f"{sim_steps} steps passed between two of its updates and it buffers "
        f"{_CONTACT_SENSOR_STORE_STEPS}"
    )
    sensor_gap = ContactGap(
        bumper=bumper,
        from_stamp_s=earlier.stamp_s,
        to_stamp_s=later.stamp_s,
        steps=sim_steps,
        kept_steps=_CONTACT_SENSOR_STORE_STEPS,
        from_received_s=None if earlier.received_ns is None else earlier.received_ns / 1e9,
        to_received_s=None if later.received_ns is None else later.received_ns / 1e9,
    )
    if later.steps >= _CONTACT_SENSOR_STORE_STEPS and (
        steps_missing or sim_steps > _CONTACT_SENSOR_STORE_STEPS
    ):
        return _RecordingLoss(store_drop, sensor_gap, full_store=True)
    pause_ns = None
    if earlier.received_ns is not None and later.received_ns is not None:
        pause_ns = _longest_pause_ns(received, earlier.received_ns, later.received_ns)
    while_paused = ""
    if pause_ns is not None and pause_ns >= fill_ns:
        lost_s = step_s - 2 * period_s
        # At a real-time factor up to 1 a full queue drops at most the pause's time past its fill.
        if lost_s <= (pause_ns - fill_ns) / 1e9:
            return _RecordingLoss(
                f"the contact recorder took no message for {pause_ns / 1e9:.1f} s, so its queue "
                f"of {_CONTACT_RECORDER_DEPTH} overflowed and lost {bumper}'s messages {span}"
            )
        while_paused = f", while its recorder took no message for {pause_ns / 1e9:.1f} s"
    if steps_missing:
        if pause_ns is None:
            return _RecordingLoss(f"the contact recording lost {bumper}'s messages {span}")
        if while_paused:
            return _RecordingLoss(
                f"the contact recording lost {bumper}'s messages {span}{while_paused}"
            )
        return _RecordingLoss(
            f"the contact recording lost {bumper}'s messages {span} before its recorder took "
            f"them: the recorder's longest pause there was {pause_ns / 1e9:.2f} s, and its queue "
            f"of {_CONTACT_RECORDER_DEPTH} takes {fill_ns / 1e9:.1f} s to fill"
        )
    if sim_steps > _CONTACT_SENSOR_STORE_STEPS:
        # A message carrying a skipped update's steps reaches back the whole store.
        if (
            later.first_step_s is not None
            and round((later.stamp_s - later.first_step_s) / PHYSICS_STEP_S)
            >= _CONTACT_SENSOR_STORE_STEPS - 1
        ):
            return _RecordingLoss(store_drop, sensor_gap, full_store=True)
        return _RecordingLoss(
            f"the contact recording contains no message from {bumper} {span}{while_paused}",
            None if while_paused else sensor_gap,
        )
    return None


def _longest_pause_ns(received: list[int], from_ns: int, to_ns: int) -> int:
    """Return the longest step between sorted receive times from *from_ns* to *to_ns*."""
    inside = received[bisect.bisect_left(received, from_ns) : bisect.bisect_right(received, to_ns)]
    return max((b - a for a, b in zip(inside, inside[1:])), default=0)


class RosbagMetrics(BaseModel):
    """Higher-fidelity metrics extracted from a full-frequency rosbag.

    Populated by ``simsentry_pro.rosbag_analysis.analyze_bag`` on Pro
    runs as an **additive supplement** to :class:`MetricsSnapshot` for
    speed. Free runs leave
    :attr:`MetricsSnapshot.rosbag_metrics` as ``None`` and the
    stream values are used instead.

    Collision data is intentionally absent: collisions are sourced
    exclusively from Gazebo contact sensors, so
    there is no higher-fidelity rosbag collision signal worth tracking.

    The remaining fields mirror the collector's snapshot so gate code can
    read either source interchangeably. ``None`` floats signal that
    the underlying topic was absent from the bag (e.g. ``/odom``
    recorded but empty).

    Attributes:
        max_speed_mps: Peak linear speed from ``/odom`` twist, or
            ``None`` if the bag contained no odometry messages.
        min_lidar_range_m: Minimum valid ``/scan`` range as the lidar
            reported it, or ``None`` when the bag held no valid scan.
        speed_samples: Ordered ``(t_rel_s, speed_mps)`` pairs: t=0
            anchored at the earliest message stamp in the bag, in sim
            time, so the timeline is independent of the host's
            real-time factor. A sample the topic stream added ahead of
            the bag's own (``stream_heads``) counts below zero when it is
            older than the bag's earliest message.
        speed_track: Ordered world-frame ``(t_rel_s, x, y, yaw, speed_mps)``
            samples from ``/odom`` pose and twist, same anchor. Empty
            when the bag carried no odometry or the analyzer recorded
            no positions.
        message_counts: Per-topic message counts for traceability /
            debugging (e.g. ``{"/odom": 412, "/scan": 398}``).
        bag_duration_s: Sim-time span between the first and last
            message stamps in the bag.
        first_stamp_s: The earliest message stamp in absolute
            simulator-clock seconds, the instant every ``t_rel_s``
            counts from. ``None`` for an empty bag.
        stream_heads: Per topic stream (``odom``) whose bag series started
            after goal dispatch, the stamp of the bag's own first sample in
            absolute simulator-clock seconds. The stream's samples before
            that stamp are put ahead of the series.
    """

    model_config = ConfigDict(extra="forbid")

    max_speed_mps: float | None = None
    min_lidar_range_m: float | None = None
    speed_samples: list[tuple[float, float]] = Field(default_factory=list)
    speed_track: list[tuple[float, float, float, float, float]] = Field(default_factory=list)
    message_counts: dict[str, int] = Field(default_factory=dict)
    bag_duration_s: float = 0.0
    first_stamp_s: float | None = None
    stream_heads: dict[str, float] = Field(default_factory=dict)


def splice_stream_heads(
    rosbag: RosbagMetrics, snapshot: "MetricsSnapshot", dispatch_s: float
) -> tuple[RosbagMetrics, list[str]]:
    """Return *rosbag* with the topic stream's samples ahead of each series that started after dispatch.

    A gate reading such a series alone would miss the start of the drive, so
    the stream's samples stamped before the series' first one are put ahead of it, and the
    bag judges everything it holds.

    Args:
        rosbag: The bag's metrics.
        snapshot: The run's metrics, whose stream samples are on absolute
            simulator-clock seconds.
        dispatch_s: The simulation time the goal was sent at.

    Returns:
        The metrics with each head added, and the topic of each series that got one.
    """
    offset = rosbag.first_stamp_s or 0.0
    heads: dict[str, float] = {}
    series = rosbag.speed_samples
    if series and series[0][0] + offset > dispatch_s:
        heads["odom"] = round(series[0][0] + offset, STAMP_DECIMALS)
    if not heads:
        return rosbag, []

    def head(stream_name: str, bag: list, stream: list) -> list:
        if stream_name not in heads or not bag:
            return []
        first = bag[0][0] + offset
        return [(round(t - offset, STAMP_DECIMALS), *rest) for t, *rest in stream if t < first]

    speed_head = head("odom", rosbag.speed_samples, snapshot.speed_samples)
    updates: dict[str, object] = {
        "speed_samples": speed_head + rosbag.speed_samples,
        "speed_track": head("odom", rosbag.speed_track, snapshot.speed_track) + rosbag.speed_track,
        "stream_heads": heads,
    }
    if speed_head and rosbag.max_speed_mps is not None:
        updates["max_speed_mps"] = max(rosbag.max_speed_mps, *(v for _, v in speed_head))
    return rosbag.model_copy(update=updates), [_ODOM_TOPIC]


class MetricsSnapshot(BaseModel):
    """Accumulated telemetry from a single scenario run.

    Fields use ``None`` to signal that the corresponding topic was never
    successfully sampled (e.g. LiDAR plugin failed to load, contact
    sensor injection failed, odometry never published).

    Attributes:
        collision_count: Number of **distinct collision events**
            observed on the contacts topic. Counted as aggregate
            clear→contact transitions: when the robot goes from
            "no bumper touching anything non-ground" to "at least one
            bumper in contact", the counter increments once. A single
            physical impact that engages base_link plus both wheels
            reports 1, not 3. A bumper back in contact within
            :data:`CONTACT_MERGE_WINDOW_S` of its own release continues
            its collision. ``None`` means the recorder was
            disabled or every sample failed → gate SKIPs. ``0`` means
            the recorder ran but saw no non-ground contact.
        collision_stamps: The header stamp of the sample that started each
            counted collision, in absolute simulator-clock seconds (``None``
            for a sample without one).
        forbidden_zone_entries: Number of **distinct entry events** into
            a forbidden-zone AABB, as
            :func:`simsentry.eval.gates.count_forbidden_zone_entries`
            counts them on the world-frame track the zone gates read.
            ``None`` when no world-frame track was recorded, and
            ``None`` until the caller sets it after navigation. The
            gate counts for itself, so an unset field only leaves the
            reports without the number.
        min_clearance_m: The smallest signed separation between the
            robot's outline on its world-frame track and every body
            SimSentry put in the world, over the part of the run the gates
            judge (:mod:`simsentry.eval.world_clearance`). Below zero is an
            overlap. ``None`` until the runner judges the run, and when the
            run gives no reading (``clearance_skip_reason`` says why).
        min_clearance_stamp_s: The track sample's absolute simulator-clock
            time at ``min_clearance_m``, or ``None`` without one.
        clearance_body: The body nearest at ``min_clearance_m``, or
            ``None`` without one.
        clearance_source: The world-frame track's source tag, or ``None``
            before the run is judged.
        clearance_skip_reason: Why the run gives no clearance reading, or
            ``None``.
        clearance_samples: Ordered ``(t_s, m)`` samples, one per track
            sample in the judged window, the nearest body's separation, on
            absolute simulator-clock seconds.
        clearance_gap: The gap between two track samples that allows the
            lowest clearance, with that bound, or ``None`` without one.
        min_lidar_range_m: Minimum valid lidar range as reported, with
            nothing subtracted, or ``None`` when no valid scan was received.
        goal_reached: Whether the navigation goal was reached: the
            navigation action reported success and the recorded end
            position, when there was one, agreed. Defaults to ``False``;
            set by the caller after navigation.
        nav_reported_status: The status the navigation action itself
            reported (``"succeeded"``, ``"aborted"``, ``"canceled"``,
            ``"timeout"`` or ``"failed"``), before the run checked where
            the robot ended. ``None`` until the caller sets it after
            navigation.
        nav2_drive: What Nav2 reported about the drive: its result's
            error and the warning and error lines it logged. ``None``
            until the caller sets it after navigation.
        end_distance_to_goal_m: World-frame distance from the robot to
            the seed goal, recorded under every outcome. For a reported
            success it is measured when Nav2 sent its result, otherwise where the
            robot ended.
            ``None`` when the run recorded no world-frame track. Set by
            the caller after navigation.
        end_pose: The world-frame ``(x, y, yaw)`` the distance was read
            at; ``None`` when there was none. Set by the caller after
            navigation.
        end_pose_instant: The instant *end_pose* is the track's sample
            of. ``"nav2_result"`` when Nav2's log gave the instant of a
            reported success, ``"goal_client_return"`` when the goal
            client's return stood in for it, and ``"last_sample"`` when
            the navigation reported no success or no clock sample marks
            its end. Set by the caller after navigation.
        goal_tolerance_m: The position tolerance of Nav2's goal checker
            that a reported success was judged with, or ``None`` until
            the caller sets it after navigation.
        goal_tolerance_source: What that tolerance is, as a verdict
            names it, such as ``general_goal_checker's
            xy_goal_tolerance``. ``None`` until the caller sets it.
        end_belief_error: How far AMCL's last published pose was from
            the robot's position on that track at the pose's stamp.
            ``None`` when no pose was read after the drive or the track
            holds no sample near its stamp. Set by the caller after
            navigation.
        max_speed_mps: Peak instantaneous linear speed (m/s), or
            ``None`` if no odometry data was received.
        speed_samples: Ordered ``(t_s, speed_mps)`` samples from every
            odom message, ``t_s`` the header stamp in absolute
            simulator-clock seconds, whatever frame the odometry is in.
            The ceiling gate judges its excursions on this series.
        sample_count: Total number of successful topic samples
            (odom + scan combined).
        duration_s: Wall-clock seconds the collector was active.
        speed_track: Ordered world-frame ``(t_s, x, y, yaw, speed_mps)``
            samples from the odom stream, ``t_s`` the message header stamp
            in absolute simulator-clock seconds. Empty when ``/odom`` is
            not world-anchored on the engine (the samples would be in the
            wrong frame for a world-frame speed zone) or no odometry was
            received.
        ground_truth_speed_track: Ordered world-frame ``(t_s, x, y, yaw,
            speed_mps)`` samples of the robot's true pose, ``t_s`` in
            absolute simulator-clock seconds: the track the engine
            recorded itself, or the ground-truth topic the collector
            recorded. Empty when there is neither. Both zone gates
            prefer it over the other tracks.
        ground_truth_coverage: Span of the recorded ground-truth topic's
            samples. ``None`` when no such topic was recorded: an
            engine-recorded track follows the simulation step and is not
            judged for coverage.
        rosbag_metrics: Optional Pro-only supplement populated from the
            rosbag recording. When present, :mod:`simsentry.eval.gates`
            prefers its values over the collector's fields for speed.
            ``None`` on free runs. Collisions are **not**
            sourced from the bag (they come from contact sensors only).
        engine: Simulation engine backend the snapshot came from:
            ``"gazebo"`` (default) or ``"isaac"``. Threads engine
            provenance through to JUnit splitting and cross-engine
            comparison tooling.
        odom_coverage: Span of the ``/odom`` stream's samples.
        scan_coverage: Span of the ``/scan`` stream's samples.
        low_scan_coverage: Span of the low scan stream's samples, or
            ``None`` when the robot has no low scan.
        contact_coverage: Span of the recorded contact stream's samples.
            ``None`` when the contact log is not a continuous stream (an
            engine-written log holds baselines and transitions only), so
            its coverage cannot be judged.
        contact_coverage_by_bumper: The same span per publishing bumper.
            The collision gate is judged on these, because one bumper
            publishing keeps the pooled stream busy while another is
            silent. Empty when the contact log is not a recorded stream.
        contact_source_error: Why the contact recording does not cover
            the run, as the collision gate's SKIP reason: the recorder
            exited early, its bag could not be read, or the recording
            starts late, lost physics steps or ends early. ``None`` when it
            covers the run or was never started.
        contact_recording_unchecked: What the contact recording could not
            be checked for on this robot, or ``None`` when every check ran.
        contact_sensor_gap: The span, when ``contact_source_error`` names a
            contact sensor that sent no message over more physics steps
            than it keeps, else ``None``.
        actor_contact: The first contact between a moving actor and the
            robot, or ``None`` when there was none. A judged snapshot that
            holds one holds only the samples from before it.
        start_stamp_s: Simulator-clock time when collection started, or
            ``None`` when no clock reading was available.
        stop_stamp_s: Simulator-clock time when collection stopped,
            likewise.
    """

    model_config = ConfigDict(extra="forbid")

    collision_count: int | None = None
    collision_stamps: list[float | None] = Field(default_factory=list)
    forbidden_zone_entries: int | None = None
    min_clearance_m: float | None = None
    min_clearance_stamp_s: float | None = None
    clearance_body: str | None = None
    clearance_source: str | None = None
    clearance_skip_reason: str | None = None
    clearance_samples: list[tuple[float, float]] = Field(default_factory=list)
    clearance_gap: GapBound | None = None
    min_lidar_range_m: float | None = None
    goal_reached: bool = False
    nav_reported_status: str | None = None
    nav2_drive: Nav2DriveRecord | None = None
    end_distance_to_goal_m: float | None = None
    end_pose: tuple[float, float, float] | None = None
    end_pose_instant: EndPoseInstant = "last_sample"
    goal_tolerance_m: float | None = None
    goal_tolerance_source: str | None = None
    end_belief_error: BeliefError | None = None
    max_speed_mps: float | None = None
    speed_samples: list[tuple[float, float]] = Field(default_factory=list)
    sample_count: int = 0
    duration_s: float = 0.0
    speed_track: list[tuple[float, float, float, float, float]] = Field(default_factory=list)
    ground_truth_speed_track: list[tuple[float, float, float, float, float]] = Field(
        default_factory=list
    )
    ground_truth_coverage: SourceCoverage | None = None
    rosbag_metrics: RosbagMetrics | None = None
    engine: Literal["gazebo", "isaac"] = "gazebo"
    odom_coverage: SourceCoverage = Field(default_factory=SourceCoverage)
    scan_coverage: SourceCoverage = Field(default_factory=SourceCoverage)
    low_scan_coverage: SourceCoverage | None = None
    contact_coverage: SourceCoverage | None = None
    contact_coverage_by_bumper: dict[str, SourceCoverage] = Field(default_factory=dict)
    contact_source_error: str | None = None
    contact_recording_unchecked: str | None = None
    contact_sensor_gap: ContactGap | None = None
    actor_contact: ActorContact | None = None
    start_stamp_s: float | None = None
    stop_stamp_s: float | None = None


class FirstSamplesWait(BaseModel):
    """How the wait for every stream's first message ended.

    Attributes:
        waiting: The topic of each stream with no message when the wait ended.
        record: The wait's time on the wall clock and the simulation clock.
    """

    model_config = ConfigDict(extra="forbid")

    waiting: list[str]
    record: SimWaitRecord


class MetricsCollector:
    """Background collector that accumulates telemetry from ROS 2 topics.

    Each of ``/odom``, ``/scan`` and a robot's low scan is streamed by one
    long-lived ``ros2 topic echo`` writing into ``work_dir``. A daemon thread reads what
    they have written, so the collector sees every published message
    rather than the few a subprocess per sample has time for. On Gazebo
    the contact sensor topic is recorded by ``ros2 bag record`` and read
    at :meth:`stop`. All shared accumulators are protected by a
    :class:`threading.Lock`.

    Args:
        adapter: The :class:`~simsentry.adapters.isaac.EngineAdapter`
            backing this scenario run. :attr:`MetricsSnapshot.engine` is
            stamped from :attr:`EngineAdapter.engine_name`.
        contacts_topic: ``gazebo_msgs/ContactsState`` topic name to
            record. Mutually exclusive with
            *contacts_log_path*. ``None`` (and no *contacts_log_path*)
            disables collision tracking and leaves
            :attr:`MetricsSnapshot.collision_count` as ``None``.
        contacts_log_path: Path to a ``contacts.log`` the engine has
            already written (the Isaac PhysX recorder's output). When
            set, it is parsed directly at :meth:`stop`: no contact
            recorder subprocess is started. Mutually exclusive with
            *contacts_topic*.
        work_dir: Directory the streamed topic logs are written to.
        poll_interval_s: Seconds between successive reads of the topic
            logs. Sample rates follow the publishers, not this interval.
        world_frame_odom: Whether ``/odom`` is world-anchored on this
            engine. When ``False`` (spawn-anchored, yaw-rotated odom) the
            odom samples are in the wrong frame for a world-frame zone,
            so no ``speed_track`` is recorded. Defaults to ``True``.
        speed_track_source: Zero-argument callable returning the engine's
            recorded world-frame ``(t, x, y, speed)`` track, read and
            cleared once at :meth:`stop`. Defaults to
            ``adapter.drain_ground_truth_speed_track`` when the adapter
            ``provides_ground_truth_speed_track``, else no source.
        ground_truth_topic: ``nav_msgs/Odometry`` topic with the
            robot's world pose, streamed like ``/odom`` into the
            ground-truth track. Mutually exclusive with a
            *speed_track_source*. ``None`` records no such stream.
        sim_clock: Zero-argument callable returning the simulator clock
            in absolute seconds, or ``None`` when unknown. Read at
            :meth:`start` and :meth:`stop` so a source's silence at
            either end of the run can be judged. ``None`` leaves both
            stamps unset.
        low_scan: The robot's low scan, streamed beside ``/scan`` for its
            coverage, or ``None`` when the robot has none.
        env: The environment the topic streams and the contact recorder run
            in, which sets the ROS domain. ``None`` inherits this process's.
        moving_actors: The seed's moving actors, each name mapped to its
            type, whose first contact with the robot the snapshot records.
            ``None`` records none.
    """

    def __init__(
        self,
        adapter: "EngineAdapter",
        work_dir: Path,
        contacts_topic: str | None = None,
        contacts_log_path: Path | None = None,
        poll_interval_s: float = 0.2,
        world_frame_odom: bool = True,
        speed_track_source: "Callable[[], list[tuple[float, float, float, float, float]]] | None" = None,
        sim_clock: "Callable[[], float | None] | None" = None,
        low_scan: "LowScan | None" = None,
        ground_truth_topic: str | None = None,
        env: "Mapping[str, str] | None" = None,
        moving_actors: "Mapping[str, str] | None" = None,
    ) -> None:
        self._adapter = adapter
        self._moving_actors = dict(moving_actors or {})
        self._poll_interval_s = poll_interval_s
        self._sim_clock = sim_clock
        self._start_stamp_s: float | None = None
        self._contacts_topic = contacts_topic
        self._world_frame_odom = world_frame_odom
        if speed_track_source is None and adapter.provides_ground_truth_speed_track:
            speed_track_source = adapter.drain_ground_truth_speed_track
        if speed_track_source is not None and ground_truth_topic is not None:
            raise ValueError(
                "MetricsCollector reads the ground-truth track from a speed_track_source "
                "or a ground_truth_topic, not both"
            )
        self._speed_track_source = speed_track_source

        # Accumulators guarded by _lock.
        self._lock = threading.Lock()
        self._min_lidar_range_m: float | None = None
        self._max_speed_mps: float | None = None
        self._sample_count: int = 0
        self._odom_coverage = _CoverageTracker()
        self._scan_coverage = _CoverageTracker()
        self._scan_lost = _LostMessageCounter()
        self._scans_without_ranges: int = 0
        self._low_scan_coverage = _CoverageTracker()
        self._low_scan_lost = _LostMessageCounter()
        self._contact_coverage: SourceCoverage | None = None
        self._contact_coverage_by_bumper: dict[str, SourceCoverage] = {}
        self._contact_source_error: str | None = None
        self._contact_recording_unchecked: str | None = None
        self._contact_sensor_gap: ContactGap | None = None
        self._speed_track: list[tuple[float, float, float, float, float]] = []
        self._speed_samples: list[tuple[float, float]] = []
        self._ground_truth_track: list[tuple[float, float, float, float, float]] = []
        self._ground_truth_coverage = _CoverageTracker()

        if contacts_topic is not None and contacts_log_path is not None:
            raise ValueError(
                "MetricsCollector accepts contacts_topic (record a stream) "
                "or contacts_log_path (parse a pre-recorded log), not both"
            )
        self._contacts_log_path = contacts_log_path

        work_dir = Path(work_dir)
        self._work_dir = work_dir
        self._env = env
        self._stack_recorder: _StackTopicRecorder | None = None
        self._stack_record: StackTopicRecord | None = None
        # A relay can send late messages under old stamps, so the stack-input
        # check times the stack's inputs by when they arrived where it can.
        receive_times = echo_reports_receive_times(subprocess_environment(env))
        self._receive_times = receive_times
        use_daemon = adapter.uses_ros2_daemon
        self._use_daemon = use_daemon
        self._odom_stream = TopicStreamReader(
            _ODOM_TOPIC,
            _ODOM_TYPE,
            work_dir / ODOM_LOG_NAME,
            label="Odometry stream",
            consequence="speed and zone gates will SKIP",
            # The covariance arrays are never read and are far larger than
            # the fields that are. The scan stream keeps its arrays because
            # ``ranges`` is the one it parses.
            extra_args=("--no-arr",),
            env=env,
            receive_times=receive_times,
            use_daemon=use_daemon,
        )
        self._scan_stream = TopicStreamReader(
            SCAN_TOPIC,
            _SCAN_TYPE,
            work_dir / SCAN_LOG_NAME,
            label="Scan stream",
            consequence="the raw lidar minimum will be missing",
            # ros2 topic echo truncates an array after 128 elements, which
            # would hide most of a 360-ray scan.
            extra_args=("--full-length",),
            env=env,
            receive_times=receive_times,
            # CSV costs the echo a third to a sixth of YAML's time per scan, and a slow echo loses scans.
            csv=True,
            use_daemon=use_daemon,
        )
        self._low_scan_stream: TopicStreamReader | None = None
        if low_scan is not None:
            self._low_scan_stream = TopicStreamReader(
                low_scan.topic,
                _SCAN_TYPE,
                work_dir / LOW_SCAN_LOG_NAME,
                label="Low scan stream",
                consequence="the low scan's coverage will be missing",
                extra_args=("--full-length",),
                env=env,
                receive_times=receive_times,
                # A 3,200-ray scan in YAML outruns echo, whose queue of 5 then drops messages.
                csv=True,
                use_daemon=use_daemon,
            )
        self._ground_truth_topic = ground_truth_topic
        self._ground_truth_stream: TopicStreamReader | None = None
        if ground_truth_topic is not None:
            self._ground_truth_stream = TopicStreamReader(
                ground_truth_topic,
                _ODOM_TYPE,
                work_dir / GROUND_TRUTH_LOG_NAME,
                label="Ground-truth stream",
                consequence="zone gates will SKIP",
                extra_args=("--no-arr",),
                env=env,
                use_daemon=use_daemon,
            )

        self._contact_recorder: _ContactBagRecorder | None
        if contacts_topic is not None:
            self._contact_recorder = _ContactBagRecorder(contacts_topic, work_dir, env=env)
        else:
            self._contact_recorder = None
        self._contact_recording_started = False
        self._contact_collision_count: int | None = None
        self._contact_collision_stamps: list[float | None] = []
        self._actor_contact: ActorContact | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._t_start: float = 0.0

    def _streams(self) -> "list[TopicStreamReader]":
        streams = [self._odom_stream, self._scan_stream]
        if self._low_scan_stream is not None:
            streams.append(self._low_scan_stream)
        if self._ground_truth_stream is not None:
            streams.append(self._ground_truth_stream)
        return streams

    def prepare_streams(self, wait: bool = False) -> None:
        """Start each stream's lookup of its topic's publishers ahead of :meth:`start`.

        Args:
            wait: Whether to return only once every lookup has ended.
        """
        for stream in self._streams():
            stream.prepare()
        if wait:
            for stream in self._streams():
                stream.prepare(wait=True)

    def start_contact_recording(self) -> None:
        """Launch the contact recorder ahead of :meth:`start`, unless it already started."""
        if self._contact_recorder is not None and not self._contact_recording_started:
            self._contact_recorder.start()
        self._contact_recording_started = True

    def start(
        self,
        silence_limits: "StackInputLimits | None" = None,
        stack_frames: StackFrames | None = None,
    ) -> None:
        """Spawn the topic streams and the background collector thread.

        Launches the contact recorder too, unless
        :meth:`start_contact_recording` already did.

        Args:
            silence_limits: The navigation stack's limits on ``/odom`` and
                ``/scan``. Each stream then keeps its arrivals for
                :meth:`stack_input_arrivals`. ``None`` keeps none.
            stack_frames: The AMCL keys the Nav2 silence checks read the
                transform with. The recorder those checks read then runs
                until :meth:`stop`, for :meth:`stack_topic_record`. ``None``
                records nothing for them.

        Raises:
            RuntimeError: If the collector is already running.
        """
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("MetricsCollector is already running")
        if silence_limits is not None:
            self._odom_coverage = _CoverageTracker(silence_limits.odom_s)
            self._scan_coverage = _CoverageTracker(silence_limits.scan_s)

        # The lookups end before the start stamp is read, so the stamp stays the moment the streams start.
        self.prepare_streams(wait=True)
        self._stop_event.clear()
        self._t_start = time.monotonic()
        self._start_stamp_s = self._read_sim_clock()
        if self._speed_track_source is not None:
            # Samples the engine recorded before this point belong to
            # setup (preflight nudge, localization), not to the run.
            try:
                self._speed_track_source()
            except Exception as exc:
                logger.debug("Could not clear the ground-truth speed track at start (%s)", exc)
        for stream in self._streams():
            stream.start()
        self.start_contact_recording()
        if stack_frames is not None:
            self._stack_recorder = _StackTopicRecorder(self._work_dir, stack_frames, env=self._env)
            self._stack_recorder.start()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="simsentry-metrics-collector",
            daemon=True,
        )
        self._thread.start()
        logger.info("MetricsCollector started (read interval %.3fs)", self._poll_interval_s)

    def stop(self) -> MetricsSnapshot:
        """Signal the collector thread to stop and return accumulated metrics.

        Waits up to 5 s for the thread to finish. When it is still running
        after that, the documents the streams still hold are left unread and
        a warning counts them.

        Returns:
            A :class:`MetricsSnapshot` with all accumulated values.
        """
        stop_stamp_s = self._read_sim_clock()
        self._stop_event.set()
        thread_running = False
        if self._thread is not None:
            self._thread.join(timeout=_COLLECTOR_JOIN_TIMEOUT_S)
            thread_running = self._thread.is_alive()

        if thread_running:
            # A second thread must not read a stream the poll thread may still be reading.
            self._stop_streams_unfolded()
        else:
            self._record_odom_documents(self._odom_stream.stop())
            self._record_scan_documents(self._scan_stream.stop())
            if self._low_scan_stream is not None:
                self._record_low_scan_documents(self._low_scan_stream.stop())
            if self._ground_truth_stream is not None:
                self._record_ground_truth_documents(self._ground_truth_stream.stop())

        if self._stack_recorder is not None:
            self._stack_record = self._stack_recorder.stop()

        if self._contact_recorder is not None:
            summary = self._contact_recorder.stop(
                self._start_stamp_s, stop_stamp_s, self._moving_actors
            )
            self._contact_collision_count = None if summary is None else summary.collision_count
            self._contact_collision_stamps = [] if summary is None else summary.collision_stamps
            self._contact_coverage = SourceCoverage() if summary is None else summary.coverage
            self._contact_coverage_by_bumper = {} if summary is None else summary.coverage_by_bumper
            self._contact_source_error = self._contact_recorder.failure
            self._contact_recording_unchecked = self._contact_recorder.unchecked
            self._contact_sensor_gap = self._contact_recorder.sensor_gap
            self._actor_contact = None if summary is None else summary.actor_contact
        elif self._contacts_log_path is not None:
            summary = _parse_contact_stream_log(self._contacts_log_path, self._moving_actors)
            self._contact_collision_count = None if summary is None else summary.collision_count
            self._contact_collision_stamps = [] if summary is None else summary.collision_stamps
            self._actor_contact = None if summary is None else summary.actor_contact

        duration = time.monotonic() - self._t_start

        with self._lock:
            ground_truth_speed_track = list(self._ground_truth_track)
        if self._speed_track_source is not None:
            try:
                ground_truth_speed_track = [tuple(s) for s in self._speed_track_source()]
            except Exception as exc:
                logger.warning(
                    "Ground-truth speed track unavailable (%s): the speed-zone gate "
                    "falls back to the odometry stream",
                    exc,
                )
        if stop_stamp_s is not None:
            # The track keeps growing while the streams above stop, so it ends at the stop stamp.
            ground_truth_speed_track = [s for s in ground_truth_speed_track if s[0] <= stop_stamp_s]

        with self._lock:
            scans_lost = self._scan_lost.count()
            self._warn_of_scan_losses(scans_lost)
            snapshot = MetricsSnapshot(
                collision_count=self._contact_collision_count,
                collision_stamps=list(self._contact_collision_stamps),
                min_lidar_range_m=self._min_lidar_range_m,
                max_speed_mps=self._max_speed_mps,
                speed_samples=list(self._speed_samples),
                sample_count=self._sample_count,
                duration_s=round(duration, 3),
                speed_track=list(self._speed_track),
                ground_truth_speed_track=ground_truth_speed_track,
                ground_truth_coverage=(
                    None
                    if self._ground_truth_stream is None
                    else self._ground_truth_coverage.snapshot(self._ground_truth_stream.exit_text)
                ),
                engine=self._adapter.engine_name,
                odom_coverage=self._odom_coverage.snapshot(self._odom_stream.exit_text),
                scan_coverage=self._scan_coverage.snapshot(self._scan_stream.exit_text, scans_lost),
                low_scan_coverage=(
                    None
                    if self._low_scan_stream is None
                    else self._low_scan_coverage.snapshot(
                        self._low_scan_stream.exit_text, self._low_scan_lost.count()
                    )
                ),
                contact_coverage=self._contact_coverage,
                contact_coverage_by_bumper=dict(self._contact_coverage_by_bumper),
                contact_source_error=self._contact_source_error,
                contact_recording_unchecked=self._contact_recording_unchecked,
                contact_sensor_gap=self._contact_sensor_gap,
                actor_contact=self._actor_contact,
                start_stamp_s=self._start_stamp_s,
                stop_stamp_s=stop_stamp_s,
            )

        logger.info(
            "MetricsCollector stopped, %d samples in %.1f s",
            snapshot.sample_count,
            snapshot.duration_s,
        )
        return snapshot

    def stop_unread(self) -> None:
        """Stop every stream and recorder without reading what they recorded."""
        self._stop_event.set()
        for stream in self._streams():
            stream.stop_unread()
        if self._contact_recorder is not None:
            self._contact_recorder.stop_unread()
        if self._stack_recorder is not None:
            self._stack_recorder.stop_unread()
        logger.info("MetricsCollector stopped without reading what it recorded")

    def stack_topic_record(self) -> tuple[StackTopicRecord | None, str | None]:
        """Return what the silence checks' recorder kept, read at :meth:`stop`.

        Returns:
            The record, or ``None`` when nothing was recorded or read, and why
            it covers less than the run, or ``None`` when it covers the run.
        """
        if self._stack_recorder is None:
            return None, "the run recorded no topics for the Nav2 silence checks"
        return self._stack_record, self._stack_recorder.unread

    def stack_recorder_missing(self, clock_s: float | None) -> list[str]:
        """Name what the silence checks' recorder does not hold yet for the transform's age.

        Args:
            clock_s: The simulator clock's newest sample. ``None`` accepts
                any ``/odom`` message.

        Returns:
            Empty once its bag holds an ``/odom`` message stamped at or before
            *clock_s* and the ``map`` to ``odom`` transform, and when no
            recorder runs or AMCL does not publish the transform.
        """
        return [] if self._stack_recorder is None else self._stack_recorder.missing(clock_s)

    def stack_input_arrivals(self) -> dict[str, list[StreamArrival]]:
        """Return each stamped ``/odom`` and ``/scan`` message in the order it arrived.

        Returns:
            The arrivals keyed by topic. A stream started with no silence
            limit keeps none.
        """
        with self._lock:
            return {
                _ODOM_TOPIC: list(self._odom_coverage.arrivals),
                SCAN_TOPIC: list(self._scan_coverage.arrivals),
            }

    def streams_without_sample(self) -> list[str]:
        """Return the topic of each stream that has recorded no message yet.

        A message counts once the read thread has parsed it, at most one read
        interval after the stream wrote it.
        """
        with self._lock:
            waiting = [
                topic
                for topic, tracker in (
                    (_ODOM_TOPIC, self._odom_coverage),
                    (SCAN_TOPIC, self._scan_coverage),
                )
                if tracker.samples == 0
            ]
            if self._ground_truth_topic is not None and self._ground_truth_coverage.samples == 0:
                waiting.append(self._ground_truth_topic)
        return waiting

    def reader_exits(self, topics: Iterable[str]) -> list[str]:
        """Return how each stream reader of *topics* that has exited ended.

        Args:
            topics: The topics to ask about, e.g. ``["/odom", "/scan"]``.

        Returns:
            One text per exited reader, in the order of *topics*, e.g.
            ``'the /odom reader exited with code 1 after printing "..."'``.
        """
        by_topic = {stream.topic: stream for stream in self._streams()}
        reasons = (by_topic[topic].exit_reason() for topic in topics if topic in by_topic)
        return [reason for reason in reasons if reason is not None]

    def start_clock_control(self) -> ControlReader:
        """Start a second reader of the clock in the streams' environment and return it."""
        return ClockControlReader(self._env, use_daemon=self._use_daemon)

    def wait_for_first_samples(
        self,
        timeout_s: float,
        also_waiting: "Callable[[], list[str]] | None" = None,
        progress: SimProgress | None = None,
        start_control: "Callable[[], ControlReader | None] | None" = None,
    ) -> FirstSamplesWait:
        """Block until every stream has recorded a message on a clock that moves, or until *timeout_s* has passed.

        The wait also holds until the simulation clock has moved since it
        began, so no goal goes out on a clock that stands still.

        Args:
            timeout_s: Seconds to wait, on the wall clock and on the simulation
                clock.
            also_waiting: Names the other recorders the wait also gives time
                to, e.g. a rosbag not yet subscribed to a topic. ``None`` adds
                none.
            progress: The simulator's progress, or ``None`` when nothing
                reads it. The wait then follows the wall clock alone and
                does not wait for the clock to move.
            start_control: Starts the wait's second reader once *timeout_s*
                has passed, or returns ``None`` when the streams still
                missing need none. ``None`` ends the wait at *timeout_s*.

        Returns:
            The streams with no message when the wait ended, leaving out what
            *also_waiting* names, and the wait's record.
        """
        others_deadline = time.monotonic() + timeout_s
        clock_readings: list[float] = []

        def clock_moved() -> bool:
            sim_now = None if progress is None else progress.sim_now_s()
            if sim_now is None:
                return True
            if not clock_readings or sim_now != clock_readings[-1]:
                clock_readings.append(sim_now)
            return len(clock_readings) > 1

        def every_recorder_started() -> bool:
            moved = clock_moved()
            if self.streams_without_sample() or not moved:
                return False
            others = [] if also_waiting is None else also_waiting()
            # A subscription needs no simulator step, so the other recorders keep the wall limit.
            return not others or time.monotonic() >= others_deadline

        record = wait_on_simulator(
            every_recorder_started,
            timeout_s,
            progress,
            what="the topic streams' first messages and a moving clock",
            start_control=start_control,
        )
        return FirstSamplesWait(waiting=self.streams_without_sample(), record=record)

    def _stop_streams_unfolded(self) -> None:
        """Stop the topic streams without folding what they still hold into the metrics, and warn how much."""
        streams = [("odometry", self._odom_stream), ("scan", self._scan_stream)]
        if self._low_scan_stream is not None:
            streams.append(("low scan", self._low_scan_stream))
        if self._ground_truth_stream is not None:
            streams.append(("ground-truth", self._ground_truth_stream))
        unread = [f"{len(stream.stop())} {name}" for name, stream in streams]
        logger.warning(
            "Metrics collector thread did not exit within %g s, so %s and %s documents at "
            "the end of the run are left unread",
            _COLLECTOR_JOIN_TIMEOUT_S,
            ", ".join(unread[:-1]),
            unread[-1],
        )

    def _poll_loop(self) -> None:
        """Read whatever the topic streams have written until stopped."""
        while not self._stop_event.is_set():
            self._drain_topic_streams()
            self._stop_event.wait(timeout=self._poll_interval_s)
        self._drain_topic_streams()

    def _drain_topic_streams(self) -> None:
        """Fold every message the odom and scan streams have written into the accumulators."""
        self._record_odom_documents(self._odom_stream.drain())
        self._record_scan_documents(self._scan_stream.drain())
        if self._low_scan_stream is not None:
            self._record_low_scan_documents(self._low_scan_stream.drain())
        if self._ground_truth_stream is not None:
            self._record_ground_truth_documents(self._ground_truth_stream.drain())

    def _record_odom_documents(self, documents: list[str]) -> None:
        """Accumulate the position, speed and coverage of each parseable odom document."""
        samples = [
            (sample, received_timestamp_s(document))
            for sample, document in ((parse_odom_document(d), d) for d in documents)
            if sample is not None
        ]
        if not samples:
            return
        with self._lock:
            for (t_sample, x, y, yaw, speed), received_s in samples:
                self._sample_count += 1
                self._odom_coverage.add(t_sample, received_s)
                # Zone limits are world-frame; a spawn-anchored odom
                # sample would be judged in the wrong frame.
                if self._world_frame_odom:
                    self._speed_track.append((t_sample, x, y, yaw, speed))
                self._speed_samples.append((t_sample, speed))
                if self._max_speed_mps is None or speed > self._max_speed_mps:
                    self._max_speed_mps = speed

    def _record_ground_truth_documents(self, documents: list[str]) -> None:
        """Accumulate the pose, speed and coverage of each parseable ground-truth document."""
        samples = [
            sample
            for sample in (parse_odom_document(document) for document in documents)
            if sample is not None
        ]
        with self._lock:
            for sample in samples:
                self._ground_truth_coverage.add(sample[0])
                self._ground_truth_track.append(sample)

    def _record_scan_documents(self, lines: list[str]) -> None:
        """Accumulate the minimum range, the coverage and the lost-message count of each scan line."""
        scans = [
            (
                scan,
                None if scan.ranges is None else nearest_valid_range_m(scan.ranges, scan.range_min),
            )
            for scan in (parse_scan_line(line, self._receive_times) for line in lines)
            if scan is not None
        ]
        if not scans:
            return
        with self._lock:
            for scan, min_range in scans:
                self._sample_count += 1
                seconds, nanoseconds = divmod(scan.stamp_ns, 1_000_000_000)
                self._scan_coverage.add(
                    round(seconds + nanoseconds / 1e9, STAMP_DECIMALS), scan.received_s
                )
                self._scan_lost.add(scan.stamp_ns, scan.sequence, scan.frame_id)
                if scan.ranges is None:
                    self._scans_without_ranges += 1
                if min_range is not None and (
                    self._min_lidar_range_m is None or min_range < self._min_lidar_range_m
                ):
                    self._min_lidar_range_m = min_range

    def _record_low_scan_documents(self, documents: list[str]) -> None:
        """Accumulate the coverage and the loss count of each low scan line."""
        scans = [
            scan
            for scan in (parse_scan_line(line, self._receive_times) for line in documents)
            if scan is not None
        ]
        with self._lock:
            for scan in scans:
                self._sample_count += 1
                seconds, nanoseconds = divmod(scan.stamp_ns, 1_000_000_000)
                self._low_scan_coverage.add(
                    round(seconds + nanoseconds / 1e9, STAMP_DECIMALS), scan.received_s
                )
                self._low_scan_lost.add(scan.stamp_ns, scan.sequence, scan.frame_id)

    def _warn_of_scan_losses(
        self, scans_lost: "tuple[int | None, LostMessagesSource | None]"
    ) -> None:
        """Log the scans the stream did not record and the scans that gave no ranges."""
        lost, source = scans_lost
        if lost:
            logger.warning(
                "Scan stream: %d %s %s missing between the %d recorded, counted from %s. "
                "The raw lidar minimum covers the recorded ones",
                lost,
                SCAN_TOPIC,
                "message is" if lost == 1 else "messages are",
                self._scan_coverage.samples,
                "the publisher's sequence numbers"
                if source == "sequence_numbers"
                else "the steps between their stamps",
            )
        if self._scans_without_ranges:
            logger.warning(
                "Scan stream: %d of %d %s messages gave no lidar minimum, because their ranges "
                "could not be told from their intensities",
                self._scans_without_ranges,
                self._scan_coverage.samples,
                SCAN_TOPIC,
            )

    def _read_sim_clock(self) -> float | None:
        if self._sim_clock is None:
            return None
        try:
            return self._sim_clock()
        except Exception as exc:
            logger.debug("Sim clock read failed (%s)", exc)
            return None


def collect_metrics_during_nav(
    adapter: "EngineAdapter",
    work_dir: Path,
    nav_callable: Callable[..., dict],
    nav_args: dict,
) -> tuple[dict, MetricsSnapshot]:
    """Run metrics collection in parallel with a blocking navigation call.

    Creates a :class:`MetricsCollector`, starts it, calls the navigation
    function (which blocks until the robot reaches its goal or times
    out), then stops the collector and returns both results.

    Args:
        adapter: Engine adapter forwarded to :class:`MetricsCollector`
            for engine stamping and the ground-truth speed track.
        work_dir: Directory the streamed topic logs are written to.
        nav_callable: A callable (typically
            :func:`simsentry.adapters.nav2.send_nav_goal`) that blocks
            until navigation completes and returns a result dict.
        nav_args: Keyword arguments forwarded to *nav_callable*.

    Returns:
        A ``(nav_result, metrics_snapshot)`` tuple.
    """
    collector = MetricsCollector(adapter=adapter, work_dir=work_dir)
    collector.start()

    try:
        nav_result: dict = nav_callable(**nav_args)
    finally:
        snapshot = collector.stop()

    return nav_result, snapshot
