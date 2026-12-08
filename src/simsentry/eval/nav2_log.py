# SPDX-License-Identifier: MIT
"""What Nav2 reported about a drive: its result's error and the lines it logged.

A goal Nav2 aborts ends with ``Goal failed``, which says nothing about why.
The reason is in the lines Nav2 logged at WARN or ERROR while the robot
drove: a controller that made no progress, a recovery that a collision
check stopped, a planner that found no path. The record keeps each distinct
line once, with how often it was logged, so a report can list them beside
the verdict. On Jazzy the navigation result also holds an error code and a
message, which the record keeps where the goal client printed them. For a
Nav2 that fails before the drive, the module reads the first error line it
logged, and whether an error line before a bringup abort names a resource
limit of the host. It also reads whether Nav2's log shows a transform that
stopped updating during the drive, and whether a lifecycle manager shut its
nodes down because a heartbeat was missing. For a container that died, it
reads launch's death line and the signal GraphicsMagick's handler caught.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from simsentry.adapters.process_group import exit_status_text, strip_color_codes

# bt_navigator logs this when it starts a NavigateToPose goal, on Humble and
# Jazzy. A goal whose response failed to send is dropped before it starts.
GOAL_START_MARKER: str = "Begin navigating"

MAX_DRIVE_LOG_LINES: int = 12
"""Most distinct lines a record keeps, in the order Nav2 first logged them."""

# Longer than any line Nav2 logs, so only a line from a plugin that prints
# unbounded text is cut.
_MAX_LINE_CHARS: int = 300

_LOG_LINE_RE = re.compile(
    r"\[(?P<level>WARN|ERROR|FATAL)\]\s+\[(?P<stamp>[\d.]+)\]\s+\[(?P<node>[^\]]+)\]:\s*(?P<message>.*)"
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

# Lines that never say why a drive failed: the abort's own echo, a notice
# every goal prints and a timing line most passing drives print as well. So
# are the second line of a stale-transform warning, which holds only its
# timestamps, and a filter mask delivered again.
_NOISE_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"^Goal failed$",
        r"\] Aborting handle\.$",
        r"loop missed its desired rate",
        r"^Behavior Tree tick rate \S+ was exceeded",
        r"^No goal checker was specified",
        r"^No progress checker was specified",
        r"^Data time: ",
        r"New filter mask arrived",
    )
)

# DWB logs this pair each time a plan pose is newer than the latest transform
# its buffer holds.
_STALE_TRANSFORM_RE = re.compile(
    r"\[tf_help\]: (?P<line>Transform data too old when converting from \S+ to \S+)"
)
_TRANSFORM_TIME_RE = re.compile(
    r"\[tf_help\]: Data time: .*Transform time: (?P<sec>\d+)s (?P<nsec>\d+)ns"
)
# The behavior server logs this pair when the footprint the local costmap last
# published is older than the oldest transform the behavior server's buffer holds.
_FOOTPRINT_LOOKUP_RE = re.compile(
    r"\[transformPoseInTargetFrame\]: Extrapolation Error looking up target frame: "
    r"Lookup would require extrapolation into the past\.\s+Requested time (?P<stamp>[\d.]+) "
)
_FOOTPRINT_MISSING_RE = re.compile(
    r"\[behavior_server\]: (?P<line>Current footprint not available)"
)
# The controller logs this when no pose in the first part of the plan is near
# the robot. A planner whose buffer stopped keeps planning from where the robot
# was, so the line repeats with no stale transform in the controller's own buffer.
_PLAN_FAR_RE = re.compile(r"\]: (?P<line>Resulting plan has 0 poses in it)")

# bt_navigator logs this when its tree ends a navigation.
_GOAL_FAILED = "Goal failed"
_GOAL_RESULT_RE = re.compile(
    r"\[(?P<stamp>[\d.]+)\]\s+\[(?:[^\]\s]+\.)?bt_navigator\]:\s*"
    r"Goal (?P<result>succeeded|failed|canceled)\s*$"
)
# An action server logs this when it aborts a goal, so its own reason, not a
# server timeout before it, failed the behavior tree node.
_SERVER_ABORT_RE = re.compile(r"^\[\S+\] \[ActionServer\] Aborting handle\.$")
# The behavior tree logs these when a server misses its acknowledgment window
# (default_server_timeout), for an action goal and for a service call.
_SERVER_TIMEOUT_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Timed out while waiting for action server to acknowledge goal request for \S+$"),
    re.compile(r"^Node timed out while executing service call to \S+\.$"),
)

FROZEN_TRANSFORM_MIN_LINES: int = 10
"""Fewest DWB stale-transform lines against one stamp that mark a buffer as stopped."""

FROZEN_FOOTPRINT_MIN_LINES: int = 2
"""Fewest footprint lookups against one footprint stamp that mark a buffer as stopped."""

FROZEN_PLAN_MIN_LINES: int = 50
"""Fewest controller lines with no plan pose near the robot that mark a buffer as stopped."""

# rclcpp_lifecycle logs this before the line that holds the exception's own text.
_TRANSITION_EXCEPTION_RE = re.compile(r"^Caught exception in callback for transition \d+$")

# A lifecycle manager logs this when a node it manages fails to configure or
# activate, on Humble and Jazzy, and it never tries the bringup again.
BRINGUP_ABORT_MARKER: str = "Aborting bringup"

# What a thread, memory or file limit leaves in the exception text rclcpp logs:
# glibc's strerror for EAGAIN, ENOMEM and EMFILE, and std::bad_alloc's what().
_RESOURCE_FAILURE_TEXTS: tuple[str, ...] = (
    "Resource temporarily unavailable",
    "Cannot allocate memory",
    "Too many open files",
    "std::bad_alloc",
)

# A lifecycle manager logs this when a node it manages has sent no bond heartbeat
# for bond_timeout, on Humble and Jazzy, and then resets every node it manages.
_HEARTBEAT_LOST_RE = re.compile(
    r"^CRITICAL FAILURE: SERVER (?P<node>\S+) IS DOWN after not receiving a heartbeat "
    r"for (?P<timeout_ms>\d+) ms\."
)

# The navigation stack's own report of an input it stopped trusting: the
# Jazzy collision monitor's late or untransformable source, and DWB's map
# transform that stopped advancing on Humble.
_STALE_INPUT_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\[\S+\]: Latest source and current collision monitor node timestamps differ on "
        r"[\d.]+ seconds\. Ignoring the source\.$"
    ),
    re.compile(r"^Robot to stop due to invalid source\."),
    re.compile(r"^Transform data too old when converting from \S+ to \S+"),
)
_COLLISION_MONITOR_ACTIVATING_RE = re.compile(r"\[(?:\S+\.)?collision_monitor\]: Activating\s*$")

# launch logs this for a child that ended with a nonzero status, on Humble and
# Jazzy, with asyncio's return code, which is negative for a signal.
_PROCESS_DIED_RE = re.compile(
    r"^\[ERROR\]\s+\[(?P<tag>(?P<process>\S+?)-\d+)\]:\s*process has died "
    r"\[pid (?P<pid>\d+), exit code (?P<exit_code>-?\d+)"
)

# launch logs this for an exception that ends it, on Humble and Jazzy, with no ROS stamp.
_LAUNCH_EXCEPTION_RE = re.compile(
    r"^\[ERROR\]\s+\[launch\]:\s*Caught exception in launch \(see debug for traceback\):"
    r"\s*(?P<text>.*)$"
)

# GraphicsMagick installs a process-wide handler on SIGQUIT, SIGABRT, SIGFPE, SIGBUS
# and SIGSEGV when Nav2's map server initializes it. The handler prints this for
# such a signal in any thread of the process, then calls abort(), so the process
# dies of SIGABRT.
_MAGICK_ABORT_RE = re.compile(
    r"^\[(?P<tag>\S+?-\d+)\]\s+Magick: abort due to signal \d+ \((?P<signal>SIG[A-Z0-9]+)\)"
)

_RESULT_MARKER: str = "Result:"
_ERROR_CODE_RE = re.compile(r"^\s*error_code:\s*(\d+)\s*$", re.MULTILINE)
_ERROR_MSG_RE = re.compile(r"^\s*error_msg:[ \t]*(.*?)\s*$", re.MULTILINE)


class Nav2LogLine(BaseModel):
    """One distinct warning or error line Nav2 logged during the drive.

    Attributes:
        text: The node and message, as first logged.
        count: How many times the line was logged, counting lines that
            differ only in their numbers as the same line.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    count: int

    def describe(self) -> str:
        """Return the report line: the text, and how many times when more than once."""
        return self.text if self.count == 1 else f"{self.text} ({self.count} times)"


class Nav2DriveRecord(BaseModel):
    """What Nav2 reported about the drive: its result's error and the lines it logged.

    Attributes:
        error_code: The navigation result's ``error_code`` as the goal
            client printed it, or ``None`` when the result has none, as on
            Humble.
        error_msg: The result's ``error_msg``, or ``None`` likewise.
        log_lines: The distinct WARN, ERROR and FATAL lines Nav2 logged
            after it began navigating, in the order first logged, without
            the lines that never say why a drive failed. At most
            :data:`MAX_DRIVE_LOG_LINES`.
        lines_left_out: How many more distinct lines the log held past
            that limit.
    """

    model_config = ConfigDict(extra="forbid")

    error_code: int | None = None
    error_msg: str | None = None
    log_lines: list[Nav2LogLine] = Field(default_factory=list)
    lines_left_out: int = 0

    def describe_result(self, rep: int | None = None) -> str | None:
        """Return the report line for Nav2's result error, or ``None`` when it set none.

        Args:
            rep: The rep whose drive the record holds, named in the line, or
                ``None`` to name no rep.
        """
        if not self.error_code and not self.error_msg:
            return None
        whose = "Nav2's result" if rep is None else f"Nav2's result in rep {rep}"
        line = f"{whose}: error code {self.error_code or 0}"
        return f"{line} ({self.error_msg})" if self.error_msg else line

    def describe_left_out(self) -> str | None:
        """Return the report line counting the lines past the limit, or ``None`` when none were."""
        if self.lines_left_out == 1:
            return "1 more distinct line is in the log"
        if self.lines_left_out:
            return f"{self.lines_left_out} more distinct lines are in the log"
        return None

    def describe_lines(self) -> list[str]:
        """Return one report line per distinct log line, then how many were left out."""
        lines = [line.describe() for line in self.log_lines]
        left_out = self.describe_left_out()
        return lines if left_out is None else [*lines, left_out]


def _result_error(client_output: str) -> tuple[int | None, str | None]:
    """Return the ``error_code`` and ``error_msg`` the goal client printed under its result."""
    start = client_output.find(_RESULT_MARKER)
    if start < 0:
        return None, None
    result = client_output[start:]
    code_match = _ERROR_CODE_RE.search(result)
    msg_match = _ERROR_MSG_RE.search(result)
    error_code = int(code_match.group(1)) if code_match else None
    error_msg = None
    if msg_match:
        raw = msg_match.group(1)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = raw
        error_msg = "" if value is None else str(value)
    return error_code, error_msg


def _drive_log_lines(log_path: Path) -> tuple[list[Nav2LogLine], int]:
    """Return the distinct drive lines of *log_path* and how many were past the limit."""
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return [], 0
    start = text.find(GOAL_START_MARKER)
    if start < 0:
        return [], 0
    counts: dict[str, int] = {}
    first_text: dict[str, str] = {}
    for raw in text[start:].splitlines():
        match = _LOG_LINE_RE.search(raw)
        if match is None:
            continue
        node, message = match["node"], match["message"].strip()
        if any(noise.search(message) for noise in _NOISE_RES):
            continue
        key = f"{node}: {_NUMBER_RE.sub('#', message)}"
        if key not in counts:
            counts[key] = 0
            first_text[key] = f"{node}: {message}"[:_MAX_LINE_CHARS]
        counts[key] += 1
    kept = list(counts)[:MAX_DRIVE_LOG_LINES]
    lines = [Nav2LogLine(text=first_text[key], count=counts[key]) for key in kept]
    return lines, len(counts) - len(kept)


def read_nav2_drive(log_path: Path, client_output: str) -> Nav2DriveRecord:
    """Read what Nav2 reported about the drive from its log and the goal client's output.

    Args:
        log_path: Nav2's container log.
        client_output: What the goal action client printed.

    Returns:
        The record. Its lines are empty when the log is missing or shows no
        goal started, and its error fields are ``None`` when the client
        printed no result error.
    """
    error_code, error_msg = _result_error(client_output)
    lines, left_out = _drive_log_lines(log_path)
    return Nav2DriveRecord(
        error_code=error_code,
        error_msg=error_msg,
        log_lines=lines,
        lines_left_out=left_out,
    )


FreezeShape = Literal["stale_transform", "stale_footprint", "plan_far_from_robot"]


class FrozenTransform(BaseModel):
    """What Nav2's log shows of a transform that stopped updating during the drive.

    Attributes:
        shape: Which lines show it: DWB's stale transform, the behavior
            server's stale footprint, or the controller's plans that no longer
            pass near the robot.
        line: The Nav2 line that shows it, e.g. ``"Transform data too old
            when converting from map to odom"``.
        stamp_s: The stamp the transform stopped at, in seconds of sim time,
            or ``None`` when the line names no stamp.
        count: How many times Nav2 logged the line, against that stamp when
            the line names one.
    """

    model_config = ConfigDict(extra="forbid")

    shape: FreezeShape
    line: str
    stamp_s: float | None
    count: int

    @model_validator(mode="after")
    def _stamp_matches_shape(self) -> "FrozenTransform":
        if (self.stamp_s is None) != (self.shape == "plan_far_from_robot"):
            raise ValueError("stamp_s is set exactly when the shape names a stamp")
        return self

    def describe(self) -> str:
        """Return what the log shows, as sentences without a closing period."""
        logged = f"Nav2 logged '{self.line}' {self.count} times"
        if self.shape == "plan_far_from_robot":
            return (
                "Nav2's plans stopped passing near the robot, as they do when a planner's "
                f"transform buffer stops and it keeps planning from where the robot was. {logged}"
            )
        what = "a transform" if self.shape == "stale_transform" else "the robot footprint"
        return (
            f"{what} Nav2 reads stopped updating at sim time {self.stamp_s:.1f} s. "
            f"{logged} against that stamp"
        )


def find_frozen_transform(log_path: Path) -> FrozenTransform | None:
    """Return what Nav2's log shows of a transform that stopped updating during the drive.

    Once a buffer takes no more transforms, every later line names the same
    stamp. DWB names it in each stale-transform line once it has a plan. The
    behavior server names it through the footprint the local costmap last
    published, when the planner never gave DWB a plan. A buffer that falls
    behind for a moment is named a few times before its stamp moves on. A
    planner whose buffer stopped shows no stamp: the controller finds no pose
    of the plan near the robot, again and again.

    Args:
        log_path: Nav2's container log.

    Returns:
        The stamp named most often after Nav2 began navigating, when DWB
        named it at least :data:`FROZEN_TRANSFORM_MIN_LINES` times or the
        footprint lookups at least :data:`FROZEN_FOOTPRINT_MIN_LINES` times.
        Otherwise the controller's lines with no plan pose near the robot,
        when it logged at least :data:`FROZEN_PLAN_MIN_LINES`. ``None`` when the log
        is missing, shows no goal started, or holds fewer.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    start = text.find(GOAL_START_MARKER)
    if start < 0:
        return None
    stale_line: str | None = None
    footprint_stamp: float | None = None
    stale_counts: dict[tuple[str, float], int] = {}
    footprint_counts: dict[tuple[str, float], int] = {}
    plan_far_line: str | None = None
    plan_far_count = 0
    for raw in text[start:].splitlines():
        stale = _STALE_TRANSFORM_RE.search(raw)
        if stale is not None:
            stale_line = stale["line"]
            continue
        stamp = _TRANSFORM_TIME_RE.search(raw)
        if stamp is not None and stale_line is not None:
            key = (stale_line, int(stamp["sec"]) + int(stamp["nsec"]) / 1e9)
            stale_counts[key] = stale_counts.get(key, 0) + 1
            stale_line = None
            continue
        lookup = _FOOTPRINT_LOOKUP_RE.search(raw)
        if lookup is not None:
            footprint_stamp = float(lookup["stamp"])
            continue
        missing = _FOOTPRINT_MISSING_RE.search(raw)
        if missing is not None and footprint_stamp is not None:
            key = (missing["line"], footprint_stamp)
            footprint_counts[key] = footprint_counts.get(key, 0) + 1
            footprint_stamp = None
            continue
        plan_far = _PLAN_FAR_RE.search(raw)
        if plan_far is not None:
            plan_far_line = plan_far["line"]
            plan_far_count += 1
    frozen: list[tuple[int, str, float, FreezeShape]] = [
        (count, line, stamp_s, shape)
        for shape, counts, min_lines in (
            ("stale_transform", stale_counts, FROZEN_TRANSFORM_MIN_LINES),
            ("stale_footprint", footprint_counts, FROZEN_FOOTPRINT_MIN_LINES),
        )
        for (line, stamp_s), count in counts.items()
        if count >= min_lines
    ]
    if frozen:
        count, line, stamp_s, shape = max(frozen)
        return FrozenTransform(shape=shape, line=line, stamp_s=stamp_s, count=count)
    if plan_far_line is not None and plan_far_count >= FROZEN_PLAN_MIN_LINES:
        return FrozenTransform(
            shape="plan_far_from_robot", line=plan_far_line, stamp_s=None, count=plan_far_count
        )
    return None


def find_server_timeout_end(log_path: Path) -> str | None:
    """Return the server timeout line that Nav2 ended the navigation on.

    Args:
        log_path: Nav2's container log.

    Returns:
        The last timeout line before ``Goal failed``, as ``<node>: <message>``,
        or ``None`` when the log is missing, shows no goal started or no
        ``Goal failed``, or shows an action server other than ``bt_navigator``
        aborting a goal after that line.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    start = text.find(GOAL_START_MARKER)
    if start < 0:
        return None
    timeout_line: str | None = None
    for raw in text[start:].splitlines():
        match = _LOG_LINE_RE.search(raw)
        if match is None:
            continue
        node, message = match["node"], match["message"].strip()
        if message == _GOAL_FAILED:
            return timeout_line
        if any(pattern.match(message) for pattern in _SERVER_TIMEOUT_RES):
            timeout_line = f"{node}: {message}"[:_MAX_LINE_CHARS]
        elif _SERVER_ABORT_RE.match(message) and node.rsplit(".", 1)[-1] != "bt_navigator":
            timeout_line = None
    return None


def first_error_line(log_path: Path) -> str | None:
    """Return the first ERROR or FATAL line in Nav2's log, as ``<node>: <message>``.

    Args:
        log_path: Nav2's container log.

    Returns:
        The line, or ``None`` when the log is missing or holds no error.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    for raw in text.splitlines():
        match = _LOG_LINE_RE.search(raw)
        if match is None or match["level"] == "WARN":
            continue
        message = match["message"].strip()
        if _TRANSITION_EXCEPTION_RE.match(message):
            continue
        return f"{match['node']}: {message}"[:_MAX_LINE_CHARS]
    return None


def resource_failure_line(log_path: Path) -> str | None:
    """Return the first error line up to Nav2's bringup abort that names a resource limit.

    A thread, memory or file-descriptor limit the host reached makes a node
    fail its transition the way a bad parameter does, so the lifecycle
    manager aborts the bringup either way. This line tells the two apart.

    Args:
        log_path: Nav2's container log.

    Returns:
        The ERROR or FATAL line as ``<node>: <message>``, or ``None`` when the
        log is missing or no error line up to the abort names a limit.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    for raw in text.splitlines():
        match = _LOG_LINE_RE.search(raw)
        if match is None or match["level"] == "WARN":
            continue
        message = match["message"].strip()
        if any(failure in message for failure in _RESOURCE_FAILURE_TEXTS):
            return f"{match['node']}: {message}"[:_MAX_LINE_CHARS]
        if BRINGUP_ABORT_MARKER in message:
            return None
    return None


class StaleInputLine(BaseModel):
    """A line in which the navigation stack reported an input it stopped trusting.

    Attributes:
        wall_s: The line's stamp, in wall-clock epoch seconds.
        text: The node and message, as ``<node>: <message>``.
    """

    model_config = ConfigDict(extra="forbid")

    wall_s: float
    text: str


def find_stale_input_lines(log_path: Path) -> list[StaleInputLine]:
    """Return every line in which the navigation stack reported a stale input.

    Args:
        log_path: Nav2's container log.

    Returns:
        The lines in log order. Empty when the log is missing or holds none.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []
    lines: list[StaleInputLine] = []
    for raw in text.splitlines():
        match = _LOG_LINE_RE.search(raw)
        if match is None:
            continue
        message = match["message"].strip()
        if any(pattern.search(message) for pattern in _STALE_INPUT_RES):
            lines.append(
                StaleInputLine(
                    wall_s=float(match["stamp"]),
                    text=f"{match['node']}: {message}"[:_MAX_LINE_CHARS],
                )
            )
    return lines


def find_goal_succeeded_wall_s(log_path: Path) -> float | None:
    """Return when the navigation stack logged that its goal succeeded.

    Args:
        log_path: Nav2's container log.

    Returns:
        The wall-clock epoch stamp of bt_navigator's last "Goal succeeded"
        line, or ``None`` when the log is missing or holds none.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    stamp: float | None = None
    for raw in text.splitlines():
        match = _GOAL_RESULT_RE.search(raw)
        # bt_navigator logs the success directly after its action server sends it, on Humble and Jazzy.
        if match is not None and match["result"] == "succeeded":
            stamp = float(match["stamp"])
    return stamp


def collision_monitor_activated(log_path: Path) -> bool:
    """Return whether Nav2's log shows a collision monitor that became active.

    Args:
        log_path: Nav2's container log.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return False
    return any(_COLLISION_MONITOR_ACTIVATING_RE.search(raw) for raw in text.splitlines())


class HeartbeatLoss(BaseModel):
    """A bond heartbeat a Nav2 lifecycle manager missed, after which it reset its nodes.

    Attributes:
        manager: The lifecycle manager that logged the loss, e.g.
            ``"lifecycle_manager_navigation"``.
        node: The managed node whose heartbeat was missing.
        timeout_ms: How long the manager waited for it.
        count: How many heartbeat losses the log holds, over both managers.
        line: The first loss's line, as ``<manager>: <message>``.
        wall_s: The first loss's wall-clock stamp, in epoch seconds.
        goal_result: The result ``bt_navigator`` logged for the navigation
            goal before the first loss (``"succeeded"``, ``"failed"`` or
            ``"canceled"``), or ``None`` when it logged none before it.
        goal_result_wall_s: That result's wall-clock stamp, or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    manager: str
    node: str
    timeout_ms: int
    count: int
    line: str
    wall_s: float
    goal_result: Literal["succeeded", "failed", "canceled"] | None = None
    goal_result_wall_s: float | None = None

    def describe(self) -> str:
        """Return what the log shows, as a sentence without a closing period."""
        shut_down = (
            f"Nav2's lifecycle manager received no heartbeat from {self.node} for "
            f"{self.timeout_ms} ms and shut down every node it manages"
        )
        if self.count == 1:
            return shut_down
        return f"{shut_down}, the first of {self.count} heartbeat losses in the log"


def find_heartbeat_loss(log_path: Path) -> HeartbeatLoss | None:
    """Return the first bond heartbeat loss a lifecycle manager logged.

    Args:
        log_path: Nav2's container log.

    Returns:
        The first loss, with the count of all of them and the last goal
        result ``bt_navigator`` logged before it, or ``None`` when the log is
        missing or holds no such line.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    first: HeartbeatLoss | None = None
    count = 0
    goal_result: re.Match[str] | None = None
    for raw in text.splitlines():
        if first is None:
            goal_result = _GOAL_RESULT_RE.search(raw) or goal_result
        match = _LOG_LINE_RE.search(raw)
        if match is None:
            continue
        message = match["message"].strip()
        lost = _HEARTBEAT_LOST_RE.match(message)
        if lost is None:
            continue
        count += 1
        if first is None:
            first = HeartbeatLoss(
                manager=match["node"],
                node=lost["node"],
                timeout_ms=int(lost["timeout_ms"]),
                count=0,
                line=f"{match['node']}: {message}"[:_MAX_LINE_CHARS],
                wall_s=float(match["stamp"]),
                goal_result=None if goal_result is None else goal_result["result"],
                goal_result_wall_s=None if goal_result is None else float(goal_result["stamp"]),
            )
    if first is None:
        return None
    return first.model_copy(update={"count": count})


class ProcessDeath(BaseModel):
    """A process that launch reported dead in Nav2's log.

    Attributes:
        process: The executable launch named, e.g. ``"component_container_isolated"``.
        pid: Its process id.
        exit_code: launch's return code, negative for the signal that ended it.
        caught_signal: The signal GraphicsMagick's handler reported for the
            process before it aborted, e.g. ``"SIGSEGV"``, or ``None``.
    """

    model_config = ConfigDict(extra="forbid")

    process: str
    pid: int
    exit_code: int
    caught_signal: str | None = None

    def describe(self, when: str | None = None) -> str:
        """Return how the process ended, as a sentence without a closing period.

        Args:
            when: When it ended, e.g. ``"during the bringup"``, or ``None``
                to leave the time out.
        """
        if self.exit_code < 0:
            ending = f"died of {exit_status_text(self.exit_code)} (exit code {self.exit_code})"
        else:
            ending = f"exited with code {self.exit_code}"
        text = f"{self.process} (pid {self.pid}) {ending}"
        if when is not None:
            text = f"{text} {when}"
        if self.caught_signal is None:
            return text
        return (
            f"{text} after GraphicsMagick's process-wide signal handler caught "
            f"{self.caught_signal} in a thread it does not name"
        )


def find_process_death(log_path: Path) -> ProcessDeath | None:
    """Return the first process launch reported dead in Nav2's log.

    Args:
        log_path: Nav2's container log.

    Returns:
        The death, with the signal GraphicsMagick's handler reported for that
        process before it, or ``None`` when the log is missing or holds no
        such line.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    caught: dict[str, str] = {}
    for raw in text.splitlines():
        abort = _MAGICK_ABORT_RE.match(raw)
        if abort is not None:
            caught[abort["tag"]] = abort["signal"]
            continue
        died = _PROCESS_DIED_RE.match(raw)
        if died is not None:
            return ProcessDeath(
                process=died["process"],
                pid=int(died["pid"]),
                exit_code=int(died["exit_code"]),
                caught_signal=caught.get(died["tag"]),
            )
    return None


class LaunchException(BaseModel):
    """An exception that ended the launch, as launch reported it in Nav2's log.

    Attributes:
        text: The exception's text.
        after_process_death: Whether launch reported a dead process before it.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    after_process_death: bool


def find_launch_exception(log_path: Path) -> LaunchException | None:
    """Return the first exception that launch reported as ending it, from Nav2's log.

    Args:
        log_path: Nav2's container log.

    Returns:
        The exception, or ``None`` when the log is missing or holds no such line.
    """
    try:
        text = strip_color_codes(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    process_died = False
    for raw in text.splitlines():
        if _PROCESS_DIED_RE.match(raw) is not None:
            process_died = True
            continue
        caught = _LAUNCH_EXCEPTION_RE.match(raw)
        if caught is not None:
            return LaunchException(
                text=caught["text"].strip()[:_MAX_LINE_CHARS], after_process_death=process_died
            )
    return None


def describe_launch_end(log_path: Path, exited: str, when: str | None = None) -> str | None:
    """Return how Nav2's log shows its launch ended, as text without a closing period.

    Args:
        log_path: Nav2's container log.
        exited: The launch process's exit, e.g. ``"exited with code 1"``.
        when: When the launch ended, e.g. ``"during the bringup"``, or ``None``
            to leave the time out.

    Returns:
        The exception launch raised and the process it reported dead, in the
        log's order, with *exited*. The text opens in lower case or with a
        name. ``None`` when the log holds neither.
    """
    raised = find_launch_exception(log_path)
    death = find_process_death(log_path)
    if raised is None:
        if death is None:
            return None
        return f"Nav2's container {death.describe(when)}, and the launch {exited}"
    if death is not None and raised.after_process_death:
        return (
            f"Nav2's container {death.describe(when)}, and the launch {exited}. After the "
            f"container exited, the ros2 launch process raised an exception: {raised.text}"
        )
    raising = "the ros2 launch process that starts Nav2 raised an exception"
    if when is not None:
        raising = f"{raising} {when}"
    text = f"{raising}, shut down and {exited}"
    if death is not None:
        text = f"{text}. After the exception, Nav2's container {death.describe()}"
    return f"{text}. The launch's exception: {raised.text}"
