# SPDX-License-Identifier: MIT
"""The navigation stack's limits on the inputs a run publishes, and a silence the stack reported."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.nav2 import launched_params, load_nav2_params
from simsentry.eval.nav2_log import StaleInputLine, collision_monitor_activated
from simsentry.eval.stack_silence import StackFrames

if TYPE_CHECKING:
    from simsentry.eval.metrics import MetricsSnapshot, StreamArrival

STACK_INPUT_SILENT_STATUS: str = "stack_input_silent"

# The node defaults at the installed Nav2 tags: AMCL declares 1.0, the topic
# scan and the frames map and odom, and the collision monitor declares
# source_timeout 2.0 and transform_tolerance 0.1.
AMCL_TRANSFORM_TOLERANCE_S: float = 1.0
AMCL_SCAN_TOPIC: str = "scan"
AMCL_GLOBAL_FRAME: str = "map"
AMCL_ODOM_FRAME: str = "odom"
COLLISION_MONITOR_SOURCE_TIMEOUT_S: float = 2.0
COLLISION_MONITOR_TRANSFORM_TOLERANCE_S: float = 0.1

# Where the echo prints no receive times the clock is read every 0.25 s poll,
# and the stack timestamps a line when it writes it, so the line's mapped sim
# time can be this far outside the silence.
STALE_INPUT_MARGIN_S: float = 0.5

StackInput = Literal["/scan", "/odom"]


class StackInputLimits(BaseModel):
    """How long the navigation stack waits on each input it reads before it stops trusting it.

    Attributes:
        scan_s: Sim seconds of ``/scan`` silence.
        odom_s: Sim seconds of odometry silence.
    """

    model_config = ConfigDict(extra="forbid")

    scan_s: float
    odom_s: float


def read_stack_input_limits(params_path: Path, nav2_log_path: Path) -> StackInputLimits:
    """Return the stack's limits from the params file the run launched.

    ``/scan`` takes the smaller of AMCL's ``transform_tolerance`` and the
    ``source_timeout`` of each enabled collision monitor scan source on
    ``/scan``. Odometry takes the smaller of AMCL's ``transform_tolerance`` and
    the collision monitor's ``transform_tolerance``. The collision monitor's
    keys count only when Nav2's log shows it became active. A key the file
    does not set takes the node's default.

    Args:
        params_path: The Nav2 params file the run launched.
        nav2_log_path: Nav2's container log, read after Nav2 became active.

    Returns:
        The limits.
    """
    params = load_nav2_params(params_path)
    amcl_s = float(
        launched_params(params, "/amcl").get("transform_tolerance", AMCL_TRANSFORM_TOLERANCE_S)
    )
    scan_s = odom_s = amcl_s
    if collision_monitor_activated(nav2_log_path):
        monitor = launched_params(params, "/collision_monitor")
        node_timeout_s = float(monitor.get("source_timeout", COLLISION_MONITOR_SOURCE_TIMEOUT_S))
        for name in monitor.get("observation_sources") or []:
            source = monitor.get(name) or {}
            if source.get("type", "scan") != "scan" or not source.get("enabled", True):
                continue
            if str(source.get("topic", "scan")).lstrip("/") != "scan":
                continue
            timeout_s = float(source.get("source_timeout", node_timeout_s))
            # A source_timeout of 0 turns the monitor's check off.
            if timeout_s > 0.0:
                scan_s = min(scan_s, timeout_s)
        odom_s = min(
            odom_s,
            float(monitor.get("transform_tolerance", COLLISION_MONITOR_TRANSFORM_TOLERANCE_S)),
        )
    return StackInputLimits(scan_s=scan_s, odom_s=odom_s)


def amcl_reads_scan(params_path: Path) -> bool:
    """Return whether AMCL reads ``/scan`` under the params file the run launched.

    Args:
        params_path: The Nav2 params file the run launched.

    Returns:
        ``False`` only when the file's ``scan_topic`` names another topic.
    """
    amcl = launched_params(load_nav2_params(params_path), "/amcl")
    return str(amcl.get("scan_topic", AMCL_SCAN_TOPIC)).lstrip("/") == AMCL_SCAN_TOPIC


def wall_to_sim(
    wall_sim_pairs: Sequence[tuple[float, float]],
) -> Callable[[float], float | None]:
    """Return a function that maps a wall-clock time to simulation time between the two pairs around it.

    Args:
        wall_sim_pairs: ``(wall epoch seconds, sim seconds)`` pairs, oldest first.

    Returns:
        A function of a wall-clock epoch time that returns the interpolated
        simulation time, or ``None`` when the time is outside the pairs' span.
    """
    pairs = list(wall_sim_pairs)
    walls = [wall for wall, _ in pairs]

    def to_sim(wall_s: float) -> float | None:
        if not walls or wall_s < walls[0] or wall_s > walls[-1]:
            return None
        index = bisect.bisect_left(walls, wall_s)
        if walls[index] == wall_s:
            return pairs[index][1]
        (wall_a, sim_a), (wall_b, sim_b) = pairs[index - 1], pairs[index]
        return sim_a + (sim_b - sim_a) * (wall_s - wall_a) / (wall_b - wall_a)

    return to_sim


class StaleInputGap(BaseModel):
    """A silence in a stream the stack reads, which the stack reported as a stale input.

    Attributes:
        stream: The silent topic.
        start_s: The stamp of the newest message SimSentry's subscriber held
            when the silence began, in absolute simulator-clock seconds.
        end_s: The simulation time a newer message arrived at, or the
            navigation's end when none arrived before it.
        limit_s: The stack's limit for that input.
        dispatch_s: The simulation time the goal was sent at.
        line: The stack's report, as ``<node>: <message>``.
        to_navigation_end: Whether the silence lasted until the navigation
            ended.
    """

    model_config = ConfigDict(extra="forbid")

    stream: StackInput
    start_s: float
    end_s: float
    limit_s: float
    dispatch_s: float
    line: str
    to_navigation_end: bool

    def describe(self) -> str:
        """Return the error text, opening with :data:`STACK_INPUT_SILENT_STATUS`."""
        end = (
            f"the navigation's end at t={self.end_s:.2f} s"
            if self.to_navigation_end
            else f"t={self.end_s:.2f} s"
        )
        return (
            f"{STACK_INPUT_SILENT_STATUS}: the newest {self.stream} message SimSentry's "
            f"subscriber held was stamped t={self.start_s:.2f} s until {end} "
            f"({self.end_s - self.start_s:.2f} s, "
            f"from {self.start_s - self.dispatch_s:.1f} s after goal dispatch). That is longer "
            f"than the {self.limit_s:.2f} s the navigation stack waits on that input, and Nav2 "
            f"reported a stale input in that time: {self.line}. The gates judge the run up to "
            "the silence, and the navigation has no goal verdict."
        )


def stream_silences(
    arrivals: Sequence["StreamArrival"],
    limit_s: float,
    to_sim: Callable[[float], float | None],
    dispatch_s: float,
    navigation_end_s: float | None,
) -> list[tuple[float, float, bool]]:
    """Return each span in which the newest message held was older than *limit_s*, oldest first.

    At each arrival the age is the arrival's simulation time less the newest
    stamp held before it. An arrival with no receive time, or one outside the
    clock's span, is placed at its own stamp. The span from the newest stamp
    that arrived by the navigation's end to that end counts too.

    Args:
        arrivals: One stream's messages in the order they arrived.
        limit_s: The stack's limit for that stream.
        to_sim: Maps a wall-clock receive time to simulation time.
        dispatch_s: The simulation time the goal was sent at. Only a span
            that ends after it counts.
        navigation_end_s: The simulation time the navigation ended at, or
            ``None`` when no clock was read.

    Returns:
        ``(newest stamp held, end, whether the end is the navigation's)``
        for each span.
    """
    found: list[tuple[float, float, bool]] = []
    held_s: float | None = None
    held_at_end_s: float | None = None
    for received_s, stamp_s in arrivals:
        arrival_s = None if received_s is None else to_sim(received_s)
        if arrival_s is None:
            arrival_s = stamp_s
        if held_s is not None and arrival_s > dispatch_s and arrival_s - held_s > limit_s:
            found.append((held_s, arrival_s, False))
        held_s = stamp_s if held_s is None else max(held_s, stamp_s)
        if navigation_end_s is not None and arrival_s <= navigation_end_s:
            held_at_end_s = held_s
    if (
        navigation_end_s is not None
        and held_at_end_s is not None
        and navigation_end_s > dispatch_s
        and navigation_end_s - held_at_end_s > limit_s
    ):
        found.append((held_at_end_s, navigation_end_s, True))
    return found


def find_stale_input_gap(
    snapshot: "MetricsSnapshot",
    arrivals: Mapping[str, Sequence["StreamArrival"]],
    lines: Sequence[StaleInputLine],
    wall_sim_pairs: Sequence[tuple[float, float]],
    dispatch_s: float,
    navigation_end_s: float | None,
) -> StaleInputGap | None:
    """Return the earliest stream silence the navigation stack reported, or ``None``.

    A silence is a span of :func:`stream_silences`. It counts when a
    stale-input line's simulation time falls between the limit's end less
    :data:`STALE_INPUT_MARGIN_S` and the silence's end plus that margin.

    Args:
        snapshot: The run's finalized metrics, whose ``/scan`` and ``/odom``
            coverage hold the stack's limits.
        arrivals: The ``/scan`` and ``/odom`` messages in the order they
            arrived, keyed by topic.
        lines: Nav2's stale-input lines.
        wall_sim_pairs: The clock monitor's ``(wall, sim)`` pairs.
        dispatch_s: The simulation time the goal was sent at.
        navigation_end_s: The simulation time the navigation ended at, or
            ``None`` when no clock was read.

    Returns:
        The earliest such silence with the first line inside it.
    """
    if not lines:
        return None
    to_sim = wall_to_sim(wall_sim_pairs)
    line_times = [(to_sim(line.wall_s), line) for line in lines]
    silences: list[tuple[float, float, StackInput, float, bool]] = []
    for stream, limit_s in (
        ("/scan", snapshot.scan_coverage.silence_limit_s),
        ("/odom", snapshot.odom_coverage.silence_limit_s),
    ):
        if limit_s is None:
            continue
        silences.extend(
            (start_s, end_s, stream, limit_s, to_end)
            for start_s, end_s, to_end in stream_silences(
                arrivals.get(stream, []), limit_s, to_sim, dispatch_s, navigation_end_s
            )
        )
    for start_s, end_s, stream, limit_s, to_end in sorted(silences):
        for sim_s, line in line_times:
            if sim_s is None:
                continue
            if start_s + limit_s - STALE_INPUT_MARGIN_S <= sim_s <= end_s + STALE_INPUT_MARGIN_S:
                return StaleInputGap(
                    stream=stream,
                    start_s=start_s,
                    end_s=end_s,
                    limit_s=limit_s,
                    dispatch_s=dispatch_s,
                    line=line.text,
                    to_navigation_end=to_end,
                )
    return None


def read_stack_frames(params_path: Path) -> StackFrames:
    """Return the AMCL keys of the params file the run launched, each defaulted as AMCL does.

    Args:
        params_path: The Nav2 params file the run launched.
    """
    amcl = launched_params(load_nav2_params(params_path), "/amcl")
    return StackFrames(
        global_frame=str(amcl.get("global_frame_id", AMCL_GLOBAL_FRAME)).lstrip("/"),
        odom_frame=str(amcl.get("odom_frame_id", AMCL_ODOM_FRAME)).lstrip("/"),
        transform_tolerance_s=float(amcl.get("transform_tolerance", AMCL_TRANSFORM_TOLERANCE_S)),
        broadcasts=bool(amcl.get("tf_broadcast", True)),
    )
