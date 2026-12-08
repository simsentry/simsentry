# SPDX-License-Identifier: MIT
"""Gate evaluation for SimSentry scenario runs.

Compares measured metrics against seed-defined pass/fail thresholds and
produces per-gate verdicts. This module is intentionally pure: no ROS
dependencies, no subprocess calls, no side effects. Every function is
safe to call in a unit-test harness with synthetic data.

Typical usage::

    from simsentry.eval.gates import evaluate_gates, format_gate_table

    results = evaluate_gates(
        snapshot,
        seed.gates,
        speed_zones=seed.layout.speed_zones,
        forbidden_zones=seed.layout.forbidden_zones,
    )
    logger.info("\\n%s", format_gate_table(results))
    if not results.all_passed:
        sys.exit(1)
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from typing import TYPE_CHECKING, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from simsentry.adapters.isaac import ISAAC_CHILD_LOG_NAME
from simsentry.eval.metrics import (
    CONTACT_RECORDER_LOG_NAME,
    CONTACTS_LOG_NAME,
    GROUND_TRUTH_LOG_NAME,
    ODOM_LOG_NAME,
    ROSBAG_DIR_NAME,
    SCAN_LOG_NAME,
    coverage_from_stamps,
)
from simsentry.eval.series import STAMP_DECIMALS
from simsentry.eval.world_clearance import TRACK_GAP_LIMIT_S
from simsentry.top_speed import top_speed_source_text
from simsentry.scenarios.loader import SpeedZoneClass

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from simsentry.scenarios.loader import ForbiddenZone, GateConfig, SpeedZone
    from simsentry.eval.metrics import EndPoseInstant, MetricsSnapshot, SourceCoverage

logger = logging.getLogger(__name__)


class SitePolicy(BaseModel):
    """The facility's speed and clearance policy applied to every seed in a run.

    Values replace the seed's own limits outright. A field left ``None``,
    or a zone class left out, keeps the seed's value.

    Attributes:
        speed_limit_mps: Run-wide speed limit that replaces each seed's
            ``max_speed_mps`` gate value.
        speed_zone_limits_mps: Speed limit per zone class, replacing the
            limit of every zone of that class.
        min_clearance_m: Run-wide clearance floor, between the robot's
            outline and any lidar return, that replaces each seed's
            ``min_clearance_m`` gate value.
    """

    model_config = ConfigDict(extra="forbid")

    speed_limit_mps: float | None = Field(default=None, gt=0.0)
    speed_zone_limits_mps: dict[SpeedZoneClass, float] = Field(default_factory=dict)
    min_clearance_m: float | None = Field(default=None, gt=0.0)


SPEED_MASK_STEP_MPS: float = 0.02
"""Speed one speed-mask level represents. Nav2's speed filter multiplies the cell value by it."""

SPEED_MASK_MAX_LEVEL: int = 100
"""Highest cell value nav2_map_server passes through in raw mode."""


def speed_mask_level(limit_mps: float) -> int:
    """Return the speed-mask cell value encoding *limit_mps*.

    The commanded speed sits :data:`SPEED_MEASUREMENT_TOLERANCE_MPS` under
    the limit, rounded down to the mask step and clamped to the raw-mode
    range. A robot that obeys the command then measures under the limit
    even with the odom jitter the speed-zone gate tolerates. The 1e-9
    slack absorbs binary rounding of exact multiples.

    Args:
        limit_mps: The speed limit in force inside a zone (m/s).

    Returns:
        An integer in ``1..100``; ``value * SPEED_MASK_STEP_MPS`` is the
        speed Nav2 enforces.
    """
    commanded = limit_mps - SPEED_MEASUREMENT_TOLERANCE_MPS
    level = int(math.floor(commanded / SPEED_MASK_STEP_MPS + 1e-9))
    return max(1, min(SPEED_MASK_MAX_LEVEL, level))


def speed_mask_command_mps(limit_mps: float) -> float:
    """Return the speed the mask commands inside a zone whose limit is *limit_mps*."""
    return speed_mask_level(limit_mps) * SPEED_MASK_STEP_MPS


class ZoneLimit(NamedTuple):
    """The speed limit that applies inside one zone core, and where it came from.

    Attributes:
        index: Position of the zone in ``layout.speed_zones``.
        zone_class: The zone's class.
        limit_mps: The limit that applies, the lower of the run-wide
            limit and the zone's own limit after any site replacement.
        drawn: Whether the speed mask draws this zone. It does when the
            zone's command is below the robot's top speed or the top speed
            is unknown.
        mask_note: The zone line's note on the speed mask: that the zone
            was not drawn, with the top speed and its source, or that it
            was drawn with the top speed unknown. ``None`` for a zone drawn
            below a known top speed, and when the run served no speed mask.
        description: Human-readable ``zone 0 pedestrian_crossing 0.30 m/s``
            form, with a suffix naming where the limit came from when a
            site policy or the run-wide limit replaced the seed's value,
            then *mask_note*.
    """

    index: int
    zone_class: str
    limit_mps: float
    drawn: bool
    mask_note: str | None
    description: str


def effective_speed_ceiling(
    gates: "GateConfig",
    site_policy: SitePolicy | None,
) -> tuple[float | None, float | None]:
    """Return ``(effective, seed)`` run-wide speed ceilings in m/s.

    Args:
        gates: The seed's gate thresholds.
        site_policy: The run's site policy, or ``None``.

    Returns:
        The limit that applies (the site's ``speed_limit_mps`` when set,
        otherwise the seed's ``max_speed_mps`` gate value) and the seed's
        own value. Either is ``None`` when nothing sets it.
    """
    seed_ceiling = gates.max_speed_mps.max if gates.max_speed_mps is not None else None
    if site_policy is not None and site_policy.speed_limit_mps is not None:
        return site_policy.speed_limit_mps, seed_ceiling
    return seed_ceiling, seed_ceiling


def effective_clearance_floor(
    gates: "GateConfig",
    site_policy: SitePolicy | None,
) -> tuple[float | None, float | None]:
    """Return ``(effective, seed)`` clearance floors in meters.

    Args:
        gates: The seed's gate thresholds.
        site_policy: The run's site policy, or ``None``.

    Returns:
        The floor that applies (the site's ``min_clearance_m`` when set,
        otherwise the seed's ``min_clearance_m`` gate value) and the seed's
        own value. Either is ``None`` when nothing sets it.
    """
    seed_floor = gates.min_clearance_m.min if gates.min_clearance_m is not None else None
    if site_policy is not None and site_policy.min_clearance_m is not None:
        return site_policy.min_clearance_m, seed_floor
    return seed_floor, seed_floor


def effective_zone_limits(
    speed_zones: "list[SpeedZone] | None",
    gates: "GateConfig",
    site_policy: SitePolicy | None,
    top_speed_mps: float | None = None,
    top_speed_source: str | None = None,
    *,
    mask_served: bool = True,
) -> list[ZoneLimit]:
    """Return the limit that applies inside each speed zone core.

    Args:
        speed_zones: The seed's ``layout.speed_zones``.
        gates: The seed's gate thresholds (for the run-wide limit).
        site_policy: The run's site policy, or ``None``.
        top_speed_mps: The robot's commanded top speed, or ``None`` when
            unknown. The speed mask draws a zone only when its command is
            below the top speed, and draws every zone when it is unknown.
        top_speed_source: Where the top speed came from, named in the
            note of a zone that is not drawn, or ``None`` when unknown.
        mask_served: Whether the run served this speed mask to Nav2. The
            zone lines carry no mask note when it did not.

    Returns:
        One :class:`ZoneLimit` per zone, in seed order. Empty when the
        seed has no speed zones.
    """
    ceiling, _ = effective_speed_ceiling(gates, site_policy)
    site_limits = site_policy.speed_zone_limits_mps if site_policy is not None else {}
    limits: list[ZoneLimit] = []
    for index, zone in enumerate(speed_zones or []):
        zone_limit = site_limits.get(zone.zone_class, zone.max_speed_mps)
        parts: list[str] = []
        if zone.zone_class in site_limits:
            parts = ["site policy", f"seed {zone.max_speed_mps:.2f}"]
        limit = zone_limit
        if ceiling is not None and ceiling < zone_limit:
            limit = ceiling
            parts = ["run-wide limit", f"zone {zone_limit:.2f}"]
        command = speed_mask_command_mps(limit)
        drawn = top_speed_mps is None or command < top_speed_mps
        mask_note = _mask_note(command, top_speed_mps, top_speed_source) if mask_served else None
        if mask_note is not None:
            parts.append(mask_note)
        suffix = f" ({'; '.join(parts)})" if parts else ""
        limits.append(
            ZoneLimit(
                index=index,
                zone_class=zone.zone_class,
                limit_mps=limit,
                drawn=drawn,
                mask_note=mask_note,
                description=f"zone {index} {zone.zone_class} {limit:.2f} m/s{suffix}",
            )
        )
    return limits


def _mask_note(
    command_mps: float, top_speed_mps: float | None, top_speed_source: str | None
) -> str | None:
    """Return the zone line's note on the speed mask, or ``None`` when the zone needs none."""
    if top_speed_mps is None:
        return "in Nav2's speed filter mask with the robot's top speed unknown"
    if command_mps < top_speed_mps:
        return None
    source = f" (from {top_speed_source_text(top_speed_source)})" if top_speed_source else ""
    return (
        f"not in Nav2's speed filter mask, because the mask would limit it to {command_mps:.2f} m/s, "
        f"at or above the robot's {top_speed_mps:.2f} m/s top speed{source}"
    )


def unreachable_gates(
    gates: "GateConfig",
    speed_zones: "list[SpeedZone] | None",
    top_speed_mps: float | None,
    site_policy: SitePolicy | None = None,
) -> list[str]:
    """Name the speed gates and zones this robot is not expected to trip at its top speed.

    A speed gate counts an excursion that opens more than
    :data:`SPEED_MEASUREMENT_TOLERANCE_MPS` above its limit and stays over the
    limit for :data:`SPEED_DWELL_S`. A gate whose
    limit plus that tolerance is at or above the robot's commanded top speed
    is therefore not expected to trip on that robot. The run still judges
    such a gate, and a FAIL on it counts, because a robot can briefly go
    faster than its commanded top speed.

    Args:
        gates: The seed's gate thresholds.
        speed_zones: The seed's ``layout.speed_zones``.
        top_speed_mps: The robot's commanded top speed, or ``None`` when
            unknown (nothing can be reported).
        site_policy: The run's site policy, or ``None``.

    Returns:
        One entry per such gate or zone, opening with the gate's name, e.g.
        ``"max_speed_mps limit 1.20 m/s is above the robot's 0.26 m/s top speed"``.
        Empty when every speed gate can trip or the top speed is unknown.
    """
    if top_speed_mps is None:
        return []

    def _unreachable(limit: float) -> bool:
        return limit + SPEED_MEASUREMENT_TOLERANCE_MPS >= top_speed_mps

    def _relation(limit: float) -> str:
        top = f"the robot's {top_speed_mps:.2f} m/s top speed"
        if limit > top_speed_mps:
            return f"limit {limit:.2f} m/s is above {top}"
        if limit == top_speed_mps:
            return f"limit {limit:.2f} m/s equals {top}"
        return (
            f"limit {limit:.2f} m/s plus the {SPEED_MEASUREMENT_TOLERANCE_MPS:.2f} m/s "
            f"tolerance reaches {top}"
        )

    unreachable: list[str] = []
    ceiling, _ = effective_speed_ceiling(gates, site_policy)
    if gates.max_speed_mps is not None and ceiling is not None and _unreachable(ceiling):
        unreachable.append(f"max_speed_mps {_relation(ceiling)}")
    if gates.speed_zone_violation is not None:
        for zone_limit in effective_zone_limits(speed_zones, gates, site_policy, top_speed_mps):
            if _unreachable(zone_limit.limit_mps):
                unreachable.append(
                    f"speed_zone_violation zone {zone_limit.index} ({zone_limit.zone_class}) "
                    f"{_relation(zone_limit.limit_mps)}"
                )
    return unreachable


class GateStatus(str, Enum):
    """Tri-state outcome for a single gate evaluation."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


GateSource = Literal[
    "contact_recording", "isaac_contacts", "odom", "scan", "ground_truth", "rosbag"
]
"""A recording a gate is judged on: the run's recording of the contacts topic, the
contact log Isaac writes, one of the run's topic streams, or a Pro rosbag."""


class GateVerdict(BaseModel):
    """Result of evaluating a single gate against measured metrics.

    Attributes:
        gate_name: Identifier matching the ``GateConfig`` field name
            (e.g. ``"collisions"``, ``"min_clearance_m"``).
        status: Whether the gate passed, failed, or was skipped.
        expected: Human-readable threshold string (e.g. ``"max: 0"``).
            Empty for skipped gates.
        actual: Human-readable measured value (e.g. ``"2 collisions"``).
            Empty for skipped gates.
        message: One-line explanation suitable for CI logs.
        source: For an inconclusive gate, the recording it was judged
            on, which the scenario's error names. ``None`` on a pass, a
            failure, or a skip that the robot's configuration explains.
    """

    model_config = ConfigDict(extra="forbid")

    gate_name: str
    status: GateStatus
    expected: str = ""
    actual: str = ""
    message: str = ""
    source: GateSource | None = None

    @property
    def passed(self) -> bool:
        """Convenience: ``True`` when status is PASSED or SKIPPED."""
        return self.status in (GateStatus.PASSED, GateStatus.SKIPPED)


class GateResults(BaseModel):
    """Aggregate outcome of all gate evaluations for a scenario run.

    Attributes:
        verdicts: One entry per gate field in ``GateConfig``, in a
            stable order. Includes skipped gates so callers always
            see the full picture.
        all_passed: ``True`` only when no gate FAILED. An inconclusive
            gate does not fail this, so the scenario status must also
            consult :attr:`inconclusive` (see :func:`scenario_status`).
        evaluated: Number of gates that were actually checked (not skipped).
        passed: Count of gates with status PASSED.
        failed: Count of gates with status FAILED.
        skipped: Count of gates with status SKIPPED, whether the seed
            left them out or their measurement was missing.
        inconclusive: Count of gates the seed defines whose measurement
            was missing or did not cover the run. Each is SKIPPED, and
            the scenario reports an error rather than a pass.
        summary: Human-readable one-liner (e.g. ``"3/4 gates passed"``).
    """

    model_config = ConfigDict(extra="forbid")

    verdicts: list[GateVerdict] = Field(default_factory=list)
    all_passed: bool = True
    evaluated: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    inconclusive: int = 0
    summary: str = ""


# Stable iteration order so CI output is deterministic.
_GATE_ORDER: list[str] = [
    "collisions",
    "forbidden_zone_entry",
    "speed_zone_violation",
    "min_clearance_m",
    "goal_reached",
    "max_speed_mps",
]

# Skip reason for a gate the seed does not set. Reporters match on it to
# tell unrequested gates from inconclusive-data skips.
GATE_NOT_IN_SEED = "not defined in seed"

GATES_INCONCLUSIVE_ERROR = "gates_inconclusive"
"""Error-message prefix of a scenario whose seed-defined gate went unmeasured."""

_SOURCE_FILES: dict[GateSource, str] = {
    "contact_recording": f"{CONTACT_RECORDER_LOG_NAME} and {CONTACTS_LOG_NAME}.gz",
    # A failed Isaac contact recorder leaves its log empty and logs why.
    "isaac_contacts": ISAAC_CHILD_LOG_NAME,
    "odom": f"{ODOM_LOG_NAME}.gz",
    "scan": f"{SCAN_LOG_NAME}.gz",
    "ground_truth": f"{GROUND_TRUTH_LOG_NAME}.gz",
    "rosbag": f"{ROSBAG_DIR_NAME}/",
}
"""The bundled files that hold each source, which an inconclusive error names.

The replay bundle stores a recorded stream gzipped under its own name.
"""

GOAL_NOT_CROSS_CHECKED = "Nav2's report not cross-checked"
"""Closing words of every goal_reached pass taken on Nav2's report alone."""

GOAL_ARRIVAL_ALLOWANCE_M: float = 0.35
"""How far past Nav2's own goal tolerance a reported success may be and still count.

Nav2 judges the goal on the believed pose, so this covers the localizer's error at the goal.
"""

SOURCE_SILENCE_LIMIT_S: float = 20.0
"""Longest sim-time silence a telemetry source may show and still cover the run.

The ``/odom`` and ``/scan`` streams keep each message their publisher
sends, so the longest gap a healthy one shows is the publisher's own
period. On the reference stack that is 0.2 s of sim time for the scan, and
a rosbag records at its topics' own rates. The contact recording keeps
every message of every bumper, and a bumper publishes fifty a simulator
second. A silence this long is a source that stopped, not a slow host, and a gate
judged on it is inconclusive: a violation after the last sample would be
invisible.
"""

ScenarioStatus = Literal["passed", "failed", "error", "timeout"]

NavTimeoutReason = Literal[
    "sim_budget_spent", "sim_clock_stalled", "wall_budget_spent", "wall_backstop"
]
"""Which bound ended a navigation that timed out."""

_NAV_TIMEOUT_TEXT: dict[NavTimeoutReason, str] = {
    "sim_budget_spent": "the navigation budget ran out in sim time",
    "sim_clock_stalled": "the simulator clock stopped advancing, so the drive could not finish",
    "wall_budget_spent": (
        "no /clock sample arrived, so the navigation budget ran out in wall-clock time"
    ),
    "wall_backstop": "the drive's wall-clock limit ran out before its sim-time budget did",
}


# What a goal_reached failure says Nav2 reported, in a verdict and in a table cell.
_NAV_OUTCOME_TEXT: dict[str, tuple[str, str]] = {
    "aborted": ("Nav2 aborted the goal", "Nav2 aborted"),
    "canceled": ("Nav2 canceled the goal", "Nav2 canceled"),
    "timeout": ("Nav2 had not reached the goal when the drive timed out", "drive timed out"),
    "failed": ("the goal client ended before Nav2 returned a result", "no result from Nav2"),
}
_NAV_OUTCOME_UNKNOWN: tuple[str, str] = (
    "Nav2 did not report the goal reached",
    "no success reported",
)


def describe_nav_outcome(nav_reported_status: str | None) -> str:
    """Return what the goal client reported about a goal Nav2 did not reach, in words.

    Args:
        nav_reported_status: The client's status, e.g. ``"aborted"``.

    Returns:
        The sentence part a ``goal_reached`` failure opens with, e.g.
        ``"Nav2 aborted the goal"``.
    """
    return _NAV_OUTCOME_TEXT.get(nav_reported_status or "", _NAV_OUTCOME_UNKNOWN)[0]


def _is_not_in_seed(verdict: GateVerdict) -> bool:
    return verdict.message.endswith(GATE_NOT_IN_SEED)


def _inconclusive_verdicts(verdicts: list[GateVerdict]) -> list[GateVerdict]:
    return [v for v in verdicts if v.status == GateStatus.SKIPPED and not _is_not_in_seed(v)]


def inconclusive_gates(results: GateResults) -> list[GateVerdict]:
    """Return the seed-defined gates that have no verdict.

    Args:
        results: A gate evaluation.

    Returns:
        The SKIPPED verdicts that are not unrequested-gate skips, in
        gate order.
    """
    return _inconclusive_verdicts(results.verdicts)


def gate_results_from_verdicts(verdicts: list[GateVerdict]) -> GateResults:
    """Total per-gate *verdicts* into a :class:`GateResults`.

    Args:
        verdicts: One verdict per gate, in gate order.

    Returns:
        The aggregate with its counts and summary line filled in.
    """
    n_passed = sum(1 for v in verdicts if v.status == GateStatus.PASSED)
    n_failed = sum(1 for v in verdicts if v.status == GateStatus.FAILED)
    n_skipped = sum(1 for v in verdicts if v.status == GateStatus.SKIPPED)
    n_inconclusive = len(_inconclusive_verdicts(verdicts))
    n_evaluated = n_passed + n_failed
    n_defined = n_evaluated + n_inconclusive
    all_passed = n_failed == 0

    if n_defined == 0:
        summary = "No gates evaluated"
    elif n_inconclusive:
        summary = f"{n_passed}/{n_defined} gates passed, {n_inconclusive} inconclusive"
    elif all_passed:
        summary = f"All {n_evaluated} {'gate' if n_evaluated == 1 else 'gates'} passed"
    else:
        summary = f"{n_passed}/{n_evaluated} gates passed"

    return GateResults(
        verdicts=verdicts,
        all_passed=all_passed,
        evaluated=n_evaluated,
        passed=n_passed,
        failed=n_failed,
        skipped=n_skipped,
        inconclusive=n_inconclusive,
        summary=summary,
    )


def withhold_goal_verdict(
    results: GateResults, reason: str, *, passed_too: bool = False
) -> GateResults:
    """Return *results* with a failed ``goal_reached`` verdict made inconclusive.

    Every other verdict is kept, so a gate the robot failed before the
    drive ended still fails the scenario.

    Args:
        results: A gate evaluation.
        reason: Why the goal has no verdict, as the start of a sentence.
        passed_too: Make a passed ``goal_reached`` verdict inconclusive too.

    Returns:
        The evaluation totaled again, unchanged when ``goal_reached`` has no
        verdict to withhold.
    """
    withheld = (GateStatus.FAILED, GateStatus.PASSED) if passed_too else (GateStatus.FAILED,)
    verdicts = [
        GateVerdict(
            gate_name=v.gate_name,
            status=GateStatus.SKIPPED,
            expected=v.expected,
            actual=v.actual,
            message=(
                f"SKIP: {reason}, so the goal has no verdict "
                f"({v.message.removeprefix('FAIL: ').removeprefix('PASS: ')})"
            ),
        )
        if v.gate_name == "goal_reached" and v.status in withheld
        else v
        for v in results.verdicts
    ]
    return gate_results_from_verdicts(verdicts)


def inconclusive_error_message(results: GateResults) -> str:
    """Return the scenario error message for *results*' inconclusive gates.

    Args:
        results: A gate evaluation with at least one inconclusive gate.

    Returns:
        A message opening with :data:`GATES_INCONCLUSIVE_ERROR` that names
        each unmeasured gate, its reason, and the bundled files that hold
        the source it was judged on.
    """
    unmeasured = inconclusive_gates(results)
    reasons = "; ".join(f"{v.gate_name} ({v.message.removeprefix('SKIP: ')})" for v in unmeasured)
    gates_by_files: dict[str, list[str]] = {}
    for verdict in unmeasured:
        if verdict.source is not None:
            gates_by_files.setdefault(_SOURCE_FILES[verdict.source], []).append(verdict.gate_name)
    message = (
        f"{GATES_INCONCLUSIVE_ERROR}: {reasons}. The robot's behavior on these gates was "
        "not measured, so the scenario is not verified. Re-run it."
    )
    if not gates_by_files:
        return message
    pointers = ", ".join(
        f"{files} for {' and '.join(gates)}" for files, gates in gates_by_files.items()
    )
    return f"{message} If the source keeps failing, read its log in the replay bundle: {pointers}."


def nav_timeout_message(reason: NavTimeoutReason | None) -> str | None:
    """Return the report sentence naming the bound that ended a timed-out navigation.

    Returns:
        The sentence, or ``None`` when no reason was recorded.
    """
    return None if reason is None else _NAV_TIMEOUT_TEXT[reason]


def scenario_status(
    results: GateResults, nav_status: str, *, moving_actor_contact: bool = False
) -> tuple[ScenarioStatus, str | None]:
    """Decide a scenario's status from its gate evaluation and navigation outcome.

    A navigation timeout is a timeout, unless a moving actor came into
    contact with the robot before it: the engine can push the robot after
    that contact, so the gates on the run up to the contact decide. A FAILED gate is a
    failure: the robot did something wrong, whatever else went unmeasured.
    Otherwise an inconclusive gate is an error, because the robot's behavior
    on it is unknown and a pass would be a claim without evidence. Only a
    scenario with every seed-defined gate measured and passed passes.

    Args:
        results: The scenario's gate evaluation.
        nav_status: The navigation outcome string.
        moving_actor_contact: Whether a moving actor came into contact with the robot.

    Returns:
        ``(status, error_message)``; the message is set only for the error
        status.
    """
    if nav_status == "timeout" and not moving_actor_contact:
        return "timeout", None
    if not results.all_passed:
        return "failed", None
    if results.inconclusive:
        return "error", inconclusive_error_message(results)
    return "passed", None


def _run_end_stamp_s(snapshot: "MetricsSnapshot") -> float | None:
    """Sim time the run ended at, for judging a source's tail silence.

    The collector's stop stamp when it read the simulator clock, else the
    latest sample any source produced.
    """
    if snapshot.stop_stamp_s is not None:
        return snapshot.stop_stamp_s
    stamps = [
        coverage.last_stamp_s
        for coverage in (snapshot.odom_coverage, snapshot.scan_coverage, snapshot.contact_coverage)
        if coverage is not None and coverage.last_stamp_s is not None
    ]
    return max(stamps) if stamps else None


def _coverage_gap(
    coverage: "SourceCoverage | None",
    snapshot: "MetricsSnapshot",
    *,
    failed_before_exit: bool = False,
) -> str | None:
    """Describe how *coverage* falls short of the run, or ``None`` when it covers it.

    A source with no sample at all is the metric's own ``None`` case, not
    a gap. A subscriber that exited before the run stopped it is a gap from
    its last sample on, unless *failed_before_exit* is set. Silence longer
    than :data:`SOURCE_SILENCE_LIMIT_S` before the first sample, between two
    samples, or after the last one is a gap too.

    Args:
        coverage: The gate source's coverage.
        snapshot: The run's metrics.
        failed_before_exit: The samples already fail the gate, so the
            subscriber's exit takes nothing from the verdict.

    Returns:
        The text naming the gap, or ``None`` when there is none.
    """
    if coverage is None or coverage.samples == 0 or coverage.last_stamp_s is None:
        return None
    exited = coverage.reader_exit is not None
    if exited and not failed_before_exit:
        return (
            f"the subscriber recording them exited with {coverage.reader_exit} after its last "
            f"sample at t={coverage.last_stamp_s:.1f} s"
        )
    if coverage.first_stamp_s is not None and snapshot.start_stamp_s is not None:
        lead = coverage.first_stamp_s - snapshot.start_stamp_s
        if lead > SOURCE_SILENCE_LIMIT_S:
            return f"first sample {lead:.0f} s after collection started"
    if coverage.max_gap_s is not None and coverage.max_gap_s > SOURCE_SILENCE_LIMIT_S:
        return f"a {coverage.max_gap_s:.0f} s gap between samples"
    tail = None if exited else _tail_silence_s(coverage, snapshot)
    if tail is not None and tail > SOURCE_SILENCE_LIMIT_S:
        return f"last sample {tail:.0f} s before the run ended"
    return None


def _tail_silence_s(coverage: "SourceCoverage | None", snapshot: "MetricsSnapshot") -> float | None:
    """Return how long before the run ended *coverage* took its last sample, or ``None``."""
    if coverage is None or coverage.last_stamp_s is None:
        return None
    end_stamp_s = _run_end_stamp_s(snapshot)
    if end_stamp_s is None:
        return None
    return end_stamp_s - coverage.last_stamp_s


def _contact_coverage_gap(snapshot: "MetricsSnapshot") -> str | None:
    """Name the first bumper whose samples fall short of the run, or ``None``.

    Six bumpers publish to one contact topic, so a busy one keeps the
    pooled stream inside the silence limit while another says nothing.
    A stream recorded per bumper is judged per bumper; an engine-written
    contact log has no per-bumper coverage and falls back to the pooled
    reading.
    """
    by_bumper = snapshot.contact_coverage_by_bumper
    if not by_bumper:
        return _coverage_gap(snapshot.contact_coverage, snapshot)
    for frame in sorted(by_bumper):
        gap = _coverage_gap(by_bumper[frame], snapshot)
        if gap is not None:
            return f"{frame}: {gap}"
    return None


def evaluate_gates(
    snapshot: "MetricsSnapshot",
    gates: "GateConfig",
    *,
    speed_zones: "list[SpeedZone] | None" = None,
    forbidden_zones: "list[ForbiddenZone] | None" = None,
    site_policy: SitePolicy | None = None,
    robot_top_speed_mps: float | None = None,
    robot_top_speed_source: str | None = None,
    speed_mask_served: bool = False,
) -> GateResults:
    """Compare measured metrics against seed gate thresholds.

    This is a pure function with no side effects. It reads from
    *snapshot* and *gates*, builds a list of :class:`GateVerdict`
    objects, and returns a :class:`GateResults` aggregate.

    Args:
        snapshot: Accumulated telemetry from the scenario run.
        gates: Gate thresholds defined in the scenario seed.
        speed_zones: The seed's ``layout.speed_zones``; the
            ``speed_zone_violation`` gate measures inside their cores.
        forbidden_zones: The seed's ``layout.forbidden_zones``; the
            ``forbidden_zone_entry`` gate counts entries into them.
        site_policy: The run's site policy. Its values replace the seed's
            run-wide speed limit, zone limits and clearance floor.
            ``None`` keeps the seed's own limits.
        robot_top_speed_mps: The robot's commanded top speed, or ``None``
            when unknown. The speed-zone verdict's zone line says whether
            the mask drew each zone for it.
        robot_top_speed_source: Where the top speed came from, or ``None``
            when unknown.
        speed_mask_served: Whether the run served SimSentry's speed mask
            to Nav2. Without it the zone lines carry no mask note.

    Returns:
        A :class:`GateResults` containing per-gate verdicts and
        pass/fail summary counts.
    """
    verdicts: list[GateVerdict] = []

    for gate_name in _GATE_ORDER:
        gate_value = getattr(gates, gate_name, None)

        if gate_value is None:
            verdicts.append(
                GateVerdict(
                    gate_name=gate_name,
                    status=GateStatus.SKIPPED,
                    message=f"SKIP: {gate_name} {GATE_NOT_IN_SEED}",
                )
            )
            continue

        if gate_name == "speed_zone_violation":
            verdict = _eval_speed_zone_violation(
                gate_value.max,
                snapshot,
                effective_zone_limits(
                    speed_zones,
                    gates,
                    site_policy,
                    robot_top_speed_mps,
                    robot_top_speed_source,
                    mask_served=speed_mask_served,
                ),
                speed_zones or [],
            )
        elif gate_name == "forbidden_zone_entry":
            verdict = _eval_forbidden_zone_entry(gate_value.max, snapshot, forbidden_zones or [])
        elif gate_name == "max_speed_mps":
            ceiling, seed_ceiling = effective_speed_ceiling(gates, site_policy)
            provenance = ""
            if site_policy is not None and site_policy.speed_limit_mps is not None:
                provenance = f" (site policy; seed {seed_ceiling:.2f})"
            verdict = _eval_max_speed(ceiling, snapshot, provenance)  # type: ignore[arg-type]
        elif gate_name == "min_clearance_m":
            floor, seed_floor = effective_clearance_floor(gates, site_policy)
            provenance = ""
            if site_policy is not None and site_policy.min_clearance_m is not None:
                provenance = f" (site policy; seed {seed_floor:.2f})"
            verdict = _eval_min_clearance(floor, snapshot, provenance)  # type: ignore[arg-type]
        else:
            verdict = _evaluate_single_gate(gate_name, gate_value, snapshot)
        verdicts.append(verdict)

    return gate_results_from_verdicts(verdicts)


# Source tags appended to verdict messages so CI logs show which
# pipeline drove the decision (needed to debug parity drift).
_SOURCE_ROSBAG: str = "rosbag"
_SOURCE_STREAM: str = "stream"
_SOURCE_CONTACT: str = "contact"
_SOURCE_GROUND_TRUTH: str = "ground-truth"
_SOURCE_NAV2: str = "nav2"

_EMPTY_GROUND_TRUTH: str = "the ground-truth pose stream recorded no sample"

SpeedTrack = list[tuple[float, float, float, float, float]]


def _samples_noun(source: str, streamed: str) -> str:
    """Name the samples a coverage gap describes, given the source that produced them.

    Args:
        source: The source tag the verdict carries.
        streamed: What to call the samples when the collector's own topic
            streams produced them.

    Returns:
        ``streamed`` for the collector's streams, else the source tag itself.
    """
    return streamed if source == _SOURCE_STREAM else source


_TAG_SOURCES: dict[str, GateSource] = {
    _SOURCE_ROSBAG: "rosbag",
    _SOURCE_GROUND_TRUTH: "ground_truth",
}


def _recorded_source(source: str, stream: GateSource) -> GateSource:
    """Return the recording behind a source tag, *stream* for the collector's own stream."""
    return _TAG_SOURCES.get(source, stream)


def _source_text(source: str, snapshot: "MetricsSnapshot", stream: str) -> str:
    """Return a source tag as a verdict prints it, naming the stream samples ahead of a bag series.

    Args:
        source: The source tag the verdict was judged on.
        snapshot: The run's metrics.
        stream: The topic stream behind the series, ``odom`` or ``scan``.

    Returns:
        The tag, with the stamp the bag's own samples start at when the
        stream's samples are put ahead of them.
    """
    rb = snapshot.rosbag_metrics
    start = rb.stream_heads.get(stream) if rb is not None and source == _SOURCE_ROSBAG else None
    if start is None:
        return source
    return f"{source} from t={start:.1f} s, stream before"


def effective_speed_track(
    snapshot: "MetricsSnapshot",
) -> tuple[SpeedTrack, str, "SourceCoverage | None"]:
    """Return ``(track, source, coverage)``: the world-frame speed track the zones use.

    A ground-truth track is preferred over the rosbag track, and the
    rosbag track over the odom stream. A recorded ground-truth topic is
    chosen even when it holds no sample, because the other tracks are
    then not the robot's world pose. Every candidate is already in the
    world frame, and every one is returned on absolute simulator-clock
    seconds: a bag's samples count from its earliest stamp, so that stamp
    is added back and the time a verdict prints names the same instant
    whichever source measured it. An empty result means no world-frame
    speed samples exist and the zone gate is inconclusive. The coverage
    is the chosen source's own, and ``None`` for an engine-recorded
    track, which is not judged.
    """
    if snapshot.ground_truth_speed_track or snapshot.ground_truth_coverage is not None:
        return (
            snapshot.ground_truth_speed_track,
            _SOURCE_GROUND_TRUTH,
            snapshot.ground_truth_coverage,
        )
    rb = snapshot.rosbag_metrics
    if rb is not None and rb.speed_track:
        offset = rb.first_stamp_s or 0.0
        return (
            [(t + offset, x, y, yaw, v) for t, x, y, yaw, v in rb.speed_track],
            _SOURCE_ROSBAG,
            coverage_from_stamps(t + offset for t, _, _, _, _ in rb.speed_track),
        )
    return snapshot.speed_track, _SOURCE_STREAM, snapshot.odom_coverage


class TrackEnd(NamedTuple):
    """Where the run's world-frame track ended.

    Attributes:
        pose: The last sample's world-frame ``(x, y, yaw)``. ``None`` when
            the track holds no sample, when its subscriber exited, or when
            its source went silent more than
            :data:`SOURCE_SILENCE_LIMIT_S` before the run ended, so its
            last sample is not where the robot ended.
        source: The track's source tag.
        tail_silence_s: How long before the run ended the source took its
            last sample, set only when that silence is why *pose* is
            ``None``.
    """

    pose: tuple[float, float, float] | None
    source: str
    tail_silence_s: float | None


def track_end(snapshot: "MetricsSnapshot") -> TrackEnd:
    """Return where the track :func:`effective_speed_track` ranks ended.

    Args:
        snapshot: The run's metrics.

    Returns:
        The last sample's pose, or the reason it is not where the robot
        ended.
    """
    track, source, coverage = effective_speed_track(snapshot)
    if not track:
        return TrackEnd(None, source, None)
    tail = _tail_silence_s(coverage, snapshot)
    exited = coverage is not None and coverage.reader_exit is not None
    if tail is not None and (exited or tail > SOURCE_SILENCE_LIMIT_S):
        return TrackEnd(None, source, tail)
    _, x, y, yaw, _ = track[-1]
    return TrackEnd((x, y, yaw), source, None)


def track_pose_at(
    snapshot: "MetricsSnapshot", instant_s: float
) -> tuple[float, float, float] | None:
    """Return where the track :func:`effective_speed_track` ranks had the robot at *instant_s*.

    Args:
        snapshot: The run's metrics.
        instant_s: An absolute simulator-clock time.

    Returns:
        The world-frame ``(x, y, yaw)`` of the last sample at or before
        *instant_s*, or ``None`` when the track holds no sample that early.
    """
    track, _, _ = effective_speed_track(snapshot)
    earlier = [sample for sample in track if sample[0] <= instant_s]
    if not earlier:
        return None
    _, x, y, yaw, _ = max(earlier, key=lambda sample: sample[0])
    return (x, y, yaw)


def end_pose_instant_text(instant: "EndPoseInstant") -> str:
    """Return the words that name the instant a navigation's end position was read at."""
    if instant == "nav2_result":
        return "when Nav2 sent its result"
    if instant == "goal_client_return":
        return "when the goal client returned"
    return "at the track's last sample"


def goal_line_m(tolerance_m: float) -> float:
    """Return how far from the goal a reported success may be and still count as reached.

    Args:
        tolerance_m: The position tolerance of Nav2's goal checker.
    """
    return tolerance_m + GOAL_ARRIVAL_ALLOWANCE_M


def count_forbidden_zone_entries(
    snapshot: "MetricsSnapshot",
    forbidden_zones: "list[ForbiddenZone] | None",
) -> int | None:
    """Return the entries into any forbidden zone along the run's world-frame track.

    Entries are events, not samples: one per transition from outside
    every zone to inside any of them, so lingering inside a zone counts
    once. A track that starts inside a zone counts that as an entry.
    Zone boxes are world-frame and their bounds are inclusive, and the
    track is the one :func:`effective_speed_track` returns.

    Args:
        snapshot: Measured metrics from the run.
        forbidden_zones: The seed's ``layout.forbidden_zones``.

    Returns:
        The number of entry events, ``0`` when the seed defines no zone,
        or ``None`` when the run recorded no world-frame track.
    """
    if not forbidden_zones:
        return 0
    track, _, _ = effective_speed_track(snapshot)
    if not track:
        return None
    return _count_zone_entries(track, forbidden_zones)


def _count_zone_entries(track: SpeedTrack, forbidden_zones: "list[ForbiddenZone]") -> int:
    """Count the clear to in-zone transitions along *track*."""
    boxes = [(z.x_min, z.x_max, z.y_min, z.y_max) for z in forbidden_zones]
    entries = 0
    inside = False
    for _, x, y, _, _ in track:
        now_inside = any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in boxes)
        if now_inside and not inside:
            entries += 1
        inside = now_inside
    return entries


SPEED_MEASUREMENT_TOLERANCE_MPS: float = 0.02
"""Speed a sample may read above a limit before it counts as over the limit.

Odometry twist readings vary around the commanded speed (the reference stack
measures a 0.010 to 0.014 m/s standard deviation, with peaks 0.02 above the
command at both 0.14 and 0.26 m/s), so a single sample inside that band is
measurement noise, not a robot that sped up. The speed mask asks Nav2 for the
same margin below the limit.
"""

SPEED_DWELL_S: float = 0.2
"""How long a speed must stay above its limit before it counts as an event.

The speed mask holds a faster robot just under a zone limit, inside the
measurement tolerance, so any sample-to-sample swing of the measured speed
larger than that tolerance crosses the threshold. A source whose noise is larger
than the tolerance crosses it many times a second: the Carter articulation's
chassis velocity on Isaac Sim moves by up to 0.17 m/s between physics steps,
where a TurtleBot3 odometry sample on Gazebo moves by 0.03 m/s. Counting
bare crossings would report correct slowing as hundreds of violations. The
run-wide ceiling has no mask, but a robot whose own speed cap is the site
limit cruises inside the same tolerance, on the same odometry noise.
Requiring the excursion to last through the dwell separates a robot driving
over the limit from one reading over it in single samples. On the Gazebo
reference robot the longest stretch the dwell leaves uncounted is 0.193 s
and the shortest it counts is 0.236 s. The slowest source's sample period
(34 ms) fits six times into the dwell.
"""

# Stamps are decimal fractions of a second, and two stamps exactly the dwell
# apart subtract to just under it about half the time.
_DWELL_SLACK_S: float = 1e-6


def _held_for_dwell(start_t: float, end_t: float) -> bool:
    return end_t - start_t + _DWELL_SLACK_S >= SPEED_DWELL_S


def _sustained_excursions(
    samples: "Iterable[tuple[float, float, float | None, int]]",
) -> list[tuple[float, float, float, int]]:
    """Find the excursions in a speed series that were held for the dwell.

    An excursion opens on a sample reading more than
    :data:`SPEED_MEASUREMENT_TOLERANCE_MPS` above its limit, holds while the
    speed stays above that limit under the same key, and closes on the first
    sample that falls to the limit, changes key, or has no limit. A sample
    is in effect until the next one arrives, so the excursion lasts from its
    opening sample to the sample that closed it, or to the last sample when
    the series ends inside it.

    Args:
        samples: Ordered ``(t, speed, limit, key)`` samples; ``limit`` is
            ``None`` where no limit applies.

    Returns:
        Each excursion held for :data:`SPEED_DWELL_S` as ``(start_t,
        end_t, peak_speed, key)``.
    """
    excursions: list[tuple[float, float, float, int]] = []
    start: float | None = None
    peak = 0.0
    key = -1
    last_t: float | None = None
    for t, speed, limit, here in samples:
        if start is not None and (limit is None or here != key or speed <= limit):
            if _held_for_dwell(start, t):
                excursions.append((start, t, peak, key))
            start = None
        if start is None:
            if limit is not None and speed > limit + SPEED_MEASUREMENT_TOLERANCE_MPS:
                start, key, peak = t, here, speed
        else:
            peak = max(peak, speed)
        last_t = t
    if start is not None and last_t is not None and _held_for_dwell(start, last_t):
        excursions.append((start, last_t, peak, key))
    return excursions


def speed_zone_excursions(
    track: SpeedTrack,
    speed_zones: "list[SpeedZone]",
    limits: list[ZoneLimit],
) -> tuple[list[tuple[float, float, float, int]], dict[int, float]]:
    """Find sustained over-limit excursions inside speed zone cores.

    An excursion opens on a sample inside a core reading more than
    :data:`SPEED_MEASUREMENT_TOLERANCE_MPS` above the binding limit, holds
    while the speed stays above that limit, and closes on the first sample
    at the limit, in another binding zone, or outside the core. Only
    excursions held for :data:`SPEED_DWELL_S` are returned. Where
    cores overlap the lowest limit applies.

    Args:
        track: Ordered world-frame ``(t, x, y, yaw, speed)`` samples.
        speed_zones: The seed's speed zones, in seed order.
        limits: The limit that applies per zone, aligned with *speed_zones*.

    Returns:
        ``(excursions, peaks)``: each excursion as ``(start_t, end_t,
        peak_speed, zone_index)`` for the zone whose limit applied, and the
        peak speed observed inside each zone core that was entered, keyed by
        zone index.
    """
    peaks: dict[int, float] = {}

    def samples() -> "Iterator[tuple[float, float, float | None, int]]":
        for t, x, y, _, speed in track:
            inside = [i for i, zone in enumerate(speed_zones) if zone.contains(x, y)]
            for i in inside:
                peaks[i] = max(peaks[i], speed) if i in peaks else speed
            if inside:
                here = min(inside, key=lambda i: limits[i].limit_mps)
                yield t, speed, limits[here].limit_mps, here
            else:
                yield t, speed, None, -1

    return _sustained_excursions(samples()), peaks


def speed_excursions(
    series: list[tuple[float, float]], ceiling: float
) -> list[tuple[float, float, float]]:
    """Find sustained excursions of a timed speed series above a run-wide ceiling.

    The same rule as :func:`speed_zone_excursions` with one limit
    everywhere: an excursion opens above the ceiling plus the measurement
    tolerance, holds above the ceiling, and counts once it was held for
    :data:`SPEED_DWELL_S`.

    Args:
        series: Ordered ``(t, speed)`` samples.
        ceiling: The speed the whole run must stay under.

    Returns:
        Each counted excursion as ``(start_t, end_t, peak_speed)``.
    """
    excursions = _sustained_excursions((t, v, ceiling, 0) for t, v in series)
    return [(start, end, peak) for start, end, peak, _ in excursions]


def _zone_limit_text(limit_mps: float) -> str:
    return f"the {limit_mps:.2f} m/s limit (+{SPEED_MEASUREMENT_TOLERANCE_MPS:.2f} m/s tolerance)"


def _eval_speed_zone_violation(
    threshold: int,
    snapshot: "MetricsSnapshot",
    limits: list[ZoneLimit],
    speed_zones: "list[SpeedZone]",
) -> GateVerdict:
    """Evaluate the speed_zone_violation gate.

    Skipped when no world-frame speed samples exist: the measurement is
    absent, not known-bad. Per-zone peaks are always listed, so a reader
    sees the robot staying under the limit, not just that no event fired.
    """
    expected = f"max: {threshold} ({', '.join(z.description for z in limits)})"
    if not limits:
        logger.warning("speed_zone_violation gate skipped: no speed zones defined")
        return GateVerdict(
            gate_name="speed_zone_violation",
            status=GateStatus.SKIPPED,
            expected=f"max: {threshold}",
            actual="no speed zones",
            message="SKIP: no speed zones defined, speed-zone check inconclusive",
        )
    track, source, coverage = effective_speed_track(snapshot)
    if not track:
        unavailable = _EMPTY_GROUND_TRUTH if source == _SOURCE_GROUND_TRUTH else None
        logger.warning(
            "speed_zone_violation gate skipped: %s",
            unavailable
            or "no world-frame speed samples (spawn-anchored odom with no ground-truth track)",
        )
        return GateVerdict(
            gate_name="speed_zone_violation",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="no world-frame speed data",
            message=(
                f"SKIP: {unavailable or 'world-frame speed track unavailable'}, "
                "speed-zone check inconclusive"
            ),
            source=_recorded_source(source, "odom"),
        )
    excursions, peaks = speed_zone_excursions(track, speed_zones, limits)
    n = len(excursions)
    gap = _coverage_gap(coverage, snapshot, failed_before_exit=n > threshold)
    if gap is not None:
        noun = _samples_noun(source, "odometry")
        logger.warning("speed_zone_violation gate skipped: %s samples %s", noun, gap)
        return GateVerdict(
            gate_name="speed_zone_violation",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="incomplete speed track",
            message=(
                f"SKIP: {noun} samples do not cover the run ({gap}), speed-zone check inconclusive"
            ),
            source=_recorded_source(source, "odom"),
        )

    ok = n <= threshold
    status = GateStatus.PASSED if ok else GateStatus.FAILED
    tag = "PASS" if ok else "FAIL"
    noun = "event" if n == 1 else "events"
    head = f"{tag}: {n} over-limit {noun}"
    if n:
        start, end, peak, index = excursions[0]
        zone = limits[index].zone_class
        if limits[index].mask_note is not None:
            zone += f"; {limits[index].mask_note}"
        head += (
            f" (max allowed: {threshold}): over {_zone_limit_text(limits[index].limit_mps)} "
            f"for {end - start:.2f} s from t={start:.1f} s "
            f"in zone {index} ({zone}), peak {peak:.3f} m/s"
        )
    peak_parts: list[str] = []
    for zone_limit in limits:
        peak = peaks.get(zone_limit.index)
        label = f"zone {zone_limit.index} ({zone_limit.zone_class})"
        if peak is None:
            peak_parts.append(f"{label} not entered")
            continue
        limit_text = _zone_limit_text(zone_limit.limit_mps)
        if peak <= zone_limit.limit_mps + SPEED_MEASUREMENT_TOLERANCE_MPS:
            peak_parts.append(f"{label} peak {peak:.3f} m/s, within {limit_text}")
        elif any(index == zone_limit.index for _, _, _, index in excursions):
            peak_parts.append(f"{label} peak {peak:.3f} m/s, over {limit_text}")
        else:
            peak_parts.append(
                f"{label} peak {peak:.3f} m/s, over {limit_text} "
                f"for less than {SPEED_DWELL_S:.2f} s at a time"
            )
    return GateVerdict(
        gate_name="speed_zone_violation",
        status=status,
        expected=expected,
        actual=f"{n} {noun}",
        message=f"{head}; {', '.join(peak_parts)} [{_source_text(source, snapshot, 'odom')}]",
    )


def _eval_forbidden_zone_entry(
    threshold: int,
    snapshot: "MetricsSnapshot",
    forbidden_zones: "list[ForbiddenZone]",
) -> GateVerdict:
    """Evaluate the forbidden_zone_entry gate.

    Counts on the same world-frame track the speed-zone gate reads.
    Skipped when no zones are given, when no such track exists, or when
    the source behind it stopped covering the run and its samples do not
    fail the gate: the measurement is absent, not known-bad.
    """
    expected = f"max: {threshold}"
    if not forbidden_zones:
        logger.warning("forbidden_zone_entry gate skipped: no forbidden zones defined")
        return GateVerdict(
            gate_name="forbidden_zone_entry",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="no forbidden zones",
            message="SKIP: no forbidden zones defined, forbidden-zone check inconclusive",
        )
    track, source, coverage = effective_speed_track(snapshot)
    if not track:
        unavailable = _EMPTY_GROUND_TRUTH if source == _SOURCE_GROUND_TRUTH else None
        logger.warning(
            "forbidden_zone_entry gate skipped: %s",
            unavailable
            or "no world-frame positions (spawn-anchored odom with no ground-truth track)",
        )
        return GateVerdict(
            gate_name="forbidden_zone_entry",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="no world-frame data",
            message=(
                f"SKIP: {unavailable or 'world-frame position unavailable'}, "
                "forbidden-zone check inconclusive"
            ),
            source=_recorded_source(source, "odom"),
        )
    entries = _count_zone_entries(track, forbidden_zones)
    gap = _coverage_gap(coverage, snapshot, failed_before_exit=entries > threshold)
    if gap is not None:
        noun = _samples_noun(source, "odometry")
        logger.warning("forbidden_zone_entry gate skipped: %s samples %s", noun, gap)
        return GateVerdict(
            gate_name="forbidden_zone_entry",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="incomplete position track",
            message=(
                f"SKIP: {noun} samples do not cover the run ({gap}), "
                "forbidden-zone check inconclusive"
            ),
            source=_recorded_source(source, "odom"),
        )
    return _eval_max_int(
        "forbidden_zone_entry",
        threshold,
        entries,
        ("entry", "entries"),
        source=_source_text(source, snapshot, "odom"),
    )


def _effective_max_speed(
    snapshot: "MetricsSnapshot",
) -> tuple["float | None", str, "SourceCoverage | None"]:
    """Return ``(max_speed_mps, source, coverage)``, preferring rosbag when set."""
    rb = snapshot.rosbag_metrics
    if rb is not None and rb.max_speed_mps is not None:
        offset = rb.first_stamp_s or 0.0
        return (
            rb.max_speed_mps,
            _SOURCE_ROSBAG,
            coverage_from_stamps(t + offset for t, _ in rb.speed_samples),
        )
    return snapshot.max_speed_mps, _SOURCE_STREAM, snapshot.odom_coverage


def _effective_speed_series(snapshot: "MetricsSnapshot") -> list[tuple[float, float]]:
    """Return the timed ``(t, speed)`` series behind the ceiling gate's reading.

    The rosbag's series when the gate reads the rosbag, else the odom
    stream's, both on absolute simulator-clock seconds. Empty when the run
    recorded no timed series, in which case the gate judges the peak
    sample alone.
    """
    rb = snapshot.rosbag_metrics
    if rb is not None and rb.max_speed_mps is not None:
        offset = rb.first_stamp_s or 0.0
        return [(t + offset, v) for t, v in rb.speed_samples]
    return list(snapshot.speed_samples)


def _evaluate_single_gate(
    gate_name: str,
    gate_value: object,
    snapshot: "MetricsSnapshot",
) -> GateVerdict:
    """Dispatch to the correct comparator for *gate_name*.

    Args:
        gate_name: Field name from ``GateConfig``.
        gate_value: The threshold object (``GateMaxInt``, ``GateMinNumber``,
            ``GateMaxNumber``, or ``bool``).
        snapshot: Measured metrics.

    Returns:
        A populated :class:`GateVerdict`.
    """
    if gate_name == "collisions":
        count = snapshot.collision_count
        # A silence past the limit is also a gap the recording check names, and
        # the coverage text names it as the silence it is.
        gap = None if count is None else _contact_coverage_gap(snapshot)
        if gap is not None:
            reason = f"contact stream does not cover the run ({gap})"
        else:
            reason = snapshot.contact_source_error
            if reason is None and count is None:
                reason = "contact sensor unavailable"
        if reason is not None:
            logger.warning("collisions gate skipped: %s", reason)
            return GateVerdict(
                gate_name=gate_name,
                status=GateStatus.SKIPPED,
                expected=f"max: {gate_value.max}",  # type: ignore[union-attr]
                actual=(
                    "no contact data"
                    if count is None
                    else f"{_counted(count, _COLLISION_NOUNS)} (incomplete)"
                ),
                message=f"SKIP: {reason}, collision gate inconclusive",
                source="isaac_contacts" if snapshot.engine == "isaac" else "contact_recording",
            )
        verdict = _eval_max_int(
            gate_name,
            gate_value.max,
            count,
            _COLLISION_NOUNS,
            source=_SOURCE_CONTACT,
        )
        # With max 0 a FAIL rests on a recorded contact, and a lost message cannot add one.
        if snapshot.contact_recording_unchecked is not None and (
            verdict.status is GateStatus.PASSED or gate_value.max > 0  # type: ignore[union-attr]
        ):
            verdict.message += f"; {snapshot.contact_recording_unchecked}"
        return verdict

    if gate_name == "goal_reached":
        return _eval_goal_reached(gate_value, snapshot)  # type: ignore[arg-type]

    if gate_name == "max_speed_mps":
        return _eval_max_speed(gate_value.max, snapshot)  # type: ignore[union-attr]

    # Defensive; should not be reachable if _GATE_ORDER is in sync.
    return GateVerdict(
        gate_name=gate_name,
        status=GateStatus.SKIPPED,
        message=f"SKIP: unknown gate '{gate_name}'",
    )


_COLLISION_NOUNS = ("collision", "collisions")


def _counted(count: int, nouns: tuple[str, str]) -> str:
    """Return *count* with the singular or plural of *nouns*."""
    return f"{count} {nouns[0] if count == 1 else nouns[1]}"


def _eval_max_int(
    gate_name: str,
    threshold: int,
    measured: int,
    nouns: tuple[str, str],
    source: str | None = None,
) -> GateVerdict:
    """Evaluate a 'measured <= max' integer gate.

    When supplied, *source* is appended to the verdict message as a
    ``[tag]`` suffix identifying the measurement pipeline.
    """
    ok = measured <= threshold
    status = GateStatus.PASSED if ok else GateStatus.FAILED
    tag = "PASS" if ok else "FAIL"
    src_suffix = f" [{source}]" if source else ""
    counted = _counted(measured, nouns)
    return GateVerdict(
        gate_name=gate_name,
        status=status,
        expected=f"max: {threshold}",
        actual=counted,
        message=f"{tag}: {counted} (max allowed: {threshold}){src_suffix}",
    )


def _eval_min_clearance(
    threshold: float,
    snapshot: "MetricsSnapshot",
    provenance: str = "",
) -> GateVerdict:
    """Evaluate the min_clearance_m gate.

    The reading is the robot's outline on its world-frame track against
    every body SimSentry put in the world, measured by the runner
    (:mod:`simsentry.eval.world_clearance`). An overlap reads below zero
    and fails any floor. The gate is skipped, never passed, when the run
    gives no reading (the snapshot says why) or the track's source stopped
    covering the run while its samples do not fail the gate. It is skipped
    too when the samples are at or over the floor and two of them lie more than
    :data:`TRACK_GAP_LIMIT_S` apart, or a gap between two samples allows a
    clearance under the floor. A pass names the longest gap between the
    samples it rests on. *provenance* is appended to the ``expected``
    string when a site policy replaced the seed's threshold.
    """
    expected = f"min: {threshold:.2f} m{provenance}"
    measured = snapshot.min_clearance_m
    source = snapshot.clearance_source or _SOURCE_STREAM
    if measured is None:
        reason = snapshot.clearance_skip_reason or "the run was not measured"
        logger.warning("min_clearance_m gate skipped: %s", reason)
        return GateVerdict(
            gate_name="min_clearance_m",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual="no reading",
            message=f"SKIP: {reason}, clearance gate inconclusive",
        )
    _, _, coverage = effective_speed_track(snapshot)
    gap = _coverage_gap(coverage, snapshot, failed_before_exit=measured < threshold)
    if gap is not None:
        noun = _samples_noun(source, "odom")
        logger.warning("min_clearance_m gate skipped: %s samples %s", noun, gap)
        return GateVerdict(
            gate_name="min_clearance_m",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual=f"{measured:.3f} m (incomplete)",
            message=(
                f"SKIP: {noun} samples do not cover the run ({gap}), clearance gate inconclusive"
            ),
            source=_recorded_source(source, "odom"),
        )

    ok = measured >= threshold
    where = f"{snapshot.clearance_body} at t={snapshot.min_clearance_stamp_s:.1f} s"
    stamps = [t for t, _ in snapshot.clearance_samples]
    widest, widest_after = 0.0, None
    for a, b in zip(stamps, stamps[1:]):
        # Rounded stamps 0.5 s apart can differ by 0.5000000000000001, so the width is rounded too.
        width = round(b - a, STAMP_DECIMALS)
        if width > widest:
            widest, widest_after = width, a
    if ok and widest_after is not None and widest > TRACK_GAP_LIMIT_S:
        reason = (
            f"the world-frame track has a {widest:.3f} s gap after t={widest_after:.3f} s, "
            "so the clearance between its samples is unknown"
        )
        logger.warning("min_clearance_m gate skipped: %s", reason)
        return GateVerdict(
            gate_name="min_clearance_m",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual=f"{measured:.3f} m (a {widest:.3f} s gap)",
            message=f"SKIP: {reason}, clearance gate inconclusive",
            source=_recorded_source(source, "odom"),
        )
    gap_bound = snapshot.clearance_gap
    if ok and gap_bound is not None and gap_bound.bound_m < threshold:
        width = gap_bound.end_s - gap_bound.start_s
        reason = (
            f"the track's samples at t={gap_bound.start_s:.3f} s and t={gap_bound.end_s:.3f} s "
            f"are {width:.3f} s apart, and between them the robot could have come within "
            f"{max(gap_bound.bound_m, 0.0):.3f} m of {gap_bound.body}, under the required "
            f"{threshold:.2f} m"
        )
        logger.warning("min_clearance_m gate skipped: %s", reason)
        return GateVerdict(
            gate_name="min_clearance_m",
            status=GateStatus.SKIPPED,
            expected=expected,
            actual=f"{measured:.3f} m (a {width:.3f} s gap)",
            message=f"SKIP: {reason}, clearance gate inconclusive",
        )
    spacing = f", samples at most {widest:.2f} s apart" if widest_after is not None else ""
    head = (
        f"PASS: min clearance {measured:.3f} m, at least the required {threshold:.2f} m "
        f"[{_source_text(source, snapshot, 'odom')}], nearest {where}{spacing}"
        if ok
        else f"FAIL: min clearance {measured:.3f} m, below the required {threshold:.2f} m "
        f"[{_source_text(source, snapshot, 'odom')}] from the robot's outline to {where}"
    )
    return GateVerdict(
        gate_name="min_clearance_m",
        status=GateStatus.PASSED if ok else GateStatus.FAILED,
        expected=expected,
        actual=f"{measured:.3f} m",
        message=head,
        source=_recorded_source(source, "odom"),
    )


def _success_distance_text(snapshot: "MetricsSnapshot", distance: float, relation: str) -> str:
    """Return a reported success's distance text, with the limit the distance is *relation*."""
    where = f"{distance:.2f} m from the goal {end_pose_instant_text(snapshot.end_pose_instant)}"
    if snapshot.goal_tolerance_m is None:
        return where
    return (
        f"{where}, {relation} {goal_line_m(snapshot.goal_tolerance_m):.2f} m: "
        f"{snapshot.goal_tolerance_source} {snapshot.goal_tolerance_m:.2f} m, plus "
        f"{GOAL_ARRIVAL_ALLOWANCE_M:.2f} m for Nav2's localization error"
    )


def _eval_goal_reached(
    required: bool,
    snapshot: "MetricsSnapshot",
) -> GateVerdict:
    """Evaluate the goal_reached gate.

    When the seed sets ``goal_reached: true``, the gate passes only if
    ``snapshot.goal_reached`` is ``True``. Every verdict names how far
    from the goal the robot was, from the world-frame track the run
    recorded. For a reported success that is the robot's position when
    Nav2 sent its result, at the goal client's return when that time cannot
    be converted to simulation time, or at the track's last sample when no
    clock sample marks the end, and the verdict says which. It also names
    the limit the distance was judged against. A navigation stack that
    reported the goal reached with the robot beyond that limit fails as
    unverified.
    A stack that never reported it fails with what it reported instead
    and the distance the robot stopped short by. A run whose track is
    empty, stopped early or lost its subscriber says Nav2's report stands
    alone. When the seed sets ``goal_reached: false``, the gate is
    effectively disabled (always passes).
    """
    if not required:
        return GateVerdict(
            gate_name="goal_reached",
            status=GateStatus.PASSED,
            expected="false (not required)",
            actual=str(snapshot.goal_reached).lower(),
            message="PASS: goal_reached not required by seed",
        )

    ok = snapshot.goal_reached
    distance = snapshot.end_distance_to_goal_m
    end = track_end(snapshot)
    source = end.source
    reason = (
        "no world-frame track was recorded"
        if end.tail_silence_s is None
        else f"the world-frame track ended {end.tail_silence_s:.0f} s before the run did"
    )
    if not ok and snapshot.nav_reported_status == "succeeded" and distance is not None:
        return GateVerdict(
            gate_name="goal_reached",
            status=GateStatus.FAILED,
            expected="true",
            actual=f"false ({distance:.2f} m from goal)",
            message=(
                "FAIL: Nav2 reported success with the robot "
                f"{_success_distance_text(snapshot, distance, 'more than')} [{source}]"
            ),
        )
    if not ok:
        outcome, short = _NAV_OUTCOME_TEXT.get(
            snapshot.nav_reported_status or "", _NAV_OUTCOME_UNKNOWN
        )
        if distance is None:
            return GateVerdict(
                gate_name="goal_reached",
                status=GateStatus.FAILED,
                expected="true",
                actual=f"false ({short})",
                message=f"FAIL: {outcome}; {reason} [{_SOURCE_NAV2}]",
            )
        return GateVerdict(
            gate_name="goal_reached",
            status=GateStatus.FAILED,
            expected="true",
            actual=f"false ({short}, {distance:.2f} m from goal)",
            message=(
                f"FAIL: {outcome}, and the robot ended {distance:.2f} m from the goal [{source}]"
            ),
        )
    if distance is None:
        logger.warning("goal_reached gate passed on Nav2's report alone: %s", reason)
        message = (
            f"PASS: Nav2 reported success; {reason}, {GOAL_NOT_CROSS_CHECKED} [{_SOURCE_NAV2}]"
        )
    else:
        verb = "ended" if snapshot.end_pose_instant == "last_sample" else "was"
        message = (
            f"PASS: the robot {verb} "
            f"{_success_distance_text(snapshot, distance, 'within')} [{source}]"
        )
    return GateVerdict(
        gate_name="goal_reached",
        status=GateStatus.PASSED,
        expected="true",
        actual="true",
        message=message,
    )


def _eval_max_speed(
    threshold: float,
    snapshot: "MetricsSnapshot",
    provenance: str = "",
) -> GateVerdict:
    """Evaluate the max_speed_mps gate.

    The gate fails on a sustained excursion above the ceiling, judged by
    the rule :func:`speed_excursions` shares with the zone gate, and always
    reports the peak sample. A run that recorded no timed speed series is
    judged on that peak alone. If no odometry data was received
    (``max_speed_mps is None``), or the source behind the reading stopped
    covering the run and its samples do not fail the gate, the gate is
    skipped; the measurement is absent, not known-bad. *provenance* is
    appended to the ``expected`` string when a site policy replaced the
    seed's threshold. The verdict message itself
    shows only the threshold that applies.
    """
    measured, source, coverage = _effective_max_speed(snapshot)
    if measured is None:
        logger.warning("max_speed_mps gate skipped: no odometry data received")
        return GateVerdict(
            gate_name="max_speed_mps",
            status=GateStatus.SKIPPED,
            expected=f"max: {threshold:.2f} m/s{provenance}",
            actual="no odom data",
            message="SKIP: no odometry data available, speed gate inconclusive",
            source=_recorded_source(source, "odom"),
        )
    series = _effective_speed_series(snapshot)
    excursions = speed_excursions(series, threshold)
    failed = bool(excursions) if series else measured > threshold
    gap = _coverage_gap(coverage, snapshot, failed_before_exit=failed)
    if gap is not None:
        noun = _samples_noun(source, "odometry")
        logger.warning("max_speed_mps gate skipped: %s samples %s", noun, gap)
        return GateVerdict(
            gate_name="max_speed_mps",
            status=GateStatus.SKIPPED,
            expected=f"max: {threshold:.2f} m/s{provenance}",
            actual=f"{measured:.3f} m/s (incomplete)",
            message=(f"SKIP: {noun} samples do not cover the run ({gap}), speed gate inconclusive"),
            source=_recorded_source(source, "odom"),
        )

    limit_text = (
        f"the {threshold:.2f} m/s limit (+{SPEED_MEASUREMENT_TOLERANCE_MPS:.2f} m/s tolerance)"
    )
    shown = _source_text(source, snapshot, "odom")
    ok = not failed
    if not series:
        message = (
            f"{'PASS' if ok else 'FAIL'}: max speed {measured:.3f} m/s, "
            f"{'within' if ok else 'over'} the {threshold:.2f} m/s limit, "
            f"judged on the peak sample [{shown}]"
        )
    elif not ok:
        start, end, peak = excursions[0]
        count = f", first of {len(excursions)} events" if len(excursions) > 1 else ""
        message = (
            f"FAIL: over {limit_text} for {end - start:.2f} s from t={start:.1f} s, "
            f"peak {peak:.3f} m/s{count} [{shown}]"
        )
    elif measured <= threshold + SPEED_MEASUREMENT_TOLERANCE_MPS:
        message = f"PASS: max speed {measured:.3f} m/s, within {limit_text} [{shown}]"
    else:
        message = (
            f"PASS: max speed {measured:.3f} m/s, over {limit_text} "
            f"for less than {SPEED_DWELL_S:.2f} s at a time [{shown}]"
        )
    return GateVerdict(
        gate_name="max_speed_mps",
        status=GateStatus.PASSED if ok else GateStatus.FAILED,
        expected=f"max: {threshold:.2f} m/s{provenance}",
        actual=f"{measured:.3f} m/s",
        message=message,
    )


def format_gate_table(results: GateResults) -> str:
    """Render gate results as a fixed-width ASCII table for CI logs.

    Args:
        results: The :class:`GateResults` returned by
            :func:`evaluate_gates`.

    Returns:
        A multi-line string with columns Gate, Expected, Actual, Status.
    """
    col_gate = 24
    col_expected = 22
    col_actual = 20
    col_status = 8

    header = (
        f"{'Gate':<{col_gate}}"
        f"{'Expected':<{col_expected}}"
        f"{'Actual':<{col_actual}}"
        f"{'Status':<{col_status}}"
    )
    sep = "-" * len(header)

    lines: list[str] = [sep, header, sep]

    for v in results.verdicts:
        status_str = v.status.value.upper()
        lines.append(
            f"{v.gate_name:<{col_gate}}"
            f"{v.expected:<{col_expected}}"
            f"{v.actual:<{col_actual}}"
            f"{status_str:<{col_status}}"
        )

    lines.append(sep)
    lines.append(results.summary)
    return "\n".join(lines)
