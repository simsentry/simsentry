# SPDX-License-Identifier: MIT
"""Markdown run summary generator for SimSentry.

Renders scenario results as a PR-facing markdown document. It holds a
headline verdict, a failed-gate table with measured values, and an
error/timeout table with the whole of each long message collapsed under
it. It says what Nav2 reported about every missed goal and how far its
localizer was off. Notes follow on drive limits that can explain a
timeout or a missed goal, and on robots that moved on their own before
the goal was sent. Then come notes on seed zones the nav stack was never
told about, skipped-gate notes, and a collapsed table of passed
scenarios. Output is deterministic for a given result set (stable
ordering, no generation timestamps), so ``simsentry report``
regenerates it byte-identically from replay bundles.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from simsentry.adapters.drive_preflight import describe_idle_drift
from simsentry.adapters.nav2 import NAV2_CONTAINER_LOG_NAME
from simsentry.aggregation import quoted_rep
from simsentry.drive_limits import explain_drive_limit
from simsentry.cpu_wait import (
    SuiteCpuWait,
    no_wait_counter_text,
    retried_runs_summary,
    retried_run_text,
)
from simsentry.isolation import CPUS_PER_WORKER, CpuSizing
from simsentry.eval.gates import (
    GATE_NOT_IN_SEED,
    GOAL_NOT_CROSS_CHECKED,
    GateStatus,
    nav_timeout_message,
)

if TYPE_CHECKING:
    from simsentry.eval.gates import GateVerdict
    from simsentry.runner import ScenarioResult

logger = logging.getLogger(__name__)

_SKIP_MESSAGE_PREFIX = "SKIP: "
_ARTIFACT_POINTER = (
    "The bundles are in `replays/` under the report directory. The GitHub template uploads that "
    "directory as the `replay-bundles` artifact, with one directory per seed id at its root. "
    "The GitLab template keeps the report directory's path in the job's artifacts. "
    "Point `--bundle` at a seed's directory."
)
_REPLAY_HOSTS: dict[str, str] = {
    "gazebo": (
        "A Gazebo bundle replays in the SimSentry Docker image, or on a host with simsentry, "
        "ROS 2 Humble, Nav2 and Gazebo Classic 11. "
        "One whose seed has dynamic actors also needs simsentry-pro and a valid license."
    ),
    "isaac": (
        "An Isaac bundle replays on an Isaac Sim host with simsentry-pro and a valid license."
    ),
}

# The error table's Detail cell holds at most this many characters of the
# message's first line, which keeps a row under 300 characters with its other
# cells and escapes. The whole message is collapsed under the table.
_DETAIL_CELL_LIMIT = 200

_BACKTICK_RUN_RE = re.compile(r"`+")


def _plural(count: int, noun: str, plural: str | None = None) -> str:
    """Return *count* with the correctly pluralized *noun*."""
    word = noun if count == 1 else (plural or f"{noun}s")
    return f"{count} {word}"


def format_wall_time(seconds: float) -> str:
    """Format a suite wall-clock span as whole seconds or minutes and seconds."""
    total = round(seconds)
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    return f"{minutes}m {secs}s"


def _escape_cell(text: str) -> str:
    """Make *text* safe inside a markdown table cell."""
    # An unescaped "<" starts an HTML tag, which GitHub strips: a C++
    # assertion's "shared_ptr<T>" would lose its "<T>".
    return text.replace("|", "\\|").replace("<", "\\<").replace("\n", " ")


def _failed_verdicts(result: "ScenarioResult") -> list["GateVerdict"]:
    if result.gate_evaluation is None:
        return []
    return [v for v in result.gate_evaluation.verdicts if v.status == GateStatus.FAILED]


def _is_inconclusive(result: "ScenarioResult") -> bool:
    """Whether an error-status result's defect is an unmeasured gate."""
    return result.error_kind == "gates_inconclusive"


def _is_out_of_envelope(result: "ScenarioResult") -> bool:
    """Whether an error-status result's defect is a robot too wide for the seed."""
    return result.error_kind == "robot_out_of_envelope"


def _headline(results: list["ScenarioResult"]) -> str:
    total = len(results)
    if total == 0:
        return "## SimSentry: no scenario results"

    passed = sum(1 for r in results if r.status == "passed")
    if passed == total:
        if total == 1:
            return "## SimSentry: 1 scenario passed"
        return f"## SimSentry: all {total} scenarios passed"

    failures = sum(1 for r in results if r.status == "failed")
    inconclusive = sum(1 for r in results if _is_inconclusive(r))
    out_of_envelope = sum(1 for r in results if _is_out_of_envelope(r))
    errors = sum(1 for r in results if r.status == "error") - inconclusive - out_of_envelope
    timeouts = sum(1 for r in results if r.status == "timeout")
    clauses = []
    if failures:
        clauses.append(f"{failures} failed")
    if inconclusive:
        clauses.append(_plural(inconclusive, "inconclusive scenario"))
    if out_of_envelope:
        clauses.append(
            _plural(
                out_of_envelope,
                "scenario the robot is too wide for",
                "scenarios the robot is too wide for",
            )
        )
    if errors:
        clauses.append(_plural(errors, "error"))
    if timeouts:
        clauses.append(_plural(timeouts, "timeout"))
    scenario_word = "scenario" if total == 1 else "scenarios"
    return f"## SimSentry: {passed} of {total} {scenario_word} passed ({', '.join(clauses)})"


def _metadata_line(
    results: list["ScenarioResult"],
    suites: list[str] | None,
    suite_wall_time_s: float | None,
) -> str | None:
    segments: list[str] = []
    robots = sorted({r.robot_model for r in results if r.robot_model})
    if robots:
        segments.append("+".join(robots))
    engines = sorted({r.engine for r in results})
    if engines:
        segments.append("+".join(engines))
    if suites:
        segments.append("+".join(suites))
    if suite_wall_time_s is not None:
        segments.append(f"{format_wall_time(suite_wall_time_s)} wall time")
    return " | ".join(segments) if segments else None


def workers_text(sizing: CpuSizing, cpu_wait: SuiteCpuWait | None = None) -> str:
    """Return how many Gazebo workers ran at once and why, for a report's workers line.

    Args:
        sizing: The worker count the suite was sized to.
        cpu_wait: What the suite read of its runs' waits for a CPU. Its runs
            run again and the worker count it ended with are named too.
    """
    budget = sizing.budget
    if sizing.actual < sizing.requested:
        text = (
            f"{sizing.actual} instead of the requested {sizing.requested}, because the run has "
            f"{budget.cpus:g} usable CPUs ({budget.limit}) and each worker needs "
            f"{CPUS_PER_WORKER}."
        )
    else:
        text = f"{sizing.actual}, on {budget.cpus:g} usable CPUs ({budget.limit})."
    if budget.measured_cpus is not None:
        text += f" The CPU probe measured {budget.measured_cpus:g} CPUs."
    again = None if cpu_wait is None else retried_runs_summary(cpu_wait)
    if again is not None:
        text += f" {again}"
    return text


def cpu_wait_blocks(cpu_wait: SuiteCpuWait, *, workers_line: bool) -> list[str]:
    """Return the summary's paragraphs on a suite's waits for a CPU.

    Args:
        cpu_wait: What the suite read.
        workers_line: Whether the summary has a workers line, which then
            already names the runs that ran again.
    """
    blocks = []
    if not cpu_wait.counter_live:
        blocks.append(f"CPU waits: {no_wait_counter_text()}")
    again = retried_runs_summary(cpu_wait)
    if again is not None and not workers_line:
        label = "Workers" if cpu_wait.workers_ended is not None else "CPU waits"
        blocks.append(f"{label}: {again}")
    lowered = cpu_wait.runs_that_lowered()
    named = [
        short
        for short in cpu_wait.retried_runs
        if short.max_concurrent_runs < 2 or short in lowered
    ]
    if named:
        blocks.append("\n".join(f"- {retried_run_text(short)}" for short in named))
    return blocks


def _all_green_line(results: list["ScenarioResult"]) -> str | None:
    checks = sum(r.gate_evaluation.passed for r in results if r.gate_evaluation is not None)
    metrics = [r.metrics for r in results if r.metrics is not None]
    # A None count means the signal was never measured (the matching gate
    # SKIPs); claiming zero here would be a silent pass in prose.
    collision_counts = [m.collision_count for m in metrics if m.collision_count is not None]
    zone_counts = [
        m.forbidden_zone_entries for m in metrics if m.forbidden_zone_entries is not None
    ]
    if checks == 0 and not collision_counts and not zone_counts:
        return None
    segments = [f"{_plural(checks, 'gate check')} passed"]
    if collision_counts:
        segments.append(_plural(sum(collision_counts), "collision"))
    if zone_counts:
        segments.append(_plural(sum(zone_counts), "zone entry", "zone entries"))
    return " | ".join(segments)


def _replay_block(seed_ids: list[str], replays_dir: Path) -> list[str]:
    commands = "\n".join(f"simsentry replay --bundle {Path(replays_dir) / s}" for s in seed_ids)
    return ["Replay locally:", f"```\n{commands}\n```"]


def _failed_section(failed: list["ScenarioResult"], replays_dir: Path | None) -> list[str]:
    rows: list[str] = []
    for r in failed:
        verdicts = _failed_verdicts(r)
        if not verdicts:
            rows.append(f"| {r.seed_id} | (not recorded) |  |  | {r.duration_s:.1f} s |")
            continue
        for i, v in enumerate(verdicts):
            scenario, duration = (r.seed_id, f"{r.duration_s:.1f} s") if i == 0 else ("", "")
            rows.append(
                f"| {scenario} | {v.gate_name} | {_escape_cell(v.actual)} "
                f"| {_escape_cell(v.expected)} | {duration} |"
            )
    table = "\n".join(
        [
            "| Scenario | Gate | Measured | Limit | Duration |",
            "| --- | --- | --- | --- | --- |",
            *rows,
        ]
    )
    blocks = ["### Failed scenarios", table]
    if replays_dir is not None:
        blocks.extend(_replay_block([r.seed_id for r in failed], replays_dir))
    return blocks


def error_detail(result: "ScenarioResult") -> str:
    """Return what went wrong in an error or timeout result.

    Returns:
        The result's error message, else ``Scenario timed out`` with the
        timeout's reason when one was recorded, else ``Unknown error``.
    """
    if result.error_message:
        return result.error_message
    if result.status == "timeout":
        timeout_text = nav_timeout_message(result.nav_timeout_reason)
        return "Scenario timed out" + ("" if timeout_text is None else f": {timeout_text}")
    return "Unknown error"


def nav2_log_heading(result: "ScenarioResult", bundle: str) -> str:
    """Return the heading over the Nav2 lines printed beside a failed goal.

    Args:
        result: The scenario result the lines come from.
        bundle: How the text names the replay bundle, e.g. ``"the replay bundle"``.

    Returns:
        The heading, ending in a colon. On a worst-of-N result it names
        the rep whose lines follow. When the bundle holds another rep's
        run, it names that rep too.
    """
    rep = result.gate_reps.get("goal_reached")
    if rep is None:
        return f"Nav2's log during the drive ({NAV2_CONTAINER_LOG_NAME} in {bundle}):"
    if rep == result.bundle_rep:
        return f"Nav2's log during rep {rep}'s drive ({NAV2_CONTAINER_LOG_NAME} in {bundle}):"
    return (
        f"Nav2's log during rep {rep}'s drive, from rep {rep}'s {NAV2_CONTAINER_LOG_NAME} "
        f"({bundle} contains rep {result.bundle_rep}'s run):"
    )


def _detail_cell(detail: str) -> str:
    """Return the first line of *detail*, cut at a word to :data:`_DETAIL_CELL_LIMIT`."""
    first = detail.splitlines()[0]
    if len(first) <= _DETAIL_CELL_LIMIT:
        return first
    return first[:_DETAIL_CELL_LIMIT].rsplit(" ", 1)[0] + " ..."


def _code_block(text: str) -> str:
    """Return *text* as a fenced code block that no run of backticks inside it can close."""
    longest = max((len(run) for run in _BACKTICK_RUN_RE.findall(text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _full_messages(errored: list["ScenarioResult"]) -> str | None:
    """Return one collapsed block with every message the error table cut, or ``None``."""
    entries = []
    for r in errored:
        detail = error_detail(r)
        if _detail_cell(detail) != detail:
            entries.append(f"{r.seed_id}:\n\n{_code_block(detail)}")
    if not entries:
        return None
    summary = _plural(len(entries), "full error message")
    body = "\n\n".join(entries)
    return f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"


def _errors_section(errored: list["ScenarioResult"], replays_dir: Path | None) -> list[str]:
    rows: list[str] = []
    gate_notes: list[str] = []
    for r in errored:
        detail = _escape_cell(_detail_cell(error_detail(r)))
        if _is_inconclusive(r):
            status = "inconclusive"
        elif _is_out_of_envelope(r):
            status = "robot too wide"
        else:
            status = r.status
        rows.append(f"| {r.seed_id} | {status} | {detail} | {r.duration_s:.1f} s |")
        verdicts = _failed_verdicts(r)
        if verdicts:
            gates = "; ".join(
                f"{v.gate_name} (measured {v.actual}, limit {v.expected})" for v in verdicts
            )
            gate_notes.append(f"{r.seed_id} also failed gates: {gates}")
    table = "\n".join(
        [
            "| Scenario | Status | Detail | Duration |",
            "| --- | --- | --- | --- |",
            *rows,
        ]
    )
    blocks = ["### Errors and timeouts", table, *gate_notes]
    replayable = [r.seed_id for r in errored if r.seed_file is None]
    if replays_dir is not None and replayable:
        blocks.extend(_replay_block(replayable, replays_dir))
    return blocks


def _artifact_pointer(listed: list["ScenarioResult"]) -> str:
    """Return where the listed scenarios' bundles are and what replays each engine's."""
    engines = sorted({r.engine for r in listed})
    return " ".join([_ARTIFACT_POINTER, *(_REPLAY_HOSTS[engine] for engine in engines)])


def _code_span(text: str) -> str:
    """Return *text* as a markdown code span, so a quoted log line keeps its characters."""
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def _nav2_drive_notes(results: list["ScenarioResult"]) -> list[str]:
    """Blocks naming what Nav2 reported and believed for every scenario that missed its goal."""
    blocks = []
    for r in results:
        if r.metrics is None or not any(v.gate_name == "goal_reached" for v in _failed_verdicts(r)):
            continue
        rep = quoted_rep(r, "goal_reached")
        drive = r.metrics.nav2_drive
        belief = r.metrics.end_belief_error
        result_line = drive.describe_result(rep) if drive is not None else None
        log_lines = drive.log_lines if drive is not None else []
        if result_line is None and belief is None and not log_lines:
            continue
        sentences = [f"{r.seed_id} missed its goal."]
        if result_line is not None:
            sentences.append(f"{result_line}.")
        if belief is not None:
            run = "the run" if rep is None else f"rep {rep}'s run"
            sentences.append(f"Localization at the end of {run}: {belief.describe()}.")
        if log_lines:
            sentences.append(nav2_log_heading(r, "its replay bundle"))
        blocks.append(" ".join(sentences))
        if drive is not None and log_lines:
            items = [f"- {_code_span(line.describe())}" for line in drive.log_lines]
            left_out = drive.describe_left_out()
            if left_out is not None:
                items.append(f"- {left_out}")
            blocks.append("\n".join(items))
    return blocks


def _drive_limit_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per timeout or missed goal that a measured drive limit can explain."""
    notes = []
    for r in results:
        drive_limit = explain_drive_limit(r)
        if drive_limit is None:
            continue
        outcome = "timed out" if r.status == "timeout" else "missed its goal"
        notes.append(
            f"{r.seed_id} {outcome}, and a measured drive limit can explain it: {drive_limit}"
        )
    return notes


def _idle_drift_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per scenario whose robot moved with nothing commanded before its goal was sent."""
    notes = []
    for r in results:
        idle_drift = describe_idle_drift(r.drive_probe, measured=r.metrics is not None)
        if idle_drift is not None:
            notes.append(f"{r.seed_id}: {idle_drift}")
    return notes


def _skipped_notes(results: list["ScenarioResult"]) -> list[str]:
    groups: dict[tuple[str, str], list[str]] = {}
    for r in results:
        if r.gate_evaluation is None:
            continue
        for v in r.gate_evaluation.verdicts:
            if v.status != GateStatus.SKIPPED or not v.message:
                continue
            reason = v.message.removeprefix(_SKIP_MESSAGE_PREFIX)
            # An unrequested gate is not an inconclusive check; noting it
            # would flag every healthy run.
            if reason.endswith(GATE_NOT_IN_SEED):
                continue
            groups.setdefault((v.gate_name, reason), []).append(r.seed_id)
    notes = []
    for (gate_name, reason), seed_ids in sorted(groups.items()):
        seeds = ", ".join(seed_ids)
        notes.append(
            f"{gate_name} has no verdict in {_plural(len(seed_ids), 'scenario')} ({seeds}): "
            f"{reason}"
        )
    return notes


def _unpublished_zone_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per scenario whose zones never reached the nav stack, and the gate that judged it."""
    notes = []
    for r in results:
        judged = set()
        if r.gate_evaluation is not None:
            judged = {
                v.gate_name
                for v in r.gate_evaluation.verdicts
                if v.status in (GateStatus.PASSED, GateStatus.FAILED)
            }
        for zone in r.zone_filters:
            if zone.published:
                continue
            note = f"{r.seed_id}: {zone.describe()}"
            if zone.gate_name in judged:
                note += f", and {zone.gate_name} was judged anyway"
            notes.append(note)
    return notes


def actor_contact_note(result: "ScenarioResult") -> str | None:
    """Return the line naming the moving actor that touched the robot, or ``None`` when none did.

    Args:
        result: A scenario result.

    Returns:
        The contact's description, naming the rep it came from when that is
        not the bundle's rep.
    """
    if result.metrics is None or result.metrics.actor_contact is None:
        return None
    text = result.metrics.actor_contact.describe()
    rep = quoted_rep(result, "collisions")
    return text if rep is None else f"in rep {rep}, {text}"


def _actor_contact_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per scenario in which a moving actor touched the robot."""
    notes = []
    for r in results:
        note = actor_contact_note(r)
        if note is not None:
            notes.append(f"{r.seed_id}: {note}")
    return notes


def _unreleased_actor_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per dynamic actor the robot's progress never released."""
    return [
        f"{r.seed_id}: {actor.describe()}"
        for r in results
        for actor in r.actor_releases
        if not actor.released
    ]


def _actor_encounter_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per dynamic actor the robot may not have met as the seed describes.

    That is an actor released while the robot was outside its speed range, one that waited
    short of the robot's lane or at its cleared area, or one whose stop a bound held short of
    the robot's line.
    """
    return [
        f"{r.seed_id}: {note}"
        for r in results
        for actor in r.actor_releases
        for note in (
            actor.describe_speed_range(),
            actor.describe_entry_hold(),
            actor.describe_cleared_area_hold(),
            actor.describe_stop_clamp(),
        )
        if note
    ]


def _localizer_silence_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per passing scenario whose localizer fell silent."""
    return [
        f"{r.seed_id}: {r.stack_silences.map_odom.describe_pass()}"
        for r in results
        if r.status == "passed"
        and r.stack_silences is not None
        and r.stack_silences.map_odom is not None
    ]


def _restart_reason_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per scenario whose engine was started a second time."""
    return [f"{r.seed_id}: {r.restart_reason}" for r in results if r.restart_reason is not None]


def _localization_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line per scenario whose goal was sent without a confirmed localization."""
    notes = []
    for r in results:
        # A run that ended before the goal was sent can hold a nav_status, so it is not read here.
        if r.nav_duration_s is None or r.localization_wait is None or r.localization_wait.confirmed:
            continue
        rep = quoted_rep(r, "goal_reached")
        where = r.seed_id if rep is None else f"{r.seed_id} in rep {rep}"
        notes.append(f"{where}: {r.localization_wait.describe()}")
    return notes


def _unverified_goal_notes(results: list["ScenarioResult"]) -> list[str]:
    """One line naming every goal_reached pass taken on Nav2's report alone."""
    seed_ids = [
        r.seed_id
        for r in results
        if r.gate_evaluation is not None
        and any(
            v.gate_name == "goal_reached"
            and v.status == GateStatus.PASSED
            and GOAL_NOT_CROSS_CHECKED in v.message
            for v in r.gate_evaluation.verdicts
        )
    ]
    if not seed_ids:
        return []
    return [
        f"{_plural(len(seed_ids), 'goal_reached pass', 'goal_reached passes')} on Nav2's "
        f"report alone ({', '.join(seed_ids)}): the run recorded no end position to check "
        "it against"
    ]


def _unreachable_notes(passed: list["ScenarioResult"]) -> list[str]:
    """One line per passed scenario naming the speed gates its robot was not expected to trip."""
    return [
        f"- {r.seed_id}: not expected to trip on {r.robot_model or 'this robot'}: "
        f"{_escape_cell('; '.join(r.unreachable_gates))}"
        for r in passed
        if r.unreachable_gates
    ]


def _passed_details(passed: list["ScenarioResult"]) -> str:
    rows = [
        f"| {r.seed_id} | {r.gate_evaluation.passed if r.gate_evaluation else 0} "
        f"| {r.duration_s:.1f} s |"
        for r in passed
    ]
    table = "\n".join(
        [
            "| Scenario | Gates passed | Duration |",
            "| --- | --- | --- |",
            *rows,
        ]
    )
    summary = f"{_plural(len(passed), 'passed scenario')}"
    # Blank lines around the table are required for markdown rendering
    # inside a details element.
    body = table
    notes = _unreachable_notes(passed)
    if notes:
        body = f"{table}\n\n" + "\n".join(notes)
    return f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"


def generate_markdown_summary(
    results: list["ScenarioResult"],
    output_path: Path | None = None,
    *,
    replays_dir: Path | None = None,
    suite_wall_time_s: float | None = None,
    suites: list[str] | None = None,
    cpu_sizing: CpuSizing | None = None,
    cpu_wait: SuiteCpuWait | None = None,
) -> str:
    """Produce a markdown run summary from scenario results.

    Args:
        results: Scenario results from one ``simsentry run`` invocation.
            Rendered in ``seed_id`` order regardless of input order, so
            in-memory results and bundles loaded from disk produce
            identical bytes.
        output_path: If not ``None``, the markdown is written to this
            file in addition to being returned as a string.
        replays_dir: Directory holding per-seed replay bundles. When
            provided, each non-passing scenario carries a one-command
            ``simsentry replay`` hint. ``None`` omits the hints.
        suite_wall_time_s: Real elapsed suite wall-clock for the
            metadata line. ``None`` omits the segment.
        suites: Suite names the run was invoked with, for the metadata
            line. ``None`` omits the segment.
        cpu_sizing: The Gazebo worker count the suite was sized to, for a
            workers line under the metadata line. ``None`` omits it.
        cpu_wait: What a Gazebo suite read of its runs' waits for a CPU, for
            a line per lowered worker count and a line on a host that does
            not count the wait. ``None`` omits them.

    Returns:
        The complete markdown document as a string.
    """
    ordered = sorted(results, key=lambda r: r.seed_id)
    failed = [r for r in ordered if r.status == "failed"]
    errored = [r for r in ordered if r.status in ("error", "timeout")]
    passed = [r for r in ordered if r.status == "passed"]

    blocks: list[str] = [_headline(ordered)]

    metadata = _metadata_line(ordered, suites, suite_wall_time_s)
    if metadata is not None:
        blocks.append(metadata)
    if cpu_sizing is not None:
        blocks.append(f"Workers: {workers_text(cpu_sizing, cpu_wait)}")
    if cpu_wait is not None:
        blocks.extend(cpu_wait_blocks(cpu_wait, workers_line=cpu_sizing is not None))

    if ordered and not failed and not errored:
        green_line = _all_green_line(ordered)
        if green_line is not None:
            blocks.append(green_line)

    if failed:
        blocks.extend(_failed_section(failed, replays_dir))
        if replays_dir is not None:
            blocks.append(_artifact_pointer(failed + [r for r in errored if r.seed_file is None]))
    if errored:
        blocks.extend(_errors_section(errored, replays_dir))
        bundled = [r for r in errored if r.seed_file is None]
        if replays_dir is not None and not failed and bundled:
            blocks.append(_artifact_pointer(bundled))
        full_messages = _full_messages(errored)
        if full_messages is not None:
            blocks.append(full_messages)

    blocks.extend(_nav2_drive_notes(ordered))
    blocks.extend(_drive_limit_notes(ordered))
    blocks.extend(_idle_drift_notes(ordered))
    blocks.extend(_unpublished_zone_notes(ordered))
    blocks.extend(_actor_contact_notes(ordered))
    blocks.extend(_unreleased_actor_notes(ordered))
    blocks.extend(_actor_encounter_notes(ordered))
    blocks.extend(_localizer_silence_notes(ordered))
    blocks.extend(_restart_reason_notes(ordered))
    blocks.extend(_localization_notes(ordered))
    blocks.extend(_skipped_notes(ordered))
    blocks.extend(_unverified_goal_notes(ordered))

    if passed:
        blocks.append(_passed_details(passed))

    document = "\n\n".join(blocks) + "\n"

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(document, encoding="utf-8")
        logger.info("Markdown run summary written to %s", output_path)

    return document


def write_markdown_summary(
    results: list["ScenarioResult"],
    output_dir: Path,
    filename: str = "summary.md",
    *,
    replays_dir: Path | None = None,
    suite_wall_time_s: float | None = None,
    suites: list[str] | None = None,
    cpu_sizing: CpuSizing | None = None,
    cpu_wait: SuiteCpuWait | None = None,
) -> Path:
    """Write a markdown run summary to the given directory.

    Creates ``output_dir`` if it does not exist and writes the document
    produced by :func:`generate_markdown_summary` to
    ``output_dir / filename``.

    Args:
        results: Scenario results to render.
        output_dir: Directory in which to write the summary file.
        filename: Name of the output markdown file.
        replays_dir: Forwarded to :func:`generate_markdown_summary`.
        suite_wall_time_s: Forwarded to :func:`generate_markdown_summary`.
        suites: Forwarded to :func:`generate_markdown_summary`.
        cpu_sizing: Forwarded to :func:`generate_markdown_summary`.
        cpu_wait: Forwarded to :func:`generate_markdown_summary`.

    Returns:
        Absolute :class:`~pathlib.Path` to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    generate_markdown_summary(
        results,
        output_path=output_path,
        replays_dir=replays_dir,
        suite_wall_time_s=suite_wall_time_s,
        suites=suites,
        cpu_sizing=cpu_sizing,
        cpu_wait=cpu_wait,
    )
    return output_path
