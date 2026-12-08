# SPDX-License-Identifier: MIT
"""JUnit XML report generator for SimSentry.

Converts a list of :class:`~simsentry.runner.ScenarioResult` objects into
JUnit 4 XML, the *de facto* standard consumed by CI dashboards (GitHub
Actions, GitLab CI, Jenkins, …).

Mapping:
    * **Test suite** = one ``simsentry run`` invocation.
    * **Test case** = one scenario seed.
    * A failed gate and a drive timeout are a ``<failure>``. A scenario
      that ended without a verdict is an ``<error>`` typed by its
      :attr:`~simsentry.runner.ScenarioResult.error_kind`.
    * **Gate verdicts** are embedded in failure/error message bodies so
      they appear inline on CI dashboards.

Typical usage::

    from simsentry.reports.junit import generate_junit_xml, write_junit_report

    xml_str = generate_junit_xml(results, suite_name="SimSentry")
    report_path = write_junit_report(results, output_dir=Path("reports"))
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from simsentry.adapters.drive_preflight import describe_idle_drift
from simsentry.adapters.process_group import strip_color_codes
from simsentry.aggregation import quoted_rep
from simsentry.drive_limits import explain_drive_limit
from simsentry.eval.gates import (
    GateStatus,
    inconclusive_gates,
    nav_timeout_message,
)
from simsentry.reports.markdown import actor_contact_note, error_detail, nav2_log_heading

if TYPE_CHECKING:
    from simsentry.cpu_wait import SuiteCpuWait
    from simsentry.eval.gates import GateResults, GateVerdict
    from simsentry.eval.metrics import MetricsSnapshot
    from simsentry.isolation import CpuSizing
    from simsentry.runner import ErrorKind, ScenarioResult

logger = logging.getLogger(__name__)


_TRAILING_ID_RE = re.compile(r"^(.+?)_(\d+)$")

# XML 1.0 allows only these characters, and a parser rejects the whole file
# on any other: one escape byte in a quoted log line loses every testcase.
_XML_FORBIDDEN_RE = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

_ERROR_TYPES: "dict[ErrorKind, str]" = {
    "infrastructure": "InfrastructureError",
    "robot_refused": "RobotRefused",
    "config": "ConfigError",
    "setup_timeout": "SetupTimeout",
    "gates_inconclusive": "GateInconclusive",
    "robot_out_of_envelope": "RobotOutOfEnvelope",
    "interrupted": "Interrupted",
}

# The phase every scenario runs last, whatever ended it.
_CLEANUP_PHASE = "cleanup"


def _xml_safe(text: str) -> str:
    """Return *text* without color codes, and with every character XML forbids as U+FFFD."""
    return _XML_FORBIDDEN_RE.sub("\ufffd", strip_color_codes(text))


def _classname_from_seed_id(seed_id: str) -> str:
    """Derive a JUnit ``classname`` from a seed identifier.

    Strips the trailing numeric suffix (e.g. ``wh_nav_bas_001`` →
    ``simsentry.wh_nav_bas``). Falls back to ``simsentry.scenario``
    when the pattern doesn't match.

    Args:
        seed_id: The scenario seed identifier.

    Returns:
        A dotted classname string.
    """
    m = _TRAILING_ID_RE.match(seed_id)
    if m:
        return f"simsentry.{m.group(1)}"
    return f"simsentry.{seed_id}"


def _replay_block(result: "ScenarioResult", replays_dir: Path | None) -> list[str] | None:
    """Build the one-command replay hint lines for a scenario.

    Args:
        result: The scenario's result. Its seed id is also the bundle
            directory name under *replays_dir*.
        replays_dir: Directory holding per-seed replay bundles, or ``None``
            when bundles were not persisted (e.g. a programmatic run).

    Returns:
        Labeled replay lines, or ``None`` when no bundle directory is
        available or the suite left the seed file out, so it never ran.
    """
    if replays_dir is None or result.seed_file is not None:
        return None
    bundle = Path(replays_dir) / result.seed_id
    return ["Replay this scenario:", f"  simsentry replay --bundle {bundle}"]


def _append_system_out(tc: ET.Element, result: "ScenarioResult", replays_dir: Path | None) -> None:
    """Attach a ``<system-out>`` note to *tc*: the replay hint and the run's own notes.

    Mirrors the failure-body replay block so CI dashboards that surface
    stdout (not failure text) still show the one-command reproduction. A
    passing scenario has no failure body and nothing to replay, so this is
    where its notes reach the report.
    """
    lines: list[str] = []
    if result.status != "passed":
        lines.extend(_replay_block(result, replays_dir) or [])
    contact = actor_contact_note(result)
    if contact is not None:
        if lines:
            lines.append("")
        lines.append(f"Moving actor contact: {contact}")
    for actor in _unreleased_actor_notes(result):
        if lines:
            lines.append("")
        lines.append(f"Actor never released: {actor}")
    for note in _actor_encounter_notes(result):
        if lines:
            lines.append("")
        lines.append(note)
    localizer = _localizer_silence_note(result)
    if localizer is not None:
        if lines:
            lines.append("")
        lines.append(f"Localizer silent: {localizer}")
    if result.restart_reason is not None:
        if lines:
            lines.append("")
        lines.append(f"Restarted: {result.restart_reason}")
    if lines:
        ET.SubElement(tc, "system-out").text = "\n".join(lines)


def _gate_section(verdicts: "list[GateVerdict]", heading: str) -> list[str]:
    """Return *heading* plus one line per verdict, or nothing when there is none."""
    if not verdicts:
        return []
    return [heading, *(f"  {v.gate_name}: {v.message}" for v in verdicts)]


def _verdicts_at(gate_eval: "GateResults", status: GateStatus) -> "list[GateVerdict]":
    return [v for v in gate_eval.verdicts if v.status == status]


def _inconclusive_section(gate_eval: "GateResults") -> list[str]:
    return _gate_section(inconclusive_gates(gate_eval), "INCONCLUSIVE GATES (no verdict):")


def _unpublished_zone_notes(result: "ScenarioResult") -> list[str]:
    """One line per zone kind whose gate failed while its mask never reached the nav stack."""
    gate_eval = result.gate_evaluation
    if gate_eval is None:
        return []
    failed = {v.gate_name for v in _verdicts_at(gate_eval, GateStatus.FAILED)}
    return [
        zone.describe()
        for zone in result.zone_filters
        if not zone.published and zone.gate_name in failed
    ]


def _unreleased_actor_notes(result: "ScenarioResult") -> list[str]:
    """One line per dynamic actor the robot's progress never released."""
    return [actor.describe() for actor in result.actor_releases if not actor.released]


def _actor_encounter_notes(result: "ScenarioResult") -> list[str]:
    """One labeled line per dynamic actor the robot may not have met as the seed describes.

    That is an actor released while the robot was outside its speed range, one that waited
    short of the robot's lane or at its cleared area, or one whose stop a bound held short of
    the robot's line.
    """
    lines = []
    for actor in result.actor_releases:
        speed_note = actor.describe_speed_range()
        if speed_note is not None:
            lines.append(f"Actor outside its speed range: {speed_note}")
        hold_note = actor.describe_entry_hold()
        if hold_note is not None:
            lines.append(f"Actor stopped before the robot's lane: {hold_note}")
        area_note = actor.describe_cleared_area_hold()
        if area_note is not None:
            lines.append(f"Actor waited outside the robot's cleared area: {area_note}")
        clamp_note = actor.describe_stop_clamp()
        if clamp_note is not None:
            lines.append(f"Actor stop clamped before reaching the robot's line: {clamp_note}")
    return lines


def _localizer_silence_note(result: "ScenarioResult") -> "str | None":
    """One line when a passing run's localizer fell silent, or ``None``."""
    silences = result.stack_silences
    if result.status != "passed" or silences is None or silences.map_odom is None:
        return None
    return silences.map_odom.describe_pass()


def _localization_notes(result: "ScenarioResult") -> list[str]:
    """One line when the goal_reached gate failed after a wait that never confirmed."""
    gate_eval = result.gate_evaluation
    wait = result.localization_wait
    if gate_eval is None or wait is None or wait.confirmed:
        return []
    failed = {v.gate_name for v in _verdicts_at(gate_eval, GateStatus.FAILED)}
    if "goal_reached" not in failed:
        return []
    rep = quoted_rep(result, "goal_reached")
    label = (
        "Localization not confirmed" if rep is None else f"Localization not confirmed in rep {rep}"
    )
    return [f"{label}: {wait.describe()}"]


def _nav2_drive_notes(result: "ScenarioResult") -> list[str]:
    """What Nav2 reported and believed about the drive, when the goal_reached gate failed."""
    gate_eval = result.gate_evaluation
    metrics = result.metrics
    if gate_eval is None or metrics is None:
        return []
    if "goal_reached" not in {v.gate_name for v in _verdicts_at(gate_eval, GateStatus.FAILED)}:
        return []
    lines = []
    rep = quoted_rep(result, "goal_reached")
    drive = metrics.nav2_drive
    result_line = drive.describe_result(rep) if drive is not None else None
    if result_line is not None:
        lines.append(result_line)
    if metrics.end_belief_error is not None:
        run = "the run" if rep is None else f"rep {rep}'s run"
        lines.append(f"Localization at the end of {run}: {metrics.end_belief_error.describe()}")
    drive_lines = drive.describe_lines() if drive is not None else []
    if drive_lines:
        lines.append(nav2_log_heading(result, "the replay bundle"))
        lines.extend(f"  {line}" for line in drive_lines)
    return lines


def _format_failure_body(result: "ScenarioResult", replays_dir: Path | None = None) -> str:
    """Build the human-readable body for a ``<failure>`` element.

    Sections: the timeout notice and the bound that ended the drive, the
    moving actor whose contact ends the judged run, a measured drive limit
    that can explain the outcome, an idle drift the drive probe measured, a
    zone gate judged without its filter, a goal sent without a confirmed
    localization, failed gates, what Nav2 reported and believed about a
    failed goal, inconclusive gates, passed gates, navigation status,
    metrics summary.
    Designed for monospace rendering on CI dashboards.

    Args:
        result: A scenario result whose status is ``"failed"`` or
            ``"timeout"``, with no ``error_kind``.

    Returns:
        Multi-line plain-text string.
    """
    lines: list[str] = []

    replay = _replay_block(result, replays_dir)

    gate_eval: GateResults | None = result.gate_evaluation  # type: ignore[assignment]

    if gate_eval is not None:
        for section in (
            _gate_section(_verdicts_at(gate_eval, GateStatus.FAILED), "FAILED GATES:"),
            _nav2_drive_notes(result),
        ):
            if section:
                lines.extend(section)
                lines.append("")

        # Surface the one-command replay right after the measured failures
        # so "what broke" and "how to reproduce" sit together at the top.
        if replay is not None:
            lines.extend(replay)
            lines.append("")

        for section in (
            _inconclusive_section(gate_eval),
            _gate_section(_verdicts_at(gate_eval, GateStatus.PASSED), "PASSED GATES:"),
        ):
            if section:
                lines.extend(section)
                lines.append("")
    elif replay is not None:
        lines.extend(replay)
        lines.append("")

    # Navigation status
    if result.nav_status is not None:
        nav_time = f" in {result.nav_duration_s:.1f} s" if result.nav_duration_s is not None else ""
        lines.append(f"Navigation: {result.nav_status}{nav_time}")

    # Metrics summary
    metrics: MetricsSnapshot | None = result.metrics  # type: ignore[assignment]
    if metrics is not None:
        lines.append(f"Metrics: {metrics.sample_count} samples collected")

    head: list[str] = []
    if result.status == "timeout":
        head.append("Scenario timed out")
        if result.error_message:
            head.extend([result.error_message, ""])
        timeout_text = nav_timeout_message(result.nav_timeout_reason)
        if timeout_text is not None:
            head.extend([f"Timeout reason: {timeout_text}", ""])
    contact = actor_contact_note(result)
    if contact is not None:
        head.extend([f"Moving actor contact: {contact}", ""])
    drive_limit = explain_drive_limit(result)
    if drive_limit is not None:
        head.extend([f"Drive limit: {drive_limit}", ""])
    idle_drift = describe_idle_drift(result.drive_probe, measured=result.metrics is not None)
    if idle_drift is not None:
        head.extend([f"Idle drift: {idle_drift}", ""])
    for zone in _unpublished_zone_notes(result):
        head.extend([f"Zone gate judged without its filter: {zone}", ""])
    for line in _localization_notes(result):
        head.extend([line, ""])
    for actor in _unreleased_actor_notes(result):
        head.extend([f"Actor never released: {actor}", ""])
    for note in _actor_encounter_notes(result):
        head.extend([note, ""])

    return "\n".join(head + lines)


def _last_completed_phase(result: "ScenarioResult") -> str | None:
    """Return the last phase the scenario completed before cleanup, or ``None``."""
    phases = [p for p in result.phases_completed if p != _CLEANUP_PHASE]
    return phases[-1] if phases else None


def _format_error_body(result: "ScenarioResult", replays_dir: Path | None = None) -> str:
    """Build the human-readable body for an ``<error>`` element.

    The error comes first and the last phase the scenario completed
    second. The full phase list stays in ``result.json``.

    Args:
        result: A scenario result with an ``error_kind``.
        replays_dir: Directory holding per-seed replay bundles, used to
            append a one-command replay hint. ``None`` omits the hint.

    Returns:
        Multi-line plain-text string.
    """
    lines: list[str] = [f"Error: {error_detail(result)}"]
    last_phase = _last_completed_phase(result)
    if last_phase is not None:
        lines.append(f"Last completed phase: {last_phase}")
    contact = actor_contact_note(result)
    if contact is not None:
        lines.append(f"Moving actor contact: {contact}")
    drive_limit = explain_drive_limit(result)
    if drive_limit is not None:
        lines.append(f"Drive limit: {drive_limit}")
    idle_drift = describe_idle_drift(result.drive_probe, measured=result.metrics is not None)
    if idle_drift is not None:
        lines.append(f"Idle drift: {idle_drift}")
    for zone in _unpublished_zone_notes(result):
        lines.append(f"Zone gate judged without its filter: {zone}")
    lines.extend(_localization_notes(result))
    for actor in _unreleased_actor_notes(result):
        lines.append(f"Actor never released: {actor}")
    lines.extend(_actor_encounter_notes(result))
    # A confirmed gate violation can ride along on an error-status result (e.g.
    # one env crashed while another failed a safety gate); surface it so the
    # violation is never buried under the infra error.
    gate_eval: GateResults | None = result.gate_evaluation  # type: ignore[assignment]
    if gate_eval is not None:
        for section in (
            _gate_section(_verdicts_at(gate_eval, GateStatus.FAILED), "FAILED GATES:"),
            _nav2_drive_notes(result),
            _inconclusive_section(gate_eval),
            _gate_section(_verdicts_at(gate_eval, GateStatus.PASSED), "PASSED GATES:"),
        ):
            if section:
                if lines:
                    lines.append("")
                lines.extend(section)
    if result.nav_status is not None:
        if lines:
            lines.append("")
        lines.append(f"Navigation: {result.nav_status}")
    replay = _replay_block(result, replays_dir)
    if replay is not None:
        if lines:
            lines.append("")
        lines.extend(replay)
    return "\n".join(lines)


def _failure_message(result: "ScenarioResult") -> str:
    """One-line ``message`` attribute for a ``<failure>`` element.

    Args:
        result: A scenario result with status ``"failed"`` or ``"timeout"``
            and no ``error_kind``.

    Returns:
        ``Scenario timed out`` with the timeout's reason, or ``Failed
        gates:`` with the failed gates' names.
    """
    if result.status == "timeout":
        timeout_text = nav_timeout_message(result.nav_timeout_reason)
        return "Scenario timed out" + ("" if timeout_text is None else f": {timeout_text}")

    gate_eval = result.gate_evaluation
    failed = [] if gate_eval is None else _verdicts_at(gate_eval, GateStatus.FAILED)
    if failed:
        return f"Failed gates: {', '.join(v.gate_name for v in failed)}"
    return "Scenario failed"


def _append_cpu_properties(
    suite: ET.Element, sizing: CpuSizing | None, cpu_wait: SuiteCpuWait | None
) -> None:
    values: dict[str, str] = {}
    if sizing is not None:
        values["simsentry.workers_requested"] = str(sizing.requested)
        values["simsentry.workers_actual"] = str(sizing.actual)
        values["simsentry.cpu_budget"] = f"{sizing.budget.cpus:g}"
        values["simsentry.cpu_budget_limit"] = sizing.budget.limit
        if sizing.budget.measured_cpus is not None:
            values["simsentry.cpu_measured"] = f"{sizing.budget.measured_cpus:g}"
    if cpu_wait is not None:
        if not cpu_wait.counter_live:
            values["simsentry.cpu_wait_counter"] = "absent"
        if cpu_wait.workers_ended is not None:
            values["simsentry.workers_ended"] = str(cpu_wait.workers_ended)
        if cpu_wait.workers_ended is not None or cpu_wait.retried_runs:
            values["simsentry.retried_runs"] = str(len(cpu_wait.retried_runs))
        if cpu_wait.retried_runs:
            values["simsentry.retried_seeds"] = " ".join(
                dict.fromkeys(short.seed_id for short in cpu_wait.retried_runs)
            )
        if cpu_wait.retry_cpu_starved:
            values["simsentry.retry_cpu_starved"] = "true"
    if not values:
        return
    properties = ET.SubElement(suite, "properties")
    for name, value in values.items():
        ET.SubElement(properties, "property", name=name, value=value)


def generate_junit_xml(
    results: list[ScenarioResult],
    suite_name: str = "SimSentry",
    output_path: Path | None = None,
    timestamp: str | None = None,
    replays_dir: Path | None = None,
    suite_wall_time_s: float | None = None,
    cpu_sizing: CpuSizing | None = None,
    cpu_wait: SuiteCpuWait | None = None,
) -> str:
    """Produce a JUnit 4 XML report from scenario results.

    Args:
        results: List of :class:`ScenarioResult` objects from a
            ``simsentry run`` invocation.
        suite_name: Value of the ``<testsuite name="…">`` attribute.
        output_path: If not ``None``, the XML is written to this file
            **in addition** to being returned as a string.
        timestamp: Optional ISO 8601 timestamp to use as the suite's
            ``timestamp=`` attribute. When ``None``, the current UTC
            time is used. Callers regenerating XML from replay bundles
            should pass ``min(suite_started_at)`` so regeneration is
            lossless.
        replays_dir: Directory holding per-seed replay bundles. When
            provided, each non-passing ``<testcase>`` carries a
            one-command ``simsentry replay`` hint in its body and a
            ``<system-out>`` element. ``None`` omits the hint.
        suite_wall_time_s: Real elapsed suite wall-clock for the
            ``<testsuite time="…">`` attribute. When ``None``, falls
            back to summing per-scenario durations: an approximation
            that overstates the span under concurrent execution.
        cpu_sizing: The Gazebo worker count the suite was sized to, written
            as ``<properties>`` of the testsuite. ``None`` writes none.
        cpu_wait: What a Gazebo suite read of its runs' waits for a CPU. Its
            worker count at the end, its runs that ran again and a host that
            does not count the wait are written as ``<properties>`` too. ``None`` writes none.

    Returns:
        The complete JUnit XML document as a UTF-8 string.
    """
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()

    total = len(results)
    errors = sum(1 for r in results if r.error_kind is not None)
    failures = sum(1 for r in results if r.status in ("failed", "timeout") and r.error_kind is None)
    total_time = (
        suite_wall_time_s if suite_wall_time_s is not None else sum(r.duration_s for r in results)
    )

    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        name=suite_name,
        tests=str(total),
        failures=str(failures),
        errors=str(errors),
        time=f"{total_time:.2f}",
        timestamp=timestamp,
    )
    _append_cpu_properties(suite, cpu_sizing, cpu_wait)

    for result in results:
        tc = ET.SubElement(
            suite,
            "testcase",
            name=result.seed_id,
            classname=_classname_from_seed_id(result.seed_id),
            time=f"{result.duration_s:.2f}",
            engine=result.engine,
        )

        if result.status == "passed":
            # A pass carries no failure body, only a note when one is due.
            _append_system_out(tc, result, replays_dir)
            continue

        if result.error_kind is not None:
            error = ET.SubElement(
                tc,
                "error",
                message=error_detail(result).splitlines()[0],
                type=_ERROR_TYPES[result.error_kind],
            )
            error.text = _format_error_body(result, replays_dir)
        else:
            failure_type = "Timeout" if result.status == "timeout" else "GateFailed"
            failure = ET.SubElement(
                tc,
                "failure",
                message=_failure_message(result),
                type=failure_type,
            )
            failure.text = _format_failure_body(result, replays_dir)
        _append_system_out(tc, result, replays_dir)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    xml_bytes = _xml_safe(ET.tostring(root, encoding="unicode", xml_declaration=True))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(xml_bytes, encoding="utf-8")
        logger.info("JUnit XML report written to %s", output_path)

    return xml_bytes


def write_junit_report(
    results: list[ScenarioResult],
    output_dir: Path,
    filename: str = "simsentry_results.xml",
    timestamp: str | None = None,
    replays_dir: Path | None = None,
    suite_wall_time_s: float | None = None,
    cpu_sizing: CpuSizing | None = None,
    cpu_wait: SuiteCpuWait | None = None,
) -> Path:
    """Write a JUnit XML report to the given directory.

    Creates ``output_dir`` if it does not exist, generates the XML via
    :func:`generate_junit_xml`, and writes it to
    ``output_dir / filename``.

    Args:
        results: List of scenario results.
        output_dir: Directory in which to write the report file.
        filename: Name of the output XML file.
        timestamp: Optional ISO 8601 timestamp forwarded to
            :func:`generate_junit_xml`.
        replays_dir: Directory holding per-seed replay bundles, forwarded
            to :func:`generate_junit_xml` for the replay hint.
        suite_wall_time_s: Real elapsed suite wall-clock, forwarded to
            :func:`generate_junit_xml` for the suite ``time`` attribute.
        cpu_sizing: Forwarded to :func:`generate_junit_xml`.
        cpu_wait: Forwarded to :func:`generate_junit_xml`.

    Returns:
        Absolute :class:`~pathlib.Path` to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    generate_junit_xml(
        results,
        output_path=output_path,
        timestamp=timestamp,
        replays_dir=replays_dir,
        suite_wall_time_s=suite_wall_time_s,
        cpu_sizing=cpu_sizing,
        cpu_wait=cpu_wait,
    )
    logger.info("JUnit report saved to %s", output_path)
    return output_path
