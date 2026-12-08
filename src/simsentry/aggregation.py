# SPDX-License-Identifier: MIT
"""Worst-of-N reduction + determinism check for the N results of one seed.

A seed can be evaluated more than once for confidence: N independent runs, or
N concurrent environments on engines that support running them in one process.
This module reduces those N per-result :class:`ScenarioResult` objects into the
one verdict the suite report carries.

The reduction is **strict fail-if-any**, never a vote: a safety gate must not
average away a single run's collision. Any gate that FAILED in any run FAILS
the aggregate; the aggregate passes only when every run passed. That is the
right gating policy for a verification tool. In exchange, the harness must keep
its own variance low (pin physics, keep seeds determinate) so that "fails once"
means the robot, not a bad run.

:func:`compare_env_determinism` is the companion check. On a determinate seed
the N results should have one identical per-gate verdict, and drift is real
controller variance that the worst-of-N reduction then gates. It reuses the
same verdict signature the cross-run determinism tool uses, so agreement across
the N results and agreement across suite runs are measured the same way.
"""

from __future__ import annotations

from typing import Sequence

from pydantic import BaseModel

from simsentry.eval.gates import (
    GateResults,
    GateStatus,
    GateVerdict,
    _effective_max_speed,
    _is_not_in_seed,
    gate_results_from_verdicts,
)
from simsentry.eval.metrics import MetricsSnapshot
from simsentry.runner import ErrorKind, ScenarioResult
from simsentry.verdict_signature import signature_diff, verdict_signature


# Severity rank for the aggregate's headline status when no gate was violated.
# ``error`` is worst: an env could not produce a clean verdict, so the run is
# worth less than N results of confidence. ``failed`` (a gate was violated)
# ranks above ``timeout`` (the run was only inconclusive). A *confirmed* gate
# FAILURE overrides this ranking in :func:`aggregate_worst_of_n`: a determinate
# safety violation must not be buried under another env's infra ``error``.
_STATUS_SEVERITY: dict[str, int] = {
    "passed": 0,
    "timeout": 1,
    "failed": 2,
    "error": 3,
}

# Which errored env's kind names an aggregate whose envs erred for different
# reasons. A fault of the robot's own is a finding about the robot and wins, as
# a confirmed gate failure wins over an error. An unmeasured gate owns the
# report only when nothing more serious went wrong.
_ERROR_KIND_PRECEDENCE: tuple[ErrorKind, ...] = (
    "robot_out_of_envelope",
    "robot_refused",
    "config",
    "infrastructure",
    "gates_inconclusive",
    "interrupted",
)

# Both zone gates are judged on one world-frame track, which the headline
# snapshot holds once.
_ZONE_GATES: tuple[str, ...] = ("speed_zone_violation", "forbidden_zone_entry")


class DeterminismReport(BaseModel):
    """Whether the N results of one seed agreed on a verdict.

    Attributes:
        seed_id: The seed all N results ran.
        n_results: Number of results compared: reps on a worst-of-N run,
            concurrent envs on an env comparison.
        unanimous: ``True`` when every result carries the same verdict
            signature (per-gate status + overall status + goal-reached).
        signatures: One verdict signature per result, in input order.
        drift: The fields that differ across results (empty when unanimous);
            same shape as the cross-run determinism tool's diff.
    """

    model_config = {"extra": "forbid"}

    seed_id: str
    n_results: int
    unanimous: bool
    signatures: list[dict]
    drift: dict


def compare_env_determinism(
    per_env: Sequence[ScenarioResult], *, seed_id: str
) -> DeterminismReport:
    """Check that the N env results carry one identical verdict signature.

    Args:
        per_env: The per-env results for a single seed.
        seed_id: The seed identifier (stamped on the report).

    Returns:
        A :class:`DeterminismReport`. A run of 0 or 1 env is always unanimous.
    """
    signatures = [verdict_signature(r.model_dump(mode="json")) for r in per_env]
    distinct = {_freeze(s) for s in signatures}
    unanimous = len(distinct) <= 1
    drift = {} if unanimous else signature_diff(signatures)
    return DeterminismReport(
        seed_id=seed_id,
        n_results=len(per_env),
        unanimous=unanimous,
        signatures=signatures,
        drift=drift,
    )


def _freeze(signature: dict) -> tuple:
    """Hashable form of a verdict signature for set-based distinctness."""
    gates = signature.get("gates") or {}
    return (
        signature.get("overall"),
        signature.get("goal_reached"),
        tuple(sorted(gates.items())),
    )


def aggregate_worst_of_n(
    per_env: Sequence[ScenarioResult],
    *,
    seed_id: str,
    engine: str,
    suite_started_at: str | None = None,
) -> ScenarioResult:
    """Reduce N per-env results for one seed to one strict fail-if-any verdict.

    Args:
        per_env: The per-env results (all for the same seed).
        seed_id: Seed identifier for the aggregate.
        engine: Engine name stamped on the aggregate.
        suite_started_at: Suite start timestamp stamped on the aggregate.

    Returns:
        One :class:`ScenarioResult`. ``status`` is ``"failed"`` when any gate
        was violated (a confirmed safety failure wins over an infra ``error``),
        else the most severe env status. ``goal_reached`` is true only when
        every env reached goal. The gate evaluation takes each gate's worst
        status across reps. The verdict is the bundle rep's when that rep
        evaluated the gate at that status, so a passed gate is always the
        bundle's. A verdict from another rep ends by naming that rep and the
        bundle's. The headline metrics/nav come from the env that
        produced the first violation, with each *other* failed gate's measured
        field overridden from the env that failed it. Every failed gate's headline
        value matches its own verdict, never a different env's clean reading.
        The one exception is two zone gates failed in different reps: the
        headline keeps the zone track and entry count of the bundle's rep.
        A failed goal also takes its localization wait from the env that
        failed it. An ``error`` aggregate's ``error_kind`` is its errored
        envs' kind, and when they differ the first in
        :data:`_ERROR_KIND_PRECEDENCE`. A
        ``timeout`` aggregate is a setup timeout only when every env that
        timed out ran out of setup budget. Every error message is kept,
        prefixed ``rep <i>:`` when *per_env* holds more than one result.
        When a rep other than the one the replay bundle holds wrote a
        message, a closing sentence names the bundle's rep. The phases completed and the
        owned process exits are the bundle's rep's. With more than
        one result the aggregate records the bundle's rep as ``bundle_rep``
        and the rep behind each gate's verdict as ``gate_reps``. An empty
        *per_env* yields an error result.
    """
    if not per_env:
        return ScenarioResult(
            seed_id=seed_id,
            status="error",
            error_message="vectorized run produced no env results",
            error_kind="infrastructure",
            engine=engine,  # type: ignore[arg-type]
            suite_started_at=suite_started_at,
        )

    goal_reached = all(r.goal_reached for r in per_env)
    # Concurrent envs → the seed's wall-clock is the slowest, not the sum.
    duration_s = max(r.duration_s for r in per_env)

    # A confirmed gate violation is a determinate verdict: force the headline to
    # ``failed`` so JUnit renders the failure body (which carries the gate
    # verdicts) rather than the error body (which would drop them), and source
    # the headline metrics/nav from the env that owns the violation (not a
    # different env that merely drove the worst *status*), so the evidence and
    # the gate's measured value describe one run.
    rep_index = representative_env_index(per_env)
    rep = per_env[rep_index]
    gate_evaluation, gate_source_envs = _worst_gate_evaluation(per_env, bundle_rep=rep_index)
    metrics = _compose_headline_metrics(
        per_env,
        rep_index,
        gate_evaluation,
        gate_source_envs,
        keep_zone_fields=_zone_gates_split(gate_evaluation, gate_source_envs),
    )
    if gate_evaluation is not None:
        gate_evaluation = _name_gate_reps(gate_evaluation, gate_source_envs, rep_index)
    if gate_evaluation is not None and gate_evaluation.failed > 0:
        status = "failed"
    else:
        status = max(
            (r.status for r in per_env),
            key=lambda s: _STATUS_SEVERITY.get(s, 0),
        )

    error_messages = [
        r.error_message if len(per_env) == 1 else f"rep {i}: {r.error_message}"
        for i, r in enumerate(per_env)
        if r.error_message
    ]
    error_message = "; ".join(error_messages) or None
    # A rep's text that names a file in "the replay bundle" means that rep's own file.
    if error_message is not None and any(
        r.error_message for i, r in enumerate(per_env) if i != rep_index
    ):
        error_message = (
            f"{error_message.rstrip('.')}. The replay bundle contains rep {rep_index}'s run."
        )
    several = len(per_env) > 1

    return ScenarioResult(
        seed_id=seed_id,
        status=status,
        goal_reached=goal_reached,
        duration_s=duration_s,
        nav_duration_s=rep.nav_duration_s,
        nav_dispatch_sim_s=rep.nav_dispatch_sim_s,
        nav_sim_duration_s=rep.nav_sim_duration_s,
        nav_timeout_reason=rep.nav_timeout_reason,
        nav_status=rep.nav_status,
        error_message=error_message,
        error_kind=_aggregate_error_kind(per_env, status),
        phases_completed=list(rep.phases_completed),
        gate_evaluation=gate_evaluation,
        metrics=metrics,
        suite_started_at=suite_started_at,
        engine=engine,  # type: ignore[arg-type]
        robot_model=rep.robot_model,
        ros_domain_id=rep.ros_domain_id,
        site_policy=rep.site_policy,
        robot_top_speed_mps=rep.robot_top_speed_mps,
        robot_top_speed_source=rep.robot_top_speed_source,
        unreachable_gates=list(rep.unreachable_gates),
        scan_source=rep.scan_source,
        scan_band=rep.scan_band,
        robot_outline=rep.robot_outline,
        drive_probe=rep.drive_probe,
        zone_filters=list(rep.zone_filters),
        localization_wait=per_env[
            _goal_env_index(gate_evaluation, gate_source_envs, rep_index)
        ].localization_wait,
        actor_releases=list(rep.actor_releases),
        owned_process_exits=list(rep.owned_process_exits),
        stack_silences=rep.stack_silences,
        restart_reason=next((r.restart_reason for r in per_env if r.restart_reason), None),
        bundle_rep=rep_index if several else None,
        gate_reps=gate_source_envs if several else {},
    )


def _aggregate_error_kind(per_env: Sequence[ScenarioResult], status: str) -> ErrorKind | None:
    """Return the aggregate's error kind for its headline *status*."""
    if status == "timeout":
        timed_out = [r for r in per_env if r.status == "timeout"]
        return "setup_timeout" if all(r.error_kind == "setup_timeout" for r in timed_out) else None
    if status != "error":
        return None
    kinds = {r.error_kind for r in per_env if r.status == "error"}
    return next(kind for kind in _ERROR_KIND_PRECEDENCE if kind in kinds)


def _goal_env_index(
    gate_evaluation: GateResults | None, gate_source_envs: dict[str, int], rep_index: int
) -> int:
    """Index of the env whose failed goal the aggregate reports, else *rep_index*."""
    if gate_evaluation is None or not any(
        v.gate_name == "goal_reached" and v.status == GateStatus.FAILED
        for v in gate_evaluation.verdicts
    ):
        return rep_index
    return gate_source_envs.get("goal_reached", rep_index)


def _first_failed_gate(gate_evaluation: GateResults | None) -> str | None:
    """Name of the first FAILED gate in the aggregate, in stable gate order."""
    if gate_evaluation is None:
        return None
    for v in gate_evaluation.verdicts:
        if v.status == GateStatus.FAILED:
            return v.gate_name
    return None


def _representative_index(
    per_env: Sequence[ScenarioResult], gate_evaluation: GateResults | None
) -> int:
    """Index of the env whose headline evidence and bundle the aggregate uses.

    When a gate failed, it is the first env that failed the first gate in
    order, so the headline metrics/nav and the promoted replay bundle describe
    the run that showed the violation. Otherwise it is the first env at the
    most severe status.
    """
    failed_gate = _first_failed_gate(gate_evaluation)
    if failed_gate is not None:
        for i, r in enumerate(per_env):
            if r.gate_evaluation is not None and any(
                v.gate_name == failed_gate and v.status == GateStatus.FAILED
                for v in r.gate_evaluation.verdicts
            ):
                return i
        return 0
    status = max(
        (r.status for r in per_env),
        key=lambda s: _STATUS_SEVERITY.get(s, 0),
    )
    return next(i for i, r in enumerate(per_env) if r.status == status)


def representative_env_index(per_env: Sequence[ScenarioResult]) -> int:
    """Index of the env whose metrics/nav and replay bundle the aggregate uses.

    The promoted bundle must come from the same env
    :func:`aggregate_worst_of_n` took its headline metrics and nav result from,
    so the shipped bundle replays the run the report describes.
    """
    gate_evaluation, _ = _worst_gate_evaluation(per_env)
    return _representative_index(per_env, gate_evaluation)


def _worst_gate_evaluation(
    per_env: Sequence[ScenarioResult], *, bundle_rep: int | None = None
) -> tuple[GateResults | None, dict[str, int]]:
    """Build the worst-of-N gate evaluation across the env results.

    Each gate takes its worst status across envs (FAILED if any env failed,
    else SKIPPED if any env skipped or could not evaluate it, else PASSED),
    carrying the message/threshold from the rep :func:`_worst_verdict` picks.
    An env with no gate evaluation (it errored before gates) counts as
    SKIPPED for every gate the others evaluated: unverified is never a
    silent pass.

    Args:
        per_env: The per-env results for a single seed.
        bundle_rep: The rep whose run the replay bundle holds, or ``None``
            before it is known.

    Returns:
        ``(gate_results, source_envs)``: *source_envs* maps each gate name to
        the env index whose verdict the aggregate carries, so the headline
        metrics can be sourced from the same env per gate. ``(None, {})`` when
        no env produced an evaluation.
    """
    evals = [r.gate_evaluation for r in per_env]
    if all(e is None for e in evals):
        return None, {}

    # Gate order from the first env that produced an evaluation. Every env ran
    # the same seed, so the order is identical across envs.
    first = next(e for e in evals if e is not None)
    gate_names = [v.gate_name for v in first.verdicts]

    verdicts: list[GateVerdict] = []
    source_envs: dict[str, int] = {}
    for name in gate_names:
        per_rep = [
            None if e is None else next((v for v in e.verdicts if v.gate_name == name), None)
            for e in evals
        ]
        source_env, worst = _worst_verdict(name, per_rep, bundle_rep=bundle_rep)
        verdicts.append(worst)
        source_envs[name] = source_env

    return gate_results_from_verdicts(verdicts), source_envs


def _worst_verdict(
    gate_name: str, per_rep: list[GateVerdict | None], *, bundle_rep: int | None
) -> tuple[int, GateVerdict]:
    """Pick the worst ``(rep_index, verdict)`` for one gate across reps.

    FAILED wins (any rep's safety violation). Otherwise, if any rep skipped
    the gate or could not evaluate it at all (``None`` in *per_rep*), the
    aggregate is SKIPPED: a gate not confirmed in every rep is never reported
    as a silent pass. Only when every rep evaluated and passed it is the
    aggregate PASSED.

    Args:
        gate_name: The gate.
        per_rep: Each rep's verdict for the gate, ``None`` for a rep that
            did not evaluate it.
        bundle_rep: The rep whose run the replay bundle holds, or ``None``.

    Returns:
        A rep at the worst status and its verdict. Among those reps, one
        that evaluated the gate comes first, then *bundle_rep*, then the
        lowest index. So the bundle backs the verdict whenever its rep
        evaluated the gate. A rep that did not evaluate the gate gets a
        SKIP of its own.
    """
    statuses = [GateStatus.SKIPPED if v is None else v.status for v in per_rep]
    worst = next(
        s for s in (GateStatus.FAILED, GateStatus.SKIPPED, GateStatus.PASSED) if s in statuses
    )
    source = min(
        (i for i, status in enumerate(statuses) if status == worst),
        key=lambda i: (per_rep[i] is None, i != bundle_rep, i),
    )
    verdict = per_rep[source]
    if verdict is None:
        verdict = GateVerdict(
            gate_name=gate_name, status=GateStatus.SKIPPED, message="SKIP: gate not evaluated"
        )
    return source, verdict


def _zone_gates_split(gate_evaluation: GateResults | None, gate_reps: dict[str, int]) -> bool:
    """Return whether both zone gates failed, each in a different rep."""
    if gate_evaluation is None:
        return False
    reps = {
        gate_reps[v.gate_name]
        for v in gate_evaluation.verdicts
        if v.gate_name in _ZONE_GATES and v.status == GateStatus.FAILED
    }
    return len(reps) > 1


def _name_gate_reps(
    gate_evaluation: GateResults, gate_reps: dict[str, int], bundle_rep: int
) -> GateResults:
    """Return *gate_evaluation* with each verdict from another rep naming that rep.

    Args:
        gate_evaluation: The aggregate's gate evaluation.
        gate_reps: The rep behind each verdict, by gate name.
        bundle_rep: The rep whose run the replay bundle holds.

    Returns:
        A copy in which each verdict from a rep other than *bundle_rep* ends
        its ``message``, and its ``actual`` when it has one, with ``in rep
        <i> (the replay bundle holds rep <b>'s run)``. A gate the seed leaves
        out is never named.
    """
    verdicts = []
    for verdict in gate_evaluation.verdicts:
        rep = gate_reps.get(verdict.gate_name, bundle_rep)
        # Every rep skips a gate the seed leaves out, and a rep name would make it inconclusive.
        if rep == bundle_rep or _is_not_in_seed(verdict):
            verdicts.append(verdict)
            continue
        where = f"in rep {rep} (the replay bundle contains rep {bundle_rep}'s run)"
        update = {"message": f"{verdict.message} {where}"}
        if verdict.actual:
            update["actual"] = f"{verdict.actual} {where}"
        verdicts.append(verdict.model_copy(update=update))
    return gate_evaluation.model_copy(update={"verdicts": verdicts})


def quoted_rep(result: ScenarioResult, gate_name: str) -> int | None:
    """Return the rep a failed gate's headline values come from, or ``None`` for the bundle's rep.

    Args:
        result: A scenario result: a worst-of-N aggregate or a single run.
        gate_name: The gate whose measured values a report prints.

    Returns:
        The rep, or ``None`` when the values are the bundle's rep's. That
        holds on a single run, for a gate that did not fail, for a gate the
        bundle's rep failed, and for zone gates failed in different reps.
    """
    rep = result.gate_reps.get(gate_name)
    evaluation = result.gate_evaluation
    if rep is None or rep == result.bundle_rep or evaluation is None:
        return None
    if not any(
        v.gate_name == gate_name and v.status == GateStatus.FAILED for v in evaluation.verdicts
    ):
        return None
    if gate_name in _ZONE_GATES and _zone_gates_split(evaluation, result.gate_reps):
        return None
    return rep


def _rosbag_series(source: MetricsSnapshot, base: MetricsSnapshot, field: str) -> list[tuple]:
    """Return the failing env's rosbag series, timed against the base bag's first stamp.

    A bag stores its samples relative to its own earliest stamp, and the
    headline snapshot keeps the base bag's. The copied samples therefore
    shift by the difference between the two.
    """
    if source.rosbag_metrics is None or base.rosbag_metrics is None:
        return []
    shift = (source.rosbag_metrics.first_stamp_s or 0.0) - (
        base.rosbag_metrics.first_stamp_s or 0.0
    )
    return [(t + shift, *rest) for t, *rest in getattr(source.rosbag_metrics, field)]


def _compose_headline_metrics(
    per_env: Sequence[ScenarioResult],
    rep_index: int,
    gate_evaluation: GateResults | None,
    gate_source_envs: dict[str, int],
    *,
    keep_zone_fields: bool = False,
) -> MetricsSnapshot | None:
    """Headline snapshot: the representative env's, corrected per failed gate.

    The base snapshot is the representative env's (one concrete run, the same
    env whose bundle is promoted). When a *different* env drove a FAILED
    verdict for some gate, that gate's measured field is overridden from the
    failing env, so no failed gate is ever shown beside a headline value from
    an env that passed it. For speed, the failing env's *effective*
    (rosbag-preferred) value is written to the snapshot field and, when the
    base snapshot has one, to the rosbag supplement as well, so both sources
    agree with the verdict. A failed clearance gate copies that env's world
    clearance reading, the body and instant its verdict names. A verdict
    judged on a whole series copies the failing env's series too, so the
    excursion or the zone entry it names is in the bundle. A failed goal
    copies where that env's robot ended, which its verdict names, what that
    env's Nav2 reported and how far its localizer was off. A failed collision gate copies that env's count and
    the moving actor's contact the count ends at. With *keep_zone_fields* the
    zone gates copy nothing.
    """
    base = per_env[rep_index].metrics
    if base is None or gate_evaluation is None:
        return base

    updates: dict[str, object] = {}
    rosbag_updates: dict[str, object] = {}
    for verdict in gate_evaluation.verdicts:
        if verdict.status != GateStatus.FAILED:
            continue
        source_index = gate_source_envs.get(verdict.gate_name)
        if source_index is None or source_index == rep_index:
            continue
        source = per_env[source_index].metrics
        if source is None:
            continue
        if verdict.gate_name == "min_clearance_m":
            updates["min_clearance_m"] = source.min_clearance_m
            updates["min_clearance_stamp_s"] = source.min_clearance_stamp_s
            updates["clearance_body"] = source.clearance_body
            updates["clearance_source"] = source.clearance_source
            updates["clearance_skip_reason"] = source.clearance_skip_reason
            updates["clearance_samples"] = list(source.clearance_samples)
            updates["clearance_gap"] = source.clearance_gap
        elif verdict.gate_name == "max_speed_mps":
            value, _, _ = _effective_max_speed(source)
            updates["max_speed_mps"] = value
            updates["speed_samples"] = list(source.speed_samples)
            if base.rosbag_metrics is not None:
                rosbag_updates["max_speed_mps"] = value
                rosbag_updates["speed_samples"] = _rosbag_series(source, base, "speed_samples")
        elif verdict.gate_name == "goal_reached":
            updates["goal_reached"] = source.goal_reached
            updates["nav_reported_status"] = source.nav_reported_status
            updates["nav2_drive"] = source.nav2_drive
            updates["end_distance_to_goal_m"] = source.end_distance_to_goal_m
            updates["end_pose"] = source.end_pose
            updates["end_pose_instant"] = source.end_pose_instant
            updates["goal_tolerance_m"] = source.goal_tolerance_m
            updates["goal_tolerance_source"] = source.goal_tolerance_source
            updates["end_belief_error"] = source.end_belief_error
        elif verdict.gate_name in _ZONE_GATES and not keep_zone_fields:
            updates["speed_track"] = list(source.speed_track)
            updates["ground_truth_speed_track"] = list(source.ground_truth_speed_track)
            updates["ground_truth_coverage"] = source.ground_truth_coverage
            updates["forbidden_zone_entries"] = source.forbidden_zone_entries
            if base.rosbag_metrics is not None:
                rosbag_updates["speed_track"] = _rosbag_series(source, base, "speed_track")
        elif verdict.gate_name == "collisions":
            updates["collision_count"] = source.collision_count
            updates["actor_contact"] = source.actor_contact

    if not updates:
        return base
    if rosbag_updates:
        updates["rosbag_metrics"] = base.rosbag_metrics.model_copy(update=rosbag_updates)
    return base.model_copy(update=updates)
