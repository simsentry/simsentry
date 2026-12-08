# SPDX-License-Identifier: MIT
"""Verdict signatures: the determinism-relevant reduction of a scenario result.

A signature keeps the per-gate pass/fail/skip statuses, the overall status,
and the goal-reached flag, deliberately excluding the measured float metrics
(clearance, speed), which jitter run to run without changing a verdict. Two
runs are verdict-identical iff their signatures are equal.

This module must stay standard-library-only so it imports under a bare
system interpreter with no third-party packages installed.
"""

from __future__ import annotations


def verdict_signature(payload: dict) -> dict:
    """Reduce a ``result.json`` payload to its determinism-relevant verdict.

    Args:
        payload: Parsed ``result.json`` contents.

    Returns:
        ``{"overall": str|None, "goal_reached": bool, "gates": {name: status}}``.
    """
    gate_eval = payload.get("gate_evaluation") or {}
    verdicts = gate_eval.get("verdicts") or []
    gates = {
        v.get("gate_name"): v.get("status") for v in verdicts if v.get("gate_name") is not None
    }
    return {
        "overall": payload.get("status"),
        "goal_reached": bool(payload.get("goal_reached")),
        "gates": gates,
    }


def signature_diff(signatures: list[dict]) -> dict:
    """Identify the verdict fields that vary across distinct signatures.

    Args:
        signatures: Two or more distinct verdict signatures.

    Returns:
        Only the fields that differ: any of ``overall`` / ``goal_reached``
        / ``gates`` (keyed by gate name) → the sorted differing values.
    """
    diff: dict = {}
    overalls = sorted({str(s.get("overall")) for s in signatures})
    if len(overalls) > 1:
        diff["overall"] = overalls
    goals = sorted({str(s.get("goal_reached")) for s in signatures})
    if len(goals) > 1:
        diff["goal_reached"] = goals
    gate_names = sorted({g for s in signatures for g in (s.get("gates") or {})})
    gate_diff: dict[str, list[str]] = {}
    for name in gate_names:
        vals = sorted({str((s.get("gates") or {}).get(name)) for s in signatures})
        if len(vals) > 1:
            gate_diff[name] = vals
    if gate_diff:
        diff["gates"] = gate_diff
    return diff
