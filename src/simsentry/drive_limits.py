# SPDX-License-Identifier: MIT
"""Compare the robot's measured turn floor with the first turn step Nav2 allows from rest.

Some Nav2 nodes limit each new turn command to the robot's *measured* turn
rate plus one acceleration step. When the robot does not turn at that rate,
the measured rate stays zero, the next command is limited the same way, and
the robot never starts turning. The comparison is between the drive probe's
turn floor and the step the parameters the run launched Nav2 with allow.

Nodes whose commands follow the measured velocity, with the step each one
applies:

- ``nav2_mppi_controller::MPPIController`` on Jazzy and later, unless
  ``open_loop``: ``az_max × model_dt``. MPPI clamps the first control it
  samples to the measured rate plus that step. When its period equals
  ``model_dt`` it sends the next control of the optimized sequence, so the
  step bounds what it samples rather than what it sends. On the reference
  robot a turn floor above that step produced the aborts this check exists
  for, and a floor below it produced none. The sampled step is therefore
  the figure compared.
- ``nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController``
  with ``use_rotate_to_heading``: ``max_angular_accel / controller_frequency``.
- ``nav2_rotation_shim_controller::RotationShimController`` with
  ``closed_loop``: ``max_angular_accel / controller_frequency``, and its
  ``primary_controller`` by the same rules.
- ``velocity_smoother`` with ``feedback: CLOSED_LOOP``:
  ``max_accel[2] / smoothing_frequency``.

MPPI on Humble applies no such limit. DWB samples its commands across the
whole ``sim_time`` horizon rather than one step, so it has no step to compare.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from simsentry.adapters.nav2 import launched_params
from simsentry.adapters.drive_preflight import (
    YAW_PROBE_RATES_RADPS,
    DriveProbeRecord,
    FirstTurnStep,
)
from simsentry.eval.gates import GateStatus

if TYPE_CHECKING:
    from simsentry.runner import ScenarioResult

logger = logging.getLogger(__name__)

_MPPI = "MPPIController"
_RPP = "RegulatedPurePursuitController"
_ROTATION_SHIM = "RotationShimController"

# Node defaults, read from the Nav2 sources of both supported distros.
_CONTROLLER_FREQUENCY_HZ = 20.0
_MPPI_AZ_MAX = 3.5
_MPPI_MODEL_DT_S = 0.05
_ROTATE_MAX_ANGULAR_ACCEL = 3.2
_SMOOTHER_MAX_ACCEL = (2.5, 0.0, 3.2)
_SMOOTHER_FREQUENCY_HZ = 20.0


def _ros_parameters(params: dict, node: str) -> dict:
    return launched_params(params, f"/{node}")


def _plugin_class(plugin: str) -> str:
    return plugin.replace("/", "::").split("::")[-1]


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _controller_steps(
    node: str,
    plugin: str,
    block: dict,
    frequency_hz: float,
    ros_distro: str | None,
) -> tuple[list[FirstTurnStep], list[str]]:
    """Return the first turn steps of one controller plugin, and why any is missing."""
    kind = _plugin_class(plugin)
    if kind == _MPPI:
        if ros_distro is None:
            return [], [f"{node}: ROS_DISTRO is unset, so MPPI's first turn step is unknown"]
        if ros_distro == "humble" or _as_bool(block.get("open_loop", False)):
            return [], []
        az_max = float(block.get("az_max", _MPPI_AZ_MAX))
        model_dt = float(block.get("model_dt", _MPPI_MODEL_DT_S))
        return [
            FirstTurnStep(
                node=node,
                plugin=plugin,
                step_radps=round(az_max * model_dt, 4),
                formula=f"az_max {az_max:g} × model_dt {model_dt:g}",
            )
        ], []
    if kind == _RPP:
        if not _as_bool(block.get("use_rotate_to_heading", True)):
            return [], []
        return [_rotate_step(node, plugin, block, frequency_hz)], []
    if kind == _ROTATION_SHIM:
        steps: list[FirstTurnStep] = []
        notes: list[str] = []
        if _as_bool(block.get("closed_loop", True)):
            steps.append(_rotate_step(node, plugin, block, frequency_hz))
        primary = block.get("primary_controller")
        if isinstance(primary, str) and primary:
            primary_steps, primary_notes = _controller_steps(
                node, primary, block, frequency_hz, ros_distro
            )
            steps.extend(primary_steps)
            notes.extend(primary_notes)
        return steps, notes
    if kind == "DWBLocalPlanner":
        return [], []
    return [], [f"{node}: no first turn step is known for {plugin}, so it was not compared"]


def _rotate_step(node: str, plugin: str, block: dict, frequency_hz: float) -> FirstTurnStep:
    accel = float(block.get("max_angular_accel", _ROTATE_MAX_ANGULAR_ACCEL))
    return FirstTurnStep(
        node=node,
        plugin=plugin,
        step_radps=round(accel / frequency_hz, 4),
        formula=f"max_angular_accel {accel:g} / controller_frequency {frequency_hz:g}",
    )


def first_turn_steps(params: dict, ros_distro: str | None) -> tuple[list[FirstTurnStep], list[str]]:
    """Return the first turn steps a Nav2 parameter tree allows, with notes on what was skipped.

    Args:
        params: The parsed parameter tree the run launched Nav2 with.
        ros_distro: The ROS 2 distribution name (``"humble"``, ``"jazzy"``),
            or ``None`` when unknown.

    Returns:
        One step per node that limits its first turn from rest, and one
        note per controller plugin whose step could not be computed.
    """
    steps: list[FirstTurnStep] = []
    notes: list[str] = []
    controller = _ros_parameters(params, "controller_server")
    frequency_hz = float(controller.get("controller_frequency", _CONTROLLER_FREQUENCY_HZ))
    plugin_ids = controller.get("controller_plugins", ["FollowPath"])
    if isinstance(plugin_ids, str):
        plugin_ids = [plugin_ids]
    for plugin_id in plugin_ids:
        block = controller.get(plugin_id)
        if not isinstance(block, dict) or not isinstance(block.get("plugin"), str):
            continue
        plugin_steps, plugin_notes = _controller_steps(
            f"controller_server {plugin_id}", block["plugin"], block, frequency_hz, ros_distro
        )
        steps.extend(plugin_steps)
        notes.extend(plugin_notes)
    smoother = _ros_parameters(params, "velocity_smoother")
    if str(smoother.get("feedback", "OPEN_LOOP")).upper() == "CLOSED_LOOP":
        max_accel = smoother.get("max_accel", list(_SMOOTHER_MAX_ACCEL))
        accel = (
            float(max_accel[2])
            if isinstance(max_accel, list) and len(max_accel) > 2
            else _SMOOTHER_MAX_ACCEL[2]
        )
        frequency = float(smoother.get("smoothing_frequency", _SMOOTHER_FREQUENCY_HZ))
        steps.append(
            FirstTurnStep(
                node="velocity_smoother",
                plugin="velocity_smoother",
                step_radps=round(accel / frequency, 4),
                formula=f"max_accel[2] {accel:g} / smoothing_frequency {frequency:g}",
            )
        )
    return steps, notes


def find_turn_step_conflict(record: DriveProbeRecord, steps: list[FirstTurnStep]) -> str | None:
    """Name a first turn step the robot's turn floor is above, or return ``None``.

    Args:
        record: The drive probe record with a complete turn probe.
        steps: The first turn steps from :func:`first_turn_steps`.

    Returns:
        A sentence naming the smallest step below the floor and the rates
        that bracket the floor, or ``None`` when no step is below it or the
        turn probe did not finish.
    """
    if not steps or not record.yaw_probe_complete:
        return None
    floor = record.yaw_floor_radps
    below = [s for s in steps if floor is None or s.step_radps < floor]
    if not below:
        return None
    step = min(below, key=lambda s: s.step_radps)
    limit = (
        f"{step.node} limits its first turn from rest to {step.step_radps:.3f} rad/s "
        f"({step.formula})"
    )
    if floor is None:
        return (
            f"the robot made no in-place turn at any probed rate up to "
            f"{YAW_PROBE_RATES_RADPS[-1]:.2f} rad/s, and {limit}: a turn from rest can stall "
            f"because the robot never answers the first command"
        )
    slower = [s.commanded_radps for s in record.yaw_steps if s.commanded_radps < floor]
    bracket = (
        f"did not turn in place at {max(slower):.2f} rad/s and turned at {floor:.2f} rad/s"
        if slower
        else f"turned in place at {floor:.2f} rad/s, the slowest rate probed"
    )
    return f"the robot {bracket}, but {limit}: a turn from rest can stall below the robot's minimum turn rate"


def check_first_turn_steps(
    record: DriveProbeRecord | None, params_path: Path, *, label: str
) -> DriveProbeRecord | None:
    """Compare the probe's turn floor with the Nav2 parameters the run launched.

    Logs a warning naming any conflict. The comparison never stops a run,
    because a route that needs no turn from rest is unaffected.

    Args:
        record: The drive probe record, or ``None`` when no probe ran.
        params_path: The copy of the parameters the Nav2 launch used.
        label: The scenario (and env) the log lines name.

    Returns:
        *record* with the first turn steps, the notes and any conflict
        filled in, or ``None`` when *record* is ``None``.
    """
    if record is None:
        return None
    if not params_path.is_file():
        return record.model_copy(
            update={"first_turn_step_notes": ["no copy of the launched Nav2 parameters to read"]}
        )
    try:
        params = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        return record.model_copy(
            update={"first_turn_step_notes": [f"the launched Nav2 parameters did not parse: {exc}"]}
        )
    steps, notes = first_turn_steps(params, os.environ.get("ROS_DISTRO"))
    conflict = find_turn_step_conflict(record, steps)
    if conflict is not None:
        logger.warning("[%s] %s", label, conflict)
    return record.model_copy(
        update={
            "first_turn_steps": steps,
            "first_turn_step_notes": notes,
            "turn_step_conflict": conflict,
        }
    )


def explain_drive_limit(result: "ScenarioResult") -> str | None:
    """Return the measured drive limit that can explain a timeout or a missed goal, or ``None``.

    Args:
        result: A scenario result.

    Returns:
        The recorded turn step conflict when the run timed out or failed
        ``goal_reached``, else ``None``.
    """
    record = result.drive_probe
    if record is None or record.turn_step_conflict is None:
        return None
    goal_failed = result.gate_evaluation is not None and any(
        v.gate_name == "goal_reached" and v.status == GateStatus.FAILED
        for v in result.gate_evaluation.verdicts
    )
    if result.status == "timeout" or goal_failed:
        return record.turn_step_conflict
    return None
