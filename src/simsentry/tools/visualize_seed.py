#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Visualize a SimSentry scenario seed as a pre-run 2D floor-plan PNG.

Unlike ``visualize_run.py`` (which consumes a replay bundle), this tool
renders a seed *before* it is run: warehouse walls + shelves + forbidden
zones + start/goal poses + dynamic actor spawns + planned trajectories,
plus validation overlays that flag authoring mistakes.

Usage::

    # Single seed
    python3 -m simsentry.tools.visualize_seed \\
        --seed src/simsentry/scenarios/seeds/wh_nav_bas_001.yaml \\
        --output preview.png

    # Batch: every .yaml under --suite, PNG per seed + preview_report.md
    python3 -m simsentry.tools.visualize_seed \\
        --suite src/simsentry/scenarios/seeds/ \\
        --output-dir output/preview_png/
"""

from __future__ import annotations

import argparse
import bisect
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from simsentry.eval.actors import SPEED_RANGE_MIN_MPS, describe_speeds
from simsentry.robot_outline import RobotOutline
from simsentry.scenarios.held_vehicle import HeldVehicle, HeldVehiclePlan
from simsentry.scenarios.loader import (
    ActorTrigger,
    DynamicActor,
    ForbiddenZone,
    Pose,
    ScenarioSeed,
    load_seed,
)
from simsentry.scenarios.stopping import stopping_time_s
from simsentry.tools import floorplan
from simsentry.tools.floorplan import (
    FORKLIFT_SIZE,
    HUMAN_RADIUS,
    THEMES,
    LabelRequest,
    LayoutGeometry,
    Theme,
    actor_color,
    actor_footprint_radius,
    actor_footprint_size,
    actor_patch,
    base_legend_handles,
    draw_aisle_dimension,
    draw_actor_trigger,
    draw_envelope,
    draw_legend,
    draw_notes_banner,
    draw_obstacles,
    draw_spec_block,
    draw_start_goal,
    draw_zones,
    finalize_layout,
    new_floorplan_figure,
    place_labels,
    point_to_segment_distance,
    require_matplotlib,
    rotated_rect_corners,
    segment_to_box_distance,
    save_floorplan,
    segment_intersects_bounds,
)
from simsentry.worlds.generator import (
    ROBOT_RADIUS_DEFAULT,
    SURFACE_FRICTION,
    WorldGenParams,
    compute_mixed_flow_geometry,
    compute_tight_aisle_geometry,
    compute_wide_industrial_geometry,
    params_from_seed,
)
from simsentry.worlds.layout_helpers import Obstacle, obstacles_for, seed_obstacle_aabbs
from simsentry.worlds.map_generator import rasterize_occupied_points
from simsentry.worlds.route_model import (
    ROUTE_PLANNING_MARGIN_M,
    costmap_planning_radius_m,
    envelope_planning_radius_m,
    min_route_distance_to_aabb,
    plan_route,
    planning_radius_m,
    point_along_route,
    route_arc_lengths,
)

# Validation thresholds.
_MIN_PATH_DIST_M: float = 2.0
_GOAL_NEAR_SHELF_M: float = 0.2
_PERIMETER_SKIRT_M: float = 1.0

# Route-liveness heuristic thresholds. Distances are judged against the
# coarse-grid plausible route (see :mod:`simsentry.worlds.route_model`),
# not the straight start-to-goal segment. Shipped adversarial zones sit
# within ~2.4 m of the route; the audited dead zones sat 8 m or more off
# it, so 4.0 m separates the two classes with margin on both sides.
_FZ_OFF_ROUTE_WARN_M: float = 4.0
_PLAUSIBLE_SPEED_MIN_MPS: float = 0.15
_PLAUSIBLE_SPEED_MAX_MPS: float = 2.0
# Absorbs the actor driver's pre-goal anchor offset and robot
# acceleration transients around the computed arrival window.
_TIMING_SLACK_S: float = 5.0
_ACTOR_TIME_STEP_S: float = 0.25
_SPEED_RANGE_STEP_MPS: float = 0.01
_SPEED_RANGE_TIME_STEP_S: float = 0.05
# An actor whose track meets the route at a shallower angle moves along the
# lane, and the actor driver's lead rule leaves it to the trigger area.
_CROSSING_MIN_SIN: float = 0.2
# The actor driver reads the robot's velocity over at least this span before
# a lead can release anything.
_LEAD_VELOCITY_SPAN_S: float = 0.2
_ROUTE_SAMPLE_SPACING_M: float = 0.25
_LANE_PROBE_STEP_M: float = 0.05
# Two coarse-grid routes threading the same corridor separate by up to a
# diagonal cell step, so only a wider gap marks a genuine fork.
_ROUTE_FORK_TOLERANCE_M: float = 0.15
# An actor track this close to the route line is on it. Seeds place actors
# to the centimeter, and a track authored to cross the line reads a float
# residue rather than an exact zero.
_ACTOR_LANE_TOLERANCE_M: float = 0.01
ACTOR_BODY_ACROSS_MIN_M: float = 0.10
"""How far a moving actor's body reaches over the route line to be sure of a robot on it, in meters.

Above the 0.098 m of lateral drift measured on the reference robots, so a robot that holds its
line meets the body whatever its width.
"""
# Route-length ratio above which a wider robot has left the corridor the seed
# is about. Across the shipped packs a route that still threads its corridor
# measures at most 1.09, and one that goes around measures 1.11 or more.
ROUTE_DETOUR_WARN_RATIO: float = 1.10
_ENVELOPE_RADIUS_TOLERANCE_M: float = 0.01
# A planning radius no warehouse robot reaches: every archetype's aisles are
# narrower than 4 m, so the bisection stops there.
_ENVELOPE_RADIUS_CEILING_M: float = 2.0

# Localizability thresholds, judged against the occupancy map the run
# serves to the localizer. The reference range is the TB3 LDS lidar the
# shipped packs are calibrated against; a longer-range robot localizes
# where the reference cannot, so findings stay advisory WARNs.
LOCALIZATION_RANGE_M: float = 3.5
# A dead-reckoned stretch under ~4.5 m survives on this stack; beyond it
# the pose belief drifts or relocks wrong, and verdicts can be false
# both ways (belief-jump aborts and hollow passes).
_DARK_ARC_FAIL_M: float = 4.5

# Height of the reference robot's 2-D scan plane above the floor: TB3
# waffle base_footprint to base_link (0.010) plus base_link to base_scan
# (0.122). An unmapped obstacle must stand clear of this plane to return
# reliably. An obstacle the scan only grazes returns intermittently and
# its costmap marks flicker.
REFERENCE_SCAN_PLANE_M: float = 0.132

# Pace used to estimate how long a route takes. This is the measured
# average speed of a whole drive on the reference stack, including
# replanning and recovery, not the robot's top speed. A blocked-route
# drive that discovers the blockage, backs out and detours averaged
# 0.096 m/s end to end.
BUDGET_PACE_MPS: float = 0.10
# Budgets are rounded up to whole minutes, so an estimate always ends up
# at or under its budget and any overshoot is a real shortfall.
_BUDGET_QUANTUM_S: int = 60
_BUDGET_FLOOR_S: int = 240

# Stable marker substrings for programmatic handling of the heuristic
# warnings (the Pro generator rejects sampled seeds carrying them).
NO_ROUTE_MARKER: str = "no traversable start-to-goal route"
ZONE_OFF_ROUTE_MARKER: str = "off the plausible route"
ZONE_BLOCKS_ROUTE_MARKER: str = "blocks every plausible route"
ACTOR_TIMING_MARKER: str = "cannot coincide with any plausible robot"
GOAL_UNANCHORED_MARKER: str = "beyond the reference scan range"
DARK_ARC_MARKER: str = "no mapped structure within the reference scan range"
BUDGET_SHORT_MARKER: str = "below the time its route needs"
SPEED_ZONES_UNVERIFIED_MARKER: str = "unverified without gates.speed_zone_violation"
SPEED_ZONE_OFF_ROUTE_MARKER: str = "core misses the plausible route"
TRIGGER_OFF_ROUTE_MARKER: str = "trigger area misses the plausible route"
TRIGGER_AFTER_ENCOUNTER_MARKER: str = "trigger is not ahead of the encounter"
ACTOR_LANE_MARGIN_MARKER: str = "leaves less room beside the line than a robot needs"
ACTOR_SPEED_RANGE_MARKER: str = "presents its encounter at"
ACTOR_LEAD_UNUSED_MARKER: str = "never applies"
HELD_PARKING_MARKER: str = "parks where a robot drives"
ROBOT_OUT_OF_ENVELOPE_MARKER: str = "robot_out_of_envelope"
ROUTE_DETOUR_MARKER: str = "route_detour_for_robot"


def _actor_footprint_corners_at(
    actor: DynamicActor,
    x: float,
    y: float,
    yaw: float,
) -> list[tuple[float, float]]:
    sx, sy = actor_footprint_size(actor.type)
    return rotated_rect_corners(x, y, sx, sy, yaw)


def _with_article(noun: str) -> str:
    return f"an {noun}" if noun.startswith(("a", "e", "i", "o", "u")) else f"a {noun}"


def _corners_overlap_aabb(corners: list[tuple[float, float]], obs: Obstacle) -> bool:
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    if max(xs) < obs.x_min or min(xs) > obs.x_max:
        return False
    if max(ys) < obs.y_min or min(ys) > obs.y_max:
        return False
    return True


def _segment_intersects_aabb(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    obs: Obstacle,
) -> bool:
    return segment_intersects_bounds(x0, y0, x1, y1, obs.x_min, obs.x_max, obs.y_min, obs.y_max)


@dataclass(frozen=True)
class SeedWarning:
    """A validation finding."""

    severity: str  # "WARN" | "FAIL"
    message: str


def _archetype_envelope(
    params: WorldGenParams,
) -> tuple[float, float, tuple[float, float, float, float] | None]:
    if params.archetype == "tight_aisle":
        geo = compute_tight_aisle_geometry(params)
        return geo["width_x"], geo["depth_y"], None
    if params.archetype == "mixed_flow":
        geo = compute_mixed_flow_geometry(params)
        hx = geo["width_x"] / 2.0
        # The tinted staging plane tiles from the north bank face to the
        # north wall (depth_y/2), past the nominal staging depth.
        staging = (-hx, geo["banks_top_y"], hx, geo["depth_y"] / 2.0)
        return geo["width_x"], geo["depth_y"], staging
    if params.archetype == "wide_industrial":
        geo = compute_wide_industrial_geometry(params)
        return geo["width_x"], geo["depth_y"], None
    raise ValueError(f"Unknown archetype: {params.archetype}")


def build_layout_geometry(seed: ScenarioSeed) -> LayoutGeometry:
    """Return walls envelope + obstacle AABBs for a seed's archetype.

    Seed-authored static obstacles are appended as ``kind="obstacle"``
    AABBs: unmapped in the occupancy grid, but blocking for route
    planning and authoring-time clearance checks.
    """
    params = params_from_seed(seed)
    width_x, depth_y, staging = _archetype_envelope(params)
    obstacles = obstacles_for(params, include_walls=True)
    obstacles.extend(seed_obstacle_aabbs(seed.layout.obstacles or []))
    return LayoutGeometry(width_x, depth_y, obstacles, staging)


def _zone_fully_contains_point(zone: ForbiddenZone, x: float, y: float) -> bool:
    return zone.x_min <= x <= zone.x_max and zone.y_min <= y <= zone.y_max


def _min_clearance(x: float, y: float, obstacles: Iterable[Obstacle]) -> float:
    best = math.inf
    for obs in obstacles:
        d = obs.distance_to(x, y)
        if d < best:
            best = d
    return best


def _fallback_timed_waypoints(actor: DynamicActor) -> list[tuple[float, float, float]] | None:
    """Time-parameterize a moving actor's trajectory without the Pro package.

    Mirrors the actor-driver timing semantics: an optional hold at start
    for ``delay_s``, then constant-speed straight segments along
    ``start.yaw`` (with a mid-trajectory hold for ``traverse_with_pause``).

    Args:
        actor: The dynamic actor configuration.

    Returns:
        ``(time_s, x, y)`` waypoints, or ``None`` for an actor with no timeline of its own.
    """
    if not _has_timeline(actor):
        return None
    delay = actor.delay_s or 0.0
    x0, y0, yaw = actor.start.x, actor.start.y, actor.start.yaw
    ux, uy = math.cos(yaw), math.sin(yaw)

    waypoints: list[tuple[float, float, float]] = [(0.0, x0, y0)]
    t = 0.0
    if delay > 0:
        t += delay
        waypoints.append((t, x0, y0))

    if actor.behavior == "traverse":
        t += actor.distance_m / actor.speed_mps
        waypoints.append((t, x0 + ux * actor.distance_m, y0 + uy * actor.distance_m))
        return waypoints

    exit_m = actor.exit_m if actor.exit_m is not None else actor.enter_m
    x_pause = x0 + ux * actor.enter_m
    y_pause = y0 + uy * actor.enter_m
    t += actor.enter_m / actor.speed_mps
    waypoints.append((t, x_pause, y_pause))
    t += actor.hold_s
    waypoints.append((t, x_pause, y_pause))
    t += exit_m / actor.speed_mps
    waypoints.append((t, x_pause + ux * exit_m, y_pause + uy * exit_m))
    return waypoints


def _has_timeline(actor: DynamicActor) -> bool:
    """Whether the actor's moves follow a clock alone, not where the robot is."""
    return actor.behavior not in ("stationary", "hold_and_clear") and actor.start is not None


def actor_timed_path(actor: DynamicActor) -> list[tuple[float, float, float]] | None:
    """Return ``(time_s, x, y)`` waypoints for a moving actor, or ``None``.

    A ``hold_and_clear`` vehicle has no timeline: it stops and pauses by the robot's pose.
    """
    if not _has_timeline(actor):
        return None
    compute = _get_waypoint_computer()
    if compute is not None:
        try:
            return [(w[0], w[1], w[2]) for w in compute(actor)]
        except Exception:
            pass
    return _fallback_timed_waypoints(actor)


def _sample_timed_path(
    waypoints: list[tuple[float, float, float]],
    step_s: float,
) -> list[tuple[float, float, float]]:
    """Interpolate a timed waypoint path at a fixed time step."""
    samples: list[tuple[float, float, float]] = []
    t_end = waypoints[-1][0]
    t = 0.0
    seg = 0
    while t <= t_end:
        while seg < len(waypoints) - 1 and waypoints[seg + 1][0] < t:
            seg += 1
        t0, x0, y0 = waypoints[seg]
        if seg == len(waypoints) - 1:
            samples.append((t, x0, y0))
        else:
            t1, x1, y1 = waypoints[seg + 1]
            frac = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            frac = min(max(frac, 0.0), 1.0)
            samples.append((t, x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac))
        t += step_s
    t_last, x_last, y_last = waypoints[-1]
    samples.append((t_last, x_last, y_last))
    return samples


def _sampled_route_arcs(
    route: list[tuple[float, float]],
) -> list[tuple[float, float, float]]:
    """Downsample a route polyline to ``(x, y, arc_length)`` waypoints."""
    arcs = route_arc_lengths(route)
    sampled: list[tuple[float, float, float]] = []
    next_arc = 0.0
    for (x, y), arc in zip(route, arcs):
        if arc >= next_arc:
            sampled.append((x, y, arc))
            next_arc = arc + _ROUTE_SAMPLE_SPACING_M
    if sampled[-1][2] < arcs[-1]:
        sampled.append((*route[-1], arcs[-1]))
    return sampled


def _actor_encounter_radius(actor: DynamicActor) -> float:
    """Return the robot-to-actor-center distance that counts as an encounter.

    Robot footprint radius plus the actor's largest half-extent. This is
    the collision corridor, not a proximity speed_range: an actor parked just
    outside it constrains nothing.
    """
    if actor.type == "forklift":
        half_extent = max(FORKLIFT_SIZE) / 2.0
    elif actor.type == "human":
        half_extent = HUMAN_RADIUS
    else:
        half_extent = 0.2
    return ROBOT_RADIUS_DEFAULT + half_extent


def _actor_presence(
    waypoints: list[tuple[float, float, float]],
    encounter_radius: float,
    route_samples: list[tuple[float, float, float]],
) -> list[tuple[float, float]]:
    """Return ``(t_actor, route_arc)`` pairs where the actor's corridor touches the route."""
    presence: list[tuple[float, float]] = []
    for t, ax, ay in _sample_timed_path(waypoints, _ACTOR_TIME_STEP_S):
        best_arc: float | None = None
        best_d = encounter_radius
        for rx, ry, arc in route_samples:
            d = math.hypot(ax - rx, ay - ry)
            if d <= best_d:
                best_d = d
                best_arc = arc
        if best_arc is not None:
            presence.append((t, best_arc))
    return presence


def _trigger_route_arc(
    trigger: ActorTrigger,
    route_samples: list[tuple[float, float, float]],
) -> float | None:
    """Return the arc at which the route first enters the trigger area, or ``None``."""
    arcs = [
        arc
        for rx, ry, arc in route_samples
        if math.hypot(rx - trigger.x, ry - trigger.y) <= trigger.radius_m
    ]
    return min(arcs) if arcs else None


def _encounter_is_plausible(
    presence: list[tuple[float, float]],
    waypoints: list[tuple[float, float, float]],
    route_samples: list[tuple[float, float, float]],
    encounter_radius: float,
    arc_origin: float,
) -> bool:
    """Whether a robot in the plausible speed range, at ``arc_origin`` at t=0, meets the actor.

    Route arcs before the origin are behind the robot when its timeline
    starts, so presence there cannot count.
    """
    for t_actor, arc in presence:
        leg = arc - arc_origin
        if leg < 0.0:
            continue
        lo = leg / _PLAUSIBLE_SPEED_MAX_MPS - _TIMING_SLACK_S
        hi = leg / _PLAUSIBLE_SPEED_MIN_MPS + _TIMING_SLACK_S
        if lo <= t_actor <= hi:
            return True

    # The trajectory's end is a permanent parked position, not an exit:
    # the driver stops updating and the model stays in the world. An
    # encounter there is plausible for any robot arriving at or after
    # the park time.
    t_park, x_park, y_park = waypoints[-1]
    for rx, ry, arc in route_samples:
        if math.hypot(x_park - rx, y_park - ry) <= encounter_radius:
            leg = arc - arc_origin
            if leg >= 0.0 and leg / _PLAUSIBLE_SPEED_MIN_MPS + _TIMING_SLACK_S >= t_park:
                return True
    return False


def _trigger_off_route_warning(index: int, actor: DynamicActor) -> SeedWarning:
    """Return the finding for an actor whose trigger area the route never enters."""
    trigger = actor.trigger
    return SeedWarning(
        "WARN",
        f"actor {index} ({actor.type}) trigger at ({trigger.x:.1f}, {trigger.y:.1f}) "
        f"radius {trigger.radius_m:.1f} m {TRIGGER_OFF_ROUTE_MARKER}: the robot "
        f"never enters the trigger area and the actor never starts",
    )


def _actor_timing_warning(
    index: int,
    actor: DynamicActor,
    route_samples: list[tuple[float, float, float]],
) -> SeedWarning | None:
    """Check one moving actor's encounter timing against the route.

    Flags the actor when its collision corridor intersects the plausible
    route only at times no robot in the plausible speed range could be
    there. The seed then degenerates to an empty run for every robot
    class. A triggered actor's clock starts where the route enters its
    trigger area. The speed range is then judged on the leg from trigger
    to encounter, and the trigger itself must touch the route ahead of
    the place the actor is first near the route. An actor with a release
    lead is judged by the speed_range finding instead, because its clock
    starts at the robot's approach.
    """
    waypoints = actor_timed_path(actor)
    if waypoints is None:
        return None
    if actor.trigger is not None and actor.trigger.lead_s is not None:
        return None

    encounter_radius = _actor_encounter_radius(actor)
    presence = _actor_presence(waypoints, encounter_radius, route_samples)
    if not presence:
        return None

    arc_origin = 0.0
    anchor = "goal dispatch"
    if actor.trigger is not None:
        trigger = actor.trigger
        trigger_arc = _trigger_route_arc(trigger, route_samples)
        if trigger_arc is None:
            return _trigger_off_route_warning(index, actor)
        # The encounter is where the actor first comes near the route in its own time: a
        # crossing actor's entry point, or the place an actor walking along the route starts from.
        encounter_arc = min(presence)[1]
        if trigger_arc >= encounter_arc:
            return SeedWarning(
                "WARN",
                f"actor {index} ({actor.type}) trigger at route arc {trigger_arc:.1f} m "
                f"{TRIGGER_AFTER_ENCOUNTER_MARKER} at arc {encounter_arc:.1f} m: the actor "
                f"starts only once the robot is already there",
            )
        arc_origin = trigger_arc
        anchor = f"its trigger (route arc {trigger_arc:.1f} m)"

    if _encounter_is_plausible(presence, waypoints, route_samples, encounter_radius, arc_origin):
        return None

    t_min = min(t for t, _ in presence)
    t_max = max(t for t, _ in presence)
    return SeedWarning(
        "WARN",
        f"actor {index} ({actor.type}) is near the plausible route only during "
        f"t≈[{t_min:.0f}-{t_max:.0f}] s after {anchor}, which {ACTOR_TIMING_MARKER} "
        f"arrival there ({_PLAUSIBLE_SPEED_MIN_MPS}-{_PLAUSIBLE_SPEED_MAX_MPS} m/s), "
        f"the encounter never happens",
    )


@dataclass(frozen=True)
class ActorSpeedRange:
    """The robot speeds at which one moving actor presents its encounter.

    Attributes:
        index: The actor's position in ``actors.dynamic``.
        kind: ``"crossing"`` for an actor that crosses the route,
            ``"parked"`` for a vehicle that stops in the robot's lane on a
            pause, or ``None`` for an actor outside the finding whose lead
            never applies.
        speeds_mps: The speed intervals, from ``SPEED_RANGE_MIN_MPS`` up to the
            plausible top speed, at which a robot that drives the route at
            that speed and does not yield meets the encounter as authored,
            with time to stop before it.
        late_mps: The speed intervals at which the actor's timeline would bring it
            into the lane inside the robot's stopping distance. The actor drivers
            keep it short of the lane there, so the encounter is not presented.
        lead_unused: Whether the actor's trigger has a lead that never
            applies, because its track does not cross the route.
    """

    index: int
    kind: str | None
    speeds_mps: tuple[tuple[float, float], ...]
    late_mps: tuple[tuple[float, float], ...] = ()
    lead_unused: bool = False


def _robot_lane_extents(outline: RobotOutline | None) -> tuple[float, float, float]:
    """Return the robot's ``(front, rear, half width)`` in meters, the default radius when unknown."""
    if outline is None:
        return ROBOT_RADIUS_DEFAULT, ROBOT_RADIUS_DEFAULT, ROBOT_RADIUS_DEFAULT
    xs = [x for x, _ in outline.footprint]
    return max(xs), -min(xs), max(abs(y) for _, y in outline.footprint)


def _speed_intervals(speeds: np.ndarray, held: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Return the runs of *speeds* where *held* is true, as ``(lowest, highest)`` pairs."""
    intervals: list[tuple[float, float]] = []
    start: int | None = None
    for i, value in enumerate(held):
        if value and start is None:
            start = i
        if start is not None and (not value or i == len(held) - 1):
            end = i if value else i - 1
            intervals.append((round(float(speeds[start]), 2), round(float(speeds[end]), 2)))
            start = None
    return tuple(intervals)


def _run_starts(flags: np.ndarray) -> np.ndarray:
    """Return, for every sample, the index where its run of true *flags* began."""
    starts = np.arange(len(flags))
    for i in range(1, len(flags)):
        if flags[i - 1] and flags[i]:
            starts[i] = starts[i - 1]
    return starts


def _actor_speed_range(
    index: int,
    actor: DynamicActor,
    route_samples: list[tuple[float, float, float]],
    robot: tuple[float, float, float],
) -> ActorSpeedRange | None:
    """Measure the speeds at which one crossing or parking actor presents its encounter.

    Args:
        index: The actor's position in ``actors.dynamic``.
        actor: The dynamic actor.
        route_samples: The plausible route as ``(x, y, arc)`` samples.
        robot: The robot's ``(front, rear, half width)`` in meters.

    Returns:
        The speed_range, or ``None`` for an actor that neither crosses the route
        nor stops in the robot's lane on a pause and has no lead.
    """
    waypoints = actor_timed_path(actor)
    if waypoints is None or len(route_samples) < 2:
        return None
    front, rear, half_width = robot
    samples = np.array(_sample_timed_path(waypoints, _SPEED_RANGE_TIME_STEP_S))
    times, points = samples[:, 0], samples[:, 1:]

    route = np.array([(x, y) for x, y, _ in route_samples])
    seg_start, seg = route[:-1], route[1:] - route[:-1]
    seg_len = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
    rel = points[:, None, :] - seg_start[None, :, :]
    along = np.clip((rel * seg).sum(axis=2) / seg_len**2, 0.0, 1.0)
    offset = rel - along[..., None] * seg
    nearest = np.argmin(np.hypot(offset[..., 0], offset[..., 1]), axis=1)
    rows = np.arange(len(points))
    arc = (
        np.array([a for _, _, a in route_samples])[nearest]
        + along[rows, nearest] * seg_len[nearest]
    )
    lateral = (
        seg[nearest, 0] * rel[rows, nearest, 1] - seg[nearest, 1] * rel[rows, nearest, 0]
    ) / seg_len[nearest]
    heading = np.arctan2(seg[nearest, 1], seg[nearest, 0])

    if actor.type == "forklift":
        rel_yaw = actor.start.yaw - heading
        cos, sin = np.abs(np.cos(rel_yaw)), np.abs(np.sin(rel_yaw))
        length, width = FORKLIFT_SIZE
        extent_along = length / 2.0 * cos + width / 2.0 * sin
        extent_across = length / 2.0 * sin + width / 2.0 * cos
    else:
        radius = actor_footprint_radius(actor.type)
        extent_along = np.full(len(points), radius)
        extent_across = np.full(len(points), radius)
    in_lane = np.abs(lateral) <= half_width + extent_across
    still = np.hypot(*np.diff(points, axis=0).T) < 1e-6
    resting = np.zeros(len(points), dtype=bool)
    resting[1:] |= still
    resting[:-1] |= still
    resting[-1] = True

    crossing_at: int | None = None
    for i in range(1, len(points)):
        if in_lane[i] and lateral[i - 1] * lateral[i] <= 0.0 and lateral[i - 1] != lateral[i]:
            if abs(math.sin(actor.start.yaw - heading[i])) >= _CROSSING_MIN_SIN:
                crossing_at = i
            break
    if crossing_at is not None:
        kind = "crossing"
        since = _run_starts(in_lane)
    elif actor.behavior == "traverse_with_pause" and bool((resting & in_lane).any()):
        kind = "parked"
        since = _run_starts(resting & in_lane)
    else:
        kind = None

    trigger = actor.trigger
    lead = trigger.lead_s if trigger is not None else None
    lead_unused = lead is not None and crossing_at is None
    if kind is None:
        return ActorSpeedRange(index, None, (), (), True) if lead_unused else None
    reach_arc, lane_entry_s, trigger_arc = 0.0, 0.0, 0.0
    if lead is not None and crossing_at is not None:
        reach_arc = arc[crossing_at] - front - extent_along[crossing_at]
        lane_entry_s = times[since[crossing_at]]
    elif trigger is not None:
        found = _trigger_route_arc(trigger, route_samples)
        if found is None:
            return ActorSpeedRange(index, kind, (), (), lead_unused)
        trigger_arc = found

    route_end = route_samples[-1][2]
    speeds = np.round(
        np.arange(SPEED_RANGE_MIN_MPS, _PLAUSIBLE_SPEED_MAX_MPS + 1e-9, _SPEED_RANGE_STEP_MPS),
        2,
    )
    presented = np.zeros(len(speeds), dtype=bool)
    late = np.zeros(len(speeds), dtype=bool)
    for k, speed in enumerate(speeds):
        if lead is not None and crossing_at is not None:
            release_arc = max(
                speed * _LEAD_VELOCITY_SPAN_S, reach_arc - speed * (lane_entry_s + lead)
            )
        else:
            release_arc = trigger_arc
        robot_arc = np.minimum(release_arc + speed * times, route_end)
        touching = (
            in_lane
            & (arc - extent_along <= robot_arc + front)
            & (arc + extent_along >= robot_arc - rear)
        )
        if touching.any():
            first = int(np.argmax(touching))
            contact_s = times[first]
        elif in_lane[-1]:
            first = len(points) - 1
            final_arc = arc[-1] - extent_along[-1] - front
            if robot_arc[-1] - rear > arc[-1] + extent_along[-1] or final_arc > route_end:
                continue
            contact_s = max(times[-1], (final_arc - release_arc) / speed)
        else:
            continue
        if kind == "parked" and not resting[first]:
            continue
        presented[k] = contact_s - times[since[first]] >= stopping_time_s(speed)
        late[k] = kind == "crossing" and not presented[k]
    return ActorSpeedRange(
        index,
        kind,
        _speed_intervals(speeds, presented),
        _speed_intervals(speeds, late),
        lead_unused,
    )


def held_vehicle_plan(actor: DynamicActor, outline: RobotOutline | None) -> HeldVehiclePlan:
    """Return the plan the actor drivers step for a ``hold_and_clear`` actor.

    Args:
        actor: A dynamic actor with ``behavior == "hold_and_clear"``.
        outline: The robot under test's outline, or ``None`` for the default robot radius.

    Returns:
        The plan.
    """
    return HeldVehiclePlan.from_actor(
        actor, vehicle_radius_m=actor_footprint_size(actor.type)[0] / 2.0, outline=outline
    )


def _held_before_arrival(
    plan: HeldVehiclePlan,
    route_samples: list[tuple[float, float, float]],
    release_arc: float,
    speed: float,
) -> bool:
    """Whether the vehicle has held for the robot's stopping time when the robot reaches it.

    The robot drives the route from *release_arc* at *speed* and does not yield, and the vehicle
    reads a fresh pose on every step.
    """
    arcs = [arc for _, _, arc in route_samples]
    route_end = arcs[-1]
    vehicle = HeldVehicle(plan)
    held_since: float | None = None
    t = 0.0
    while True:
        arc = min(release_arc + speed * t, route_end)
        i = min(max(bisect.bisect_right(arcs, arc), 1), len(arcs) - 1)
        (x0, y0, a0), (x1, y1, a1) = route_samples[i - 1], route_samples[i]
        length = max(a1 - a0, 1e-9)
        frac = min(max((arc - a0) / length, 0.0), 1.0)
        robot_xy = (x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac)
        moving = arc < route_end
        scale = speed / length if moving else 0.0
        vehicle.step(t, robot_xy, ((x1 - x0) * scale, (y1 - y0) * scale))
        if vehicle.phase == "hold" and held_since is None:
            held_since = t
        if vehicle.gap_m(robot_xy) <= 0.0:
            return vehicle.phase == "hold" and t - held_since >= stopping_time_s(speed)
        if not moving:
            return False
        t += _SPEED_RANGE_TIME_STEP_S


def _held_speed_range(
    index: int,
    actor: DynamicActor,
    route_samples: list[tuple[float, float, float]],
    outline: RobotOutline | None,
) -> ActorSpeedRange:
    """Measure the speeds at which a ``hold_and_clear`` vehicle is stopped when the robot arrives.

    Args:
        index: The actor's position in ``actors.dynamic``.
        actor: The dynamic actor.
        route_samples: The plausible route as ``(x, y, arc)`` samples.
        outline: The robot under test's outline, or ``None`` for the default robot radius.

    Returns:
        The speed range, kind ``"parked"``.
    """
    release_arc = _trigger_route_arc(actor.trigger, route_samples)
    if release_arc is None or len(route_samples) < 2:
        return ActorSpeedRange(index, "parked", ())
    plan = held_vehicle_plan(actor, outline)
    speeds = np.round(
        np.arange(SPEED_RANGE_MIN_MPS, _PLAUSIBLE_SPEED_MAX_MPS + 1e-9, _SPEED_RANGE_STEP_MPS),
        2,
    )
    presented = np.array(
        [_held_before_arrival(plan, route_samples, release_arc, float(v)) for v in speeds]
    )
    return ActorSpeedRange(index, "parked", _speed_intervals(speeds, presented))


def measure_actor_speed_ranges(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    outline: RobotOutline | None = None,
    route: list[tuple[float, float]] | None = None,
) -> list[ActorSpeedRange] | None:
    """Measure the robot speeds at which each crossing or parking actor presents its encounter.

    A crossing presents its encounter at a speed when a robot driving the
    route at that speed meets the actor in its lane, with the actor there
    for the robot's stop beforehand. A vehicle that parks in the lane
    presents it when it has parked that long before the robot gets there.
    A ``hold_and_clear`` vehicle is stepped against a robot that drives the
    route at each speed.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        outline: The robot under test's outline, or ``None`` for the
            default robot radius.
        route: The seed's plausible route, when the caller already holds
            it. ``None`` plans it here, with the forbidden zones blocking it.

    Returns:
        One entry per crossing or parking actor and per actor whose lead
        never applies, or ``None`` when the seed has no plausible route.
    """
    if route is None:
        route = _keepout_route(seed, geometry)
    if route is None:
        return None
    route_samples = _sampled_route_arcs(route)
    robot = _robot_lane_extents(outline)
    speed_ranges = [
        _held_speed_range(index, actor, route_samples, outline)
        if actor.behavior == "hold_and_clear"
        else _actor_speed_range(index, actor, route_samples, robot)
        for index, actor in enumerate(seed.actors_dynamic)
    ]
    return [speed_range for speed_range in speed_ranges if speed_range is not None]


def _actor_speed_range_warnings(
    actor: DynamicActor, speed_range: ActorSpeedRange
) -> list[SeedWarning]:
    """Flag an actor whose encounter misses part of the plausible speed range, or whose lead never applies."""
    warnings: list[SeedWarning] = []
    if speed_range.lead_unused:
        warnings.append(
            SeedWarning(
                "WARN",
                f"actor {speed_range.index} ({actor.type}) has a release lead that {ACTOR_LEAD_UNUSED_MARKER}: "
                f"its track does not cross the route, so its trigger area releases it",
            )
        )
    if speed_range.kind is None:
        return warnings
    lead = actor.trigger is not None and actor.trigger.lead_s is not None
    if lead and not speed_range.speeds_mps and not speed_range.late_mps:
        warnings.append(
            SeedWarning(
                "WARN",
                f"actor {speed_range.index} ({actor.type}) is released by its lead, but its timeline "
                f"{ACTOR_TIMING_MARKER} ({_PLAUSIBLE_SPEED_MIN_MPS}-{_PLAUSIBLE_SPEED_MAX_MPS} m/s): "
                f"the encounter never happens",
            )
        )
        return warnings
    full = (
        len(speed_range.speeds_mps) == 1
        and speed_range.speeds_mps[0][0] <= _PLAUSIBLE_SPEED_MIN_MPS
        and speed_range.speeds_mps[0][1] >= _PLAUSIBLE_SPEED_MAX_MPS
    )
    if not full:
        what = (
            "in the lane ahead of the robot's stopping point and still there when the robot arrives"
            if speed_range.kind == "crossing"
            else "stopped in the lane before the robot reaches its stopping point"
        )
        plausible = f"{_PLAUSIBLE_SPEED_MIN_MPS}-{_PLAUSIBLE_SPEED_MAX_MPS} m/s"
        if speed_range.speeds_mps:
            reach = (
                f"robot speeds of {describe_speeds(speed_range.speeds_mps)} only, out of the "
                f"plausible {plausible}. At those speeds it is {what}."
            )
        else:
            reach = f"no robot speed in the plausible {plausible}. At none is it {what}."
        if speed_range.late_mps:
            reach += (
                f" At {describe_speeds(speed_range.late_mps)} it would enter the lane inside "
                f"the robot's stopping distance, so it waits short of the lane until the robot "
                f"has passed, and the robot never meets it."
            )
        warnings.append(
            SeedWarning(
                "WARN",
                f"actor {speed_range.index} ({actor.type}) {ACTOR_SPEED_RANGE_MARKER} {reach}",
            )
        )
    return warnings


@dataclass(frozen=True)
class ActorLaneMargin:
    """How close one moving actor comes to a straight seed's route line.

    Attributes:
        index: The actor's position in ``actors.dynamic``.
        center_offset_m: Closest the actor's center track comes to the
            route line, 0.0 where the track reaches it.
        body_margin_m: Closest the actor's swept body comes to the route
            line, 0.0 where the body covers it.
        body_reach_m: How far the swept body reaches past the route line
            toward the other side, 0.0 where it stays beside the line.
    """

    index: int
    center_offset_m: float
    body_margin_m: float
    body_reach_m: float


def _keepout_route(
    seed: ScenarioSeed, geometry: LayoutGeometry
) -> list[tuple[float, float]] | None:
    """Plan the start->goal route with every forbidden zone blocking it.

    The keepout filter makes the robot drive around the zones, so this is the
    route the speed zones and the actors meet it on.

    Returns:
        The route, or ``None`` when the zones leave no route to the goal.
    """
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    return plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=seed.layout.forbidden_zones or [],
    )


def measure_actor_lane_margins(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    route: list[tuple[float, float]] | None = None,
) -> list[ActorLaneMargin] | None:
    """Measure how close each moving actor comes to a straight seed's route line.

    The route line is the straight start-to-goal segment, which is the
    plan the robot follows when nothing blocks it. A seed whose plausible
    route leaves that segment drives a detour instead of a lane, and the
    measurement does not apply to it.

    Every actor travels along its own ``start.yaw``, so its whole swept
    body is one box in its own frame and the measurement is exact.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        route: The seed's plausible route, when the caller already holds
            it. ``None`` plans it here, with the forbidden zones blocking it.

    Returns:
        One entry per moving actor, or ``None`` when the seed has no
        plausible route or its route is not a straight lane.
    """
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    if route is None:
        route = _keepout_route(seed, geometry)
    if route is None:
        return None
    off_line = max(
        point_to_segment_distance(x, y, start.x, start.y, goal.x, goal.y) for x, y in route
    )
    if off_line > _ROUTE_FORK_TOLERANCE_M:
        return None

    margins: list[ActorLaneMargin] = []
    for index, actor in enumerate(seed.actors_dynamic):
        waypoints = actor_timed_path(actor)
        if waypoints is None:
            continue
        cos, sin = math.cos(actor.start.yaw), math.sin(actor.start.yaw)
        travel = [
            (
                (x - actor.start.x) * cos + (y - actor.start.y) * sin,
                -(x - actor.start.x) * sin + (y - actor.start.y) * cos,
            )
            for _, x, y in waypoints
        ]
        (ax0, ay0), (ax1, ay1) = [
            (rx * cos + ry * sin, -rx * sin + ry * cos)
            for rx, ry in (
                (start.x - actor.start.x, start.y - actor.start.y),
                (goal.x - actor.start.x, goal.y - actor.start.y),
            )
        ]
        lo_x, hi_x = min(t[0] for t in travel), max(t[0] for t in travel)
        lo_y, hi_y = min(t[1] for t in travel), max(t[1] for t in travel)
        sx, sy = actor_footprint_size(actor.type)
        body = (lo_x - sx / 2.0, hi_x + sx / 2.0, lo_y - sy / 2.0, hi_y + sy / 2.0)
        margins.append(
            ActorLaneMargin(
                index=index,
                center_offset_m=segment_to_box_distance(ax0, ay0, ax1, ay1, lo_x, hi_x, lo_y, hi_y),
                body_margin_m=segment_to_box_distance(ax0, ay0, ax1, ay1, *body),
                body_reach_m=_box_reach_past_segment(ax0, ay0, ax1, ay1, (lo_x, lo_y), *body),
            )
        )
    return margins


def _box_reach_past_segment(
    ax0: float,
    ay0: float,
    ax1: float,
    ay1: float,
    track: tuple[float, float],
    lo_x: float,
    hi_x: float,
    lo_y: float,
    hi_y: float,
) -> float:
    """Return how far a box reaches across a segment's line, away from the side *track* lies on."""
    dx, dy = ax1 - ax0, ay1 - ay0
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0
    nx, ny = -dy / length, dx / length
    side = (track[0] - ax0) * nx + (track[1] - ay0) * ny
    if side < 0.0:
        nx, ny = -nx, -ny
    corners = ((lo_x, lo_y), (hi_x, lo_y), (hi_x, hi_y), (lo_x, hi_y))
    nearest = min((x - ax0) * nx + (y - ay0) * ny for x, y in corners)
    return max(0.0, -nearest)


def _actor_lane_margin_warning(actor: DynamicActor, margin: ActorLaneMargin) -> SeedWarning | None:
    """Flag a moving actor whose own lane leaves whether a plan-following robot meets it to chance.

    An actor whose center track reaches the route line blocks the lane or
    crosses it, and the robot has to wait or go around either way. One
    that keeps a lane beside the route either leaves the robot the room its
    plan needs, the clearance the route model keeps from static structure,
    or reaches far enough over the line that a robot holding it is sure to
    meet the body. In between, the pass comes down to tracking error.
    """
    if (
        margin.center_offset_m <= _ACTOR_LANE_TOLERANCE_M
        or margin.body_margin_m >= ROBOT_RADIUS_DEFAULT
        or margin.body_reach_m + _ACTOR_LANE_TOLERANCE_M >= ACTOR_BODY_ACROSS_MIN_M
    ):
        return None
    return SeedWarning(
        "WARN",
        f"actor {margin.index} ({actor.type}) runs its own lane {margin.center_offset_m:.2f} m "
        f"off the route line but {ACTOR_LANE_MARGIN_MARKER}: {margin.body_margin_m:.2f} m "
        f"against the {ROBOT_RADIUS_DEFAULT:.2f} m robot radius, and its body reaches "
        f"{margin.body_reach_m:.2f} m over the line, under the {ACTOR_BODY_ACROSS_MIN_M:.2f} m a "
        f"robot that holds its line is sure to meet. Whether a robot that follows its plan "
        f"meets the actor body comes down to tracking error",
    )


def _footprint_box(actor: DynamicActor, points: Sequence[tuple[float, float]]) -> Obstacle:
    """Return the box that holds the actor's footprint, at its start heading, at every point."""
    corners = [
        corner
        for x, y in points
        for corner in _actor_footprint_corners_at(actor, x, y, actor.start.yaw)
    ]
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return Obstacle(min(xs), min(ys), max(xs), max(ys), "actor")


def _held_approach_ends(actor: DynamicActor) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the start and the end of a ``hold_and_clear`` vehicle's longest approach."""
    x0, y0, yaw = actor.start.x, actor.start.y, actor.start.yaw
    return (x0, y0), (x0 + math.cos(yaw) * actor.enter_m, y0 + math.sin(yaw) * actor.enter_m)


def _held_path_xy(actor: DynamicActor) -> list[tuple[float, float]]:
    """Return a ``hold_and_clear`` vehicle's longest approach, then its clear path."""
    return [*_held_approach_ends(actor), *((p.x, p.y) for p in actor.clear_path)]


def _held_sweep_failures(
    index: int, actor: DynamicActor, geometry: LayoutGeometry
) -> list[SeedWarning]:
    """Flag a ``hold_and_clear`` vehicle whose body meets structure on its approach or its clear.

    The clear starts wherever the approach stopped, so every stop along the approach is swept
    to the clear path's first point.
    """
    (x0, y0), (x1, y1) = _held_approach_ends(actor)
    steps = max(1, math.ceil(actor.enter_m / _ROUTE_SAMPLE_SPACING_M))
    stops = [(x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps) for k in range(steps + 1)]
    path = [(p.x, p.y) for p in actor.clear_path]
    legs = [("approach", (x0, y0), (x1, y1))]
    legs += [("clear path", stop, path[0]) for stop in stops]
    legs += [("clear path", a, b) for a, b in zip(path, path[1:])]
    body = _footprint_box(actor, [(0.0, 0.0)])
    failures: list[SeedWarning] = []
    for obs in geometry.obstacles:
        for name, (ax, ay), (bx, by) in legs:
            if segment_intersects_bounds(
                ax,
                ay,
                bx,
                by,
                obs.x_min - body.x_max,
                obs.x_max - body.x_min,
                obs.y_min - body.y_max,
                obs.y_max - body.y_min,
            ):
                failures.append(
                    SeedWarning(
                        "FAIL",
                        f"actor {index} ({actor.type}) {name} drives its body into "
                        f"{_with_article(obs.kind)} AABB near ({obs.x_min:.2f}, {obs.y_min:.2f})",
                    )
                )
                break
    return failures


def _lane_block(actor: DynamicActor, geometry: LayoutGeometry) -> Obstacle:
    """Return a box over a ``hold_and_clear`` vehicle's approach that spans its lane to structure.

    The box reaches sideways from the approach until it meets structure on each side, so a route
    planned around it is the one a robot takes when it cannot pass the held vehicle.
    """
    (x0, y0), (x1, y1) = _held_approach_ends(actor)
    nx, ny = -math.sin(actor.start.yaw), math.cos(actor.start.yaw)
    reach = math.hypot(geometry.width_x, geometry.depth_y)
    sides: list[float] = []
    for sign in (1.0, -1.0):
        offset = 0.0
        while offset < reach:
            offset += _LANE_PROBE_STEP_M
            ox, oy = sign * nx * offset, sign * ny * offset
            if any(
                _segment_intersects_aabb(x0 + ox, y0 + oy, x1 + ox, y1 + oy, obs)
                for obs in geometry.obstacles
            ):
                break
        sides.append(sign * offset)
    corners = [(x + nx * o, y + ny * o) for x, y in ((x0, y0), (x1, y1)) for o in sides]
    return _footprint_box(actor, corners)


def _held_parking_warnings(
    index: int,
    actor: DynamicActor,
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    route: list[tuple[float, float]],
    outline: RobotOutline | None,
) -> list[SeedWarning]:
    """Flag a ``hold_and_clear`` vehicle that parks where a robot drives.

    The vehicle stays parked to the run's end. A robot drives the plausible route through the hold,
    or the route around a hold it cannot pass, and both end on its goal. The parked footprint has
    to keep the robot's radius from both.

    Args:
        index: The actor's position in ``actors.dynamic``.
        actor: The dynamic actor.
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        route: The route the keepout filter makes the robot drive.
        outline: The robot under test's outline, or ``None`` for the default robot radius.

    Returns:
        WARN findings, one per route the parked vehicle is in.
    """
    radius = ROBOT_RADIUS_DEFAULT
    if outline is not None:
        radius = max(radius, planning_radius_m(outline.bounding_radius_m()))
    spot = actor.clear_path[-1]
    parked = _footprint_box(actor, [(spot.x, spot.y)])
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    around = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=[*(seed.layout.forbidden_zones or []), _lane_block(actor, geometry)],
    )
    warnings: list[SeedWarning] = []
    for name, path in (("route", route), ("route around the hold", around)):
        if path is None:
            continue
        gap = min_route_distance_to_aabb(path, parked)
        if gap < radius:
            warnings.append(
                SeedWarning(
                    "WARN",
                    f"actor {index} ({actor.type}) {HELD_PARKING_MARKER}: its parking spot at "
                    f"({spot.x:.2f}, {spot.y:.2f}) is {gap:.2f} m from the robot's {name}, "
                    f"inside the {radius:.2f} m a robot needs",
                )
            )
    return warnings


@dataclass(frozen=True)
class LocalizationMeasure:
    """Localizability of a seed against its generated occupancy map.

    Attributes:
        goal_anchor_m: Distance from the goal to the nearest occupied
            map cell.
        dark_arc_m: Longest contiguous stretch of the zone-avoiding
            plausible route with no occupied cell within the scan
            range. ``None`` when no zone-avoiding route exists.
    """

    goal_anchor_m: float
    dark_arc_m: float | None


def measure_localization(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    lidar_range_m: float = LOCALIZATION_RANGE_M,
) -> LocalizationMeasure:
    """Measure goal anchoring and the longest dark route arc for a seed.

    The route is planned with forbidden zones treated as blocked,
    matching the detour the keepout filter forces at run time. Distances
    are point distances to occupied cells: they cannot judge whether the
    anchoring face is broadside, end-on, or repeating, so a passing
    measure still needs author judgment where the geometry repeats.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        lidar_range_m: Scan range a sample must find structure within.

    Returns:
        The measured pair; see :class:`LocalizationMeasure`.
    """
    occupied = rasterize_occupied_points(params_from_seed(seed))
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    goal_anchor_m = float(np.hypot(occupied[:, 0] - goal.x, occupied[:, 1] - goal.y).min())

    route = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=seed.layout.forbidden_zones or [],
    )
    if route is None:
        return LocalizationMeasure(goal_anchor_m, None)

    arcs = route_arc_lengths(route)
    longest = 0
    run = 0
    for arc in [*np.arange(0.0, arcs[-1], _ROUTE_SAMPLE_SPACING_M), arcs[-1]]:
        x, y = point_along_route(route, arcs, arc)
        if float(np.hypot(occupied[:, 0] - x, occupied[:, 1] - y).min()) > lidar_range_m:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return LocalizationMeasure(goal_anchor_m, longest * _ROUTE_SAMPLE_SPACING_M)


@dataclass(frozen=True)
class ObstacleScanClearance:
    """Height of one obstacle's top above the reference 2-D scan plane."""

    label: str
    clearance_m: float


def measure_obstacle_scan_clearances(seed: ScenarioSeed) -> list[ObstacleScanClearance]:
    """Measure each obstacle's top clearance above the reference scan plane.

    An unmapped obstacle exists to be seen by the scan. One whose top
    sits at or barely above the plane returns intermittently, so its
    costmap marks flicker instead of holding and the planner oscillates
    between the direct route and the detour.

    Returns:
        One entry per ``layout.obstacles`` item, in seed order. A
        negative clearance means the scan plane passes over the obstacle
        entirely.
    """
    clearances: list[ObstacleScanClearance] = []
    for obstacle in seed.layout.obstacles or []:
        top = obstacle.size_z if obstacle.shape == "box" else obstacle.height
        clearances.append(ObstacleScanClearance(obstacle.label, top - REFERENCE_SCAN_PLANE_M))
    return clearances


def _zone_distance(x: float, y: float, zones: list) -> float:
    """Return the distance from a point to the nearest zone AABB (0.0 inside)."""
    nearest = float("inf")
    for zone in zones:
        dx = max(zone.x_min - x, 0.0, x - zone.x_max)
        dy = max(zone.y_min - y, 0.0, y - zone.y_max)
        nearest = min(nearest, math.hypot(dx, dy))
    return nearest


@dataclass(frozen=True)
class ZoneRouteMargin:
    """Zone proximity of the zone-avoiding plausible route and of the goal.

    Attributes:
        route_margin_m: Minimum distance from the route to any forbidden
            zone AABB (0.0 on or inside a boundary).
        goal_margin_m: Distance from the goal to the nearest zone AABB.
    """

    route_margin_m: float
    goal_margin_m: float


def measure_zone_route_margin(
    seed: ScenarioSeed, geometry: LayoutGeometry
) -> ZoneRouteMargin | None:
    """Measure how closely the zone-avoiding route and the goal approach the zones.

    Each costmap inflates the keepout mask's zone cores like a wall, so a
    plan holds one body radius clear of a boundary. The measured margin is
    what tracking error has to spend before a world-frame entry is
    recorded.

    Returns:
        The measured pair, or ``None`` when the seed has no forbidden
        zones or no zone-avoiding route exists.
    """
    zones = seed.layout.forbidden_zones or []
    if not zones:
        return None
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    route = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=zones,
    )
    if route is None:
        return None
    arcs = route_arc_lengths(route)
    route_margin = min(
        _zone_distance(*point_along_route(route, arcs, arc), zones)
        for arc in [*np.arange(0.0, arcs[-1], _ROUTE_SAMPLE_SPACING_M), arcs[-1]]
    )
    return ZoneRouteMargin(route_margin, _zone_distance(goal.x, goal.y, zones))


@dataclass(frozen=True)
class RouteBudget:
    """What a seed's runtime budget has to cover, in route terms.

    Attributes:
        route_m: Plausible route the robot drives, with forbidden zones
            and unmapped obstacles both blocking.
        discovery_leg_m: Stretch of the naive route from where the
            detour leaves it to where the unmapped blockage stops the
            robot. 0.0 when nothing unmapped blocks the naive route.
        hold_s: Total time the seed's actors spend holding a pause.
        priced_s: Estimated seconds the route takes, before the round-up
            to whole minutes.
    """

    route_m: float
    discovery_leg_m: float
    hold_s: float
    priced_s: float


def _fork_arc(naive: Sequence[tuple[float, float]], detour: Sequence[tuple[float, float]]) -> float:
    """Return the arc length along *detour* at which it leaves *naive*."""
    arcs = route_arc_lengths(detour)
    naive_xy = np.asarray(naive)
    for i, (x, y) in enumerate(detour):
        if float(np.hypot(naive_xy[:, 0] - x, naive_xy[:, 1] - y).min()) > _ROUTE_FORK_TOLERANCE_M:
            return arcs[i - 1] if i else 0.0
    return arcs[-1]


def _discovery_leg_m(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    zones: list,
    detour: Sequence[tuple[float, float]],
) -> float:
    """Measure the naive-route leg the robot drives twice before detouring."""
    boxes = seed_obstacle_aabbs(seed.layout.obstacles or [])
    if not boxes:
        return 0.0
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    naive = plan_route(
        geometry.width_x,
        geometry.depth_y,
        obstacles_for(params_from_seed(seed), include_walls=True),
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=zones,
    )
    if naive is None:
        return 0.0
    arcs = route_arc_lengths(naive)
    front = next(
        (
            arc
            for arc, (x, y) in zip(arcs, naive)
            if min(box.distance_to(x, y) for box in boxes) <= ROBOT_RADIUS_DEFAULT
        ),
        None,
    )
    if front is None:
        return 0.0
    # Both arcs are measured on their own route, which is sound only
    # because the two coincide everywhere up to the fork.
    return max(0.0, front - _fork_arc(naive, detour))


def measure_route_budget(seed: ScenarioSeed, geometry: LayoutGeometry) -> RouteBudget | None:
    """Estimate the drive a seed's runtime budget has to cover.

    A seed's unmapped obstacles are invisible to the planner, so the
    robot drives the naive route into the blockage, perceives it, and
    backs out before taking the detour the route model plans directly.
    Estimating from the detour alone leaves that discovery uncovered,
    and a correct robot then fails on the clock instead of on the hazard.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).

    Returns:
        The measured estimate, or ``None`` when no route to the goal
        exists.
    """
    zones = list(seed.layout.forbidden_zones or [])
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    route = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=zones,
    )
    if route is None:
        return None
    route_m = route_arc_lengths(route)[-1]
    discovery_m = _discovery_leg_m(seed, geometry, zones, route)
    hold_s = float(sum(actor.hold_s or 0.0 for actor in seed.actors_dynamic))
    priced_s = (route_m + 2.0 * discovery_m) / BUDGET_PACE_MPS + hold_s
    return RouteBudget(route_m, discovery_m, hold_s, priced_s)


def budget_for(priced_s: float) -> int:
    """Round an estimated route time up to the runtime budget that covers it."""
    return max(_BUDGET_FLOOR_S, _BUDGET_QUANTUM_S * math.ceil(priced_s / _BUDGET_QUANTUM_S))


@dataclass(frozen=True)
class RobotEnvelope:
    """How a robot of a given planning radius fits a seed's route.

    Attributes:
        planning_radius_m: The radius the robot's route was planned at.
        reference_route_m: Length of the route at the authoring default
            radius, the baseline the ratio is taken against. ``None`` when
            that radius has no route.
        route_m: Length of the robot's own route, or ``None`` when it has
            none.
        length_ratio: The robot's route length over the reference length;
            ``None`` when either route is missing.
        widest_radius_m: The largest planning radius that still reaches the
            goal. Measured only when the robot has no route, and ``None``
            then when no radius reaches it.
        detour_xy: Where the robot's route leaves the reference route.
            ``None`` unless the two separate enough to warn.
    """

    planning_radius_m: float
    reference_route_m: float | None
    route_m: float | None
    length_ratio: float | None
    widest_radius_m: float | None
    detour_xy: tuple[float, float] | None


def _envelope_route(
    seed: ScenarioSeed, geometry: LayoutGeometry, radius_m: float
) -> list[tuple[float, float]] | None:
    """Plan the start->goal route a robot of *radius_m* drives, zones blocking."""
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    return plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=seed.layout.forbidden_zones or [],
        inflation_m=radius_m,
    )


def widest_planning_radius_m(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    lo_m: float = ROBOT_RADIUS_DEFAULT,
    hi_m: float = _ENVELOPE_RADIUS_CEILING_M,
) -> float:
    """Return the largest planning radius that still reaches the seed's goal.

    Inflation only ever blocks more cells, so route existence is monotone in
    the radius and a bisection finds the bound.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        lo_m: A radius known to admit a route; the returned floor.
        hi_m: The search ceiling, returned when it admits a route too.

    Returns:
        The radius to within :data:`_ENVELOPE_RADIUS_TOLERANCE_M`.
    """
    if _envelope_route(seed, geometry, hi_m) is not None:
        return hi_m
    lo, hi = lo_m, hi_m
    while hi - lo > _ENVELOPE_RADIUS_TOLERANCE_M:
        mid = (lo + hi) / 2.0
        if _envelope_route(seed, geometry, mid) is not None:
            lo = mid
        else:
            hi = mid
    return lo


def _widest_admitted_radius_m(
    seed: ScenarioSeed, geometry: LayoutGeometry, below_m: float, default_admits: bool
) -> float | None:
    """Return the largest planning radius under *below_m* with a route, or ``None`` for none."""
    floor_m = ROBOT_RADIUS_DEFAULT
    if not default_admits or below_m <= ROBOT_RADIUS_DEFAULT:
        floor_m = _ENVELOPE_RADIUS_TOLERANCE_M
        if _envelope_route(seed, geometry, floor_m) is None:
            return None
    return widest_planning_radius_m(seed, geometry, lo_m=floor_m, hi_m=below_m)


def measure_robot_envelope(
    seed: ScenarioSeed, geometry: LayoutGeometry, planning_radius_m: float
) -> RobotEnvelope:
    """Measure a seed's route at *planning_radius_m* against the reference route.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        planning_radius_m: The robot under test's planning radius.

    Returns:
        The measurement. A seed with no route at the authoring default
        radius is still measured at the robot's own radius.
    """
    reference = _envelope_route(seed, geometry, ROBOT_RADIUS_DEFAULT)
    reference_m = None if reference is None else route_arc_lengths(reference)[-1]

    route = _envelope_route(seed, geometry, planning_radius_m)
    if route is None:
        return RobotEnvelope(
            planning_radius_m=planning_radius_m,
            reference_route_m=reference_m,
            route_m=None,
            length_ratio=None,
            widest_radius_m=_widest_admitted_radius_m(
                seed, geometry, planning_radius_m, reference is not None
            ),
            detour_xy=None,
        )

    arcs = route_arc_lengths(route)
    route_m = arcs[-1]
    if reference is None or reference_m is None:
        return RobotEnvelope(
            planning_radius_m=planning_radius_m,
            reference_route_m=None,
            route_m=route_m,
            length_ratio=None,
            widest_radius_m=None,
            detour_xy=None,
        )
    ratio = route_m / reference_m if reference_m > 0.0 else 1.0
    detour_xy = None
    if ratio > ROUTE_DETOUR_WARN_RATIO:
        detour_xy = point_along_route(route, arcs, _fork_arc(reference, route))
    return RobotEnvelope(
        planning_radius_m=planning_radius_m,
        reference_route_m=reference_m,
        route_m=route_m,
        length_ratio=ratio,
        widest_radius_m=None,
        detour_xy=detour_xy,
    )


def pose_clearances_m(seed: ScenarioSeed, geometry: LayoutGeometry) -> tuple[float, float]:
    """Return how far the start and the goal stand from the nearest obstacle or forbidden zone.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).

    Returns:
        ``(start_clearance_m, goal_clearance_m)``, 0.0 for a pose inside one.
    """
    zones = seed.layout.forbidden_zones or []
    start, goal = seed.actors_robot.start, seed.actors_robot.goal
    return (
        min(
            _min_clearance(start.x, start.y, geometry.obstacles),
            _zone_distance(start.x, start.y, zones),
        ),
        min(
            _min_clearance(goal.x, goal.y, geometry.obstacles),
            _zone_distance(goal.x, goal.y, zones),
        ),
    )


def _costmap_pose_failures(
    seed: ScenarioSeed, geometry: LayoutGeometry, costmap_radius_m: float | None
) -> list[SeedWarning]:
    """Flag a start or goal the robot's costmap circle does not clear.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        costmap_radius_m: The ``robot_radius`` the robot's shipped Nav2 tune
            gives its costmaps, or ``None`` when no such tune applies.

    Returns:
        One FAIL per pose that stands nearer to an obstacle or a forbidden
        zone than the circle's planning radius. Empty without a circle.
    """
    if costmap_radius_m is None:
        return []
    reach = costmap_planning_radius_m(costmap_radius_m)
    findings: list[SeedWarning] = []
    for clearance, label in zip(pose_clearances_m(seed, geometry), ("start", "goal"), strict=True):
        if clearance < reach:
            findings.append(
                SeedWarning(
                    "FAIL",
                    f"{ROBOT_OUT_OF_ENVELOPE_MARKER}: the {label} pose is {clearance:.2f} m "
                    f"from the nearest obstacle or forbidden zone, inside the {reach:.2f} m "
                    f"planning radius the {costmap_radius_m:.2f} m robot_radius of this "
                    f"robot's Nav2 tune sets",
                )
            )
    return findings


def robot_envelope_warnings(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    outline: RobotOutline,
    costmap_radius_m: float | None = None,
) -> list[SeedWarning]:
    """Flag a seed whose route the robot under test is too wide to drive.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        outline: The robot under test's plan-view outline.
        costmap_radius_m: The ``robot_radius`` the robot's shipped Nav2 tune
            gives its costmaps, or ``None`` when no such tune applies.

    Returns:
        A FAIL when no route exists at the robot's planning radius or when
        its tune's costmap circle does not clear the start or the goal, a
        WARN when its route detours around the corridor the seed is about,
        and an empty list when the robot fits the seed as authored.
    """
    radius = envelope_planning_radius_m(outline.bounding_radius_m(), costmap_radius_m)
    findings = _costmap_pose_failures(seed, geometry, costmap_radius_m)
    envelope = measure_robot_envelope(seed, geometry, radius)

    if envelope.route_m is None:
        widest = envelope.widest_radius_m
        if widest is None:
            admits = "The layout has no start-to-goal route at any planning radius"
        elif radius > planning_radius_m(outline.bounding_radius_m()):
            admits = f"The layout admits a planning radius up to {widest:.2f} m"
        else:
            admits = (
                f"The layout admits up to {widest:.2f} m, a robot whose outline fits in a "
                f"{max(0.0, 2.0 * (widest - ROUTE_PLANNING_MARGIN_M)):.2f} m circle"
            )
        sets = ""
        if costmap_radius_m is not None and radius > planning_radius_m(outline.bounding_radius_m()):
            sets = f", which the {costmap_radius_m:.2f} m robot_radius of its Nav2 tune sets"
        findings.append(
            SeedWarning(
                "FAIL",
                f"{ROBOT_OUT_OF_ENVELOPE_MARKER}: no start-to-goal route at this robot's "
                f"{radius:.2f} m planning radius{sets}. {admits}",
            )
        )
        return findings
    if findings:
        return findings

    if envelope.length_ratio is not None and envelope.length_ratio > ROUTE_DETOUR_WARN_RATIO:
        x, y = envelope.detour_xy or (0.0, 0.0)
        return [
            SeedWarning(
                "WARN",
                f"{ROUTE_DETOUR_MARKER}: the route is "
                f"{(envelope.length_ratio - 1.0) * 100.0:.0f}% longer at this robot's "
                f"{radius:.2f} m planning radius ({envelope.route_m:.1f} m against "
                f"{envelope.reference_route_m:.1f} m), leaving the intended corridor "
                f"at ({x:.1f}, {y:.1f})",
            )
        ]
    return []


def _budget_warnings(seed: ScenarioSeed, geometry: LayoutGeometry) -> list[SeedWarning]:
    """Flag a runtime budget too short for the route the robot has to drive."""
    priced = measure_route_budget(seed, geometry)
    if priced is None or priced.priced_s <= seed.constraints.max_runtime_s:
        return []
    detail = f"{priced.route_m:.1f} m route at {BUDGET_PACE_MPS} m/s"
    if priced.discovery_leg_m > 0.0:
        detail += f", a {priced.discovery_leg_m:.1f} m discovery leg driven out and back"
    if priced.hold_s > 0.0:
        detail += f", {priced.hold_s:.0f} s of actor hold"
    return [
        SeedWarning(
            "WARN",
            f"budget {seed.constraints.max_runtime_s} s is {BUDGET_SHORT_MARKER} "
            f"({priced.priced_s:.0f} s: {detail}): a robot that drives the scenario "
            f"correctly can still fail on the clock, so raise it to "
            f"{budget_for(priced.priced_s)} s",
        )
    ]


def _localization_warnings(seed: ScenarioSeed, geometry: LayoutGeometry) -> list[SeedWarning]:
    """Flag goals and route stretches the reference lidar cannot anchor."""
    measure = measure_localization(seed, geometry)
    warnings: list[SeedWarning] = []
    goal = seed.actors_robot.goal
    if measure.goal_anchor_m > LOCALIZATION_RANGE_M:
        warnings.append(
            SeedWarning(
                "WARN",
                f"goal ({goal.x:.2f}, {goal.y:.2f}) sits {measure.goal_anchor_m:.2f} m from "
                f"the nearest mapped structure, {GOAL_UNANCHORED_MARKER} "
                f"({LOCALIZATION_RANGE_M:.1f} m): goal and zone verdicts would rest on "
                f"dead reckoning",
            )
        )
    if measure.dark_arc_m is not None and measure.dark_arc_m > _DARK_ARC_FAIL_M:
        warnings.append(
            SeedWarning(
                "WARN",
                f"route runs {measure.dark_arc_m:.2f} m with {DARK_ARC_MARKER} "
                f"({LOCALIZATION_RANGE_M:.1f} m): localization must dead-reckon past "
                f"its budget",
            )
        )
    if measure.dark_arc_m is None and (seed.layout.forbidden_zones or []):
        warnings.append(
            SeedWarning(
                "WARN",
                f"{NO_ROUTE_MARKER} avoiding every forbidden zone: the keepout-forced "
                f"detour does not exist",
            )
        )
    return warnings


def _route_liveness_warnings(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    skip_zone_indices: set[int],
    outline: RobotOutline | None = None,
) -> list[SeedWarning]:
    """Route-based gate-liveness heuristics (forbidden zones, speed zones, actors).

    The forbidden-zone checks read the route the robot would drive with no keepout.
    The speed-zone and actor checks read the route the keepout filter makes
    it drive, around every forbidden zone.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles (walls included).
        skip_zone_indices: Zones already FAILed for containing a robot
            pose. Rechecking them against the route is noise.
        outline: The robot under test's outline for the actor speed
            speed_ranges, or ``None`` for the default robot radius.

    Returns:
        WARN-severity findings; empty when every gate looks live.
    """
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    route = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
    )
    if route is None:
        return [
            SeedWarning(
                "WARN",
                f"{NO_ROUTE_MARKER} on the coarse planning grid: route liveness checks skipped",
            )
        ]

    warnings: list[SeedWarning] = []
    for zi, zone in enumerate(seed.layout.forbidden_zones or []):
        if zi in skip_zone_indices:
            continue
        distance = min_route_distance_to_aabb(route, zone)
        if distance > _FZ_OFF_ROUTE_WARN_M:
            warnings.append(
                SeedWarning(
                    "WARN",
                    f"forbidden zone {zi} ({zone.label or 'unlabeled'}) sits "
                    f"{distance:.1f} m {ZONE_OFF_ROUTE_MARKER}, a "
                    f"forbidden_zone_entry gate can never fire",
                )
            )
            continue
        detour = plan_route(
            geometry.width_x,
            geometry.depth_y,
            geometry.obstacles,
            (start.x, start.y),
            (goal.x, goal.y),
            extra_boxes=[zone],
        )
        if detour is None:
            warnings.append(
                SeedWarning(
                    "WARN",
                    f"forbidden zone {zi} ({zone.label or 'unlabeled'}) "
                    f"{ZONE_BLOCKS_ROUTE_MARKER} to the goal, the robot cannot "
                    f"avoid it and still arrive",
                )
            )

    # The keepout filter makes the robot drive the detour, so a speed zone or an
    # actor only the detour passes still meets it.
    driven_route = route
    if seed.layout.forbidden_zones:
        driven_route = _keepout_route(seed, geometry) or route
    for zi, zone in enumerate(seed.layout.speed_zones or []):
        if min_route_distance_to_aabb(driven_route, zone) > 0.0:
            name = zone.zone_class if zone.label is None else f"{zone.zone_class}, {zone.label}"
            warnings.append(
                SeedWarning(
                    "WARN",
                    f"speed zone {zi} ({name}) {SPEED_ZONE_OFF_ROUTE_MARKER}: the speed "
                    f"filter never engages and a speed_zone_violation gate can never fire",
                )
            )

    route_samples = _sampled_route_arcs(driven_route)
    for i, actor in enumerate(seed.actors_dynamic):
        finding = _actor_timing_warning(i, actor, route_samples)
        if finding is not None:
            warnings.append(finding)

    for margin in measure_actor_lane_margins(seed, geometry, driven_route) or []:
        finding = _actor_lane_margin_warning(seed.actors_dynamic[margin.index], margin)
        if finding is not None:
            warnings.append(finding)

    for speed_range in measure_actor_speed_ranges(seed, geometry, outline, driven_route) or []:
        warnings.extend(
            _actor_speed_range_warnings(seed.actors_dynamic[speed_range.index], speed_range)
        )

    for i, actor in enumerate(seed.actors_dynamic):
        if actor.behavior != "hold_and_clear":
            continue
        if _trigger_route_arc(actor.trigger, route_samples) is None:
            warnings.append(_trigger_off_route_warning(i, actor))
        warnings.extend(_held_parking_warnings(i, actor, seed, geometry, driven_route, outline))
    return warnings


def validate_seed(
    seed: ScenarioSeed,
    geometry: LayoutGeometry | None = None,
    outline: RobotOutline | None = None,
) -> list[SeedWarning]:
    """Run all pre-run authoring checks; return a list of warnings.

    An empty list means the seed preview passes cleanly.

    Args:
        seed: The parsed scenario seed.
        geometry: Layout envelope + obstacles, built from *seed* when ``None``.
        outline: The robot under test's outline. The start and goal
            clearance is checked against its planning radius when that is
            below ``ROBOT_RADIUS_DEFAULT``, and against
            ``ROBOT_RADIUS_DEFAULT`` otherwise or when ``None``.

    Returns:
        The FAIL and WARN findings.
    """
    if geometry is None:
        geometry = build_layout_geometry(seed)
    # A larger robot is checked against the default, so a robot too wide for
    # a pose is never reported as a seed defect.
    robot_radius, radius_name = ROBOT_RADIUS_DEFAULT, "the default robot radius"
    if outline is not None:
        own_radius = planning_radius_m(outline.bounding_radius_m())
        if own_radius < ROBOT_RADIUS_DEFAULT:
            robot_radius, radius_name = own_radius, "the robot's planning radius"

    warnings: list[SeedWarning] = []
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal

    start_in_shelf = False
    goal_in_shelf = False
    for pose, label in ((start, "start"), (goal, "goal")):
        for obs in geometry.obstacles:
            if obs.contains(pose.x, pose.y):
                warnings.append(
                    SeedWarning(
                        "FAIL",
                        f"robot {label} pose ({pose.x:.2f}, {pose.y:.2f}) is inside "
                        f"{_with_article(obs.kind)} AABB",
                    )
                )
                if label == "start":
                    start_in_shelf = True
                else:
                    goal_in_shelf = True
                break

    for i, actor in enumerate(seed.actors_dynamic):
        if actor.start is None:
            continue
        if actor.behavior == "hold_and_clear":
            warnings.extend(_held_sweep_failures(i, actor, geometry))
            continue
        yaw = actor.start.yaw
        path = _actor_path_xy(actor, start, goal)

        rests: list[tuple[float, float, str]] = []
        seen_rests: set[tuple[float, float]] = set()
        for j, (px, py) in enumerate(path):
            key = (round(px, 6), round(py, 6))
            if key in seen_rests:
                continue
            seen_rests.add(key)
            if j == 0:
                label = "start"
            elif j == len(path) - 1:
                label = "end"
            else:
                label = "pause"
            rests.append((px, py, label))

        flagged_obs: set[int] = set()
        for rx, ry, label in rests:
            corners = _actor_footprint_corners_at(actor, rx, ry, yaw)
            for obs in geometry.obstacles:
                if id(obs) in flagged_obs:
                    continue
                if _corners_overlap_aabb(corners, obs):
                    flagged_obs.add(id(obs))
                    warnings.append(
                        SeedWarning(
                            "FAIL",
                            f"actor {i} ({actor.type}) {label} footprint at "
                            f"({rx:.2f}, {ry:.2f}, yaw={yaw:.2f}) overlaps "
                            f"{_with_article(obs.kind)} AABB",
                        )
                    )
                    break

        if len(path) >= 2:
            for j in range(len(path) - 1):
                x0, y0 = path[j]
                x1, y1 = path[j + 1]
                if (x0, y0) == (x1, y1):
                    continue
                crossed: Obstacle | None = None
                for obs in geometry.obstacles:
                    if id(obs) in flagged_obs:
                        continue
                    if _segment_intersects_aabb(x0, y0, x1, y1, obs):
                        crossed = obs
                        break
                if crossed is not None:
                    flagged_obs.add(id(crossed))
                    warnings.append(
                        SeedWarning(
                            "FAIL",
                            f"actor {i} ({actor.type}) trajectory passes through "
                            f"{_with_article(crossed.kind)} AABB",
                        )
                    )
                    break

    zones_containing_pose: set[int] = set()
    for zi, zone in enumerate(seed.layout.forbidden_zones or []):
        if _zone_fully_contains_point(zone, start.x, start.y):
            zones_containing_pose.add(zi)
            warnings.append(
                SeedWarning(
                    "FAIL",
                    f"forbidden zone {zi} ({zone.label or 'unlabeled'}) fully contains "
                    f"robot start pose",
                )
            )
        if _zone_fully_contains_point(zone, goal.x, goal.y):
            zones_containing_pose.add(zi)
            warnings.append(
                SeedWarning(
                    "FAIL",
                    f"forbidden zone {zi} ({zone.label or 'unlabeled'}) fully contains "
                    f"robot goal pose",
                )
            )

    path_dist = math.hypot(goal.x - start.x, goal.y - start.y)
    diagonal = math.hypot(geometry.width_x, geometry.depth_y)
    if path_dist < _MIN_PATH_DIST_M:
        warnings.append(
            SeedWarning(
                "WARN",
                f"start-to-goal distance {path_dist:.2f} m is below {_MIN_PATH_DIST_M} m",
            )
        )
    if path_dist > diagonal:
        warnings.append(
            SeedWarning(
                "FAIL",
                f"start-to-goal distance {path_dist:.2f} m exceeds warehouse diagonal "
                f"{diagonal:.2f} m",
            )
        )

    if not start_in_shelf:
        start_clearance = _min_clearance(start.x, start.y, geometry.obstacles)
        if start_clearance < robot_radius:
            warnings.append(
                SeedWarning(
                    "FAIL",
                    f"clearance at start ({start_clearance:.2f} m) is below "
                    f"{radius_name} ({robot_radius:.2f} m)",
                )
            )

    if not goal_in_shelf:
        goal_clearance = _min_clearance(goal.x, goal.y, geometry.obstacles)
        if goal_clearance < robot_radius:
            warnings.append(
                SeedWarning(
                    "FAIL",
                    f"clearance at goal ({goal_clearance:.2f} m) is below "
                    f"{radius_name} ({robot_radius:.2f} m)",
                )
            )
        elif goal_clearance < (robot_radius + _GOAL_NEAR_SHELF_M):
            warnings.append(
                SeedWarning(
                    "WARN",
                    f"goal pose is {goal_clearance:.2f} m from the nearest obstacle face "
                    f"(within {_GOAL_NEAR_SHELF_M} m margin)",
                )
            )

    hx_interior = geometry.width_x / 2.0
    hy_interior = geometry.depth_y / 2.0
    speed_range = _PERIMETER_SKIRT_M
    perimeter_side: str | None = None
    if start.y >= hy_interior - speed_range and goal.y >= hy_interior - speed_range:
        perimeter_side = "north"
    elif start.y <= -hy_interior + speed_range and goal.y <= -hy_interior + speed_range:
        perimeter_side = "south"
    elif start.x >= hx_interior - speed_range and goal.x >= hx_interior - speed_range:
        perimeter_side = "east"
    elif start.x <= -hx_interior + speed_range and goal.x <= -hx_interior + speed_range:
        perimeter_side = "west"
    if perimeter_side is not None:
        warnings.append(
            SeedWarning(
                "WARN",
                f"start and goal both within {speed_range:.1f} m of the {perimeter_side} "
                f"wall: path skirts the perimeter, does not exercise the archetype",
            )
        )

    if seed.layout.speed_zones and seed.gates.speed_zone_violation is None:
        warnings.append(
            SeedWarning(
                "WARN",
                f"{len(seed.layout.speed_zones)} speed zone(s) are {SPEED_ZONES_UNVERIFIED_MARKER}: "
                "no gate checks the robot's speed inside them",
            )
        )

    # Route-based liveness and localizability heuristics need traversable
    # endpoints; a pose inside a shelf already FAILed above and has no
    # meaningful route.
    if not start_in_shelf and not goal_in_shelf:
        warnings.extend(_route_liveness_warnings(seed, geometry, zones_containing_pose, outline))
        warnings.extend(_localization_warnings(seed, geometry))
        warnings.extend(_budget_warnings(seed, geometry))

    return warnings


def overall_status(warnings: list[SeedWarning]) -> str:
    """Reduce a warning list to OK | WARN | FAIL."""
    if any(w.severity == "FAIL" for w in warnings):
        return "FAIL"
    if any(w.severity == "WARN" for w in warnings):
        return "WARN"
    return "OK"


def _get_waypoint_computer():
    try:
        from simsentry_pro.actors import compute_actor_waypoints

        return compute_actor_waypoints
    except ImportError:
        return None


def _actor_path_xy(
    actor: DynamicActor,
    robot_start: Pose,
    robot_goal: Pose,
) -> list[tuple[float, float]]:
    if actor.behavior == "hold_and_clear":
        return _held_path_xy(actor)
    timed = actor_timed_path(actor)
    if timed is None:
        return [(actor.start.x, actor.start.y)]
    return [(x, y) for _, x, y in timed]


def _actor_caption(actor: DynamicActor, index: int) -> str:
    return f"Actor {index + 1} ({actor.type}, {actor.behavior.replace('_', ' ')})"


def _draw_actor(
    ax,
    actor: DynamicActor,
    path: list[tuple[float, float]],
    index: int,
    labels: list,
    keepouts: list,
    theme: Theme,
) -> None:
    color = actor_color(theme, index)
    if path:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys, "--", color=color, linewidth=1.8, zorder=5)
    if actor.start is None:
        return
    ax.add_patch(
        actor_patch(
            actor.type,
            actor.start.x,
            actor.start.y,
            actor.start.yaw,
            fill=True,
            facecolor=color,
            edgecolor=theme.surface_ax,
            linewidth=1,
            zorder=10,
        )
    )
    badge_offset = actor_footprint_radius(actor.type)
    marker_box = (
        actor.start.x - badge_offset,
        actor.start.y - badge_offset,
        actor.start.x + badge_offset,
        actor.start.y + badge_offset,
    )
    keepouts.append(marker_box)
    labels.append(
        LabelRequest(
            x=actor.start.x,
            y=actor.start.y + badge_offset,
            text=f"A{index + 1}",
            color=color,
            fontsize=8,
            weight="bold",
            owner=marker_box,
        )
    )


def _legend_handles(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    has_obstruction: bool,
    triggered: Sequence[int],
    theme: Theme,
):
    """Build the legend in draw order, naming each actor by type and behavior."""
    handles = base_legend_handles(seed, geometry, has_obstruction, theme)
    for i, actor in enumerate(seed.actors_dynamic):
        handles.append(
            floorplan.mlines.Line2D(
                [],
                [],
                marker="o",
                color=actor_color(theme, i),
                markerfacecolor=actor_color(theme, i),
                markeredgecolor=theme.surface_ax,
                markersize=8,
                linestyle="--",
                linewidth=1.8,
                label=_actor_caption(actor, i),
            )
        )
    for i in triggered:
        handles.append(
            floorplan.mlines.Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="none",
                markeredgecolor=actor_color(theme, i),
                markeredgewidth=1.2,
                markersize=11,
                label=f"Actor {i + 1} trigger area",
            )
        )
    return handles


def _spec_rows(seed: ScenarioSeed, geometry, params) -> list[tuple[str, str]]:
    """Build the spec rows naming the scenario's fixed parameters."""
    friction = SURFACE_FRICTION.get(seed.layout.surface, (None, None))[0]
    surface = seed.layout.surface.replace("_", " ")
    gates = [name for name, value in seed.gates.model_dump().items() if value is not None]
    return [
        ("ARCHETYPE", seed.layout.archetype.replace("_", " ")),
        ("AISLE", f"{params.aisle_width_m:.2f} m"),
        ("INTERIOR", f"{geometry.width_x:.1f} x {geometry.depth_y:.1f} m"),
        ("SURFACE", surface if friction is None else f"{surface} (mu {friction:.2f})"),
        ("GATES", ", ".join(sorted(gates)) or "none"),
    ]


def render_preview(
    seed: ScenarioSeed,
    output_path: Path,
    theme_name: str = "dark",
) -> list[SeedWarning]:
    """Render a pre-run preview PNG and return the validation warnings.

    Args:
        seed: Parsed scenario seed.
        output_path: PNG destination.
        theme_name: Color theme, one of :data:`THEMES`.

    Returns:
        The validation warnings raised for *seed*.
    """
    require_matplotlib()
    theme = THEMES[theme_name]
    geometry = build_layout_geometry(seed)
    warnings = validate_seed(seed, geometry)

    fig, ax = new_floorplan_figure(theme)
    draw_envelope(ax, geometry, theme)

    labels: list[LabelRequest] = []
    keepouts: list[tuple[float, float, float, float]] = []

    has_obstruction = draw_obstacles(ax, geometry, keepouts, theme)
    draw_zones(ax, seed, labels, keepouts, theme)

    params = params_from_seed(seed)
    draw_aisle_dimension(ax, geometry, params.aisle_width_m, theme, keepouts)

    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    draw_start_goal(ax, start, goal, ROBOT_RADIUS_DEFAULT, keepouts, theme)

    triggered: list[int] = []
    for i, actor in enumerate(seed.actors_dynamic):
        path = _actor_path_xy(actor, start, goal)
        _draw_actor(ax, actor, path, i, labels, keepouts, theme)
        if actor.trigger is not None:
            draw_actor_trigger(ax, actor.trigger, i, keepouts, theme)
            triggered.append(i)

    draw_legend(ax, _legend_handles(seed, geometry, has_obstruction, triggered, theme), theme)
    draw_spec_block(ax, _spec_rows(seed, geometry, params), theme)

    # The findings box already states every finding with its severity, so a
    # status word in the title would only read as a verdict on a scenario
    # that has not been run.
    ax.set_title(f"SimSentry: {seed.id}", color=theme.ink, fontsize=14, fontweight="bold")

    banner = draw_notes_banner(ax, [f"[{w.severity}] {w.message}" for w in warnings], theme)

    # Labels resolve against display coordinates, so the axes box must be final.
    finalize_layout(fig)
    place_labels(ax, labels, keepouts, theme, banner)

    save_floorplan(fig, output_path)
    return warnings


def render_suite(
    suite_dir: Path,
    output_dir: Path,
    theme_name: str = "dark",
) -> dict[str, list[SeedWarning]]:
    """Render every .yaml seed in *suite_dir* to *output_dir*.

    Returns a mapping of seed id → list of warnings. Also writes a
    ``preview_report.md`` summary into *output_dir*.
    """
    suite_dir = Path(suite_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    yaml_files = sorted(
        p for p in suite_dir.iterdir() if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    results: dict[str, list[SeedWarning]] = {}
    for yp in yaml_files:
        try:
            seed = load_seed(yp)
        except Exception as exc:
            print(f"skip {yp.name}: {exc}", file=sys.stderr)
            continue
        png_path = output_dir / f"{seed.id}.png"
        warnings = render_preview(seed, png_path, theme_name)
        results[seed.id] = warnings

    _write_report(output_dir / "preview_report.md", results)
    return results


def _write_report(path: Path, results: dict[str, list[SeedWarning]]) -> None:
    total = len(results)
    ok = sum(1 for ws in results.values() if overall_status(ws) == "OK")
    warn = sum(1 for ws in results.values() if overall_status(ws) == "WARN")
    fail = sum(1 for ws in results.values() if overall_status(ws) == "FAIL")

    lines: list[str] = [
        "# Seed Preview Report",
        "",
        "## Summary",
        "",
        f"- Total seeds: {total}",
        f"- OK: {ok}",
        f"- WARN: {warn}",
        f"- FAIL: {fail}",
        "",
        "## Issues",
        "",
    ]
    any_issue = False
    for sid in sorted(results.keys()):
        ws = results[sid]
        status = overall_status(ws)
        if status == "OK":
            continue
        any_issue = True
        lines.append(f"### {sid}: {status}")
        lines.append("")
        for w in ws:
            lines.append(f"- **[{w.severity}]** {w.message}")
        lines.append("")
    if not any_issue:
        lines.append("_All seeds passed preview validation._")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a pre-run floor-plan preview for a SimSentry seed.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--seed", type=Path, help="Path to a single seed YAML.")
    src.add_argument("--suite", type=Path, help="Directory of seed YAMLs.")
    parser.add_argument("--output", type=Path, help="Output PNG (single-seed mode).")
    parser.add_argument("--output-dir", type=Path, help="Output directory (batch mode).")
    parser.add_argument(
        "--theme",
        choices=sorted(THEMES),
        default="dark",
        help="Color theme for the rendered PNG (default: dark).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.seed is not None:
        if args.output is None:
            print("error: --output is required with --seed", file=sys.stderr)
            return 2
        seed = load_seed(args.seed)
        warnings = render_preview(seed, args.output, args.theme)
        status = overall_status(warnings)
        print(f"{seed.id}: [{status}] -> {args.output}")
        for w in warnings:
            print(f"  [{w.severity}] {w.message}")
        return 0 if status != "FAIL" else 1

    if args.output_dir is None:
        print("error: --output-dir is required with --suite", file=sys.stderr)
        return 2
    results = render_suite(args.suite, args.output_dir, args.theme)
    n_fail = sum(1 for ws in results.values() if overall_status(ws) == "FAIL")
    for sid, ws in sorted(results.items()):
        status = overall_status(ws)
        print(f"{sid}: [{status}]")
    print(f"\nWrote {len(results)} PNG(s) + preview_report.md to {args.output_dir}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
