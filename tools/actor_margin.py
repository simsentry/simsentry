#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure how close a recorded drive passed the moving actors of its seed.

``path_margin.py`` measures the static structure and leaves moving actors
out, because their closest approach depends on where they were at each
moment. This tool measures that other half. It puts the robot outline on the path the
run recorded, puts each moving actor on the timeline its own driver runs,
and separates the two.

Two numbers per encounter:

Gap: the closest the robot body came to the actor body, 0.0 where they
overlapped. The clearance gate reads the same distance and reports one
minimum over the whole run, so a run whose minimum belongs to the racking
rather than to the actor still reads the actor's gap here.

Yield: how far the robot left its route line, the straight start-to-goal
segment its plan follows down an open aisle. Reported at the closest
approach and at a set of gaps on the way in, which is the profile that
separates a robot that moves aside early from one that holds its line.

A triggered actor's clock starts where the recorded path first enters its
trigger area, and an untriggered actor's starts at goal dispatch. The
modeled positions are then checked against the positions the actor
driver logged, and the residual is reported per run.

Usage::

    python3 tools/actor_margin.py <run tree> --seeds <seed dir>
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from simsentry.adapters.identifiers import actor_pose_key
from simsentry.robot_outline import RobotOutline
from simsentry.scenarios.loader import (
    BUILTIN_SEEDS_DIR,
    LIMITS_SEEDS_DIR,
    DynamicActor,
    ScenarioSeed,
    load_seed,
)
from simsentry.tools.floorplan import (
    actor_footprint_size,
    point_to_segment_distance,
    segment_to_box_distance,
)
from simsentry.tools.visualize_seed import actor_timed_path

DEFAULT_GAP_THRESHOLDS_M: tuple[float, ...] = (2.0, 1.0, 0.5)
"""Gaps on the way in at which the robot's offset from its route line is reported."""

DEFAULT_STATUSES: tuple[str, ...] = ("passed", "failed")


@dataclass(frozen=True)
class EncounterMargin:
    """One run's closest approach to one moving actor."""

    seed_id: str
    engine: str
    status: str
    actor_index: int
    actor_type: str
    collisions: int | None
    min_gap_m: float
    at_t_s: float
    at_x: float
    at_y: float
    at_speed_mps: float
    yield_m: float
    yield_at_gap_m: dict[str, float]
    driver_residual_m: float | None
    gate_min_clearance_m: float | None
    run_path: str


def robot_track(metrics: dict) -> list[tuple[float, float, float, float, float]]:
    """Return the run's world-frame path, following the source order the gates use.

    The engine's own track is preferred over the rosbag's,
    and the rosbag's over the odom stream. Rosbag stamps are relative to
    the bag's first message, so they are shifted onto the simulator clock.

    Args:
        metrics: The ``metrics`` block of a run's ``result.json``.

    Returns:
        ``(t_s, x, y, yaw, speed_mps)`` samples, empty when the run
        recorded no timestamped positions.
    """
    ground_truth = metrics.get("ground_truth_speed_track") or []
    if ground_truth:
        return [tuple(s[:5]) for s in ground_truth]

    rosbag = metrics.get("rosbag_metrics") or {}
    bag_track = rosbag.get("speed_track") or []
    first_stamp_s = rosbag.get("first_stamp_s")
    if bag_track and first_stamp_s is not None:
        return [(s[0] + first_stamp_s, *s[1:5]) for s in bag_track]

    return [tuple(s[:5]) for s in (metrics.get("speed_track") or [])]


def _interpolate(
    waypoints: list[tuple[float, float, float]], elapsed_s: float
) -> tuple[float, float]:
    """Return the actor position at *elapsed_s* on its own waypoint clock."""
    if elapsed_s <= waypoints[0][0]:
        return waypoints[0][1], waypoints[0][2]
    if elapsed_s >= waypoints[-1][0]:
        return waypoints[-1][1], waypoints[-1][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(waypoints, waypoints[1:]):
        if t0 <= elapsed_s <= t1:
            frac = (elapsed_s - t0) / (t1 - t0) if t1 > t0 else 1.0
            return x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac
    return waypoints[-1][1], waypoints[-1][2]


def actor_anchor_s(
    actor: DynamicActor,
    track: list[tuple[float, float, float, float, float]],
    dispatch_s: float | None,
) -> float | None:
    """Return the simulator second the actor's waypoint clock starts.

    A triggered actor holds its first waypoint until the robot enters the
    trigger area, so the anchor is read off the recorded path. An
    untriggered actor's clock starts when the runner arms the driver,
    which is the same phase as goal dispatch.

    Args:
        actor: The dynamic actor configuration.
        track: The run's recorded path.
        dispatch_s: ``nav_dispatch_sim_s`` from the run, or ``None``.

    Returns:
        The anchor in simulator seconds, or ``None`` when the recorded
        path never enters the trigger area.
    """
    if actor.trigger is None:
        return dispatch_s
    for t, x, y, _, _ in track:
        if math.hypot(x - actor.trigger.x, y - actor.trigger.y) <= actor.trigger.radius_m:
            return t
    return None


def driver_residual_m(
    run_path: Path,
    actor_index: int,
    waypoints: list[tuple[float, float, float]],
    anchor_s: float,
) -> float | None:
    """Return the median error of the modeled actor positions against the driver's own log.

    The log holds every pose the engine applied, stamped at or before the
    step that applied it, so the model is read at that instant. It is the
    anchor this tool guesses for a triggered actor that the residual
    tests.

    Args:
        run_path: The run's ``result.json``, whose directory holds the
            actor log.
        actor_index: Index of the dynamic actor in the seed.
        waypoints: The actor's timed path.
        anchor_s: The simulator second the actor's waypoint clock starts.

    Returns:
        The median distance in meters, or ``None`` when the run logged no
        position for this actor.
    """
    log_path = run_path.parent / "actor_positions.json"
    if not log_path.is_file():
        return None
    try:
        log = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    samples = (log.get(actor_pose_key(actor_index)) or []) if isinstance(log, dict) else []
    if not samples:
        return None

    errors = []
    for sample in samples:
        t_s, ax, ay = float(sample[0]), float(sample[1]), float(sample[2])
        mx, my = _interpolate(waypoints, t_s - anchor_s)
        errors.append(math.hypot(mx - ax, my - ay))
    return round(statistics.median(errors), 4)


def _body_gap_m(
    footprint: list[tuple[float, float]],
    x: float,
    y: float,
    yaw: float,
    actor_x: float,
    actor_y: float,
    actor_yaw: float,
    actor_size: tuple[float, float],
) -> float:
    """Return the gap between the robot outline and an actor body, 0.0 where they touch.

    Both shapes are convex, so the measurement runs in the actor's own
    frame where its body is an axis-aligned box and every outline edge is
    one segment against that box.
    """
    cos, sin = math.cos(actor_yaw), math.sin(actor_yaw)
    robot_cos, robot_sin = math.cos(yaw), math.sin(yaw)
    local = []
    for px, py in footprint:
        wx = x + robot_cos * px - robot_sin * py - actor_x
        wy = y + robot_sin * px + robot_cos * py - actor_y
        local.append((wx * cos + wy * sin, -wx * sin + wy * cos))
    hx, hy = actor_size[0] / 2.0, actor_size[1] / 2.0
    return min(
        segment_to_box_distance(x0, y0, x1, y1, -hx, hx, -hy, hy)
        for (x0, y0), (x1, y1) in zip(local, [*local[1:], local[0]])
    )


def measure_encounter(
    seed: ScenarioSeed,
    actor_index: int,
    result: dict,
    run_path: Path,
    gap_thresholds_m: tuple[float, ...],
) -> EncounterMargin | None:
    """Measure one run's closest approach to one of its moving actors.

    Returns:
        The measurement, or ``None`` when the run recorded no path, the
        seed carries no robot outline, or the actor never started.
    """
    metrics = result.get("metrics") or {}
    outline_raw = result.get("robot_outline")
    track = robot_track(metrics)
    if not track or not outline_raw:
        return None
    actor = seed.actors_dynamic[actor_index]
    waypoints = actor_timed_path(actor)
    if waypoints is None:
        return None
    anchor_s = actor_anchor_s(actor, track, result.get("nav_dispatch_sim_s"))
    if anchor_s is None:
        return None

    footprint = RobotOutline.model_validate(outline_raw).footprint
    actor_size = actor_footprint_size(actor.type)
    start, goal = seed.actors_robot.start, seed.actors_robot.goal
    gaps = [
        _body_gap_m(
            footprint,
            x,
            y,
            yaw,
            *_interpolate(waypoints, t - anchor_s),
            actor.start.yaw,
            actor_size,
        )
        for t, x, y, yaw, _ in track
    ]
    closest = min(range(len(gaps)), key=gaps.__getitem__)

    yield_at_gap: dict[str, float] = {}
    for threshold in gap_thresholds_m:
        approach = [i for i in range(closest + 1) if gaps[i] >= threshold]
        if approach:
            _, x, y, _, _ = track[max(approach)]
            yield_at_gap[f"{threshold:.1f}"] = round(
                point_to_segment_distance(x, y, start.x, start.y, goal.x, goal.y), 3
            )

    t_s, x, y, _, speed = track[closest]
    return EncounterMargin(
        seed_id=result.get("seed_id", seed.id),
        engine=result.get("engine", "unknown"),
        status=result.get("status", "unknown"),
        actor_index=actor_index,
        actor_type=actor.type,
        collisions=metrics.get("collision_count"),
        min_gap_m=round(gaps[closest], 4),
        at_t_s=round(t_s, 3),
        at_x=round(x, 3),
        at_y=round(y, 3),
        at_speed_mps=round(speed, 3),
        yield_m=round(point_to_segment_distance(x, y, start.x, start.y, goal.x, goal.y), 3),
        yield_at_gap_m=yield_at_gap,
        driver_residual_m=driver_residual_m(run_path, actor_index, waypoints, anchor_s),
        gate_min_clearance_m=metrics.get("min_clearance_m"),
        run_path=str(run_path),
    )


def seed_index(directories: list[Path]) -> dict[str, Path]:
    """Return a seed id to path index over every YAML file in *directories*."""
    index: dict[str, Path] = {}
    for directory in directories:
        for path in sorted(directory.glob("*.yaml")):
            index[load_seed(path).id] = path
    return index


def measure_tree(
    roots: list[Path],
    seeds: dict[str, Path],
    gap_thresholds_m: tuple[float, ...],
) -> tuple[list[EncounterMargin], list[str]]:
    """Measure every encounter in every run under *roots*.

    Returns:
        ``(measurements, skipped)``: one row per measured encounter, and
        one line per run that could not be measured.
    """
    cache: dict[str, ScenarioSeed] = {}
    rows: list[EncounterMargin] = []
    skipped: list[str] = []
    for root in roots:
        for result_path in sorted(root.rglob("result.json")):
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                skipped.append(f"{result_path}: unreadable ({exc})")
                continue
            seed_id = result.get("seed_id")
            bundled = result_path.parent / "seed.yaml"
            if seed_id not in cache:
                source = bundled if bundled.is_file() else seeds.get(seed_id)
                if source is None:
                    skipped.append(f"{result_path}: no seed for {seed_id}")
                    continue
                cache[seed_id] = load_seed(source)
            seed = cache[seed_id]
            measured = 0
            for index in range(len(seed.actors_dynamic)):
                row = measure_encounter(seed, index, result, result_path, gap_thresholds_m)
                if row is not None:
                    rows.append(row)
                    measured += 1
            if measured == 0:
                skipped.append(f"{result_path}: no measurable moving actor")
    return rows, skipped


def _print_table(
    rows: list[EncounterMargin], statuses: tuple[str, ...], gap_thresholds_m: tuple[float, ...]
) -> None:
    kept = [r for r in rows if r.status in statuses]
    heads = "".join(f"{'@' + format(t, '.1f'):>7}" for t in gap_thresholds_m)
    print(
        f"{'seed':<16} {'#':>2} {'engine':<7} {'n':>4} {'gap':>7} {'min':>7} "
        f"{'hits':>5} {'yield':>7}{heads} {'resid':>6}"
    )
    for key in sorted({(r.seed_id, r.actor_index, r.engine) for r in kept}):
        seed_id, actor_index, engine = key
        group = [
            r
            for r in kept
            if (r.seed_id, r.actor_index, r.engine) == (seed_id, actor_index, engine)
        ]
        gaps = [r.min_gap_m for r in group]
        hits = sum(1 for r in group if r.min_gap_m <= 0.0)
        residuals = [r.driver_residual_m for r in group if r.driver_residual_m is not None]
        columns = ""
        for threshold in gap_thresholds_m:
            values = [
                r.yield_at_gap_m[f"{threshold:.1f}"]
                for r in group
                if f"{threshold:.1f}" in r.yield_at_gap_m
            ]
            columns += f"{statistics.median(values):7.3f}" if values else f"{'-':>7}"
        residual = f"{statistics.median(residuals):6.3f}" if residuals else f"{'-':>6}"
        print(
            f"{seed_id:<16} {actor_index:>2} {engine:<7} {len(group):>4} "
            f"{statistics.median(gaps):7.3f} {min(gaps):7.3f} {hits:>5} "
            f"{statistics.median([r.yield_m for r in group]):7.3f}{columns} {residual}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="+", type=Path, help="directories to walk for result.json")
    parser.add_argument(
        "--seeds",
        dest="seed_dirs",
        type=Path,
        action="append",
        help=f"seed directory (repeatable; default {BUILTIN_SEEDS_DIR}, {LIMITS_SEEDS_DIR})",
    )
    parser.add_argument(
        "--status",
        dest="statuses",
        action="append",
        help=f"run status to aggregate (repeatable; default {list(DEFAULT_STATUSES)})",
    )
    parser.add_argument(
        "--at",
        dest="gaps",
        type=float,
        action="append",
        help=f"gap to report the route-line offset at (repeatable; "
        f"default {list(DEFAULT_GAP_THRESHOLDS_M)})",
    )
    parser.add_argument(
        "--json", type=Path, help="write one JSON row per measured encounter to this path"
    )
    args = parser.parse_args(argv)

    gap_thresholds = (
        tuple(sorted(args.gaps, reverse=True)) if args.gaps else DEFAULT_GAP_THRESHOLDS_M
    )
    statuses = tuple(args.statuses) if args.statuses else DEFAULT_STATUSES
    seed_dirs = args.seed_dirs or [BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR]

    rows, skipped = measure_tree(args.roots, seed_index(seed_dirs), gap_thresholds)
    if not rows:
        print("No measurable encounters found.")
        for line in skipped:
            print(f"  {line}")
        return 1

    _print_table(rows, statuses, gap_thresholds)
    print()
    print(f"{len(rows)} encounters measured, {len(skipped)} runs skipped")
    print(f"gap = body-to-actor gap over {list(statuses)} runs (m), median then minimum")
    print("hits = runs whose bodies overlapped")
    print("yield = route-line offset at the closest approach, median (m)")
    print("@G = route-line offset where the gap was last at least G m, median (m)")
    print("resid = modeled actor position against the poses the driver logged, median (m)")

    if args.json:
        args.json.write_text(
            "\n".join(json.dumps(vars(row), sort_keys=True) for row in rows) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
