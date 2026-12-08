#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure how close a recorded drive passed the static structure of its seed.

The clearance gate reports one minimum per run, over every body in the
world. This tool reads the static part along the whole drive: it puts the
robot outline on the path the run recorded and separates it from the
seed's walls, racking and static obstacles. The minimum then has a
position, a stamp and a duration, and it reads the same way on either
engine, so a Gazebo drive and an Isaac drive of one seed compare directly.

Two distances per run:

Body margin: the gap between the robot outline and the nearest static
face, which the ``min_clearance_m`` gate measures too, beside the
moving actors.

Center standoff: the distance from ``base_link`` to the nearest static
face. Nav2 measures inflation cost from the robot center against a
``robot_radius`` costmap, so this is the distance that cost is read at.

Stationary actors are static faces and are included. A moving actor is
not, and a run whose seed declares one is counted in the ``mov`` column,
because its closest approach may be to the actor rather than to the
structure measured here.

Usage::

    python3 tools/path_margin.py <run tree> --seeds <seed dir>
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from simsentry.robot_outline import RobotOutline
from simsentry.scenarios.loader import (
    BUILTIN_SEEDS_DIR,
    LIMITS_SEEDS_DIR,
    DynamicActor,
    ScenarioSeed,
    load_seed,
)
from simsentry.tools.floorplan import (
    FORKLIFT_SIZE,
    actor_footprint_radius,
    rotated_rect_corners,
)
from simsentry.tools.visualize_seed import build_layout_geometry

Point = tuple[float, float]

NEAR_FIELD_M: float = 0.60
"""Body margin above which a sample is left unmeasured: exact separation runs only below it."""

DISC_VERTICES: int = 32
"""Polygon vertices standing in for a round actor: 0.5 % of the radius, under 2 mm on a pedestrian."""

HEADING_WINDOW_S: float = 1.0
"""Half the window the heading change at the closest approach is read over."""

DEFAULT_MARGIN_THRESHOLDS_M: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40)
DEFAULT_STANDOFF_THRESHOLDS_M: tuple[float, ...] = (0.30, 0.40, 0.50, 0.55)
DEFAULT_STATUSES: tuple[str, ...] = ("passed",)


@dataclass(frozen=True)
class Body:
    """One static convex footprint in plan view."""

    name: str
    vertices: tuple[Point, ...]


@dataclass(frozen=True)
class RunMargin:
    """One run's closest approach to the static structure of its seed."""

    seed_id: str
    engine: str
    status: str
    track_source: str
    sample_count: int
    path_length_m: float
    min_margin_m: float
    min_standoff_m: float
    nearest: str
    at_x: float
    at_y: float
    at_t_s: float
    heading_change_deg: float
    gate_min_clearance_m: float | None
    margin_below_m: dict[str, float]
    standoff_below_m: dict[str, float]
    moving_actors: int
    run_path: str


def _disc_vertices(cx: float, cy: float, radius: float) -> tuple[Point, ...]:
    step = 2.0 * math.pi / DISC_VERTICES
    return tuple(
        (cx + radius * math.cos(i * step), cy + radius * math.sin(i * step))
        for i in range(DISC_VERTICES)
    )


def _actor_body(actor: DynamicActor, index: int) -> Body:
    """Return the plan-view footprint of a stationary actor at its declared pose."""
    name = f"{actor.type}_{index}"
    if actor.type == "forklift":
        corners = rotated_rect_corners(
            actor.start.x, actor.start.y, FORKLIFT_SIZE[0], FORKLIFT_SIZE[1], actor.start.yaw
        )
        return Body(name, tuple(corners))
    radius = actor_footprint_radius(actor.type)
    return Body(name, _disc_vertices(actor.start.x, actor.start.y, radius))


def static_bodies(seed: ScenarioSeed) -> tuple[list[Body], int]:
    """Return the seed's static footprints and how many actors move.

    Args:
        seed: The loaded scenario seed.

    Returns:
        ``(bodies, moving_actors)``: the walls, racking, seed obstacles
        and stationary actors as convex footprints, and the number of
        actors this tool leaves out because they move.
    """
    geometry = build_layout_geometry(seed)
    bodies = [
        Body(
            f"{obs.kind}@{obs.x_min:.1f},{obs.y_min:.1f}",
            (
                (obs.x_min, obs.y_min),
                (obs.x_max, obs.y_min),
                (obs.x_max, obs.y_max),
                (obs.x_min, obs.y_max),
            ),
        )
        for obs in geometry.obstacles
    ]
    moving = 0
    for index, actor in enumerate(seed.actors_dynamic):
        if actor.behavior == "stationary":
            bodies.append(_actor_body(actor, index))
        else:
            moving += 1
    return bodies, moving


def _distance_to_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return the distance from each point to a convex polygon, zero inside it.

    Args:
        points: Array of shape ``(..., 2)``.
        polygon: Vertices of shape ``(M, 2)``, either winding.

    Returns:
        Distances of shape ``points.shape[:-1]``.
    """
    flat = np.asarray(points, dtype=float).reshape(-1, 2)
    start = polygon
    edge = np.roll(polygon, -1, axis=0) - polygon
    length2 = np.einsum("mj,mj->m", edge, edge)
    rel = flat[:, None, :] - start[None, :, :]
    t = np.clip(np.einsum("pmj,mj->pm", rel, edge) / length2, 0.0, 1.0)
    offset = rel - t[:, :, None] * edge[None, :, :]
    distance = np.linalg.norm(offset, axis=2).min(axis=1)
    cross = rel[:, :, 0] * edge[None, :, 1] - rel[:, :, 1] * edge[None, :, 0]
    inside = np.all(cross <= 0.0, axis=1) | np.all(cross >= 0.0, axis=1)
    return np.where(inside, 0.0, distance).reshape(np.asarray(points).shape[:-1])


def _separation(
    footprint: np.ndarray,
    centers: np.ndarray,
    yaws: np.ndarray,
    body: np.ndarray,
) -> np.ndarray:
    """Return the gap between a moving footprint and one static polygon, per sample.

    Args:
        footprint: Outline vertices in ``base_link``, shape ``(K, 2)``.
        centers: World positions, shape ``(C, 2)``.
        yaws: World headings, shape ``(C,)``.
        body: Static polygon vertices, shape ``(M, 2)``.

    Returns:
        Distances of shape ``(C,)``, zero where a vertex of one shape lies
        inside the other.
    """
    cos, sin = np.cos(yaws), np.sin(yaws)
    rotation = np.stack([np.stack([cos, -sin], axis=-1), np.stack([sin, cos], axis=-1)], axis=-2)
    placed = centers[:, None, :] + np.einsum("cij,kj->cki", rotation, footprint)
    outward = _distance_to_polygon(placed, body).min(axis=1)
    local = np.einsum("cji,cmj->cmi", rotation, body[None, :, :] - centers[:, None, :])
    inward = _distance_to_polygon(local, footprint).min(axis=1)
    return np.minimum(outward, inward)


def robot_track(metrics: dict) -> tuple[np.ndarray, str] | None:
    """Return the run's world-frame path and the name of the source that recorded it.

    The engine's own track is preferred over the rosbag's,
    and the rosbag's over the odom stream, so the path reads the series
    the gates read.

    Args:
        metrics: The ``metrics`` block of a run's ``result.json``.

    Returns:
        ``(samples, source)`` with samples of shape ``(N, 4)`` holding
        ``(t_s, x, y, yaw)``, or ``None`` when the run recorded no
        timestamped positions.
    """
    ground_truth = metrics.get("ground_truth_speed_track") or []
    if ground_truth:
        return np.asarray([s[:4] for s in ground_truth], dtype=float), "engine ground truth"

    rosbag = metrics.get("rosbag_metrics") or {}
    bag_track = rosbag.get("speed_track") or []
    first_stamp_s = rosbag.get("first_stamp_s")
    if bag_track and first_stamp_s is not None:
        samples = np.asarray([s[:4] for s in bag_track], dtype=float)
        samples[:, 0] += first_stamp_s
        return samples, "rosbag"

    stream = metrics.get("speed_track") or []
    if stream:
        return np.asarray([s[:4] for s in stream], dtype=float), "odom stream"
    return None


def _arc_weights(positions: np.ndarray) -> np.ndarray:
    """Return the path length each sample stands for, half the step on either side."""
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    weights = np.zeros(len(positions))
    weights[:-1] += steps / 2.0
    weights[1:] += steps / 2.0
    return weights


def _heading_change_deg(samples: np.ndarray, index: int) -> float:
    """Return the heading change across the window centered on *index*, in degrees."""
    times = samples[:, 0]
    before = int(np.searchsorted(times, times[index] - HEADING_WINDOW_S))
    after = min(int(np.searchsorted(times, times[index] + HEADING_WINDOW_S)), len(times) - 1)
    delta = samples[after, 3] - samples[before, 3]
    return abs(math.degrees(math.atan2(math.sin(delta), math.cos(delta))))


def _below(
    values: np.ndarray, weights: np.ndarray, thresholds: tuple[float, ...]
) -> dict[str, float]:
    return {f"{t:.2f}": round(float(weights[values < t].sum()), 3) for t in thresholds}


def measure_run(
    seed: ScenarioSeed,
    result: dict,
    run_path: Path,
    margin_thresholds_m: tuple[float, ...],
    standoff_thresholds_m: tuple[float, ...],
) -> RunMargin | None:
    """Measure one run's closest approach to its seed's static structure.

    Args:
        seed: The seed the run drove.
        result: The parsed ``result.json``.
        run_path: Where the result was read from, for the per-run dump.
        margin_thresholds_m: Body-margin thresholds to report path length below.
        standoff_thresholds_m: Center-standoff thresholds to report path length below.

    Returns:
        The run's measurement, or ``None`` when it recorded no path or
        no robot outline.
    """
    metrics = result.get("metrics")
    outline_raw = result.get("robot_outline")
    if not metrics or not outline_raw:
        return None
    track = robot_track(metrics)
    if track is None:
        return None
    samples, source = track
    outline = RobotOutline.model_validate(outline_raw)
    footprint = np.asarray(outline.footprint, dtype=float)
    bounding_radius = outline.bounding_radius_m()

    bodies, moving = static_bodies(seed)
    positions = samples[:, 1:3]
    standoffs = np.stack(
        [_distance_to_polygon(positions, np.asarray(b.vertices, dtype=float)) for b in bodies],
        axis=1,
    )
    nearest_index = standoffs.argmin(axis=1)
    min_standoff = standoffs.min(axis=1)

    margins = np.full(len(samples), NEAR_FIELD_M)
    candidates = np.flatnonzero(min_standoff - bounding_radius <= NEAR_FIELD_M)
    for body_index, body in enumerate(bodies):
        rows = candidates[standoffs[candidates, body_index] - bounding_radius <= NEAR_FIELD_M]
        if rows.size == 0:
            continue
        gap = _separation(
            footprint,
            positions[rows],
            samples[rows, 3],
            np.asarray(body.vertices, dtype=float),
        )
        margins[rows] = np.minimum(margins[rows], gap)

    closest = int(margins.argmin())
    weights = _arc_weights(positions)
    return RunMargin(
        seed_id=result.get("seed_id", seed.id),
        engine=result.get("engine", "unknown"),
        status=result.get("status", "unknown"),
        track_source=source,
        sample_count=len(samples),
        path_length_m=round(float(weights.sum()), 3),
        min_margin_m=round(float(margins[closest]), 4),
        min_standoff_m=round(float(min_standoff[closest]), 4),
        nearest=bodies[int(nearest_index[closest])].name,
        at_x=round(float(positions[closest, 0]), 3),
        at_y=round(float(positions[closest, 1]), 3),
        at_t_s=round(float(samples[closest, 0]), 3),
        heading_change_deg=round(_heading_change_deg(samples, closest), 1),
        gate_min_clearance_m=metrics.get("min_clearance_m"),
        margin_below_m=_below(margins, weights, margin_thresholds_m),
        standoff_below_m=_below(min_standoff, weights, standoff_thresholds_m),
        moving_actors=moving,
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
    margin_thresholds_m: tuple[float, ...],
    standoff_thresholds_m: tuple[float, ...],
) -> tuple[list[RunMargin], list[str]]:
    """Measure every run under *roots*.

    Args:
        roots: Directories to walk for ``result.json`` files.
        seeds: Seed id to seed path, used when a bundle carries no seed.
        margin_thresholds_m: Body-margin thresholds to report.
        standoff_thresholds_m: Center-standoff thresholds to report.

    Returns:
        ``(measurements, skipped)``: one row per measured run, and one
        line per run that could not be measured.
    """
    cache: dict[str, ScenarioSeed] = {}
    rows: list[RunMargin] = []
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
            row = measure_run(
                cache[seed_id], result, result_path, margin_thresholds_m, standoff_thresholds_m
            )
            if row is None:
                skipped.append(f"{result_path}: no path or no robot outline recorded")
                continue
            rows.append(row)
    return rows, skipped


def _fmt_margin(value: float) -> str:
    """Format a body margin, naming the near-field ceiling rather than printing it as a reading."""
    return f"{'>' + format(NEAR_FIELD_M, '.2f'):>7}" if value >= NEAR_FIELD_M else f"{value:7.3f}"


def _print_table(rows: list[RunMargin], statuses: tuple[str, ...]) -> None:
    kept = [r for r in rows if r.status in statuses]
    print(
        f"{'seed':<16} {'engine':<7} {'n':>4} {'margin':>7} {'min':>7} "
        f"{'gate':>7} {'standoff':>8} {'turn':>6} {'mov':>4}"
    )
    keys = sorted({(r.seed_id, r.engine) for r in kept})
    for seed_id, engine in keys:
        group = [r for r in kept if r.seed_id == seed_id and r.engine == engine]
        margins = [r.min_margin_m for r in group]
        gates = [r.gate_min_clearance_m for r in group if r.gate_min_clearance_m is not None]
        standoffs = [r.min_standoff_m for r in group]
        turns = [r.heading_change_deg for r in group]
        gate = f"{statistics.median(gates):7.3f}" if gates else "      -"
        print(
            f"{seed_id:<16} {engine:<7} {len(group):>4} {_fmt_margin(statistics.median(margins))} "
            f"{_fmt_margin(min(margins))} {gate} {statistics.median(standoffs):8.3f} "
            f"{statistics.median(turns):6.1f} {group[0].moving_actors:>4}"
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
        "--below",
        dest="margins",
        type=float,
        action="append",
        help=f"body-margin threshold (repeatable; default {list(DEFAULT_MARGIN_THRESHOLDS_M)})",
    )
    parser.add_argument(
        "--standoff",
        dest="standoffs",
        type=float,
        action="append",
        help=f"center-standoff threshold (repeatable; default {list(DEFAULT_STANDOFF_THRESHOLDS_M)})",
    )
    parser.add_argument(
        "--json", type=Path, help="write one JSON row per measured run to this path"
    )
    args = parser.parse_args(argv)

    margin_thresholds = tuple(sorted(args.margins)) if args.margins else DEFAULT_MARGIN_THRESHOLDS_M
    standoff_thresholds = (
        tuple(sorted(args.standoffs)) if args.standoffs else DEFAULT_STANDOFF_THRESHOLDS_M
    )
    over = [t for t in margin_thresholds + standoff_thresholds if t > NEAR_FIELD_M]
    if over:
        print(f"Thresholds must stay at or below {NEAR_FIELD_M} m: {over}")
        return 1
    statuses = tuple(args.statuses) if args.statuses else DEFAULT_STATUSES
    seed_dirs = args.seed_dirs or [BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR]

    rows, skipped = measure_tree(
        args.roots, seed_index(seed_dirs), margin_thresholds, standoff_thresholds
    )
    if not rows:
        print("No measurable runs found.")
        for line in skipped:
            print(f"  {line}")
        return 1

    _print_table(rows, statuses)
    print()
    print(f"{len(rows)} runs measured, {len(skipped)} skipped")
    print(
        f"margin = body-to-face gap over {list(statuses)} runs (m), median then minimum; "
        f"a run that never came within {NEAR_FIELD_M} m reads at the ceiling"
    )
    print("gate = the run's own min_clearance_m, median (m)")
    print("standoff = base_link-to-face distance at the closest approach, median (m)")
    print(f"turn = heading change over ±{HEADING_WINDOW_S:.0f} s at the closest approach (deg)")
    print("mov = moving actors the measurement leaves out")

    if args.json:
        args.json.write_text(
            "\n".join(json.dumps(vars(row), sort_keys=True) for row in rows) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
