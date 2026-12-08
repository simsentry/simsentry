#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sweep the seed library's routes across a range of robot planning radii.

For each seed the tool plans the coarse-grid route at the authoring
default radius and again at every swept radius, then reports:

Widest radius: the largest planning radius that still reaches the goal,
found by bisection. Inflation only ever blocks more cells, so route
existence is monotone in the radius. This is the number the seed cards'
passability line and the ``validate`` envelope check both express: a
robot wider than twice that radius (less the planning margin) cannot
drive the seed at all.

Route gap: how close the reference route passes structure. It is at
least the reference inflation by construction, so it measures the route,
not the corridor: a route through a wide corridor reads low wherever the
shortest path cuts a corner.

Length ratio: the route length at a swept radius over the reference
length. A ratio above the detour threshold means the robot went around
the corridor the seed is about, so it drives a different scenario than
the one authored.

Usage::

    python3 tools/robot_envelope_sweep.py src/simsentry/scenarios/seeds/
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from simsentry.robot_outline import RobotOutline
from simsentry.robot_profile import BUILTIN_ROBOT_PROFILES, resolve_robot_profile
from simsentry.scenarios.loader import load_seed
from simsentry.tools.visualize_seed import (
    ROUTE_DETOUR_WARN_RATIO,
    build_layout_geometry,
    measure_robot_envelope,
    widest_planning_radius_m,
)
from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT
from simsentry.worlds.layout_helpers import Obstacle
from simsentry.worlds.route_model import (
    min_route_distance_to_aabb,
    plan_route,
    planning_radius_m,
)

DEFAULT_RADII_M: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65)


@dataclass(frozen=True)
class SeedSweep:
    """One seed's route measurements across the swept radii."""

    seed_id: str
    archetype: str
    reference_route_m: float | None
    route_gap_m: float | None
    widest_radius_m: float | None
    ratios: dict[float, float | None]


def _reference_route_gap_m(route: list[tuple[float, float]], obstacles: list[Obstacle]) -> float:
    return min(min_route_distance_to_aabb(route, box) for box in obstacles)


def sweep_seed(path: Path, radii_m: tuple[float, ...]) -> SeedSweep:
    """Measure one seed's route at the reference radius and at every swept radius."""
    seed = load_seed(path)
    geometry = build_layout_geometry(seed)
    start = seed.actors_robot.start
    goal = seed.actors_robot.goal
    reference = plan_route(
        geometry.width_x,
        geometry.depth_y,
        geometry.obstacles,
        (start.x, start.y),
        (goal.x, goal.y),
        extra_boxes=seed.layout.forbidden_zones or [],
    )
    if reference is None:
        return SeedSweep(seed.id, seed.layout.archetype, None, None, None, {})

    ratios: dict[float, float | None] = {}
    reference_m = None
    for radius in radii_m:
        envelope = measure_robot_envelope(seed, geometry, radius)
        reference_m = envelope.reference_route_m
        ratios[radius] = envelope.length_ratio
    return SeedSweep(
        seed_id=seed.id,
        archetype=seed.layout.archetype,
        reference_route_m=reference_m,
        route_gap_m=_reference_route_gap_m(reference, geometry.obstacles),
        widest_radius_m=widest_planning_radius_m(seed, geometry),
        ratios=ratios,
    )


def _seed_paths(inputs: list[Path]) -> list[Path]:
    """Expand directories to their seed YAML files, keeping files as given."""
    paths: list[Path] = []
    for entry in inputs:
        if entry.is_dir():
            paths.extend(sorted(entry.glob("*.yaml")))
        else:
            paths.append(entry)
    return paths


def _builtin_radii() -> list[str]:
    """Name each built-in robot's planning radius, so a swept radius reads as a robot."""
    entries: list[str] = []
    for model in sorted(BUILTIN_ROBOT_PROFILES):
        outline: RobotOutline | None = resolve_robot_profile(model).outline
        if outline is None:
            continue
        entries.append(f"{model} {planning_radius_m(outline.bounding_radius_m()):.2f}")
    return entries


def _print_table(sweeps: list[SeedSweep], radii_m: tuple[float, ...]) -> None:
    columns = " ".join(f"{'x@' + f'{r:.2f}':>7}" for r in radii_m)
    print(f"{'seed':<16} {'archetype':<16} {'len':>6} {'gap':>6} {'widest':>7}  {columns}")
    for s in sweeps:
        length = "     -" if s.reference_route_m is None else f"{s.reference_route_m:6.1f}"
        gap = "     -" if s.route_gap_m is None else f"{s.route_gap_m:6.2f}"
        widest = "      -" if s.widest_radius_m is None else f"{s.widest_radius_m:7.2f}"
        cells = " ".join(
            ("      -" if s.ratios.get(r) is None else f"{s.ratios[r]:7.2f}") for r in radii_m
        )
        print(f"{s.seed_id:<16} {s.archetype:<16} {length} {gap} {widest}  {cells}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seeds", nargs="+", type=Path, help="seed YAML paths or directories")
    parser.add_argument(
        "--radius",
        dest="radii",
        type=float,
        action="append",
        help=f"planning radius to sweep (repeatable; default {list(DEFAULT_RADII_M)})",
    )
    args = parser.parse_args(argv)
    radii_m = tuple(sorted(args.radii)) if args.radii else DEFAULT_RADII_M

    paths = _seed_paths(args.seeds)
    if not paths:
        print("No seed files found.")
        return 1
    sweeps = [sweep_seed(path, radii_m) for path in paths]

    _print_table(sweeps, radii_m)
    print()
    print(
        f"reference radius {ROBOT_RADIUS_DEFAULT} m; built-in planning radii: {', '.join(_builtin_radii())}"
    )
    print(
        "len = reference route length (m); gap = closest the reference route passes structure (m)"
    )
    print("widest = largest planning radius that still reaches the goal (m)")
    print(
        f"x@r = route length at radius r over the reference length; a detour reads above {ROUTE_DETOUR_WARN_RATIO}"
    )
    for radius in radii_m:
        blocked = [
            s.seed_id
            for s in sweeps
            if s.widest_radius_m is not None and radius > s.widest_radius_m
        ]
        detours = [
            s.seed_id
            for s in sweeps
            if s.ratios.get(radius) is not None and s.ratios[radius] > ROUTE_DETOUR_WARN_RATIO
        ]
        print(
            f"  r = {radius:.2f}: {len(blocked)} out of envelope {' '.join(blocked)}, "
            f"{len(detours)} detour(s) {' '.join(detours)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
