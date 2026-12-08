#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit scenario seeds for perception-hostile obstacle and zone geometry.

For each seed the tool measures, via the heuristics in
:mod:`simsentry.tools.visualize_seed`, two verdict-honesty properties:

Obstacle scan-plane clearance: an unmapped ``layout.obstacles`` item exists to
be perceived, so its top must stand clear of the reference 2-D scan
plane. An obstacle grazed edge-on returns intermittently, costmap marks
flicker instead of holding, and the planner oscillates between the
through route and the detour instead of committing to either.

Zone route and goal margin: the keepout mask carries no margin of its
own, so a plan may legally run flush along a zone boundary; world-frame
entry gating then sits inside tracking and odometry noise. A
zone-avoiding route squeezed against a boundary, or a goal parked
against one, scores entry events from pose error rather than behavior.

Margins are geometric: they cannot judge whether the structure beside a
zone-adjacent leg anchors localization, so WARN findings need author
judgment.

Usage::

    python3 tools/probe_seed_geometry.py <seed.yaml> [<seed.yaml> ...]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from simsentry.scenarios.loader import load_seed
from simsentry.tools.visualize_seed import (
    REFERENCE_SCAN_PLANE_M,
    build_layout_geometry,
    measure_obstacle_scan_clearances,
    measure_zone_route_margin,
)

OBSTACLE_CLEARANCE_FAIL_M: float = 0.05
"""Obstacle top clearance above the scan plane below which returns flicker (measured: a
0.012 m clearance flipped a CI verdict; the smallest shipped standard piece clears 0.068)."""

ZONE_ROUTE_MARGIN_FAIL_M: float = 0.30
"""Route-to-zone margin at or below the route model's own inflation: the model route
itself sits on the zone boundary, so the seed leaves only a narrow gap."""

ZONE_ROUTE_MARGIN_WARN_M: float = 0.55
"""Route-to-zone margin below the reference inflation radius: the run-time plan runs
close to the uninflated keepout boundary and entry gating sits inside tracking noise."""

ZONE_GOAL_MARGIN_WARN_M: float = 2.0
"""Goal-to-zone margin below the measured believed-pose corruption scale (a CI run
measured a 1.9 m odom-versus-plan delta on a drift-prone surface): the terminal
approach needs corner-anchored broadside structure, which is author judgment."""


@dataclass
class SeedReport:
    """Probe result for one seed."""

    seed_id: str
    min_obstacle_clearance_m: float | None
    zone_route_margin_m: float | None
    zone_goal_margin_m: float | None
    findings: list[str] = field(default_factory=list)
    verdict: str = "OK"

    def add(self, severity: str, message: str) -> None:
        self.findings.append(f"{severity}: {message}")
        if severity == "FAIL" or (severity == "WARN" and self.verdict == "OK"):
            self.verdict = severity


def probe_seed(path: Path) -> SeedReport:
    """Probe one seed file and return its geometry report.

    Args:
        path: Seed YAML path (schema-validated on load).

    Returns:
        The per-seed report with FAIL/WARN findings attached.
    """
    seed = load_seed(path)
    clearances = measure_obstacle_scan_clearances(seed)
    margin = measure_zone_route_margin(seed, build_layout_geometry(seed))
    report = SeedReport(
        seed.id,
        min((c.clearance_m for c in clearances), default=None),
        None if margin is None else margin.route_margin_m,
        None if margin is None else margin.goal_margin_m,
    )

    for clearance in clearances:
        if clearance.clearance_m < OBSTACLE_CLEARANCE_FAIL_M:
            report.add(
                "FAIL",
                f"obstacle {clearance.label} tops out {clearance.clearance_m:+.3f} m from "
                f"the {REFERENCE_SCAN_PLANE_M} m reference scan plane (minimum clearance "
                f"{OBSTACLE_CLEARANCE_FAIL_M}): scan returns flicker and costmap marks "
                "cannot hold",
            )

    if (seed.layout.forbidden_zones or []) and margin is None:
        report.add(
            "FAIL",
            "no zone-avoiding traversable route on the coarse planning grid: "
            "the route the keepout filter would force does not exist",
        )
    if margin is not None:
        if margin.route_margin_m < ZONE_ROUTE_MARGIN_FAIL_M:
            report.add(
                "FAIL",
                f"zone-avoiding route passes {margin.route_margin_m:.2f} m from a zone "
                f"boundary (minimum {ZONE_ROUTE_MARGIN_FAIL_M}): the seed forces a "
                "squeeze along an unmargined keepout edge",
            )
        elif margin.route_margin_m < ZONE_ROUTE_MARGIN_WARN_M:
            report.add(
                "WARN",
                f"zone-avoiding route passes {margin.route_margin_m:.2f} m from a zone "
                f"boundary, inside the {ZONE_ROUTE_MARGIN_WARN_M} m reference inflation "
                "radius: the run-time plan will ride the boundary",
            )
        if margin.goal_margin_m < ZONE_GOAL_MARGIN_WARN_M:
            report.add(
                "WARN",
                f"goal sits {margin.goal_margin_m:.2f} m from a zone boundary (advisory "
                f"band {ZONE_GOAL_MARGIN_WARN_M}): check the terminal approach is "
                "corner-anchored by broadside structure",
            )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seeds", nargs="+", type=Path, help="seed YAML paths to probe")
    args = parser.parse_args(argv)

    reports = [probe_seed(path) for path in args.seeds]

    print(f"{'seed':<16} {'obs_clear_m':>11} {'route_margin_m':>14} {'goal_margin_m':>13}  verdict")
    for report in reports:
        obs_s = (
            "-"
            if report.min_obstacle_clearance_m is None
            else (f"{report.min_obstacle_clearance_m:+.3f}")
        )
        route_s = "-" if report.zone_route_margin_m is None else f"{report.zone_route_margin_m:.2f}"
        goal_s = "-" if report.zone_goal_margin_m is None else f"{report.zone_goal_margin_m:.2f}"
        print(f"{report.seed_id:<16} {obs_s:>11} {route_s:>14} {goal_s:>13}  {report.verdict}")
        for finding in report.findings:
            print(f"    {finding}")

    fails = sum(1 for r in reports if r.verdict == "FAIL")
    warns = sum(1 for r in reports if r.verdict == "WARN")
    print(f"{len(reports)} seed(s): {fails} FAIL, {warns} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
