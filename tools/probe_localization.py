#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit scenario seeds for localizability against the generated map.

For each seed the tool measures, via
:func:`simsentry.tools.visualize_seed.measure_localization`, the goal's
distance to the nearest occupied map cell and the longest contiguous
stretch of the zone-avoiding plausible route with no mapped structure in
lidar range. A goal beyond scan range of any mapped face, or a route
stretch longer than the dead-reckoning budget, defeats scan-matching
localization while odometry stays plausible: verdicts can then be false
both ways (belief-jump aborts and hollow passes).

Verdicts are stricter than the ``validate`` coherence overlay: the overlay
emits advisory WARNs at the defect thresholds, while this audit FAILs
there (exit 1) and WARNs earlier, at the broadside-anchoring and
budgeted-risk bands. Both distances are point distances; they cannot
judge whether the anchoring face is broadside, end-on, or periodic, so
WARN findings need author judgment.

Usage::

    python3 tools/probe_localization.py <seed.yaml> [<seed.yaml> ...]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

from simsentry.scenarios.loader import load_seed
from simsentry.tools.visualize_seed import (
    LOCALIZATION_RANGE_M,
    build_layout_geometry,
    measure_localization,
)

GOAL_ANCHOR_WARN_M: float = 2.8
"""Goal-to-nearest-occupied distance (meters) above which broadside anchoring is doubtful."""

DARK_ARC_WARN_M: float = 3.0
"""Dark-arc length (meters) above which a dead-reckoned stretch is budgeted risk."""

DARK_ARC_FAIL_M: float = 4.5
"""Dark-arc length (meters) above which a dead-reckoned stretch is a seed defect."""


@dataclass
class SeedReport:
    """Probe result for one seed."""

    seed_id: str
    goal_anchor_m: float
    dark_arc_m: float | None
    findings: list[str] = field(default_factory=list)
    verdict: str = "OK"

    def add(self, severity: str, message: str) -> None:
        self.findings.append(f"{severity}: {message}")
        if severity == "FAIL" or (severity == "WARN" and self.verdict == "OK"):
            self.verdict = severity


def probe_seed(path: Path, lidar_range_m: float) -> SeedReport:
    """Probe one seed file and return its localizability report.

    Args:
        path: Seed YAML path (schema-validated on load).
        lidar_range_m: Scan range used for both probes.

    Returns:
        The per-seed report with FAIL/WARN findings attached.
    """
    seed = load_seed(path)
    measure = measure_localization(seed, build_layout_geometry(seed), lidar_range_m)
    report = SeedReport(seed.id, measure.goal_anchor_m, measure.dark_arc_m)

    goal = seed.actors_robot.goal
    if measure.goal_anchor_m > lidar_range_m:
        report.add(
            "FAIL",
            f"goal at ({goal.x:.2f}, {goal.y:.2f}) is {measure.goal_anchor_m:.2f} m from the "
            f"nearest mapped structure, beyond the {lidar_range_m:.1f} m scan range: "
            "the goal-region pose is unanchored",
        )
    elif measure.goal_anchor_m > GOAL_ANCHOR_WARN_M:
        report.add(
            "WARN",
            f"goal anchor distance {measure.goal_anchor_m:.2f} m exceeds "
            f"{GOAL_ANCHOR_WARN_M:.1f} m: check the anchoring face is broadside, "
            "not fringe, end-on, or periodic",
        )

    if measure.dark_arc_m is None:
        if seed.layout.forbidden_zones:
            report.add(
                "FAIL",
                "no zone-avoiding traversable route on the coarse planning grid: "
                "the route the keepout filter would force does not exist",
            )
        else:
            report.add(
                "FAIL",
                "no traversable route from start to goal on the coarse planning grid: "
                "the seed layout blocks every approach",
            )
    elif measure.dark_arc_m > DARK_ARC_FAIL_M:
        report.add(
            "FAIL",
            f"route runs {measure.dark_arc_m:.2f} m with no mapped structure in scan "
            f"range (limit {DARK_ARC_FAIL_M:.1f} m): localization must dead-reckon "
            "past its budget",
        )
    elif measure.dark_arc_m > DARK_ARC_WARN_M:
        report.add(
            "WARN",
            f"route runs {measure.dark_arc_m:.2f} m with no mapped structure in scan "
            "range: budgeted dead-reckoning risk",
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("seeds", nargs="+", type=Path, help="seed YAML paths to probe")
    parser.add_argument(
        "--range-m",
        type=float,
        default=LOCALIZATION_RANGE_M,
        help=f"lidar scan range in meters (default {LOCALIZATION_RANGE_M})",
    )
    args = parser.parse_args(argv)

    reports = [probe_seed(path, args.range_m) for path in args.seeds]

    print(f"{'seed':<16} {'goal_anchor_m':>13} {'dark_arc_m':>10}  verdict")
    for report in reports:
        dark_s = "-" if report.dark_arc_m is None else f"{report.dark_arc_m:.2f}"
        print(f"{report.seed_id:<16} {report.goal_anchor_m:>13.2f} {dark_s:>10}  {report.verdict}")
        for finding in report.findings:
            print(f"    {finding}")

    fails = sum(1 for r in reports if r.verdict == "FAIL")
    warns = sum(1 for r in reports if r.verdict == "WARN")
    print(f"{len(reports)} seed(s): {fails} FAIL, {warns} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
