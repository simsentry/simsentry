#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repeated-run scenario sweep harness for characterizing verdict stability.

Four roles, selected by subcommand:

* ``run`` drives a seed list x a run count of ``simsentry run`` invocations
  on a simulation host, resetting the ROS 2 daemon and reaping orphaned
  navigation subprocesses between runs, and writes each run's replay
  bundle under a per-run report directory.
* ``aggregate`` collapses a pulled-back sweep tree into one JSON keyed
  ``<seed>/run_<n>`` with the verdict + headline metrics of each run.
* ``flip-stats`` derives the per-seed verdict-flip rate and goal-reach
  rate from an aggregated JSON.
* ``determinism`` compares two or more ``simsentry run --report`` trees
  (e.g. sequential vs ``--parallel N`` runs) for byte-identical per-seed
  verdicts: the regression that proves concurrency changes only
  throughput, never a gate verdict. Exits non-zero on any drift.

Every host-specific path (ROS 2 setup script, GPU-bridge library root,
launcher binary, seed directory) is a parameter or an environment
variable. Nothing about a particular host, provider, or interpreter is
baked into this file.

Operational note for ``run``: invoke this module under a plain system
Python interpreter, not a simulator's bundled interpreter. A bundled
interpreter can export an environment in which a child shell's
``source <ros_setup>`` no longer places the ROS 2 CLI on PATH, so each
per-run subprocess then fails its ROS 2 preflight. The launcher (which
runs the actual simulation) may still be the bundled interpreter; only
this orchestrator needs the plain one. The tool and the one package
module it imports are standard library only, so any interpreter can
run it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from itertools import combinations
from pathlib import Path

try:
    from simsentry.verdict_signature import signature_diff, verdict_signature
except ImportError:
    # By-path invocation under a bare interpreter has no package on sys.path;
    # the package root is two directories above this file.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from simsentry.verdict_signature import signature_diff, verdict_signature

RUN_DIR_RE = re.compile(r"^(?P<seed>wh_nav_[a-z]+_\d+)_run(?P<n>\d+)$")

# Each pattern bracket-classes its first character so a `pkill -f` does not
# match the shell process running this very command. That shell's argv
# carries the literal pattern text and would otherwise SIGKILL itself.
DEFAULT_ORPHAN_PATTERNS = (
    "nav2[_]container",
    "pointcloud[_]to[_]laserscan",
    "robot[_]state[_]publisher",
)


def orphan_kill_command(patterns: tuple[str, ...] = DEFAULT_ORPHAN_PATTERNS) -> str:
    """Build a shell command that SIGKILLs orphaned navigation subprocesses.

    Args:
        patterns: `pkill -f` patterns, each bracket-classing its first char.

    Returns:
        A single shell command string joining one `pkill` per pattern.
    """
    return "; ".join(f'pkill -9 -f "{p}" 2>/dev/null || true' for p in patterns)


def daemon_reset_command(ros_setup: str | None) -> str:
    """Build a shell command that restarts the ROS 2 daemon in a clean env.

    The bridge environment and the ROS 2 daemon cannot share a shell: a
    bridge interpreter on PYTHONPATH breaks the daemon's CLI, so this
    unsets the bridge vars before sourcing the system ROS 2 setup.

    Args:
        ros_setup: Path to the ROS 2 setup script, or None to no-op.

    Returns:
        A shell command string (``true`` when ros_setup is None).
    """
    if not ros_setup:
        return "true"
    return (
        "unset PYTHONPATH LD_LIBRARY_PATH RMW_IMPLEMENTATION; "
        f"source {shlex.quote(ros_setup)} >/dev/null 2>&1; "
        "ros2 daemon stop >/dev/null 2>&1 || true; "
        "ros2 daemon start >/dev/null 2>&1 || true"
    )


def build_run_command(
    seed_path: str | Path,
    report_dir: str | Path,
    *,
    engine: str,
    timeout: int,
    ros_setup: str | None = None,
    isaac_bridge_root: str | None = None,
    launcher: str = "simsentry",
    log_path: str | Path | None = None,
) -> str:
    """Build the shell command for one ``simsentry run`` invocation.

    For the isaac engine with a bridge root, the bridge library and rclpy
    paths are *prepended* to LD_LIBRARY_PATH / PYTHONPATH: an absolute
    assignment would drop the system ROS 2 library path that sourcing
    ros_setup just added, and the navigation stack then exits immediately.

    Args:
        seed_path: Path to the scenario seed YAML.
        report_dir: ``--report`` target for the replay bundle.
        engine: Simulation engine ("gazebo" or "isaac").
        timeout: Per-run navigation timeout in seconds.
        ros_setup: ROS 2 setup script to source, or None.
        isaac_bridge_root: Bridge extension root holding lib/ and rclpy/.
        launcher: Launcher inserted verbatim (e.g. an interpreter + script).
        log_path: If set, redirect stdout+stderr here.

    Returns:
        A single shell command string.
    """
    lines: list[str] = []
    if ros_setup:
        lines.append(f"source {shlex.quote(ros_setup)} >/dev/null 2>&1")
    if engine == "isaac" and isaac_bridge_root:
        root = isaac_bridge_root.rstrip("/")
        lines.append("export RMW_IMPLEMENTATION=rmw_fastrtps_cpp")
        lines.append(f"export LD_LIBRARY_PATH={shlex.quote(root + '/lib')}:${{LD_LIBRARY_PATH:-}}")
        lines.append(f"export PYTHONPATH={shlex.quote(root + '/rclpy')}:${{PYTHONPATH:-}}")
    cmd = (
        f"{launcher} run --engine {shlex.quote(engine)} "
        f"--seed {shlex.quote(str(seed_path))} "
        f"--report {shlex.quote(str(report_dir))} "
        f"--timeout {int(timeout)}"
    )
    if log_path:
        cmd += f" > {shlex.quote(str(log_path))} 2>&1"
    lines.append(cmd)
    return "; ".join(lines)


def _load_run(run_dir: Path) -> dict:
    """Read one run's replay bundle into a flat metrics dict.

    Args:
        run_dir: A ``<seed>_run<n>`` directory (the run's ``--report`` target).

    Returns:
        A flat dict of the swept fields, or ``{"missing": True, "reason": ...}``
        when no replay bundle was written (e.g. a crash before bundle save).
    """
    replays = run_dir / "replays"
    if not replays.is_dir():
        return {"missing": True, "reason": f"no replays/ under {run_dir.name}"}
    bundles = sorted(p for p in replays.iterdir() if p.is_dir())
    if not bundles:
        return {"missing": True, "reason": "no bundles under replays/"}
    result_path = bundles[0] / "result.json"
    if not result_path.is_file():
        return {"missing": True, "reason": f"no result.json in {bundles[0].name}"}
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics") or {}
    return {
        "status": payload.get("status"),
        "nav_status": payload.get("nav_status"),
        "goal_reached": payload.get("goal_reached"),
        "engine": payload.get("engine"),
        "duration_s": payload.get("duration_s"),
        "nav_duration_s": payload.get("nav_duration_s"),
        "min_clearance_m": metrics.get("min_clearance_m"),
        "min_lidar_range_m": metrics.get("min_lidar_range_m"),
        "max_speed_mps": metrics.get("max_speed_mps"),
        "collision_count": metrics.get("collision_count"),
        "error_message": payload.get("error_message"),
    }


def aggregate_results(raw_dir: Path) -> dict:
    """Collapse a sweep tree into a dict keyed ``<seed> -> run_<n> -> fields``.

    Args:
        raw_dir: Directory holding one ``<seed>_run<n>`` per scenario+run.

    Returns:
        Nested dict; non-matching children are ignored.
    """
    aggregated: dict[str, dict[str, dict]] = {}
    for child in sorted(raw_dir.iterdir()):
        if not child.is_dir():
            continue
        m = RUN_DIR_RE.match(child.name)
        if not m:
            continue
        seed = m.group("seed")
        run_key = f"run_{m.group('n')}"
        aggregated.setdefault(seed, {})[run_key] = _load_run(child)
    return aggregated


def compute_flip_stats(aggregated: dict) -> dict:
    """Derive verdict-flip and goal-reach statistics from aggregated runs.

    A verdict flip is a pair of same-seed runs whose ``status`` differs.
    Per seed there are C(n, 2) run pairs; the overall flip rate is the
    summed flips over the summed pairs across seeds.

    Args:
        aggregated: Output of :func:`aggregate_results`.

    Returns:
        ``{"per_seed": {...}, "overall": {...}}`` with flip counts/rates
        and goal-reach counts/rates.
    """
    per_seed: dict[str, dict] = {}
    total_flips = total_pairs = total_goal = total_runs = 0
    for seed in sorted(aggregated):
        runs = aggregated[seed]
        run_keys = sorted(runs)
        statuses = [runs[k].get("status") for k in run_keys]
        goals = [bool(runs[k].get("goal_reached")) for k in run_keys]
        pairs = list(combinations(range(len(statuses)), 2))
        flips = sum(1 for i, j in pairs if statuses[i] != statuses[j])
        per_seed[seed] = {
            "statuses": statuses,
            "distinct_verdicts": sorted({s for s in statuses if s is not None}),
            "n_distinct": len(set(statuses)),
            "pairwise_flips": flips,
            "pairwise_pairs": len(pairs),
            "goal_reached_count": sum(goals),
            "n_runs": len(run_keys),
        }
        total_flips += flips
        total_pairs += len(pairs)
        total_goal += sum(goals)
        total_runs += len(run_keys)
    overall = {
        "total_pairwise_flips": total_flips,
        "total_pairwise_pairs": total_pairs,
        "pairwise_flip_rate": (total_flips / total_pairs) if total_pairs else None,
        "total_goal_reached": total_goal,
        "total_runs": total_runs,
        "goal_reach_rate": (total_goal / total_runs) if total_runs else None,
    }
    return {"per_seed": per_seed, "overall": overall}


def read_suite_report(report_dir: Path) -> dict[str, dict]:
    """Map ``seed_id -> verdict signature`` for one ``--report`` tree.

    Reads every ``replays/<seed>/result.json`` a ``simsentry run``
    invocation wrote under *report_dir*. Unlike :func:`aggregate_results`
    (which walks a ``<seed>_run<n>`` sweep tree), this reads the single
    report directory the product itself produces for a whole suite.

    Args:
        report_dir: A ``simsentry run --report`` target directory.

    Returns:
        ``{seed_id: signature}``; empty when no ``replays/`` is present.
    """
    replays = report_dir / "replays"
    signatures: dict[str, dict] = {}
    if not replays.is_dir():
        return signatures
    for result_path in sorted(replays.glob("*/result.json")):
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        seed_id = payload.get("seed_id") or result_path.parent.name
        signatures[seed_id] = verdict_signature(payload)
    return signatures


def compare_determinism(labeled_reports: dict[str, dict]) -> dict:
    """Check that every run produced byte-identical per-seed verdicts.

    Pools the signatures from each labeled run (sequential reps, parallel
    reps: any number, any mode) and, per seed, asserts a single distinct
    signature across all runs that contain it. This one pooled check
    covers within-mode stability *and* parallel-vs-sequential
    equivalence: concurrency is allowed to change throughput, never a
    verdict. A seed missing from a run that another run produced is itself
    counted as drift.

    Args:
        labeled_reports: ``{label: {seed_id: signature}}``: one entry per
            run, the label naming the run (e.g. ``"seq1"``, ``"par2"``).

    Returns:
        A report dict with ``identical`` (bool), ``drift_seeds`` (list),
        and a ``per_seed`` breakdown.
    """
    labels = sorted(labeled_reports)
    all_seeds = sorted({s for sigs in labeled_reports.values() for s in sigs})

    per_seed: dict[str, dict] = {}
    drift_seeds: list[str] = []
    for seed in all_seeds:
        present = {
            lbl: labeled_reports[lbl][seed] for lbl in labels if seed in labeled_reports[lbl]
        }
        missing_in = [lbl for lbl in labels if seed not in labeled_reports[lbl]]

        groups: dict[str, list[str]] = {}
        for lbl, sig in present.items():
            groups.setdefault(json.dumps(sig, sort_keys=True), []).append(lbl)

        agree = len(groups) == 1 and not missing_in
        entry: dict = {
            "agree": agree,
            "n_runs": len(present),
            "missing_in": missing_in,
            "signatures": [
                {"labels": lbls, "signature": json.loads(key)} for key, lbls in groups.items()
            ],
        }
        if not agree:
            drift_seeds.append(seed)
            entry["diff"] = signature_diff([json.loads(k) for k in groups])
        per_seed[seed] = entry

    return {
        "labels": labels,
        "seeds": all_seeds,
        "identical": not drift_seeds,
        "drift_seeds": drift_seeds,
        "per_seed": per_seed,
    }


def format_determinism(result: dict) -> str:
    """Render a determinism comparison as aligned plain text."""
    lines: list[str] = [
        f"Determinism check: {len(result['seeds'])} seed(s) across "
        f"{len(result['labels'])} run(s) [{', '.join(result['labels'])}]"
    ]
    for seed in result["seeds"]:
        e = result["per_seed"][seed]
        if e["agree"]:
            sig = e["signatures"][0]["signature"]
            gates = ", ".join(f"{k}={v}" for k, v in sorted(sig["gates"].items()))
            tail = f", {gates}" if gates else ""
            lines.append(
                f"  OK    {seed}: {e['n_runs']} run(s) agree "
                f"(overall={sig['overall']}, goal_reached={sig['goal_reached']}{tail})"
            )
        else:
            lines.append(f"  DRIFT {seed}:")
            if e["missing_in"]:
                lines.append(f"          missing from: {', '.join(e['missing_in'])}")
            for grp in e["signatures"]:
                sig = grp["signature"]
                lines.append(
                    f"          [{', '.join(grp['labels'])}] "
                    f"overall={sig['overall']} goal_reached={sig['goal_reached']} "
                    f"gates={sig['gates']}"
                )
            if e.get("diff"):
                lines.append(f"          differing fields: {json.dumps(e['diff'], sort_keys=True)}")
    lines.append("")
    if result["identical"]:
        lines.append("RESULT: IDENTICAL. Concurrency changed only throughput.")
    else:
        lines.append(
            f"RESULT: DRIFT in {len(result['drift_seeds'])} seed(s): "
            f"{', '.join(result['drift_seeds'])}"
        )
    lines.append("")
    return "\n".join(lines)


def _bash(cmd: str) -> int:
    """Run a command string through bash and return its exit code."""
    return subprocess.run(["bash", "-c", cmd]).returncode


def _run_sweep(args: argparse.Namespace) -> int:
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    seeds_dir = Path(args.seeds_dir)
    output_base = Path(args.output_base)
    output_base.mkdir(parents=True, exist_ok=True)
    orphan_cmd = orphan_kill_command()
    daemon_cmd = daemon_reset_command(args.ros_setup)
    for seed in seeds:
        seed_path = seeds_dir / f"{seed}.yaml"
        for run_n in range(1, args.runs + 1):
            report_dir = output_base / f"{seed}_run{run_n}"
            report_dir.mkdir(parents=True, exist_ok=True)
            log_path = output_base / f"{seed}_run{run_n}.log"
            print(f"=== {seed} run {run_n} -> {report_dir} ===", file=sys.stderr)
            _bash(orphan_cmd)
            _bash(daemon_cmd)
            run_cmd = build_run_command(
                seed_path,
                report_dir,
                engine=args.engine,
                timeout=args.timeout,
                ros_setup=args.ros_setup,
                isaac_bridge_root=args.isaac_bridge_root,
                launcher=args.launcher,
                log_path=log_path,
            )
            print(f"+ {run_cmd}", file=sys.stderr)
            rc = _bash(run_cmd)
            print(f"=== {seed} run {run_n} rc={rc} ===", file=sys.stderr)
            _bash(orphan_cmd)
    return 0


def _aggregate(args: argparse.Namespace) -> int:
    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        print(f"raw_dir not a directory: {raw_dir}", file=sys.stderr)
        return 2
    aggregated = aggregate_results(raw_dir)
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(aggregated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    n_runs = sum(len(v) for v in aggregated.values())
    print(f"Wrote {out} ({len(aggregated)} seeds, {n_runs} runs)")
    return 0


def _flip_stats(args: argparse.Namespace) -> int:
    aggregated = json.loads(Path(args.aggregated_json).read_text(encoding="utf-8"))
    stats = compute_flip_stats(aggregated)
    payload = json.dumps(stats, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        print(f"Wrote {out}")
    else:
        sys.stdout.write(payload)
    return 0


def _determinism(args: argparse.Namespace) -> int:
    if len(args.report) < 2:
        print(
            "determinism needs at least two --report runs to compare",
            file=sys.stderr,
        )
        return 2
    labeled: dict[str, dict] = {}
    for spec in args.report:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = Path(spec).name, spec
        if label in labeled:
            print(f"duplicate --report label: {label}", file=sys.stderr)
            return 2
        labeled[label] = read_suite_report(Path(path))
    result = compare_determinism(labeled)
    if not result["seeds"]:
        print(
            "no result.json bundles found under any --report tree",
            file=sys.stderr,
        )
        return 2
    if args.json:
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(format_determinism(result))
    return 0 if result["identical"] else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="host_sweep", description="Repeated-run scenario sweep harness."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a seed x run-count sweep on this host")
    p_run.add_argument("--seeds", required=True, help="comma-separated seed ids")
    p_run.add_argument("--runs", type=int, default=3)
    p_run.add_argument("--engine", required=True, choices=["gazebo", "isaac"])
    p_run.add_argument("--seeds-dir", required=True)
    p_run.add_argument("--output-base", required=True)
    p_run.add_argument("--timeout", type=int, default=400)
    p_run.add_argument("--ros-setup", default=os.environ.get("SIMSENTRY_ROS_SETUP"))
    p_run.add_argument("--isaac-bridge-root", default=os.environ.get("SIMSENTRY_ISAAC_BRIDGE_ROOT"))
    p_run.add_argument("--launcher", default=os.environ.get("SIMSENTRY_LAUNCHER", "simsentry"))
    p_run.set_defaults(func=_run_sweep)

    p_agg = sub.add_parser("aggregate", help="collapse a sweep tree into one JSON")
    p_agg.add_argument("raw_dir")
    p_agg.add_argument("output_json")
    p_agg.set_defaults(func=_aggregate)

    p_flip = sub.add_parser("flip-stats", help="verdict-flip stats from an aggregated JSON")
    p_flip.add_argument("aggregated_json")
    p_flip.add_argument("output_json", nargs="?", default=None)
    p_flip.set_defaults(func=_flip_stats)

    p_det = sub.add_parser(
        "determinism",
        help="compare per-seed verdicts across >=2 `simsentry run --report` trees",
    )
    p_det.add_argument(
        "--report",
        action="append",
        default=[],
        metavar="LABEL=DIR",
        required=True,
        help="a run to compare, as LABEL=DIR (repeatable; >=2 required)",
    )
    p_det.add_argument("--json", action="store_true", help="emit JSON instead of text")
    p_det.set_defaults(func=_determinism)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
