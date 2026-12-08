#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-phase wall-clock profiler for a SimSentry verbose run log.

Each scenario runs through a numbered lifecycle, and the runner logs a
``[<seed>] Phase N: <desc>`` line as it enters every phase. Captured at
``-v`` (INFO) verbosity those lines carry a timestamp, so the wall-clock
cost of a phase is simply the gap to the next boundary. This tool reads
such a log and reports where the time goes (per seed and rolled up across
the suite) to surface the dominant startup sinks.

It parses only the log: it imports nothing from the runner and touches no
product code, result model, or replay bundle.

Capture recipe (``-v`` is required: phase lines are INFO, suppressed at
the default WARNING level, and non-verbose mode swaps in a timestamp-free
handler)::

    simsentry run --suite starter -v 2> run.log
    python3 -m simsentry.tools.profile_phases run.log

Every phase logs a boundary line, and a phase that does not apply to the
run logs one that says it is skipped and why. An Isaac Sim run with
``--parallel`` above 1 logs only phases 16 and 17 for each scenario, so its
log gives no profile of the setup.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


# Every run log's format (simsentry.log_format):
#   "%(asctime)s %(name)s %(levelname)s  %(message)s" with datefmt "%H:%M:%S".
# Tolerates the one/two-space gaps; non-timestamped lines (tracebacks, the
# non-verbose RichHandler output) simply fail to match and are skipped.
_LINE_RE = re.compile(r"^(?P<ts>\d{2}:\d{2}:\d{2})\s+\S+\s+\w+\s+(?P<msg>.*)$")

# A phase-boundary message: "[<seed>] Phase <n>: <desc>". The colon right
# after the number is load-bearing: it excludes "[seed] Phase 2 failed: …"
# and "[seed] …before Phase 5" while keeping the "Phase 3: Skipping …" lines
# of a phase that does not apply to the run.
_PHASE_RE = re.compile(r"^\[(?P<seed>[^\]]+)\]\s+Phase\s+(?P<num>\d+):\s*(?P<desc>.*)$")

# Any message carrying a "[<seed>]" prefix is used to track the last activity
# for a seed so its final (cleanup) phase, which has no successor boundary,
# can still be bounded.
_SEED_RE = re.compile(r"^\[(?P<seed>[^\]]+)\]")

_SECONDS_PER_DAY = 86_400


def _ts_to_seconds(ts: str) -> int:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def _delta(start: int, end: int) -> int:
    d = end - start
    if d < 0:  # crossed midnight (the timestamps carry no date)
        d += _SECONDS_PER_DAY
    return d


@dataclass(frozen=True)
class PhaseSpan:
    """One detected phase boundary and the wall-clock until the next."""

    seed: str
    run: int  # 1-based; >1 only when a seed is re-run within the same log
    phase: int
    desc: str
    duration_s: int
    cleanup_bounded: bool  # final phase, closed by last activity not a boundary


@dataclass
class _SeedState:
    run: int = 1
    open_phase: int | None = None
    open_desc: str = ""
    open_ts: int = 0
    last_ts: int = 0  # most recent timestamp seen for this seed


def parse_log(lines: Iterable[str]) -> list[PhaseSpan]:
    """Parse a verbose run log into ordered per-seed phase spans."""
    states: dict[str, _SeedState] = {}
    spans: list[PhaseSpan] = []

    def close(seed: str, st: _SeedState, end_ts: int, cleanup: bool) -> None:
        assert st.open_phase is not None
        spans.append(
            PhaseSpan(
                seed=seed,
                run=st.run,
                phase=st.open_phase,
                desc=st.open_desc,
                duration_s=_delta(st.open_ts, end_ts),
                cleanup_bounded=cleanup,
            )
        )

    for raw in lines:
        line_m = _LINE_RE.match(raw.rstrip("\n"))
        if line_m is None:
            continue
        ts = _ts_to_seconds(line_m["ts"])
        msg = line_m["msg"]

        phase_m = _PHASE_RE.match(msg)
        if phase_m is not None:
            seed = phase_m["seed"]
            phase = int(phase_m["num"])
            st = states.setdefault(seed, _SeedState())
            if st.open_phase is not None:
                # One run logs some phase numbers twice (the map and the
                # filter masks are both Phase 4), so only Phase 1 starts a run.
                if phase == 1:
                    # Close the prior run's final phase at its last activity,
                    # not this boundary: the gap to here spans the idle time
                    # between runs and is not part of that phase.
                    close(seed, st, max(st.last_ts, st.open_ts), cleanup=True)
                    st.run += 1
                else:
                    close(seed, st, ts, cleanup=False)
            st.open_phase = phase
            st.open_desc = phase_m["desc"].strip()
            st.open_ts = ts
            st.last_ts = ts
            continue

        seed_m = _SEED_RE.match(msg)
        if seed_m is not None:
            st = states.get(seed_m["seed"])
            if st is not None:
                st.last_ts = ts

    for seed, st in states.items():
        if st.open_phase is not None:
            close(seed, st, max(st.last_ts, st.open_ts), cleanup=True)

    return spans


def _group_by_run(spans: list[PhaseSpan]) -> dict[tuple[str, int], list[PhaseSpan]]:
    groups: dict[tuple[str, int], list[PhaseSpan]] = {}
    for s in spans:
        groups.setdefault((s.seed, s.run), []).append(s)
    return groups


def _rollup(spans: list[PhaseSpan]) -> list[dict]:
    """Aggregate spans by phase number, sorted by total time descending."""
    durs: dict[int, list[int]] = {}
    descs: dict[int, Counter] = {}
    for s in spans:
        durs.setdefault(s.phase, []).append(s.duration_s)
        descs.setdefault(s.phase, Counter())[s.desc] += 1

    rows: list[dict] = []
    for phase, ds in durs.items():
        total = sum(ds)
        rows.append(
            {
                "phase": phase,
                "total_s": total,
                "mean_s": total / len(ds),
                "max_s": max(ds),
                "count": len(ds),
                "desc": descs[phase].most_common(1)[0][0],
            }
        )
    rows.sort(key=lambda r: (-r["total_s"], r["phase"]))
    return rows


def build_json(spans: list[PhaseSpan], *, top: int | None = None) -> dict:
    """Machine-readable profile: per-run phases + suite rollup."""
    groups = _group_by_run(spans)
    suite_total = sum(s.duration_s for s in spans)
    rollup = _rollup(spans)
    return {
        "suite_total_s": suite_total,
        "seeds": sorted({s.seed for s in spans}),
        "run_count": len(groups),
        "runs": [
            {
                "seed": seed,
                "run": run,
                "total_s": sum(s.duration_s for s in group),
                "phases": [
                    {
                        "phase": s.phase,
                        "desc": s.desc,
                        "duration_s": s.duration_s,
                        "cleanup_bounded": s.cleanup_bounded,
                    }
                    for s in group
                ],
            }
            for (seed, run), group in groups.items()
        ],
        "rollup": rollup[:top] if top else rollup,
    }


_NO_PHASES_MSG = (
    "No phase boundaries found. Capture the log at -v (INFO): phase lines are "
    "suppressed at the default WARNING level, and non-verbose mode logs "
    "without the timestamps this tool needs.\n"
)


def _fmt_dur(seconds: int, *, approx: bool = False) -> str:
    return f"{'~' if approx else ''}{seconds}s"


def _seed_run_count(groups: dict[tuple[str, int], list[PhaseSpan]], seed: str) -> int:
    return sum(1 for (s, _r) in groups if s == seed)


def format_text(spans: list[PhaseSpan], *, top: int | None = None) -> str:
    """Render per-seed tables + a suite rollup as aligned plain text."""
    if not spans:
        return _NO_PHASES_MSG

    out: list[str] = []
    groups = _group_by_run(spans)

    for (seed, run), group in groups.items():
        total = sum(s.duration_s for s in group)
        run_note = f"  (run {run})" if _seed_run_count(groups, seed) > 1 else ""
        out.append(f"=== {seed}{run_note}  --  total {total}s, {len(group)} phases ===")
        out.append(f"  {'Phase':>5}  {'Dur':>8}  {'%':>6}  Description")
        for s in group:
            pct = (100.0 * s.duration_s / total) if total else 0.0
            dur = _fmt_dur(s.duration_s, approx=s.cleanup_bounded)
            out.append(f"  {s.phase:>5}  {dur:>8}  {pct:>5.1f}%  {s.desc}")
        out.append("")

    suite_total = sum(s.duration_s for s in spans)
    n_seeds = len({s.seed for s in spans})
    out.append(
        f"=== Suite rollup  --  {n_seeds} seed(s) / {len(groups)} run(s), "
        f"{suite_total}s total wall-clock ==="
    )
    out.append(f"  {'Phase':>5}  {'Total':>8}  {'Mean':>8}  {'Max':>8}  {'%suite':>7}  Description")
    rollup = _rollup(spans)
    shown = rollup[:top] if top else rollup
    for r in shown:
        pct = (100.0 * r["total_s"] / suite_total) if suite_total else 0.0
        out.append(
            f"  {r['phase']:>5}  {_fmt_dur(r['total_s']):>8}  {r['mean_s']:>7.1f}s  "
            f"{_fmt_dur(r['max_s']):>8}  {pct:>6.1f}%  {r['desc']}"
        )
    if top and len(rollup) > top:
        out.append(f"  ... {len(rollup) - top} more phase(s) omitted (--top {top})")

    if rollup:
        sink = rollup[0]
        sink_pct = (100.0 * sink["total_s"] / suite_total) if suite_total else 0.0
        out.append("")
        out.append(
            f'  TOP SINK: Phase {sink["phase"]} "{sink["desc"]}" -- '
            f"{sink_pct:.1f}% of suite wall-clock (mean {sink['mean_s']:.1f}s/run)"
        )
    out.append("")
    return "\n".join(out)


def _read_lines(path: str | None) -> list[str]:
    if path is None or path == "-":
        return sys.stdin.read().splitlines()
    return Path(path).read_text(errors="replace").splitlines()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile per-phase wall-clock from a SimSentry -v run log.",
    )
    parser.add_argument(
        "log",
        nargs="?",
        default=None,
        help="Path to a -v run log (default: read stdin).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of text tables.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        metavar="N",
        help="Limit the suite rollup to the top N phases by total time.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        lines = _read_lines(args.log)
    except OSError as exc:
        print(f"error: cannot read log: {exc}", file=sys.stderr)
        return 2

    top = args.top if (args.top or 0) > 0 else None
    spans = parse_log(lines)
    if args.json:
        print(json.dumps(build_json(spans, top=top), indent=2))
    else:
        print(format_text(spans, top=top), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
