# SPDX-License-Identifier: MIT
"""Tests for the per-phase wall-clock profiler (log parser)."""

from __future__ import annotations

import io
import json

import pytest

from simsentry.tools.profile_phases import (
    PhaseSpan,
    _delta,
    _rollup,
    _ts_to_seconds,
    build_json,
    format_text,
    main,
    parse_log,
)


# Log lines must match the exact CLI -v format:
# "%(asctime)s %(name)s %(levelname)s  %(message)s"  (two spaces before msg)


def _line(ts: str, msg: str, *, name: str = "simsentry.runner", level: str = "INFO") -> str:
    return f"{ts} {name} {level}  {msg}"


def _phase(ts: str, seed: str, num: int, desc: str) -> str:
    return _line(ts, f"[{seed}] Phase {num}: {desc}")


def _phases_of(spans: list[PhaseSpan], seed: str, run: int = 1) -> list[int]:
    return [s.phase for s in spans if s.seed == seed and s.run == run]


def _span(spans: list[PhaseSpan], seed: str, phase: int, run: int = 1) -> PhaseSpan:
    for s in spans:
        if s.seed == seed and s.phase == phase and s.run == run:
            return s
    raise AssertionError(f"no span for {seed} phase {phase} run {run}")


def test_ts_to_seconds():
    assert _ts_to_seconds("00:00:00") == 0
    assert _ts_to_seconds("00:01:00") == 60
    assert _ts_to_seconds("01:00:00") == 3600
    assert _ts_to_seconds("23:59:59") == 86_399


def test_delta_forward():
    assert _delta(10, 35) == 25


def test_delta_midnight_wrap():
    # 23:59:58 -> 00:00:03 is 5s, not a negative number.
    assert _delta(_ts_to_seconds("23:59:58"), _ts_to_seconds("00:00:03")) == 5


def test_basic_durations():
    log = [
        _phase("12:00:00", "s1", 1, "Validating seed"),
        _phase("12:00:01", "s1", 2, "Generating world"),
        _phase("12:00:11", "s1", 4, "Generating the map"),
        _phase("12:00:13", "s1", 5, "Launching engine"),
        _phase("12:00:20", "s1", 18, "Cleanup"),
        _line("12:00:25", "[s1] Stopping actor driver (PID 9)"),
    ]
    spans = parse_log(log)
    assert _phases_of(spans, "s1") == [1, 2, 4, 5, 18]
    assert _span(spans, "s1", 1).duration_s == 1
    assert _span(spans, "s1", 2).duration_s == 10
    assert _span(spans, "s1", 4).duration_s == 2
    assert _span(spans, "s1", 5).duration_s == 7
    # Final phase has no successor boundary → closed by last seed activity.
    cleanup = _span(spans, "s1", 18)
    assert cleanup.duration_s == 5
    assert cleanup.cleanup_bounded is True
    # Every non-final phase is boundary-closed.
    assert all(not s.cleanup_bounded for s in spans if s.phase != 18)


def test_final_phase_with_no_trailing_activity():
    # Cleanup is the very last line for the seed → duration collapses to 0.
    log = [
        _phase("12:00:00", "s1", 1, "Validating seed"),
        _phase("12:00:04", "s1", 18, "Cleanup"),
    ]
    spans = parse_log(log)
    assert _span(spans, "s1", 1).duration_s == 4
    final = _span(spans, "s1", 18)
    assert final.duration_s == 0
    assert final.cleanup_bounded is True


def test_description_captured_and_stripped():
    spans = parse_log([_phase("12:00:00", "s1", 8, "Launching Nav2  ")])
    assert _span(spans, "s1", 8).desc == "Launching Nav2"


def test_excludes_failed_and_budget_lines():
    log = [
        _phase("12:00:00", "s1", 2, "Generating world"),
        _line("12:00:01", "[s1] Phase 2 failed: boom", level="ERROR"),
        _line("12:00:02", "[s1] Wall-clock budget exhausted before Phase 5", level="WARNING"),
        _phase("12:00:09", "s1", 8, "Launching Nav2"),
    ]
    spans = parse_log(log)
    # Only the two real boundaries; the failed/budget lines are not phases.
    assert _phases_of(spans, "s1") == [2, 8]
    # The non-boundary lines still count as activity, but Phase 2's duration
    # is measured to the next *boundary* (Phase 8), not to those lines.
    assert _span(spans, "s1", 2).duration_s == 9


def test_includes_skipping_variant():
    spans = parse_log(
        [
            _phase(
                "12:00:00", "s1", 3, "Skipping actor injection (the seed has no dynamic actors)"
            ),
            _phase("12:00:03", "s1", 4, "Generating the map"),
        ]
    )
    skipped = _span(spans, "s1", 3)
    assert skipped.desc.startswith("Skipping")
    assert skipped.duration_s == 3


def test_lines_without_timestamp_are_ignored():
    log = [
        "Traceback (most recent call last):",
        "  File 'x.py', line 1, in <module>",
        _phase("12:00:00", "s1", 1, "Validating seed"),
    ]
    spans = parse_log(log)
    assert _phases_of(spans, "s1") == [1]


def test_multi_seed_grouping():
    log = [
        _phase("12:00:00", "s1", 1, "Validating seed"),
        _phase("12:00:02", "s1", 2, "Generating world"),
        _line("12:00:05", "[s1] done"),
        _phase("12:00:06", "s2", 1, "Validating seed"),
        _phase("12:00:10", "s2", 2, "Generating world"),
        _line("12:00:12", "[s2] done"),
    ]
    spans = parse_log(log)
    assert _phases_of(spans, "s1") == [1, 2]
    assert _phases_of(spans, "s2") == [1, 2]
    # s1's open Phase 2 must close on s1's own activity, not s2's Phase 1.
    assert _span(spans, "s1", 2).duration_s == 3
    assert _span(spans, "s2", 1).duration_s == 4


def test_repeated_seed_splits_into_runs():
    log = [
        _phase("12:00:00", "s", 1, "Validating seed"),
        _phase("12:00:02", "s", 18, "Cleanup"),
        _line("12:00:05", "[s] Stopping actor driver"),
        # Re-run of the same seed: a Phase 1 line starts a new run instance.
        _phase("12:01:00", "s", 1, "Validating seed"),
        _phase("12:01:02", "s", 18, "Cleanup"),
        _line("12:01:04", "[s] Stopping actor driver"),
    ]
    spans = parse_log(log)
    assert {s.run for s in spans} == {1, 2}
    assert _phases_of(spans, "s", run=1) == [1, 18]
    assert _phases_of(spans, "s", run=2) == [1, 18]
    # Run 1's cleanup is bounded by its own last activity (12:00:05),
    # NOT by run 2's Phase 1 (which would be a bogus ~58s gap).
    run1_cleanup = _span(spans, "s", 18, run=1)
    assert run1_cleanup.duration_s == 3
    assert run1_cleanup.cleanup_bounded is True
    assert _span(spans, "s", 1, run=2).duration_s == 2


def test_a_phase_number_logged_twice_stays_in_one_run():
    """The map and the filter masks both log Phase 4, and a BYOS spawn logs Phase 6 twice."""
    log = [
        _phase("12:00:00", "s", 1, "Validating seed"),
        _phase("12:00:01", "s", 4, "Generating the map"),
        _phase("12:00:03", "s", 4, "Rendering costmap filter masks"),
        _phase("12:00:04", "s", 6, "Spawning robot"),
        _phase("12:00:10", "s", 6, "Drive preflight"),
        _phase("12:00:30", "s", 18, "Cleanup"),
        _line("12:00:31", "[s] Cleanup complete"),
    ]
    spans = parse_log(log)
    assert {s.run for s in spans} == {1}
    assert _phases_of(spans, "s") == [1, 4, 4, 6, 6, 18]
    assert [s.duration_s for s in spans] == [1, 2, 1, 6, 20, 1]
    assert build_json(spans)["run_count"] == 1


def test_the_run_log_format_is_the_one_parsed():
    """Every run log is written in simsentry.log_format, the Isaac child's included."""
    import logging

    from simsentry.log_format import LOG_DATE_FORMAT, LOG_FORMAT

    record = logging.LogRecord(
        "simsentry.runner", logging.INFO, __file__, 1, "[s] Phase 1: Validating seed", None, None
    )
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    spans = parse_log([formatter.format(record)])
    assert [(s.seed, s.phase, s.desc) for s in spans] == [("s", 1, "Validating seed")]


def test_midnight_wrap_within_a_run():
    log = [
        _phase("23:59:58", "s1", 1, "Validating seed"),
        _phase("00:00:03", "s1", 2, "Generating world"),
        _line("00:00:05", "[s1] done"),
    ]
    spans = parse_log(log)
    assert _span(spans, "s1", 1).duration_s == 5
    assert _span(spans, "s1", 2).duration_s == 2


def _two_seed_log() -> list[str]:
    return [
        _phase("12:00:00", "s1", 1, "Validating seed"),
        _phase("12:00:02", "s1", 8, "Launching Nav2"),
        _phase("12:00:40", "s1", 9, "Waiting for localization"),
        _line("12:00:50", "[s1] done"),
        _phase("12:01:00", "s2", 1, "Validating seed"),
        _phase("12:01:03", "s2", 8, "Launching Nav2"),
        _phase("12:01:33", "s2", 9, "Waiting for localization"),
        _line("12:01:45", "[s2] done"),
    ]


def test_rollup_aggregation_and_sort():
    spans = parse_log(_two_seed_log())
    rollup = _rollup(spans)
    # Phase 8: s1 38s + s2 30s = 68s total; the dominant sink → first.
    assert rollup[0]["phase"] == 8
    assert rollup[0]["total_s"] == 68
    assert rollup[0]["max_s"] == 38
    assert rollup[0]["mean_s"] == pytest.approx(34.0)
    assert rollup[0]["count"] == 2
    # Descending by total; Phase 9 (28+22=50) sorts above Phase 1 (2+3=5).
    phases_in_order = [r["phase"] for r in rollup]
    assert phases_in_order == [8, 9, 1]
    # Representative desc is the modal one for that phase number.
    assert rollup[0]["desc"] == "Launching Nav2"


def test_format_text_no_spans_message():
    out = format_text([])
    assert "No phase boundaries found" in out
    assert "-v" in out


def test_format_text_contains_tables_and_top_sink():
    out = format_text(parse_log(_two_seed_log()))
    assert "=== s1" in out and "=== s2" in out
    assert "Suite rollup" in out
    assert "TOP SINK: Phase 8" in out
    assert "Launching Nav2" in out


def test_format_text_marks_cleanup_bounded():
    log = [
        _phase("12:00:00", "s1", 1, "Validating seed"),
        _phase("12:00:02", "s1", 18, "Cleanup"),
        _line("12:00:07", "[s1] Stopping actor driver"),
    ]
    out = format_text(parse_log(log))
    # The cleanup-bounded final phase renders with the "~" approximate marker.
    assert "~5s" in out


def test_format_text_run_label_only_when_repeated():
    single = format_text(
        parse_log(
            [
                _phase("12:00:00", "s1", 1, "Validating seed"),
                _phase("12:00:02", "s1", 2, "Generating world"),
                _line("12:00:03", "[s1] done"),
            ]
        )
    )
    assert "(run 1)" not in single

    repeated = format_text(
        parse_log(
            [
                _phase("12:00:00", "s", 1, "Validating seed"),
                _phase("12:00:02", "s", 18, "Cleanup"),
                _line("12:00:03", "[s] done"),
                _phase("12:01:00", "s", 1, "Validating seed"),
                _phase("12:01:02", "s", 18, "Cleanup"),
                _line("12:01:03", "[s] done"),
            ]
        )
    )
    assert "(run 1)" in repeated and "(run 2)" in repeated


def test_format_text_top_limits_rollup():
    out = format_text(parse_log(_two_seed_log()), top=1)
    assert "more phase(s) omitted (--top 1)" in out


def test_build_json_shape():
    doc = build_json(parse_log(_two_seed_log()))
    assert doc["seeds"] == ["s1", "s2"]
    assert doc["run_count"] == 2
    assert doc["suite_total_s"] == sum(r["total_s"] for r in doc["runs"])
    # Rollup is sorted by total descending.
    totals = [r["total_s"] for r in doc["rollup"]]
    assert totals == sorted(totals, reverse=True)
    s1 = next(r for r in doc["runs"] if r["seed"] == "s1")
    assert [p["phase"] for p in s1["phases"]] == [1, 8, 9]
    assert s1["phases"][-1]["cleanup_bounded"] is True


def test_build_json_top_truncates_rollup():
    doc = build_json(parse_log(_two_seed_log()), top=1)
    assert len(doc["rollup"]) == 1
    assert doc["rollup"][0]["phase"] == 8


def test_main_reads_file_and_exits_zero(tmp_path, capsys):
    log_path = tmp_path / "run.log"
    log_path.write_text("\n".join(_two_seed_log()), encoding="utf-8")
    rc = main([str(log_path)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Suite rollup" in captured
    assert "TOP SINK" in captured


def test_main_json_flag(tmp_path, capsys):
    log_path = tmp_path / "run.log"
    log_path.write_text("\n".join(_two_seed_log()), encoding="utf-8")
    rc = main([str(log_path), "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["seeds"] == ["s1", "s2"]


def test_main_reads_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(_two_seed_log())))
    rc = main([])
    assert rc == 0
    assert "Suite rollup" in capsys.readouterr().out


def test_main_missing_file_returns_two(capsys):
    rc = main(["/no/such/run.log"])
    assert rc == 2
    assert "cannot read log" in capsys.readouterr().err
