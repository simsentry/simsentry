# SPDX-License-Identifier: MIT
"""Tests for the repeated-run scenario sweep harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from simsentry.tools.host_sweep import (
    DEFAULT_ORPHAN_PATTERNS,
    aggregate_results,
    build_run_command,
    compare_determinism,
    compute_flip_stats,
    daemon_reset_command,
    format_determinism,
    main,
    orphan_kill_command,
    read_suite_report,
)


def _write_result(raw_dir: Path, seed: str, run_n: int, payload: dict) -> None:
    bundle = raw_dir / f"{seed}_run{run_n}" / "replays" / seed
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def _suite_payload(seed: str, *, status="passed", goal=True, gates=None, **metrics) -> dict:
    """A result.json payload for a single seed in a `--report` tree."""
    verdicts = [
        {"gate_name": name, "status": st, "expected": "", "actual": "", "message": ""}
        for name, st in (gates or {}).items()
    ]
    return {
        "seed_id": seed,
        "status": status,
        "goal_reached": goal,
        "gate_evaluation": {"verdicts": verdicts} if gates is not None else None,
        "metrics": metrics,
    }


def _write_suite_result(report_dir: Path, payload: dict) -> None:
    """Write one seed's result.json under a `simsentry run --report` tree."""
    bundle = report_dir / "replays" / payload["seed_id"]
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "result.json").write_text(json.dumps(payload), encoding="utf-8")


def test_build_run_command_isaac_prepends_bridge_env():
    cmd = build_run_command(
        "/seeds/wh_nav_bas_001.yaml",
        "/out/wh_nav_bas_001_run1",
        engine="isaac",
        timeout=400,
        ros_setup="/ros/setup.bash",
        isaac_bridge_root="/bridge/root",
        log_path="/out/run.log",
    )
    assert "source /ros/setup.bash" in cmd
    assert "export RMW_IMPLEMENTATION=rmw_fastrtps_cpp" in cmd
    # Prepend, not overwrite: the prior value must survive in the export.
    assert "LD_LIBRARY_PATH=/bridge/root/lib:${LD_LIBRARY_PATH:-}" in cmd
    assert "PYTHONPATH=/bridge/root/rclpy:${PYTHONPATH:-}" in cmd
    assert "run --engine isaac" in cmd
    assert "--seed /seeds/wh_nav_bas_001.yaml" in cmd
    assert "--report /out/wh_nav_bas_001_run1" in cmd
    assert "--timeout 400" in cmd
    assert "> /out/run.log 2>&1" in cmd


def test_build_run_command_trailing_slash_on_bridge_root():
    cmd = build_run_command(
        "/seeds/s.yaml",
        "/out/r",
        engine="isaac",
        timeout=10,
        isaac_bridge_root="/bridge/root/",
    )
    assert "LD_LIBRARY_PATH=/bridge/root/lib:" in cmd
    assert "/bridge/root//lib" not in cmd


def test_build_run_command_gazebo_has_no_bridge_env():
    # The bridge env is isaac-only even when a bridge root is supplied.
    cmd = build_run_command(
        "/seeds/s.yaml",
        "/out/r",
        engine="gazebo",
        timeout=120,
        isaac_bridge_root="/bridge/root",
    )
    assert "RMW_IMPLEMENTATION" not in cmd
    assert "LD_LIBRARY_PATH" not in cmd
    assert "PYTHONPATH" not in cmd
    assert "run --engine gazebo" in cmd


def test_build_run_command_isaac_without_bridge_root_omits_env():
    cmd = build_run_command("/seeds/s.yaml", "/out/r", engine="isaac", timeout=120)
    assert "RMW_IMPLEMENTATION" not in cmd
    assert "LD_LIBRARY_PATH" not in cmd


def test_build_run_command_launcher_inserted_verbatim():
    cmd = build_run_command(
        "/seeds/s.yaml",
        "/out/r",
        engine="gazebo",
        timeout=30,
        launcher="/py/python.sh /bin/simsentry",
    )
    assert cmd.startswith("/py/python.sh /bin/simsentry run --engine gazebo")


def test_build_run_command_no_log_redirect_when_unset():
    cmd = build_run_command("/seeds/s.yaml", "/out/r", engine="gazebo", timeout=5)
    assert "2>&1" not in cmd


def test_daemon_reset_command_clears_bridge_env_first():
    cmd = daemon_reset_command("/ros/setup.bash")
    assert cmd.index("unset PYTHONPATH LD_LIBRARY_PATH RMW_IMPLEMENTATION") < cmd.index(
        "source /ros/setup.bash"
    )
    assert "ros2 daemon stop" in cmd
    assert "ros2 daemon start" in cmd


def test_daemon_reset_command_noop_without_setup():
    assert daemon_reset_command(None) == "true"


def test_orphan_kill_command_uses_bracket_class_patterns():
    cmd = orphan_kill_command()
    # Bracket-classing the first char keeps the command from matching itself.
    assert "nav2[_]container" in cmd
    assert "pointcloud[_]to[_]laserscan" in cmd
    assert cmd.count("pkill -9 -f") == len(DEFAULT_ORPHAN_PATTERNS)
    assert "|| true" in cmd


def test_aggregate_results_maps_runs_and_flags_missing(tmp_path):
    _write_result(
        tmp_path,
        "wh_nav_bas_001",
        1,
        {
            "status": "passed",
            "nav_status": "succeeded",
            "goal_reached": True,
            "engine": "isaac",
            "duration_s": 130.0,
            "metrics": {
                "min_clearance_m": 0.4,
                "max_speed_mps": 0.51,
                "collision_count": 0,
            },
        },
    )
    # A run dir with no replay bundle (process crashed before save).
    (tmp_path / "wh_nav_bas_001_run2").mkdir()
    # A non-matching directory is ignored.
    (tmp_path / "scratch").mkdir()

    agg = aggregate_results(tmp_path)
    assert set(agg) == {"wh_nav_bas_001"}
    assert agg["wh_nav_bas_001"]["run_1"]["status"] == "passed"
    assert agg["wh_nav_bas_001"]["run_1"]["engine"] == "isaac"
    assert agg["wh_nav_bas_001"]["run_1"]["collision_count"] == 0
    assert agg["wh_nav_bas_001"]["run_2"]["missing"] is True


def test_compute_flip_stats_pairwise_and_goal_rates():
    agg = {
        "wh_nav_bas_001": {
            "run_1": {"status": "passed", "goal_reached": True},
            "run_2": {"status": "passed", "goal_reached": True},
            "run_3": {"status": "failed", "goal_reached": False},
        },
        "wh_nav_bas_002": {
            "run_1": {"status": "passed", "goal_reached": True},
            "run_2": {"status": "passed", "goal_reached": True},
            "run_3": {"status": "passed", "goal_reached": True},
        },
    }
    stats = compute_flip_stats(agg)
    s1 = stats["per_seed"]["wh_nav_bas_001"]
    assert s1["pairwise_flips"] == 2
    assert s1["pairwise_pairs"] == 3
    assert s1["goal_reached_count"] == 2
    assert s1["distinct_verdicts"] == ["failed", "passed"]

    s2 = stats["per_seed"]["wh_nav_bas_002"]
    assert s2["pairwise_flips"] == 0
    assert s2["goal_reached_count"] == 3

    overall = stats["overall"]
    assert overall["total_pairwise_flips"] == 2
    assert overall["total_pairwise_pairs"] == 6
    assert overall["pairwise_flip_rate"] == 2 / 6
    assert overall["total_goal_reached"] == 5
    assert overall["goal_reach_rate"] == 5 / 6


def test_compute_flip_stats_empty():
    stats = compute_flip_stats({})
    assert stats["overall"]["pairwise_flip_rate"] is None
    assert stats["overall"]["goal_reach_rate"] is None


def test_main_aggregate_then_flip_stats_roundtrip(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    for run_n, status, goal in [(1, "passed", True), (2, "failed", False)]:
        _write_result(
            raw,
            "wh_nav_bas_001",
            run_n,
            {"status": status, "goal_reached": goal, "metrics": {}},
        )
    agg_json = tmp_path / "agg.json"
    assert main(["aggregate", str(raw), str(agg_json)]) == 0
    assert agg_json.is_file()

    flip_json = tmp_path / "flip.json"
    assert main(["flip-stats", str(agg_json), str(flip_json)]) == 0
    stats = json.loads(flip_json.read_text())
    assert stats["per_seed"]["wh_nav_bas_001"]["pairwise_flips"] == 1


def test_main_aggregate_missing_dir_returns_error(tmp_path):
    assert main(["aggregate", str(tmp_path / "nope"), str(tmp_path / "o.json")]) == 2


def test_read_suite_report_extracts_signatures(tmp_path):
    report = tmp_path / "seq"
    _write_suite_result(
        report,
        _suite_payload(
            "wh_nav_bas_001",
            gates={"collisions": "passed", "goal_reached": "passed"},
            min_clearance_m=0.42,
        ),
    )
    _write_suite_result(
        report,
        _suite_payload(
            "wh_nav_bas_006", status="failed", goal=False, gates={"collisions": "failed"}
        ),
    )
    sigs = read_suite_report(report)
    assert set(sigs) == {"wh_nav_bas_001", "wh_nav_bas_006"}
    assert sigs["wh_nav_bas_001"]["overall"] == "passed"
    assert sigs["wh_nav_bas_001"]["gates"] == {
        "collisions": "passed",
        "goal_reached": "passed",
    }
    # The float metric must not leak into the verdict signature.
    assert "min_clearance_m" not in json.dumps(sigs["wh_nav_bas_001"])


def test_read_suite_report_no_replays_dir_is_empty(tmp_path):
    assert read_suite_report(tmp_path / "missing") == {}


def test_compare_determinism_identical_runs_agree():
    sig = {
        "wh_nav_bas_001": {
            "overall": "passed",
            "goal_reached": True,
            "gates": {"collisions": "passed"},
        }
    }
    result = compare_determinism({"seq1": dict(sig), "seq2": dict(sig), "par1": dict(sig)})
    assert result["identical"] is True
    assert result["drift_seeds"] == []
    assert result["per_seed"]["wh_nav_bas_001"]["agree"] is True
    assert result["per_seed"]["wh_nav_bas_001"]["n_runs"] == 3


def test_compare_determinism_same_verdict_different_measurements_no_drift():
    # The signature already excludes metrics, so two runs that measured
    # slightly different clearances but reached the same gate verdicts must
    # be treated as identical; concurrency may change a float, not a verdict.
    sig_a = {"overall": "passed", "goal_reached": True, "gates": {"min_clearance_m": "passed"}}
    sig_b = {"overall": "passed", "goal_reached": True, "gates": {"min_clearance_m": "passed"}}
    result = compare_determinism(
        {"seq1": {"wh_nav_bas_001": sig_a}, "par1": {"wh_nav_bas_001": sig_b}}
    )
    assert result["identical"] is True


def test_compare_determinism_flipped_gate_is_drift():
    result = compare_determinism(
        {
            "seq1": {
                "wh_nav_bas_001": {
                    "overall": "passed",
                    "goal_reached": True,
                    "gates": {"min_clearance_m": "passed"},
                }
            },
            "par1": {
                "wh_nav_bas_001": {
                    "overall": "failed",
                    "goal_reached": True,
                    "gates": {"min_clearance_m": "failed"},
                }
            },
        }
    )
    assert result["identical"] is False
    assert result["drift_seeds"] == ["wh_nav_bas_001"]
    diff = result["per_seed"]["wh_nav_bas_001"]["diff"]
    assert diff["overall"] == ["failed", "passed"]
    assert diff["gates"]["min_clearance_m"] == ["failed", "passed"]
    # The drift report names which labels held which signature.
    grouped_labels = {
        tuple(g["labels"]) for g in result["per_seed"]["wh_nav_bas_001"]["signatures"]
    }
    assert grouped_labels == {("seq1",), ("par1",)}


def test_compare_determinism_missing_seed_is_drift():
    full = {
        "wh_nav_bas_001": {"overall": "passed", "goal_reached": True, "gates": {}},
        "wh_nav_bas_006": {"overall": "passed", "goal_reached": True, "gates": {}},
    }
    partial = {"wh_nav_bas_001": dict(full["wh_nav_bas_001"])}
    result = compare_determinism({"seq1": full, "par1": partial})
    assert result["identical"] is False
    assert result["drift_seeds"] == ["wh_nav_bas_006"]
    assert result["per_seed"]["wh_nav_bas_006"]["missing_in"] == ["par1"]
    assert result["per_seed"]["wh_nav_bas_001"]["agree"] is True


def test_format_determinism_identical_and_drift_text():
    identical = compare_determinism(
        {
            "seq1": {"s": {"overall": "passed", "goal_reached": True, "gates": {}}},
            "par1": {"s": {"overall": "passed", "goal_reached": True, "gates": {}}},
        }
    )
    text = format_determinism(identical)
    assert "RESULT: IDENTICAL" in text
    assert "OK    s:" in text

    drift = compare_determinism(
        {
            "seq1": {"s": {"overall": "passed", "goal_reached": True, "gates": {}}},
            "par1": {"s": {"overall": "failed", "goal_reached": False, "gates": {}}},
        }
    )
    text = format_determinism(drift)
    assert "RESULT: DRIFT in 1 seed(s): s" in text
    assert "DRIFT s:" in text


def test_main_determinism_exit_codes(tmp_path):
    seq = tmp_path / "seq1"
    par = tmp_path / "par1"
    _write_suite_result(seq, _suite_payload("wh_nav_bas_001", gates={"collisions": "passed"}))
    _write_suite_result(par, _suite_payload("wh_nav_bas_001", gates={"collisions": "passed"}))
    # Identical → exit 0.
    assert main(["determinism", "--report", f"seq1={seq}", "--report", f"par1={par}"]) == 0

    # Flip one gate in the parallel run → exit 1.
    _write_suite_result(
        par, _suite_payload("wh_nav_bas_001", status="failed", gates={"collisions": "failed"})
    )
    assert main(["determinism", "--report", f"seq1={seq}", "--report", f"par1={par}"]) == 1


def test_main_determinism_requires_two_runs(tmp_path):
    report = tmp_path / "seq1"
    _write_suite_result(report, _suite_payload("wh_nav_bas_001", gates={}))
    assert main(["determinism", "--report", f"seq1={report}"]) == 2


def test_main_determinism_duplicate_label_errors(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _write_suite_result(a, _suite_payload("wh_nav_bas_001", gates={}))
    _write_suite_result(b, _suite_payload("wh_nav_bas_001", gates={}))
    assert main(["determinism", "--report", f"seq={a}", "--report", f"seq={b}"]) == 2


def test_main_determinism_no_bundles_errors(tmp_path):
    assert (
        main(
            [
                "determinism",
                "--report",
                f"seq1={tmp_path / 'empty1'}",
                "--report",
                f"par1={tmp_path / 'empty2'}",
            ]
        )
        == 2
    )


def test_main_determinism_label_defaults_to_dir_name(tmp_path):
    # A bare DIR (no LABEL=) uses the directory's basename as its label.
    seq = tmp_path / "run_seq"
    par = tmp_path / "run_par"
    _write_suite_result(seq, _suite_payload("wh_nav_bas_001", gates={}))
    _write_suite_result(par, _suite_payload("wh_nav_bas_001", gates={}))
    assert main(["determinism", "--report", str(seq), "--report", str(par)]) == 0


def test_verdict_signature_imports_with_stdlib_only():
    # `run` executes on a simulation host under a plain system interpreter
    # where third-party packages may be absent. -I -S leaves only the stdlib
    # plus the inserted package root on sys.path, so this fails as soon as
    # simsentry/__init__.py or verdict_signature gains a non-stdlib import.
    package_root = Path(__file__).resolve().parents[1]
    code = f"import sys; sys.path.insert(0, {str(package_root)!r}); "
    code += "import simsentry.verdict_signature"
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_host_sweep_runs_by_path_under_bare_interpreter():
    # The documented host invocation: the script run by path under a plain
    # interpreter with no package installed. The import fallback must locate
    # the package root on its own, with the whole import chain stdlib only.
    script = Path(__file__).resolve().parents[1] / "simsentry" / "tools" / "host_sweep.py"
    proc = subprocess.run(
        [sys.executable, "-I", "-S", str(script), "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
