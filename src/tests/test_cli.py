# SPDX-License-Identifier: MIT
"""Tests for simsentry.cli: dry-run paths only (no real Gazebo / Nav2).

Covers CLI option wiring for ``--suite`` (single and multiple), ``--seed``,
and the ``report --format`` dispatch. Scenario execution itself is out of
scope here: the runner tests and the Docker integration suite cover it.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
import textwrap
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

import simsentry.cli as _cli
import simsentry.pip_line as pip_line
from simsentry.cli import _resolve_suite_dir, main
from simsentry.reports.generate import LEFT_OUT_FILENAME, load_left_out_results
from simsentry.reports.replay import load_suite_names
from simsentry.scenarios.loader import (
    BUILTIN_SEEDS_DIR,
    LIMITS_SEEDS_DIR,
    load_suites,
    reset_schema,
    set_schema_path,
)
import simsentry.scenarios.loader as _loader_mod


SCHEMA_PATH = (
    Path(_loader_mod.__file__).resolve().parent / "schema" / "scenario_seed_v1.schema.json"
)


@pytest.fixture(autouse=True)
def _point_schema() -> None:
    reset_schema()
    set_schema_path(SCHEMA_PATH)
    yield
    reset_schema()


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A run given no --report writes output/ into the working directory.
    monkeypatch.chdir(tmp_path)


def _seed_yaml(seed_id: str) -> str:
    """Return a minimal, schema-valid seed YAML with the given id."""
    return textwrap.dedent(f"""\
        id: {seed_id}
        pack: warehouse_nav_v1
        seed: 100000001
        layout:
          archetype: wide_industrial
          aisle_width_m: 3.0
          shelf_height_m: 2.0
          num_aisles: 4
        actors:
          robot:
            start: {{x: 0.0, y: 0.0, yaw: 0.0}}
            goal:  {{x: 0.0, y: -12.0, yaw: 0.0}}
        constraints:
          max_runtime_s: 60
        gates:
          goal_reached: true
        tags: [basic]
    """)


def _write_suite(dir_path: Path, seed_ids: list[str]) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    for sid in seed_ids:
        (dir_path / f"{sid}.yaml").write_text(_seed_yaml(sid), encoding="utf-8")
    return dir_path


# A present simsentry.yaml must name the robot under test, so precedence
# tests that load a config for some *other* setting append this to stay valid.
_ROBOT_BLOCK = "robot:\n  model: turtlebot3_waffle\n"


def _write_config(path: Path, body: str) -> Path:
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def _write_bundle(
    report_dir: Path,
    seed_id: str,
    engine: str | None,
    robot_model: str | None = None,
) -> Path:
    """Write a minimal replay bundle (seed.yaml + result.json + metadata.json).

    *engine* and *robot_model* are left out of ``result.json`` when ``None``,
    which simulates a result recorded without that information.
    """
    bundle = report_dir / "replays" / seed_id
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "seed.yaml").write_text(_seed_yaml(seed_id), encoding="utf-8")

    result: dict = {"seed_id": seed_id, "status": "passed"}
    if engine is not None:
        result["engine"] = engine
    if robot_model is not None:
        result["robot_model"] = robot_model
    meta = _bundle_metadata(seed_id, engine=engine or "gazebo", robot_model=robot_model)
    (bundle / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (bundle / "metadata.json").write_text(meta.model_dump_json(), encoding="utf-8")
    return bundle


def _bundle_metadata(
    seed_id: str,
    *,
    engine: str = "gazebo",
    robot_model: str | None = None,
    timestamp: str = "2026-01-01T00:00:00+00:00",
):
    from simsentry.reports.replay import BundleMetadata

    return BundleMetadata(
        simsentry_version="0.1.0",
        simsentry_pro_version=None,
        image_build=None,
        timestamp=timestamp,
        seed_id=seed_id,
        status="passed",
        engine=engine,
        robot_model=robot_model,
        ros_domain_id=None,
        scan_source=None,
        scan_band=None,
        duration_s=0.0,
        phases_completed=[],
        behavior_tree=None,
    )


class TestRunWithoutRos2:
    """A run on a host with no ``ros2`` on PATH names the two ways to get one."""

    def test_the_hint_points_at_the_dev_container_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: None)
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "80"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(tmp_path / "out")]
        )

        assert result.exit_code == 1, result.output
        assert "ROS 2 not found on PATH." in result.output
        assert "https://simsentry.io/docs/install/#in-the-dev-container" in result.output
        assert "docker compose" not in result.output


class TestRunLeftOutSeeds:
    """A suite file that does not load is named in both reports, and the run exits non-zero."""

    _BAD = "id: wh_nav_bas_901\npack: warehouse_nav_v1\n"

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch, ran: list) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult as _Result

        def _run_suite(**kw):
            ran.extend(s.id for s in kw["seeds"])
            return [_Result(seed_id=s.id, status="passed") for s in kw["seeds"]]

        monkeypatch.setattr(_cli_mod, "run_suite", _run_suite)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")

    def test_a_left_out_file_is_named_in_both_reports(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran: list = []
        self._stub_execution(monkeypatch, ran)
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        (suite / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")
        out = tmp_path / "out"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(out)]
        )

        assert result.exit_code == 1, result.output
        assert ran == ["wh_nav_bas_001"]
        assert "1 seed file did not load and will not run" in result.output
        summary = (out / "summary.md").read_text(encoding="utf-8")
        assert "SimSentry: 1 of 2 scenarios passed (1 error)" in summary
        assert (
            "| wh_nav_bas_901 | error | wh_nav_bas_901.yaml did not load, so the suite did not run it."
        ) in summary
        assert "failed schema validation: (root): 'seed' is a required property" in summary
        assert "replays/wh_nav_bas_901" not in summary
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert '<testcase name="wh_nav_bas_901"' in xml
        assert 'type="ConfigError"' in xml
        assert "replays/wh_nav_bas_901" not in xml

    def test_a_suite_of_left_out_files_writes_the_reports_and_runs_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran: list = []
        self._stub_execution(monkeypatch, ran)
        suite = tmp_path / "a"
        suite.mkdir()
        (suite / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")
        out = tmp_path / "out"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(out)]
        )

        assert result.exit_code == 1, result.output
        assert ran == []
        assert "wh_nav_bas_901" in (out / "summary.md").read_text(encoding="utf-8")
        assert 'type="ConfigError"' in (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert [r.seed_id for r in load_left_out_results(out / "replays")] == ["wh_nav_bas_901"]
        assert load_suite_names(out / "replays") == [str(suite)]

    def test_a_dry_run_of_left_out_files_writes_no_report(self, tmp_path: Path) -> None:
        suite = tmp_path / "a"
        suite.mkdir()
        (suite / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")
        out = tmp_path / "out"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(out), "--dry-run"]
        )

        assert result.exit_code == 1, result.output
        assert not out.exists()

    def test_a_report_rebuilt_from_the_folder_names_the_left_out_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._stub_execution(monkeypatch, [])
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        (suite / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")
        out = tmp_path / "out"
        runner = CliRunner(env={"COLUMNS": "200"})
        runner.invoke(main, ["run", "--suite", str(suite), "--report", str(out)])
        (out / "summary.md").unlink()

        result = runner.invoke(main, ["report", "--input", str(out), "--format", "markdown"])

        assert result.exit_code == 0, result.output
        summary = (out / "summary.md").read_text(encoding="utf-8")
        assert (
            "| wh_nav_bas_901 | error | wh_nav_bas_901.yaml did not load, so the suite did not run it."
        ) in summary

    def test_a_later_run_that_leaves_nothing_out_removes_the_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._stub_execution(monkeypatch, [])
        with_bad = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        (with_bad / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")
        clean = _write_suite(tmp_path / "b", ["wh_nav_bas_001"])
        out = tmp_path / "out"
        runner = CliRunner(env={"COLUMNS": "200"})
        runner.invoke(main, ["run", "--suite", str(with_bad), "--report", str(out)])
        assert (out / "replays" / LEFT_OUT_FILENAME).is_file()

        result = runner.invoke(main, ["run", "--suite", str(clean), "--report", str(out)])

        assert result.exit_code == 0, result.output
        assert not (out / "replays" / LEFT_OUT_FILENAME).exists()

    def test_a_dry_run_with_a_left_out_file_exits_non_zero(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        (suite / "wh_nav_bas_901.yaml").write_text(self._BAD, encoding="utf-8")

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--dry-run"]
        )

        assert result.exit_code == 1, result.output
        assert "wh_nav_bas_901.yaml" in result.output


class TestRunMultiSuite:
    def test_multi_suite_merges_seed_lists(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001", "wh_nav_bas_002"])
        dir_b = _write_suite(tmp_path / "b", ["wh_nav_adv_003"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--suite", str(dir_b), "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_001" in result.output
        assert "wh_nav_bas_002" in result.output
        assert "wh_nav_adv_003" in result.output

    def test_multi_suite_collision_errors(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        dir_b = _write_suite(tmp_path / "b", ["wh_nav_bas_001"])

        runner = CliRunner()
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--suite", str(dir_b), "--dry-run"],
        )

        assert result.exit_code != 0
        assert "Seed id collision" in result.output
        assert "wh_nav_bas_001" in result.output

    def test_single_suite_unchanged(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001", "wh_nav_bas_002"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_001" in result.output
        assert "wh_nav_bas_002" in result.output

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        return captured

    def test_suite_names_reach_run_suite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The --suite values feed the sidecar (and the summary metadata line)."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        dir_b = _write_suite(tmp_path / "b", ["wh_nav_adv_003"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--suite",
                str(dir_b),
                "--report",
                str(tmp_path / "out"),
            ],
        )

        assert captured.get("suite_names") == [str(dir_a), str(dir_b)], result.output

    def test_seed_run_passes_no_suite_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--seed",
                str(dir_a / "wh_nav_bas_001.yaml"),
                "--report",
                str(tmp_path / "out"),
            ],
        )

        assert "suite_names" in captured, result.output
        assert captured["suite_names"] is None, result.output

    def test_suite_and_seed_mutually_exclusive(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        seed_file = dir_a / "wh_nav_bas_001.yaml"

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--seed",
                str(seed_file),
                "--dry-run",
            ],
        )

        assert result.exit_code != 0
        assert "not both" in result.output


class TestRunEmptySelection:
    """A filter that selects no seed fails the run, so a CI typo cannot pass with nothing run."""

    def test_a_tag_that_matches_nothing_exits_1_and_names_the_filter(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        report_dir = tmp_path / "reports"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--tags",
                "no_such_tag_typo",
                "--report",
                str(report_dir),
            ],
        )

        assert result.exit_code == 1
        assert (
            f"No scenarios matched --suite {suite} --tags no_such_tag_typo. Nothing was run."
            in " ".join(result.output.split())
        )
        assert not report_dir.exists()

    def test_a_dry_run_that_selects_nothing_exits_1(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--tags", "nope", "--dry-run"]
        )

        assert result.exit_code == 1
        assert "Dry-run mode" not in result.output

    def test_a_bracketed_folder_name_prints_in_full(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "seeds[v2]", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--tags", "nope", "--dry-run"]
        )

        assert result.exit_code == 1
        assert f"No scenarios matched --suite {suite} --tags nope." in " ".join(
            result.output.split()
        )


class TestValidateEmptySelection:
    """A folder with no seed file fails validation, so a CI typo cannot pass with nothing checked."""

    def test_an_empty_folder_exits_1_and_names_it(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["validate", "--suite", str(empty)])

        assert result.exit_code == 1
        assert f"No YAML files found in --suite {empty}. Nothing was validated." in " ".join(
            result.output.split()
        )

    def test_a_folder_without_a_yaml_file_exits_1(self, tmp_path: Path) -> None:
        folder = tmp_path / "json_only"
        folder.mkdir()
        (folder / "wh_nav_bas_001.json").write_text("{}", encoding="utf-8")

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["validate", "--suite", str(folder)]
        )

        assert result.exit_code == 1
        assert "Nothing was validated." in result.output

    def test_a_bracketed_folder_name_prints_in_full(self, tmp_path: Path) -> None:
        empty = tmp_path / "seeds[v2]"
        empty.mkdir()

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["validate", "--suite", str(empty)])

        assert result.exit_code == 1
        assert f"No YAML files found in --suite {empty}." in " ".join(result.output.split())

    def test_a_folder_name_holding_a_closing_tag_prints_in_full(self, tmp_path: Path) -> None:
        empty = tmp_path / "[" / "red]"
        empty.mkdir(parents=True)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["validate", "--suite", str(empty)])

        assert result.exit_code == 1
        assert f"No YAML files found in --suite {empty}." in " ".join(result.output.split())

    def test_an_empty_folder_beside_a_full_one_validates_the_full_one(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        full = _write_suite(tmp_path / "full", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["validate", "--suite", str(empty), "--suite", str(full)]
        )

        assert result.exit_code == 0, result.output
        assert "1/1 seeds valid" in result.output


class TestValidateMultiSuite:
    def test_multi_suite_iterates_all_dirs(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        dir_b = _write_suite(tmp_path / "b", ["wh_nav_adv_003"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["validate", "--suite", str(dir_a), "--suite", str(dir_b)],
        )

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_001" in result.output
        assert "wh_nav_adv_003" in result.output

    def test_single_suite_unchanged(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--suite", str(dir_a)])

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_001" in result.output

    def test_the_same_suite_twice_fails_with_the_message_run_prints(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001", "wh_nav_bas_002"])
        args = ["--suite", str(dir_a), "--suite", str(dir_a)]

        runner = CliRunner(env={"COLUMNS": "200"})
        validated = runner.invoke(main, ["validate", *args])
        ran = runner.invoke(main, ["run", *args, "--dry-run"])

        expected = (
            f"Error loading seeds: Seed id collision: wh_nav_bas_001 present in both "
            f"{dir_a} and {dir_a}"
        )
        assert validated.exit_code == 1, validated.output
        assert ran.exit_code == 1, ran.output
        assert expected in " ".join(validated.output.split())
        assert expected in " ".join(ran.output.split())

    def test_two_files_with_one_id_in_one_folder_fail(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        (dir_a / "copy.yaml").write_text(_seed_yaml("wh_nav_bas_001"), encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--suite", str(dir_a)])

        assert result.exit_code == 1, result.output
        assert "Seed id collision: wh_nav_bas_001" in result.output

    def test_file_names_that_sort_unlike_ids_name_one_collision(self, tmp_path: Path) -> None:
        dir_a = tmp_path / "a"
        dir_a.mkdir()
        for name, seed_id in [("a", "002"), ("b", "001"), ("c", "002"), ("d", "001")]:
            (dir_a / f"{name}.yaml").write_text(_seed_yaml(f"wh_nav_bas_{seed_id}"), "utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        validated = runner.invoke(main, ["validate", "--suite", str(dir_a)])
        ran = runner.invoke(main, ["run", "--suite", str(dir_a), "--dry-run"])

        expected = f"Seed id collision: wh_nav_bas_001 present in both {dir_a} and {dir_a}"
        assert expected in " ".join(validated.output.split())
        assert expected in " ".join(ran.output.split())


class TestBuiltinStarterSuite:
    def test_resolve_starter_points_at_bundled_seeds(self) -> None:
        resolved = _resolve_suite_dir("starter")
        assert resolved == BUILTIN_SEEDS_DIR
        assert resolved.is_dir()
        assert len(sorted(resolved.glob("*.yaml"))) == 18

    def test_non_builtin_value_treated_as_path(self, tmp_path: Path) -> None:
        # A name that is not a builtin stays a literal filesystem path.
        assert _resolve_suite_dir(str(tmp_path)) == tmp_path

    def test_load_suites_loads_the_bundled_library(self) -> None:
        seeds = load_suites([BUILTIN_SEEDS_DIR]).seeds
        assert len(seeds) == 18
        assert all(s.id.startswith("wh_nav_bas_") for s in seeds)

    def test_validate_starter_via_cli(self) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--suite", "starter"])

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_001" in result.output


class TestBuiltinLimitsSuite:
    def test_resolve_limits_points_at_bundled_seeds(self) -> None:
        resolved = _resolve_suite_dir("limits")
        assert resolved == LIMITS_SEEDS_DIR
        assert resolved.is_dir()
        assert len(sorted(resolved.glob("*.yaml"))) == 1

    def test_starter_and_limits_merge_without_collision(self) -> None:
        seeds = load_suites([BUILTIN_SEEDS_DIR, LIMITS_SEEDS_DIR]).seeds
        assert len(seeds) == 19
        assert "wh_nav_bas_017" in {s.id for s in seeds}

    def test_validate_limits_via_cli(self) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--suite", "limits"])

        assert result.exit_code == 0, result.output
        assert "wh_nav_bas_017" in result.output


_COHERENCE_FAIL_SEED = textwrap.dedent("""\
    id: wh_nav_bas_901
    pack: warehouse_nav_v1
    seed: 100000901
    layout:
      archetype: tight_aisle
      aisle_width_m: 1.7
      shelf_height_m: 5.0
      num_aisles: 6
    actors:
      robot:
        start: {x: -8.0, y: 0.0, yaw: 0.0}
        goal:  {x: 4.0, y: 2.1, yaw: 0.0}
    constraints:
      max_runtime_s: 60
    gates:
      goal_reached: true
    tags: [basic]
""")

_COHERENCE_WARN_SEED = textwrap.dedent("""\
    id: wh_nav_bas_902
    pack: warehouse_nav_v1
    seed: 100000902
    layout:
      archetype: tight_aisle
      aisle_width_m: 1.7
      shelf_height_m: 5.0
      num_aisles: 6
      forbidden_zones:
        - {x_min: -2.0, x_max: 0.0, y_min: 7.0, y_max: 8.0, label: far_corner}
    actors:
      robot:
        start: {x: -4.0, y: 2.1, yaw: 0.0}
        goal:  {x: 4.0, y: 2.1, yaw: 0.0}
    constraints:
      max_runtime_s: 60
    gates:
      goal_reached: true
    tags: [basic]
""")


class TestValidateCoherenceLevel:
    """CLI wiring for the coherence level of ``validate``.

    The heuristics themselves are covered by the seed-preview tests.
    """

    def test_coherence_fail_seed_fails_validate(self, tmp_path: Path) -> None:
        """A start pose inside a shelf fails the coherence level.

        The command exits 1, the Coherence column shows a cross, and the finding
        appears in the error details.
        """
        seed_file = tmp_path / "wh_nav_bas_901.yaml"
        seed_file.write_text(_COHERENCE_FAIL_SEED, encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(seed_file)])

        assert result.exit_code == 1, result.output
        row = next(line for line in result.output.splitlines() if "wh_nav_bas_901" in line)
        assert "✗" in row and "FAIL" in row
        assert "Error details" in result.output
        assert "start pose" in result.output

    def test_a_smaller_robot_is_checked_against_its_own_radius(self, tmp_path: Path) -> None:
        """A start 0.20 m from a shelf face fails the waffle and passes a burger on its own params."""
        seed_file = tmp_path / "wh_nav_bas_903.yaml"
        seed_file.write_text(
            _COHERENCE_FAIL_SEED.replace("wh_nav_bas_901", "wh_nav_bas_903").replace(
                "{x: -8.0, y: 0.0, yaw: 0.0}", "{x: -8.0, y: 1.45, yaw: 0.0}"
            ),
            encoding="utf-8",
        )
        params = tmp_path / "nav2_params.yaml"
        params.write_text("amcl:\n  ros__parameters:\n    alpha1: 0.2\n", encoding="utf-8")
        cfg = _write_config(tmp_path / "own_params.yaml", f"navigation:\n  nav2_params: {params}\n")
        runner = CliRunner(env={"COLUMNS": "200"})

        waffle = runner.invoke(main, ["validate", "--seed", str(seed_file)])
        burger = runner.invoke(
            main,
            ["validate", "--seed", str(seed_file), "--robot", "turtlebot3_burger"]
            + ["--config", str(cfg)],
        )
        tuned_burger = runner.invoke(
            main, ["validate", "--seed", str(seed_file), "--robot", "turtlebot3_burger"]
        )

        assert waffle.exit_code == 1, waffle.output
        assert "clearance at start (0.20 m) is below the robot's planning radius (0.28 m)" in (
            waffle.output
        )
        assert burger.exit_code == 0, burger.output
        assert "clearance at start" not in burger.output
        assert tuned_burger.exit_code == 1, tuned_burger.output
        assert "the start pose is 0.20 m" in tuned_burger.output

    def test_coherence_warn_seed_passes_with_advisory_section(self, tmp_path: Path) -> None:
        """An off-route forbidden zone is advisory only.

        The command exits 0, the Coherence column shows a warning, and the
        finding appears under 'Coherence warnings (advisory)'.
        """
        seed_file = tmp_path / "wh_nav_bas_902.yaml"
        seed_file.write_text(_COHERENCE_WARN_SEED, encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(seed_file)])

        assert result.exit_code == 0, result.output
        row = next(line for line in result.output.splitlines() if "wh_nav_bas_902" in line)
        assert "warn" in row and "PASS" in row
        assert "Coherence warnings (advisory)" in result.output
        assert "can never fire" in result.output

    def test_overlay_crash_renders_skip_not_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """When the coherence check crashes, the seed still passes.

        The Coherence column shows the skip icon and the error is printed.
        """
        import simsentry.tools.visualize_seed as viz

        def _boom(seed: object, geometry: object = None, outline: object = None) -> None:
            raise RuntimeError("overlay exploded")

        monkeypatch.setattr(viz, "validate_seed", _boom)
        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--suite", str(suite)])

        assert result.exit_code == 0, result.output
        row = next(line for line in result.output.splitlines() if "wh_nav_bas_001" in line)
        assert "-" in row and "✗" not in row
        assert "Coherence warnings (advisory)" in result.output
        assert "coherence checks unavailable: overlay exploded" in result.output


class _FakeLicenseError(RuntimeError):
    """Stand-in for simsentry_pro.license.ProLicenseError."""


class TestProSuiteHook:
    """The free CLI consults the Pro discovery hook for unknown suite names.

    Mocked so the free suite stays Pro-independent: the live gating + the
    real ``--suite pro`` library are covered in the Pro test suite.
    """

    def test_pro_suite_name_resolves_via_hook(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            _cli,
            "_get_pro_suite_resolver",
            lambda: (frozenset({"pro"}), lambda name: tmp_path, _FakeLicenseError),
        )
        assert _resolve_suite_dir("pro") == tmp_path

    def test_pro_suite_decline_exits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise(name: str) -> Path:
            raise _FakeLicenseError("Pro scenario seeds requires a license")

        monkeypatch.setattr(
            _cli,
            "_get_pro_suite_resolver",
            lambda: (frozenset({"pro"}), _raise, _FakeLicenseError),
        )
        with pytest.raises(SystemExit) as excinfo:
            _resolve_suite_dir("pro")
        assert excinfo.value.code == 1

    def test_non_pro_name_does_not_touch_hook(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # A name the Pro hook doesn't own falls through to a filesystem path
        # without invoking the gate (a free user's --suite never declines).
        def _boom(name: str) -> Path:
            raise AssertionError("gate must not run for a non-Pro suite name")

        monkeypatch.setattr(
            _cli,
            "_get_pro_suite_resolver",
            lambda: (frozenset({"pro"}), _boom, _FakeLicenseError),
        )
        assert _resolve_suite_dir(str(tmp_path)) == tmp_path

    @pytest.mark.parametrize("name", ["pro", "pro-limits"])
    def test_pro_absent_names_the_missing_package(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
    ) -> None:
        monkeypatch.setattr(_cli, "_get_pro_suite_resolver", lambda: None)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(click.UsageError) as excinfo:
            _resolve_suite_dir(name)
        assert excinfo.value.message == (
            f"The {name} suite requires simsentry-pro, which is not installed."
        )

    def test_pro_absent_reads_a_local_pro_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(_cli, "_get_pro_suite_resolver", lambda: None)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pro").mkdir()
        assert _resolve_suite_dir("pro") == Path("pro")

    @pytest.mark.parametrize("command", [["run", "--dry-run"], ["validate"]])
    def test_pro_absent_cli_names_the_missing_package(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: list[str]
    ) -> None:
        monkeypatch.setattr(_cli, "_get_pro_suite_resolver", lambda: None)
        monkeypatch.chdir(tmp_path)
        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, [*command, "--suite", "pro"])
        assert result.exit_code == 2, result.output
        assert "The pro suite requires simsentry-pro, which is not installed." in result.output
        assert "Suite directory not found" not in result.output


class TestGenerateCommand:
    def test_without_pro_prints_notice_and_exits_nonzero(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_scenario_generator", lambda: None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 1
        assert "Pro feature" in result.output

    def test_with_pro_invokes_callable_and_prints_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []

        def _fake_gen(
            taxonomy_name: str,
            count: int,
            output_dir: Path,
            seed_prefix: str,
            rng_seed: int | None,
            robot_model: str | None,
            robot_top_speed_mps: float | None,
            robot_top_speed_source: str | None,
            site_policy: SitePolicy | None,
            robot_envelope_m: float | None,
        ) -> list[Path]:
            calls.append(
                (
                    taxonomy_name,
                    count,
                    output_dir,
                    seed_prefix,
                    rng_seed,
                    robot_model,
                    robot_top_speed_mps,
                    robot_top_speed_source,
                    site_policy,
                    robot_envelope_m,
                )
            )
            paths = [output_dir / f"{seed_prefix}_{i:03d}.yaml" for i in range(1, count + 1)]
            output_dir.mkdir(parents=True, exist_ok=True)
            for p in paths:
                p.write_text("id: fake\n", encoding="utf-8")
            return paths

        monkeypatch.setattr(_cli_mod, "_get_scenario_generator", lambda: _fake_gen)

        out_dir = tmp_path / "gen"
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--count",
                "2",
                "--output-dir",
                str(out_dir),
                "--seed-prefix",
                "wh_nav_gen",
                "--rng-seed",
                "9",
            ],
        )

        assert result.exit_code == 0, result.output
        assert len(calls) == 1
        assert calls[0][:6] == ("warehouse_nav", 2, out_dir, "wh_nav_gen", 9, "turtlebot3_waffle")
        assert calls[0][6] == pytest.approx(0.26)
        assert calls[0][7] is not None
        assert "Robot: turtlebot3_waffle, top speed 0.26 m/s" in result.output
        assert str(out_dir / "wh_nav_gen_001.yaml") in result.output
        assert str(out_dir / "wh_nav_gen_002.yaml") in result.output

    def test_robot_flag_overrides_config_and_reaches_generator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []

        def _fake_gen(*args) -> list[Path]:
            calls.append(args)
            return []

        monkeypatch.setattr(_cli_mod, "_get_scenario_generator", lambda: _fake_gen)

        config = tmp_path / "simsentry.yaml"
        config.write_text("robot:\n  model: turtlebot3_waffle\n", encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                str(config),
                "--robot",
                "turtlebot3_burger",
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][5] == "turtlebot3_burger"
        assert calls[0][6] == pytest.approx(0.22)
        assert "top speed 0.22 m/s" in result.output

    def test_robot_envelope_flag_reaches_the_generator(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--robot-envelope-m changes what is drawn, so it goes to the generator."""
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--robot-envelope-m",
                "1.0",
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][9] == pytest.approx(1.0)
        assert "seeds are drawn for robots whose outline fits in a 1.00 m circle" in result.output

    def test_robot_envelope_defaults_to_the_taxonomy(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][9] is None
        assert "Robot envelope" not in result.output

    def test_robot_envelope_must_be_positive(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--robot-envelope-m",
                "0",
            ],
        )

        assert result.exit_code != 0
        assert "robot-envelope-m" in result.output

    @pytest.mark.parametrize(("envelope", "admitted"), [("1.6", False), ("1.52", True)])
    def test_robot_envelope_above_the_widest_robot_circle_stops_first(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        envelope: str,
        admitted: bool,
    ) -> None:
        """An envelope no aisle can host stops with one line before anything prints."""
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )
        monkeypatch.setattr(_cli_mod, "_get_robot_envelope_max_m", lambda: 1.52)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--robot-envelope-m",
                envelope,
            ],
        )

        if admitted:
            assert result.exit_code == 0, result.output
            assert len(calls) == 1
        else:
            assert result.exit_code == 1
            assert result.output.strip() == (
                "--robot-envelope-m must be at most 1.52 m to fit the narrowest aisle, got 1.6."
            )
            assert calls == []

    def test_robot_on_one_engine_sets_the_header_note_engine(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The header's speed note uses the only engine the robot runs on."""
        import simsentry.cli as _cli_mod

        engines: list[str] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: [],
        )
        monkeypatch.setattr(_cli_mod, "robot_engines", lambda config: ("isaac",))
        monkeypatch.setattr(
            _cli_mod,
            "_resolve_top_speed",
            lambda config, engine: engines.append(engine) or (0.5, "profile"),
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["generate", "--taxonomy", "warehouse_nav", "--output-dir", str(tmp_path / "out")],
        )

        assert result.exit_code == 0, result.output
        assert engines == ["isaac"]
        assert "Engine: isaac, the only engine turtlebot3_waffle runs on." in result.output

    def test_config_without_robot_model_advises_for_the_default_robot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )

        config = tmp_path / "simsentry.yaml"
        config.write_text("report_dir: ./out\n", encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                str(config),
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][5] == "turtlebot3_waffle"
        assert "Robot: turtlebot3_waffle" in result.output

    def test_unknown_robot_gets_the_top_speed_unknown_advisory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--robot only feeds the header note, so a name without a
        profile generates anyway and says its top speed is unknown."""
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--robot",
                "waffle_typo",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "top speed unknown for waffle_typo" in result.output
        assert calls[0][5:] == ("waffle_typo", None, None, None, None)

    def test_custom_robot_top_speed_comes_from_the_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--robot",
                "custom",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "top speed unknown for custom" in result.output
        assert calls[0][5:] == ("custom", None, None, None, None)

        config = tmp_path / "simsentry.yaml"
        config.write_text(
            "robot:\n  model: custom\n  urdf_path: ./robot.urdf\n  top_speed_mps: 1.5\n",
            encoding="utf-8",
        )
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                str(config),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "top speed 1.50 m/s from robot.top_speed_mps in simsentry.yaml" in result.output
        assert calls[1][5:] == ("custom", 1.5, "config", None, None)

    def test_missing_taxonomy_errors(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["generate", "--output-dir", str(tmp_path / "out")],
        )

        assert result.exit_code != 0
        assert "taxonomy" in result.output.lower()

    def test_missing_output_dir_errors(self) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["generate", "--taxonomy", "warehouse_nav"],
        )

        assert result.exit_code != 0
        assert "output-dir" in result.output.lower()

    def test_unknown_taxonomy_rejected_by_click(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "not_real",
                "--output-dir",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code != 0
        assert "not_real" in result.output or "Invalid value" in result.output

    def test_zero_count_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a, **k: [],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--count",
                "0",
                "--output-dir",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 1
        assert "--count must be >= 1" in result.output

    def test_generator_exception_surfaces_as_exit_1(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        def _boom(*_args, **_kwargs):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(_cli_mod, "_get_scenario_generator", lambda: _boom)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 1
        assert "Failed to generate scenarios" in result.output
        assert "synthetic failure" in result.output

    def test_missing_output_dir_parent_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(
            _cli_mod,
            "_get_scenario_generator",
            lambda: lambda *a, **k: [],
        )

        missing_parent = tmp_path / "does_not_exist" / "child"
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(missing_parent),
            ],
        )

        assert result.exit_code == 1
        assert "parent does not exist" in result.output.lower()


class TestGazeboEnvironment:
    """A Gazebo run needs no TurtleBot3 environment variable."""

    def test_a_run_without_turtlebot3_model_reaches_the_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.delenv("TURTLEBOT3_MODEL", raising=False)
        calls: list[dict] = []
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: calls.append(kw) or [])
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--engine", "gazebo", "--suite", str(dir_a)],
        )

        assert len(calls) == 1, result.output


class TestRunConfigPrecedence:
    """`simsentry.yaml` supplies a value when a flag is at its default.

    A flag the user passed explicitly wins.
    """

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        """Stub run_suite, emit_reports and PATH so run reaches the runner
        without launching anything, and return the captured run_suite kwargs."""
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        return captured

    def test_config_engine_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: isaac\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert captured.get("engine") == "isaac", result.output

    def test_cli_engine_overrides_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: isaac\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--engine", "gazebo", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert captured.get("engine") == "gazebo", result.output

    def test_config_robot_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """robot.model from simsentry.yaml flows to the runner when no --robot."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: turtlebot3_burger\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        cfg_used = captured.get("project_config")
        assert cfg_used is not None, result.output
        assert cfg_used.robot.model == "turtlebot3_burger", result.output

    def test_cli_robot_overrides_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--robot wins over simsentry.yaml's robot.model (CLI > config)."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: turtlebot3_waffle\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--robot",
                "turtlebot3_burger",
                "--suite",
                str(dir_a),
                "--config",
                str(cfg),
            ],
        )

        cfg_used = captured.get("project_config")
        assert cfg_used is not None, result.output
        assert cfg_used.robot.model == "turtlebot3_burger", result.output

    def test_config_headless_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        # A GUI run needs DISPLAY set to pass the display guard; this test
        # asserts precedence, not the guard.
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "engine: isaac\nheadless: false\n" + _ROBOT_BLOCK,
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert captured.get("headless") is False, result.output

    def test_cli_headless_flag_overrides_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "engine: isaac\nheadless: false\n" + _ROBOT_BLOCK,
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--headless", "--config", str(cfg)],
        )

        assert captured.get("headless") is True, result.output

    def test_cli_parallel_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--parallel", "4"],
        )

        assert captured.get("parallel") == 4, result.output

    def test_config_parallel_used_when_no_flag(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "parallel: 4\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert captured.get("parallel") == 4, result.output

    @pytest.mark.parametrize(
        "extra",
        [[], ["--parallel", "2"], ["--reps", "3"], ["--dry-run"]],
    )
    def test_isaac_refused_before_any_seed_when_pro_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extra: list[str],
    ) -> None:
        """Without simsentry-pro, --engine isaac exits 1 as a Pro feature and runs nothing."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: None)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--engine", "isaac", *extra],
        )

        assert result.exit_code == 1, result.output
        assert "The Isaac Sim engine is a Pro feature." in result.output
        assert "wh_nav_bas_001" not in result.output
        assert captured == {}

    def test_config_isaac_engine_refused_when_pro_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``engine: isaac`` in simsentry.yaml is refused the same way as the flag."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: None)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: isaac\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert result.exit_code == 1, result.output
        assert "The Isaac Sim engine is a Pro feature." in result.output
        assert captured == {}

    _USD_ROBOT_BLOCK = "robot:\n  model: custom\n  isaac_usd_path: robot.usda\n"

    def test_one_engine_robot_runs_on_its_engine(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A robot described by a USD alone runs on Isaac without ``engine`` in the config."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", self._USD_ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert "Engine: isaac, the only engine custom runs on." in result.output
        assert captured.get("engine") == "isaac", result.output

    def test_one_engine_robot_refused_before_any_seed_when_pro_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Without simsentry-pro, an Isaac-only robot stops the run as ``--engine isaac`` does."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: None)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", self._USD_ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert result.exit_code == 1, result.output
        assert "The Isaac Sim engine is a Pro feature." in result.output
        assert captured == {}

    def test_engine_flag_without_an_asset_for_the_robot_refused_before_any_seed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit ``--engine`` wins, and a robot with no asset for it stops the run in one line."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", self._USD_ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["run", "--suite", str(dir_a), "--config", str(cfg), "--engine", "gazebo"]
        )

        assert result.exit_code == 1, result.output
        assert result.output.strip().splitlines()[-1] == (
            "custom does not run on gazebo. It runs on isaac only."
        )
        assert "wh_nav_bas_001" not in result.output
        assert captured == {}

    def test_one_engine_robot_runs_on_its_engine_whatever_the_config_names(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: gazebo\n" + self._USD_ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert captured.get("engine") == "isaac", result.output

    def test_robot_on_both_engines_keeps_the_config_engine(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: isaac\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert "the only engine" not in result.output
        assert captured.get("engine") == "isaac", result.output

    def test_an_engine_the_config_misspells_is_refused_for_a_one_engine_robot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: issac\n" + self._USD_ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert result.exit_code == 1, result.output
        assert "Invalid engine 'issac'" in result.output
        assert captured == {}

    def test_isaac_parallel_kept_when_pro_present(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--parallel on Isaac is preserved (routed to the vectorized path)
        when the vectorized runner is available."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--engine", "isaac", "--parallel", "2"],
        )

        assert captured.get("parallel") == 2, result.output
        assert "2 seeds/stage (in-sim)" in result.output

    def test_parallel_below_one_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--parallel", "0"],
        )

        assert result.exit_code == 1, result.output
        assert "must be >= 1" in result.output

    def test_cli_reps_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--reps on Isaac (with the vectorized runner present) reaches the
        runner and shows the worst-of-N confidence in the recap."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--engine", "isaac", "--reps", "3"],
        )

        assert captured.get("reps") == 3, result.output
        assert "Reps          : 3 per scenario, the worst result counts" in result.output

    def test_reps_passed_through_on_gazebo(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--reps works the same on both engines.

        On Gazebo it reaches the runner unclamped and the recap shows the
        worst-of-N line.
        """
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--reps", "3"],
        )

        assert captured.get("reps") == 3, result.output
        assert "Reps          : 3 per scenario, the worst result counts" in result.output
        assert "Isaac engine only" not in result.output

    def test_keep_work_dir_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--keep-work-dir"])

        assert captured.get("keep_work_dir") is True, result.output

    def test_the_work_dir_is_not_kept_by_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a)])

        assert captured.get("keep_work_dir") is False, result.output

    def test_reps_below_one_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--reps", "0"],
        )

        assert result.exit_code == 1, result.output
        assert "must be >= 1" in result.output

    def test_no_config_defaults_robot_silently(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A fresh clone with no simsentry.yaml keeps the convenience default."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a)])

        cfg_used = captured.get("project_config")
        assert cfg_used is not None, result.output
        assert cfg_used.robot.model == "turtlebot3_waffle", result.output

    def test_config_without_robot_model_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A simsentry.yaml that sets other keys but omits robot.model is rejected.

        Defaulting the robot could verify the wrong one and still report green.
        """
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "timeout: 60\n")  # no robot

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert result.exit_code == 1, result.output
        assert "robot.model" in result.output
        assert captured.get("project_config") is None, result.output  # never ran

    def test_robot_flag_satisfies_missing_config_robot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--robot declares the robot even when the config omits robot.model."""
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "timeout: 60\n")  # no robot

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--robot",
                "turtlebot3_burger",
                "--suite",
                str(dir_a),
                "--config",
                str(cfg),
            ],
        )

        cfg_used = captured.get("project_config")
        assert cfg_used is not None, result.output
        assert cfg_used.robot.model == "turtlebot3_burger", result.output

    def test_timeout_zero_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--timeout", "0"],
        )

        assert result.exit_code == 1, result.output
        assert "must be >= 1" in result.output

    def test_robot_flag_revalidates_byos_fields(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pointing --robot at a built-in model is rejected when the config sets
        BYOS fields.

        The CLI rebuilds RobotConfig so the model validator runs again.
        Assigning the attribute directly would skip it.
        """
        self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: custom\n  isaac_usd_path: /Isaac/robot.usd\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--robot",
                "turtlebot3_waffle",
                "--suite",
                str(dir_a),
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 1, result.output
        assert "Invalid --robot" in result.output

    def test_config_report_dir_used_when_no_flag(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg_out = tmp_path / "cfg_out"
        cfg = _write_config(tmp_path / "simsentry.yaml", f"report_dir: {cfg_out}\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run", "--config", str(cfg)],
        )

        assert result.exit_code == 0, result.output
        assert str(cfg_out) in result.output

    def test_cli_report_dir_overrides_config(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg_out = tmp_path / "cfg_out"
        cli_out = tmp_path / "cli_out"
        cfg = _write_config(tmp_path / "simsentry.yaml", f"report_dir: {cfg_out}\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--report",
                str(cli_out),
                "--dry-run",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert str(cli_out) in result.output
        assert str(cfg_out) not in result.output

    def test_config_timeout_used_when_no_flag(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "timeout: 123\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run", "--config", str(cfg)],
        )

        assert result.exit_code == 0, result.output
        assert "Timeout       : 123 s per scenario" in result.output

    def test_cli_timeout_overrides_config(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "timeout: 123\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--timeout",
                "77",
                "--dry-run",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert "Timeout       : 77 s per scenario" in result.output
        assert "123 s" not in result.output

    def test_config_report_format_used_when_no_flag(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_html_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: True)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "report_format: all\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run", "--config", str(cfg)],
        )

        assert result.exit_code == 0, result.output
        assert "html+json+junit" in result.output

    def test_cli_format_overrides_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_html_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: True)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "report_format: all\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--format",
                "junit",
                "--dry-run",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert "html+json+junit" not in result.output

    def test_invalid_config_engine_errors(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "engine: nope\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run", "--config", str(cfg)],
        )

        assert result.exit_code == 1
        assert "Invalid engine" in result.output

    def test_invalid_config_report_format_errors(self, tmp_path: Path) -> None:
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", "report_format: xml\n" + _ROBOT_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--dry-run", "--config", str(cfg)],
        )

        assert result.exit_code == 1
        assert "Invalid report_format" in result.output


class TestGuiParallelGuard:
    """A GUI run always runs one scenario at a time.

    Gazebo pool workers render on private virtual displays, and vectorized
    Isaac envs never open a window. So ``--no-headless`` with
    ``--parallel N>1`` is rejected up front, as is Isaac ``--reps N>1``,
    because reps alone go through the vectorized stage. Each rejection names
    the setting by its source, either a flag or simsentry.yaml.
    """

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        return captured

    def test_flag_sourced_gui_parallel_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless", "--parallel", "2"],
        )

        assert result.exit_code == 1, result.output
        assert "--no-headless cannot be combined with --parallel 2" in result.output
        assert captured.get("headless") is None, result.output  # never ran

    def test_config_sourced_gui_parallel_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The guard checks the resolved values, not the flags.

        ``headless: false`` plus ``parallel: 2`` in simsentry.yaml is rejected
        with no flags passed, and the message names the config keys rather
        than flags the user never used.
        """
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "headless: false\nparallel: 2\n" + _ROBOT_BLOCK,
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert result.exit_code == 1, result.output
        assert (
            "headless: false (simsentry.yaml) cannot be combined with "
            "parallel: 2 (simsentry.yaml)" in result.output
        )
        assert captured.get("headless") is None, result.output  # never ran

    def test_isaac_gui_parallel_rejected_when_pro_present(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--engine",
                "isaac",
                "--no-headless",
                "--parallel",
                "2",
            ],
        )

        assert result.exit_code == 1, result.output
        assert "cannot be combined with --parallel 2" in result.output
        assert captured.get("headless") is None, result.output  # never ran

    def test_isaac_gui_reps_run_at_parallel_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """At parallel 1 each Isaac rep is its own engine boot, so a GUI
        request is forwarded, one viewer per rep, as on Gazebo."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(dir_a),
                "--engine",
                "isaac",
                "--no-headless",
                "--reps",
                "2",
            ],
        )

        assert "cannot be combined" not in result.output
        assert captured.get("headless") is False, result.output
        assert captured.get("reps") == 2, result.output
        assert captured.get("parallel") == 1, result.output

    def test_config_sourced_isaac_gui_reps_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A config-sourced Isaac reps GUI request runs the same way."""
        import simsentry.cli as _cli_mod

        captured = self._stub_execution(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: lambda **kw: [])
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "engine: isaac\nheadless: false\nreps: 2\n" + _ROBOT_BLOCK,
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert "cannot be combined" not in result.output
        assert captured.get("headless") is False, result.output
        assert captured.get("reps") == 2, result.output

    def test_gui_reps_allowed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Gazebo --reps re-runs sequentially (one viewer per rep), so it
        needs no guard and reaches the runner with the GUI request intact."""
        captured = self._stub_execution(monkeypatch)
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless", "--reps", "3"],
        )

        assert "cannot be combined" not in result.output
        assert captured.get("headless") is False, result.output
        assert captured.get("reps") == 3, result.output

    def test_gui_sequential_allowed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless", "--parallel", "1"],
        )

        assert "cannot be combined" not in result.output
        assert captured.get("headless") is False, result.output


class TestGuiDisplayGuard:
    """``--no-headless`` with ``DISPLAY`` unset is refused on both engines.

    The refusal comes before any engine boots, which on Isaac would otherwise
    be a Carbonite boot crash. The CLI only checks that DISPLAY is set. The
    Gazebo adapter probes whether the display answers.
    """

    _UNSET_MESSAGE = (
        "--no-headless needs a reachable X display but DISPLAY is unset; "
        "set DISPLAY or drop the flag."
    )

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        return captured

    def test_gazebo_gui_without_display_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless"],
        )

        assert result.exit_code == 1, result.output
        assert self._UNSET_MESSAGE in result.output
        assert captured.get("headless") is None, result.output  # never ran

    def test_config_sourced_gui_without_display_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A GUI request from the config is told how to fix the config.

        There is no flag to drop in that case.
        """
        captured = self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "headless: false\n" + _ROBOT_BLOCK,
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--config", str(cfg)],
        )

        assert result.exit_code == 1, result.output
        assert (
            "headless: false (simsentry.yaml) needs a reachable X display but "
            "DISPLAY is unset; set DISPLAY or set headless: true." in result.output
        )
        assert captured.get("headless") is None, result.output  # never ran

    def test_isaac_gui_without_display_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--engine", "isaac", "--no-headless"],
        )

        assert result.exit_code == 1, result.output
        assert self._UNSET_MESSAGE in result.output
        assert captured.get("headless") is None, result.output  # never ran

    def test_gui_with_display_set_proceeds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The CLI only checks that DISPLAY is set. The adapter probes it."""
        captured = self._stub_execution(monkeypatch)
        monkeypatch.setenv("DISPLAY", ":0")
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless"],
        )

        assert "needs a reachable X display" not in result.output
        assert captured.get("headless") is False, result.output

    def test_dry_run_gui_without_display_passes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Dry-run executes nothing, so the display check never fires."""
        self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--no-headless", "--dry-run"],
        )

        assert result.exit_code == 0, result.output
        assert "needs a reachable X display" not in result.output

    def test_replay_gui_without_display_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--no-headless"],
        )

        assert result.exit_code == 1, result.output
        assert self._UNSET_MESSAGE in result.output
        assert captured.get("headless") is None, result.output  # never ran

    def test_replay_gui_with_display_set_proceeds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        monkeypatch.setenv("DISPLAY", ":0")
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--no-headless"],
        )

        assert "needs a reachable X display" not in result.output
        assert captured.get("headless") is False, result.output

    def test_replay_list_without_display_unaffected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """--list inspects bundles without running anything, so a GUI
        headless setting never blocks it."""
        self._stub_execution(monkeypatch)
        monkeypatch.delenv("DISPLAY", raising=False)
        _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "replay",
                "--list",
                "--report",
                str(tmp_path / "output"),
                "--no-headless",
            ],
        )

        assert result.exit_code == 0, result.output
        assert "needs a reachable X display" not in result.output


class TestRunCallbackWiring:
    """The run command's on_result callback refreshes the JUnit file during
    the run and sets the final table's seed ordering.

    The precedence tests stub run_suite to return ``[]`` without calling the
    callback, so nothing else covers this.
    """

    def _suite_two(self, tmp_path: Path) -> Path:
        return _write_suite(tmp_path / "suite", ["wh_nav_bas_001", "wh_nav_bas_002"])

    def test_callback_refreshes_junit_and_table_uses_seed_order(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        # write_junit_report stays real: this test observes the partial XML.

        captured: dict = {}
        orig_build = _cli_mod._build_results_table

        def _capture_build(results):
            captured["table"] = list(results)
            return orig_build(results)

        monkeypatch.setattr(_cli_mod, "_build_results_table", _capture_build)

        def _fake_run_suite(**kw):
            seeds = kw["seeds"]
            on_result = kw["on_result"]
            report_dir = kw["replay_dir"]
            # Fire out of seed order (second seed first); the callback should
            # write a partial JUnit during the run.
            on_result(1, ScenarioResult(seed_id=seeds[1].id, status="passed"))
            captured["partial_after_first"] = (report_dir / "simsentry_results.xml").exists()
            captured["partial_summary_after_first"] = (report_dir / "summary.md").exists()
            on_result(0, ScenarioResult(seed_id=seeds[0].id, status="failed"))
            # Return the seed-ordered list (opposite of completion order).
            return [
                ScenarioResult(seed_id=seeds[0].id, status="failed"),
                ScenarioResult(seed_id=seeds[1].id, status="passed"),
            ]

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(self._suite_two(tmp_path)),
                "--report",
                str(tmp_path / "out"),
                "--engine",
                "gazebo",
            ],
        )

        # The callback wrote a partial JUnit and summary during the run.
        assert captured.get("partial_after_first") is True, result.output
        assert captured.get("partial_summary_after_first") is True, result.output
        # The results table used the seed-ordered return value, not the
        # completion order the callback collected.
        assert [r.seed_id for r in captured["table"]] == [
            "wh_nav_bas_001",
            "wh_nav_bas_002",
        ], result.output
        assert result.exit_code == 1, result.output  # one failed seed
        # The final summary from the completed run names both seeds.
        final_summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
        assert "wh_nav_bas_001" in final_summary
        assert "wh_nav_bas_002" in final_summary

    def test_a_run_queued_for_retry_is_an_error_in_the_reports_until_it_is_retried(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.cpu_wait import (
            HOST_CPU_SHORT_STATUS,
            CpuWaitRead,
            ShortRun,
            SuiteCpuWait,
            short_run_text,
        )
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        captured: dict = {}

        def _fake_run_suite(**kw):
            seeds = kw["seeds"]
            report_dir = kw["replay_dir"]
            read = CpuWaitRead(waited_seconds=12, busiest_window_seconds=12, longest_wait_s=0.9)
            short = ShortRun(
                seed_id=seeds[0].id, waited_seconds=12, max_concurrent_runs=2, workers=1
            )
            record = SuiteCpuWait(counter_live=True, workers_started=2, workers_ended=2)
            kw["on_cpu_wait"](record)
            record.workers_ended = 1
            record.retried_runs.append(short)
            kw["on_cpu_wait"](record)
            kw["on_rerun"](
                0,
                ScenarioResult(
                    seed_id=seeds[0].id,
                    status="error",
                    error_kind="infrastructure",
                    nav_status=HOST_CPU_SHORT_STATUS,
                    error_message=short_run_text(read, again=short),
                    cpu_wait=read,
                ),
            )
            captured["queued_xml"] = (report_dir / "simsentry_results.xml").read_text()
            captured["queued_summary"] = (report_dir / "summary.md").read_text()
            done = [ScenarioResult(seed_id=seed.id, status="passed") for seed in seeds]
            kw["on_result"](1, done[1])
            kw["on_result"](0, done[0])
            captured["final_xml"] = (report_dir / "simsentry_results.xml").read_text()
            return done

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "run",
                "--suite",
                str(self._suite_two(tmp_path)),
                "--report",
                str(tmp_path / "out"),
                "--engine",
                "gazebo",
            ],
        )

        assert result.exit_code == 0, result.output
        assert 'tests="1"' in captured["queued_xml"]
        assert 'errors="1"' in captured["queued_xml"]
        assert "It is retried, and the suite continues with 1 worker." in (captured["queued_xml"])
        assert 'name="simsentry.retried_runs" value="1"' in captured["queued_xml"]
        assert (
            "- wh_nav_bas_001 was CPU-starved while 1 other run was running"
            in captured["queued_summary"]
        )
        assert 'tests="2"' in captured["final_xml"]
        assert 'errors="0"' in captured["final_xml"]
        assert "host_cpu_short" not in captured["final_xml"]

    def test_interrupt_keeps_completion_ordered_partial(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A KeyboardInterrupt mid-run leaves ``ordered`` None.

        The table then shows the partial results the callback collected, in
        completion order, then each seed with no result as interrupted, and
        the run exits 130.
        """
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)

        captured: dict = {}
        orig_build = _cli_mod._build_results_table

        def _capture_build(results):
            captured["table"] = list(results)
            return orig_build(results)

        monkeypatch.setattr(_cli_mod, "_build_results_table", _capture_build)

        def _fake_run_suite(**kw):
            seeds = kw["seeds"]
            kw["on_result"](1, ScenarioResult(seed_id=seeds[1].id, status="passed"))
            raise KeyboardInterrupt

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(self._suite_two(tmp_path)),
                "--report",
                str(tmp_path / "out"),
                "--engine",
                "gazebo",
            ],
        )

        assert result.exit_code == 130, result.output
        assert [r.seed_id for r in captured["table"]] == ["wh_nav_bas_002", "wh_nav_bas_001"]
        assert captured["table"][1].error_kind == "interrupted"
        assert "not started" not in result.output

    @staticmethod
    def _write_bundle_result(replays: Path, result) -> None:
        bundle = replays / result.seed_id
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "result.json").write_text(result.model_dump_json(), encoding="utf-8")

    def test_an_interrupted_scenario_reaches_both_reports_from_its_bundle(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The scenario an interrupt ended saved its bundle but never reported back.

        The reports list it beside the completed one, and the run exits 130.
        """
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")

        def _fake_run_suite(**kw):
            seeds, started = kw["seeds"], kw["suite_started_at"]
            kw["on_result"](
                0, ScenarioResult(seed_id=seeds[0].id, status="passed", suite_started_at=started)
            )
            self._write_bundle_result(
                kw["replay_dir"] / "replays",
                ScenarioResult(
                    seed_id=seeds[1].id,
                    status="error",
                    error_kind="interrupted",
                    error_message=(
                        "Interrupted by SIGTERM before the scenario finished, "
                        "so there is no verdict."
                    ),
                    suite_started_at=started,
                ),
            )
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        out = tmp_path / "out"
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            ["run", "--suite", str(self._suite_two(tmp_path)), "--report", str(out)],
        )

        assert result.exit_code == 130, result.output
        assert "Interrupted by SIGTERM." in result.output
        assert "not started" not in result.output
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert xml.count("<testcase ") == 2
        assert 'type="Interrupted"' in xml
        summary = (out / "summary.md").read_text(encoding="utf-8")
        assert "wh_nav_bas_002" in summary
        assert "Interrupted by SIGTERM before the scenario finished" in summary

    def test_a_bundle_an_earlier_run_left_is_not_reported_after_an_interrupt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        out = tmp_path / "out"
        self._write_bundle_result(
            out / "replays",
            ScenarioResult(
                seed_id="wh_nav_bas_002",
                status="passed",
                suite_started_at="2026-01-01T00:00:00+00:00",
            ),
        )

        def _fake_run_suite(**kw):
            raise KeyboardInterrupt

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            ["run", "--suite", str(self._suite_two(tmp_path)), "--report", str(out)],
        )

        assert result.exit_code == 130, result.output
        assert "Interrupted by SIGINT." in result.output
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert xml.count('type="Interrupted"') == 2
        replaced = ScenarioResult.model_validate_json(
            (out / "replays" / "wh_nav_bas_002" / "result.json").read_text(encoding="utf-8")
        )
        assert replaced.status == "error"
        assert replaced.error_kind == "interrupted"
        assert replaced.suite_started_at != "2026-01-01T00:00:00+00:00"

    def test_every_seed_without_a_result_reaches_both_reports_as_interrupted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """One seed reported, one saved in a bundle, one with neither: both reports list all three.

        The third gets its own bundle, so ``simsentry report`` lists it too.
        """
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        suite = _write_suite(
            tmp_path / "suite", ["wh_nav_bas_001", "wh_nav_bas_002", "wh_nav_bas_003"]
        )

        def _fake_run_suite(**kw):
            seeds, started = kw["seeds"], kw["suite_started_at"]
            passed = ScenarioResult(seed_id=seeds[0].id, status="passed", suite_started_at=started)
            self._write_bundle_result(kw["replay_dir"] / "replays", passed)
            kw["on_result"](0, passed)
            self._write_bundle_result(
                kw["replay_dir"] / "replays",
                ScenarioResult(
                    seed_id=seeds[1].id,
                    status="error",
                    error_kind="interrupted",
                    error_message=(
                        "Interrupted by SIGTERM before the scenario finished, "
                        "so there is no verdict."
                    ),
                    suite_started_at=started,
                ),
            )
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        out = tmp_path / "out"
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(out)]
        )

        assert result.exit_code == 130, result.output
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert xml.count("<testcase ") == 3
        assert xml.count('type="Interrupted"') == 2
        not_run = (
            "Interrupted by SIGTERM before the scenario started or finished, "
            "so there is no verdict."
        )
        summary = (out / "summary.md").read_text(encoding="utf-8")
        assert "Interrupted by SIGTERM before the scenario finished" in summary
        assert not_run in summary
        bundle = out / "replays" / "wh_nav_bas_003"
        saved = ScenarioResult.model_validate_json(
            (bundle / "result.json").read_text(encoding="utf-8")
        )
        assert (saved.status, saved.error_kind, saved.error_message) == (
            "error",
            "interrupted",
            not_run,
        )
        assert (bundle / "seed.yaml").read_text(encoding="utf-8") == _seed_yaml("wh_nav_bas_003")
        regenerated = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "report",
                "--input",
                str(out),
                "--format",
                "markdown",
                "--output",
                str(tmp_path / "again.md"),
            ],
        )
        assert regenerated.exit_code == 0, regenerated.output
        again = (tmp_path / "again.md").read_text(encoding="utf-8")
        for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002", "wh_nav_bas_003"):
            assert seed_id in again
        assert not_run in again

    @pytest.mark.parametrize(
        ("report_format", "removed", "kept"),
        [
            ("all", ["report.html", "simsentry_results.json"], []),
            ("json", ["simsentry_results.json"], ["report.html"]),
        ],
    )
    def test_an_interrupted_run_writes_no_json_or_html_and_says_how_to(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        report_format: str,
        removed: list[str],
        kept: list[str],
    ) -> None:
        """Both read every bundle's result, so after a signal only the JUnit file and the summary are written."""
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        emitted: list[object] = []
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **kw: emitted.append(kw))
        suite = _write_suite(tmp_path / "suite", ["wh_nav_bas_001", "wh_nav_bas_002"])

        def _fake_run_suite(**kw):
            seeds, started = kw["seeds"], kw["suite_started_at"]
            passed = ScenarioResult(seed_id=seeds[0].id, status="passed", suite_started_at=started)
            self._write_bundle_result(kw["replay_dir"] / "replays", passed)
            kw["on_result"](0, passed)
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)
        out = tmp_path / "out"
        out.mkdir()
        (out / "report.html").write_text("an earlier run's report")
        (out / "simsentry_results.json").write_text("an earlier run's report")

        result = CliRunner(env={"COLUMNS": "300"}).invoke(
            main, ["run", "--suite", str(suite), "--report", str(out), "--format", report_format]
        )

        assert result.exit_code == 130, result.output
        assert emitted == []
        for name in removed:
            assert not (out / name).exists()
        for name in kept:
            assert (out / name).read_text() == "an earlier run's report"
        assert (out / "simsentry_results.xml").read_text(encoding="utf-8").count("<testcase ") == 2
        assert (out / "summary.md").is_file()
        assert f"simsentry report --input {out} --format {report_format}" in result.output

    def test_an_interrupt_in_the_suites_checks_lists_every_seed_in_both_reports(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A signal before any runner starts leaves no result and no bundle of the run's own."""
        import simsentry.cli as _cli_mod
        import simsentry.runner as _runner_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")

        def _interrupted(*_args, **_kwargs):
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_runner_mod, "check_fast_dds_loads", _interrupted)

        out = tmp_path / "out"
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "run",
                "--suite",
                str(self._suite_two(tmp_path)),
                "--engine",
                "gazebo",
                "--report",
                str(out),
            ],
        )

        assert result.exit_code == 130, result.output
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert xml.count('type="Interrupted"') == 2
        summary = (out / "summary.md").read_text(encoding="utf-8")
        for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002"):
            assert seed_id in summary
        assert "before the scenario started or finished" in summary
        assert not list(out.rglob("gzserver.log"))

    def test_run_marks_and_holds_signals_before_its_setup_and_ends_the_hold_before_it_runs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A SIGTERM from a canceled job reaches the same teardown a Ctrl-C does, from the run's start."""
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        order: list[str] = []
        monkeypatch.setattr(_cli_mod, "mark_run_processes", lambda: order.append("mark"))
        monkeypatch.setattr(
            _cli_mod,
            "install_interrupt_handlers",
            lambda hold=False: order.append(f"handlers hold={hold}"),
        )
        monkeypatch.setattr(_cli_mod, "end_interrupt_hold", lambda: order.append("end hold"))
        monkeypatch.setattr(_cli_mod, "kill_marked_processes", lambda: order.append("kill"))
        load_config = _cli_mod._load_project_config

        def _load_config(*args):
            order.append("config")
            return load_config(*args)

        monkeypatch.setattr(_cli_mod, "_load_project_config", _load_config)

        def _fake_run_suite(**kw):
            order.append("run")
            return [ScenarioResult(seed_id=s.id, status="passed") for s in kw["seeds"]]

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            ["run", "--suite", str(self._suite_two(tmp_path)), "--report", str(tmp_path / "o")],
        )

        assert result.exit_code == 0, result.output
        assert order == ["mark", "handlers hold=True", "config", "end hold", "run"]

    @pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
    def test_a_signal_during_setup_lists_every_seed_interrupted_and_exits_130(
        self,
        sig,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_signal_handlers,
    ) -> None:
        """A signal while the seeds load waits for the seed list, so both reports list every seed."""
        import simsentry.cli as _cli_mod
        from simsentry.adapters import process_group as pg

        monkeypatch.setattr(_cli_mod, "install_interrupt_handlers", pg.install_interrupt_handlers)
        monkeypatch.setattr(_cli_mod, "end_interrupt_hold", pg.end_interrupt_hold)
        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        killed: list[str] = []
        monkeypatch.setattr(_cli_mod, "kill_marked_processes", lambda: killed.append("kill"))
        resolve_seeds = _cli_mod._resolve_seeds

        def _signaled_while_loading(*args):
            os.kill(os.getpid(), sig)
            return resolve_seeds(*args)

        monkeypatch.setattr(_cli_mod, "_resolve_seeds", _signaled_while_loading)
        started: list[str] = []
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: started.append("run"))
        out = tmp_path / "o"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(self._suite_two(tmp_path)), "--report", str(out)]
        )

        assert result.exit_code == 130, result.output
        assert started == []
        assert killed == ["kill"]
        name = signal.Signals(sig).name
        xml = (out / "simsentry_results.xml").read_text(encoding="utf-8")
        assert xml.count('type="Interrupted"') == 2
        summary = (out / "summary.md").read_text(encoding="utf-8")
        for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002"):
            assert seed_id in summary
        assert f"Interrupted by {name} before the scenario started or finished" in summary

    def test_a_setup_that_fails_on_its_own_keeps_its_exit_after_a_signal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_signal_handlers,
    ) -> None:
        """Nothing started, so the setup's own error is what the run reports."""
        import simsentry.cli as _cli_mod
        from simsentry.adapters import process_group as pg

        monkeypatch.setattr(_cli_mod, "install_interrupt_handlers", pg.install_interrupt_handlers)
        monkeypatch.setattr(_cli_mod, "end_interrupt_hold", pg.end_interrupt_hold)
        resolve_seeds = _cli_mod._resolve_seeds

        def _signaled_while_loading(*args):
            os.kill(os.getpid(), signal.SIGTERM)
            return resolve_seeds(*args)

        monkeypatch.setattr(_cli_mod, "_resolve_seeds", _signaled_while_loading)
        out = tmp_path / "o"

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "run",
                "--suite",
                str(self._suite_two(tmp_path)),
                "--tags",
                "no_such_tag",
                "--report",
                str(out),
            ],
        )

        assert result.exit_code == 1, result.output
        assert "No scenarios matched" in result.output
        assert not (out / "simsentry_results.xml").exists()

    def test_an_interrupted_run_kills_its_marked_processes_after_the_teardown(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The run's own teardown ends with ``run_suite``, and the kill follows it."""
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        order: list[str] = []
        monkeypatch.setattr(_cli_mod, "mark_run_processes", lambda: order.append("mark"))
        monkeypatch.setattr(_cli_mod, "kill_marked_processes", lambda: order.append("kill"))

        def _interrupted(**kw):
            order.append("run")
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_cli_mod, "run_suite", _interrupted)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            ["run", "--suite", str(self._suite_two(tmp_path)), "--report", str(tmp_path / "o")],
        )

        assert result.exit_code == 130, result.output
        assert order == ["mark", "run", "kill"]


class TestRunWallTimeFooter:
    """The end-of-run wall-time footer uses the same minutes-and-seconds
    format as summary.md's metadata line, so the terminal and the PR
    comment agree on the number."""

    def test_footer_formats_minutes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import time

        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        class _Clock:
            """monotonic() reads 0.0 at run start, then 3665.9 s forever."""

            def __init__(self) -> None:
                self._started = False

            def monotonic(self) -> float:
                if not self._started:
                    self._started = True
                    return 0.0
                return 3665.9

            def __getattr__(self, name: str):
                return getattr(time, name)

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod, "write_markdown_summary", lambda *a, **k: None)
        results = [
            ScenarioResult(seed_id=seed_id, status="passed")
            for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002")
        ]
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: results)
        monkeypatch.setattr(_cli_mod, "time", _Clock())

        suite = _write_suite(tmp_path / "suite", [r.seed_id for r in results])
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            ["run", "--suite", str(suite), "--report", str(tmp_path / "out"), "--engine", "gazebo"],
        )

        assert result.exit_code == 0, result.output
        assert "Total wall time: 61m 6s for 2 scenarios" in result.output


def _failed_gate_result(seed_id: str, status: str = "failed"):
    """Build a ScenarioResult with one FAILED and one PASSED verdict."""
    from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
    from simsentry.runner import ScenarioResult

    return ScenarioResult(
        seed_id=seed_id,
        status=status,
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="max_speed_mps",
                    status=GateStatus.FAILED,
                    expected="max: 1.80 m/s",
                    actual="1.943 m/s",
                    message="FAIL: max speed 1.943 m/s, over the 1.80 m/s limit [rosbag]",
                ),
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
            ],
            all_passed=False,
            evaluated=2,
            passed=1,
            failed=1,
            summary="1/2 gates passed",
        ),
    )


def _passing_gate_result(seed_id: str):
    """Build a ScenarioResult whose gates were evaluated and all passed."""
    from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
    from simsentry.runner import ScenarioResult

    return ScenarioResult(
        seed_id=seed_id,
        status="passed",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
            ],
            all_passed=True,
            evaluated=1,
            passed=1,
            failed=0,
            summary="1/1 gates passed",
        ),
    )


class TestRunResultLine:
    """Each finished scenario prints one line, the spinner's own text."""

    def test_result_line_text_and_styles(self) -> None:
        from simsentry.runner import ScenarioResult

        line = _cli._result_line(16, 19, ScenarioResult(seed_id="wh_nav_bas_016", status="failed"))

        assert line.plain == "[16/19] wh_nav_bas_016 failed"
        assert [(span.style, line.plain[span.start : span.end]) for span in line.spans] == [
            ("dim", "[16/19] wh_nav_bas_016 "),
            ("bold red", "failed"),
        ]

    def test_verbose_run_prints_the_line_per_result(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod, "write_markdown_summary", lambda *a, **k: None)

        def _fake_run_suite(**kw):
            seeds = sorted(kw["seeds"], key=lambda seed: seed.id)
            results = [
                ScenarioResult(seed_id=seeds[0].id, status="passed"),
                ScenarioResult(seed_id=seeds[1].id, status="failed"),
            ]
            for idx, result in enumerate(results):
                kw["on_result"](idx, result)
            return results

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)
        suite = _write_suite(tmp_path / "suite", ["wh_nav_bas_016", "wh_nav_bas_017"])
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--report",
                str(tmp_path / "out"),
                "--engine",
                "gazebo",
                "-v",
            ],
        )

        assert result.exit_code == 1, result.output
        lines = [line.strip() for line in result.output.splitlines()]
        assert "[1/2] wh_nav_bas_016 passed" in lines
        assert "[2/2] wh_nav_bas_017 failed" in lines


class TestRunFailedGateDetail:
    """The red Gates cell is expanded below the results table.

    The expansion lists the measured value for each failed gate plus a replay
    one-liner, so a terminal user never has to open summary.md to see what
    failed.
    """

    def _invoke(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        results,
        extra_args: list[str] | None = None,
        columns: str = "200",
        report_dir: Path | None = None,
    ):
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod, "write_markdown_summary", lambda *a, **k: None)
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: results)

        suite = _write_suite(tmp_path / "suite", [r.seed_id for r in results])
        runner = CliRunner(env={"COLUMNS": columns})
        return runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--report",
                str(report_dir if report_dir is not None else tmp_path / "out"),
                "--engine",
                "gazebo",
                *(extra_args or []),
            ],
        )

    def test_failed_gate_measured_value_and_replay_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = self._invoke(
            tmp_path,
            monkeypatch,
            [_failed_gate_result("wh_nav_bas_001")],
        )

        assert result.exit_code == 1, result.output
        assert "Failed gates:" in result.output
        assert "max_speed_mps" in result.output
        assert "max speed 1.943 m/s, over the 1.80 m/s limit" in result.output
        # The source tag is bracketed; Rich must render it literally rather
        # than parsing it as a style tag.
        assert "[rosbag]" in result.output
        # The FAIL: tag is redundant under the heading and is stripped.
        assert "FAIL: max speed" not in result.output
        # Passing gates stay in the reports, not the terminal.
        assert "goal_reached" not in result.output.split("Failed gates:")[1]
        replay_bundle = tmp_path / "out" / "replays" / "wh_nav_bas_001"
        assert f"simsentry replay --bundle {replay_bundle}" in result.output

    def test_inconclusive_gate_block_names_the_unmeasured_gate(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
        from simsentry.runner import ScenarioResult

        inconclusive = ScenarioResult(
            seed_id="wh_nav_bas_002",
            status="error",
            error_message=(
                "gates_inconclusive: collisions "
                "(contact sensor unavailable, collision gate inconclusive)"
            ),
            error_kind="gates_inconclusive",
            gate_evaluation=GateResults(
                verdicts=[
                    GateVerdict(
                        gate_name="collisions",
                        status=GateStatus.SKIPPED,
                        expected="max: 0",
                        actual="no contact data",
                        message="SKIP: contact sensor unavailable, collision gate inconclusive",
                    ),
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.PASSED,
                        expected="true",
                        actual="true",
                        message="PASS: goal_reached=True",
                    ),
                ],
                all_passed=True,
                evaluated=1,
                passed=1,
                failed=0,
                skipped=1,
                inconclusive=1,
                summary="1/2 gates passed, 1 inconclusive",
            ),
        )
        result = self._invoke(tmp_path, monkeypatch, [inconclusive])

        assert result.exit_code == 1, result.output
        assert "Inconclusive gates (no verdict):" in result.output
        block = result.output.split("Inconclusive gates (no verdict):")[1]
        assert "collisions" in block
        assert "contact sensor unavailable" in block
        # The SKIP: tag is redundant under the heading and is stripped.
        assert "SKIP: contact" not in block
        assert "goal_reached" not in block
        assert "Failed gates:" not in result.output
        # Its error text is these gate reasons, so it is not listed twice.
        assert "Errors and timeouts:" not in result.output
        replay_bundle = tmp_path / "out" / "replays" / "wh_nav_bas_002"
        assert f"simsentry replay --bundle {replay_bundle}" in block

    def test_a_server_timeout_error_lists_its_goal_and_its_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A goal with no verdict is listed with the gates, and the error once with its hint."""
        from simsentry.eval.gates import (
            GateStatus,
            GateVerdict,
            gate_results_from_verdicts,
            withhold_goal_verdict,
        )
        from simsentry.runner import ScenarioResult

        gate_eval = withhold_goal_verdict(
            gate_results_from_verdicts(
                [
                    GateVerdict(
                        gate_name="collisions",
                        status=GateStatus.PASSED,
                        expected="max: 0",
                        actual="0 collisions",
                        message="PASS: 0 collisions",
                    ),
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.FAILED,
                        expected="true",
                        actual="false (Nav2 aborted)",
                        message="FAIL: Nav2 aborted the goal, and the robot ended 5.3 m from it [nav2]",
                    ),
                ]
            ),
            "Nav2 ended the navigation when a server missed its acknowledgment window",
        )
        errored = ScenarioResult(
            seed_id="wh_nav_bas_002",
            status="error",
            nav_status="aborted",
            goal_reached=False,
            error_message=(
                "nav2_server_timeout: Nav2 ended the navigation 52 s after goal dispatch because "
                "a server did not acknowledge a request within the behavior tree's window, so "
                "the run has no goal verdict."
            ),
            error_kind="infrastructure",
            gate_evaluation=gate_eval,
        )
        result = self._invoke(tmp_path, monkeypatch, [errored])

        assert result.exit_code == 1, result.output
        results_table = result.output.split("Scenario Results")[1]
        row = _results_rows(results_table, "wh_nav_bas_002")[0]
        assert row[2:5] == ["ERROR", "✗", "1/2 gates passed, 1 inconclusive"]
        inconclusive_block = result.output.split("Inconclusive gates (no verdict):")[1].split(
            "Errors and timeouts:"
        )[0]
        assert "goal_reached" in inconclusive_block
        assert "so the goal has no verdict" in inconclusive_block
        errors_block = result.output.split("Errors and timeouts:")[1]
        assert "nav2_server_timeout: Nav2 ended the navigation 52 s after goal dispatch" in (
            errors_block
        )
        replay_hint = f"simsentry replay --bundle {tmp_path / 'out' / 'replays' / 'wh_nav_bas_002'}"
        assert result.output.count(replay_hint) == 1
        assert replay_hint in errors_block

    def test_a_heartbeat_loss_error_lists_its_goal_and_its_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from simsentry.eval.gates import (
            GateStatus,
            GateVerdict,
            gate_results_from_verdicts,
            withhold_goal_verdict,
        )
        from simsentry.runner import ScenarioResult

        gate_eval = withhold_goal_verdict(
            gate_results_from_verdicts(
                [
                    GateVerdict(
                        gate_name="goal_reached",
                        status=GateStatus.FAILED,
                        expected="true",
                        actual="false (Nav2 aborted)",
                        message="FAIL: Nav2 aborted the goal, and the robot ended 12.8 m from it [stream]",
                    ),
                ]
            ),
            "Nav2's lifecycle manager shut its nodes down after it missed a heartbeat",
        )
        errored = ScenarioResult(
            seed_id="wh_nav_bas_012",
            status="error",
            nav_status="nav2_heartbeat_lost",
            goal_reached=False,
            error_message=(
                "nav2_heartbeat_lost: Nav2's lifecycle manager received no heartbeat from "
                "map_server for 4000 ms and shut down every node it manages, so the run has no "
                "navigation verdict."
            ),
            error_kind="infrastructure",
            gate_evaluation=gate_eval,
        )
        result = self._invoke(tmp_path, monkeypatch, [errored])

        assert result.exit_code == 1, result.output
        inconclusive_block = result.output.split("Inconclusive gates (no verdict):")[1].split(
            "Errors and timeouts:"
        )[0]
        assert "goal_reached" in inconclusive_block
        assert "missed a heartbeat" in inconclusive_block
        errors_block = result.output.split("Errors and timeouts:")[1]
        assert "nav2_heartbeat_lost: Nav2's lifecycle manager received no heartbeat" in errors_block

    def test_all_passing_run_prints_no_block(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from simsentry.runner import ScenarioResult

        result = self._invoke(
            tmp_path,
            monkeypatch,
            [ScenarioResult(seed_id="wh_nav_bas_001", status="passed")],
        )

        assert result.exit_code == 0, result.output
        assert "Failed gates:" not in result.output

    def test_evaluated_all_green_scenario_prints_no_block(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A scenario whose gates ran and all passed is filtered out too, not
        just one that never reached evaluation."""
        result = self._invoke(
            tmp_path,
            monkeypatch,
            [_passing_gate_result("wh_nav_bas_001")],
        )

        assert result.exit_code == 0, result.output
        assert "Failed gates:" not in result.output

    def test_verbose_still_prints_the_block(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """-vv logs a per-scenario gate table during the run.

        The end-of-run summary block is printed either way.
        """
        result = self._invoke(
            tmp_path,
            monkeypatch,
            [_failed_gate_result("wh_nav_bas_001")],
            extra_args=["-vv"],
        )

        assert result.exit_code == 1, result.output
        assert "Failed gates:" in result.output
        assert "max speed 1.943 m/s, over the 1.80 m/s limit" in result.output

    def test_gate_tripping_timeout_is_expanded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A scenario that timed out but recorded a FAILED verdict still shows it.

        The block reads the verdicts, not the scenario status.
        """
        result = self._invoke(
            tmp_path,
            monkeypatch,
            [_failed_gate_result("wh_nav_bas_001", status="timeout")],
        )

        assert "Failed gates:" in result.output
        assert "max speed 1.943 m/s" in result.output

    def test_replay_hint_survives_a_narrow_console(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The one-liner stays on one line in an 80-column CI log, where a
        long report path would otherwise wrap it out of copy-paste range."""
        deep_report = tmp_path / "artifacts" / "verification" / "nightly" / "out"
        result = self._invoke(
            tmp_path,
            monkeypatch,
            [_failed_gate_result("wh_nav_bas_001")],
            columns="80",
            report_dir=deep_report,
        )

        replay_bundle = deep_report / "replays" / "wh_nav_bas_001"
        assert f"simsentry replay --bundle {replay_bundle}" in result.output

    def test_replay_command_omits_the_replay_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``replay`` prints the failed gates but not a replay one-liner.

        The fresh bundle's location is printed just below instead.
        """
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        report_dir = tmp_path / "out"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", engine="gazebo")
        monkeypatch.setattr(
            _cli_mod,
            "run_suite",
            lambda **kw: [_failed_gate_result("wh_nav_bas_001")],
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(report_dir)],
        )

        assert "Failed gates:" in result.output
        assert "max speed 1.943 m/s" in result.output
        assert "--bundle" not in result.output.split("Failed gates:")[1]


def _error_result(seed_id: str, error_message: str, **fields):
    from simsentry.runner import ScenarioResult

    fields.setdefault("error_kind", "infrastructure")
    return ScenarioResult(seed_id=seed_id, status="error", error_message=error_message, **fields)


def _results_rows(output: str, seed_id: str) -> list[list[str]]:
    """Return the cells of every table line that holds *seed_id*."""
    return [
        [cell.strip() for cell in line.split("│")[1:-1]]
        for line in output.splitlines()
        if line.startswith("│") and seed_id in line
    ]


class TestRunErrorsAndTimeouts:
    """Every error and timeout is named below the results table.

    The block prints the first line of the error, or the timeout's reason,
    and the replay one-liner, so a CI log shows what went wrong without the
    report files.
    """

    _invoke = TestRunFailedGateDetail._invoke

    def test_error_prints_its_first_line_and_replay_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        errored = _error_result(
            "wh_nav_bas_001",
            "nav2_exited: the Nav2 launch exited with code 0 16 s after goal dispatch.\n"
            "Log tail:\n[ERROR] second line of the tail",
            nav_status="nav2_exited",
        )
        result = self._invoke(tmp_path, monkeypatch, [errored])

        assert result.exit_code == 1, result.output
        block = result.output.split("Errors and timeouts:")[1]
        assert "wh_nav_bas_001" in block
        assert "nav2_exited: the Nav2 launch exited with code 0 16 s after goal dispatch." in block
        assert "second line of the tail" not in result.output
        replay_bundle = tmp_path / "out" / "replays" / "wh_nav_bas_001"
        assert f"simsentry replay --bundle {replay_bundle}" in block
        assert "Failed gates:" not in result.output

    def test_drive_timeout_prints_its_reason_and_one_replay_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A timeout that also failed a gate keeps its replay hint under the failed gate."""
        timed_out = _failed_gate_result("wh_nav_bas_001", status="timeout").model_copy(
            update={"nav_timeout_reason": "sim_budget_spent", "nav_status": "timeout"}
        )
        result = self._invoke(tmp_path, monkeypatch, [timed_out])

        block = result.output.split("Errors and timeouts:")[1]
        assert "Scenario timed out: the navigation budget ran out in sim time" in block
        assert result.output.count("simsentry replay --bundle") == 1
        assert "--bundle" in result.output.split("Failed gates:")[1].split("Errors")[0]

    def test_setup_timeout_prints_its_message(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from simsentry.runner import ScenarioResult

        timed_out = ScenarioResult(
            seed_id="wh_nav_bas_001",
            status="timeout",
            error_message="Wall-clock budget exhausted before Nav2 launch",
            error_kind="setup_timeout",
        )
        result = self._invoke(tmp_path, monkeypatch, [timed_out])

        block = result.output.split("Errors and timeouts:")[1]
        assert "Wall-clock budget exhausted before Nav2 launch" in block
        assert "simsentry replay --bundle" in block

    def test_long_line_wraps_under_its_indent_and_keeps_a_path_whole(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """At a CI log's 80 columns every wrapped line keeps the indent, no
        line ends in padding, and a path longer than a line is not split."""
        path = "/opt/ros/jazzy/lib/rclcpp_components/component_container_isolated_with_a_long_name"
        errored = _error_result(
            "wh_nav_bas_001",
            "nav2_exited: the Nav2 launch exited with code 0 16 s after goal dispatch. A run "
            "whose navigation stack exited has no navigation verdict. Last line of "
            f"nav2_container.log: process has died [cmd '{path} --ros-args'].",
        )
        result = self._invoke(tmp_path, monkeypatch, [errored], columns="80")

        block = result.output.split("Errors and timeouts:")[1]
        text_lines = block.split("wh_nav_bas_001\n", 1)[1].split("    replay:")[0].splitlines()
        assert len(text_lines) > 2
        assert all(line.startswith("    ") for line in text_lines)
        assert not any(line.endswith(" ") for line in text_lines)
        assert any(path in line for line in text_lines)

    def test_passing_run_prints_no_block(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        result = self._invoke(tmp_path, monkeypatch, [_passing_gate_result("wh_nav_bas_001")])

        assert result.exit_code == 0, result.output
        assert "Errors and timeouts:" not in result.output

    def test_goal_reached_shows_a_dash_without_a_gate_evaluation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A run that ended before its gates were judged has no goal verdict to show."""
        errored = _error_result("wh_nav_bas_001", "engine_exited: gzserver exited.")
        result = self._invoke(
            tmp_path, monkeypatch, [errored, _failed_gate_result("wh_nav_bas_002")]
        )

        results_table = result.output.split("Scenario Results")[1]
        goal_column = 3
        assert _results_rows(results_table, "wh_nav_bas_001")[0][goal_column] == "-"
        assert _results_rows(results_table, "wh_nav_bas_002")[0][goal_column] == "✗"

    def test_replay_command_prints_the_block_without_a_replay_hint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        report_dir = tmp_path / "out"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", engine="gazebo")
        errored = _error_result("wh_nav_bas_001", "engine_exited: gzserver exited.")
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: [errored])

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(report_dir)],
        )

        block = result.output.split("Errors and timeouts:")[1]
        assert "engine_exited: gzserver exited." in block
        assert "--bundle" not in block


class TestSeedIdColumn:
    """A seed id is never cut, so the digits that tell seeds apart survive a CI log."""

    _invoke = TestRunFailedGateDetail._invoke

    @pytest.mark.parametrize("columns", ["80", "40"])
    def test_run_tables_keep_the_id_whole(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        columns: str,
    ) -> None:
        from simsentry.runner import ScenarioResult

        failed = _failed_gate_result("wh_nav_bas_001").model_copy(
            update={"nav_status": "nav_goal_handshake_lost"}
        )
        results = [failed, ScenarioResult(seed_id="wh_nav_bas_002", status="passed")]
        result = self._invoke(tmp_path, monkeypatch, results, columns=columns)

        seed_table, results_table = result.output.split("Scenario Results")
        for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002"):
            assert _results_rows(seed_table, seed_id), seed_table
            assert _results_rows(results_table, seed_id), results_table

    def test_validate_table_keeps_the_id_whole(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "suite", ["wh_nav_bas_001"])

        runner = CliRunner(env={"COLUMNS": "40"})
        result = runner.invoke(main, ["validate", "--suite", str(suite)])

        assert result.exit_code == 0, result.output
        assert _results_rows(result.output, "wh_nav_bas_001"), result.output

    def test_replay_list_keeps_the_id_whole(self, tmp_path: Path) -> None:
        report_dir = tmp_path / "a" / "long" / "report" / "directory" / "output"
        _write_bundle(report_dir, "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "80"})
        result = runner.invoke(main, ["replay", "--list", "--report", str(report_dir)])

        assert result.exit_code == 0, result.output
        assert _results_rows(result.output, "wh_nav_bas_001"), result.output


class TestRunParallelRecap:
    """The recap's 'Parallel' line only appears when the run will actually
    parallelize, matching the runner's routing."""

    def test_gazebo_single_seed_omits_parallel_line(
        self,
        tmp_path: Path,
    ) -> None:
        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(suite), "--engine", "gazebo", "--parallel", "4", "--dry-run"],
        )
        assert result.exit_code == 0, result.output
        assert "Parallel" not in result.output  # runs sequentially

    def test_gazebo_multi_seed_shows_parallel_line(
        self,
        tmp_path: Path,
    ) -> None:
        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001", "wh_nav_bas_002"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(suite), "--engine", "gazebo", "--parallel", "4", "--dry-run"],
        )
        assert result.exit_code == 0, result.output
        assert "Parallel" in result.output
        assert "4 workers" in result.output

    def test_gazebo_single_seed_with_reps_shows_parallel_line(
        self,
        tmp_path: Path,
    ) -> None:
        """reps>1 parallelizes a single seed across re-runs, so the line shows."""
        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--engine",
                "gazebo",
                "--parallel",
                "4",
                "--reps",
                "2",
                "--dry-run",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Parallel" in result.output


class TestRunOverSubscribed:
    """A pool the host cannot hold fails cleanly via the pool's message, not a
    raw traceback."""

    def test_oversubscribed_parallel_renders_clean_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli_mod, "write_junit_report", lambda *a, **k: None)

        def _boom(**kw):
            raise ValueError(
                "This container allows 1200 processes and threads (/sys/fs/cgroup/pids.max) "
                "and 120 are in use. 4 workers need about 1336: 334 each on 28 CPUs. "
                "Run with --parallel 3 or lower, or raise the container's limit."
            )

        monkeypatch.setattr(_cli_mod, "run_suite", _boom)

        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001", "wh_nav_bas_002"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--engine",
                "gazebo",
                "--parallel",
                "2",
                "--report",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 1, result.output
        assert "Cannot start run" in result.output
        assert "This container allows 1200 processes and threads" in result.output
        assert not isinstance(result.exception, ValueError)  # no raw traceback


class TestProLicenseGating:
    """JSON and HTML evidence reports check the Pro license, as the generator
    does. Installing the package is not enough."""

    def test_run_json_format_fails_on_invalid_license(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: False)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--format", "json"],
        )

        assert result.exit_code == 1
        assert "license check failed" in result.output

    def test_report_html_fails_on_invalid_license(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_html_reporter", lambda: object())
        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: False)

        input_dir = tmp_path / "out"
        input_dir.mkdir()
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(input_dir), "--format", "html"],
        )

        assert result.exit_code == 1
        assert "license check failed" in result.output

    def test_run_isaac_engine_fails_on_invalid_license(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: False)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--engine", "isaac", "--suite", str(dir_a)],
        )

        assert result.exit_code == 1
        assert "license check failed" in result.output


class TestReplayEngine:
    def _capture_run_suite(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        return captured

    def test_replay_reruns_on_recorded_engine(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "isaac")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert captured.get("engine") == "isaac", result.output

    def test_replay_engine_flag_overrides_recorded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "isaac")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--engine", "gazebo"],
        )

        assert captured.get("engine") == "gazebo", result.output

    def test_an_isaac_bundle_is_refused_when_pro_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        captured = self._capture_run_suite(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: None)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "isaac")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert result.exit_code == 1, result.output
        assert "The Isaac Sim engine is a Pro feature." in result.output
        assert captured == {}

    def test_an_isaac_bundle_replays_on_gazebo_when_pro_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        captured = self._capture_run_suite(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_isaac_suite_runner", lambda: None)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "isaac")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--engine", "gazebo"],
        )

        assert captured.get("engine") == "gazebo", result.output

    def test_an_isaac_bundle_is_refused_on_an_invalid_license(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        captured = self._capture_run_suite(monkeypatch)
        monkeypatch.setattr(_cli_mod, "_get_pro_license_check", lambda: lambda: False)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "isaac")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert result.exit_code == 1, result.output
        assert "license check failed" in result.output
        assert captured == {}

    def test_replay_keep_work_dir_reaches_run_suite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle), "--keep-work-dir"])

        assert captured.get("keep_work_dir") is True, result.output

    def test_replay_defaults_to_gazebo_when_engine_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert captured.get("engine") == "gazebo", result.output

    def test_an_interrupted_replay_exits_130_and_names_its_bundle(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        order: list[str] = []
        monkeypatch.setattr(_cli_mod, "mark_run_processes", lambda: order.append("mark"))
        monkeypatch.setattr(
            _cli_mod,
            "install_interrupt_handlers",
            lambda hold=False: order.append(f"handlers hold={hold}"),
        )
        monkeypatch.setattr(_cli_mod, "end_interrupt_hold", lambda: order.append("end hold"))
        monkeypatch.setattr(_cli_mod, "kill_marked_processes", lambda: order.append("kill"))

        def _interrupted(**kw):
            order.append("run")
            raise KeyboardInterrupt("SIGTERM")

        monkeypatch.setattr(_cli_mod, "run_suite", _interrupted)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", None)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["replay", "--bundle", str(bundle), "--report", str(tmp_path / "output")]
        )

        assert result.exit_code == 130, result.output
        assert order == ["mark", "handlers hold=True", "end hold", "run", "kill"]
        assert "Interrupted by SIGTERM." in result.output
        assert "replay_runs" in result.output

    def test_a_signal_during_the_replays_setup_exits_130_before_it_starts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _restore_signal_handlers,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.adapters import process_group as pg

        monkeypatch.setattr(_cli_mod, "install_interrupt_handlers", pg.install_interrupt_handlers)
        monkeypatch.setattr(_cli_mod, "end_interrupt_hold", pg.end_interrupt_hold)
        killed: list[str] = []
        monkeypatch.setattr(_cli_mod, "kill_marked_processes", lambda: killed.append("kill"))
        load_bundle = _cli_mod.load_replay_bundle

        def _signaled_while_loading(path):
            os.kill(os.getpid(), signal.SIGTERM)
            return load_bundle(path)

        monkeypatch.setattr(_cli_mod, "load_replay_bundle", _signaled_while_loading)
        started: list[str] = []
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: started.append("run"))
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", None)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["replay", "--bundle", str(bundle), "--report", str(tmp_path / "output")]
        )

        assert result.exit_code == 130, result.output
        assert started == []
        assert killed == ["kill"]
        assert "Interrupted by SIGTERM before the replay started." in result.output
        assert "replay_runs" not in result.output

    def test_replay_rejects_unknown_bundle_engine(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A corrupt bundle engine is reported cleanly, not as a raw traceback."""
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "nope")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert result.exit_code == 1, result.output
        assert "result.json cannot be read: field 'engine'" in " ".join(result.output.split())
        assert captured.get("engine") is None, result.output  # never ran

    def test_replay_rejects_nonconforming_seed_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--seed`` becomes a path component under replays/.

        A value shaped like a path traversal must be rejected before the join.
        """
        captured = self._capture_run_suite(monkeypatch)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--seed", "../evil", "--report", str(tmp_path)],
        )

        assert result.exit_code == 1, result.output
        assert "Invalid seed id" in result.output
        assert captured.get("engine") is None, result.output  # never ran

    def test_replay_timeout_zero_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--timeout", "0"],
        )

        assert result.exit_code == 1, result.output
        assert "must be >= 1" in result.output


class TestReplayRobot:
    """Replay resolves the robot under test: flag > bundle > config > default.

    Silently defaulting the robot would re-verify the wrong geometry, so the
    bundle's recorded ``robot_model`` wins over the local config.
    """

    def _capture_run_suite(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        import simsentry.cli as _cli_mod

        captured: dict = {}
        monkeypatch.setattr(_cli_mod, "run_suite", lambda **kw: captured.update(kw) or [])
        return captured

    def _replayed_robot(self, captured: dict) -> str:
        cfg = captured.get("project_config")
        assert cfg is not None
        return cfg.robot.model

    def test_flag_overrides_bundle(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(
            tmp_path / "output",
            "wh_nav_bas_001",
            "gazebo",
            robot_model="turtlebot3_burger",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--robot", "turtlebot3_waffle"],
        )

        assert self._replayed_robot(captured) == "turtlebot3_waffle", result.output

    def test_bundle_overrides_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(
            tmp_path / "output",
            "wh_nav_bas_001",
            "gazebo",
            robot_model="turtlebot3_burger",
        )
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: turtlebot3_waffle\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--config", str(cfg)],
        )

        assert self._replayed_robot(captured) == "turtlebot3_burger", result.output

    def test_config_used_when_bundle_has_no_robot(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: turtlebot3_burger\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--config", str(cfg)],
        )

        assert self._replayed_robot(captured) == "turtlebot3_burger", result.output
        assert "robot turtlebot3_burger (from simsentry.yaml)" in result.output

    def test_default_when_no_flag_bundle_or_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured = self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert self._replayed_robot(captured) == "turtlebot3_waffle", result.output
        assert "robot turtlebot3_waffle (the default)" in result.output

    def test_replay_reports_robot_and_source(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The resolved robot and where it came from are printed, so a wrong
        robot is visible before the (long) sim run starts."""
        self._capture_run_suite(monkeypatch)
        bundle = _write_bundle(
            tmp_path / "output",
            "wh_nav_bas_001",
            "gazebo",
            robot_model="turtlebot3_burger",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle)])

        assert "robot turtlebot3_burger (from the bundle)" in result.output


class TestReplayBundleSafety:
    """A replayed bundle is read-only input. The fresh bundle goes to replay_runs/."""

    def _run_suite_that_saves(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Stub run_suite with the runner's own bundle-saving and sidecar calls."""
        import simsentry.cli as _cli_mod
        from simsentry.reports.replay import save_replay_bundle, write_suite_run_sidecar
        from simsentry.runner import ScenarioResult

        def _fake_run_suite(**kw):
            results = []
            for seed in kw["seeds"]:
                result = ScenarioResult(seed_id=seed.id, status="passed", engine=kw["engine"])
                save_replay_bundle(
                    seed=seed,
                    result=result,
                    output_dir=kw["replay_dir"],
                    seed_yaml_path=kw["seed_yaml_paths"][seed.id],
                )
                results.append(result)
            write_suite_run_sidecar(kw["replay_dir"], "2026-07-14T09:00:00+00:00", 12.5)
            return results

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

    def test_fresh_bundle_lands_outside_the_source(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from simsentry.reports.bundle_reader import load_replay_bundle

        self._run_suite_that_saves(monkeypatch)
        report_dir = tmp_path / "output"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", "gazebo")
        source_seed = (bundle / "seed.yaml").read_text(encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(report_dir)],
        )

        assert result.exit_code == 0, result.output
        fresh = report_dir / "replay_runs" / "replays" / "wh_nav_bas_001"
        assert (fresh / "result.json").is_file()
        # Source bundle survives byte-identical and still loads.
        assert (bundle / "seed.yaml").read_text(encoding="utf-8") == source_seed
        assert load_replay_bundle(bundle).result.status == "passed"

    def test_bundle_replays_twice(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The second replay of a bundle must not trip over a seed.yaml the
        first replay deleted."""
        self._run_suite_that_saves(monkeypatch)
        report_dir = tmp_path / "output"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        args = ["replay", "--bundle", str(bundle), "--report", str(report_dir)]
        first = runner.invoke(main, args)
        second = runner.invoke(main, args)

        assert first.exit_code == 0, first.output
        assert second.exit_code == 0, second.output
        assert "missing required file" not in second.output

    def test_unchanged_message_names_both_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._run_suite_that_saves(monkeypatch)
        report_dir = tmp_path / "output"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", "gazebo")

        # Wide enough that Rich cannot wrap either path out of the assertion.
        runner = CliRunner(env={"COLUMNS": "400"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(report_dir)],
        )

        assert "is unchanged" in result.output, result.output
        assert str(report_dir / "replay_runs" / "replays" / "wh_nav_bas_001") in result.output

    def test_in_place_overwrite_is_not_claimed_unchanged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Replaying a replay-run bundle with the report dir set to its own root
        makes source and destination the same directory.

        That is the one case where the source is overwritten, and the message
        must say so.
        """
        self._run_suite_that_saves(monkeypatch)
        replay_runs = tmp_path / "output" / "replay_runs"
        bundle = _write_bundle(replay_runs, "wh_nav_bas_001", "gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(tmp_path / "output")],
        )

        assert result.exit_code == 0, result.output
        assert "overwritten in place" in result.output
        assert "is unchanged" not in result.output
        # Overwritten, not corrupted: the bundle still replays.
        assert (bundle / "seed.yaml").is_file()

    def test_replay_does_not_clobber_the_run_suite_sidecar(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A replay writes its own sidecar under replay_runs/, leaving the run's
        wall-clock (which the reporters prefer over summed durations) intact."""
        import json

        self._run_suite_that_saves(monkeypatch)
        report_dir = tmp_path / "output"
        bundle = _write_bundle(report_dir, "wh_nav_bas_001", "gazebo")
        run_sidecar = report_dir / "replays" / "suite_run.json"
        run_sidecar.write_text(json.dumps({"wall_time_s": 903.5}), encoding="utf-8")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["replay", "--bundle", str(bundle), "--report", str(report_dir)],
        )

        assert result.exit_code == 0, result.output
        assert json.loads(run_sidecar.read_text(encoding="utf-8"))["wall_time_s"] == 903.5
        replay_sidecar = report_dir / "replay_runs" / "replays" / "suite_run.json"
        assert json.loads(replay_sidecar.read_text(encoding="utf-8"))["wall_time_s"] == 12.5


class TestRunFinalReportScoping:
    """run's final XML covers only the results of the current invocation.

    A stale bundle in a shared workspace must never appear as a testcase.
    """

    def test_stale_bundles_not_swept_into_final_xml(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod
        from simsentry.runner import ScenarioResult

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")

        report_dir = tmp_path / "output"
        # A green bundle left behind by an earlier run in this workspace.
        _write_bundle(report_dir, "wh_nav_bas_099", engine="gazebo")

        def _fake_run_suite(**kw):
            result = ScenarioResult(
                seed_id="wh_nav_bas_001",
                status="passed",
                suite_started_at=kw.get("suite_started_at"),
            )
            if kw.get("on_result") is not None:
                kw["on_result"](0, result)
            return [result]

        monkeypatch.setattr(_cli_mod, "run_suite", _fake_run_suite)

        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["run", "--suite", str(dir_a), "--report", str(report_dir)],
        )
        assert result.exit_code == 0, result.output

        xml_text = (report_dir / "simsentry_results.xml").read_text(encoding="utf-8")
        assert "wh_nav_bas_001" in xml_text
        assert "wh_nav_bas_099" not in xml_text

    def test_report_command_remains_the_accumulator(
        self,
        tmp_path: Path,
    ) -> None:
        """`simsentry report --all-replays` sweeps every bundle on disk.

        That is the explicit way to regenerate reports from bundles.
        """
        report_dir = tmp_path / "output"
        _write_bundle(report_dir, "wh_nav_bas_098", engine="gazebo")
        _write_bundle(report_dir, "wh_nav_bas_099", engine="gazebo")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(report_dir), "--format", "junit", "--all-replays"],
        )
        assert result.exit_code == 0, result.output

        xml_text = (report_dir / "simsentry_results.xml").read_text(encoding="utf-8")
        assert "wh_nav_bas_098" in xml_text
        assert "wh_nav_bas_099" in xml_text


from simsentry.cli import _gate_summary  # noqa: E402
from simsentry.eval.gates import SitePolicy  # noqa: E402
from simsentry.scenarios.loader import load_seed  # noqa: E402

_SITE_BLOCK = (
    "site:\n  speed_limit_mps: 1.5\n  speed_zone_limits_mps:\n    pedestrian_crossing: 0.5\n"
)


def _speed_seed_yaml(seed_id: str, ceiling: float = 1.2) -> str:
    """Return a schema-valid seed with a run-wide speed ceiling and a speed zone."""
    return textwrap.dedent(f"""\
        id: {seed_id}
        pack: warehouse_nav_v1
        seed: 100000002
        layout:
          archetype: wide_industrial
          aisle_width_m: 3.0
          shelf_height_m: 2.0
          num_aisles: 4
          speed_zones:
            - {{x_min: -1.0, x_max: 1.0, y_min: -7.0, y_max: -5.0,
               class: pedestrian_crossing, max_speed_mps: 0.3}}
        actors:
          robot:
            start: {{x: 0.0, y: 0.0, yaw: 0.0}}
            goal:  {{x: 0.0, y: -12.0, yaw: 0.0}}
        constraints:
          max_runtime_s: 60
        gates:
          goal_reached: true
          max_speed_mps: {{max: {ceiling}}}
          speed_zone_violation: {{max: 0}}
        tags: [basic]
    """)


class TestSitePolicyWiring:
    """The site policy and robot top speed are resolved once in the CLI.

    They are then passed to the runner, which never re-reads the config.
    """

    def _stub_execution(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        captured: dict = {}
        monkeypatch.setattr(_cli, "run_suite", lambda **kw: captured.update(kw) or [])
        monkeypatch.setattr(_cli, "emit_reports", lambda **_: None)
        monkeypatch.setattr(_cli, "write_junit_report", lambda *a, **k: None)
        monkeypatch.setattr(_cli.shutil, "which", lambda _: "/usr/bin/ros2")
        return captured

    def test_run_passes_site_policy_and_top_speed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", _ROBOT_BLOCK + _SITE_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert captured.get("site_policy") == SitePolicy(
            speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.5}
        ), result.output
        assert captured.get("robot_top_speed_mps") == pytest.approx(0.26), result.output
        assert captured.get("robot_top_speed_source") == "profile", result.output
        assert "Site policy   : limit 1.50 m/s; zones pedestrian_crossing 0.50 m/s" in (
            result.output
        )
        assert "Top speed     : 0.26 m/s" in result.output

    def test_run_without_site_block_passes_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(tmp_path / "simsentry.yaml", _ROBOT_BLOCK + "site:\n")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert "site_policy" in captured, result.output
        assert captured["site_policy"] is None
        assert "Site policy" not in result.output

    def test_run_site_clearance_floor_is_passed_and_printed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            _ROBOT_BLOCK + "site:\n  speed_limit_mps: 1.5\n  min_clearance_m: 0.4\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert captured.get("site_policy") == SitePolicy(speed_limit_mps=1.5, min_clearance_m=0.4)
        assert "Site policy   : limit 1.50 m/s; clearance 0.40 m" in result.output

    def test_config_top_speed_outranks_the_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = self._stub_execution(monkeypatch)
        dir_a = _write_suite(tmp_path / "a", ["wh_nav_bas_001"])
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: turtlebot3_waffle\n  top_speed_mps: 1.5\n",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--suite", str(dir_a), "--config", str(cfg)])

        assert captured.get("robot_top_speed_mps") == 1.5, result.output
        assert captured.get("robot_top_speed_source") == "config", result.output
        assert (
            "Top speed     : 1.50 m/s (from robot.top_speed_mps in simsentry.yaml)" in result.output
        )

    def test_replay_applies_the_current_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict = {}
        monkeypatch.setattr(_cli, "run_suite", lambda **kw: captured.update(kw) or [])
        bundle = _write_bundle(tmp_path / "output", "wh_nav_bas_001", "gazebo")
        cfg = _write_config(tmp_path / "simsentry.yaml", _ROBOT_BLOCK + _SITE_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["replay", "--bundle", str(bundle), "--config", str(cfg)])

        assert captured.get("site_policy") == SitePolicy(
            speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.5}
        ), result.output
        assert captured.get("robot_top_speed_mps") == pytest.approx(0.26), result.output
        assert captured.get("robot_top_speed_source") == "profile", result.output
        assert "Policy   : top speed 0.26 m/s (from the robot profile)" in result.output
        assert "site policy limit 1.50 m/s" in result.output

    def test_generate_passes_the_site_policy_to_the_generator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The header note is measured against the policy a run would apply."""
        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )
        cfg = _write_config(tmp_path / "simsentry.yaml", _ROBOT_BLOCK + _SITE_BLOCK)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][8] == SitePolicy(
            speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.5}
        )
        assert "Site policy: limit 1.50 m/s; zones pedestrian_crossing 0.50 m/s" in result.output

    def test_generate_without_a_site_block_passes_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple] = []
        monkeypatch.setattr(
            _cli,
            "_get_scenario_generator",
            lambda: lambda *a: calls.append(a) or [],
        )
        cfg = _write_config(tmp_path / "simsentry.yaml", _ROBOT_BLOCK + "site:\n")

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "generate",
                "--taxonomy",
                "warehouse_nav",
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls[0][8] is None
        assert "Site policy" not in result.output

    def test_gate_summary_token(self, tmp_path: Path) -> None:
        seed_file = tmp_path / "wh_nav_bas_913.yaml"
        seed_file.write_text(_speed_seed_yaml("wh_nav_bas_913"), encoding="utf-8")
        assert _gate_summary(load_seed(seed_file)) == "sz≤0 goal spd≤1.2"


class TestValidateStrict:
    """``validate --strict`` builds the SDF world and the map of every seed."""

    @pytest.mark.parametrize("seed_id", ["wh_nav_bas_001", "wh_nav_bas_011", "wh_nav_bas_014"])
    def test_every_archetype_gets_a_world_and_a_map(self, tmp_path: Path, seed_id: str) -> None:
        """One shipped seed each for tight_aisle, mixed_flow and wide_industrial."""
        validation = _cli._validate_one(
            BUILTIN_SEEDS_DIR / f"{seed_id}.yaml", strict=True, verbose=False, tmp_root=tmp_path
        )

        assert validation.world_ok, validation.world_error
        assert validation.map_ok, validation.map_error
        assert validation.map_error == ""
        assert (tmp_path / seed_id / "validate_map.pgm").is_file()

    def test_a_map_that_fails_fails_the_seed_by_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _no_map(*args, **kwargs) -> None:
            raise ValueError("grid too small")

        monkeypatch.setattr(_cli, "generate_map", _no_map)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["validate", "--strict", "--seed", str(BUILTIN_SEEDS_DIR / "wh_nav_bas_001.yaml")],
        )

        assert result.exit_code == 1, result.output
        assert "grid too small" in result.output


class TestValidateRobotAdvisory:
    """``validate`` names the speed gates the robot under test is not expected to trip."""

    def _seed(self, tmp_path: Path, ceiling: float = 1.2) -> Path:
        seed_file = tmp_path / "wh_nav_bas_914.yaml"
        seed_file.write_text(_speed_seed_yaml("wh_nav_bas_914", ceiling), encoding="utf-8")
        return seed_file

    def test_unreachable_gates_listed_without_failing(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(self._seed(tmp_path))])

        assert result.exit_code == 0, result.output
        assert "Speed gates (turtlebot3_waffle, top speed 0.26 m/s" in result.output
        assert (
            "[NOTE] not expected to trip on turtlebot3_waffle: max_speed_mps limit 1.20 m/s is "
            "above the robot's 0.26 m/s top speed." in result.output
        )
        assert "[WARN] not expected to trip" not in result.output
        assert (
            "not expected to trip on turtlebot3_waffle: speed_zone_violation zone 0 "
            "(pedestrian_crossing) limit 0.30 m/s is above the robot's 0.26 m/s top speed"
        ) in result.output
        assert "cannot trip" not in result.output
        row = next(line for line in result.output.splitlines() if "wh_nav_bas_914" in line)
        assert "PASS" in row

    def test_live_gates_say_so(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path, ceiling=0.18))]
        )

        assert result.exit_code == 0, result.output
        # The 0.18 ceiling also pulls the zone limit below the robot's top speed.
        assert "Every speed gate and zone can trip on this robot." in result.output
        assert "unreachable" not in result.output

    def test_site_policy_from_config_applies(self, tmp_path: Path) -> None:
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            _ROBOT_BLOCK + "site:\n  speed_zone_limits_mps:\n    pedestrian_crossing: 0.15\n",
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert (
            "max_speed_mps limit 1.20 m/s is above the robot's 0.26 m/s top speed" in result.output
        )
        assert "speed_zone_violation" not in result.output.split("Speed gates")[1]

    def test_robot_flag_selects_the_robot(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["validate", "--seed", str(self._seed(tmp_path)), "--robot", "turtlebot3_burger"],
        )

        assert result.exit_code == 0, result.output
        assert "Speed gates (turtlebot3_burger, top speed 0.22 m/s" in result.output
        assert (
            "not expected to trip on turtlebot3_burger: max_speed_mps limit 1.20 m/s is above the robot's 0.22 m/s top speed"
            in result.output
        )

    def test_unknown_top_speed_prints_one_note(self, tmp_path: Path) -> None:
        cfg = _write_config(
            tmp_path / "simsentry.yaml", "robot:\n  model: custom\n  urdf_path: r.urdf\n"
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert "Speed gates: top speed unknown for custom" in result.output
        assert "unreachable" not in result.output

    def test_config_top_speed_feeds_the_advisory(self, tmp_path: Path) -> None:
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: custom\n  urdf_path: r.urdf\n  top_speed_mps: 1.5\n",
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert (
            "Speed gates (custom, top speed 1.50 m/s from robot.top_speed_mps in simsentry.yaml)"
            in result.output
        )
        assert "not expected to trip on custom" not in result.output
        assert "Every speed gate and zone can trip on this robot." in result.output

    def test_unverified_zones_warn_in_coherence_section(self, tmp_path: Path) -> None:
        seed_text = _speed_seed_yaml("wh_nav_bas_915").replace(
            "  speed_zone_violation: {max: 0}\n", ""
        )
        seed_file = tmp_path / "wh_nav_bas_915.yaml"
        seed_file.write_text(seed_text, encoding="utf-8")
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(seed_file)])

        assert result.exit_code == 0, result.output
        assert "Coherence warnings (advisory)" in result.output
        assert "unverified without gates.speed_zone_violation" in result.output

    def test_off_route_speed_zone_warns_in_coherence_section(self, tmp_path: Path) -> None:
        seed_text = _speed_seed_yaml("wh_nav_bas_916").replace(
            "{x_min: -1.0, x_max: 1.0, y_min: -7.0, y_max: -5.0,",
            "{x_min: 500.0, x_max: 501.0, y_min: 500.0, y_max: 501.0,",
        )
        seed_file = tmp_path / "wh_nav_bas_916.yaml"
        seed_file.write_text(seed_text, encoding="utf-8")
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(seed_file)])

        assert result.exit_code == 0, result.output
        assert "Coherence warnings (advisory)" in result.output
        assert "speed zone 0 (pedestrian_crossing) core misses the plausible route" in result.output


def _envelope_seed_yaml(seed_id: str) -> str:
    """Return a schema-valid tight-aisle seed whose route crosses the warehouse."""
    return textwrap.dedent(f"""\
        id: {seed_id}
        pack: warehouse_nav_v1
        seed: 100000003
        layout:
          archetype: tight_aisle
          aisle_width_m: 1.7
          shelf_height_m: 2.0
          num_aisles: 6
        actors:
          robot:
            start: {{x: -9.4, y: 10.5, yaw: 0.0}}
            goal:  {{x: 9.4, y: -10.5, yaw: 0.0}}
        constraints:
          max_runtime_s: 600
        gates:
          goal_reached: true
        tags: [basic]
    """)


_WIDE_ROBOT_BLOCK = (
    "robot:\n"
    "  model: turtlebot3_waffle\n"
    "  footprint: [[0.85, 0.6], [0.85, -0.6], [-0.85, -0.6], [-0.85, 0.6]]\n"
)


class TestValidateRobotEnvelope:
    """``validate`` names the seeds the robot under test is too wide to drive."""

    def _seed(self, tmp_path: Path) -> Path:
        seed_file = tmp_path / "wh_nav_bas_916.yaml"
        seed_file.write_text(_envelope_seed_yaml("wh_nav_bas_916"), encoding="utf-8")
        return seed_file

    def test_reference_robot_fits_every_seed(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(self._seed(tmp_path))])

        assert result.exit_code == 0, result.output
        assert (
            "Robot envelope (turtlebot3_waffle, 0.27 x 0.31 m body, 0.48 m planning radius "
            "from its 0.38 m costmap robot_radius):"
        ) in result.output
        assert "this robot fits every seed's route" in result.output
        assert "Envelope" in result.output

    def test_the_users_nav2_params_leave_the_outlines_radius(self, tmp_path: Path) -> None:
        params = tmp_path / "nav2_params.yaml"
        params.write_text("amcl:\n  ros__parameters:\n    alpha1: 0.2\n", encoding="utf-8")
        cfg = _write_config(tmp_path / "simsentry.yaml", f"navigation:\n  nav2_params: {params}\n")
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert (
            "Robot envelope (turtlebot3_waffle, 0.27 x 0.31 m body, 0.28 m planning radius):"
        ) in result.output

    def test_a_robot_too_wide_fails_the_seed(self, tmp_path: Path) -> None:
        cfg = _write_config(tmp_path / "simsentry.yaml", _WIDE_ROBOT_BLOCK)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 1, result.output
        assert "robot_out_of_envelope" in result.output
        assert "too wide for 1 seed(s): wh_nav_bas_916" in result.output
        row = next(line for line in result.output.splitlines() if "wh_nav_bas_916" in line)
        assert "FAIL" in row

    def test_an_unknown_outline_says_what_to_set(self, tmp_path: Path) -> None:
        cfg = _write_config(
            tmp_path / "simsentry.yaml", "robot:\n  model: custom\n  urdf_path: r.urdf\n"
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert "Robot envelope: outline unknown for custom" in result.output
        assert "set robot.footprint" in result.output
        assert "Envelope" not in result.output

    def test_an_unknown_robot_model_fails_by_name(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--robot", "waffle_typo"]
        )

        assert result.exit_code == 1, result.output
        assert "Unknown robot model 'waffle_typo'" in result.output
        assert "turtlebot3_waffle" in result.output
        assert "outline unknown" not in result.output

    def test_an_unreadable_collision_mesh_fails_by_name(self, tmp_path: Path) -> None:
        (tmp_path / "r.urdf").write_text(
            '<robot name="r"><link name="base_link"><collision><geometry>'
            '<mesh filename="meshes/body.dae"/></geometry></collision></link></robot>',
            encoding="utf-8",
        )
        cfg = _write_config(
            tmp_path / "simsentry.yaml", "robot:\n  model: custom\n  urdf_path: r.urdf\n"
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 1, result.output
        assert "link 'base_link' uses meshes/body.dae" in result.output
        assert "Set robot.footprint in simsentry.yaml" in result.output


from simsentry.doctor import DoctorFinding, UsdContractReport  # noqa: E402
from simsentry.robot_outline import OUTLINE_SOURCE_USD, RobotOutline  # noqa: E402

_USD_ROBOT_CONFIG = "robot:\n  model: custom\n  isaac_usd_path: robot.usda\nengine: isaac\n"


def _usd_inspector(findings: list[DoctorFinding], outline: RobotOutline | None):
    def inspector(usd_ref: str, base_frame: str, *, exclude_links):
        return UsdContractReport(usd_ref=usd_ref, findings=findings, outline=outline)

    return inspector


class TestValidateUsdContract:
    """``validate`` prints the USD contract check for a custom Isaac robot."""

    def _seed(self, tmp_path: Path) -> Path:
        seed_file = tmp_path / "wh_nav_bas_917.yaml"
        seed_file.write_text(_envelope_seed_yaml("wh_nav_bas_917"), encoding="utf-8")
        return seed_file

    def test_table_lists_findings_and_the_outline_feeds_the_envelope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        findings = [
            DoctorFinding(check="usd-chassis-prim", level="error", message="No prim named 'x'."),
            DoctorFinding(check="usd-lidar", level="warning", message="No lidar prim found."),
            DoctorFinding(check="usd-odom", level="info", message="publishes /odom."),
        ]
        outline = RobotOutline(
            footprint=[(0.15, 0.1), (0.15, -0.1), (-0.15, -0.1), (-0.15, 0.1)],
            footprint_source=OUTLINE_SOURCE_USD,
        )
        monkeypatch.setattr(
            "simsentry.doctor._get_isaac_usd_contract_inspector",
            lambda: _usd_inspector(findings, outline),
        )
        cfg = _write_config(tmp_path / "simsentry.yaml", _USD_ROBOT_CONFIG)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert f"USD contract ({tmp_path / 'robot.usda'}):" in result.output
        assert "[FAIL] usd-chassis-prim" in result.output
        assert "No prim named 'x'." in result.output
        assert "[WARN] usd-lidar" in result.output
        assert "[INFO] usd-odom" in result.output
        assert "advisory only; the contract check never fails a seed" in result.output
        assert "Robot envelope (custom, 0.30 x 0.20 m body" in result.output

    def test_without_pro_the_table_is_one_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        cfg = _write_config(tmp_path / "simsentry.yaml", _USD_ROBOT_CONFIG)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert "[INFO] usd-lint-unavailable" in result.output
        assert "ships in simsentry-pro" in result.output
        assert "Robot envelope: outline unknown for custom" in result.output

    def test_no_isaac_usd_no_table(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(self._seed(tmp_path))])

        assert result.exit_code == 0, result.output
        assert "USD contract" not in result.output


class TestValidateNav2Frames:
    """``validate`` prints the Nav2 base frame check for an Isaac project."""

    _CONFIG = (
        "robot:\n  model: custom\n  urdf_path: robot.urdf\n"
        "navigation:\n  nav2_params: nav2_params.yaml\nengine: isaac\n"
    )

    def _project(self, tmp_path: Path, nav2_text: str) -> Path:
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="base_link"/></robot>', encoding="utf-8"
        )
        (tmp_path / "nav2_params.yaml").write_text(nav2_text, encoding="utf-8")
        return _write_config(tmp_path / "simsentry.yaml", self._CONFIG)

    def _seed(self, tmp_path: Path) -> Path:
        seed_file = tmp_path / "wh_nav_bas_918.yaml"
        seed_file.write_text(_envelope_seed_yaml("wh_nav_bas_918"), encoding="utf-8")
        return seed_file

    def _run(self, tmp_path: Path, nav2_text: str):
        cfg = self._project(tmp_path, nav2_text)
        runner = CliRunner(env={"COLUMNS": "200"})
        return runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

    def test_mismatch_is_printed_under_the_params_file(self, tmp_path: Path) -> None:
        result = self._run(
            tmp_path, "amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n"
        )

        assert result.exit_code == 0, result.output
        assert f"Nav2 frames ({tmp_path / 'nav2_params.yaml'}):" in result.output
        assert "[WARN] nav2-base-frame" in result.output
        assert "advisory only; the frame check never fails a seed" in result.output

    def test_agreeing_frames_print_the_info_row(self, tmp_path: Path) -> None:
        result = self._run(tmp_path, "amcl:\n  ros__parameters:\n    base_frame_id: base_link\n")

        assert result.exit_code == 0, result.output
        assert "[INFO] nav2-base-frame" in result.output

    def test_no_block_on_gazebo(self, tmp_path: Path) -> None:
        cfg_text = self._CONFIG.replace("engine: isaac\n", "")
        (tmp_path / "robot.urdf").write_text(
            '<robot name="r"><link name="base_link"/></robot>', encoding="utf-8"
        )
        (tmp_path / "nav2_params.yaml").write_text(
            "amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n", encoding="utf-8"
        )
        cfg = _write_config(tmp_path / "simsentry.yaml", cfg_text)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert "Nav2 frames" not in result.output

    def test_usd_robot_gets_the_block_without_engine_in_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A robot described by a USD alone runs on Isaac only, so its notes are Isaac's."""
        monkeypatch.setattr("simsentry.doctor._get_isaac_usd_contract_inspector", lambda: None)
        (tmp_path / "nav2_params.yaml").write_text(
            "amcl:\n  ros__parameters:\n    base_frame_id: base_footprint\n", encoding="utf-8"
        )
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            "robot:\n  model: custom\n  isaac_usd_path: robot.usda\n"
            "navigation:\n  nav2_params: nav2_params.yaml\n",
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main, ["validate", "--seed", str(self._seed(tmp_path)), "--config", str(cfg)]
        )

        assert result.exit_code == 0, result.output
        assert "Engine: isaac, the only engine custom runs on." in result.output
        assert "[WARN] nav2-base-frame" in result.output

    def test_robot_on_both_engines_keeps_the_config_engine(self, tmp_path: Path) -> None:
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["validate", "--seed", str(self._seed(tmp_path))])

        assert result.exit_code == 0, result.output
        assert "Engine:" not in result.output


class _FakeBuildSpec:
    """A resolved bake spec, as ``isaac-usd build`` reads and prints it."""

    def __init__(self, urdf_path: Path, output_path: Path, chassis_link: str) -> None:
        self.urdf_path = urdf_path
        self.output_path = output_path
        self.wheel_joints = ("left_wheel_joint", "right_wheel_joint")
        self.wheel_radius_m = 0.033
        self.wheel_separation_m = 0.35
        self.max_linear_mps = 0.5
        self.max_angular_radps = 1.5
        self.root_link = "base_link"
        self.chassis_link = chassis_link
        self.lidar_link = "laser_frame"
        self.lidar_config = "Example_Rotary_2D"
        self.lidar_near_range_m = 0.12
        self.caster_links = ("caster_link",)

    def describe(self) -> str:
        return (
            "wheels left_wheel_joint / right_wheel_joint, radius 0.033 m, separation 0.35 m, "
            "caps 0.5 m/s and 1.5 rad/s, root base_link, "
            f"chassis {self.chassis_link}, lidar under laser_frame "
            "(Example_Rotary_2D, near 0.12 m), casters caster_link"
        )


class _FakeVerifyResult:
    def __init__(self, verdict: str, wheel_omega: tuple[float, float] | None = None) -> None:
        self.verdict = verdict
        self.passed = verdict == "pass"
        self.message = f"fake {verdict} message"
        self.forward_m = 0.9 if self.passed else -0.3
        self.lateral_m = 0.01
        self.wheel_omega_radps = wheel_omega


class TestIsaacUsdCommands:
    """``simsentry isaac-usd build | verify`` through a mocked Pro hook.

    The real bake and verify need Isaac Sim; the Pro suite covers the
    gates in front of them. Here the free CLI's flag handling, config
    defaulting, error paths and the contract table are exercised.
    """

    @pytest.fixture
    def urdf(self, tmp_path: Path) -> Path:
        path = tmp_path / "bot.urdf"
        path.write_text("<robot name='bot'><link name='base_link'/></robot>", encoding="utf-8")
        return path

    @pytest.fixture
    def usd(self, tmp_path: Path) -> Path:
        path = tmp_path / "bot_ros.usd"
        path.write_text("#usda 1.0\n", encoding="utf-8")
        return path

    @pytest.fixture
    def contract_calls(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
        from simsentry.doctor import DoctorFinding, UsdContractReport

        calls: list[tuple] = []

        def _fake_inspect(usd_ref: str, base_frame: str, *, exclude_links):
            calls.append((usd_ref, base_frame, list(exclude_links)))
            return UsdContractReport(
                usd_ref=usd_ref,
                findings=[
                    DoctorFinding(
                        check="usd-chassis-prim",
                        level="info",
                        message=f"chassis prim {base_frame} found",
                    )
                ],
            )

        monkeypatch.setattr(_cli, "inspect_usd_contract_at", _fake_inspect)
        return calls

    @staticmethod
    def _install_fake_tools(
        monkeypatch: pytest.MonkeyPatch,
        *,
        build_error: Exception | None = None,
        resolve_error: Exception | None = None,
        verify_result: _FakeVerifyResult | None = None,
        verify_error: Exception | None = None,
    ) -> dict[str, list]:
        calls: dict[str, list] = {"resolve": [], "build": [], "verify": []}

        def _resolve(urdf_path: Path, output_path: Path, **kwargs):
            calls["resolve"].append((urdf_path, output_path, kwargs))
            if resolve_error is not None:
                raise resolve_error
            return _FakeBuildSpec(
                urdf_path.resolve(), output_path.resolve(), kwargs["chassis_link"]
            )

        def _build(spec):
            calls["build"].append(spec)
            if build_error is not None:
                raise build_error
            spec.output_path.parent.mkdir(parents=True, exist_ok=True)
            spec.output_path.write_text("#usda 1.0\n", encoding="utf-8")
            return spec.output_path

        def _verify(usd_path: Path, **kwargs):
            calls["verify"].append((usd_path, kwargs))
            if verify_error is not None:
                raise verify_error
            return verify_result if verify_result is not None else _FakeVerifyResult("pass")

        monkeypatch.setattr(
            _cli, "_get_isaac_usd_tools", lambda: (_resolve, _build, _verify, _FakeLicenseError)
        )
        return calls

    def test_build_without_pro_prints_notice(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_cli, "_get_isaac_usd_tools", lambda: None)
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "l",
            ],
        )
        assert result.exit_code == 1
        assert "Pro feature" in result.output
        assert "simsentry.io" in result.output

    def test_verify_without_pro_prints_notice(
        self, usd: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_cli, "_get_isaac_usd_tools", lambda: None)
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["isaac-usd", "verify", "--usd", str(usd)]
        )
        assert result.exit_code == 1
        assert "Pro feature" in result.output

    def test_build_passes_unset_flags_as_none(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(monkeypatch)
        output = tmp_path / "out" / "bot_ros.usd"
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(output),
            ],
        )

        assert result.exit_code == 0, result.output
        (urdf_arg, output_arg, kwargs) = calls["resolve"][0]
        assert urdf_arg == Path(str(urdf)) and output_arg == Path(str(output))
        assert kwargs == {
            "lidar_link": None,
            "wheel_joints": None,
            "wheel_radius_m": None,
            "wheel_separation_m": None,
            "root_link": None,
            "chassis_link": "base_link",
            "max_linear_mps": None,
            "max_angular_radps": None,
            "max_wheel_acceleration_mps2": None,
            "lidar_config": None,
            "lidar_near_range_m": None,
            "caster_links": None,
        }
        assert len(calls["build"]) == 1
        assert "casters caster_link" in result.output
        assert output.is_file()
        assert "Bridge USD written" in result.output

    def test_build_forwards_every_flag(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(monkeypatch)
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "laser_frame",
                "--wheel-joints",
                "wl",
                "wr",
                "--wheel-radius",
                "0.05",
                "--wheel-separation",
                "0.4",
                "--root-link",
                "base_footprint",
                "--chassis-link",
                "chassis",
                "--max-linear",
                "0.9",
                "--max-angular",
                "2.0",
                "--max-wheel-acceleration",
                "0.6",
                "--lidar-config",
                "Other_2D",
                "--lidar-near-range",
                "0.2",
                "--caster-link",
                "rear_caster",
                "--caster-link",
                "front_caster",
            ],
        )

        assert result.exit_code == 0, result.output
        kwargs = calls["resolve"][0][2]
        assert kwargs["wheel_joints"] == ("wl", "wr")
        assert kwargs["wheel_radius_m"] == 0.05
        assert kwargs["wheel_separation_m"] == 0.4
        assert kwargs["root_link"] == "base_footprint"
        assert kwargs["chassis_link"] == "chassis"
        assert kwargs["max_linear_mps"] == 0.9
        assert kwargs["max_angular_radps"] == 2.0
        assert kwargs["max_wheel_acceleration_mps2"] == 0.6
        assert kwargs["lidar_config"] == "Other_2D"
        assert kwargs["lidar_near_range_m"] == 0.2
        assert kwargs["caster_links"] == ("rear_caster", "front_caster")

    def test_build_chassis_defaults_to_the_configs_base_frame(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(monkeypatch)
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            f"""\
            robot:
              model: custom
              urdf_path: {urdf}
              base_frame: base_footprint
              contact_exclude_links: [left_wheel, right_wheel]
            """,
        )
        output = tmp_path / "o.usd"
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(output),
                "--lidar-link",
                "l",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"][0][2]["chassis_link"] == "base_footprint"
        # The contract table is checked for the written file with the config's links.
        assert contract_calls == [
            (str(output.resolve()), "base_footprint", ["left_wheel", "right_wheel"])
        ]
        assert "USD contract" in result.output
        assert "usd-chassis-prim" in result.output

    def test_build_explicit_chassis_wins_over_the_config(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(monkeypatch)
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            f"robot:\n  model: custom\n  urdf_path: {urdf}\n  base_frame: base_footprint\n",
        )
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "l",
                "--chassis-link",
                "chassis",
                "--config",
                str(cfg),
            ],
        )
        assert result.exit_code == 0, result.output
        assert calls["resolve"][0][2]["chassis_link"] == "chassis"
        assert contract_calls[0][1] == "chassis"

    def test_build_missing_values_exit_1(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(
            monkeypatch,
            resolve_error=ValueError("bot.urdf has no plugin block; pass --wheel-joints."),
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "l",
            ],
        )
        assert result.exit_code == 1
        assert "pass --wheel-joints" in result.output
        assert calls["build"] == []
        assert contract_calls == []

    def test_build_license_decline_exit_1(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        self._install_fake_tools(
            monkeypatch,
            build_error=_FakeLicenseError("Isaac USD bridge builder requires a license"),
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "l",
            ],
        )
        assert result.exit_code == 1
        assert "requires a license" in result.output
        assert contract_calls == []

    def test_build_runtime_error_exit_1(
        self, urdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        self._install_fake_tools(
            monkeypatch, build_error=RuntimeError("isaacsim is not importable by /usr/bin/python3")
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "build",
                "--urdf",
                str(urdf),
                "--output",
                str(tmp_path / "o.usd"),
                "--lidar-link",
                "l",
            ],
        )
        assert result.exit_code == 1
        assert "isaacsim is not importable" in result.output
        assert contract_calls == []

    def test_verify_pass_prints_verdict_and_table(
        self, usd: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(
            monkeypatch, verify_result=_FakeVerifyResult("pass", wheel_omega=(4.0, 4.1))
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "isaac-usd",
                "verify",
                "--usd",
                str(usd),
                "--wheel-links",
                "wl",
                "wr",
                "--duration",
                "10",
            ],
        )

        assert result.exit_code == 0, result.output
        usd_arg, kwargs = calls["verify"][0]
        assert usd_arg == Path(str(usd))
        assert kwargs == {
            "chassis_link": "base_link",
            "wheel_links": ("wl", "wr"),
            "duration_s": 10.0,
        }
        assert "[PASS]" in result.output and "fake pass message" in result.output
        assert "forward 0.900 m" in result.output
        assert "left 4.00 rad/s, right 4.10 rad/s" in result.output
        assert contract_calls == [(str(usd.resolve()), "base_link", [])]
        assert "usd-chassis-prim" in result.output

    def test_verify_failure_exits_1_after_the_table(
        self, usd: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        calls = self._install_fake_tools(
            monkeypatch, verify_result=_FakeVerifyResult("drives_backward")
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["isaac-usd", "verify", "--usd", str(usd)])

        assert result.exit_code == 1, result.output
        assert calls["verify"][0][1]["wheel_links"] is None
        assert "[FAIL] drives_backward" in result.output
        assert "wheel speed" not in result.output
        assert "USD contract" in result.output

    def test_verify_chassis_defaults_to_the_configs_base_frame(
        self,
        usd: Path,
        urdf: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        contract_calls: list,
    ) -> None:
        calls = self._install_fake_tools(monkeypatch)
        cfg = _write_config(
            tmp_path / "simsentry.yaml",
            f"robot:\n  model: custom\n  urdf_path: {urdf}\n  base_frame: base_footprint\n",
        )
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["isaac-usd", "verify", "--usd", str(usd), "--config", str(cfg)]
        )
        assert result.exit_code == 0, result.output
        assert calls["verify"][0][1]["chassis_link"] == "base_footprint"
        assert contract_calls == [(str(usd.resolve()), "base_footprint", [])]

    def test_verify_license_decline_exit_1(
        self, usd: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        self._install_fake_tools(monkeypatch, verify_error=_FakeLicenseError("requires a license"))
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["isaac-usd", "verify", "--usd", str(usd)])
        assert result.exit_code == 1
        assert "requires a license" in result.output
        assert contract_calls == []

    def test_verify_runtime_error_exit_1(
        self, usd: Path, monkeypatch: pytest.MonkeyPatch, contract_calls: list
    ) -> None:
        self._install_fake_tools(
            monkeypatch, verify_error=RuntimeError("The verify failed (exit 1)")
        )
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["isaac-usd", "verify", "--usd", str(usd)])
        assert result.exit_code == 1
        assert "The verify failed" in result.output


def _help_texts(command: click.Command, name: str) -> list[tuple[str, str]]:
    """Return every help text of a command and its subcommands, each with a label."""
    texts = [(name, command.help or "")]
    texts += [
        (f"{name} {param.opts[0]}", param.help or "")
        for param in command.params
        if isinstance(param, click.Option)
    ]
    if isinstance(command, click.Group):
        for sub_name, sub in command.commands.items():
            texts += _help_texts(sub, f"{name} {sub_name}")
    return texts


class TestHelpPlaceholders:
    """The docs render each help text as Markdown, which drops a bare ``<name>`` as an HTML tag."""

    def test_angle_bracket_placeholders_are_in_backticks(self):
        bare = []
        for label, text in _help_texts(main, "simsentry"):
            outside_code = re.sub(r"`+[^`]*`+", "", text)
            if re.search(r"<[A-Za-z][\w-]*>", outside_code):
                bare.append(label)
        assert bare == []


class TestUserTextIsNotMarkup:
    """A path, a pattern or an error text holding ``[...]`` is printed as written."""

    def test_a_report_folder_with_brackets_is_printed_whole(self, tmp_path: Path) -> None:
        suite = _write_suite(tmp_path / "suite", ["wh_nav_bas_001"])
        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["run", "--suite", str(suite), "--report", "out[/x]", "--dry-run"]
        )

        assert result.exit_code == 0, result.output
        assert "Report dir    : out[/x]" in result.output

    def test_the_seed_id_pattern_keeps_its_character_class(self) -> None:
        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["replay", "--seed", "bad"])

        assert result.exit_code == 1, result.output
        assert r"(expected pattern ^wh_nav_[a-z]{3}_\d{3}$)" in result.output

    def test_a_listed_bundle_path_with_brackets_is_printed_whole(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from simsentry.reports.bundle_reader import ListedBundle

        bundle = ListedBundle(
            bundle_path=Path("runs[/x]/replays/wh_nav_bas_001"),
            metadata=_bundle_metadata("wh_nav_bas_001", timestamp="2026-09-28T10:00:00+00:00"),
        )
        monkeypatch.setattr(_cli, "list_replay_bundles", lambda _: [bundle])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["replay", "--list"])

        assert result.exit_code == 0, result.output
        assert "runs[/x]/replays/wh_nav_bas_001" in result.output

    def test_a_model_error_keeps_its_bracketed_detail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import io

        from rich.console import Console

        buffer = io.StringIO()
        monkeypatch.setattr(_cli, "console", Console(file=buffer, width=200))
        error = "id\n  Field required [type=missing, input_value={}, input_type=dict]"
        _cli._print_error_details(
            [
                _cli._SeedValidation(
                    path=Path("seeds[/x]/broken.yaml"),
                    seed_id="broken[1].yaml",
                    schema_ok=True,
                    model_error=error,
                )
            ],
            verbose=True,
        )

        printed = buffer.getvalue()
        assert "broken[1].yaml (broken.yaml)" in printed
        assert "[type=missing, input_value={}, input_type=dict]" in printed


class TestRunRosDomainRefusal:
    """A ROS domain the run cannot use is a config error in the table and the JUnit, not a crash."""

    def test_a_domain_outside_the_safe_ranges_types_every_seed_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_cli_mod.shutil, "which", lambda _: "/usr/bin/ros2")
        monkeypatch.setattr(_cli_mod, "emit_reports", lambda **_: None)
        suite = _write_suite(tmp_path / "s", ["wh_nav_bas_001", "wh_nav_bas_002"])
        report_dir = tmp_path / "out"

        runner = CliRunner(env={"COLUMNS": "200", "ROS_DOMAIN_ID": "150"})
        result = runner.invoke(
            main,
            [
                "run",
                "--suite",
                str(suite),
                "--engine",
                "gazebo",
                "--parallel",
                "2",
                "--report",
                str(report_dir),
            ],
        )

        assert result.exit_code == 1, result.output
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "ROS_DOMAIN_ID=150 with 2 concurrent scenarios" in result.output
        assert "would use domains 150 to 151" in result.output
        junit = (report_dir / "simsentry_results.xml").read_text(encoding="utf-8")
        assert junit.count('type="ConfigError"') == 2
        for seed_id in ("wh_nav_bas_001", "wh_nav_bas_002"):
            bundled = json.loads(
                (report_dir / "replays" / seed_id / "result.json").read_text(encoding="utf-8")
            )
            assert (bundled["status"], bundled["error_kind"]) == ("error", "config")
        assert not list(report_dir.rglob("gzserver.log"))


class _FakeMetadata:
    """``importlib.metadata`` with a chosen simsentry-pro, or none."""

    PackageNotFoundError = _cli.importlib_metadata.PackageNotFoundError

    def __init__(self, pro_version: str | None, requires: list[str] | None = None) -> None:
        self._pro_version = pro_version
        self._requires = requires

    def version(self, name: str) -> str:
        if name != "simsentry-pro" or self._pro_version is None:
            raise self.PackageNotFoundError(name)
        return self._pro_version

    def requires(self, name: str) -> list[str] | None:
        return self._requires


class TestProReleaseCheck:
    """Every command but ``version`` refuses a simsentry-pro that requires another simsentry release."""

    @pytest.fixture(autouse=True)
    def _free_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_cli, "__version__", "0.1.0")

    def _pro(self, monkeypatch: pytest.MonkeyPatch, version: str | None, requires=None) -> None:
        monkeypatch.setattr(_cli, "importlib_metadata", _FakeMetadata(version, requires))

    @pytest.mark.parametrize("command", ["run", "validate"])
    def test_a_newer_pro_stops_the_command_with_exit_2_before_any_seed_loads(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
    ) -> None:
        self._pro(monkeypatch, "0.1.1", ["simsentry==0.1.1", "cryptography>=42.0"])
        monkeypatch.setattr(_cli, "_resolve_seeds", lambda *a: pytest.fail("seeds loaded"))
        monkeypatch.setattr(_cli, "_collect_yaml_paths", lambda *a: pytest.fail("seeds loaded"))
        monkeypatch.setattr(pip_line, "IMAGE_INSTALLER", tmp_path / "absent")
        suite = _write_suite(tmp_path / "seeds", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, [command, "--suite", str(suite)])

        assert result.exit_code == 2
        assert (
            "simsentry-pro 0.1.1 requires simsentry 0.1.1, and simsentry 0.1.0 is installed. "
            f'Install the release it requires: {sys.executable} -m pip install "simsentry==0.1.1"'
        ) in " ".join(result.output.split())

    def test_in_the_image_the_message_names_the_images_install_line(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._pro(monkeypatch, "0.1.1", ["simsentry==0.1.1", "cryptography>=42.0"])
        installer = tmp_path / "simsentry-install"
        installer.write_text("", encoding="utf-8")
        monkeypatch.setattr(pip_line, "IMAGE_INSTALLER", installer)
        suite = _write_suite(tmp_path / "seeds", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["validate", "--suite", str(suite)])

        assert result.exit_code == 2
        assert 'Install the release it requires: simsentry-install "simsentry==0.1.1"' in " ".join(
            result.output.split()
        )

    @pytest.mark.parametrize(
        ("pro_version", "requires"),
        [
            (None, None),
            ("0.1.0", ["simsentry==0.1.0", "cryptography>=42.0"]),
            ("0.0.1", None),
            ("0.1.1", ['simsentry==0.1.1; extra == "docs"', "simsentry>=0.1.0"]),
        ],
        ids=["no-pro", "matched-pair", "pypi-placeholder", "no-exact-requirement"],
    )
    def test_a_matching_or_absent_pro_lets_the_command_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pro_version, requires
    ) -> None:
        self._pro(monkeypatch, pro_version, requires)
        suite = _write_suite(tmp_path / "seeds", ["wh_nav_bas_001"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["validate", "--suite", str(suite)])

        assert result.exit_code == 0, result.output
        assert "1/1 seeds valid" in result.output

    def test_version_names_both_releases_and_the_mismatch_and_exits_0(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pro(monkeypatch, "0.1.1", ["simsentry==0.1.1"])

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["version"])

        assert result.exit_code == 0
        assert result.stdout == "SimSentry v0.1.0, simsentry-pro v0.1.1\n"
        assert "simsentry-pro 0.1.1 requires simsentry 0.1.1" in result.stderr

    def test_version_without_pro_prints_one_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._pro(monkeypatch, None)

        result = CliRunner().invoke(main, ["version"])

        assert (result.exit_code, result.output) == (0, "SimSentry v0.1.0\n")


class _FakePinnedAssets:
    """Stands in for simsentry-pro's module behind ``isaac-usd fetch``."""

    ISAAC_ASSETS_LICENSE = "NVIDIA Isaac Sim Additional Software and Materials License"
    ISAAC_ASSETS_LICENSE_URL = "https://docs.example/license.html"

    class PinnedAssetError(ValueError):
        pass

    root = Path("/data/isaac_assets/5.1")
    total_bytes = 16_394_061

    def __init__(self, *, written: int = 0, kept: int = 0, error: str | None = None) -> None:
        self.sources: list[str | None] = []
        self.written = written
        self.kept = kept
        self._error = error

    def fetch_pinned_copies(self, source: str | None) -> "_FakePinnedAssets":
        self.sources.append(source)
        if self._error is not None:
            raise self.PinnedAssetError(self._error)
        return self


class TestIsaacUsdFetch:
    """``simsentry isaac-usd fetch`` through a mocked Pro hook."""

    def test_without_pro_prints_the_notice(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_cli, "_get_pinned_assets", lambda: None)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["isaac-usd", "fetch"])

        assert result.exit_code == 1
        assert "Pro feature" in result.output
        assert "simsentry.io" in result.output

    def test_reads_nvidias_server_and_prints_what_it_wrote(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assets = _FakePinnedAssets(written=23)
        monkeypatch.setattr(_cli, "_get_pinned_assets", lambda: assets)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["isaac-usd", "fetch"])

        assert result.exit_code == 0, result.output
        assert assets.sources == [None]
        assert result.stdout.splitlines() == [
            "Wrote 23 of 23 files to /data/isaac_assets/5.1 (16,394,061 bytes in all).",
            "The files are NVIDIA's, under the NVIDIA Isaac Sim Additional Software and "
            "Materials License:",
            "https://docs.example/license.html",
            "Delete the directory to remove them.",
        ]

    def test_from_names_the_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assets = _FakePinnedAssets(written=2, kept=21)
        monkeypatch.setattr(_cli, "_get_pinned_assets", lambda: assets)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(
            main, ["isaac-usd", "fetch", "--from", "/packs/Assets/Isaac/5.1"]
        )

        assert result.exit_code == 0, result.output
        assert assets.sources == ["/packs/Assets/Isaac/5.1"]
        assert result.stdout.splitlines()[0] == (
            "Wrote 2 of 23 files to /data/isaac_assets/5.1 (16,394,061 bytes in all)."
        )

    def test_a_whole_copy_says_nothing_was_written(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assets = _FakePinnedAssets(kept=23)
        monkeypatch.setattr(_cli, "_get_pinned_assets", lambda: assets)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["isaac-usd", "fetch"])

        assert result.exit_code == 0, result.output
        assert result.stdout.splitlines()[0] == (
            "All 23 files in /data/isaac_assets/5.1 already match their pins."
        )

    def test_a_failed_fetch_prints_the_error_and_exits_1(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assets = _FakePinnedAssets(error="https://assets.example/a.usd returned HTTP 404.")
        monkeypatch.setattr(_cli, "_get_pinned_assets", lambda: assets)

        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["isaac-usd", "fetch"])

        assert result.exit_code == 1
        assert result.stdout == ""
        assert "https://assets.example/a.usd returned HTTP 404." in result.stderr

    def test_the_group_help_lists_fetch(self) -> None:
        result = CliRunner(env={"COLUMNS": "200"}).invoke(main, ["isaac-usd", "--help"])

        assert result.exit_code == 0
        assert "fetch" in result.output
        assert "needs no Isaac Sim" in " ".join(result.output.split())
