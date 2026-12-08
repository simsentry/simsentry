# SPDX-License-Identifier: MIT
"""Tests for simsentry.reports.generate.emit_reports and CLI report dispatch.

Focus: regenerable JUnit (byte-for-byte round trip), --all-replays
semantics, and the ``report --format junit|html|all`` wiring.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from simsentry.cli import main
from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
from simsentry.eval.metrics import MetricsSnapshot
from simsentry.reports.generate import (
    HTML,
    JSON,
    JUNIT,
    LEFT_OUT_FILENAME,
    MARKDOWN,
    _derive_suite_timestamp,
    _extract_xml_seed_ids,
    _load_results_from_replays,
    emit_reports,
    is_earlier_bundle_of_left_out,
    load_left_out_results,
    write_left_out_results,
)
from simsentry.reports.junit import write_junit_report
from simsentry.reports.replay import write_suite_run_sidecar
from simsentry.runner import ScenarioResult


def _make_passed_result(
    seed_id: str = "wh_nav_bas_001",
    duration_s: float = 12.34,
    suite_started_at: str | None = "2026-04-18T09:00:00+00:00",
) -> ScenarioResult:
    return ScenarioResult(
        seed_id=seed_id,
        status="passed",
        goal_reached=True,
        duration_s=duration_s,
        nav_duration_s=10.0,
        nav_status="succeeded",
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
            skipped=0,
            summary="All 1 gate(s) passed",
        ),
        metrics=MetricsSnapshot(sample_count=100, duration_s=10.0),
        suite_started_at=suite_started_at,
    )


def _make_failed_result(
    seed_id: str = "wh_nav_adv_003",
    duration_s: float = 22.0,
    suite_started_at: str | None = "2026-04-18T09:00:00+00:00",
) -> ScenarioResult:
    return ScenarioResult(
        seed_id=seed_id,
        status="failed",
        goal_reached=False,
        duration_s=duration_s,
        nav_duration_s=20.0,
        nav_status="aborted",
        gate_evaluation=GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.FAILED,
                    expected="true",
                    actual="false (Nav2 aborted)",
                    message="FAIL: Nav2 aborted the goal; no world-frame track was recorded [nav2]",
                ),
            ],
            all_passed=False,
            evaluated=1,
            passed=0,
            failed=1,
            skipped=0,
            summary="0/1 gates passed",
        ),
        metrics=MetricsSnapshot(sample_count=100, duration_s=20.0),
        suite_started_at=suite_started_at,
    )


def _make_timeout_no_gates_result(
    seed_id: str = "wh_nav_adv_007",
    duration_s: float = 360.0,
    suite_started_at: str | None = "2026-04-18T09:00:00+00:00",
) -> ScenarioResult:
    """A worst-of-N all-timeout aggregate: status timeout, no gate_evaluation."""
    return ScenarioResult(
        seed_id=seed_id,
        status="timeout",
        goal_reached=False,
        duration_s=duration_s,
        error_message="all reps exhausted the nav budget",
        gate_evaluation=None,
        suite_started_at=suite_started_at,
    )


def _make_left_out_result(seed_id: str = "wh_nav_bas_901") -> ScenarioResult:
    return ScenarioResult(
        seed_id=seed_id,
        status="error",
        error_kind="config",
        error_message=(
            f"{seed_id}.yaml did not load, so the suite did not run it. "
            "Seed failed schema validation: layout: 'forbidden_zones' is a required property"
        ),
        suite_started_at="2026-04-18T09:00:00+00:00",
        seed_file=f"/suite/{seed_id}.yaml",
    )


def _write_bundle(output_dir: Path, result: ScenarioResult) -> Path:
    bundle = output_dir / "replays" / result.seed_id
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return bundle


class TestEmitReports:
    def test_unknown_format_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unknown report format"):
            emit_reports(
                replays_dir=tmp_path / "replays",
                output_dir=tmp_path,
                formats={"csv"},
            )

    @pytest.mark.parametrize(
        ("fmt", "getter", "label"),
        [(JSON, "_get_json_reporter", "JSON"), (HTML, "_get_html_reporter", "HTML")],
    )
    def test_pro_format_without_pro_names_the_missing_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str, getter: str, label: str
    ) -> None:
        from simsentry.reports import generate as _gen_mod

        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        monkeypatch.setattr(_gen_mod, getter, lambda: None)

        with pytest.raises(RuntimeError) as excinfo:
            emit_reports(replays_dir=tmp_path / "replays", output_dir=tmp_path, formats={fmt})

        assert str(excinfo.value) == (
            f"{label} evidence reports require simsentry-pro, which is not installed."
        )

    def test_empty_formats_noop(self, tmp_path: Path) -> None:
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats=set(),
        )
        assert not (tmp_path / "simsentry_results.xml").exists()

    def test_junit_only_writes_xml(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
        )

        xml_path = tmp_path / "simsentry_results.xml"
        assert xml_path.is_file()
        tree = ET.parse(xml_path)
        testcases = list(tree.getroot().iter("testcase"))
        assert [tc.get("name") for tc in testcases] == ["wh_nav_bas_001"]

    def test_includes_all_replays_by_default(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )

        tree = ET.parse(tmp_path / "simsentry_results.xml")
        names = {tc.get("name") for tc in tree.getroot().iter("testcase")}
        assert names == {"wh_nav_bas_001", "wh_nav_bas_002"}


class TestAllReplaysFlag:
    def test_filter_by_existing_xml_when_flag_false(self, tmp_path: Path) -> None:
        # Three replays on disk, XML lists only two.
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_003"))

        # Seed an existing XML that only mentions two.
        xml_path = tmp_path / "simsentry_results.xml"
        xml_path.write_text(
            '<?xml version="1.0"?><testsuites><testsuite name="x" tests="2" '
            'failures="0" errors="0" time="1.0" timestamp="2026-01-01T00:00:00+00:00">'
            '<testcase name="wh_nav_bas_001" classname="c" time="1.0"/>'
            '<testcase name="wh_nav_bas_003" classname="c" time="1.0"/>'
            "</testsuite></testsuites>",
            encoding="utf-8",
        )

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=False,
        )

        tree = ET.parse(xml_path)
        names = {tc.get("name") for tc in tree.getroot().iter("testcase")}
        assert names == {"wh_nav_bas_001", "wh_nav_bas_003"}

    def test_flag_true_overrides_xml_filter(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_003"))

        xml_path = tmp_path / "simsentry_results.xml"
        xml_path.write_text(
            '<?xml version="1.0"?><testsuites><testsuite name="x" tests="1" '
            'failures="0" errors="0" time="1.0" timestamp="2026-01-01T00:00:00+00:00">'
            '<testcase name="wh_nav_bas_001" classname="c" time="1.0"/>'
            "</testsuite></testsuites>",
            encoding="utf-8",
        )

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )

        tree = ET.parse(xml_path)
        names = {tc.get("name") for tc in tree.getroot().iter("testcase")}
        assert names == {"wh_nav_bas_001", "wh_nav_bas_002", "wh_nav_bas_003"}

    def test_no_xml_on_disk_falls_back_to_all_replays(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=False,
        )

        tree = ET.parse(tmp_path / "simsentry_results.xml")
        names = {tc.get("name") for tc in tree.getroot().iter("testcase")}
        assert names == {"wh_nav_bas_001", "wh_nav_bas_002"}


class TestSuiteStartedAt:
    def test_round_trip_matches_min_value(self, tmp_path: Path) -> None:
        stamp = "2026-04-18T09:00:00+00:00"
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001", suite_started_at=stamp))
        _write_bundle(
            tmp_path,
            _make_passed_result("wh_nav_bas_002", suite_started_at="2026-04-18T09:00:42+00:00"),
        )

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
        )
        tree = ET.parse(tmp_path / "simsentry_results.xml")
        suite = tree.getroot().find("testsuite")
        assert suite.get("timestamp") == stamp

    def test_missing_stamp_defaults_to_now(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001", suite_started_at=None))
        with caplog.at_level("WARNING"):
            emit_reports(
                replays_dir=tmp_path / "replays",
                output_dir=tmp_path,
                formats={JUNIT},
            )
        tree = ET.parse(tmp_path / "simsentry_results.xml")
        suite = tree.getroot().find("testsuite")
        # When no replay carries a stamp, write_junit_report falls back
        # to datetime.now(). This is still a valid ISO 8601 string.
        datetime.fromisoformat(suite.get("timestamp"))
        assert not any("suite_started_at" in rec.message for rec in caplog.records)

    def test_empty_results_returns_none_stamp(self) -> None:
        """Empty input list → _derive_suite_timestamp returns None."""
        assert _derive_suite_timestamp([]) is None

    def test_mixed_stamped_and_unstamped_uses_min_of_stamps(self, tmp_path: Path) -> None:
        """A stamped + an unstamped bundle → timestamp = the stamp."""
        stamp = "2026-04-18T09:00:00+00:00"
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001", suite_started_at=stamp))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002", suite_started_at=None))
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
        )
        tree = ET.parse(tmp_path / "simsentry_results.xml")
        assert tree.getroot().find("testsuite").get("timestamp") == stamp


class TestRegeneration:
    def test_report_format_junit_regenerates_xml(self, tmp_path: Path) -> None:
        stamp = "2026-04-18T09:00:00+00:00"
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001", suite_started_at=stamp))
        _write_bundle(tmp_path, _make_failed_result("wh_nav_adv_003", suite_started_at=stamp))

        # First emission: this simulates what `run` writes at end-of-run.
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        original = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")

        # Delete and regenerate.
        (tmp_path / "simsentry_results.xml").unlink()
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        regenerated = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")

        assert original == regenerated

    def test_regenerated_xml_contains_replay_command(self, tmp_path: Path) -> None:
        """The from-bundle path threads ``replays_dir``, so the replay hint
        in the regenerated XML points at the real bundle directory."""
        _write_bundle(tmp_path, _make_failed_result("wh_nav_adv_003"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )

        xml = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")
        bundle = tmp_path / "replays" / "wh_nav_adv_003"
        assert f"simsentry replay --bundle {bundle}" in xml

    def test_timeout_no_gates_regenerates_xml(self, tmp_path: Path) -> None:
        """A timeout aggregate with gate_evaluation=None (worst-of-N
        all-timeout) regenerates byte-identically from its bundle, with the
        timeout header + replay hint intact."""
        _write_bundle(tmp_path, _make_timeout_no_gates_result("wh_nav_adv_007"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        original = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")
        bundle = tmp_path / "replays" / "wh_nav_adv_007"
        assert f"simsentry replay --bundle {bundle}" in original
        assert "Scenario timed out" in original
        assert "all reps exhausted the nav budget" in original

        (tmp_path / "simsentry_results.xml").unlink()
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        regenerated = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")
        assert original == regenerated

    def test_sidecar_wall_time_lands_in_time_attr_and_survives_regen(self, tmp_path: Path) -> None:
        """Two overlapping parallel scenarios: the recorded real span must
        land in ``<testsuite time>``, not the ~2x per-scenario sum, and
        regeneration from the same bundles + sidecar is byte-identical."""
        stamp = "2026-04-18T09:00:00+00:00"
        _write_bundle(
            tmp_path,
            _make_passed_result("wh_nav_bas_001", duration_s=50.0, suite_started_at=stamp),
        )
        _write_bundle(
            tmp_path,
            _make_failed_result("wh_nav_adv_003", duration_s=60.0, suite_started_at=stamp),
        )
        write_suite_run_sidecar(tmp_path, stamp, 61.25)

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        original = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")
        suite = ET.fromstring(original).find("testsuite")
        assert suite is not None
        assert float(suite.get("time", "0")) == pytest.approx(61.25, abs=0.01)

        (tmp_path / "simsentry_results.xml").unlink()
        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )
        regenerated = (tmp_path / "simsentry_results.xml").read_text(encoding="utf-8")
        assert original == regenerated

    def test_dtd_xml_treated_as_malformed(self, tmp_path: Path) -> None:
        xml_path = tmp_path / "simsentry_results.xml"
        xml_path.write_text(
            "<?xml version='1.0'?><!DOCTYPE testsuites [<!ENTITY a 'b'>]>"
            "<testsuites><testsuite name='S'>"
            "<testcase name='wh_nav_bas_001'/></testsuite></testsuites>",
            encoding="utf-8",
        )
        assert _extract_xml_seed_ids(xml_path) is None


class TestCliReport:
    def test_format_junit_regenerates_xml(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "junit"],
        )

        assert result.exit_code == 0, result.output
        xml_path = tmp_path / "simsentry_results.xml"
        assert xml_path.is_file()
        assert "wh_nav_bas_001" in xml_path.read_text(encoding="utf-8")

    def test_format_all_emits_every_format(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        # Stub the Pro HTML and JSON renderers so this test passes in
        # free-only environments. Each renderer's contract is "write a
        # file to the given output path". Anything more belongs to the
        # Pro suite.
        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        def _fake_html(
            input_dir: Path, output_path: Path, include_all_replays: bool = False
        ) -> Path:
            output_path.write_text("<html>stub</html>", encoding="utf-8")
            return output_path

        def _fake_json(
            input_dir: Path, output_path: Path, include_all_replays: bool = False
        ) -> Path:
            output_path.write_text('{"stub": true}', encoding="utf-8")
            return output_path

        monkeypatch.setattr(_gen_mod, "_get_html_reporter", lambda: _fake_html)
        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: _fake_json)
        monkeypatch.setattr(_cli_mod, "_get_html_reporter", lambda: _fake_html)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: _fake_json)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "all"],
        )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "simsentry_results.xml").is_file()
        assert (tmp_path / "summary.md").is_file()
        assert (tmp_path / "simsentry_results.json").is_file()
        assert (tmp_path / "report.html").is_file()

    def test_report_format_json_without_pro_exits_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: None)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "json"],
        )

        assert result.exit_code == 1, result.output
        assert "JSON evidence reports are a Pro feature" in result.output
        assert not (tmp_path / "simsentry_results.json").exists()

    def test_report_format_json_with_pro_writes_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        def _fake_json(
            input_dir: Path, output_path: Path, include_all_replays: bool = False
        ) -> Path:
            output_path.write_text('{"stub": true}', encoding="utf-8")
            return output_path

        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: _fake_json)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: _fake_json)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "json"],
        )

        assert result.exit_code == 0, result.output
        json_path = tmp_path / "simsentry_results.json"
        assert json_path.is_file()
        assert json_path.read_text(encoding="utf-8") == '{"stub": true}'

    def test_report_format_json_respects_output_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        captured: dict[str, Path] = {}

        def _fake_json(
            input_dir: Path, output_path: Path, include_all_replays: bool = False
        ) -> Path:
            captured["output"] = output_path
            output_path.write_text('{"stub": true}', encoding="utf-8")
            return output_path

        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: _fake_json)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: _fake_json)

        explicit = tmp_path / "custom_dir" / "my-results.json"
        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(
            main,
            [
                "report",
                "--input",
                str(tmp_path),
                "--format",
                "json",
                "--output",
                str(explicit),
            ],
        )

        assert result.exit_code == 0, result.output
        assert captured["output"] == explicit
        assert explicit.is_file()
        # Default location must NOT be written when --output is set.
        assert not (tmp_path / "simsentry_results.json").exists()

    def test_format_junit_respects_all_replays(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))

        # Seed XML listing only one.
        (tmp_path / "simsentry_results.xml").write_text(
            '<?xml version="1.0"?><testsuites><testsuite name="x" tests="1" '
            'failures="0" errors="0" time="1.0" timestamp="2026-01-01T00:00:00+00:00">'
            '<testcase name="wh_nav_bas_001" classname="c" time="1.0"/>'
            "</testsuite></testsuites>",
            encoding="utf-8",
        )

        runner = CliRunner(env={"COLUMNS": "200"})
        # Default --no-all-replays: filter to one.
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "junit"],
        )
        assert result.exit_code == 0, result.output
        names = {
            tc.get("name")
            for tc in ET.parse(tmp_path / "simsentry_results.xml").getroot().iter("testcase")
        }
        assert names == {"wh_nav_bas_001"}

        # --all-replays: both seeds.
        result = runner.invoke(
            main,
            ["report", "--input", str(tmp_path), "--format", "junit", "--all-replays"],
        )
        assert result.exit_code == 0, result.output
        names = {
            tc.get("name")
            for tc in ET.parse(tmp_path / "simsentry_results.xml").getroot().iter("testcase")
        }
        assert names == {"wh_nav_bas_001", "wh_nav_bas_002"}


class TestCliRunProGating:
    """`simsentry run --format json` and `--format all` must abort with a
    Pro-license notice when ``simsentry-pro`` is missing. The check fires
    before seed resolution, so these tests don't need fixture seeds.
    """

    def test_run_format_json_without_pro_exits_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: None)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--format", "json"])

        assert result.exit_code == 1, result.output
        assert "JSON evidence reports are a Pro feature" in result.output

    def test_run_format_all_without_pro_exits_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`--format all` requests JSON + HTML + JUnit. JSON gating fires
        first; the user only ever sees one Pro notice."""
        from simsentry.reports import generate as _gen_mod
        import simsentry.cli as _cli_mod

        monkeypatch.setattr(_gen_mod, "_get_json_reporter", lambda: None)
        monkeypatch.setattr(_cli_mod, "_get_json_reporter", lambda: None)
        monkeypatch.setattr(_gen_mod, "_get_html_reporter", lambda: None)
        monkeypatch.setattr(_cli_mod, "_get_html_reporter", lambda: None)

        runner = CliRunner(env={"COLUMNS": "200"})
        result = runner.invoke(main, ["run", "--format", "all"])

        assert result.exit_code == 1, result.output
        assert "Pro feature" in result.output


class TestRunStillWritesXml:
    def test_run_still_writes_xml(self, tmp_path: Path) -> None:
        """Synthesize two replay bundles (as a completed run would) and
        confirm `emit_reports` produces the familiar XML at the standard path.
        """
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_failed_result("wh_nav_adv_003"))

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=True,
        )

        xml_path = tmp_path / "simsentry_results.xml"
        assert xml_path.is_file()

        tree = ET.parse(xml_path)
        suite = tree.getroot().find("testsuite")
        assert suite.get("tests") == "2"
        assert suite.get("failures") == "1"


class TestResilience:
    """Guards against a partially-written / hand-edited output dir."""

    def test_malformed_xml_falls_back_to_all_replays(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_002"))

        # A half-written JUnit file left by an interrupted run.
        (tmp_path / "simsentry_results.xml").write_text("<testsuites><testsuite", encoding="utf-8")

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT},
            include_all_replays=False,
        )

        tree = ET.parse(tmp_path / "simsentry_results.xml")
        names = {tc.get("name") for tc in tree.getroot().iter("testcase")}
        assert names == {"wh_nav_bas_001", "wh_nav_bas_002"}

    def test_extract_seed_ids_none_on_malformed_xml(self, tmp_path: Path) -> None:
        xml_path = tmp_path / "broken.xml"
        xml_path.write_text("<testsuites><testsuite", encoding="utf-8")
        assert _extract_xml_seed_ids(xml_path) is None

    def test_extract_seed_ids_none_on_non_testsuite_root(self, tmp_path: Path) -> None:
        xml_path = tmp_path / "other.xml"
        xml_path.write_text("<foo><bar/></foo>", encoding="utf-8")
        assert _extract_xml_seed_ids(xml_path) is None

    def test_load_results_skips_corrupt_result_json(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))

        bad = tmp_path / "replays" / "wh_nav_bas_999"
        bad.mkdir(parents=True, exist_ok=True)
        (bad / "result.json").write_text("{not json", encoding="utf-8")

        results = _load_results_from_replays(tmp_path / "replays")
        assert [r.seed_id for r in results] == ["wh_nav_bas_001"]


class TestLeftOutSeedFiles:
    """The run records the seed files it left out, so reports rebuilt from the folder name them."""

    def test_the_record_round_trips(self, tmp_path: Path) -> None:
        left_out = [_make_left_out_result()]

        write_left_out_results(tmp_path / "replays", left_out)

        assert load_left_out_results(tmp_path / "replays") == left_out

    def test_an_empty_list_removes_an_earlier_record(self, tmp_path: Path) -> None:
        write_left_out_results(tmp_path / "replays", [_make_left_out_result()])

        write_left_out_results(tmp_path / "replays", [])

        assert not (tmp_path / "replays" / LEFT_OUT_FILENAME).exists()
        assert load_left_out_results(tmp_path / "replays") == []

    def test_an_unreadable_record_is_skipped_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        (tmp_path / "replays").mkdir()
        (tmp_path / "replays" / LEFT_OUT_FILENAME).write_text("{not json", encoding="utf-8")

        with caplog.at_level("WARNING", logger="simsentry.reports.generate"):
            assert load_left_out_results(tmp_path / "replays") == []
        assert "Failed to read" in caplog.text

    def test_rebuilt_reports_name_a_left_out_file(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path, _make_passed_result("wh_nav_bas_001"))
        write_left_out_results(tmp_path / "replays", [_make_left_out_result()])

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT, MARKDOWN},
            include_all_replays=False,
        )

        suite = ET.parse(tmp_path / "simsentry_results.xml").getroot().find("testsuite")
        assert suite is not None
        assert (suite.get("tests"), suite.get("errors")) == ("2", "1")
        case = next(tc for tc in suite.iter("testcase") if tc.get("name") == "wh_nav_bas_901")
        error = case.find("error")
        assert error is not None and error.get("type") == "ConfigError"
        assert "wh_nav_bas_901.yaml did not load" in (error.get("message") or "")
        summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert "SimSentry: 1 of 2 scenarios passed (1 error)" in summary
        assert "wh_nav_bas_901.yaml did not load, so the suite did not run it." in summary

    def test_an_earlier_runs_bundle_under_a_left_out_id_stays_out(self, tmp_path: Path) -> None:
        _write_bundle(
            tmp_path,
            _make_passed_result("wh_nav_bas_901", suite_started_at="2026-04-17T09:00:00+00:00"),
        )
        this_run = [_make_passed_result("wh_nav_bas_001"), _make_left_out_result()]
        _write_bundle(tmp_path, this_run[0])
        write_left_out_results(tmp_path / "replays", this_run[1:])
        write_junit_report(this_run, tmp_path, replays_dir=tmp_path / "replays")

        emit_reports(
            replays_dir=tmp_path / "replays",
            output_dir=tmp_path,
            formats={JUNIT, MARKDOWN},
            include_all_replays=False,
        )

        suite = ET.parse(tmp_path / "simsentry_results.xml").getroot().find("testsuite")
        assert suite is not None
        assert (suite.get("tests"), suite.get("errors")) == ("2", "1")
        names = [tc.get("name") for tc in suite.iter("testcase")]
        assert sorted(names) == ["wh_nav_bas_001", "wh_nav_bas_901"]
        summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
        assert "SimSentry: 1 of 2 scenarios passed (1 error)" in summary


class TestIsEarlierBundleOfLeftOut:
    """A bundle under a left-out seed id counts only when it holds this run's start stamp."""

    def test_another_runs_bundle_under_the_id_is_earlier(self) -> None:
        bundle = _make_passed_result("wh_nav_bas_901", suite_started_at="2026-04-17T09:00:00+00:00")
        assert is_earlier_bundle_of_left_out(bundle, [_make_left_out_result()])

    def test_this_runs_bundle_under_the_id_is_kept(self) -> None:
        bundle = _make_passed_result("wh_nav_bas_901")
        assert not is_earlier_bundle_of_left_out(bundle, [_make_left_out_result()])

    def test_a_bundle_under_another_id_is_kept(self) -> None:
        bundle = _make_passed_result("wh_nav_bas_001", suite_started_at="2026-04-17T09:00:00+00:00")
        assert not is_earlier_bundle_of_left_out(bundle, [_make_left_out_result()])
