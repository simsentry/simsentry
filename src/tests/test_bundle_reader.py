# SPDX-License-Identifier: MIT
"""Tests for simsentry.reports.bundle_reader: reading replay bundles into their models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from simsentry.reports.bundle_reader import (
    ListedBundle,
    list_replay_bundles,
    load_replay_bundle,
    read_bundle_result,
)
from simsentry.reports.replay import (
    BundleMetadata,
    BundleReadError,
    write_bundle_metadata,
    write_suite_run_sidecar,
)
from simsentry.runner import ScenarioResult


def _write_bundle(
    output_dir: Path,
    seed_id: str = "wh_nav_bas_001",
    *,
    status: str = "passed",
    robot_model: str | None = "waffle",
) -> Path:
    bundle = output_dir / "replays" / seed_id
    bundle.mkdir(parents=True)
    result = ScenarioResult(seed_id=seed_id, status=status, robot_model=robot_model)
    (bundle / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    write_bundle_metadata(bundle, SimpleNamespace(id=seed_id), result)
    (bundle / "seed.yaml").write_text(f"id: {seed_id}\n", encoding="utf-8")
    return bundle


def _edit_json(path: Path, **changes: object) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


class TestLoadReplayBundle:
    def test_reads_both_files_into_their_models(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, status="failed")

        loaded = load_replay_bundle(bundle)

        assert isinstance(loaded.metadata, BundleMetadata)
        assert isinstance(loaded.result, ScenarioResult)
        assert loaded.metadata.seed_id == "wh_nav_bas_001"
        assert loaded.result.status == "failed"
        assert loaded.result.robot_model == "waffle"
        assert loaded.seed_path == bundle / "seed.yaml"
        assert loaded.sdf_path is None
        assert loaded.map_yaml_path is None

    def test_returns_the_world_and_map_it_holds(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        (bundle / "world.sdf").write_text("<sdf/>", encoding="utf-8")
        (bundle / "map.yaml").write_text("image: map.pgm\n", encoding="utf-8")

        loaded = load_replay_bundle(bundle)

        assert loaded.sdf_path == bundle / "world.sdf"
        assert loaded.map_yaml_path == bundle / "map.yaml"

    def test_raises_on_missing_directory(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="does not exist"):
            load_replay_bundle(tmp_path / "replays" / "nonexistent")

    @pytest.mark.parametrize("name", ["metadata.json", "result.json", "seed.yaml"])
    def test_raises_on_missing_required_file(self, tmp_path: Path, name: str) -> None:
        bundle = _write_bundle(tmp_path)
        (bundle / name).unlink()

        with pytest.raises(FileNotFoundError, match="missing required file"):
            load_replay_bundle(bundle)

    def test_a_result_that_fails_its_model_names_the_file_and_the_field(
        self, tmp_path: Path
    ) -> None:
        bundle = _write_bundle(tmp_path)
        _edit_json(bundle / "result.json", status="maybe")

        with pytest.raises(BundleReadError) as raised:
            load_replay_bundle(bundle)

        assert raised.value.path == bundle / "result.json"
        assert raised.value.field == "status"
        assert f"{bundle / 'result.json'} cannot be read: field 'status'" in str(raised.value)

    def test_metadata_that_fails_its_model_names_the_file_and_the_field(
        self, tmp_path: Path
    ) -> None:
        bundle = _write_bundle(tmp_path)
        data = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        del data["timestamp"]
        (bundle / "metadata.json").write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(BundleReadError) as raised:
            load_replay_bundle(bundle)

        assert raised.value.path == bundle / "metadata.json"
        assert raised.value.field == "timestamp"
        assert "metadata.json cannot be read: field 'timestamp': Field required" in str(
            raised.value
        )

    def test_a_field_the_model_does_not_have_is_refused(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        _edit_json(bundle / "metadata.json", operator="someone")

        with pytest.raises(BundleReadError) as raised:
            load_replay_bundle(bundle)

        assert raised.value.field == "operator"

    def test_a_file_that_is_not_json_names_the_file(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        (bundle / "result.json").write_text("{not json", encoding="utf-8")

        with pytest.raises(BundleReadError) as raised:
            load_replay_bundle(bundle)

        assert raised.value.field is None
        assert f"{bundle / 'result.json'} cannot be read: Invalid JSON" in str(raised.value)

    def test_rejects_a_nonconforming_seed_id(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        _edit_json(bundle / "metadata.json", seed_id="../../../etc")

        with pytest.raises(BundleReadError, match="does not match the seed id pattern") as raised:
            load_replay_bundle(bundle)

        assert raised.value.path == bundle / "metadata.json"
        assert raised.value.field == "seed_id"

    def test_a_robot_model_that_is_not_a_name_is_refused(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        _edit_json(bundle / "result.json", robot_model={"not": "a string"})

        with pytest.raises(BundleReadError) as raised:
            load_replay_bundle(bundle)

        assert raised.value.path == bundle / "result.json"
        assert raised.value.field == "robot_model"


class TestReadBundleResult:
    def test_reads_the_result_the_run_wrote(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path, status="timeout")

        assert read_bundle_result(bundle).status == "timeout"

    def test_a_missing_file_raises_os_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_bundle_result(tmp_path)

    def test_reads_the_owned_process_exits_the_run_named(self, tmp_path: Path) -> None:
        bundle = _write_bundle(tmp_path)
        exit_record = {
            "name": "robot_state_publisher",
            "pid": 7777,
            "status": "code 1",
            "role": "named",
            "consequence": "Nav2 keeps the static transforms it published, which do not expire.",
            "seen_sim_s": 72.3,
            "after_dispatch_s": 12.3,
        }
        _edit_json(bundle / "result.json", owned_process_exits=[exit_record])

        [owned] = read_bundle_result(bundle).owned_process_exits
        assert owned.model_dump() == exit_record


class TestListReplayBundles:
    def test_lists_every_bundle_newest_first(self, tmp_path: Path) -> None:
        old = _write_bundle(tmp_path, "wh_nav_bas_001")
        new = _write_bundle(tmp_path, "wh_nav_bas_002", status="failed")
        _edit_json(old / "metadata.json", timestamp="2024-01-01T00:00:00+00:00")
        _edit_json(new / "metadata.json", timestamp="2025-06-15T12:00:00+00:00")

        bundles = list_replay_bundles(tmp_path)

        assert all(isinstance(b, ListedBundle) for b in bundles)
        assert [b.metadata.seed_id for b in bundles] == ["wh_nav_bas_002", "wh_nav_bas_001"]
        assert [b.metadata.status for b in bundles] == ["failed", "passed"]
        assert [b.bundle_path for b in bundles] == [new, old]

    def test_returns_empty_without_a_replays_directory(self, tmp_path: Path) -> None:
        assert list_replay_bundles(tmp_path) == []

    def test_skips_directories_without_metadata(self, tmp_path: Path) -> None:
        _write_bundle(tmp_path)
        (tmp_path / "replays" / "broken_bundle").mkdir()

        assert [b.metadata.seed_id for b in list_replay_bundles(tmp_path)] == ["wh_nav_bas_001"]

    def test_the_suite_record_is_not_a_bundle(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, None, 10.0)

        assert list_replay_bundles(tmp_path) == []

    def test_unreadable_metadata_is_left_out_with_a_warning_naming_file_and_field(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _write_bundle(tmp_path, "wh_nav_bas_001")
        bad = _write_bundle(tmp_path, "wh_nav_bas_002")
        _edit_json(bad / "metadata.json", status=3)

        with caplog.at_level(logging.WARNING, logger="simsentry.reports.bundle_reader"):
            bundles = list_replay_bundles(tmp_path)

        assert [b.metadata.seed_id for b in bundles] == ["wh_nav_bas_001"]
        assert f"{bad / 'metadata.json'} cannot be read: field 'status'" in caplog.text
