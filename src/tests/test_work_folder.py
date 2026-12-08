# SPDX-License-Identifier: MIT
"""Tests for simsentry.work_folder: the processes' temporary folder, the unsaved-bundle record and the folder's removal."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from simsentry import work_folder
from simsentry.work_folder import (
    CHILD_FILES_PREFIX,
    BundleNotSaved,
    bundle_not_saved_name,
    child_files_folder,
    record_bundle_not_saved,
    remove_work_folder,
)

_CHILD_FILES_ENV_NAMES = (
    "TMPDIR",
    "TMP",
    "PULSE_RUNTIME_PATH",
    "MESA_SHADER_CACHE_DISABLE",
    "PYTHONDONTWRITEBYTECODE",
)


@pytest.fixture(autouse=True)
def _no_remembered_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(work_folder, "_UNWRITTEN_RECORDS", [])


class TestRecordBundleNotSaved:
    def test_the_record_names_the_seed_and_the_bundle(self, tmp_path: Path) -> None:
        record_bundle_not_saved(tmp_path, "wh_nav_bas_003", tmp_path / "out" / "wh_nav_bas_003")

        record = BundleNotSaved.model_validate_json(
            (tmp_path / bundle_not_saved_name("wh_nav_bas_003")).read_text(encoding="utf-8")
        )
        assert record.seed_id == "wh_nav_bas_003"
        assert record.bundle_dir == str(tmp_path / "out" / "wh_nav_bas_003")

    def test_a_folder_it_cannot_write_is_logged_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        record_bundle_not_saved(tmp_path / "missing", "wh_nav_bas_003", tmp_path / "out")

        assert "wh_nav_bas_003" in caplog.text


class TestRemoveWorkFolder:
    def test_the_folder_is_removed(self, tmp_path: Path) -> None:
        folder = tmp_path / "simsentry_run_x"
        (folder / "worker_0").mkdir(parents=True)
        (folder / "worker_0" / "odom.log").write_text("sample\n")

        remove_work_folder(folder, keep=False)

        assert not folder.exists()

    def test_keep_leaves_the_folder_and_names_it(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_run_x"
        folder.mkdir()

        with caplog.at_level(logging.WARNING):
            remove_work_folder(folder, keep=True)

        assert folder.is_dir()
        assert f"Kept the work directory {folder} (--keep-work-dir)." in caplog.text

    def test_a_record_anywhere_inside_keeps_the_folder(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_pool_x"
        kept = folder / "worker_1" / "unsaved" / "wh_nav_bas_003"
        kept.mkdir(parents=True)
        record_bundle_not_saved(kept, "wh_nav_bas_003", tmp_path / "out")

        with caplog.at_level(logging.WARNING):
            remove_work_folder(folder, keep=False)

        assert folder.is_dir()
        assert f"Kept the work directory {folder}: 1 replay bundle(s)" in caplog.text
        assert f"wh_nav_bas_003 in {kept}" in caplog.text

    def test_an_unreadable_record_still_keeps_the_folder(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_run_x"
        folder.mkdir()
        (folder / bundle_not_saved_name("wh_nav_bas_003")).write_text("{")

        with caplog.at_level(logging.WARNING):
            remove_work_folder(folder, keep=False)

        assert folder.is_dir()
        assert str(folder) in caplog.text

    def test_every_seed_recorded_in_one_folder_is_named(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_vectorized_x"
        boot = folder / "batch_0" / "rep_0" / "attempt_0"
        boot.mkdir(parents=True)
        record_bundle_not_saved(boot, "wh_nav_adv_001", tmp_path / "out")
        record_bundle_not_saved(boot, "wh_nav_adv_002", tmp_path / "out")

        with caplog.at_level(logging.WARNING):
            remove_work_folder(folder, keep=False)

        assert f"Kept the work directory {folder}: 2 replay bundle(s)" in caplog.text
        assert f"wh_nav_adv_001 in {boot}, wh_nav_adv_002 in {boot}" in caplog.text

    def test_a_record_that_could_not_be_written_still_keeps_the_folder(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_run_x"
        folder.mkdir()
        with patch(
            "simsentry.work_folder.Path.write_text",
            side_effect=OSError(28, "No space left on device"),
        ):
            record_bundle_not_saved(folder, "wh_nav_bas_003", tmp_path / "out")

        with caplog.at_level(logging.WARNING):
            remove_work_folder(folder, keep=False)

        assert folder.is_dir()
        assert not list(folder.iterdir())
        assert f"Kept the work directory {folder}: 1 replay bundle(s)" in caplog.text
        assert f"wh_nav_bas_003 in {folder}" in caplog.text

    def test_a_remembered_record_in_another_folder_does_not_keep_this_one(
        self, tmp_path: Path
    ) -> None:
        other = tmp_path / "simsentry_run_other"
        other.mkdir()
        folder = tmp_path / "simsentry_run_x"
        folder.mkdir()
        with patch("simsentry.work_folder.Path.write_text", side_effect=OSError("disk full")):
            record_bundle_not_saved(other, "wh_nav_bas_003", tmp_path / "out")

        remove_work_folder(folder, keep=False)

        assert not folder.exists()

    def test_a_missing_folder_is_left_alone(self, tmp_path: Path) -> None:
        remove_work_folder(tmp_path / "gone", keep=False)

    def test_a_failed_removal_is_logged_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        folder = tmp_path / "simsentry_run_x"
        folder.mkdir()

        with (
            patch("simsentry.work_folder.shutil.rmtree", side_effect=OSError("busy")),
            caplog.at_level(logging.WARNING),
        ):
            remove_work_folder(folder, keep=False)

        assert f"Could not remove the work directory {folder}: busy" in caplog.text


class TestChildFilesFolder:
    def test_the_processes_write_into_a_new_folder_in_the_work_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in _CHILD_FILES_ENV_NAMES:
            monkeypatch.delenv(name, raising=False)

        with child_files_folder(tmp_path) as folder:
            assert folder.parent == tmp_path
            assert folder.name.startswith(CHILD_FILES_PREFIX)
            assert folder.is_dir()
            assert os.environ["TMPDIR"] == str(folder)
            assert os.environ["TMP"] == str(folder)
            assert os.environ["PULSE_RUNTIME_PATH"] == str(folder / "pulse")
            assert os.environ["MESA_SHADER_CACHE_DISABLE"] == "true"
            assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"

        assert not folder.exists()
        assert not any(name in os.environ for name in _CHILD_FILES_ENV_NAMES)

    def test_a_started_python_process_writes_its_temporary_files_there_and_no_bytecode(
        self, tmp_path: Path
    ) -> None:
        script = "import sys, tempfile; print(tempfile.gettempdir(), sys.dont_write_bytecode)"
        with child_files_folder(tmp_path) as folder:
            proc = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, check=True
            )

        assert proc.stdout.split() == [str(folder), "True"]

    def test_this_process_keeps_its_own_temporary_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outer = tmp_path / "outer"
        outer.mkdir()
        monkeypatch.setenv("TMPDIR", str(outer))
        monkeypatch.setattr(tempfile, "tempdir", None)

        with child_files_folder(tmp_path):
            assert tempfile.gettempdir() == str(outer)

        assert os.environ["TMPDIR"] == str(outer)

    def test_an_exception_still_restores_the_environment_and_removes_the_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TMP", "/customer/tmp")
        monkeypatch.delenv("TMPDIR", raising=False)

        with pytest.raises(RuntimeError), child_files_folder(tmp_path) as folder:
            (folder / "gazebo-user-rtshaderlibcache").mkdir()
            raise RuntimeError

        assert not folder.exists()
        assert os.environ["TMP"] == "/customer/tmp"
        assert "TMPDIR" not in os.environ

    def test_each_context_gets_a_folder_of_its_own(self, tmp_path: Path) -> None:
        with child_files_folder(tmp_path) as first:
            (first / "left.txt").write_text("x", encoding="utf-8")
        with child_files_folder(tmp_path) as second:
            assert list(second.iterdir()) == []
