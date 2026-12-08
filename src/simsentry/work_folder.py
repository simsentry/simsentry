# SPDX-License-Identifier: MIT
"""A run's work folder: its processes' temporary files, the record a failed bundle save leaves in it, and its removal."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

logger = logging.getLogger(__name__)

_BUNDLE_NOT_SAVED_GLOB: str = "bundle_not_saved_*.json"

UNSAVED_RUNS_DIR: str = "unsaved"
"""Folder in a work folder that holds the files of each run whose bundle was not saved."""

CHILD_FILES_PREFIX: str = "child_files_"
"""Name prefix of the folder in a work folder that holds a scenario's processes' temporary files."""

NO_BYTECODE_ENV: dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
"""Environment that stops a Python process from writing bytecode next to the modules it imports."""


class BundleNotSaved(BaseModel):
    """A replay bundle that is missing files its work folder holds.

    Attributes:
        seed_id: The seed the bundle is for.
        bundle_dir: Where the bundle was to be written.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    bundle_dir: str


# Records this process could not write, for example on a full disk. Another process sees only
# the record files, so this list keeps the folder for a removal in this process.
_UNWRITTEN_RECORDS: list[tuple[Path, BundleNotSaved]] = []


def bundle_not_saved_name(seed_id: str) -> str:
    """Return the file name of the record a failed save of *seed_id*'s bundle leaves."""
    return f"bundle_not_saved_{seed_id}.json"


def record_bundle_not_saved(work_dir: Path, seed_id: str, bundle_dir: Path) -> None:
    """Record in *work_dir* that *bundle_dir* is missing files the folder holds.

    A work folder that holds this record is kept when the run ends. A record
    that cannot be written is remembered by this process instead, so a
    removal in this process still keeps the folder. Never raises.

    Args:
        work_dir: The work folder the bundle was to be copied from.
        seed_id: The seed the bundle is for.
        bundle_dir: Where the bundle was to be written.
    """
    record = BundleNotSaved(seed_id=seed_id, bundle_dir=str(bundle_dir))
    try:
        (Path(work_dir) / bundle_not_saved_name(seed_id)).write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )
    except OSError:
        logger.exception(
            "Could not record in %s that the bundle for seed '%s' was not saved", work_dir, seed_id
        )
        _UNWRITTEN_RECORDS.append((Path(work_dir), record))


def _describe_record(path: Path) -> str:
    try:
        seed_id = BundleNotSaved.model_validate_json(path.read_text(encoding="utf-8")).seed_id
    except (OSError, ValidationError):
        return str(path.parent)
    return f"{seed_id} in {path.parent}"


def _unsaved_runs_in(folder: Path) -> list[str]:
    """Describe every record inside *folder*, written or only remembered."""
    described = [
        _describe_record(record) for record in sorted(folder.rglob(_BUNDLE_NOT_SAVED_GLOB))
    ]
    for work_dir, record in _UNWRITTEN_RECORDS:
        if work_dir == folder or folder in work_dir.parents:
            described.append(f"{record.seed_id} in {work_dir}")
    return described


def remove_work_folder(folder: Path, *, keep: bool) -> None:
    """Remove a run's work folder, or keep it and log where it is.

    The folder is kept when *keep* is set, or when it holds a record that a
    replay bundle is missing files the folder holds. Never raises.

    Args:
        folder: The work folder the run created.
        keep: Keep the folder whatever it holds.
    """
    folder = Path(folder)
    if not folder.exists():
        return
    if keep:
        logger.warning("Kept the work directory %s (--keep-work-dir).", folder)
        return
    unsaved = _unsaved_runs_in(folder)
    if unsaved:
        logger.warning(
            "Kept the work directory %s: %d replay bundle(s) could not be saved in full. "
            "Their files are here: %s.",
            folder,
            len(unsaved),
            ", ".join(unsaved),
        )
        return
    try:
        shutil.rmtree(folder)
    except OSError as exc:
        logger.warning("Could not remove the work directory %s: %s", folder, exc)


def _child_files_env(folder: Path) -> dict[str, str]:
    # gzserver reads TMP for its shader folder. Python's tempfile and libpulse read TMPDIR.
    # Mesa's cache is off, not moved. A new cache per scenario would compile every shader anyway.
    return {
        "TMPDIR": str(folder),
        "TMP": str(folder),
        "PULSE_RUNTIME_PATH": str(folder / "pulse"),
        "MESA_SHADER_CACHE_DISABLE": "true",
        **NO_BYTECODE_ENV,
    }


@contextmanager
def child_files_folder(work_dir: Path) -> Iterator[Path]:
    """Give processes started in the context a new temporary folder, removed when it ends.

    Args:
        work_dir: The scenario's work folder.

    Yields:
        The new folder.
    """
    # tempfile picks its folder once per process, so it is read before TMPDIR changes.
    tempfile.gettempdir()
    folder = Path(tempfile.mkdtemp(prefix=CHILD_FILES_PREFIX, dir=work_dir))
    env = _child_files_env(folder)
    saved = {name: os.environ.get(name) for name in env}
    try:
        os.environ.update(env)
        yield folder
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(folder, ignore_errors=True)
