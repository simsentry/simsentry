# SPDX-License-Identifier: MIT
"""Read saved replay bundles into their models."""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from simsentry.reports.replay import (
    BundleMetadata,
    BundleReadError,
    read_bundle_file,
    read_bundle_metadata,
)
from simsentry.runner import ScenarioResult
from simsentry.scenarios.loader import seed_id_pattern

logger = logging.getLogger(__name__)

_REQUIRED_BUNDLE_FILES = ("metadata.json", "result.json", "seed.yaml")


class ReplayBundle(BaseModel):
    """A saved replay bundle, read and checked."""

    model_config = ConfigDict(extra="forbid")

    metadata: BundleMetadata
    result: ScenarioResult
    seed_path: Path
    sdf_path: Path | None
    map_yaml_path: Path | None


class ListedBundle(BaseModel):
    """A replay bundle found under a report directory."""

    model_config = ConfigDict(extra="forbid")

    bundle_path: Path
    metadata: BundleMetadata


def read_bundle_result(bundle_dir: Path) -> ScenarioResult:
    """Read a bundle's ``result.json``.

    Args:
        bundle_dir: The bundle directory.

    Returns:
        The bundle's scenario result.

    Raises:
        OSError: If the file cannot be read.
        BundleReadError: If the file fails :class:`ScenarioResult`.
    """
    return read_bundle_file(Path(bundle_dir) / "result.json", ScenarioResult)


def _check_seed_ids(bundle_dir: Path, metadata: BundleMetadata, result: ScenarioResult) -> None:
    """Check both files' ``seed_id`` against the seed schema's id pattern.

    Raises:
        BundleReadError: If a ``seed_id`` does not match the pattern.
    """
    pattern = seed_id_pattern()
    for source, record in (("metadata.json", metadata), ("result.json", result)):
        if not pattern.fullmatch(record.seed_id):
            raise BundleReadError(
                bundle_dir / source,
                "seed_id",
                f"Replay bundle {source} carries seed_id {record.seed_id!r}, which "
                f"does not match the seed id pattern {pattern.pattern!r}: "
                "the bundle is corrupt or was hand-edited.",
            )


def load_replay_bundle(bundle_dir: Path) -> ReplayBundle:
    """Read a previously saved replay bundle.

    Args:
        bundle_dir: Path to the bundle directory (e.g.
            ``output/replays/wh_nav_bas_001``).

    Returns:
        The bundle's run record, its scenario result and the paths of its
        seed, world and map (``None`` for a world or map it does not hold).

    Raises:
        FileNotFoundError: If *bundle_dir* does not exist or is missing
            any of the required files (``metadata.json``,
            ``result.json``, ``seed.yaml``).
        BundleReadError: If ``metadata.json`` or ``result.json`` fails its
            model, or a ``seed_id`` in either does not match the seed id
            pattern (the value flows into replay commands and paths, so a
            hand-edited bundle must fail here, not there).
    """
    bundle_dir = Path(bundle_dir)

    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Replay bundle directory does not exist: {bundle_dir}")

    for name in _REQUIRED_BUNDLE_FILES:
        required = bundle_dir / name
        if not required.is_file():
            raise FileNotFoundError(f"Replay bundle is missing required file: {required}")

    metadata = read_bundle_metadata(bundle_dir)
    result = read_bundle_result(bundle_dir)
    _check_seed_ids(bundle_dir, metadata, result)

    sdf_path = bundle_dir / "world.sdf"
    map_yaml_path = bundle_dir / "map.yaml"
    return ReplayBundle(
        metadata=metadata,
        result=result,
        seed_path=bundle_dir / "seed.yaml",
        sdf_path=sdf_path if sdf_path.is_file() else None,
        map_yaml_path=map_yaml_path if map_yaml_path.is_file() else None,
    )


def list_replay_bundles(output_dir: Path) -> list[ListedBundle]:
    """Find the replay bundles under *output_dir*.

    A bundle whose ``metadata.json`` cannot be read is left out with a
    warning that names the file and the field.

    Args:
        output_dir: Root output directory containing a ``replays/``
            subdirectory.

    Returns:
        One entry per bundle, newest first by its recorded timestamp. Empty
        when no bundles are found or the ``replays/`` directory does not
        exist.
    """
    replays_dir = Path(output_dir) / "replays"

    if not replays_dir.is_dir():
        return []

    bundles: list[ListedBundle] = []
    for entry in replays_dir.iterdir():
        if not entry.is_dir() or not (entry / "metadata.json").is_file():
            continue
        try:
            metadata = read_bundle_metadata(entry)
        except (OSError, BundleReadError) as exc:
            logger.warning("Skipping invalid bundle at %s: %s", entry, exc)
            continue
        bundles.append(ListedBundle(bundle_path=entry, metadata=metadata))

    bundles.sort(key=lambda b: b.metadata.timestamp, reverse=True)
    return bundles
