# SPDX-License-Identifier: MIT
"""Replay bundle capture for SimSentry.

Saves all artifacts needed to reproduce a scenario run into a
self-contained directory ("replay bundle"), and reads the bundle's
files and the suite record back into their models.

Bundle layout (everything after ``metadata.json`` is copied only when
the run produced it, and a bundle saved after the run received a signal holds
its streams uncompressed in the same ``.gz`` files)::

    output/replays/<seed_id>/
        seed.yaml                   ← copy of the original seed
        world.sdf                   ← copy of the generated SDF
        map.pgm                     ← copy of the generated map
        map.yaml                    ← copy of the generated map metadata
        result.json                 ← serialized ScenarioResult
        metadata.json               ← run metadata (SimSentry versions, image build, timestamp, engine …)
        nav2_params.yaml            ← the Nav2 parameters the run launched with
        <behavior tree>.xml         ← the navigate_to_pose tree those parameters name, else Nav2's own
        simsentry_run.log           ← the scenario's own log at INFO
        isaac_child.log             ← the Isaac child's output (Isaac engine)
        nav2_container.log          ← Nav2 stack output
        gzserver.log                ← Gazebo server output (Gazebo engine)
        robot_state_publisher.log   ← TF publisher output
        keepout_mask_server.log     ← keepout mask server output (forbidden zones)
        keepout_info_server.log     ← keepout filter info server output (forbidden zones)
        speed_mask_server.log       ← speed mask server output (speed zones)
        speed_info_server.log       ← speed filter info server output (speed zones)
        pointcloud_to_laserscan.log ← scan converter output (Isaac point-cloud lidar)
        clock.log.gz                ← gzipped /clock stream behind the sim-time budget
        drive_probe_odom.log.gz     ← gzipped /odom stream the drive probe measured
        drive_probe_cmd_vel.log.gz  ← gzipped /cmd_vel stream of the drive probe's commands
        contacts.log.gz             ← gzipped contact-sensor stream, reduced to the lines the collision gate reads
        odom.log.gz                 ← gzipped /odom stream behind the speed, zone and clearance verdicts
        scan.log.gz                 ← gzipped /scan stream behind the raw lidar minimum
        ground_truth.log.gz         ← gzipped ground-truth pose stream behind the zone and clearance verdicts (robots whose /odom is not their world pose)
        actor_positions.json        ← actor trajectory samples (dynamic actors)
        actor_driver.log            ← actor driver output (dynamic actors)
        worker.log                  ← the pool worker's log (a worker that returned no result)
        rosbag/                     ← recorded bag (rosbag recording on)
        rosbag.log                  ← the rosbag recorder's output (rosbag recording on)

Typical usage::

    from simsentry.reports.replay import save_replay_bundle

    bundle = save_replay_bundle(seed, result, output_dir, seed_yaml_path=src)
"""

from __future__ import annotations

import gzip
import logging
import os
import shutil
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ConfigDict, StrictFloat, ValidationError

from simsentry.adapters.clock import CLOCK_LOG_NAME
from simsentry.adapters.drive_preflight import (
    DRIVE_PROBE_CMD_VEL_LOG_NAME,
    DRIVE_PROBE_ODOM_LOG_NAME,
)
from simsentry.adapters.gazebo import GZSERVER_LOG_NAME
from simsentry.adapters.isaac import (
    LASER_SCAN_LOG_NAME,
    LOW_LASER_SCAN_LOG_NAME,
    POINT_CLOUD_LOG_NAME,
    SCAN_CONVERTER_LOG_NAME,
    SCAN_MERGER_LOG_NAME,
    ScanBand,
)
from simsentry.adapters.nav2 import (
    COSTMAP_FILTER_LOG_NAMES,
    NAV2_CONTAINER_LOG_NAME,
    NAV2_PARAMS_NAME,
    NAV_GOAL_CLIENT_LOG_NAME,
    RSP_LOG_NAME,
    launched_behavior_tree,
)
from simsentry.adapters.process_group import signal_received
from simsentry.eval.actors import ACTOR_POSITIONS_NAME
from simsentry.eval.metrics import (
    CONTACT_RECORDER_LOG_NAME,
    CONTACTS_LOG_NAME,
    GROUND_TRUTH_LOG_NAME,
    LOW_SCAN_LOG_NAME,
    ODOM_LOG_NAME,
    ROSBAG_DIR_NAME,
    ROSBAG_LOG_NAME,
    SCAN_LOG_NAME,
    STACK_TOPIC_RECORDER_LOG_NAME,
)
from simsentry.host_counters import HOST_COUNTERS_NAME
from simsentry.cpu_wait import SuiteCpuWait
from simsentry.isolation import CpuSizing
from simsentry.scenario_log import RUN_LOG_NAME
from simsentry.work_folder import record_bundle_not_saved

if TYPE_CHECKING:
    from simsentry.runner import ScenarioResult
    from simsentry.scenarios.loader import ScenarioSeed

logger = logging.getLogger(__name__)

# Per-process stdout/stderr captures the runner writes into work_dir (Nav2
# container, gzserver, robot_state_publisher, costmap filter
# servers, the Isaac scan converter and merger, the contact recorder, the
# silence checks' recorder, the goal action client, the Pro rosbag recorder)
# and the logs of the Isaac point cloud, scan and low scan; each is copied
# into the bundle when present.
PROCESS_LOG_NAMES: tuple[str, ...] = (
    NAV2_CONTAINER_LOG_NAME,
    GZSERVER_LOG_NAME,
    RSP_LOG_NAME,
    *COSTMAP_FILTER_LOG_NAMES,
    SCAN_CONVERTER_LOG_NAME,
    SCAN_MERGER_LOG_NAME,
    POINT_CLOUD_LOG_NAME,
    LASER_SCAN_LOG_NAME,
    LOW_LASER_SCAN_LOG_NAME,
    CONTACT_RECORDER_LOG_NAME,
    STACK_TOPIC_RECORDER_LOG_NAME,
    NAV_GOAL_CLIENT_LOG_NAME,
    ROSBAG_LOG_NAME,
)

# Configuration the run resolved and launched with, copied into the bundle so
# a verdict can be read against the exact parameters behind it.
RUN_CONFIG_NAMES: tuple[str, ...] = (NAV2_PARAMS_NAME,)

# What the run read of the host it ran on, copied so a stall can be read after the run.
HOST_RECORD_NAMES: tuple[str, ...] = (HOST_COUNTERS_NAME,)

# Topic streams the run records into work_dir: the ones behind the verdicts,
# the /clock stream behind the sim-time budget and the drive probe's two
# streams behind its record. Each is kept for every
# run, even a gate-less one, and stored gzipped to keep bundles small as CI
# artifacts.
STREAM_LOG_NAMES: tuple[str, ...] = (
    CONTACTS_LOG_NAME,
    ODOM_LOG_NAME,
    SCAN_LOG_NAME,
    LOW_SCAN_LOG_NAME,
    GROUND_TRUTH_LOG_NAME,
    CLOCK_LOG_NAME,
    DRIVE_PROBE_ODOM_LOG_NAME,
    DRIVE_PROBE_CMD_VEL_LOG_NAME,
)

# Level 9 takes about three times as long as level 6 for about 1 % fewer bytes.
STREAM_GZIP_LEVEL: int = 6

# The signal is read between chunks, so compression stops within one chunk of it.
_STREAM_CHUNK_BYTES: int = 1 << 20

# Logs still written after the bundle is saved: the run's own log, and the engine's while
# it closes.
ENGINE_CLOSE_LOG_NAMES: tuple[str, ...] = (RUN_LOG_NAME, GZSERVER_LOG_NAME)

try:
    _SIMSENTRY_VERSION = importlib_metadata.version("simsentry")
except importlib_metadata.PackageNotFoundError:  # source tree, not installed
    _SIMSENTRY_VERSION = "0+unknown"

# The CI image sets it from its build arguments, because Docker sets no
# variable in a container that names its image.
IMAGE_BUILD_ENV = "SIMSENTRY_IMAGE_BUILD"


def save_replay_bundle(
    seed: "ScenarioSeed",
    result: "ScenarioResult",
    output_dir: Path,
    seed_yaml_path: Path | None = None,
    sdf_path: Path | None = None,
    map_yaml_path: Path | None = None,
    work_dir: Path | None = None,
) -> Path | None:
    """Persist a replay bundle for a completed scenario run.

    All file-system operations are wrapped in ``try / except`` so that a
    failed bundle save **never** crashes the runner. A failed save that
    copies from *work_dir* leaves a record there
    (:func:`~simsentry.work_folder.record_bundle_not_saved`), so the run
    keeps that folder.

    Args:
        seed: The scenario seed that was executed.
        result: The ``ScenarioResult`` produced by the runner.
        output_dir: Root output directory (e.g. ``Path("output")``).
            The bundle will be created at
            ``output_dir / "replays" / seed.id``.
        seed_yaml_path: Path to the original seed YAML on disk. Copied
            into the bundle as ``seed.yaml`` when provided and existing.
        sdf_path: Path to the generated SDF world file. Copied into the
            bundle as ``world.sdf`` when provided and existing.
        map_yaml_path: Path to the generated map YAML. When provided
            and existing, both the ``.yaml`` and the sibling ``.pgm``
            are copied into the bundle.
        work_dir: The scenario's work folder, which holds the logs, the
            streams, the run's Nav2 parameters and the rosbag the bundle
            copies. ``None`` copies none of them.

    Returns:
        The bundle directory, or ``None`` when the save failed.
    """
    bundle_dir = Path(output_dir) / "replays" / seed.id

    try:
        # The seed YAML can live inside the bundle being overwritten (a bundle
        # replayed onto itself), so read it before the rmtree destroys it.
        seed_yaml: bytes | None = None
        if seed_yaml_path is not None and Path(seed_yaml_path).is_file():
            seed_yaml = Path(seed_yaml_path).read_bytes()

        # Handle pre-existing bundle directory.
        if bundle_dir.exists():
            logger.info("Replay bundle already exists at %s, overwriting", bundle_dir)
            shutil.rmtree(bundle_dir)

        bundle_dir.mkdir(parents=True, exist_ok=True)

        if seed_yaml is not None:
            (bundle_dir / "seed.yaml").write_bytes(seed_yaml)
            logger.info("Copied seed YAML to %s", bundle_dir / "seed.yaml")

        if sdf_path is not None and Path(sdf_path).is_file():
            shutil.copy2(sdf_path, bundle_dir / "world.sdf")
            logger.info("Copied SDF to %s", bundle_dir / "world.sdf")

        if map_yaml_path is not None and Path(map_yaml_path).is_file():
            shutil.copy2(map_yaml_path, bundle_dir / "map.yaml")
            pgm_path = Path(map_yaml_path).with_suffix(".pgm")
            if pgm_path.is_file():
                shutil.copy2(pgm_path, bundle_dir / "map.pgm")
            logger.info("Copied map files to %s", bundle_dir)

        result_json = result.model_dump_json(indent=2)
        (bundle_dir / "result.json").write_text(result_json, encoding="utf-8")
        logger.info("Wrote result.json to %s", bundle_dir / "result.json")

        # Gate on seed.actors_dynamic so a stale file left in a shared work_dir
        # by a prior actor-bearing scenario cannot leak into an actor-less
        # bundle and misrepresent the run.
        if work_dir is not None and seed.actors_dynamic:
            actor_pos_path = Path(work_dir) / ACTOR_POSITIONS_NAME
            if actor_pos_path.is_file():
                shutil.copy2(actor_pos_path, bundle_dir / ACTOR_POSITIONS_NAME)
                logger.info("Copied actor positions to %s", bundle_dir)

            # The driver log carries the timebase its position samples are
            # stamped in, so without it a bundle reader cannot tell sim
            # seconds from a wall-clock fallback's wall seconds.
            driver_log_path = Path(work_dir) / "actor_driver.log"
            if driver_log_path.is_file():
                shutil.copy2(driver_log_path, bundle_dir / "actor_driver.log")
                logger.info("Copied actor driver log to %s", bundle_dir)

        if work_dir is not None:
            for log_name in STREAM_LOG_NAMES:
                stream_log = Path(work_dir) / log_name
                if not stream_log.is_file():
                    continue
                gz_dest = bundle_dir / f"{log_name}.gz"
                if _copy_stream(stream_log, gz_dest):
                    logger.info(
                        "Stored %s uncompressed in %s, because the run received a signal",
                        log_name,
                        gz_dest,
                    )
                else:
                    logger.info("Compressed %s to %s", log_name, gz_dest)

        # Process logs for abort triage and the run's configuration. A suite
        # shares one work_dir, so the runner rotates these at each scenario
        # start; copying per seed pins each bundle to its own run.
        behavior_tree: str | None = None
        if work_dir is not None:
            for file_name in (
                *PROCESS_LOG_NAMES,
                *RUN_CONFIG_NAMES,
                *HOST_RECORD_NAMES,
                RUN_LOG_NAME,
            ):
                run_file = Path(work_dir) / file_name
                if run_file.is_file():
                    shutil.copy2(run_file, bundle_dir / file_name)
                    logger.info("Copied %s to %s", file_name, bundle_dir)
            launched_params = Path(work_dir) / NAV2_PARAMS_NAME
            tree = launched_behavior_tree(launched_params) if launched_params.is_file() else None
            if tree is not None:
                shutil.copy2(tree, bundle_dir / tree.name)
                behavior_tree = tree.name
                logger.info("Copied behavior tree %s to %s", tree, bundle_dir)

        if work_dir is not None:
            rosbag_src = Path(work_dir) / ROSBAG_DIR_NAME
            if rosbag_src.is_dir():
                shutil.copytree(rosbag_src, bundle_dir / ROSBAG_DIR_NAME)
                logger.info("Copied rosbag directory to %s", bundle_dir / ROSBAG_DIR_NAME)

        write_bundle_metadata(bundle_dir, seed, result, behavior_tree=behavior_tree)

        logger.info("Replay bundle saved for seed '%s' at %s", seed.id, bundle_dir)

    except Exception:
        logger.exception("Failed to save replay bundle for seed '%s'", seed.id)
        if work_dir is not None:
            record_bundle_not_saved(Path(work_dir), seed.id, bundle_dir)
        return None

    return bundle_dir


def _copy_stream(src: Path, dest: Path) -> bool:
    """Write *src* to the gzip file *dest*, without compression once the run has received a signal.

    Args:
        src: The recorded stream.
        dest: The bundle's ``.gz`` file for it.

    Returns:
        Whether *dest* holds the stream uncompressed.
    """
    if not signal_received():
        with open(src, "rb") as fin, gzip.open(dest, "wb", compresslevel=STREAM_GZIP_LEVEL) as fout:
            while chunk := fin.read(_STREAM_CHUNK_BYTES):
                fout.write(chunk)
                if signal_received():
                    break
            else:
                return False
    with open(src, "rb") as fin, gzip.open(dest, "wb", compresslevel=0) as fout:
        shutil.copyfileobj(fin, fout)
    return True


def copy_logs_after_engine_close(bundle_dir: Path, work_dir: Path) -> None:
    """Copy the logs an engine's close still writes into a saved bundle again.

    The bundle is saved before the engine closes, because an engine whose close
    ends the process would otherwise never save one. Where the close returns,
    this second copy adds the lines the close wrote. Never raises.

    Args:
        bundle_dir: The saved bundle.
        work_dir: The scenario's work folder.
    """
    for log_name in ENGINE_CLOSE_LOG_NAMES:
        run_log = Path(work_dir) / log_name
        if not run_log.is_file():
            continue
        try:
            shutil.copy2(run_log, Path(bundle_dir) / log_name)
        except OSError:
            logger.exception(
                "Could not copy %s into %s after the engine closed", log_name, bundle_dir
            )


class BundleMetadata(BaseModel):
    """The run record a bundle's ``metadata.json`` holds."""

    model_config = ConfigDict(extra="forbid")

    simsentry_version: str
    simsentry_pro_version: str | None
    image_build: str | None
    timestamp: str
    seed_id: str
    status: str
    engine: str
    robot_model: str | None
    ros_domain_id: int | None
    scan_source: str | None
    scan_band: ScanBand | None
    duration_s: float
    phases_completed: list[str]
    behavior_tree: str | None


def _installed_pro_version() -> str | None:
    try:
        return importlib_metadata.version("simsentry-pro")
    except importlib_metadata.PackageNotFoundError:
        return None


def write_bundle_metadata(
    bundle_dir: Path,
    seed: "ScenarioSeed",
    result: "ScenarioResult",
    *,
    behavior_tree: str | None = None,
) -> None:
    """Write a bundle's ``metadata.json`` from *result* (overwrites if present).

    Args:
        bundle_dir: The bundle directory to write into.
        seed: The scenario seed (source of the seed id).
        result: The result whose verdict and run metadata is recorded.
        behavior_tree: File name of the behavior tree the bundle holds, or
            ``None`` when it holds none.
    """
    metadata = BundleMetadata(
        simsentry_version=_SIMSENTRY_VERSION,
        simsentry_pro_version=_installed_pro_version(),
        image_build=os.environ.get(IMAGE_BUILD_ENV) or None,
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed_id=seed.id,
        status=result.status,
        engine=result.engine,
        robot_model=result.robot_model,
        ros_domain_id=result.ros_domain_id,
        scan_source=result.scan_source,
        scan_band=result.scan_band,
        duration_s=result.duration_s,
        phases_completed=list(result.phases_completed),
        behavior_tree=behavior_tree,
    )
    meta_path = Path(bundle_dir) / "metadata.json"
    meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Wrote metadata.json to %s", meta_path)


_Model = TypeVar("_Model", bound=BaseModel)


class BundleReadError(ValueError):
    """A file the run wrote under ``replays/`` that fails its model or a check the reader makes.

    Attributes:
        path: The file.
        field: The field that failed, or ``None`` when the file as a whole
            fails (not valid JSON, or not a JSON object).
    """

    def __init__(self, path: Path, field: str | None, message: str) -> None:
        super().__init__(message)
        self.path = path
        self.field = field


def read_bundle_file(path: Path, model: type[_Model]) -> _Model:
    """Read a JSON file the run wrote under ``replays/`` into its model.

    Args:
        path: The file.
        model: The model the writer dumped into it.

    Returns:
        The parsed model.

    Raises:
        OSError: If the file cannot be read.
        BundleReadError: If the file is not valid JSON or fails *model*. The
            message names the file and the first field that failed, and
            counts the others.
    """
    path = Path(path)
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        error = exc.errors()[0]
        more = exc.error_count() - 1
        others = f" ({more} more {'error' if more == 1 else 'errors'})" if more else ""
        field = ".".join(str(part) for part in error["loc"]) or None
        at_field = f"field {field!r}: " if field else ""
        raise BundleReadError(
            path, field, f"{path} cannot be read: {at_field}{error['msg']}{others}"
        ) from exc


def read_bundle_metadata(bundle_dir: Path) -> BundleMetadata:
    """Read a bundle's ``metadata.json``.

    Args:
        bundle_dir: The bundle directory.

    Returns:
        The bundle's run record.

    Raises:
        OSError: If the file cannot be read.
        BundleReadError: If the file fails :class:`BundleMetadata`.
    """
    return read_bundle_file(Path(bundle_dir) / "metadata.json", BundleMetadata)


def read_bundle_behavior_tree(bundle_dir: Path) -> str | None:
    """Return the behavior tree file name a bundle's ``metadata.json`` records, or ``None``."""
    try:
        return read_bundle_metadata(bundle_dir).behavior_tree
    except (OSError, BundleReadError):
        return None


SUITE_RUN_FILENAME = "suite_run.json"


class SuiteRunRecord(BaseModel):
    """The suite record ``replays/suite_run.json`` holds."""

    model_config = ConfigDict(extra="forbid")

    suite_started_at: str | None
    wall_time_s: StrictFloat
    suites: list[str] | None = None
    cpu_sizing: CpuSizing | None = None
    cpu_wait: SuiteCpuWait | None = None


# Replays save their fresh bundle under this root inside the report dir, so a
# re-run never overwrites the run bundle it was launched from. A failure
# bundle stays intact (and its evidence reportable) after being replayed.
REPLAY_RUNS_DIR = "replay_runs"


def write_suite_run_sidecar(
    output_dir: Path,
    suite_started_at: str | None,
    wall_time_s: float,
    suites: list[str] | None = None,
    cpu_sizing: CpuSizing | None = None,
    cpu_wait: SuiteCpuWait | None = None,
) -> None:
    """Record the suite's real elapsed wall-clock next to the replay bundles.

    Reporters prefer this span over summing per-scenario durations, which
    overstates the suite runtime under concurrent execution. Never raises:
    a failed write only costs the reporters their preferred source.

    Args:
        output_dir: Root output directory (bundles live under
            ``output_dir / "replays"``).
        suite_started_at: ISO 8601 suite start stamp, recorded verbatim.
        wall_time_s: Seconds from suite start to completion. Rounded to
            two decimals so the recorded value matches the JUnit ``time``
            attribute's precision.
        suites: Suite names the run was invoked with, recorded so the
            markdown summary's metadata line survives regeneration from
            bundles. ``None`` omits the field.
        cpu_sizing: The Gazebo worker count the suite was sized to, recorded
            so the reports name it after regeneration from bundles. ``None``
            omits the field.
        cpu_wait: What a Gazebo suite read of its runs' waits for a CPU,
            recorded for the same reason. ``None`` omits the field.
    """
    replays_dir = Path(output_dir) / "replays"
    sidecar = replays_dir / SUITE_RUN_FILENAME
    record = SuiteRunRecord(
        suite_started_at=suite_started_at,
        wall_time_s=round(wall_time_s, 2),
        suites=list(suites) if suites else None,
        cpu_sizing=cpu_sizing,
        cpu_wait=cpu_wait,
    )
    try:
        replays_dir.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(
            record.model_dump_json(indent=2, exclude_defaults=True), encoding="utf-8"
        )
        logger.info("Wrote suite run sidecar to %s", sidecar)
    except OSError:
        logger.exception("Failed to write %s", sidecar)


def load_suite_wall_time(replays_dir: Path) -> float | None:
    """Return the suite wall-clock span recorded next to the bundles.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.

    Returns:
        The recorded span in seconds, or ``None`` when the sidecar is
        missing or unreadable (callers fall back to summing per-scenario
        durations).
    """
    try:
        return read_bundle_file(Path(replays_dir) / SUITE_RUN_FILENAME, SuiteRunRecord).wall_time_s
    except (OSError, BundleReadError):
        return None


def load_suite_names(replays_dir: Path) -> list[str] | None:
    """Return the suite names recorded next to the bundles.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.

    Returns:
        The recorded suite names, or ``None`` when the sidecar is
        missing, unreadable, or carries no suite names (callers omit
        the suites segment from the summary metadata line).
    """
    try:
        record = read_bundle_file(Path(replays_dir) / SUITE_RUN_FILENAME, SuiteRunRecord)
    except (OSError, BundleReadError):
        return None
    return record.suites or None


def load_suite_cpu_sizing(replays_dir: Path) -> CpuSizing | None:
    """Return the Gazebo worker sizing recorded next to the bundles.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.

    Returns:
        The recorded sizing, or ``None`` when the sidecar is missing,
        unreadable, or records none.
    """
    try:
        return read_bundle_file(Path(replays_dir) / SUITE_RUN_FILENAME, SuiteRunRecord).cpu_sizing
    except (OSError, BundleReadError):
        return None


def load_suite_cpu_wait(replays_dir: Path) -> SuiteCpuWait | None:
    """Return what the suite read of its runs' waits for a CPU, recorded next to the bundles.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.

    Returns:
        The record, or ``None`` when the sidecar is missing, unreadable, or
        holds none.
    """
    try:
        return read_bundle_file(Path(replays_dir) / SUITE_RUN_FILENAME, SuiteRunRecord).cpu_wait
    except (OSError, BundleReadError):
        return None
