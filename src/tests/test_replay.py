# SPDX-License-Identifier: MIT
"""Tests for simsentry.reports.replay: replay bundle save, metadata and suite records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

# Minimal stand-ins for the seed and result models: the bundle code reads
# only the fields defined here.

from pydantic import BaseModel, Field
from enum import Enum
from typing import Literal, Any

from simsentry.adapters.isaac import ScanBand


class GateStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class GateVerdict(BaseModel):
    gate_name: str
    status: GateStatus
    expected: str = ""
    actual: str = ""
    message: str = ""

    @property
    def passed(self) -> bool:
        return self.status in (GateStatus.PASSED, GateStatus.SKIPPED)


class GateResults(BaseModel):
    verdicts: list[GateVerdict] = Field(default_factory=list)
    all_passed: bool = True
    evaluated: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    summary: str = ""


class MetricsSnapshot(BaseModel):
    collision_count: int = 0
    forbidden_zone_entries: int = 0
    min_clearance_m: float | None = None
    goal_reached: bool = False
    max_speed_mps: float | None = None
    sample_count: int = 0
    duration_s: float = 0.0
    speed_track: list[tuple[float, float, float, float, float]] = Field(default_factory=list)


class ScenarioResult(BaseModel):
    seed_id: str
    status: Literal["passed", "failed", "error", "timeout"]
    goal_reached: bool = False
    duration_s: float = 0.0
    nav_duration_s: float | None = None
    nav_status: str | None = None
    error_message: str | None = None
    phases_completed: list[str] = Field(default_factory=list)
    gate_evaluation: GateResults | None = None
    metrics: MetricsSnapshot | None = None
    engine: Literal["gazebo", "isaac"] = "gazebo"
    robot_model: str | None = None
    ros_domain_id: int | None = None
    scan_source: Literal["laser_scan", "point_cloud"] | None = None
    scan_band: ScanBand | None = None


class Pose(BaseModel):
    x: float
    y: float
    yaw: float


class RobotConfig(BaseModel):
    start: Pose
    goal: Pose


class Constraints(BaseModel):
    max_runtime_s: int


class GateConfig(BaseModel):
    collisions: Any = None
    forbidden_zone_entry: Any = None
    min_clearance_m: Any = None
    goal_reached: bool | None = None
    max_speed_mps: Any = None


class LayoutConfig(BaseModel):
    archetype: str
    aisle_width_m: float
    shelf_height_m: float
    num_aisles: int
    surface: str = "dry_concrete"


class ScenarioSeed(BaseModel):
    id: str
    pack: str
    seed: int
    layout: LayoutConfig
    actors_robot: RobotConfig
    actors_dynamic: list = Field(default_factory=list)
    sensors: Any = None
    constraints: Constraints
    gates: GateConfig
    tags: list[str]


_PROCESS_LOG_NAMES = (
    "nav2_container.log",
    "gzserver.log",
    "robot_state_publisher.log",
    "keepout_mask_server.log",
    "keepout_info_server.log",
    "speed_mask_server.log",
    "speed_info_server.log",
    "pointcloud_to_laserscan.log",
    "scan_merger.log",
    "point_cloud.log",
    "contact_recorder.log",
    "stack_topic_recorder.log",
    "nav_goal_client.log",
    "rosbag.log",
)

_RUN_CONFIG_NAMES = ("nav2_params.yaml", "host_counters.json")

_RUN_LOG_NAME = "simsentry_run.log"

from simsentry.reports import replay as replay_module  # noqa: E402
from simsentry.reports.replay import (  # noqa: E402
    BundleMetadata,
    BundleReadError,
    copy_logs_after_engine_close,
    load_suite_names,
    load_suite_wall_time,
    read_bundle_behavior_tree,
    read_bundle_file,
    read_bundle_metadata,
    save_replay_bundle,
    write_bundle_metadata,
    write_suite_run_sidecar,
)


def _make_seed(seed_id: str = "wh_nav_bas_001") -> ScenarioSeed:
    """Build a minimal ScenarioSeed for testing."""
    return ScenarioSeed(
        id=seed_id,
        pack="warehouse_basic",
        seed=42,
        layout=LayoutConfig(
            archetype="tight_aisle",
            aisle_width_m=2.0,
            shelf_height_m=2.5,
            num_aisles=4,
        ),
        actors_robot=RobotConfig(
            start=Pose(x=0.0, y=0.0, yaw=0.0),
            goal=Pose(x=5.0, y=3.0, yaw=1.57),
        ),
        constraints=Constraints(max_runtime_s=120),
        gates=GateConfig(goal_reached=True),
        tags=["smoke", "warehouse"],
    )


def _make_result(
    seed_id: str = "wh_nav_bas_001",
    status: str = "passed",
    with_gates: bool = True,
    with_metrics: bool = True,
    engine: str = "gazebo",
    robot_model: str | None = "turtlebot3_waffle",
) -> ScenarioResult:
    """Build a realistic ScenarioResult for testing."""
    gate_eval = None
    if with_gates:
        gate_eval = GateResults(
            verdicts=[
                GateVerdict(
                    gate_name="collisions",
                    status=GateStatus.PASSED,
                    expected="max: 0",
                    actual="0 collisions",
                    message="PASS: 0 collisions (max allowed: 0)",
                ),
                GateVerdict(
                    gate_name="goal_reached",
                    status=GateStatus.PASSED,
                    expected="true",
                    actual="true",
                    message="PASS: goal_reached=True",
                ),
                GateVerdict(
                    gate_name="min_clearance_m",
                    status=GateStatus.SKIPPED,
                    message="SKIP: min_clearance_m not defined in seed",
                ),
            ],
            all_passed=True,
            evaluated=2,
            passed=2,
            failed=0,
            skipped=1,
            summary="All 2 gate(s) passed",
        )

    metrics = None
    if with_metrics:
        metrics = MetricsSnapshot(
            collision_count=0,
            goal_reached=True,
            max_speed_mps=0.45,
            min_clearance_m=0.32,
            sample_count=150,
            duration_s=28.7,
            speed_track=[
                (0.0, 0.0, 0.0, 0.0, 0.1),
                (1.0, 1.0, 0.5, 0.0, 0.3),
                (2.0, 5.0, 3.0, 0.0, 0.45),
            ],
        )

    return ScenarioResult(
        seed_id=seed_id,
        status=status,  # type: ignore[arg-type]
        goal_reached=True,
        duration_s=35.2,
        nav_duration_s=28.7,
        nav_status="succeeded",
        phases_completed=[
            "load_seed",
            "generate_world",
            "launch_gazebo",
            "spawn_robot",
            "launch_nav2",
            "send_goal",
            "stop_metrics",
            "evaluate_gates",
            "cleanup",
        ],
        gate_evaluation=gate_eval,
        metrics=metrics,
        engine=engine,  # type: ignore[arg-type]
        robot_model=robot_model,
    )


class TestSaveReplayBundle:
    """Tests for save_replay_bundle."""

    def test_creates_expected_files_minimal(self, tmp_path: Path) -> None:
        """With no optional source files, result.json + metadata.json are created."""
        seed = _make_seed()
        result = _make_result()

        bundle = save_replay_bundle(seed, result, tmp_path)

        assert bundle == tmp_path / "replays" / "wh_nav_bas_001"
        assert bundle.is_dir()
        assert (bundle / "result.json").is_file()
        assert (bundle / "metadata.json").is_file()
        # seed.yaml NOT present because seed_yaml_path was not provided
        assert not (bundle / "seed.yaml").is_file()

    def test_copies_seed_yaml(self, tmp_path: Path) -> None:
        """When seed_yaml_path is given, seed.yaml is copied to the bundle."""
        seed = _make_seed()
        result = _make_result()

        # Create a fake seed YAML.
        src_yaml = tmp_path / "scenario.yaml"
        src_yaml.write_text("id: wh_nav_bas_001\n", encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, seed_yaml_path=src_yaml)

        assert (bundle / "seed.yaml").is_file()
        assert (bundle / "seed.yaml").read_text(encoding="utf-8") == "id: wh_nav_bas_001\n"

    def test_copies_sdf(self, tmp_path: Path) -> None:
        """When sdf_path is given, world.sdf is copied to the bundle."""
        seed = _make_seed()
        result = _make_result()

        src_sdf = tmp_path / "generated.sdf"
        src_sdf.write_text("<sdf>...</sdf>", encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, sdf_path=src_sdf)

        assert (bundle / "world.sdf").is_file()
        assert "<sdf>" in (bundle / "world.sdf").read_text(encoding="utf-8")

    def test_copies_map_files(self, tmp_path: Path) -> None:
        """When map_yaml_path is given, both .yaml and .pgm are copied."""
        seed = _make_seed()
        result = _make_result()

        map_yaml = tmp_path / "map.yaml"
        map_pgm = tmp_path / "map.pgm"
        map_yaml.write_text("image: map.pgm\n", encoding="utf-8")
        map_pgm.write_bytes(b"\x00" * 64)  # fake PGM content

        bundle = save_replay_bundle(seed, result, tmp_path, map_yaml_path=map_yaml)

        assert (bundle / "map.yaml").is_file()
        assert (bundle / "map.pgm").is_file()

    def test_full_bundle(self, tmp_path: Path) -> None:
        """All optional files provided: full bundle is created."""
        seed = _make_seed()
        result = _make_result()

        src_yaml = tmp_path / "scenario.yaml"
        src_yaml.write_text("id: wh_nav_bas_001\n", encoding="utf-8")

        src_sdf = tmp_path / "world.sdf"
        src_sdf.write_text("<sdf/>", encoding="utf-8")

        map_yaml = tmp_path / "nav.yaml"
        map_pgm = tmp_path / "nav.pgm"
        map_yaml.write_text("resolution: 0.05\n", encoding="utf-8")
        map_pgm.write_bytes(b"\xff" * 32)

        bundle = save_replay_bundle(
            seed,
            result,
            tmp_path,
            seed_yaml_path=src_yaml,
            sdf_path=src_sdf,
            map_yaml_path=map_yaml,
        )

        assert (bundle / "seed.yaml").is_file()
        assert (bundle / "world.sdf").is_file()
        assert (bundle / "map.yaml").is_file()
        assert (bundle / "map.pgm").is_file()
        assert (bundle / "result.json").is_file()
        assert (bundle / "metadata.json").is_file()

    def test_result_json_roundtrips(self, tmp_path: Path) -> None:
        """result.json contains valid JSON that matches the ScenarioResult."""
        seed = _make_seed()
        result = _make_result()

        bundle = save_replay_bundle(seed, result, tmp_path)

        loaded = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert loaded["seed_id"] == "wh_nav_bas_001"
        assert loaded["status"] == "passed"
        # GateStatus enum should be serialized as its string value.
        verdicts = loaded["gate_evaluation"]["verdicts"]
        assert verdicts[0]["status"] == "passed"

    def test_metadata_json_contents(self, tmp_path: Path) -> None:
        """metadata.json contains the expected fields."""
        seed = _make_seed()
        result = _make_result()

        bundle = save_replay_bundle(seed, result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["seed_id"] == "wh_nav_bas_001"
        assert meta["status"] == "passed"
        assert meta["engine"] == "gazebo"
        assert meta["robot_model"] == "turtlebot3_waffle"
        assert isinstance(meta["duration_s"], float)
        assert isinstance(meta["phases_completed"], list)
        assert "timestamp" in meta
        assert "simsentry_version" in meta

    def test_metadata_records_isaac_engine(self, tmp_path: Path) -> None:
        """The recorded engine is persisted to metadata.json (and result.json)
        so replay reruns on the engine the bundle was captured on."""
        seed = _make_seed()
        result = _make_result(engine="isaac")

        bundle = save_replay_bundle(seed, result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["engine"] == "isaac"
        res = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert res["engine"] == "isaac"

    def test_metadata_records_robot_model(self, tmp_path: Path) -> None:
        """The robot under test is persisted to metadata.json (and
        result.json) so replay re-verifies the robot that produced the
        verdict instead of silently defaulting."""
        seed = _make_seed()
        result = _make_result(robot_model="turtlebot3_burger")

        bundle = save_replay_bundle(seed, result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["robot_model"] == "turtlebot3_burger"
        res = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert res["robot_model"] == "turtlebot3_burger"

    def test_metadata_records_ros_domain_id(self, tmp_path: Path) -> None:
        """The ROS domain the scenario ran on is persisted, so a packed env's
        bundle names the domain its own graph used."""
        seed = _make_seed()
        result = _make_result().model_copy(update={"ros_domain_id": 71})

        bundle = save_replay_bundle(seed, result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["ros_domain_id"] == 71
        res = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert res["ros_domain_id"] == 71

    def test_metadata_records_scan_source(self, tmp_path: Path) -> None:
        """The lidar form that produced /scan is persisted so a clearance
        verdict can be traced to its sensor form."""
        seed = _make_seed()
        result = _make_result(engine="isaac").model_copy(update={"scan_source": "laser_scan"})

        bundle = save_replay_bundle(seed, result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["scan_source"] == "laser_scan"
        res = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert res["scan_source"] == "laser_scan"

    def test_metadata_scan_source_is_null_when_unknown(self, tmp_path: Path) -> None:
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path)
        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["scan_source"] is None
        assert meta["scan_band"] is None

    def test_metadata_records_the_scan_band(self, tmp_path: Path) -> None:
        """The band a point-cloud run flattened /scan from is recorded beside the form."""
        band = ScanBand(
            min_height_m=-0.78,
            max_height_m=0.05,
            lidar_height_m=0.83,
            body_top_m=0.657,
            chassis_tilt_deg=0.2,
            lidar_frame="XT_32_10hz",
            frame="XT_32_10hz_level",
        )
        result = _make_result(engine="isaac").model_copy(
            update={"scan_source": "point_cloud", "scan_band": band}
        )

        bundle = save_replay_bundle(_make_seed(), result, tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["scan_band"] == {
            "min_height_m": -0.78,
            "max_height_m": 0.05,
            "lidar_height_m": 0.83,
            "body_top_m": 0.657,
            "chassis_tilt_deg": 0.2,
            "lidar_frame": "XT_32_10hz",
            "frame": "XT_32_10hz_level",
        }

    def test_metadata_records_both_releases_and_the_image_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bundle names the simsentry and simsentry-pro releases and the image build that ran it."""
        monkeypatch.setattr(replay_module, "_installed_pro_version", lambda: "0.1.0")
        monkeypatch.setenv(replay_module.IMAGE_BUILD_ENV, "4d232a5-18745301.1")

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["simsentry_version"] == replay_module._SIMSENTRY_VERSION
        assert meta["simsentry_pro_version"] == "0.1.0"
        assert meta["image_build"] == "4d232a5-18745301.1"

    def test_metadata_records_null_without_pro_or_an_image_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        installed_version = replay_module.importlib_metadata.version

        def version(name: str) -> str:
            if name == "simsentry-pro":
                raise replay_module.importlib_metadata.PackageNotFoundError(name)
            return installed_version(name)

        monkeypatch.setattr(replay_module.importlib_metadata, "version", version)
        monkeypatch.setenv(replay_module.IMAGE_BUILD_ENV, "")

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["simsentry_pro_version"] is None
        assert meta["image_build"] is None

    def test_write_bundle_metadata_overwrites_in_place(self, tmp_path: Path) -> None:
        """write_bundle_metadata rewrites metadata.json from a new result.

        Worst-of-N uses it to stamp the aggregate verdict onto the bundle
        copied from the chosen rep.
        """
        seed = _make_seed()
        save_replay_bundle(seed, _make_result(status="passed"), tmp_path)
        bundle = tmp_path / "replays" / seed.id

        write_bundle_metadata(bundle, seed, _make_result(status="failed"))

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "failed"
        assert meta["seed_id"] == seed.id

    def test_overwrites_existing_bundle(self, tmp_path: Path) -> None:
        """If the bundle directory already exists it is overwritten."""
        seed = _make_seed()
        result1 = _make_result(status="failed")
        result2 = _make_result(status="passed")

        save_replay_bundle(seed, result1, tmp_path)
        bundle = save_replay_bundle(seed, result2, tmp_path)

        loaded = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert loaded["status"] == "passed"

    def test_overwrite_keeps_seed_yaml_sourced_from_the_bundle(self, tmp_path: Path) -> None:
        """A bundle re-saved from its own seed.yaml keeps that seed.yaml.

        The overwrite rmtrees the bundle before writing it, so a seed YAML path
        pointing inside the bundle is gone by copy time. The save must read it
        first, or the bundle is left unloadable.
        """
        seed = _make_seed()
        seed_src = tmp_path / "seed.yaml"
        seed_src.write_text("id: wh_nav_bas_001\n", encoding="utf-8")
        bundle = save_replay_bundle(seed, _make_result(), tmp_path, seed_yaml_path=seed_src)

        save_replay_bundle(
            seed,
            _make_result(status="passed"),
            tmp_path,
            seed_yaml_path=bundle / "seed.yaml",
        )

        assert (bundle / "seed.yaml").read_text(encoding="utf-8") == "id: wh_nav_bas_001\n"
        assert read_bundle_metadata(bundle).status == "passed"

    def test_none_fields_serialize_gracefully(self, tmp_path: Path) -> None:
        """ScenarioResult with None fields does not crash serialization."""
        seed = _make_seed()
        result = _make_result(with_gates=False, with_metrics=False)
        result.nav_duration_s = None
        result.nav_status = None
        result.error_message = None

        bundle = save_replay_bundle(seed, result, tmp_path)

        loaded = json.loads((bundle / "result.json").read_text(encoding="utf-8"))
        assert loaded["gate_evaluation"] is None
        assert loaded["metrics"] is None
        assert loaded["nav_duration_s"] is None

    def test_missing_source_files_skipped(self, tmp_path: Path) -> None:
        """Paths that don't exist on disk are silently skipped."""
        seed = _make_seed()
        result = _make_result()

        bundle = save_replay_bundle(
            seed,
            result,
            tmp_path,
            seed_yaml_path=tmp_path / "nonexistent.yaml",
            sdf_path=tmp_path / "nonexistent.sdf",
            map_yaml_path=tmp_path / "nonexistent_map.yaml",
        )

        assert (bundle / "result.json").is_file()
        assert not (bundle / "seed.yaml").exists()
        assert not (bundle / "world.sdf").exists()
        assert not (bundle / "map.yaml").exists()

    def test_copies_rosbag_directory(self, tmp_path: Path) -> None:
        """When ``work_dir/rosbag`` exists it is copied into the bundle."""
        seed = _make_seed()
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        bag_src = work_dir / "rosbag"
        bag_src.mkdir()
        (bag_src / "metadata.yaml").write_text("version: 5\n", encoding="utf-8")
        (bag_src / "rosbag2.db3").write_bytes(b"\x00\x01\x02fake-sqlite")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        bag_bundle = bundle / "rosbag"
        assert bag_bundle.is_dir()
        assert (bag_bundle / "metadata.yaml").read_text(encoding="utf-8") == "version: 5\n"
        assert (bag_bundle / "rosbag2.db3").read_bytes() == b"\x00\x01\x02fake-sqlite"

    def test_compresses_every_recorded_stream(self, tmp_path: Path) -> None:
        """Each recorded stream is gzipped into the bundle as .gz, byte for byte."""
        import gzip

        seed = _make_seed()
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        payloads = {
            "contacts.log": b"contact-sample\n" * 1000,
            "odom.log": b"odom-sample\n" * 1000,
            "scan.log": b"scan-sample\n" * 1000,
            "ground_truth.log": b"ground-truth-sample\n" * 1000,
            "clock.log": b"clock-sample\n" * 1000,
            "drive_probe_odom.log": b"probe-odom-sample\n" * 1000,
            "drive_probe_cmd_vel.log": b"probe-command-sample\n" * 1000,
        }
        for name, payload in payloads.items():
            (work_dir / name).write_bytes(payload)

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        for name, payload in payloads.items():
            gz = bundle / f"{name}.gz"
            assert gz.is_file()
            assert not (bundle / name).exists()
            with gzip.open(gz, "rb") as fh:
                assert fh.read() == payload

    def test_streams_are_compressed_at_level_6(self, tmp_path: Path) -> None:
        import gzip
        from unittest.mock import patch

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "scan.log").write_bytes(b"scan-sample\n" * 100)

        with patch.object(replay_module.gzip, "open", wraps=gzip.open) as m_open:
            save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        assert m_open.call_args.kwargs["compresslevel"] == 6

    def test_without_a_signal_each_stream_is_written_as_before(self, tmp_path: Path) -> None:
        """The same gzip body as one level-6 copy of the whole file."""
        import gzip
        import shutil

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        payload = b"".join(b"scan %d\n" % i for i in range(300_000))
        (work_dir / "scan.log").write_bytes(payload)
        ref = tmp_path / "ref" / "scan.log.gz"
        ref.parent.mkdir()
        with open(work_dir / "scan.log", "rb") as src, gzip.open(ref, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        # Bytes 4 to 8 of a gzip header hold the write time.
        written = (bundle / "scan.log.gz").read_bytes()
        assert written[:4] + written[8:] == ref.read_bytes()[:4] + ref.read_bytes()[8:]

    def test_after_a_signal_every_stream_is_stored_uncompressed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        import gzip

        monkeypatch.setattr(replay_module, "signal_received", lambda: True)
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        payloads = {"odom.log": b"odom-sample\n" * 1000, "scan.log": b"scan-sample\n" * 1000}
        for name, payload in payloads.items():
            (work_dir / name).write_bytes(payload)

        with caplog.at_level("INFO", logger="simsentry.reports.replay"):
            bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        for name, payload in payloads.items():
            gz = bundle / f"{name}.gz"
            assert gzip.decompress(gz.read_bytes()) == payload
            assert gz.stat().st_size > len(payload)
        assert "Stored scan.log uncompressed" in caplog.text

    def test_a_signal_during_a_stream_stores_that_stream(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import gzip

        reads = iter([False, False, True])
        monkeypatch.setattr(replay_module, "signal_received", lambda: next(reads, True))
        monkeypatch.setattr(replay_module, "_STREAM_CHUNK_BYTES", 1000)
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        payload = b"scan-sample\n" * 1000
        (work_dir / "scan.log").write_bytes(payload)

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        gz = bundle / "scan.log.gz"
        assert gzip.decompress(gz.read_bytes()) == payload
        assert gz.stat().st_size > len(payload)

    def test_a_failed_save_returns_none_and_records_it_in_the_work_folder(
        self, tmp_path: Path
    ) -> None:
        from simsentry.work_folder import BundleNotSaved, bundle_not_saved_name

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (tmp_path / "replays").mkdir()
        (tmp_path / "replays" / "wh_nav_bas_001").write_text("not a folder\n")

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        assert bundle is None
        record = BundleNotSaved.model_validate_json(
            (work_dir / bundle_not_saved_name("wh_nav_bas_001")).read_text(encoding="utf-8")
        )
        assert record.seed_id == "wh_nav_bas_001"
        assert record.bundle_dir == str(tmp_path / "replays" / "wh_nav_bas_001")

    def test_a_failed_save_without_a_work_folder_records_nothing(self, tmp_path: Path) -> None:
        (tmp_path / "replays").mkdir()
        (tmp_path / "replays" / "wh_nav_bas_001").write_text("not a folder\n")

        assert save_replay_bundle(_make_seed(), _make_result(), tmp_path) is None
        assert sorted(p.name for p in tmp_path.iterdir()) == ["replays"]

    def test_a_stream_the_run_never_recorded_is_skipped(self, tmp_path: Path) -> None:
        """A stream the run never wrote is skipped; the bundle just omits it."""
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "contacts.log").write_bytes(b"contact-event\n")

        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        assert (bundle / "contacts.log.gz").is_file()
        assert not (bundle / "odom.log.gz").exists()
        assert not (bundle / "scan.log.gz").exists()

    def test_missing_rosbag_directory_is_skipped(self, tmp_path: Path) -> None:
        """A ``work_dir`` without a rosbag subdirectory is a no-op."""
        seed = _make_seed()
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "result.json").is_file()
        assert not (bundle / "rosbag").exists()

    def test_copies_actor_positions_when_seed_has_dynamic_actors(self, tmp_path: Path) -> None:
        """``actor_positions.json`` is copied when the seed declares actors."""
        seed = _make_seed()
        seed.actors_dynamic = [
            {"type": "human", "behavior": "stationary", "start": {"x": 0, "y": 0, "yaw": 0}}
        ]
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        actor_log = work_dir / "actor_positions.json"
        actor_log.write_text('{"dynamic_actor_0": [[0.0, 1.0, 2.0, 0.0]]}', encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "actor_positions.json").is_file()
        assert "dynamic_actor_0" in (bundle / "actor_positions.json").read_text(encoding="utf-8")

    def test_skips_actor_positions_when_seed_has_no_dynamic_actors(self, tmp_path: Path) -> None:
        """Leftover ``actor_positions.json`` is not copied when the seed has no actors."""
        seed = _make_seed()
        # Default _make_seed has actors_dynamic=[] (no dynamic actors).
        assert not seed.actors_dynamic
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        # Simulate the leftover file from a prior actor-bearing scenario.
        leftover = work_dir / "actor_positions.json"
        leftover.write_text('{"dynamic_actor_0": [[0.0, 7.7, 1.5708, 0.0]]}', encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "result.json").is_file()
        assert not (bundle / "actor_positions.json").exists()

    def test_copies_actor_driver_log_when_seed_has_dynamic_actors(self, tmp_path: Path) -> None:
        """``actor_driver.log`` is copied when the seed declares actors."""
        seed = _make_seed()
        seed.actors_dynamic = [
            {"type": "human", "behavior": "stationary", "start": {"x": 0, "y": 0, "yaw": 0}}
        ]
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        driver_log = work_dir / "actor_driver.log"
        driver_log.write_text("Actor timeline runs on /clock sim time\n", encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "actor_driver.log").is_file()
        assert "/clock sim time" in (bundle / "actor_driver.log").read_text(encoding="utf-8")

    def test_skips_actor_driver_log_when_seed_has_no_dynamic_actors(self, tmp_path: Path) -> None:
        """Leftover ``actor_driver.log`` is not copied when the seed has no actors."""
        seed = _make_seed()
        assert not seed.actors_dynamic
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        leftover = work_dir / "actor_driver.log"
        leftover.write_text("Actor driver armed\n", encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "result.json").is_file()
        assert not (bundle / "actor_driver.log").exists()

    @pytest.mark.parametrize("log_name", (*_PROCESS_LOG_NAMES, *_RUN_CONFIG_NAMES, _RUN_LOG_NAME))
    def test_copies_process_log(self, tmp_path: Path, log_name: str) -> None:
        """Each process log or run configuration file in work_dir is copied into the bundle."""
        seed = _make_seed()
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / log_name).write_text(f"{log_name}: output\n", encoding="utf-8")

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        copied = bundle / log_name
        assert copied.is_file()
        assert copied.read_text(encoding="utf-8") == f"{log_name}: output\n"

    def test_missing_process_logs_are_skipped(self, tmp_path: Path) -> None:
        """A ``work_dir`` without process logs is a no-op."""
        seed = _make_seed()
        result = _make_result()

        work_dir = tmp_path / "work"
        work_dir.mkdir()

        bundle = save_replay_bundle(seed, result, tmp_path, work_dir=work_dir)

        assert (bundle / "result.json").is_file()
        for log_name in (*_PROCESS_LOG_NAMES, *_RUN_CONFIG_NAMES, _RUN_LOG_NAME):
            assert not (bundle / log_name).exists()


class TestCopyLogsAfterEngineClose:
    """The run log and the engine's log are copied again once the engine has closed."""

    def test_the_lines_written_after_the_save_reach_the_bundle(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "simsentry_run.log").write_text("Phase 18: Cleanup\n")
        (work_dir / "gzserver.log").write_text("server started\n")
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)
        with (work_dir / "simsentry_run.log").open("a") as fh:
            fh.write("gzserver did not exit after SIGINT; sending SIGKILL to the group\n")
        with (work_dir / "gzserver.log").open("a") as fh:
            fh.write("server shutting down\n")

        copy_logs_after_engine_close(bundle, work_dir)

        assert (bundle / "simsentry_run.log").read_text().endswith("sending SIGKILL to the group\n")
        assert (bundle / "gzserver.log").read_text() == "server started\nserver shutting down\n"

    def test_no_other_log_is_copied_again(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "nav2_container.log").write_text("Nav2 lines\n")
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)
        (work_dir / "nav2_container.log").write_text("changed after the save\n")

        copy_logs_after_engine_close(bundle, work_dir)

        assert (bundle / "nav2_container.log").read_text() == "Nav2 lines\n"

    def test_a_missing_log_is_skipped(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        copy_logs_after_engine_close(bundle, work_dir)

        assert not (bundle / "gzserver.log").exists()

    def test_a_failed_copy_is_logged_not_raised(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "simsentry_run.log").write_text("lines\n")

        copy_logs_after_engine_close(tmp_path / "no_bundle", work_dir)

        assert "after the engine closed" in caplog.text


class TestBundleBehaviorTree:
    """The bundle holds the behavior tree the run's Nav2 params named, and says which."""

    def _run_with_tree(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree: Path | None
    ) -> Path:
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        (work_dir / "nav2_params.yaml").write_text("bt_navigator: {}\n", encoding="utf-8")
        seen: list[Path] = []

        def _resolve(params_path: Path) -> Path | None:
            seen.append(params_path)
            return tree

        monkeypatch.setattr(replay_module, "launched_behavior_tree", _resolve)
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)
        assert seen == [work_dir / "nav2_params.yaml"]
        return bundle

    def test_copies_the_tree_under_its_own_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tree = tmp_path / "navigate_w_pallet_wait.xml"
        tree.write_text("<root/>\n", encoding="utf-8")

        bundle = self._run_with_tree(tmp_path, monkeypatch, tree)

        assert (bundle / "navigate_w_pallet_wait.xml").read_text(encoding="utf-8") == "<root/>\n"
        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["behavior_tree"] == "navigate_w_pallet_wait.xml"
        assert read_bundle_behavior_tree(bundle) == "navigate_w_pallet_wait.xml"

    def test_no_tree_found_records_null(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundle = self._run_with_tree(tmp_path, monkeypatch, None)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["behavior_tree"] is None
        assert read_bundle_behavior_tree(bundle) is None

    def test_a_run_that_never_launched_nav2_records_null(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            replay_module, "launched_behavior_tree", lambda _p: pytest.fail("not read")
        )
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        bundle = save_replay_bundle(_make_seed(), _make_result(), tmp_path, work_dir=work_dir)

        meta = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
        assert meta["behavior_tree"] is None

    def test_rewritten_metadata_keeps_the_tree_it_is_given(self, tmp_path: Path) -> None:
        seed = _make_seed()
        bundle = save_replay_bundle(seed, _make_result(), tmp_path)

        write_bundle_metadata(
            bundle, seed, _make_result(status="failed"), behavior_tree="custom_bt.xml"
        )

        assert read_bundle_behavior_tree(bundle) == "custom_bt.xml"

    def test_unreadable_metadata_names_no_tree(self, tmp_path: Path) -> None:
        (tmp_path / "metadata.json").write_text("[1, 2]", encoding="utf-8")
        assert read_bundle_behavior_tree(tmp_path) is None
        assert read_bundle_behavior_tree(tmp_path / "missing") is None


class TestReadBundleFile:
    """read_bundle_file and read_bundle_metadata raise one typed error naming the file and the field."""

    def test_reads_the_metadata_the_writer_wrote(self, tmp_path: Path) -> None:
        bundle = save_replay_bundle(_make_seed(), _make_result(status="failed"), tmp_path)

        metadata = read_bundle_metadata(bundle)

        assert isinstance(metadata, BundleMetadata)
        assert metadata.seed_id == "wh_nav_bas_001"
        assert metadata.status == "failed"

    def test_the_first_failing_field_is_named_and_the_others_counted(self, tmp_path: Path) -> None:
        path = tmp_path / "metadata.json"
        path.write_text('{"seed_id": 3}', encoding="utf-8")

        with pytest.raises(BundleReadError) as raised:
            read_bundle_file(path, BundleMetadata)

        assert raised.value.path == path
        assert raised.value.field == "simsentry_version"
        assert str(raised.value).startswith(
            f"{path} cannot be read: field 'simsentry_version': Field required ("
        )
        assert str(raised.value).endswith("more errors)")

    def test_a_file_that_is_not_an_object_names_no_field(self, tmp_path: Path) -> None:
        path = tmp_path / "metadata.json"
        path.write_text("[1, 2]", encoding="utf-8")

        with pytest.raises(BundleReadError) as raised:
            read_bundle_file(path, BundleMetadata)

        assert raised.value.field is None
        assert str(raised.value).startswith(f"{path} cannot be read: ")

    def test_a_missing_file_raises_os_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_bundle_metadata(tmp_path)


class TestSuiteRunSidecar:
    """write_suite_run_sidecar / load_suite_wall_time roundtrip."""

    def test_roundtrip(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, "2026-04-18T09:00:00+00:00", 61.256)

        sidecar = tmp_path / "replays" / "suite_run.json"
        assert sidecar.is_file()
        # Rounded to two decimals to match the JUnit time attr precision.
        assert load_suite_wall_time(tmp_path / "replays") == pytest.approx(61.26)

    def test_missing_sidecar_returns_none(self, tmp_path: Path) -> None:
        assert load_suite_wall_time(tmp_path) is None

    def test_malformed_sidecar_returns_none(self, tmp_path: Path) -> None:
        (tmp_path / "suite_run.json").write_text("{not json", encoding="utf-8")
        assert load_suite_wall_time(tmp_path) is None

    @pytest.mark.parametrize("wall_time", ['"soon"', '"1.5"', "true"])
    def test_non_numeric_wall_time_returns_none(self, tmp_path: Path, wall_time: str) -> None:
        (tmp_path / "suite_run.json").write_text(
            f'{{"suite_started_at": null, "wall_time_s": {wall_time}}}', encoding="utf-8"
        )
        assert load_suite_wall_time(tmp_path) is None

    def test_a_whole_number_wall_time_reads_as_seconds(self, tmp_path: Path) -> None:
        (tmp_path / "suite_run.json").write_text(
            '{"suite_started_at": null, "wall_time_s": 61}', encoding="utf-8"
        )
        assert load_suite_wall_time(tmp_path) == 61.0

    def test_a_record_with_a_field_it_does_not_have_returns_none(self, tmp_path: Path) -> None:
        (tmp_path / "suite_run.json").write_text(
            '{"suite_started_at": null, "wall_time_s": 1.0, "host": "a"}', encoding="utf-8"
        )
        assert load_suite_wall_time(tmp_path) is None
        assert load_suite_names(tmp_path) is None

    def test_the_record_is_written_as_indented_json_without_absent_suites(
        self, tmp_path: Path
    ) -> None:
        write_suite_run_sidecar(tmp_path, "2026-04-18T09:00:00+00:00", 61.256)

        assert (tmp_path / "replays" / "suite_run.json").read_text(encoding="utf-8") == (
            '{\n  "suite_started_at": "2026-04-18T09:00:00+00:00",\n  "wall_time_s": 61.26\n}'
        )

    def test_the_record_lists_the_suites_it_was_given(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, None, 10.0, suites=["starter"])

        assert (tmp_path / "replays" / "suite_run.json").read_text(encoding="utf-8") == (
            '{\n  "suite_started_at": null,\n  "wall_time_s": 10.0,\n  "suites": [\n    "starter"\n  ]\n}'
        )

    def test_suites_roundtrip(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, None, 10.0, suites=["starter", "limits"])
        assert load_suite_names(tmp_path / "replays") == ["starter", "limits"]

    def test_suites_absent_returns_none(self, tmp_path: Path) -> None:
        write_suite_run_sidecar(tmp_path, None, 10.0)
        assert load_suite_names(tmp_path / "replays") is None

    def test_non_string_suites_return_none(self, tmp_path: Path) -> None:
        (tmp_path / "suite_run.json").write_text(
            '{"suite_started_at": null, "wall_time_s": 1.0, "suites": ["ok", 3]}', encoding="utf-8"
        )
        assert load_suite_names(tmp_path) is None


from simsentry.eval.gates import SitePolicy  # noqa: E402
from simsentry.eval.metrics import MetricsSnapshot as _RealMetricsSnapshot  # noqa: E402
from simsentry.eval.metrics import RosbagMetrics as _RealRosbagMetrics  # noqa: E402
from simsentry.runner import ScenarioResult as _RealScenarioResult  # noqa: E402


class TestSitePolicyRoundTrip:
    """The site policy, top speed, unreachable list and speed tracks survive the bundle.

    These tests use the real runner models rather than the stand-ins above,
    so the round trip exercises the shipped serialization.
    """

    def _result(self, **fields) -> _RealScenarioResult:
        return _RealScenarioResult(
            seed_id="wh_nav_bas_001",
            status="passed",
            goal_reached=True,
            robot_model="turtlebot3_waffle",
            **fields,
        )

    def _load(self, bundle: Path) -> _RealScenarioResult:
        return _RealScenarioResult.model_validate_json(
            (bundle / "result.json").read_text(encoding="utf-8")
        )

    def test_policy_fields_survive(self, tmp_path: Path) -> None:
        policy = SitePolicy(speed_limit_mps=1.5, speed_zone_limits_mps={"pedestrian_crossing": 0.5})
        result = self._result(
            site_policy=policy,
            robot_top_speed_mps=0.26,
            unreachable_gates=[
                "max_speed_mps limit 1.50 m/s is above the robot's 0.26 m/s top speed"
            ],
        )
        bundle = save_replay_bundle(_make_seed(), result, tmp_path)
        loaded = self._load(bundle)
        assert loaded.site_policy == policy
        assert loaded.robot_top_speed_mps == 0.26
        assert loaded.unreachable_gates == [
            "max_speed_mps limit 1.50 m/s is above the robot's 0.26 m/s top speed"
        ]
        assert loaded == result

    def test_speed_tracks_survive(self, tmp_path: Path) -> None:
        metrics = _RealMetricsSnapshot(
            speed_track=[(0.2, 1.0, 2.0, 0.0, 0.25)],
            ground_truth_speed_track=[(0.1, 1.0, 2.0, 0.0, 0.24), (0.2, 1.1, 2.0, 0.0, 0.26)],
            rosbag_metrics=_RealRosbagMetrics(speed_track=[(0.0, 1.0, 2.0, 0.0, 0.2)]),
        )
        bundle = save_replay_bundle(_make_seed(), self._result(metrics=metrics), tmp_path)
        loaded = self._load(bundle)
        assert loaded.metrics is not None
        assert loaded.metrics.speed_track == [(0.2, 1.0, 2.0, 0.0, 0.25)]
        assert loaded.metrics.ground_truth_speed_track == metrics.ground_truth_speed_track
        assert loaded.metrics.rosbag_metrics is not None
        assert loaded.metrics.rosbag_metrics.speed_track == [(0.0, 1.0, 2.0, 0.0, 0.2)]

    def test_defaults_when_absent_from_an_older_bundle(self) -> None:
        loaded = _RealScenarioResult.model_validate_json(
            '{"seed_id": "wh_nav_bas_001", "status": "passed"}'
        )
        assert loaded.site_policy is None
        assert loaded.robot_top_speed_mps is None
        assert loaded.unreachable_gates == []
